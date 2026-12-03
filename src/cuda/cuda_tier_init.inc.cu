/* cuda_tier_init.inc.cu — Strata v3 专家级三层全局缓存的 blob 解析、自由槽栈、stream/event 与后台滑窗大页锁页初始化。 */

static inline void tier_set_slot_offsets(tier_layer_state *ls, uint32_t layer, uint32_t e, uint32_t arena_slot);

static int tier_parse_layer_blob(uint32_t l, const uint8_t *hb, uint64_t f_off, uint64_t f_bytes,
                                 uint8_t tier, uint64_t *max_prefix, uint64_t *max_slot_b, uint32_t *max_nexp) {
    if (!ds4vq_blob_ok(hb, (size_t)f_bytes)) {
        fprintf(stderr, "ds4: [tier] L%u VQ blob 头不合法\n", l);
        return 0;
    }
    /* 冷/按需模式下立即切 MADV_RANDOM, 防止 Linux 顺序预读把 50+ GB 专家页拉进内存造成启动卡顿 */
    if (!g_tier.preload_ram_all) (void)madvise((void *)hb, (size_t)f_bytes, MADV_RANDOM);
    tier_layer_state *ls = &g_tier.layers[l];
    ls->tier = tier;
    ls->ver = ds4vq_blob_ver(hb);
    ls->n_exp = ds4vq_blob_nexp(hb);
    ls->file_blob_off = f_off;
    ls->file_blob_bytes = f_bytes;
    ls->host_blob = hb;
    if (ls->n_exp > *max_nexp) *max_nexp = ls->n_exp;

    const uint32_t ns = ls->n_exp * 3u;
    std::vector<std::pair<uint64_t, uint32_t> > pl;
    pl.reserve(ns);
    for (uint32_t k = 0; k < ns; k++) {
        const uint64_t o = ds4vq_slot(hb, (int)(k / 3u), (int)(k % 3u));
        if (!o) continue;
        if (o + 32u > f_bytes) return 0;
        pl.push_back(std::make_pair(o, k));
    }
    if (pl.empty()) return 0;
    std::sort(pl.begin(), pl.end());
    ls->prefix_bytes = pl[0].first;
    if (ls->prefix_bytes > *max_prefix) *max_prefix = ls->prefix_bytes;

    uint16_t n16 = 0;
    memcpy(&n16, hb + pl[0].first + 6u, 2);
    ls->nc = n16;

    ls->exps = (tier_exp_meta *)calloc(ls->n_exp, sizeof(tier_exp_meta));
    ls->exp_score = (uint16_t *)calloc(ls->n_exp, sizeof(uint16_t));
    ls->exp_to_vram = (int32_t *)malloc((size_t)ls->n_exp * sizeof(int32_t));
    ls->exp_to_ram = (int32_t *)malloc((size_t)ls->n_exp * sizeof(int32_t));
    ls->slot_tab = (uint64_t *)calloc((size_t)ns, sizeof(uint64_t));
    if (!ls->exps || !ls->exp_score || !ls->exp_to_vram || !ls->exp_to_ram || !ls->slot_tab) return 0;
    for (uint32_t e = 0; e < ls->n_exp; e++) { ls->exp_to_vram[e] = -1; ls->exp_to_ram[e] = -1; }

    /* 每类矩阵(w1/w3/w2)只采样一次 rows, 避免逐专家解引用 4.6 万处偏移触发全盘 mmap 缺页 */
    uint32_t w_rows[3] = { 0u, 0u, 0u };
    for (size_t i = 0; i < pl.size(); i++) {
        const uint64_t o = pl[i].first;
        const uint64_t plen = (i + 1u < pl.size() ? pl[i + 1u].first : f_bytes) - o;
        const uint32_t e = pl[i].second / 3u, w = pl[i].second % 3u;
        if (w_rows[w] == 0u) memcpy(&w_rows[w], hb + o + 8u, 4);
        ls->exps[e].blob_off[w] = o;
        ls->exps[e].pay_len[w] = (uint32_t)plen;
        ls->exps[e].rows[w] = w_rows[w];
    }
    for (uint32_t e = 0; e < ls->n_exp; e++) {
        uint32_t cur = 0;
        for (int w = 0; w < 3; w++) {
            if (!ls->exps[e].pay_len[w]) continue;
            const uint32_t lead = (ls->ver == 3u)
                ? ((32u + ls->exps[e].rows[w] * 2u) & 127u)
                : ((16u + ls->nc * 8u * 2u + ls->exps[e].rows[w] * 2u) & 127u);
            cur += ((128u - lead) - (cur & 127u)) & 127u;
            ls->exps[e].rel_off[w] = cur;
            cur += ls->exps[e].pay_len[w];
        }
        ls->exps[e].slot_used_b = (cur + 127u) & ~127u;
        if (ls->exps[e].slot_used_b > *max_slot_b) *max_slot_b = ls->exps[e].slot_used_b;
    }
    return 1;
}

int ds4_gpu_tier_init(const void *model_map, uint64_t model_size, uint32_t n_layer, uint32_t n_expert,
                      uint32_t total_hot_slots, uint32_t total_ram_slots, uint32_t bounce_slots,
                      uint64_t exp_slot_bytes, int preload_ram_all, const uint8_t *layer_tiers,
                      const uint64_t *blob_offsets, const uint64_t *blob_bytes) {
    cuda_tier_shutdown();
    if (!model_map || n_layer == 0 || n_layer > TIER_MAX_LAYERS || bounce_slots == 0) return 0;
    const double t0 = cuda_wall_sec();
    g_tier.cuda_dev = 0;
    (void)cudaGetDevice(&g_tier.cuda_dev);
    g_tier.n_layer = n_layer;
    g_tier.n_expert = n_expert ? n_expert : 384u;
    g_tier.bounce_slots = bounce_slots;
    const int preload_mode = preload_ram_all;
    g_tier.preload_ram_all = (preload_mode == 1) ? 1 : 0;

    uint64_t max_prefix = 65536ull, max_slot_b = exp_slot_bytes;
    uint32_t max_nexp = g_tier.n_expert, total_exp_all = 0;
    for (uint32_t l = 0; l < n_layer; l++) {
        if (layer_tiers[l] == 0u) continue;
        const uint8_t *hb = (const uint8_t *)model_map + blob_offsets[l];
        if (!tier_parse_layer_blob(l, hb, blob_offsets[l], blob_bytes[l], layer_tiers[l],
                                   &max_prefix, &max_slot_b, &max_nexp)) {
            cuda_tier_shutdown();
            return 0;
        }
        total_exp_all += g_tier.layers[l].n_exp;
    }

    g_tier.hdr_stride = (max_prefix + 255ull) & ~127ull;
    g_tier.slots_base = ((uint64_t)n_layer * g_tier.hdr_stride + 255ull) & ~127ull;
    g_tier.exp_slot_bytes = (max_slot_b + 127ull) & ~127ull;
    const uint64_t est_slot = exp_slot_bytes ? exp_slot_bytes : g_tier.exp_slot_bytes;
    const uint64_t v_budget = (uint64_t)(total_hot_slots + bounce_slots) * est_slot;
    const uint64_t b_bytes = (uint64_t)bounce_slots * g_tier.exp_slot_bytes;
    uint32_t adj_hot = v_budget > b_bytes ? (uint32_t)((v_budget - b_bytes) / g_tier.exp_slot_bytes) : 0u;
    if (adj_hot > total_exp_all) adj_hot = total_exp_all;

    for (int attempt = 0; attempt < 4; attempt++) {
        g_tier.total_hot_slots = adj_hot;
        g_tier.total_vram_slots = adj_hot + bounce_slots;
        g_tier.arena_bytes = g_tier.slots_base + (uint64_t)g_tier.total_vram_slots * g_tier.exp_slot_bytes;
        if (cudaMalloc((void **)&g_tier.vram_arena, (size_t)g_tier.arena_bytes) == cudaSuccess) break;
        (void)cudaGetLastError();
        g_tier.vram_arena = NULL;
        if (adj_hot == 0) break;
        adj_hot = (adj_hot * 4u) / 5u;
    }
    if (!g_tier.vram_arena ||
        cudaMemset(g_tier.vram_arena, 0, (size_t)g_tier.slots_base) != cudaSuccess) {
        fprintf(stderr, "ds4: [tier] 显存全局专家缓存分配失败 (%.2f GiB)\n", (double)g_tier.arena_bytes / 1073741824.0);
        (void)cudaGetLastError(); cuda_tier_shutdown(); return 0;
    }

    uint32_t adj_ram = 0;
    if (g_tier.preload_ram_all) {
        adj_ram = total_exp_all;
    } else if (total_ram_slots > 0) {
        const uint64_t r_budget = (uint64_t)total_ram_slots * est_slot;
        adj_ram = (uint32_t)(r_budget / g_tier.exp_slot_bytes);
        if (adj_ram > total_exp_all) adj_ram = total_exp_all;
    }
    const uint32_t cur_hot = g_tier.total_hot_slots;
    const int preload_excl = (preload_mode == 2 && cur_hot > 0u && adj_ram > 16u &&
        (uint64_t)cur_hot + (uint64_t)adj_ram >= (uint64_t)total_exp_all + 16u) ? 1 : 0;
    g_tier.preload_excl = preload_excl;
    g_tier.total_ram_slots = adj_ram;
    g_tier.ram_pin_budget = (uint64_t)adj_ram * g_tier.exp_slot_bytes;
    g_tier.ram_swap_reserve = adj_ram >= 64u ? 8u : (adj_ram >= 8u ? 2u : 0u);
    if (adj_ram > 0) {
        uint32_t sps = adj_ram <= 256u ? adj_ram : 128u;
        while ((adj_ram + sps - 1u) / sps > TIER_MAX_SLABS) sps *= 2u;
        g_tier.slab_slots = sps;
        g_tier.n_slabs = (adj_ram + sps - 1u) / sps;
        for (uint32_t i = 0; i < g_tier.n_slabs; i++) {
            const uint32_t rem = adj_ram - i * sps;
            g_tier.slabs[i].n_slots = rem < sps ? rem : sps;
            g_tier.slabs[i].bytes = (size_t)g_tier.slabs[i].n_slots * (size_t)g_tier.exp_slot_bytes;
        }
        g_tier.ram_slots = (tier_ram_entry *)malloc((size_t)adj_ram * sizeof(tier_ram_entry));
        g_tier.ram_free = (uint32_t *)malloc((size_t)adj_ram * sizeof(uint32_t));
        if (!g_tier.ram_slots || !g_tier.ram_free) { cuda_tier_shutdown(); return 0; }
        for (uint32_t i = 0; i < adj_ram; i++) {
            g_tier.ram_slots[i] = (tier_ram_entry){ -1, -1, 0u, 0u, 0u };
            g_tier.ram_free[i] = adj_ram - 1u - i;
        }
        g_tier.n_ram_free = g_tier.preload_ram_all ? 0u : adj_ram;
    }

    g_tier.vram_slots = (tier_vram_entry *)malloc((size_t)g_tier.total_vram_slots * sizeof(tier_vram_entry));
    g_tier.vram_free = (uint32_t *)malloc((size_t)g_tier.total_vram_slots * sizeof(uint32_t));
    if (!g_tier.vram_slots || !g_tier.vram_free) { cuda_tier_shutdown(); return 0; }
    for (uint32_t i = 0; i < g_tier.total_vram_slots; i++) {
        g_tier.vram_slots[i] = (tier_vram_entry){ -1, -1, 0u, 0u, 0u };
        g_tier.vram_free[i] = g_tier.total_vram_slots - 1u - i;
    }
    g_tier.n_vram_free = g_tier.total_vram_slots;

    g_tier.layer_tab_stride_u64 = ((uint64_t)max_nexp * 3u + 15ull) & ~15ull;
    if (cudaHostAlloc((void **)&g_tier.pinned_slot_pool,
                      (size_t)n_layer * (size_t)g_tier.layer_tab_stride_u64 * sizeof(uint64_t),
                      cudaHostAllocPortable) != cudaSuccess ||
        cudaStreamCreateWithFlags(&g_tier.h2d_st, cudaStreamNonBlocking) != cudaSuccess ||
        cudaStreamCreateWithFlags(&g_tier.d2h_st, cudaStreamNonBlocking) != cudaSuccess ||
        cudaEventCreateWithFlags(&g_tier.h2d_ev, cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&g_tier.d2h_ev, cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&g_tier.comp_done_ev, cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&g_tier.pipe_h2d_ev[0], cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&g_tier.pipe_h2d_ev[1], cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&g_tier.pipe_comp_ev[0], cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&g_tier.pipe_comp_ev[1], cudaEventDisableTiming) != cudaSuccess) {
        (void)cudaGetLastError(); cuda_tier_shutdown(); return 0;
    }

    for (uint32_t l = 0; l < n_layer; l++) {
        tier_layer_state *ls = &g_tier.layers[l];
        if (ls->tier == 0u) continue;
        ls->pinned_slot_tab = g_tier.pinned_slot_pool + (size_t)l * (size_t)g_tier.layer_tab_stride_u64;
        uint8_t *vblob = g_tier.vram_arena + (uint64_t)l * g_tier.hdr_stride;
        if (cudaMemcpy(vblob, ls->host_blob, (size_t)ls->prefix_bytes, cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemset(vblob + 16u, 0, (size_t)ls->n_exp * 24u) != cudaSuccess) {
            (void)cudaGetLastError(); cuda_tier_shutdown(); return 0;
        }
        /* 预建 g_vqp_hdr[l]: 写入 128B 位流对齐相对偏移, 免运行期 GPU 抄头且直接激活 vqs 张量核快路 */
        free(g_vqp_hdr[l]); g_vqp_hdr[l] = NULL; g_vqs_fit[l].blob = NULL;
        vqp_slot_hdr *tab = (vqp_slot_hdr *)calloc((size_t)ls->n_exp * 3u, sizeof(vqp_slot_hdr));
        if (!tab) { cuda_tier_shutdown(); return 0; }
        uint32_t nb = 0; while ((1u << nb) < ls->nc) nb++; if (nb < 1u) nb = 1u;
        for (uint32_t e = 0; e < ls->n_exp; e++) {
            for (uint32_t w = 0; w < 3u; w++) {
                if (!ls->exps[e].pay_len[w]) continue;
                tab[(size_t)e * 3u + w].off = g_tier.slots_base + ls->exps[e].rel_off[w];
                tab[(size_t)e * 3u + w].dim = 8u;
                tab[(size_t)e * 3u + w].nc = ls->nc;
                tab[(size_t)e * 3u + w].nbit = nb;
            }
        }
        g_vqp_hdr[l] = tab;
    }

    g_tier.n_dma_slots = max_nexp < TIER_DMA_SLOTS ? max_nexp : TIER_DMA_SLOTS;
    for (uint32_t i = 0; i < g_tier.n_dma_slots; i++) {
        if (cudaHostAlloc((void **)&g_tier.pinned_dma[i], (size_t)g_tier.exp_slot_bytes, cudaHostAllocPortable) != cudaSuccess) {
            (void)cudaGetLastError(); cuda_tier_shutdown(); return 0;
        }
    }
    if (cudaHostAlloc((void **)&g_tier.pinned_sel, 8192u * sizeof(int32_t), cudaHostAllocPortable) != cudaSuccess ||
        cudaHostAlloc((void **)&g_tier.patch_h, TIER_MAX_BATCH * sizeof(tier_slot_patch), cudaHostAllocPortable) != cudaSuccess ||
        cudaMalloc((void **)&g_tier.patch_d, TIER_MAX_BATCH * sizeof(tier_slot_patch)) != cudaSuccess ||
        cudaHostAlloc((void **)&g_tier.dec_sel_h[0], 64u * sizeof(int32_t), cudaHostAllocPortable) != cudaSuccess ||
        cudaHostAlloc((void **)&g_tier.dec_sel_h[1], 64u * sizeof(int32_t), cudaHostAllocPortable) != cudaSuccess ||
        cudaMalloc((void **)&g_tier.dec_sel_d[0], 64u * sizeof(int32_t)) != cudaSuccess ||
        cudaMalloc((void **)&g_tier.dec_sel_d[1], 64u * sizeof(int32_t)) != cudaSuccess ||
        !tier_pool_start(g_tier.exp_slot_bytes)) {
        (void)cudaGetLastError(); cuda_tier_shutdown(); return 0;
    }

    std::vector<tier_fetch_job> init_jobs(max_nexp);
    uint32_t pre_rs = 0, active_layers = 0, active_idx = 0;
    for (uint32_t l = 0; l < n_layer; l++) if (g_tier.layers[l].tier != 0u) active_layers++;
    for (uint32_t l = 0; l < n_layer; l++) {
        tier_layer_state *ls = &g_tier.layers[l];
        if (ls->tier == 0u) continue;
        if (g_tier.preload_ram_all) {
            (void)madvise((void *)ls->host_blob, (size_t)ls->file_blob_bytes, MADV_SEQUENTIAL);
            for (uint32_t e = 0; e < ls->n_exp; e++) {
                const uint32_t rs = pre_rs++;
                uint8_t *dst = tier_ram_slot_ptr(rs, 1, NULL);
                if (!dst) { cuda_tier_shutdown(); return 0; }
                ls->exp_to_ram[e] = (int32_t)rs;
                g_tier.ram_slots[rs] = (tier_ram_entry){ (int16_t)l, (int16_t)e, 1u, 1u, 0u };
                g_tier.ram_used_cnt++;
                init_jobs[e] = (tier_fetch_job){ l, e, dst, (int32_t)rs, 0u, 1, 0, 0, -1, 0, 0u, 0ull, 0ull };
            }
            if (!tier_pool_run(init_jobs.data(), ls->n_exp)) { cuda_tier_shutdown(); return 0; }
        } else if (preload_excl) {
            const uint32_t rem_active = active_layers - active_idx;
            const uint32_t v_need = g_tier.total_hot_slots > g_tier.vram_hot_used
                ? (g_tier.total_hot_slots - g_tier.vram_hot_used) : 0u;
            uint32_t v_q = rem_active ? (v_need / rem_active) : 0u;
            if (active_idx < (rem_active ? (v_need % rem_active) : 0u) && v_q < v_need) v_q++;
            if (v_q > ls->n_exp) v_q = ls->n_exp;
            if (v_q > v_need) v_q = v_need;
            active_idx++;

            for (uint32_t k = 0; k < v_q;) {
                const uint32_t chunk = (v_q - k) > g_tier.n_dma_slots ? g_tier.n_dma_slots : (v_q - k);
                for (uint32_t j = 0; j < chunk; j++) {
                    init_jobs[j] = (tier_fetch_job){ l, k + j, g_tier.pinned_dma[j], -1, 0u, 0, 0, 0, -1, 0, 0u, 0ull, 0ull };
                }
                if (!tier_pool_run(init_jobs.data(), chunk)) { cuda_tier_shutdown(); return 0; }
                for (uint32_t j = 0; j < chunk; j++) {
                    const uint32_t e = k + j;
                    const int32_t vs = tier_vram_pop_free();
                    if (vs < 0) { cuda_tier_shutdown(); return 0; }
                    uint8_t *dv = g_tier.vram_arena + g_tier.slots_base + (uint64_t)vs * g_tier.exp_slot_bytes;
                    if (cudaMemcpyAsync(dv, g_tier.pinned_dma[j], ls->exps[e].slot_used_b,
                                        cudaMemcpyHostToDevice, g_tier.h2d_st) != cudaSuccess) {
                        (void)cudaGetLastError(); cuda_tier_shutdown(); return 0;
                    }
                    ls->exp_to_vram[e] = vs;
                    g_tier.vram_slots[vs] = (tier_vram_entry){ (int16_t)l, (int16_t)e, 0u, 0u, 0u };
                    g_tier.vram_hot_used++;
                    tier_set_slot_offsets(ls, l, e, (uint32_t)vs);
                }
                if (cudaStreamSynchronize(g_tier.h2d_st) != cudaSuccess) {
                    (void)cudaGetLastError(); cuda_tier_shutdown(); return 0;
                }
                k += chunk;
            }
            if (ls->slot_tab_dirty) {
                uint8_t *vblob = g_tier.vram_arena + (uint64_t)l * g_tier.hdr_stride;
                memcpy(ls->pinned_slot_tab, ls->slot_tab, (size_t)ls->n_exp * 24u);
                if (cudaMemcpy(vblob + 16u, ls->pinned_slot_tab, (size_t)ls->n_exp * 24u, cudaMemcpyHostToDevice) != cudaSuccess) {
                    (void)cudaGetLastError(); cuda_tier_shutdown(); return 0;
                }
                ls->slot_tab_dirty = 0;
            }
            uint32_t rn = 0;
            for (uint32_t e = v_q; e < ls->n_exp; e++) {
                const int32_t rs = tier_ram_pop_free();
                if (rs < 0) { cuda_tier_shutdown(); return 0; }
                uint8_t *dst = tier_ram_slot_ptr((uint32_t)rs, 1, NULL);
                if (!dst) { cuda_tier_shutdown(); return 0; }
                ls->exp_to_ram[e] = rs;
                g_tier.ram_slots[rs] = (tier_ram_entry){ (int16_t)l, (int16_t)e, 0u, 0u, 0u };
                g_tier.ram_used_cnt++;
                init_jobs[rn++] = (tier_fetch_job){ l, e, dst, rs, 0u, 0, 0, 0, -1, 0, 0u, 0ull, 0ull };
            }
            if (rn > 0u && !tier_pool_run(init_jobs.data(), rn)) { cuda_tier_shutdown(); return 0; }
            if ((active_idx % 10u) == 0u || active_idx == active_layers) {
                fprintf(stderr, "ds4: [tier] 排他全量预装进度 %u/%u 层 (%.1fs, L1=%u L2=%u)\n",
                        active_idx, active_layers, cuda_wall_sec() - t0, g_tier.vram_hot_used, g_tier.ram_used_cnt);
            }
        }
        cuda_model_discard_source_pages(model_map, model_size, ls->file_blob_off, ls->file_blob_bytes);
        cuda_model_drop_file_pages(ls->file_blob_off, ls->file_blob_bytes);
    }
    cuda_model_drop_file_pages(0ull, model_size);
    /* 启动期一次性完成 L2 slab 预分配与 cudaHostRegister 锁页, 彻底消灭运行期驱动全局互斥锁争用 */
    if (g_tier.n_slabs > 0u) {
        const double tp0 = cuda_wall_sec();
        const uint64_t margin = g_tier.ram_pin_budget >= (4ull << 30) ? (3584ull << 20) : (128ull << 20);
        for (uint32_t si = 0; si < g_tier.n_slabs; si++) {
            if (__atomic_load_n(&g_tier.ram_pin_disabled, __ATOMIC_RELAXED)) break;
            tier_ram_slab *s = &g_tier.slabs[si];
            if (!__atomic_load_n(&s->ready, __ATOMIC_ACQUIRE)) {
                uint8_t *base = NULL; int pinned = 0;
                tier_alloc_slab_body(si, 1, &base, &pinned);
                s->base = base;
                s->pinned = pinned;
                if (base) g_tier.ram_bytes_alloc += s->bytes;
                if (pinned) { g_tier.ram_bytes_pinned += s->bytes; g_tier.init_slabs_pinned++; }
                __atomic_store_n(&s->ready, base ? 1 : 0, __ATOMIC_RELEASE);
                if (!base || !pinned) {
                    __atomic_store_n(&g_tier.ram_pin_disabled, 1, __ATOMIC_RELAXED);
                    break;
                }
            } else {
                if (!s->base || s->pinned) continue;
                const uint64_t avail = tier_host_mem_avail();
                if (g_tier.ram_bytes_pinned + s->bytes <= g_tier.ram_pin_budget &&
                    (avail == 0ull || avail > margin + (64ull << 20)) &&
                    cudaHostRegister(s->base, s->bytes, cudaHostRegisterDefault) == cudaSuccess) {
                    s->pinned = 1;
                    g_tier.ram_bytes_pinned += s->bytes;
                    g_tier.init_slabs_pinned++;
                } else {
                    (void)cudaGetLastError();
                    __atomic_store_n(&g_tier.ram_pin_disabled, 1, __ATOMIC_RELAXED);
                    break;
                }
            }
        }
        g_tier.prof_pin_ms += (cuda_wall_sec() - tp0) * 1e3;
    }

    g_tier.active = 1;
    fprintf(stderr,
            "ds4: [tier] Strata 全局专家池就绪 (%.2fs): VRAM L1 %.2f GiB(热槽 %u + 周转 %u, 槽宽 %.2f MiB) | "
            "RAM L2 %u 槽(上限 %.2f GiB, %s) | SSD L3 %s\n",
            cuda_wall_sec() - t0, (double)g_tier.arena_bytes / 1073741824.0,
            g_tier.total_hot_slots, g_tier.bounce_slots, (double)g_tier.exp_slot_bytes / 1048576.0,
            g_tier.total_ram_slots, (double)g_tier.total_ram_slots * (double)g_tier.exp_slot_bytes / 1073741824.0,
            g_tier.preload_ram_all ? "全量预装·锁页" : (preload_excl ? "排他全量预装·锁页" : "排他按需+启动大页预锁页"),
            (g_tier.preload_ram_all || preload_excl) ? "关闭(0 盘读)"
                                                     : (g_model_direct_fd >= 0 ? "直拷双条带O_DIRECT+零阻塞DMA" : "pread+DONTNEED+流式H2D"));
    return 1;
}
