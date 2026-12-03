/* cuda_tier_prefetch.inc.cu — Strata v4 MoE 执行入口、路由回传采样、VSP 补丁同步与关闭账本。 */

static void tier_apply_vsp_one_rec(const tier_layer_state *ls, uint32_t e, const vq_prec &rc,
                                   uint32_t IN, uint32_t MID, uint32_t OUT, uint8_t *slot_buf) {
    const uint32_t which = rc.ew >> 16, code = rc.code & 0xffffu;
    if (which >= 3u || !ls->exps[e].pay_len[which]) return;
    const uint32_t R = which == 2u ? OUT : MID, C = which == 2u ? MID : IN;
    uint8_t *pay = slot_buf + ls->exps[e].rel_off[which];
    uint32_t flags = 0; memcpy(&flags, pay + 16, 4);
    const uint32_t nidx_row = C / 8u, mrow = (nidx_row * 12u + 7u) / 8u;
    uint8_t *gr = pay + 32, *ix = gr + (size_t)R * 2u, *ex = (flags & 2u) ? ix + (size_t)R * mrow : NULL;
    if (rc.row >= R || rc.j >= nidx_row || (code >= 4096u && !ex)) return;
    uint8_t *rowp = ix + (((uint64_t)rc.row * nidx_row * 12u) >> 3);
    const uint32_t bit = rc.j * 12u, b0 = bit >> 3, b1 = (bit + 11u) >> 3, v = code & 0xfffu;
    for (uint32_t b = b0; b <= b1; b++) {
        const uint32_t lo = bit > 8u * b ? bit : 8u * b, hi = bit + 12u < 8u * b + 8u ? bit + 12u : 8u * b + 8u, nb = hi - lo;
        vs_host_set_bits(rowp + b, ((1u << nb) - 1u) << (lo - 8u * b), ((v >> (lo - bit)) & ((1u << nb) - 1u)) << (lo - 8u * b));
    }
    if (ex) vs_host_set_bits(ex + (size_t)rc.row * ((nidx_row + 7u) >> 3) + (rc.j >> 3),
                             1u << (rc.j & 7u), ((code >> 12) & 1u) << (rc.j & 7u));
}

static void tier_apply_vsp_expert(const tier_layer_state *ls, uint32_t e, uint8_t *slot_buf) {
    if (!g_vsp_n) return;
    for (uint32_t s = 0; s < g_vsp_n; s++) {
        if (g_vsp[s].host != ls->host_blob) continue;
        for (uint32_t i = 0; i < g_vsp[s].n; i++)
            if ((g_vsp[s].recs[i].ew & 0xffffu) == e)
                tier_apply_vsp_one_rec(ls, e, g_vsp[s].recs[i], g_vsp[s].IN, g_vsp[s].MID, g_vsp[s].OUT, slot_buf);
    }
}

static void cuda_tier_on_vsp_patch(const uint8_t *hb, const vq_prec *recs, uint32_t n, uint32_t IN, uint32_t MID, uint32_t OUT) {
    if (!g_tier.active || !hb || !recs || !n) return;
    for (uint32_t l = 0; l < g_tier.n_layer; l++) {
        tier_layer_state *ls = &g_tier.layers[l];
        if (ls->tier == 0u || ls->host_blob != hb) continue;
        for (uint32_t i = 0; i < n; i++) {
            const uint32_t e = recs[i].ew & 0xffffu;
            if (e >= ls->n_exp) continue;
            if (ls->exp_to_ram[e] >= 0) {
                uint8_t *rp = tier_ram_slot_ptr((uint32_t)ls->exp_to_ram[e], 0, NULL);
                if (rp) tier_apply_vsp_one_rec(ls, e, recs[i], IN, MID, OUT, rp);
            }
            const int32_t vs = ls->exp_to_vram[e];
            if (vs >= 0 && (uint32_t)vs < g_tier.total_vram_slots) {
                tier_vram_push_free((uint32_t)vs);
                if (g_tier.vram_hot_used > 0u) g_tier.vram_hot_used--;
                ls->exp_to_vram[e] = -1;
                ls->slot_tab[(size_t)e * 3u + 0u] = ls->slot_tab[(size_t)e * 3u + 1u] = ls->slot_tab[(size_t)e * 3u + 2u] = 0;
                ls->slot_tab_dirty = 1;
            }
        }
    }
}

void ds4_gpu_tier_prefetch(uint32_t layer, const ds4_gpu_tensor *selected, const ds4_gpu_tensor *weights,
                           uint32_t n_total_expert, uint32_t n_expert_used) {
    (void)layer; (void)selected; (void)weights; (void)n_total_expert; (void)n_expert_used;
}

static int cuda_tier_routed_moe(ds4_gpu_tensor *out, uint32_t in_dim, uint32_t mid_dim, uint32_t out_dim,
                                const ds4_gpu_tensor *selected, const ds4_gpu_tensor *weights,
                                uint32_t n_total_expert, uint32_t n_expert_used, float clamp,
                                const ds4_gpu_tensor *x, uint32_t layer, uint32_t n_tok) {
    tier_layer_state *ls = &g_tier.layers[layer];
    const uint8_t *vblob = g_tier.vram_arena + (uint64_t)layer * g_tier.hdr_stride;
    cudaStream_t st = g_cur_stream ? g_cur_stream : cudaStreamPerThread;
    const uint64_t npair = (uint64_t)n_tok * n_expert_used;

    if (n_tok <= V41_GEMV_MAX_TOK && (!out || n_tok == 1u || npair <= g_tier.bounce_slots || !g_cublas_ready)) {
        const double tsel0 = cuda_wall_sec();
        if (cudaMemcpyAsync(g_tier.pinned_sel, selected->ptr, (size_t)npair * sizeof(int32_t), cudaMemcpyDeviceToHost, st) != cudaSuccess ||
            cudaStreamSynchronize(st) != cudaSuccess) {
            (void)cudaGetLastError(); return 0;
        }
        g_tier.prof_sel_ms += (cuda_wall_sec() - tsel0) * 1e3;
        uint32_t uniq[64], n_uniq = 0;
        for (uint64_t k = 0; k < npair; k++) {
            const int32_t sv = g_tier.pinned_sel[k];
            if (sv < 0 || (uint32_t)sv >= n_total_expert) continue;
            const uint32_t e = (uint32_t)sv;
            uint32_t p = 0;
            while (p < n_uniq && uniq[p] < e) p++;
            if (p < n_uniq && uniq[p] == e) continue;
            for (uint32_t q = n_uniq; q > p; q--) uniq[q] = uniq[q - 1u];
            uniq[p] = e;
            n_uniq++;
        }
        if (!out) {
            const int ov = tier_decode_overlapped(layer, in_dim, mid_dim, out_dim, n_expert_used, clamp, weights, x, n_tok, npair, st);
            if (ov != 0) return ov > 0 ? 1 : 0;
        }
        if (!tier_stage_batch(layer, uniq, n_uniq, 1, 1, NULL, NULL, st)) return 0;
        const int ok = v41_vq_fused_moe(out ? (float *)out->ptr : NULL, vblob, in_dim, mid_dim, out_dim,
                                        (const int32_t *)selected->ptr, (const float *)weights->ptr, n_expert_used,
                                        clamp, (const float *)x->ptr, n_tok, ls->nc, layer < 64u ? g_v41_gr[layer] : NULL, ls->ver);
        if (ok && cudaEventRecord(g_tier.comp_done_ev, st) == cudaSuccess) g_tier.comp_ev_pending = 1;
        return ok;
    }

    if (!g_cublas_ready) return 0;
    int32_t *sel_h = npair <= 8192u ? g_tier.pinned_sel : (int32_t *)malloc((size_t)npair * sizeof(int32_t));
    if (!tier_grow_pinned((void **)&g_tier.pf_perm_h, &g_tier.pf_perm_cap, npair, sizeof(int32_t)) ||
        !tier_grow_pinned((void **)&g_tier.pf_inv_h, &g_tier.pf_inv_cap, npair, sizeof(int32_t))) {
        if (sel_h && sel_h != g_tier.pinned_sel) free(sel_h);
        return 0;
    }
    int32_t *perm_h = g_tier.pf_perm_h;
    int32_t *inv_h = g_tier.pf_inv_h;
    uint32_t *cnt = (uint32_t *)calloc(n_total_expert, sizeof(uint32_t));
    uint32_t *cnt_sub = (uint32_t *)calloc(n_total_expert, sizeof(uint32_t));
    uint32_t *off = (uint32_t *)malloc(((size_t)n_total_expert + 1u) * sizeof(uint32_t));
    uint32_t *cur = (uint32_t *)malloc((size_t)n_total_expert * sizeof(uint32_t));
    int ok = 0;
    do {
        if (!sel_h || !perm_h || !inv_h || !cnt || !cnt_sub || !off || !cur) break;
        const double tsel0 = cuda_wall_sec();
        if (cudaMemcpyAsync(sel_h, selected->ptr, (size_t)npair * sizeof(int32_t), cudaMemcpyDeviceToHost, st) != cudaSuccess ||
            cudaStreamSynchronize(st) != cudaSuccess) { (void)cudaGetLastError(); break; }
        g_tier.prof_sel_ms += (cuda_wall_sec() - tsel0) * 1e3;
        for (uint64_t k = 0; k < npair; k++) {
            const int32_t e = sel_h[k];
            if (e >= 0 && (uint32_t)e < n_total_expert) cnt[e]++;
        }
        off[0] = 0;
        for (uint32_t e = 0; e < n_total_expert; e++) off[e + 1u] = off[e] + cnt[e];
        const uint32_t nvalid = off[n_total_expert];
        if (nvalid == 0) { ok = cudaMemsetAsync(out->ptr, 0, (size_t)n_tok * out_dim * sizeof(float), st) == cudaSuccess; break; }
        memcpy(cur, off, (size_t)n_total_expert * sizeof(uint32_t));
        for (uint64_t k = 0; k < npair; k++) {
            const int32_t e = sel_h[k];
            if (e < 0 || (uint32_t)e >= n_total_expert) { inv_h[k] = -1; continue; }
            const uint32_t pos = cur[e]++;
            perm_h[pos] = (int32_t)k; inv_h[k] = (int32_t)pos;
        }
        if (!vqp_grow((void **)&g_vqp.ys, &g_vqp.ys_cap, ((uint64_t)nvalid + 2048u) * out_dim, sizeof(float), "ys") ||
            !vqp_grow((void **)&g_vqp.perm, &g_vqp.perm_cap, nvalid, sizeof(int32_t), "perm") ||
            !vqp_grow((void **)&g_vqp.inv, &g_vqp.inv_cap, npair, sizeof(int32_t), "inv")) break;
        if (cudaMemcpyAsync(g_vqp.perm, perm_h, (size_t)nvalid * sizeof(int32_t), cudaMemcpyHostToDevice, st) != cudaSuccess ||
            cudaMemcpyAsync(g_vqp.inv, inv_h, (size_t)npair * sizeof(int32_t), cudaMemcpyHostToDevice, st) != cudaSuccess) {
            (void)cudaGetLastError(); break;
        }

        const int pipe_rc = tier_prefill_pipelined(layer, cnt, off, n_total_expert, nvalid,
                                                   in_dim, mid_dim, out_dim, clamp,
                                                   (const float *)x->ptr, g_vqp.perm, n_expert_used, st);
        if (pipe_rc < 0) break;
        if (pipe_rc == 0) {
            uint32_t act[512], n_act = 0;
            uint32_t free_hot = g_tier.total_hot_slots > g_tier.vram_hot_used ? (g_tier.total_hot_slots - g_tier.vram_hot_used) : 0u;
            const uint32_t layer_cap = g_tier.n_layer ? (g_tier.total_hot_slots / g_tier.n_layer) : 0u;
            const uint32_t max_prewarm = layer_cap > 4u ? layer_cap : 4u;
            if (free_hot > max_prewarm) free_hot = max_prewarm;
            uint32_t stage_hot_budget = free_hot;
            for (uint32_t e = 0; e < n_total_expert; e++) if (cnt[e]) act[n_act++] = e;
            if (free_hot > 0 && n_act > 1u)
                std::sort(act, act + n_act, [&](uint32_t a, uint32_t b) { return cnt[a] != cnt[b] ? cnt[a] > cnt[b] : a < b; });

            int sub_ok = 1;
            uint32_t idx = 0, batch_id = 0;
            while (idx < n_act) {
                if (batch_id > 0 && cudaStreamSynchronize(st) != cudaSuccess) { (void)cudaGetLastError(); sub_ok = 0; break; }
                batch_id++;
                uint32_t sub_exps[512], n_sub = 0, cold_used = 0;
                while (idx < n_act) {
                    const uint32_t e = act[idx];
                    const bool is_hot_or_warm = (ls->exp_to_vram[e] >= 0) || (free_hot > 0);
                    if (!is_hot_or_warm && cold_used >= g_tier.bounce_slots) break;
                    if (ls->exp_to_vram[e] < 0) { if (free_hot > 0) free_hot--; else cold_used++; }
                    sub_exps[n_sub++] = e; idx++;
                }
                if (!tier_stage_batch(layer, sub_exps, n_sub, 0, 1, &stage_hot_budget, cnt, st)) { sub_ok = 0; break; }
                memset(cnt_sub, 0, (size_t)n_total_expert * sizeof(uint32_t));
                for (uint32_t j = 0; j < n_sub; j++) cnt_sub[sub_exps[j]] = cnt[sub_exps[j]];
                if (!vqp_fused_run(vblob, cnt_sub, off, n_total_expert, nvalid, in_dim, mid_dim, out_dim,
                                   ls->nc, clamp, (const float *)x->ptr, g_vqp.perm, n_expert_used, layer, ls->ver)) {
                    sub_ok = 0; break;
                }
                if (cudaEventRecord(g_tier.comp_done_ev, st) == cudaSuccess) g_tier.comp_ev_pending = 1;
            }
            if (!sub_ok) break;
        }
        vqp_reduce_kernel<<<dim3((out_dim + 255u) / 256u, n_tok, 1), 256, 0, st>>>(
            (float *)out->ptr, g_vqp.ys, g_vqp.inv, (const float *)weights->ptr, n_expert_used, out_dim);
        ok = cuda_ok(cudaGetLastError(), "vq prefill tier reduce");
        if (ok) {
            g_vqp_last_tok = n_tok; g_vqp_last_used = n_expert_used; g_vqp_last_out = out_dim;
            if (cudaEventRecord(g_tier.comp_done_ev, st) == cudaSuccess) g_tier.comp_ev_pending = 1;
        }
    } while (0);
    if (sel_h && sel_h != g_tier.pinned_sel) free(sel_h);
    free(cnt); free(cnt_sub); free(off); free(cur);
    return ok;
}

static void cuda_tier_shutdown(void) {
    if (g_tier.active) {
        (void)tier_poll_or_sync_d2h(1);
    }
    if (g_tier.active && (g_tier.vram_hits + g_tier.ram_hits + g_tier.ssd_hits) > 0) {
        fprintf(stderr,
                "ds4: [tier] 运行汇总: VRAM命中 %llu | RAM命中 %llu | SSD读取 %llu | "
                "L1用槽 %u/%u | L2用槽 %u/%u (锁页 %.2f/%.2f GiB)\n",
                (unsigned long long)g_tier.vram_hits, (unsigned long long)g_tier.ram_hits,
                (unsigned long long)g_tier.ssd_hits, g_tier.vram_hot_used, g_tier.total_hot_slots,
                g_tier.ram_used_cnt, g_tier.total_ram_slots,
                (double)g_tier.ram_bytes_pinned / 1073741824.0, (double)g_tier.ram_bytes_alloc / 1073741824.0);
        fprintf(stderr,
                "ds4: [tier] 耗时账本: sel_sync=%.1fms ssd=%.1fms h2d_sub=%.1fms pin_init=%.1fms sync=%.1fms | "
                "L1回迁=%llu L1拒收=%llu L2拒收=%llu | 启动预锁页slab=%llu\n",
                g_tier.prof_sel_ms, g_tier.prof_ssd_ms, g_tier.prof_h2d_ms, g_tier.prof_pin_ms, g_tier.prof_sync_ms,
                (unsigned long long)g_tier.l1_demotions, (unsigned long long)g_tier.l1_admit_rejects,
                (unsigned long long)g_tier.l2_admit_rejects, (unsigned long long)g_tier.init_slabs_pinned);
    }
    if (g_tier.pool_up) {
        pthread_mutex_lock(&g_tier.mu); g_tier.pool_stop = 1; pthread_cond_broadcast(&g_tier.cv_work); pthread_mutex_unlock(&g_tier.mu);
        for (uint32_t i = 0; i < TIER_IO_WORKERS; i++) {
            if (g_tier.workers[i].started) pthread_join(g_tier.workers[i].th, NULL);
            free(g_tier.workers[i].io_buf); g_tier.workers[i].io_buf = NULL; g_tier.workers[i].started = 0;
        }
        pthread_mutex_destroy(&g_tier.mu); pthread_cond_destroy(&g_tier.cv_work);
        pthread_cond_destroy(&g_tier.cv_done); pthread_cond_destroy(&g_tier.cv_step);
        g_tier.pool_up = 0;
    }
    if (g_tier.h2d_ev) (void)cudaEventDestroy(g_tier.h2d_ev);
    if (g_tier.d2h_ev) (void)cudaEventDestroy(g_tier.d2h_ev);
    if (g_tier.comp_done_ev) (void)cudaEventDestroy(g_tier.comp_done_ev);
    for (int b = 0; b < 2; b++) {
        if (g_tier.pipe_h2d_ev[b]) (void)cudaEventDestroy(g_tier.pipe_h2d_ev[b]);
        if (g_tier.pipe_comp_ev[b]) (void)cudaEventDestroy(g_tier.pipe_comp_ev[b]);
        if (g_tier.dec_sel_h[b]) (void)cudaFreeHost(g_tier.dec_sel_h[b]);
        if (g_tier.dec_sel_d[b]) (void)cudaFree(g_tier.dec_sel_d[b]);
    }
    if (g_tier.patch_h) (void)cudaFreeHost(g_tier.patch_h);
    if (g_tier.patch_d) (void)cudaFree(g_tier.patch_d);
    if (g_tier.pf_perm_h) (void)cudaFreeHost(g_tier.pf_perm_h);
    if (g_tier.pf_inv_h) (void)cudaFreeHost(g_tier.pf_inv_h);
    if (g_tier.pf_items_h) (void)cudaFreeHost(g_tier.pf_items_h);
    if (g_tier.h2d_st) (void)cudaStreamDestroy(g_tier.h2d_st);
    if (g_tier.d2h_st) (void)cudaStreamDestroy(g_tier.d2h_st);
    if (g_tier.vram_arena) { (void)cudaFree(g_tier.vram_arena); g_tier.vram_arena = NULL; }
    for (uint32_t i = 0; i < g_tier.n_slabs; i++) {
        if (g_tier.slabs[i].base) { if (g_tier.slabs[i].pinned) (void)cudaHostUnregister(g_tier.slabs[i].base); free(g_tier.slabs[i].base); }
    }
    for (uint32_t i = 0; i < TIER_DMA_SLOTS; i++) if (g_tier.pinned_dma[i]) (void)cudaFreeHost(g_tier.pinned_dma[i]);
    if (g_tier.pinned_slot_pool) (void)cudaFreeHost(g_tier.pinned_slot_pool);
    if (g_tier.pinned_sel) (void)cudaFreeHost(g_tier.pinned_sel);
    free(g_tier.vram_slots); free(g_tier.vram_free); free(g_tier.ram_slots); free(g_tier.ram_free);
    for (uint32_t l = 0; l < TIER_MAX_LAYERS; l++) {
        tier_layer_state *ls = &g_tier.layers[l];
        free(ls->exps); free(ls->exp_score); free(ls->exp_to_vram); free(ls->exp_to_ram); free(ls->slot_tab);
    }
    memset(&g_tier, 0, sizeof g_tier);
}
