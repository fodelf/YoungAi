/* cuda_tier_pipe.inc.cu — Strata v6 预填双缓冲乒乓流式流水线与解码 L1/L2 异步计算掩盖执行器。 */

__global__ static void tier_patch_slottab_kernel(uint64_t *slot_tab_dev, const tier_slot_patch *patches, uint32_t n) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const uint32_t e = patches[i].exp_id;
    slot_tab_dev[(size_t)e * 3u + 0u] = patches[i].off[0];
    slot_tab_dev[(size_t)e * 3u + 1u] = patches[i].off[1];
    slot_tab_dev[(size_t)e * 3u + 2u] = patches[i].off[2];
}

static inline void tier_fill_patch(tier_slot_patch *p, const tier_layer_state *ls, uint32_t layer, uint32_t e, uint32_t arena_slot) {
    p->exp_id = e;
    p->_pad = 0u;
    const uint64_t slot_abs = g_tier.slots_base + (uint64_t)arena_slot * g_tier.exp_slot_bytes;
    const uint64_t vblob_abs = (uint64_t)layer * g_tier.hdr_stride;
    for (int w = 0; w < 3; w++)
        p->off[w] = ls->exps[e].pay_len[w] ? (slot_abs - vblob_abs + ls->exps[e].rel_off[w]) : 0ull;
}

static int tier_grow_pinned(void **ptr, uint64_t *cap, uint64_t need, size_t elem_sz) {
    if (need <= *cap) return 1;
    uint64_t nc = *cap ? *cap : 256ull;
    while (nc < need) nc *= 2ull;
    void *np = NULL;
    if (cudaHostAlloc(&np, (size_t)nc * elem_sz, cudaHostAllocPortable) != cudaSuccess) {
        (void)cudaGetLastError();
        return 0;
    }
    if (*ptr) (void)cudaFreeHost(*ptr);
    *ptr = np;
    *cap = nc;
    return 1;
}

static int tier_sync_dirty_slottab_head(tier_layer_state *ls, uint8_t *vblob, cudaStream_t compute_st) {
    if (!ls->slot_tab_dirty) return 1;
    memcpy(ls->pinned_slot_tab, ls->slot_tab, (size_t)ls->n_exp * 24u);
    if (cudaMemcpyAsync(vblob + 16u, ls->pinned_slot_tab, (size_t)ls->n_exp * 24u, cudaMemcpyHostToDevice, g_tier.h2d_st) != cudaSuccess ||
        cudaEventRecord(g_tier.pipe_h2d_ev[1], g_tier.h2d_st) != cudaSuccess ||
        cudaStreamWaitEvent(compute_st, g_tier.pipe_h2d_ev[1], 0) != cudaSuccess) {
        (void)cudaGetLastError();
        return 0;
    }
    ls->slot_tab_dirty = 0;
    return 1;
}

/* 异步驱逐 L1 受害者回 L2(排他模式下用 d2h_st 搬回锁页 RAM)并返回一个可供写的新 L1 槽。 */
static int tier_pipe_try_promote(uint32_t layer, uint32_t e, int32_t rs, int cold_only, uint16_t prev_sc, uint32_t hyst,
                                 uint32_t *dem_cnt, int32_t *out_vslot, int32_t *out_zero_oe) {
    if (out_zero_oe) *out_zero_oe = -1;
    if (g_tier.total_hot_slots == 0u) return 0;
    tier_layer_state *ls = &g_tier.layers[layer];
    int32_t dst_slot = -1;
    int promoted = 0;

    if (g_tier.vram_hot_used < g_tier.total_hot_slots) {
        dst_slot = tier_vram_pop_free();
        if (dst_slot < 0 && g_tier.d2h_ev_pending && tier_poll_or_sync_d2h(1)) dst_slot = tier_vram_pop_free();
        if (dst_slot < 0) return 0;
        g_tier.vram_hot_used++;
        promoted = 1;
    } else if (!dem_cnt || *dem_cnt < 8u) {
        uint32_t v_old = 0; uint16_t v_sc = 0;
        if (tier_vram_find_victim(&v_old, &v_sc) &&
            (cold_only ? (v_sc == 0u) : ((uint32_t)ls->exp_score[e] >= (uint32_t)v_sc + hyst || (v_sc == 0u && prev_sc > 0u)))) {
            const int16_t ol = g_tier.vram_slots[v_old].layer, oe = g_tier.vram_slots[v_old].exp_id;
            if (ol >= 0 && oe >= 0 && !(cold_only == 0 && ol == (int16_t)layer && oe == 0)) {
                tier_layer_state *ols = &g_tier.layers[ol];
                if (!g_tier.preload_ram_all && g_tier.total_ram_slots > 0u && ols->exp_to_ram[oe] < 0) {
                    int32_t r_dem = tier_ram_pop_free();
                    if (r_dem < 0 && !g_tier.preload_excl) {
                        uint32_t rv = 0; uint16_t r_sc = 0;
                        if (tier_ram_find_victim(&rv, &r_sc) && ols->exp_score[oe] >= r_sc) {
                            const int16_t rl = g_tier.ram_slots[rv].layer, re = g_tier.ram_slots[rv].exp_id;
                            if (rl >= 0 && re >= 0) g_tier.layers[rl].exp_to_ram[re] = -1;
                            g_tier.ram_used_cnt--;
                            r_dem = (int32_t)rv;
                        }
                    }
                    if (r_dem >= 0) {
                        int rpin = 0;
                        uint8_t *rp_dem = tier_ram_slot_ptr((uint32_t)r_dem, 1, &rpin);
                        dst_slot = tier_vram_pop_free();
                        if (dst_slot < 0 && g_tier.d2h_ev_pending && tier_poll_or_sync_d2h(1)) dst_slot = tier_vram_pop_free();
                        if (rp_dem && dst_slot >= 0) {
                            g_tier.ram_slots[r_dem] = (tier_ram_entry){ ol, oe, ols->exp_score[oe], 1u, 1u };
                            ols->exp_to_ram[oe] = r_dem;
                            g_tier.ram_used_cnt++;
                            uint8_t *vsrc = g_tier.vram_arena + g_tier.slots_base + (uint64_t)v_old * g_tier.exp_slot_bytes;
                            if (cudaMemcpyAsync(rp_dem, vsrc, ols->exps[oe].slot_used_b, cudaMemcpyDeviceToHost, g_tier.d2h_st) == cudaSuccess) {
                                if (g_tier.n_pending_ram_unpin < TIER_MAX_BATCH) g_tier.pending_ram_unpin[g_tier.n_pending_ram_unpin++] = (uint32_t)r_dem;
                                if (g_tier.n_pending_vram_free < TIER_MAX_BATCH) g_tier.pending_vram_free[g_tier.n_pending_vram_free++] = v_old;
                                g_tier.l1_demotions++;
                                if (dem_cnt) (*dem_cnt)++;
                                (void)cudaEventRecord(g_tier.d2h_ev, g_tier.d2h_st);
                                g_tier.d2h_ev_pending = 1;
                                ols->exp_to_vram[oe] = -1;
                                ols->slot_tab[(size_t)oe * 3u + 0u] = 0ull;
                                ols->slot_tab[(size_t)oe * 3u + 1u] = 0ull;
                                ols->slot_tab[(size_t)oe * 3u + 2u] = 0ull;
                                if (ol == (int16_t)layer && out_zero_oe) *out_zero_oe = (int32_t)oe;
                                else ols->slot_tab_dirty = 1;
                                g_tier.vram_slots[v_old].layer = -1; g_tier.vram_slots[v_old].exp_id = -1;
                                promoted = 1;
                            } else {
                                (void)cudaGetLastError();
                                ols->exp_to_ram[oe] = -1; g_tier.ram_used_cnt--;
                                tier_ram_push_free((uint32_t)r_dem);
                                tier_vram_push_free((uint32_t)dst_slot);
                                dst_slot = -1;
                            }
                        } else {
                            if (dst_slot >= 0) tier_vram_push_free((uint32_t)dst_slot);
                            tier_ram_push_free((uint32_t)r_dem);
                            dst_slot = -1;
                        }
                    }
                } else if (g_tier.preload_ram_all || ols->exp_to_ram[oe] >= 0) {
                    dst_slot = tier_vram_pop_free();
                    if (dst_slot >= 0) {
                        ols->exp_to_vram[oe] = -1;
                        ols->slot_tab[(size_t)oe * 3u + 0u] = 0ull;
                        ols->slot_tab[(size_t)oe * 3u + 1u] = 0ull;
                        ols->slot_tab[(size_t)oe * 3u + 2u] = 0ull;
                        if (ol == (int16_t)layer && out_zero_oe) *out_zero_oe = (int32_t)oe;
                        else ols->slot_tab_dirty = 1;
                        tier_vram_push_free(v_old);
                        promoted = 1;
                    }
                }
            }
        }
    }
    if (!promoted) { if (!cold_only) g_tier.l1_admit_rejects++; return 0; }
    g_tier.vram_slots[dst_slot] = (tier_vram_entry){ (int16_t)layer, (int16_t)e, ls->exp_score[e], 1u, 1u };
    ls->exp_to_vram[e] = dst_slot;
    if (g_tier.n_batch_vram_pinned < TIER_MAX_BATCH) g_tier.batch_vram_pinned[g_tier.n_batch_vram_pinned++] = (uint32_t)dst_slot;
    if (!g_tier.preload_ram_all) {
        ls->exp_to_ram[e] = -1;
        g_tier.ram_used_cnt--;
        g_tier.ram_slots[rs] = (tier_ram_entry){ -1, -1, 0u, 0u, 1u };
        if (g_tier.n_pending_ram_free < TIER_MAX_BATCH) g_tier.pending_ram_free[g_tier.n_pending_ram_free++] = (uint32_t)rs;
    } else {
        g_tier.ram_slots[rs].ref_bit = 1u;
        g_tier.ram_slots[rs].freq = ls->exp_score[e];
    }
    tier_set_slot_offsets(ls, layer, e, (uint32_t)dst_slot);
    *out_vslot = dst_slot;
    return 1;
}

static int tier_queue_h2d_wave(uint32_t layer, tier_layer_state *ls, uint8_t *vblob, const uint32_t *exps,
                               const uint8_t *const *srcs, const uint32_t *vslots, uint32_t cnt,
                               uint32_t *patch_cur, const int32_t *extra_zero_oe, uint32_t n_zero, cudaEvent_t done_ev) {
    uint32_t np = 0u;
    const uint32_t p0 = *patch_cur;
    if (p0 + cnt + n_zero > TIER_MAX_BATCH) return 0;
    for (uint32_t i = 0; i < cnt; i++) {
        const uint32_t e = exps[i];
        uint8_t *dv = g_tier.vram_arena + g_tier.slots_base + (uint64_t)vslots[i] * g_tier.exp_slot_bytes;
        if (cudaMemcpyAsync(dv, srcs[i], ls->exps[e].slot_used_b, cudaMemcpyHostToDevice, g_tier.h2d_st) != cudaSuccess) {
            (void)cudaGetLastError();
            return 0;
        }
        tier_fill_patch(&g_tier.patch_h[p0 + np], ls, layer, e, vslots[i]);
        np++;
    }
    for (uint32_t z = 0; z < n_zero; z++) {
        tier_slot_patch *zp = &g_tier.patch_h[p0 + np];
        zp->exp_id = (uint32_t)extra_zero_oe[z];
        zp->_pad = 0u;
        zp->off[0] = zp->off[1] = zp->off[2] = 0ull;
        np++;
    }
    if (np > 0u) {
        *patch_cur = p0 + np;
        if (cudaMemcpyAsync(g_tier.patch_d + p0, g_tier.patch_h + p0, (size_t)np * sizeof(tier_slot_patch),
                            cudaMemcpyHostToDevice, g_tier.h2d_st) != cudaSuccess) {
            (void)cudaGetLastError();
            return 0;
        }
        tier_patch_slottab_kernel<<<1, np, 0, g_tier.h2d_st>>>((uint64_t *)(vblob + 16u), g_tier.patch_d + p0, np);
        if (cudaGetLastError() != cudaSuccess) return 0;
    }
    if (cudaEventRecord(done_ev, g_tier.h2d_st) != cudaSuccess) { (void)cudaGetLastError(); return 0; }
    return 1;
}

/* Strata v6 预填双缓冲乒乓流水线: 返回 1 成功 / 0 回退旧子批路 / -1 硬错误。 */
static int tier_prefill_pipelined(uint32_t layer, const uint32_t *cnt, const uint32_t *off_h, uint32_t n_total_expert,
                                  uint32_t nvalid, uint32_t in_dim, uint32_t mid_dim, uint32_t out_dim, float clamp,
                                  const float *x_dev, const int32_t *perm_dev, uint32_t n_expert_used, cudaStream_t compute_st) {
    tier_layer_state *ls = &g_tier.layers[layer];
    if (ls->ver != 3u || ds4_cc_major() < 8 ||
        g_tier.bounce_slots < 16u || g_vqm_cap.on || !g_tier.patch_h || !g_tier.patch_d || n_total_expert > 512u) return 0;

    uint32_t l1_exps[512], l2_exps[512], n_l1 = 0, n_l2 = 0;
    const uint8_t *l2_src_raw[512];
    int32_t l2_rs[512];
    for (uint32_t e = 0; e < n_total_expert; e++) {
        if (!cnt[e]) continue;
        if (ls->exp_to_vram[e] >= 0) {
            l1_exps[n_l1++] = e;
        } else if (ls->exp_to_ram[e] >= 0) {
            int is_pin = 0;
            const uint8_t *rp = tier_ram_slot_ptr((uint32_t)ls->exp_to_ram[e], 0, &is_pin);
            if (!rp || !is_pin) return 0;
            l2_rs[n_l2] = ls->exp_to_ram[e];
            l2_src_raw[n_l2] = rp;
            l2_exps[n_l2++] = e;
        } else {
            return 0;
        }
    }

    if (!tier_reclaim_inflight(1, 1, g_tier.bounce_slots)) return -1;
    if (g_tier.n_vram_free < g_tier.bounce_slots && g_tier.d2h_ev_pending && !tier_poll_or_sync_d2h(1)) return -1;
    for (uint32_t i = 0; i < n_l2; i++) {
        if (g_tier.ram_slots[l2_rs[i]].pinned_io && g_tier.d2h_ev_pending && !tier_poll_or_sync_d2h(1)) return -1;
    }
    const uint32_t avail_free = g_tier.n_vram_free;
    if (avail_free < 16u) return 0;

    int use_vqs = 0; uint32_t bn = VQM_BN;
    if (!vqm_prepare_layer(g_tier.vram_arena + (uint64_t)layer * g_tier.hdr_stride, off_h, n_total_expert, nvalid,
                           in_dim, mid_dim, out_dim, ls->nc, x_dev, perm_dev, n_expert_used, layer, NULL, NULL, &use_vqs, &bn))
        return -1;

    uint8_t *vblob = g_tier.vram_arena + (uint64_t)layer * g_tier.hdr_stride;
    for (uint32_t i = 0; i < n_l1; i++) {
        const uint32_t e = l1_exps[i];
        const int32_t vs = ls->exp_to_vram[e];
        tier_score_bump(ls, e, cnt[e] > 8u ? 8u : (uint16_t)cnt[e]);
        tier_vram_entry *ve = &g_tier.vram_slots[vs];
        ve->pinned_batch = 1u; ve->ref_bit = 1u; ve->freq = ls->exp_score[e];
        if (g_tier.n_batch_vram_pinned < TIER_MAX_BATCH) g_tier.batch_vram_pinned[g_tier.n_batch_vram_pinned++] = (uint32_t)vs;
        __atomic_fetch_add(&g_tier.vram_hits, 1ull, __ATOMIC_RELAXED);
    }
    /* 按本块命中的 token 数降序排 L2 专家: 最热先晋升/先行 */
    uint32_t order_idx[512];
    for (uint32_t i = 0; i < n_l2; i++) order_idx[i] = i;
    if (n_l2 > 1u) {
        std::sort(order_idx, order_idx + n_l2, [&](uint32_t a, uint32_t b) {
            const uint32_t ca = cnt[l2_exps[a]], cb = cnt[l2_exps[b]];
            return ca != cb ? ca > cb : l2_exps[a] < l2_exps[b];
        });
    }

    const uint32_t promo_cap = (g_tier.preload_excl && avail_free >= 64u && n_l2 > 0u) ? 8u : 0u;
    uint32_t bank_cap = promo_cap ? 28u : (avail_free / 2u);
    if (bank_cap > 32u) bank_cap = 32u;

    uint32_t promo_exps[8], promo_vslots[8], n_promo = 0u, dem_cnt = 0u;
    const uint8_t *promo_srcs[8];
    uint32_t bounce_exps[512], n_bounce = 0u;
    const uint8_t *bounce_srcs[512];
    int32_t extra_zero[8]; uint32_t n_zero = 0u;

    if (!tier_sync_dirty_slottab_head(ls, vblob, compute_st)) return -1;

    for (uint32_t k = 0; k < n_l2; k++) {
        const uint32_t idx = order_idx[k], e = l2_exps[idx];
        const int32_t rs = l2_rs[idx];
        tier_score_bump(ls, e, cnt[e] > 8u ? 8u : (uint16_t)cnt[e]);
        __atomic_fetch_add(&g_tier.ram_hits, 1ull, __ATOMIC_RELAXED);
        int32_t pslot = -1, zoe = -1;
        if (n_promo < promo_cap &&
            tier_pipe_try_promote(layer, e, rs, 1, 0u, 12u, &dem_cnt, &pslot, &zoe)) {
            promo_exps[n_promo] = e; promo_vslots[n_promo] = (uint32_t)pslot; promo_srcs[n_promo] = l2_src_raw[idx];
            n_promo++;
            if (zoe >= 0 && n_zero < 8u) extra_zero[n_zero++] = zoe;
        } else {
            g_tier.ram_slots[rs].ref_bit = 1u;
            g_tier.ram_slots[rs].freq = ls->exp_score[e];
            g_tier.ram_slots[rs].pinned_io = 1u;
            if (g_tier.n_inflight_ram_pinned < TIER_MAX_BATCH) g_tier.inflight_ram_pinned[g_tier.n_inflight_ram_pinned++] = (uint32_t)rs;
            bounce_exps[n_bounce] = e; bounce_srcs[n_bounce] = l2_src_raw[idx]; n_bounce++;
        }
    }
    ls->slot_tab_dirty = 0;

    uint32_t bank_slots[2][32], nb0 = 0u, nb1 = 0u;
    nb0 = n_bounce < bank_cap ? n_bounce : bank_cap;
    nb1 = n_bounce > bank_cap ? ((n_bounce - bank_cap) < bank_cap ? (n_bounce - bank_cap) : bank_cap) : 0u;
    for (uint32_t j = 0; j < nb0; j++) {
        const int32_t vs = tier_vram_pop_free();
        if (vs < 0) return -1;
        bank_slots[0][j] = (uint32_t)vs;
    }
    for (uint32_t j = 0; j < nb1; j++) {
        const int32_t vs = tier_vram_pop_free();
        if (vs < 0) return -1;
        bank_slots[1][j] = (uint32_t)vs;
    }

    /* 构造全层全部工作项并一次上传: Wave 0 = 全 L1; Wave 1.. = L2 乒乓批次 */
    uint32_t nit_need = 0u;
    for (uint32_t i = 0; i < n_l1; i++) nit_need += (cnt[l1_exps[i]] + bn - 1u) / bn;
    for (uint32_t i = 0; i < n_promo; i++) nit_need += (cnt[promo_exps[i]] + bn - 1u) / bn;
    for (uint32_t i = 0; i < n_bounce; i++) nit_need += (cnt[bounce_exps[i]] + bn - 1u) / bn;
    if (!nit_need || !tier_grow_pinned((void **)&g_tier.pf_items_h, &g_tier.pf_items_cap, nit_need, sizeof(vqp_item))) return -1;

    auto append_exp = [&](uint32_t e, uint32_t *cur) {
        for (uint32_t t0 = 0; t0 < cnt[e]; t0 += bn) {
            const uint32_t nt = cnt[e] - t0 < bn ? cnt[e] - t0 : bn;
            g_tier.pf_items_h[(*cur)++] = (vqp_item){ (int32_t)e, (int32_t)t0, (int32_t)nt };
        }
    };
    uint32_t nit_tot = 0u;
    for (uint32_t i = 0; i < n_l1; i++) append_exp(l1_exps[i], &nit_tot);
    const uint32_t w0_nit = nit_tot;

    uint32_t w_off[64], w_nit[64], w_start[64], w_cnt[64], n_waves = 0u;
    if (n_promo > 0u || nb0 > 0u) {
        w_off[0] = nit_tot;
        for (uint32_t i = 0; i < n_promo; i++) append_exp(promo_exps[i], &nit_tot);
        for (uint32_t i = 0; i < nb0; i++) append_exp(bounce_exps[i], &nit_tot);
        w_nit[0] = nit_tot - w_off[0]; w_start[0] = 0u; w_cnt[0] = nb0;
        n_waves = 1u;
    }
    for (uint32_t b_off = nb0; b_off < n_bounce && n_waves < 64u; b_off += bank_cap) {
        const uint32_t m = n_bounce - b_off < bank_cap ? n_bounce - b_off : bank_cap;
        w_off[n_waves] = nit_tot;
        for (uint32_t i = 0; i < m; i++) append_exp(bounce_exps[b_off + i], &nit_tot);
        w_nit[n_waves] = nit_tot - w_off[n_waves]; w_start[n_waves] = b_off; w_cnt[n_waves] = m;
        n_waves++;
    }

    if (!vqp_grow((void **)&g_vqm.d, &g_vqm.cap, nit_tot, sizeof(vqp_item), "mma items pipe") ||
        cudaMemcpyAsync(g_vqm.d, g_tier.pf_items_h, (size_t)nit_tot * sizeof(vqp_item), cudaMemcpyHostToDevice, compute_st) != cudaSuccess) {
        (void)cudaGetLastError();
        return -1;
    }

    const float *gr = layer < 64u ? g_v41_gr[layer] : NULL;
    uint32_t patch_cur = 0u;
    if (n_waves > 0u) {
        uint32_t w1_exps[64], w1_vslots[64], w1_n = 0u;
        const uint8_t *w1_srcs[64];
        for (uint32_t i = 0; i < n_promo; i++) { w1_exps[w1_n] = promo_exps[i]; w1_srcs[w1_n] = promo_srcs[i]; w1_vslots[w1_n++] = promo_vslots[i]; }
        for (uint32_t i = 0; i < nb0; i++) { w1_exps[w1_n] = bounce_exps[i]; w1_srcs[w1_n] = bounce_srcs[i]; w1_vslots[w1_n++] = bank_slots[0][i]; }
        if (!tier_queue_h2d_wave(layer, ls, vblob, w1_exps, w1_srcs, w1_vslots, w1_n, &patch_cur, extra_zero, n_zero, g_tier.pipe_h2d_ev[0])) return -1;
    }

    /* 先在 compute_st 上算全部 L1 常驻专家, 与 Wave 1(Bank 0)的 PCIe DMA 完全重叠! */
    if (w0_nit > 0u &&
        !vqm_exec_items(vblob, g_vqm.d, w0_nit, in_dim, mid_dim, out_dim, ls->nc, clamp, g_vqp.ys, gr, layer, use_vqs, NULL, NULL, NULL))
        return -1;

    for (uint32_t w = 0; w < n_waves; w++) {
        const uint32_t bank = w & 1u, nbank = (w + 1u) & 1u;
        if (w + 1u < n_waves) {
            if (w + 1u >= 2u && cudaStreamWaitEvent(g_tier.h2d_st, g_tier.pipe_comp_ev[nbank], 0) != cudaSuccess) {
                (void)cudaGetLastError(); return -1;
            }
            if (!tier_queue_h2d_wave(layer, ls, vblob, bounce_exps + w_start[w + 1u], bounce_srcs + w_start[w + 1u],
                                     bank_slots[nbank], w_cnt[w + 1u], &patch_cur, NULL, 0u, g_tier.pipe_h2d_ev[nbank]))
                return -1;
        }
        if (cudaStreamWaitEvent(compute_st, g_tier.pipe_h2d_ev[bank], 0) != cudaSuccess) { (void)cudaGetLastError(); return -1; }
        if (w_nit[w] > 0u &&
            !vqm_exec_items(vblob, g_vqm.d + w_off[w], w_nit[w], in_dim, mid_dim, out_dim, ls->nc, clamp, g_vqp.ys, gr, layer, use_vqs, NULL, NULL, NULL))
            return -1;
        if (cudaEventRecord(g_tier.pipe_comp_ev[bank], compute_st) != cudaSuccess) { (void)cudaGetLastError(); return -1; }
    }

    /* 收尾: 清所有临时周转专家在主机侧的 slot_tab 并登记物理周转槽待异步回收 */
    for (uint32_t i = 0; i < n_bounce; i++) {
        const uint32_t e = bounce_exps[i];
        ls->slot_tab[(size_t)e * 3u + 0u] = 0ull;
        ls->slot_tab[(size_t)e * 3u + 1u] = 0ull;
        ls->slot_tab[(size_t)e * 3u + 2u] = 0ull;
        ls->slot_tab_dirty = 1;
    }
    for (uint32_t j = 0; j < nb0; j++) {
        uint32_t last_e = bounce_exps[j];
        for (uint32_t w = 2u; w < n_waves; w += 2u) if (j < w_cnt[w]) last_e = bounce_exps[w_start[w] + j];
        tier_track_bounce(layer, last_e, bank_slots[0][j]);
    }
    for (uint32_t j = 0; j < nb1; j++) {
        uint32_t last_e = bounce_exps[w_start[1] + j];
        for (uint32_t w = 3u; w < n_waves; w += 2u) if (j < w_cnt[w]) last_e = bounce_exps[w_start[w] + j];
        tier_track_bounce(layer, last_e, bank_slots[1][j]);
    }
    if (n_waves > 0u && cudaEventRecord(g_tier.h2d_ev, g_tier.h2d_st) == cudaSuccess) g_tier.h2d_ev_pending = 1;
    if (cudaEventRecord(g_tier.comp_done_ev, compute_st) == cudaSuccess) g_tier.comp_ev_pending = 1;
    return 1;
}

/* 解码小批(n=1 或 DSpark 验证批)异步 L1 先行掩盖 L2 PCIe 搬运: 返回 1 成功 / 0 回退单遍 / -1 硬错误。 */
static int tier_decode_overlapped(uint32_t layer, uint32_t in_dim, uint32_t mid_dim, uint32_t out_dim,
                                  uint32_t n_expert_used, float clamp, const ds4_gpu_tensor *weights,
                                  const ds4_gpu_tensor *x, uint32_t n_tok, uint64_t npair, cudaStream_t compute_st) {
    tier_layer_state *ls = &g_tier.layers[layer];
    if (ls->ver != 3u || npair == 0u || npair > 64u ||
        !g_tier.dec_sel_h[0] || !g_tier.dec_sel_d[0] || !g_tier.patch_h || !g_tier.patch_d) return 0;

    uint32_t l1_uniq[64], l2_uniq[64], n_l1 = 0u, n_l2 = 0u, n_l1_pairs = 0u, n_l2_pairs = 0u;
    const uint8_t *l2_srcs[64];
    int32_t l2_rs[64];
    for (uint64_t k = 0; k < npair; k++) {
        const int32_t sv = g_tier.pinned_sel[k];
        if (sv < 0 || (uint32_t)sv >= ls->n_exp) continue;
        const uint32_t e = (uint32_t)sv;
        if (ls->exp_to_vram[e] >= 0) {
            n_l1_pairs++;
            bool seen = false;
            for (uint32_t q = 0; q < n_l1; q++) if (l1_uniq[q] == e) { seen = true; break; }
            if (!seen) l1_uniq[n_l1++] = e;
        } else {
            if (e == 0u || ls->exp_to_ram[e] < 0) return 0;
            int is_pin = 0;
            const uint8_t *rp = tier_ram_slot_ptr((uint32_t)ls->exp_to_ram[e], 0, &is_pin);
            if (!rp || !is_pin) return 0;
            n_l2_pairs++;
            bool seen = false;
            for (uint32_t q = 0; q < n_l2; q++) if (l2_uniq[q] == e) { seen = true; break; }
            if (!seen) { l2_rs[n_l2] = ls->exp_to_ram[e]; l2_srcs[n_l2] = rp; l2_uniq[n_l2++] = e; }
        }
    }
    if (n_l1_pairs == 0u || n_l2_pairs == 0u) return 0;

    if (!tier_reclaim_inflight(1, 1, n_l2 + 4u)) return -1;
    tier_maybe_age_scores();
    for (uint32_t i = 0; i < n_l1; i++) {
        const uint32_t e = l1_uniq[i];
        const int32_t vs = ls->exp_to_vram[e];
        tier_score_bump(ls, e, 4u);
        tier_vram_entry *ve = &g_tier.vram_slots[vs];
        ve->pinned_batch = 1u; ve->ref_bit = 1u; ve->freq = ls->exp_score[e];
        if (g_tier.n_batch_vram_pinned < TIER_MAX_BATCH) g_tier.batch_vram_pinned[g_tier.n_batch_vram_pinned++] = (uint32_t)vs;
        __atomic_fetch_add(&g_tier.vram_hits, 1ull, __ATOMIC_RELAXED);
    }
    for (uint32_t i = 0; i < n_l2; i++) {
        if (g_tier.ram_slots[l2_rs[i]].pinned_io && g_tier.d2h_ev_pending && !tier_poll_or_sync_d2h(1)) return -1;
    }

    uint8_t *vblob = g_tier.vram_arena + (uint64_t)layer * g_tier.hdr_stride;
    if (!tier_sync_dirty_slottab_head(ls, vblob, compute_st)) return -1;

    uint32_t l2_vslots[64], dem_cnt = 0u, n_zero = 0u;
    int32_t extra_zero[64];
    const uint32_t hyst = g_tier.preload_excl ? 12u : 10u;
    for (uint32_t i = 0; i < n_l2; i++) {
        const uint32_t e = l2_uniq[i];
        const int32_t rs = l2_rs[i];
        const uint16_t prev_sc = ls->exp_score[e];
        tier_score_bump(ls, e, 4u);
        __atomic_fetch_add(&g_tier.ram_hits, 1ull, __ATOMIC_RELAXED);
        int32_t dst_slot = -1, zoe = -1;
        if (!tier_pipe_try_promote(layer, e, rs, 0, prev_sc, hyst, &dem_cnt, &dst_slot, &zoe)) {
            dst_slot = tier_vram_pop_free();
            if (dst_slot < 0 && g_tier.d2h_ev_pending && tier_poll_or_sync_d2h(1)) dst_slot = tier_vram_pop_free();
            if (dst_slot < 0) return -1;
            tier_track_bounce(layer, e, (uint32_t)dst_slot);
            g_tier.ram_slots[rs].ref_bit = 1u; g_tier.ram_slots[rs].freq = ls->exp_score[e];
            g_tier.ram_slots[rs].pinned_io = 1u;
            if (g_tier.n_inflight_ram_pinned < TIER_MAX_BATCH) g_tier.inflight_ram_pinned[g_tier.n_inflight_ram_pinned++] = (uint32_t)rs;
            tier_set_slot_offsets(ls, layer, e, (uint32_t)dst_slot);
            ls->slot_tab_dirty = 0;
        } else if (zoe >= 0 && n_zero < 64u) {
            extra_zero[n_zero++] = zoe;
        }
        l2_vslots[i] = (uint32_t)dst_slot;
    }
    ls->slot_tab_dirty = 0;

    uint32_t patch_cur = 0u;
    if (!tier_queue_h2d_wave(layer, ls, vblob, l2_uniq, l2_srcs, l2_vslots, n_l2, &patch_cur, extra_zero, n_zero, g_tier.h2d_ev))
        return -1;
    g_tier.h2d_ev_pending = 1;

    for (uint64_t k = 0; k < npair; k++) {
        const int32_t sv = g_tier.pinned_sel[k];
        if (sv < 0 || (uint32_t)sv >= ls->n_exp) { g_tier.dec_sel_h[0][k] = -1; g_tier.dec_sel_h[1][k] = -1; continue; }
        bool is_l2 = false;
        for (uint32_t q = 0; q < n_l2; q++) if (l2_uniq[q] == (uint32_t)sv) { is_l2 = true; break; }
        g_tier.dec_sel_h[0][k] = is_l2 ? -1 : sv;
        g_tier.dec_sel_h[1][k] = is_l2 ? sv : -1;
    }
    const float *gr = layer < 64u ? g_v41_gr[layer] : NULL;
    if (cudaMemcpyAsync(g_tier.dec_sel_d[0], g_tier.dec_sel_h[0], (size_t)npair * sizeof(int32_t), cudaMemcpyHostToDevice, compute_st) != cudaSuccess ||
        !v41_vq_fused_moe(NULL, vblob, in_dim, mid_dim, out_dim, g_tier.dec_sel_d[0], (const float *)weights->ptr, n_expert_used,
                           clamp, (const float *)x->ptr, n_tok, ls->nc, gr, ls->ver))
        return -1;
    if (cudaStreamWaitEvent(compute_st, g_tier.h2d_ev, 0) != cudaSuccess ||
        cudaMemcpyAsync(g_tier.dec_sel_d[1], g_tier.dec_sel_h[1], (size_t)npair * sizeof(int32_t), cudaMemcpyHostToDevice, compute_st) != cudaSuccess ||
        !v41_vq_fused_moe(NULL, vblob, in_dim, mid_dim, out_dim, g_tier.dec_sel_d[1], (const float *)weights->ptr, n_expert_used,
                           clamp, (const float *)x->ptr, n_tok, ls->nc, gr, ls->ver))
        return -1;
    if (cudaEventRecord(g_tier.comp_done_ev, compute_st) == cudaSuccess) g_tier.comp_ev_pending = 1;
    return 1;
}
