/* cuda_tier_cache.inc.cu — Strata v4 真排他 L1<->L2 双向晋升回迁、滞回门槛、无阻塞事件回收与双流 DMA。 */

static inline void tier_set_slot_offsets(tier_layer_state *ls, uint32_t layer, uint32_t e, uint32_t arena_slot) {
    const uint64_t slot_abs = g_tier.slots_base + (uint64_t)arena_slot * g_tier.exp_slot_bytes;
    const uint64_t vblob_abs = (uint64_t)layer * g_tier.hdr_stride;
    for (int w = 0; w < 3; w++)
        ls->slot_tab[(size_t)e * 3u + w] = ls->exps[e].pay_len[w] ? (slot_abs - vblob_abs + ls->exps[e].rel_off[w]) : 0ull;
    ls->slot_tab_dirty = 1;
}

static inline void tier_score_bump(tier_layer_state *ls, uint32_t e, uint16_t delta) {
    const uint32_t nv = (uint32_t)ls->exp_score[e] + (uint32_t)delta;
    ls->exp_score[e] = nv > 65000u ? 65000u : (uint16_t)nv;
}

static void tier_maybe_age_scores(void) {
    if ((++g_tier.total_decode_layers & 4095ull) != 0ull) return;
    for (uint32_t l = 0; l < g_tier.n_layer; l++) {
        tier_layer_state *ls = &g_tier.layers[l];
        if (ls->tier == 0u || !ls->exp_score) continue;
        for (uint32_t e = 0; e < ls->n_exp; e++) ls->exp_score[e] >>= 1;
    }
}

static int tier_poll_or_sync_d2h(int force_sync) {
    if (!g_tier.d2h_ev_pending) return 1;
    if (!force_sync) {
        const cudaError_t q = cudaEventQuery(g_tier.d2h_ev);
        if (q == cudaErrorNotReady) return 1;
        if (q != cudaSuccess) { (void)cudaGetLastError(); return 0; }
    } else {
        const double ts0 = cuda_wall_sec();
        if (cudaEventSynchronize(g_tier.d2h_ev) != cudaSuccess) { (void)cudaGetLastError(); return 0; }
        g_tier.prof_sync_ms += (cuda_wall_sec() - ts0) * 1e3;
    }
    g_tier.d2h_ev_pending = 0;
    for (uint32_t i = 0; i < g_tier.n_pending_ram_unpin; i++)
        g_tier.ram_slots[g_tier.pending_ram_unpin[i]].pinned_io = 0u;
    g_tier.n_pending_ram_unpin = 0u;
    for (uint32_t i = 0; i < g_tier.n_pending_vram_free; i++) tier_vram_push_free(g_tier.pending_vram_free[i]);
    g_tier.n_pending_vram_free = 0u;
    return 1;
}

/* 回收已完成异步搬运/计算的在飞槽位与临时周转槽 */
static int tier_reclaim_inflight(int need_comp_sync, int already_synced_comp, uint32_t need_vram_slots) {
    const double ts0 = cuda_wall_sec();
    int synced = 0;
    if (g_tier.h2d_ev_pending) {
        const cudaError_t q = cudaEventQuery(g_tier.h2d_ev);
        if (q == cudaErrorNotReady) {
            if (cudaEventSynchronize(g_tier.h2d_ev) != cudaSuccess) { (void)cudaGetLastError(); return 0; }
            synced = 1;
        } else if (q != cudaSuccess) {
            (void)cudaGetLastError(); return 0;
        }
        g_tier.h2d_ev_pending = 0;
        for (uint32_t i = 0; i < g_tier.n_inflight_ram_pinned; i++)
            g_tier.ram_slots[g_tier.inflight_ram_pinned[i]].pinned_io = 0u;
        g_tier.n_inflight_ram_pinned = 0u;
        for (uint32_t i = 0; i < g_tier.n_pending_ram_free; i++) tier_ram_push_free(g_tier.pending_ram_free[i]);
        g_tier.n_pending_ram_free = 0u;
    }
    if (g_tier.d2h_ev_pending) {
        const int must_sync = (g_tier.n_vram_free < need_vram_slots) ||
                              (g_tier.n_pending_vram_free >= TIER_MAX_BATCH - 16u) ||
                              (g_tier.n_pending_ram_unpin >= TIER_MAX_BATCH - 16u);
        if (!tier_poll_or_sync_d2h(must_sync)) return 0;
    }
    for (uint32_t i = 0; i < g_tier.n_batch_vram_pinned; i++)
        g_tier.vram_slots[g_tier.batch_vram_pinned[i]].pinned_batch = 0u;
    g_tier.n_batch_vram_pinned = 0u;

    if (need_comp_sync) {
        if (g_tier.comp_ev_pending) {
            if (!already_synced_comp && g_tier.n_prev_bounce > 0u) {
                if (cudaEventSynchronize(g_tier.comp_done_ev) != cudaSuccess) { (void)cudaGetLastError(); return 0; }
                synced = 1;
            }
            g_tier.comp_ev_pending = 0;
        }
        for (uint32_t i = 0; i < g_tier.n_prev_bounce; i++) {
            const uint32_t pl = g_tier.prev_bounce_layers[i], pe = g_tier.prev_bounce_exps[i];
            const uint32_t vs = g_tier.prev_bounce_vslots[i];
            tier_layer_state *pls = &g_tier.layers[pl];
            if (pls->exp_to_vram[pe] < 0 && pls->slot_tab[(size_t)pe * 3u + 0u] != 0ull) {
                pls->slot_tab[(size_t)pe * 3u + 0u] = 0ull;
                pls->slot_tab[(size_t)pe * 3u + 1u] = 0ull;
                pls->slot_tab[(size_t)pe * 3u + 2u] = 0ull;
                pls->slot_tab_dirty = 1;
            }
            tier_vram_push_free(vs);
        }
        g_tier.n_prev_bounce = 0u;
    }
    if (synced) g_tier.prof_sync_ms += (cuda_wall_sec() - ts0) * 1e3;
    return 1;
}

static int tier_vram_find_victim(uint32_t *out_slot, uint16_t *out_score) {
    if (g_tier.total_vram_slots == 0 || g_tier.vram_hot_used == 0) return 0;
    uint32_t victim = g_tier.total_vram_slots, inspected = 0u;
    uint16_t best_score = 0xffffu;
    for (uint32_t pass = 0; pass < g_tier.total_vram_slots * 2u; pass++) {
        const uint32_t c = g_tier.vram_clock;
        g_tier.vram_clock = (c + 1u) % g_tier.total_vram_slots;
        tier_vram_entry *ve = &g_tier.vram_slots[c];
        if (ve->layer < 0 || ve->exp_id < 0 || ve->pinned_batch) continue;
        if (ve->ref_bit) { ve->ref_bit = 0; continue; }
        const uint16_t sc = g_tier.layers[ve->layer].exp_score[ve->exp_id];
        if (victim >= g_tier.total_vram_slots || sc < best_score) { victim = c; best_score = sc; }
        if (++inspected >= 64u || best_score == 0u) break;
    }
    if (victim >= g_tier.total_vram_slots) return 0;
    *out_slot = victim; *out_score = best_score;
    return 1;
}

static int tier_ram_find_victim(uint32_t *out_slot, uint16_t *out_score) {
    if (g_tier.total_ram_slots == 0 || g_tier.ram_used_cnt == 0) return 0;
    uint32_t victim = g_tier.total_ram_slots, inspected = 0u;
    uint16_t best_score = 0xffffu;
    for (uint32_t pass = 0; pass < g_tier.total_ram_slots * 2u; pass++) {
        const uint32_t c = g_tier.ram_clock;
        g_tier.ram_clock = (c + 1u) % g_tier.total_ram_slots;
        tier_ram_entry *re = &g_tier.ram_slots[c];
        if (re->layer < 0 || re->exp_id < 0 || re->pinned_io) continue;
        if (re->ref_bit) { re->ref_bit = 0; continue; }
        const uint16_t sc = g_tier.layers[re->layer].exp_score[re->exp_id];
        if (victim >= g_tier.total_ram_slots || sc < best_score) { victim = c; best_score = sc; }
        if (++inspected >= 64u || best_score == 0u) break;
    }
    if (victim >= g_tier.total_ram_slots) return 0;
    *out_slot = victim; *out_score = best_score;
    return 1;
}

static int tier_copy_to_vram_ring(uint32_t vram_slot, const uint8_t *host_src, uint32_t bytes, uint32_t *dma_cur, cudaStream_t st) {
    uint8_t *dst_vram = g_tier.vram_arena + g_tier.slots_base + (uint64_t)vram_slot * g_tier.exp_slot_bytes;
    if (*dma_cur >= g_tier.n_dma_slots) {
        if (cudaStreamSynchronize(st) != cudaSuccess) { (void)cudaGetLastError(); return 0; }
        *dma_cur = 0u;
    }
    uint8_t *stage = g_tier.pinned_dma[(*dma_cur)++];
    memcpy(stage, host_src, bytes);
    if (cudaMemcpyAsync(dst_vram, stage, bytes, cudaMemcpyHostToDevice, st) != cudaSuccess) { (void)cudaGetLastError(); return 0; }
    return 1;
}

static inline void tier_track_bounce(uint32_t layer, uint32_t e, uint32_t vsl) {
    g_tier.vram_slots[vsl] = (tier_vram_entry){ -1, -1, 0u, 0u, 0u };
    if (g_tier.n_prev_bounce < TIER_MAX_BATCH) {
        const uint32_t q = g_tier.n_prev_bounce++;
        g_tier.prev_bounce_layers[q] = layer; g_tier.prev_bounce_exps[q] = e; g_tier.prev_bounce_vslots[q] = vsl;
    }
}

static int tier_stage_batch(uint32_t layer, const uint32_t *uniq_exps, uint32_t n_uniq, int allow_evict,
                            int already_synced_comp, uint32_t *hot_bump_budget, const uint32_t *exp_cnt, cudaStream_t compute_st) {
    tier_layer_state *ls = &g_tier.layers[layer];
    if (!tier_reclaim_inflight(1, already_synced_comp, n_uniq + 4u)) return 0;
    if (allow_evict) tier_maybe_age_scores();

    uint16_t prev_sc[512];
    for (uint32_t i = 0; i < n_uniq; i++) {
        const uint32_t e = uniq_exps[i];
        prev_sc[i] = ls->exp_score[e];
        const int32_t vs = ls->exp_to_vram[e];
        const uint16_t bump = allow_evict ? 4u : (uint16_t)(exp_cnt && exp_cnt[e] > 1u ? 2u : 1u);
        tier_score_bump(ls, e, bump);
        if (vs >= 0) {
            tier_vram_entry *ve = &g_tier.vram_slots[vs];
            ve->pinned_batch = 1u; ve->ref_bit = 1u; ve->freq = ls->exp_score[e];
            if (g_tier.n_batch_vram_pinned < TIER_MAX_BATCH) g_tier.batch_vram_pinned[g_tier.n_batch_vram_pinned++] = (uint32_t)vs;
            __atomic_fetch_add(&g_tier.vram_hits, 1ull, __ATOMIC_RELAXED);
        }
    }

    uint32_t dma_cur = 0u, dem_cnt = 0u;
    int h2d_submitted = 0;
    uint32_t ssd_exps[512], ssd_vslots[512], n_ssd = 0;
    int32_t ssd_admit_l1[512];
    const double th0 = cuda_wall_sec();
    for (uint32_t i = 0; i < n_uniq; i++) {
        const uint32_t e = uniq_exps[i];
        if (ls->exp_to_vram[e] >= 0) continue;

        if (ls->exp_to_ram[e] >= 0) {
            __atomic_fetch_add(&g_tier.ram_hits, 1ull, __ATOMIC_RELAXED);
            const uint32_t rs = (uint32_t)ls->exp_to_ram[e];
            if (g_tier.ram_slots[rs].pinned_io && g_tier.d2h_ev_pending) {
                if (!tier_poll_or_sync_d2h(1)) return 0;
            }
            int32_t dst_slot = tier_vram_pop_free();
            if (dst_slot < 0 && g_tier.d2h_ev_pending) {
                if (!tier_poll_or_sync_d2h(1)) return 0;
                dst_slot = tier_vram_pop_free();
            }
            if (dst_slot < 0) { fprintf(stderr, "ds4: [tier] L%u 显存空槽耗尽 (Bucket2)\n", layer); return 0; }

            int promoted = 0;
            if (g_tier.vram_hot_used < g_tier.total_hot_slots &&
                (allow_evict || (hot_bump_budget && *hot_bump_budget > 0u))) {
                if (!allow_evict && hot_bump_budget) (*hot_bump_budget)--;
                g_tier.vram_hot_used++;
                promoted = 1;
            } else if (allow_evict && g_tier.total_hot_slots > 0u && dem_cnt < 8u) {
                uint32_t v_old = 0; uint16_t v_sc = 0;
                const uint32_t hyst = g_tier.preload_excl ? 12u : 10u;
                /* 滞回门槛(+6 / 排他全量 +12): 必须严格领先淘汰候选至少 hyst 分(或候选 0 分且自身非首遇), 遏制 L1<->L2 高频乒乓回迁 */
                if (tier_vram_find_victim(&v_old, &v_sc) &&
                    ((uint32_t)ls->exp_score[e] >= (uint32_t)v_sc + hyst || (v_sc == 0u && prev_sc[i] > 0u))) {
                    dem_cnt++;
                    const int16_t ol = g_tier.vram_slots[v_old].layer, oe = g_tier.vram_slots[v_old].exp_id;
                    tier_layer_state *ols = &g_tier.layers[ol];
                    ols->exp_to_vram[oe] = -1;
                    ols->slot_tab[(size_t)oe * 3u + 0u] = 0ull;
                    ols->slot_tab[(size_t)oe * 3u + 1u] = 0ull;
                    ols->slot_tab[(size_t)oe * 3u + 2u] = 0ull;
                    ols->slot_tab_dirty = 1;
                    g_tier.vram_slots[v_old].layer = -1; g_tier.vram_slots[v_old].exp_id = -1;
                    promoted = 1;

                    if (!g_tier.preload_ram_all && g_tier.total_ram_slots > 0u && ols->exp_to_ram[oe] < 0) {
                        int32_t r_dem = tier_ram_pop_free();
                        if (r_dem < 0) {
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
                            if (rp_dem) {
                                g_tier.ram_slots[r_dem] = (tier_ram_entry){ ol, oe, ols->exp_score[oe], 1u, 1u };
                                ols->exp_to_ram[oe] = r_dem; g_tier.ram_used_cnt++;
                                uint8_t *vsrc = g_tier.vram_arena + g_tier.slots_base + (uint64_t)v_old * g_tier.exp_slot_bytes;
                                if (cudaMemcpyAsync(rp_dem, vsrc, ols->exps[oe].slot_used_b, cudaMemcpyDeviceToHost, g_tier.d2h_st) == cudaSuccess) {
                                    if (g_tier.n_pending_ram_unpin < TIER_MAX_BATCH) g_tier.pending_ram_unpin[g_tier.n_pending_ram_unpin++] = (uint32_t)r_dem;
                                    if (g_tier.n_pending_vram_free < TIER_MAX_BATCH) g_tier.pending_vram_free[g_tier.n_pending_vram_free++] = v_old;
                                    g_tier.l1_demotions++;
                                    if (cudaEventRecord(g_tier.d2h_ev, g_tier.d2h_st) == cudaSuccess) {
                                        g_tier.d2h_ev_pending = 1;
                                    } else {
                                        (void)cudaGetLastError();
                                        (void)cudaStreamSynchronize(g_tier.d2h_st);
                                        g_tier.ram_slots[r_dem].pinned_io = 0u;
                                        if (g_tier.n_pending_ram_unpin > 0u) g_tier.n_pending_ram_unpin--;
                                        if (g_tier.n_pending_vram_free > 0u) g_tier.n_pending_vram_free--;
                                        tier_vram_push_free(v_old);
                                    }
                                } else {
                                    (void)cudaGetLastError();
                                    ols->exp_to_ram[oe] = -1; g_tier.ram_used_cnt--;
                                    tier_ram_push_free((uint32_t)r_dem); tier_vram_push_free(v_old);
                                }
                            } else {
                                tier_ram_push_free((uint32_t)r_dem); tier_vram_push_free(v_old);
                            }
                        } else {
                            tier_vram_push_free(v_old);
                        }
                    } else {
                        tier_vram_push_free(v_old);
                    }
                } else if (g_tier.total_hot_slots > 0u) {
                    g_tier.l1_admit_rejects++;
                }
            }

            if (promoted) {
                g_tier.vram_slots[dst_slot] = (tier_vram_entry){ (int16_t)layer, (int16_t)e, ls->exp_score[e], 1u, 1u };
                ls->exp_to_vram[e] = dst_slot;
                if (g_tier.n_batch_vram_pinned < TIER_MAX_BATCH) g_tier.batch_vram_pinned[g_tier.n_batch_vram_pinned++] = (uint32_t)dst_slot;
                if (!g_tier.preload_ram_all) {
                    ls->exp_to_ram[e] = -1; g_tier.ram_used_cnt--;
                    g_tier.ram_slots[rs] = (tier_ram_entry){ -1, -1, 0u, 0u, 1u };
                    if (g_tier.n_pending_ram_free < TIER_MAX_BATCH) g_tier.pending_ram_free[g_tier.n_pending_ram_free++] = rs;
                } else {
                    g_tier.ram_slots[rs].ref_bit = 1u; g_tier.ram_slots[rs].freq = ls->exp_score[e];
                }
            } else {
                tier_track_bounce(layer, e, (uint32_t)dst_slot);
                g_tier.ram_slots[rs].ref_bit = 1u; g_tier.ram_slots[rs].freq = ls->exp_score[e];
                g_tier.ram_slots[rs].pinned_io = 1u;
                if (g_tier.n_inflight_ram_pinned < TIER_MAX_BATCH) g_tier.inflight_ram_pinned[g_tier.n_inflight_ram_pinned++] = rs;
            }
            tier_set_slot_offsets(ls, layer, e, (uint32_t)dst_slot);
            int is_pin = 0;
            const uint8_t *rp = tier_ram_slot_ptr(rs, 0, &is_pin);
            if (!rp) return 0;
            const uint32_t bytes = ls->exps[e].slot_used_b;
            if (is_pin) {
                uint8_t *dv = g_tier.vram_arena + g_tier.slots_base + (uint64_t)dst_slot * g_tier.exp_slot_bytes;
                if (cudaMemcpyAsync(dv, rp, bytes, cudaMemcpyHostToDevice, g_tier.h2d_st) != cudaSuccess) { (void)cudaGetLastError(); return 0; }
            } else if (!tier_copy_to_vram_ring((uint32_t)dst_slot, rp, bytes, &dma_cur, g_tier.h2d_st)) {
                return 0;
            }
            h2d_submitted = 1;
        } else {
            __atomic_fetch_add(&g_tier.ssd_hits, 1ull, __ATOMIC_RELAXED);
            int32_t dst_slot = tier_vram_pop_free();
            if (dst_slot < 0 && g_tier.d2h_ev_pending) {
                if (!tier_poll_or_sync_d2h(1)) return 0;
                dst_slot = tier_vram_pop_free();
            }
            if (dst_slot < 0) { fprintf(stderr, "ds4: [tier] L%u 显存空槽耗尽 (Bucket3)\n", layer); return 0; }
            int admit_l1 = 0;
            if (g_tier.vram_hot_used < g_tier.total_hot_slots &&
                (allow_evict || (hot_bump_budget && *hot_bump_budget > 0u))) {
                if (!allow_evict && hot_bump_budget) (*hot_bump_budget)--;
                g_tier.vram_slots[dst_slot] = (tier_vram_entry){ (int16_t)layer, (int16_t)e, ls->exp_score[e], 1u, 1u };
                ls->exp_to_vram[e] = dst_slot; g_tier.vram_hot_used++;
                if (g_tier.n_batch_vram_pinned < TIER_MAX_BATCH) g_tier.batch_vram_pinned[g_tier.n_batch_vram_pinned++] = (uint32_t)dst_slot;
                admit_l1 = 1;
            } else {
                tier_track_bounce(layer, e, (uint32_t)dst_slot);
            }
            tier_set_slot_offsets(ls, layer, e, (uint32_t)dst_slot);
            ssd_exps[n_ssd] = e; ssd_vslots[n_ssd] = (uint32_t)dst_slot; ssd_admit_l1[n_ssd] = admit_l1;
            n_ssd++;
        }
    }

    if (ls->slot_tab_dirty) {
        uint8_t *vblob = g_tier.vram_arena + (uint64_t)layer * g_tier.hdr_stride;
        memcpy(ls->pinned_slot_tab, ls->slot_tab, (size_t)ls->n_exp * 24u);
        if (cudaMemcpyAsync(vblob + 16u, ls->pinned_slot_tab, (size_t)ls->n_exp * 24u, cudaMemcpyHostToDevice, g_tier.h2d_st) != cudaSuccess) {
            (void)cudaGetLastError(); return 0;
        }
        ls->slot_tab_dirty = 0;
        h2d_submitted = 1;
    }
    g_tier.prof_h2d_ms += (cuda_wall_sec() - th0) * 1e3;

    /* Bucket 3 (SSD L3 冷未命中): 先跑全部进 RAM L2(admit_l1=0)波次再跑直进 L1(admit_l1=1), 防止 fallback_wave 污染丢失温专家 */
    for (uint32_t i = 1; i < n_ssd; i++) {
        const uint32_t ke = ssd_exps[i], ks = ssd_vslots[i];
        const int32_t ka = ssd_admit_l1[i];
        uint32_t j = i;
        while (j > 0 && (ssd_admit_l1[j - 1u] != ka ? ssd_admit_l1[j - 1u] > ka : ssd_exps[j - 1u] > ke)) {
            ssd_exps[j] = ssd_exps[j - 1u]; ssd_vslots[j] = ssd_vslots[j - 1u]; ssd_admit_l1[j] = ssd_admit_l1[j - 1u]; j--;
        }
        ssd_exps[j] = ke; ssd_vslots[j] = ks; ssd_admit_l1[j] = ka;
    }

    uint32_t w0 = 0;
    const double ts_ssd0 = cuda_wall_sec();
    while (w0 < n_ssd) {
        tier_fetch_job jobs[512];
        uint32_t wn = 0, ring_used = 0;
        int fallback_wave = 0;
        while (w0 + wn < n_ssd && wn < 512u) {
            const uint32_t e = ssd_exps[w0 + wn], vsl = ssd_vslots[w0 + wn];
            const int admit_l1 = ssd_admit_l1[w0 + wn];
            if (fallback_wave && ring_used >= g_tier.n_dma_slots) break;

            int32_t rs = -1;
            uint8_t *dst = NULL;
            if (!admit_l1 && !fallback_wave && !g_tier.preload_ram_all && g_tier.total_ram_slots > 0u) {
                if (g_tier.n_ram_free > g_tier.ram_swap_reserve) rs = tier_ram_pop_free();
                else {
                    uint32_t rv = 0; uint16_t r_sc = 0;
                    if (tier_ram_find_victim(&rv, &r_sc) && (ls->exp_score[e] >= r_sc || (allow_evict && r_sc <= 2u))) {
                        const int16_t rl = g_tier.ram_slots[rv].layer, re = g_tier.ram_slots[rv].exp_id;
                        if (rl >= 0 && re >= 0) g_tier.layers[rl].exp_to_ram[re] = -1;
                        g_tier.ram_used_cnt--;
                        rs = (int32_t)rv;
                    } else if (g_tier.total_ram_slots > 0u) {
                        g_tier.l2_admit_rejects++;
                    }
                }
                if (rs >= 0) {
                    dst = tier_ram_slot_ptr((uint32_t)rs, 1, NULL);
                    if (dst) {
                        g_tier.ram_slots[rs] = (tier_ram_entry){ (int16_t)layer, (int16_t)e, ls->exp_score[e], 1u, 1u };
                        ls->exp_to_ram[e] = rs; g_tier.ram_used_cnt++;
                        if (g_tier.n_inflight_ram_pinned < TIER_MAX_BATCH) g_tier.inflight_ram_pinned[g_tier.n_inflight_ram_pinned++] = (uint32_t)rs;
                    } else {
                        tier_ram_push_free((uint32_t)rs); rs = -1;
                    }
                }
            }
            if (!dst) {
                if (wn > 0 && !fallback_wave) break;
                if (!fallback_wave && dma_cur > 0u) {
                    if (cudaStreamSynchronize(g_tier.h2d_st) != cudaSuccess) { (void)cudaGetLastError(); return 0; }
                    dma_cur = 0u;
                }
                fallback_wave = 1;
                if (ring_used >= g_tier.n_dma_slots) break;
                dst = g_tier.pinned_dma[ring_used++];
                rs = -1;
            }
            jobs[wn++] = (tier_fetch_job){ layer, e, dst, rs, vsl, 0, 0, 0, -1, 0, 0u, 0ull, 0ull };
        }
        if (wn == 0u) continue;
        if (fallback_wave && (dma_cur > 0u || ring_used > 0u)) {
            if (cudaStreamSynchronize(g_tier.h2d_st) != cudaSuccess) { (void)cudaGetLastError(); return 0; }
            dma_cur = 0u;
        }
        tier_pool_submit(jobs, wn, allow_evict ? 1 : 0, g_tier.workers[0].io_cap);
        bool submitted[512]; memset(submitted, 0, wn * sizeof(bool));
        uint32_t processed = 0; int wave_ok = 1;
        while (processed < wn) {
            uint32_t ready[32], nr = 0;
            pthread_mutex_lock(&g_tier.mu);
            for (;;) {
                for (uint32_t k = 0; k < wn && nr < 32u; k++) if (!submitted[k] && jobs[k].done) ready[nr++] = k;
                if (nr > 0) break;
                pthread_cond_wait(&g_tier.cv_step, &g_tier.mu);
            }
            for (uint32_t q = 0; q < nr; q++) submitted[ready[q]] = true;
            pthread_mutex_unlock(&g_tier.mu);
            for (uint32_t q = 0; q < nr; q++) {
                const tier_fetch_job *jb = &jobs[ready[q]];
                processed++;
                if (!jb->ok) { wave_ok = 0; continue; }
                if (!wave_ok) continue;
                const uint32_t bytes = ls->exps[jb->exp_id].slot_used_b;
                uint8_t *dv = g_tier.vram_arena + g_tier.slots_base + (uint64_t)jb->vram_slot * g_tier.exp_slot_bytes;
                int direct_pin = (jb->ram_slot < 0);
                if (jb->ram_slot >= 0) (void)tier_ram_slot_ptr((uint32_t)jb->ram_slot, 0, &direct_pin);
                if (direct_pin) {
                    if (cudaMemcpyAsync(dv, jb->dst, bytes, cudaMemcpyHostToDevice, g_tier.h2d_st) != cudaSuccess) { (void)cudaGetLastError(); wave_ok = 0; }
                } else if (!tier_copy_to_vram_ring(jb->vram_slot, jb->dst, bytes, &dma_cur, g_tier.h2d_st)) {
                    wave_ok = 0;
                }
                h2d_submitted = 1;
            }
        }
        if (!wave_ok) { fprintf(stderr, "ds4: [tier] L%u SSD 流式拉取失败\n", layer); return 0; }
        if (fallback_wave && cudaStreamSynchronize(g_tier.h2d_st) != cudaSuccess) { (void)cudaGetLastError(); return 0; }
        w0 += wn;
    }
    if (n_ssd > 0u) g_tier.prof_ssd_ms += (cuda_wall_sec() - ts_ssd0) * 1e3;

    if (h2d_submitted) {
        if (cudaEventRecord(g_tier.h2d_ev, g_tier.h2d_st) != cudaSuccess ||
            cudaStreamWaitEvent(compute_st, g_tier.h2d_ev, 0) != cudaSuccess) {
            (void)cudaGetLastError(); return 0;
        }
        g_tier.h2d_ev_pending = 1;
    }
    return 1;
}
