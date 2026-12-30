/* core_qwen4_mtp.c — Native Qwen4 Multi-Token Prediction (MTP) prefill, draft graphs, and speculative decode loop. */
#include "core_internal.h"
#include "core_qwen4.h"

#ifndef DS4_NO_GPU
#define Q4_MTP_DGRAPH_BUCKET 1024u
#define Q4_MTP_DEF_K 2u
#define Q4_MTP_EARLY_STOP_P 0.65f

static bool q4_mtp_proj(ds4_gpu_tensor *out, const ds4_model *m, const ds4_tensor *w,
                        const ds4_gpu_tensor *x, uint32_t n_tok, int round_bf16) {
    const uint64_t in_d = w->dim[0], out_d = w->dim[1];
    if (w->type == DS4_TENSOR_Q4_K) {
        return ds4_gpu_v41_matmul_q4k_tensor(out, m->map, m->size, w->abs_offset,
                                             in_d, out_d, x, n_tok, round_bf16) != 0;
    }
    if (n_tok <= DS4_V41_GEMV_MAX_TOK && round_bf16 && w->type == DS4_TENSOR_BF16 && (in_d % 256u) == 0u) {
        return ds4_gpu_qwen4_matmul_bf16_round_tensor(out, m->map, m->size, w->abs_offset,
                                                      in_d, out_d, x, n_tok) != 0;
    }
    int ok = (w->type == DS4_TENSOR_BF16)
        ? ds4_gpu_v41_matmul_bf16_tensor(out, m->map, m->size, w->abs_offset, in_d, out_d, x, n_tok)
        : ds4_gpu_v41_matmul_f32_tensor(out, m->map, m->size, w->abs_offset, in_d, out_d, x, n_tok);
    if (!ok) return false;
    if (round_bf16 && !ds4_gpu_v41_round_bf16_tensor(out, (uint64_t)n_tok * out_d)) return false;
    return true;
}

static bool qwen4_mtp_layer_body_impl(ds4_engine *e, ds4_v41_state *st, ds4_gpu_tensor *hc_in,
                                      ds4_gpu_tensor *hc_dst, const ds4_gpu_tensor *tok_dev,
                                      const ds4_gpu_tensor *pos_dev, uint32_t n, uint32_t pos0,
                                      uint32_t pos_cap, int do_head, uint32_t logit_row_out,
                                      ds4_gpu_tensor *am_out, const ds4_gpu_tensor *last_pos_dev,
                                      const ds4_gpu_tensor *last_tok_dev, int snap_ikrem) {
    ds4_qwen4_state *q = st->q4;
    const ds4_model *m = &e->model;
    const ds4_weights *w = &e->weights;
    const ds4_qwen4_cfg *c = &g_ds4_qwen4;
    const ds4_qwen4_mtp_weights *mt = &g_ds4_q4_weights.mtp;
    const uint32_t E = DS4_N_EMBD, V = DS4_N_VOCAB, HC = (uint32_t)c->n_hc;

    const ds4_tensor *te = w->token_embd;
    const int emb_ok = (te->type == DS4_TENSOR_Q4_K)
        ? ds4_gpu_v41_embed_q4k_tensor(st->x, tok_dev, m->map, m->size, te->abs_offset, V, n, E)
        : ds4_gpu_qwen4_embed_bf16_tensor(st->x, tok_dev, m->map, m->size, te->abs_offset, V, n, E);
    if (!emb_ok) return false;
    if (st->vrows_on && st->vimg && st->vimg->embd &&
        !ds4_gpu_v41_row_select_tensor(st->x, st->vimg->embd, st->vrows, n, E))
        return false;
    if (!ds4_gpu_qwen4_group_rmsnorm_tensor(q->mtp_hn_e, st->x, m->map, m->size,
                                            mt->pre_fc_norm_embd->abs_offset, 1u, E, n, DS4_RMS_EPS, 1))
        return false;
    if (!ds4_gpu_qwen4_group_rmsnorm_tensor(q->hn, hc_in, m->map, m->size,
                                            mt->pre_fc_norm_hidden->abs_offset, HC, E, n, DS4_RMS_EPS, 1))
        return false;
    if (!q4_mtp_proj(q->mtp_fe, m, mt->fc_embd, q->mtp_hn_e, n, 1)) return false;

    const uint32_t total_rows = n * HC;
    if (!st->graph && total_rows > DS4_V41_GEMV_MAX_TOK) {
        if (!q4_mtp_proj(hc_dst, m, mt->fc_hidden, q->hn, total_rows, 1)) return false;
    } else {
        for (uint32_t r0 = 0u; r0 < total_rows; ) {
            const uint32_t chunk = (total_rows - r0 < DS4_V41_GEMV_MAX_TOK) ? (total_rows - r0) : DS4_V41_GEMV_MAX_TOK;
            ds4_gpu_tensor *xv = ds4_gpu_tensor_view(q->hn, (uint64_t)r0 * E * 4u, (uint64_t)chunk * E * 4u);
            ds4_gpu_tensor *ov = ds4_gpu_tensor_view(hc_dst, (uint64_t)r0 * E * 4u, (uint64_t)chunk * E * 4u);
            const bool pok = xv && ov && q4_mtp_proj(ov, m, mt->fc_hidden, xv, chunk, 1);
            ds4_gpu_tensor_free(xv);
            ds4_gpu_tensor_free(ov);
            if (!pok) return false;
            r0 += chunk;
        }
    }
    if (!ds4_gpu_qwen4_mtp_fuse_add_tensor(hc_dst, q->mtp_fe, n, HC, E)) return false;

    ds4_gpu_tensor *sv_hc = st->hc, *sv_pos = st->pos;
    ds4_gpu_tensor *sv_kc = q->qsa_kc[0], *sv_vc = q->qsa_vc[0], *sv_ikc = q->qsa_ikc[0], *sv_ikr = q->qsa_ikrem[0];
    const uint32_t sv_n = st->n, sv_p0 = st->pos0, sv_cap = st->graph_pos_cap;
    const int sv_ver = q->spec_verify, sv_gr = st->graph;

    st->hc = hc_dst; st->n = n; st->pos0 = pos0;
    st->pos = (ds4_gpu_tensor *)pos_dev; st->graph_pos_cap = pos_cap;
    if (!pos_dev) st->graph = 0;
    q->spec_verify = 0;
    q->qsa_kc[0] = q->mtp_qsa_kc; q->qsa_vc[0] = q->mtp_qsa_vc;
    q->qsa_ikc[0] = q->mtp_qsa_ikc; q->qsa_ikrem[0] = q->mtp_qsa_ikrem;

    bool ok = qwen4_hc_pre_fwd(m, st, mt->ql.hc_attn_norm, mt->ql.hc_attn_w_down, mt->ql.hc_attn_w_up, mt->ql.hc_attn_inj, NULL) &&
              qwen4_attn_layer_fwd(m, st, &mt->ql, 0u, NULL) &&
              ds4_gpu_qwen4_hc_inject_tensor(st->hc, q->hc_inj, q->sub, HC, E, n) &&
              qwen4_hc_pre_fwd(m, st, mt->ql.hc_ffn_norm, mt->ql.hc_ffn_w_down, mt->ql.hc_ffn_w_up, mt->ql.hc_ffn_inj, NULL) &&
              qwen4_moe_layer_fwd(m, st, &mt->l, &mt->ql, DS4_N_LAYER, NULL, NULL) &&
              ds4_gpu_qwen4_hc_inject_tensor(st->hc, q->hc_inj, st->y, HC, E, n);

    st->hc = sv_hc; st->n = sv_n; st->pos0 = sv_p0;
    st->pos = sv_pos; st->graph_pos_cap = sv_cap; st->graph = sv_gr;
    q->spec_verify = sv_ver;
    q->qsa_kc[0] = sv_kc; q->qsa_vc[0] = sv_vc; q->qsa_ikc[0] = sv_ikc; q->qsa_ikrem[0] = sv_ikr;
    if (!ok) return false;

    if (snap_ikrem && !ds4_gpu_tensor_copy(q->mtp_ikrem_snap, 0, q->mtp_qsa_ikrem, 0,
                                           (uint64_t)c->idx_compress_ratio * 128u * 4u))
        return false;
    if (!do_head) return true;

    const uint64_t hce_bytes = (uint64_t)HC * E * 4u;
    if (!ds4_gpu_tensor_copy(q->mtp_hc_chain, 0, hc_dst, (uint64_t)(n - 1u) * hce_bytes, hce_bytes))
        return false;
    st->hc = q->mtp_hc_chain; st->n = 1u;
    ok = qwen4_hc_pre_fwd(m, st, mt->out_hc_norm, mt->out_hc_w_down, mt->out_hc_w_up, NULL, NULL);
    st->hc = sv_hc; st->n = sv_n;
    if (!ok) return false;

    ds4_gpu_tensor *lv = ds4_gpu_tensor_view(q->mtp_logits, (uint64_t)logit_row_out * V * 4u, V * 4u);
    ok = lv && q4_mtp_proj(lv, m, w->output, st->xn, 1u, 0);
    if (ok) {
        if (q->mtp_dev_sample) {
            ds4_gpu_sample_params sp = st->samp;
            sp.stream = 1u;
            ok = ds4_gpu_v41_sample_tensor(am_out, lv, 0u, 1u, V, last_pos_dev, last_tok_dev, &sp, NULL) != 0;
        } else {
            ok = ds4_gpu_qwen4_argmax_prob_tensor(am_out, lv, 0u, V) != 0;
        }
    }
    ds4_gpu_tensor_free(lv);
    return ok;
}

static bool qwen4_mtp_layer_body(ds4_engine *e, ds4_v41_state *st, ds4_gpu_tensor *hc_in,
                                 ds4_gpu_tensor *hc_dst, const ds4_gpu_tensor *tok_dev,
                                 const ds4_gpu_tensor *pos_dev, uint32_t n, uint32_t pos0,
                                 uint32_t pos_cap, int do_head, uint32_t logit_row_out,
                                 ds4_gpu_tensor *am_out, const ds4_gpu_tensor *last_pos_dev,
                                 const ds4_gpu_tensor *last_tok_dev, int snap_ikrem) {
#ifdef __APPLE__
    if (ds4_gpu_begin_commands() == 0) return false;
    (void)ds4_gpu_v41_set_half_prefill(st->half_prefill);
    const bool body_ok = qwen4_mtp_layer_body_impl(e, st, hc_in, hc_dst, tok_dev, pos_dev, n, pos0, pos_cap,
                                                   do_head, logit_row_out, am_out, last_pos_dev, last_tok_dev, snap_ikrem);
    (void)ds4_gpu_v41_set_half_prefill(0);
    const int end_ok = ds4_gpu_end_commands();
    return body_ok && end_ok != 0;
#else
    return qwen4_mtp_layer_body_impl(e, st, hc_in, hc_dst, tok_dev, pos_dev, n, pos0, pos_cap,
                                     do_head, logit_row_out, am_out, last_pos_dev, last_tok_dev, snap_ikrem);
#endif
}

static bool q4_mtp_prep_vrows(ds4_v41_state *st, uint32_t p0, uint32_t count) {
    st->vrows_on = 0;
    if (!st->vimg || !st->vimg->row_of || !st->vimg->embd) return true;
    int any = 0;
    int32_t loc[16];
    int32_t *rows = (count <= 16u) ? loc : xmalloc((size_t)count * 4u);
    for (uint32_t i = 0; i < count; i++) {
        const uint32_t p = p0 + i;
        rows[i] = p < st->vimg->np ? st->vimg->row_of[p] : -1;
        any |= rows[i] >= 0;
    }
    const bool ok = !any || ds4_gpu_tensor_write(st->vrows, 0, rows, (uint64_t)count * 4u) != 0;
    if (rows != loc) free(rows);
    if (ok) st->vrows_on = any;
    return ok;
}

bool qwen4_mtp_prefill_chunk(ds4_engine *e, ds4_v41_state *st, const int32_t *ids, uint32_t n) {
    ds4_qwen4_state *q = st->q4;
    if (!q || !q->mtp_active || n == 0u) return true;
    if (!qwen4_kv_ensure(st, q->mtp_n_past + n)) return false;
    const uint64_t hce_bytes = (uint64_t)g_ds4_qwen4.n_hc * DS4_N_EMBD * 4u;
    if (!ds4_gpu_tensor_copy(q->mtp_hc_chain, 0, st->hc, (uint64_t)(n - 1u) * hce_bytes, hce_bytes))
        return false;
    if (q->mtp_has_prev) {
        if (!q4_mtp_prep_vrows(st, st->pos0, 1u) ||
            !ds4_gpu_tensor_write(q->mtp_tok, 0, &ids[0], 4u)) { st->vrows_on = 0; return false; }
        ds4_gpu_tensor *tv = ds4_gpu_tensor_view(q->mtp_tok, 0u, 4u);
        const bool ok = tv && qwen4_mtp_layer_body(e, st, q->mtp_prev_hc, q->mtp_hc_work, tv, NULL,
                                                   1u, q->mtp_n_past, q->mtp_n_past, 0, 0u, NULL, NULL, NULL, 0);
        ds4_gpu_tensor_free(tv);
        st->vrows_on = 0;
        if (!ok) return false;
        q->mtp_n_past += 1u;
    }
    if (n > 1u) {
        const uint32_t m = n - 1u;
        const uint32_t b0 = 0u;
        for (uint32_t off = b0; off < m; ) {
            const uint32_t ck = (m - off < q->cap_tok) ? (m - off) : q->cap_tok;
            if (!q4_mtp_prep_vrows(st, st->pos0 + 1u + off, ck) ||
                !ds4_gpu_tensor_write(st->tok, 0, &ids[1u + off], (uint64_t)ck * 4u)) {
                st->vrows_on = 0; return false;
            }
            ds4_gpu_tensor *hv = ds4_gpu_tensor_view(st->hc, (uint64_t)off * hce_bytes, (uint64_t)ck * hce_bytes);
            ds4_gpu_tensor *tv = ds4_gpu_tensor_view(st->tok, 0u, (uint64_t)ck * 4u);
            ds4_gpu_tensor *dv = (ck <= 10u) ? ds4_gpu_tensor_view(q->mtp_hc_work, 0u, (uint64_t)ck * hce_bytes) : NULL;
            ds4_gpu_tensor *dst = (ck <= 10u) ? dv : hv;
            const bool ok = hv && tv && dst && qwen4_mtp_layer_body(e, st, hv, dst, tv, NULL,
                                ck, q->mtp_n_past, q->mtp_n_past + ck - 1u, 0, 0u, NULL, NULL, NULL, 0);
            ds4_gpu_tensor_free(hv); ds4_gpu_tensor_free(tv); ds4_gpu_tensor_free(dv);
            st->vrows_on = 0;
            if (!ok) return false;
            q->mtp_n_past += ck;
            off += ck;
        }
    }
    if (!ds4_gpu_tensor_copy(q->mtp_prev_hc, 0, q->mtp_hc_chain, 0, hce_bytes)) return false;
    q->mtp_has_prev = 1;
    return true;
}

static bool q4_mtp_step0_exec(ds4_engine *e, ds4_v41_state *st, const int32_t *step_toks, uint32_t m0,
                              uint32_t sample_pos, int32_t *tok_out, float *prob_out) {
    ds4_qwen4_state *q = st->q4;
    const uint32_t pos0 = q->mtp_n_past;
    const uint64_t hce_bytes = (uint64_t)g_ds4_qwen4.n_hc * DS4_N_EMBD * 4u;
    const int use_graph = v41_graph_allowed(st) && !q->mtp_graph_off && q->mtp_g0_warm[m0] > 0u;
    for (uint32_t i = 0u; i < m0; i++) {
        q->mtp_p_tok[i] = step_toks[i];
        q->mtp_p_pos[i] = (int32_t)(pos0 + i);
    }
    q->mtp_p_pos[m0] = (int32_t)sample_pos;
    if (!use_graph) {
        if (!ds4_gpu_tensor_write(q->mtp_tok, 0, q->mtp_p_tok, (uint64_t)m0 * 4u) ||
            !ds4_gpu_tensor_write(q->mtp_pos, 0, q->mtp_p_pos, (uint64_t)(m0 + 1u) * 4u))
            return false;
        ds4_gpu_tensor *hv = ds4_gpu_tensor_view(q->mtp_hc_main, 0u, (uint64_t)m0 * hce_bytes);
        ds4_gpu_tensor *dw = ds4_gpu_tensor_view(q->mtp_hc_work, 0u, (uint64_t)m0 * hce_bytes);
        ds4_gpu_tensor *tv = ds4_gpu_tensor_view(q->mtp_tok, 0u, (uint64_t)m0 * 4u);
        ds4_gpu_tensor *pv = ds4_gpu_tensor_view(q->mtp_pos, 0u, (uint64_t)m0 * 4u);
        ds4_gpu_tensor *lp = ds4_gpu_tensor_view(q->mtp_pos, (uint64_t)m0 * 4u, 4u);
        ds4_gpu_tensor *lt = ds4_gpu_tensor_view(q->mtp_tok, (uint64_t)(m0 - 1u) * 4u, 4u);
        const bool ok = hv && dw && tv && pv && lp && lt &&
                        qwen4_mtp_layer_body(e, st, hv, dw, tv, pv, m0, pos0, pos0 + m0 - 1u,
                                             1, 0u, q->mtp_am, lp, lt, 1) &&
                        ds4_gpu_synchronize() &&
                        ds4_gpu_tensor_read(q->mtp_am, 0, q->mtp_p_am, 16u);
        ds4_gpu_tensor_free(hv); ds4_gpu_tensor_free(dw); ds4_gpu_tensor_free(tv);
        ds4_gpu_tensor_free(pv); ds4_gpu_tensor_free(lp); ds4_gpu_tensor_free(lt);
        if (!ok) return false;
        q->mtp_g0_warm[m0]++;
    } else {
        __sync_synchronize();
        const uint64_t cur_gen = ds4_gpu_v41_scratch_generation();
        if (q->mtp_g_step0[m0] && q->mtp_g0_gen[m0] != cur_gen) {
            ds4_gpu_decode_graph_free(q->mtp_g_step0[m0]);
            q->mtp_g_step0[m0] = NULL;
        }
        if (!q->mtp_g_step0[m0] || pos0 < q->mtp_g0_lo[m0] || pos0 + m0 - 1u > q->mtp_g0_cap[m0]) {
            if (q->mtp_g_step0[m0]) { ds4_gpu_decode_graph_free(q->mtp_g_step0[m0]); q->mtp_g_step0[m0] = NULL; }
            uint32_t cap = ((pos0 + m0 - 1u) / Q4_MTP_DGRAPH_BUCKET + 1u) * Q4_MTP_DGRAPH_BUCKET - 1u;
            const uint32_t lim = q->kv_cap ? q->kv_cap : st->ctx;
            if (cap >= lim) cap = lim - 1u;
            if (!ds4_gpu_qwen4_graph_scratch_prepare(cap)) return false;
            st->graph = 1; st->graph_pos_lo = pos0; st->graph_pos_cap = cap;
            if (!ds4_gpu_decode_graph_capture_begin()) {
                st->graph = 0; q->mtp_graph_off = 1;
                return q4_mtp_step0_exec(e, st, step_toks, m0, sample_pos, tok_out, prob_out);
            }
            ds4_gpu_tensor *hv = ds4_gpu_tensor_view(q->mtp_hc_main, 0u, (uint64_t)m0 * hce_bytes);
            ds4_gpu_tensor *dw = ds4_gpu_tensor_view(q->mtp_hc_work, 0u, (uint64_t)m0 * hce_bytes);
            ds4_gpu_tensor *tv = ds4_gpu_tensor_view(q->mtp_tok, 0u, (uint64_t)m0 * 4u);
            ds4_gpu_tensor *pv = ds4_gpu_tensor_view(q->mtp_pos, 0u, (uint64_t)m0 * 4u);
            ds4_gpu_tensor *lp = ds4_gpu_tensor_view(q->mtp_pos, (uint64_t)m0 * 4u, 4u);
            ds4_gpu_tensor *lt = ds4_gpu_tensor_view(q->mtp_tok, (uint64_t)(m0 - 1u) * 4u, 4u);
            const bool ok = hv && dw && tv && pv && lp && lt &&
                            ds4_gpu_tensor_write_zerocopy(q->mtp_tok, 0, q->mtp_p_tok, (uint64_t)m0 * 4u) &&
                            ds4_gpu_tensor_write_zerocopy(q->mtp_pos, 0, q->mtp_p_pos, (uint64_t)(m0 + 1u) * 4u) &&
                            qwen4_mtp_layer_body(e, st, hv, dw, tv, pv, m0, pos0, cap, 1, 0u, q->mtp_am, lp, lt, 1) &&
                            ds4_gpu_tensor_read_zerocopy(q->mtp_p_am, q->mtp_am, 0, 16u);
            ds4_gpu_tensor_free(hv); ds4_gpu_tensor_free(dw); ds4_gpu_tensor_free(tv);
            ds4_gpu_tensor_free(pv); ds4_gpu_tensor_free(lp); ds4_gpu_tensor_free(lt);
            st->graph = 0;
            void *exec = ds4_gpu_decode_graph_capture_end();
            if (!ok || !exec) {
                if (exec) ds4_gpu_decode_graph_free(exec);
                q->mtp_graph_off = 1;
                return q4_mtp_step0_exec(e, st, step_toks, m0, sample_pos, tok_out, prob_out);
            }
            q->mtp_g_step0[m0] = exec; q->mtp_g0_lo[m0] = pos0; q->mtp_g0_cap[m0] = cap;
            q->mtp_g0_gen[m0] = ds4_gpu_v41_scratch_generation(); q->mtp_gcaps++;
        }
        if (!ds4_gpu_decode_graph_launch(q->mtp_g_step0[m0]) || !ds4_gpu_synchronize()) return false;
        __sync_synchronize();
        q->mtp_gsteps++;
    }
    q->mtp_n_past += m0;
    *tok_out = q->mtp_p_am[0];
    *prob_out = q->mtp_dev_sample ? 1.0f : ((const float *)q->mtp_p_am)[1];
    return true;
}

static bool q4_mtp_chain_exec(ds4_engine *e, ds4_v41_state *st, int32_t tok_in, uint32_t mtp_pos,
                              uint32_t sample_pos, uint32_t logit_row, int32_t *tok_out, float *prob_out) {
    ds4_qwen4_state *q = st->q4;
    const uint64_t hce_bytes = (uint64_t)g_ds4_qwen4.n_hc * DS4_N_EMBD * 4u;
    const uint32_t slot = logit_row < 10u ? logit_row : 0u;
    const int use_graph = (logit_row < 10u) && v41_graph_allowed(st) && !q->mtp_graph_off && q->mtp_gc_warm[slot] > 0u;
    q->mtp_p_tok[0] = tok_in;
    q->mtp_p_pos[0] = (int32_t)mtp_pos;
    q->mtp_p_pos[1] = (int32_t)sample_pos;
    if (!use_graph) {
        if (!ds4_gpu_tensor_write(q->mtp_tok, 0, q->mtp_p_tok, 4u) ||
            !ds4_gpu_tensor_write(q->mtp_pos, 0, q->mtp_p_pos, 8u))
            return false;
        ds4_gpu_tensor *dw = ds4_gpu_tensor_view(q->mtp_hc_work, 0u, hce_bytes);
        ds4_gpu_tensor *tv = ds4_gpu_tensor_view(q->mtp_tok, 0u, 4u);
        ds4_gpu_tensor *pv = ds4_gpu_tensor_view(q->mtp_pos, 0u, 4u);
        ds4_gpu_tensor *lp = ds4_gpu_tensor_view(q->mtp_pos, 4u, 4u);
        const bool ok = dw && tv && pv && lp &&
                        qwen4_mtp_layer_body(e, st, q->mtp_hc_chain, dw, tv, pv, 1u, mtp_pos, mtp_pos,
                                             1, logit_row, q->mtp_am, lp, tv, 0) &&
                        ds4_gpu_synchronize() &&
                        ds4_gpu_tensor_read(q->mtp_am, 0, q->mtp_p_am, 16u);
        ds4_gpu_tensor_free(dw); ds4_gpu_tensor_free(tv); ds4_gpu_tensor_free(pv); ds4_gpu_tensor_free(lp);
        if (!ok) return false;
        if (logit_row < 10u) q->mtp_gc_warm[slot]++;
    } else {
        __sync_synchronize();
        const uint64_t cur_gen = ds4_gpu_v41_scratch_generation();
        if (q->mtp_g_chain[slot] && q->mtp_gc_gen[slot] != cur_gen) {
            ds4_gpu_decode_graph_free(q->mtp_g_chain[slot]); q->mtp_g_chain[slot] = NULL;
        }
        if (!q->mtp_g_chain[slot] || mtp_pos < q->mtp_gc_lo[slot] || mtp_pos > q->mtp_gc_cap[slot]) {
            if (q->mtp_g_chain[slot]) { ds4_gpu_decode_graph_free(q->mtp_g_chain[slot]); q->mtp_g_chain[slot] = NULL; }
            uint32_t cap = (mtp_pos / Q4_MTP_DGRAPH_BUCKET + 1u) * Q4_MTP_DGRAPH_BUCKET - 1u;
            const uint32_t lim = q->kv_cap ? q->kv_cap : st->ctx;
            if (cap > lim - 1u) cap = lim - 1u;
            if (!ds4_gpu_qwen4_graph_scratch_prepare(cap)) return false;
            st->graph = 1; st->graph_pos_lo = mtp_pos; st->graph_pos_cap = cap;
            if (!ds4_gpu_decode_graph_capture_begin()) {
                st->graph = 0; q->mtp_graph_off = 1;
                return q4_mtp_chain_exec(e, st, tok_in, mtp_pos, sample_pos, logit_row, tok_out, prob_out);
            }
            ds4_gpu_tensor *dw = ds4_gpu_tensor_view(q->mtp_hc_work, 0u, hce_bytes);
            ds4_gpu_tensor *tv = ds4_gpu_tensor_view(q->mtp_tok, 0u, 4u);
            ds4_gpu_tensor *pv = ds4_gpu_tensor_view(q->mtp_pos, 0u, 4u);
            ds4_gpu_tensor *lp = ds4_gpu_tensor_view(q->mtp_pos, 4u, 4u);
            const bool ok = dw && tv && pv && lp &&
                            ds4_gpu_tensor_write_zerocopy(q->mtp_tok, 0, q->mtp_p_tok, 4u) &&
                            ds4_gpu_tensor_write_zerocopy(q->mtp_pos, 0, q->mtp_p_pos, 8u) &&
                            qwen4_mtp_layer_body(e, st, q->mtp_hc_chain, dw, tv, pv, 1u, mtp_pos, cap,
                                                 1, logit_row, q->mtp_am, lp, tv, 0) &&
                            ds4_gpu_tensor_read_zerocopy(q->mtp_p_am, q->mtp_am, 0, 16u);
            ds4_gpu_tensor_free(dw); ds4_gpu_tensor_free(tv); ds4_gpu_tensor_free(pv); ds4_gpu_tensor_free(lp);
            st->graph = 0;
            void *exec = ds4_gpu_decode_graph_capture_end();
            if (!ok || !exec) {
                if (exec) ds4_gpu_decode_graph_free(exec);
                q->mtp_graph_off = 1;
                return q4_mtp_chain_exec(e, st, tok_in, mtp_pos, sample_pos, logit_row, tok_out, prob_out);
            }
            q->mtp_g_chain[slot] = exec; q->mtp_gc_lo[slot] = mtp_pos; q->mtp_gc_cap[slot] = cap;
            q->mtp_gc_gen[slot] = ds4_gpu_v41_scratch_generation(); q->mtp_gcaps++;
        }
        if (!ds4_gpu_decode_graph_launch(q->mtp_g_chain[slot]) || !ds4_gpu_synchronize()) return false;
        __sync_synchronize();
        q->mtp_gsteps++;
    }
    *tok_out = q->mtp_p_am[0];
    *prob_out = q->mtp_dev_sample ? 1.0f : ((const float *)q->mtp_p_am)[1];
    return true;
}

static bool q4_mtp_sync_ckpt(ds4_engine *e, ds4_v41_state *st, const int32_t *fed, uint32_t nf, bool *mtp_dirty) {
    if (!*mtp_dirty) return true;
    ds4_qwen4_state *q = st->q4;
    const uint64_t hce_bytes = (uint64_t)g_ds4_qwen4.n_hc * DS4_N_EMBD * 4u;
    const uint32_t a = (st->n_past > q->mtp_n_past + 1u) ? (st->n_past - 1u - q->mtp_n_past) : 0u;
    if (a > nf || a >= 10u) return false;
    if (a > 0u) {
        if (!ds4_gpu_tensor_write(q->mtp_tok, 0, fed + (nf - a), (uint64_t)a * 4u)) return false;
        ds4_gpu_tensor *hv = ds4_gpu_tensor_view(q->mtp_hc_main, 0u, (uint64_t)a * hce_bytes);
        ds4_gpu_tensor *dw = ds4_gpu_tensor_view(q->mtp_hc_work, 0u, (uint64_t)a * hce_bytes);
        ds4_gpu_tensor *tv = ds4_gpu_tensor_view(q->mtp_tok, 0u, (uint64_t)a * 4u);
        const bool ok = hv && dw && tv &&
                        qwen4_mtp_layer_body(e, st, hv, dw, tv, NULL, a, q->mtp_n_past, q->mtp_n_past + a - 1u,
                                             0, 0u, NULL, NULL, NULL, 0);
        ds4_gpu_tensor_free(hv);
        ds4_gpu_tensor_free(dw);
        ds4_gpu_tensor_free(tv);
        if (!ok) return false;
        q->mtp_n_past += a;
    }
    if (!ds4_gpu_tensor_copy(q->mtp_prev_hc, 0u, q->mtp_hc_main, (uint64_t)a * hce_bytes, hce_bytes))
        return false;
    q->mtp_has_prev = 1;
    *mtp_dirty = false;
    return true;
}

int qwen4_mtp_decode_loop(ds4_engine *e, ds4_v41_state *st, ds4_gpu_tensor *am, int tok,
                          int n_predict, int eos, ds4_v41_emit_fn emit, void *ud,
                          int *produced_io, bool *hit_eos_out, bool *ok_out,
                          uint32_t *spec_rounds_out, uint32_t *spec_off_out, uint32_t *spec_acc_out,
                          int32_t *fed_out, uint32_t *nf_io, uint32_t *last_row_out) {
    ds4_qwen4_state *q = st->q4;
    const uint64_t hce_bytes = (uint64_t)g_ds4_qwen4.n_hc * DS4_N_EMBD * 4u;
    if (!ds4_gpu_tensor_copy(q->mtp_hc_main, 0, q->mtp_prev_hc, 0, hce_bytes)) { *ok_out = false; return 0; }
    uint32_t m0 = 1u;
    int32_t step0_toks[DS4_MTP_MAX_BLOCK + 2u];
    step0_toks[0] = (int32_t)tok;

    const uint32_t cfg_k = g_ds4_v41_verify_k ? g_ds4_v41_verify_k : Q4_MTP_DEF_K;
    const uint32_t K = (cfg_k > DS4_V41_GEMV_MAX_TOK - 1u) ? (DS4_V41_GEMV_MAX_TOK - 1u) : cfg_k;
    uint32_t spec_rounds = 0u, spec_acc = 0u, spec_off = 0u, spec_hist[DS4_MTP_MAX_BLOCK + 1u] = {0};
    double ms_draft = 0.0, ms_verify = 0.0, ms_rb = 0.0;
    bool stop = false, ok = true, mtp_dirty = false;

    while (!stop && *produced_io < n_predict) {
        (*produced_io)++;
        if (g_ds4_v41_emit_trace) fprintf(stderr, "[emit] %u %d\n", st->n_past, tok);
        if (emit && emit(tok, ud) != 0) { if (tok == eos) *hit_eos_out = true; break; }
        if (tok == eos) { *hit_eos_out = true; break; }
        if (*produced_io >= n_predict) break;
        if (st->n_past + 1u > st->ctx) { fprintf(stderr, "\n[v41] 上下文满 %u\n", st->ctx); break; }

        const uint32_t rem_pred = (uint32_t)(n_predict - *produced_io);
        const uint32_t room_ctx = st->ctx - st->n_past - 1u;
        uint32_t max_k = (rem_pred > 1u && room_ctx > 0u) ? K : 0u;
        if (max_k > rem_pred) max_k = rem_pred;
        if (max_k > room_ctx) max_k = room_ctx;
        if (!qwen4_kv_ensure(st, st->n_past + 1u + max_k)) { ok = false; break; }

        if (max_k == 0u) {
            if (!q4_mtp_sync_ckpt(e, st, fed_out, nf_io ? *nf_io : 0u, &mtp_dirty)) { ok = false; break; }
            int32_t nt = 0;
            if (v41_graph_ready(st)) {
                if (!v41_graph_step(e, st, (int32_t)tok, &nt)) { ok = false; break; }
                const int32_t t1 = (int32_t)tok;
                if (fed_out && nf_io) fed_out[(*nf_io)++] = t1;
                if (last_row_out) *last_row_out = 0u;
                if (!ds4_gpu_tensor_write(q->mtp_tok, 0, &t1, 4u)) { ok = false; break; }
                ds4_gpu_tensor *tv1 = ds4_gpu_tensor_view(q->mtp_tok, 0u, 4u);
                const bool mok = tv1 && qwen4_mtp_layer_body(e, st, q->mtp_prev_hc, q->mtp_hc_work, tv1, NULL,
                                                              1u, q->mtp_n_past, q->mtp_n_past, 0, 0u, NULL, NULL, NULL, 0);
                ds4_gpu_tensor_free(tv1);
                if (!mok || !ds4_gpu_tensor_copy(q->mtp_prev_hc, 0u, q->mtp_hc_main, 0u, hce_bytes)) { ok = false; break; }
                q->mtp_n_past += 1u;
                q->mtp_has_prev = 1;
            } else {
                const int32_t t1 = (int32_t)tok;
                if (!qwen4_forward(e, st, &t1, 1u) || !v41_device_next(st, am, 0u, 1u, NULL, &nt)) { ok = false; break; }
                if (fed_out && nf_io) fed_out[(*nf_io)++] = t1;
                if (last_row_out) *last_row_out = 0u;
            }
            tok = (int)nt;
            continue;
        }

        const double td0 = now_sec();
        const uint32_t pos_round = st->n_past;
        int32_t batch[DS4_MTP_MAX_BLOCK + 2u];
        batch[0] = (int32_t)tok;
        uint32_t k = 0u;
        float last_p = 1.0f;
        if (!q4_mtp_step0_exec(e, st, step0_toks, m0, pos_round, &batch[1], &last_p)) { ok = false; break; }
        k = 1u;
        while (k < max_k && (g_ds4_v41_verify_k || q->mtp_dev_sample || last_p >= Q4_MTP_EARLY_STOP_P)) {
            if (!q4_mtp_chain_exec(e, st, batch[k], q->mtp_n_past + k - 1u, pos_round + k,
                                   q->mtp_dev_sample ? k : 0u, &batch[k + 1u], &last_p)) {
                ok = false; break;
            }
            k++;
        }
        if (!ok) break;
        if (k > 1u && !ds4_gpu_tensor_copy(q->mtp_qsa_ikrem, 0u, q->mtp_ikrem_snap, 0u,
                                           (uint64_t)g_ds4_qwen4.idx_compress_ratio * 128u * 4u)) {
            ok = false; break;
        }
        const double td1 = now_sec();
        ms_draft += (td1 - td0) * 1e3;

        const uint32_t nb = 1u + k;
        int32_t want[DS4_MTP_MAX_BLOCK + 2u];
        const double tv0 = now_sec();
        if (v41_graph_batch_ready(st, nb) && v41_graph_batch_launch(e, st, batch, nb)) {
            if (!v41_graph_batch_wait(e, st, want)) { ok = false; break; }
        } else {
            q->spec_verify = 1;
            const bool fok = qwen4_forward(e, st, batch, nb);
            q->spec_verify = 0;
            if (!fok || !v41_device_next(st, am, 0u, nb, batch, want)) { ok = false; break; }
        }
        const double tv1 = now_sec();
        ms_verify += (tv1 - tv0) * 1e3;

        uint32_t a = 0u;
        while (a < k && want[a] == batch[a + 1u]) a++;
        const double tr0 = now_sec();
        if (!qwen4_spec_rollback(e, st, pos_round, 1u + a, nb)) { ok = false; break; }
        ms_rb += (now_sec() - tr0) * 1e3;
        if (fed_out && nf_io) for (uint32_t i = 0u; i <= a; i++) fed_out[(*nf_io)++] = batch[i];
        if (last_row_out) *last_row_out = a;
        mtp_dirty = true;

        spec_rounds++; spec_acc += a; spec_off += k;
        if (a <= DS4_MTP_MAX_BLOCK) spec_hist[a]++;

        const int tok_next = (int)want[a];
        for (uint32_t i = 0u; i < a; i++) {
            if (*produced_io >= n_predict) { stop = true; break; }
            (*produced_io)++;
            const int t = (int)batch[i + 1u];
            if (g_ds4_v41_emit_trace) fprintf(stderr, "[emit] %u %d\n", st->n_past - a + i, t);
            if ((emit && emit(t, ud) != 0) || t == eos) {
                if (t == eos) *hit_eos_out = true;
                stop = true;
                break;
            }
            step0_toks[i] = t;
        }
        if (stop) break;
        m0 = 1u + a;
        step0_toks[a] = (int32_t)tok_next;
        tok = tok_next;
    }
    if (ok && mtp_dirty && !q4_mtp_sync_ckpt(e, st, fed_out, nf_io ? *nf_io : 0u, &mtp_dirty)) ok = false;

    if (spec_rounds) {
        const double R = (double)spec_rounds, ea = 1.0 + (double)spec_acc / R;
        const double per = (ms_draft + ms_verify + ms_rb) / R;
        fprintf(stderr, "\n[v41] DSpark: %u 轮(MTP), 平均接受 %.2f/%u 位; 直方图",
                spec_rounds, (double)spec_acc / R, K);
        for (uint32_t i = 0u; i <= K; i++) fprintf(stderr, " %u:%u", i, spec_hist[i]);
        fprintf(stderr, "\n[v41] 一轮 %.1f ms = 草稿 %.1f + 验证 %.1f + 回滚 %.1f"
                        "; 产出 %.2f token ⇒ %.1f ms/token (MTP图 %u 步/%u 捕获)\n",
                per, ms_draft / R, ms_verify / R, ms_rb / R, ea, per / ea, q->mtp_gsteps, q->mtp_gcaps);
    }
    *spec_rounds_out = spec_rounds;
    *spec_off_out = spec_off;
    *spec_acc_out = spec_acc;
    *ok_out = ok;
    return ok ? 1 : 0;
}
#endif /* !DS4_NO_GPU */
typedef int ds4_core_qwen4_mtp_nonempty_tu;
