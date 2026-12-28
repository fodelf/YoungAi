/* core_qwen4_forward.c — Qwen4-35B-A3B incremental GPU forward pass. */
#include "core_internal.h"
#include "core_qwen4.h"
#include "core_qwen4_lora.h"
#include "young_gpu_bwd.h"
#include "vq_fmt.h"

#ifndef DS4_NO_GPU
bool qwen4_proj(ds4_gpu_tensor *out, const ds4_model *m, const ds4_tensor *w,
                const ds4_gpu_tensor *x, uint32_t n_tok, int round_bf16) {
    const uint64_t in_d = w->dim[0], out_d = w->dim[1];
    if (w->type == DS4_TENSOR_Q4_K) {
        return ds4_gpu_v41_matmul_q4k_tensor(out, m->map, m->size, w->abs_offset,
                                             in_d, out_d, x, n_tok, round_bf16) != 0;
    }
    if (n_tok <= DS4_V41_GEMV_MAX_TOK && round_bf16 && w->type == DS4_TENSOR_BF16 && (in_d % 256u) == 0u) {
        return ds4_gpu_qwen4_matmul_bf16_round_tensor(out, m->map, m->size, w->abs_offset, in_d, out_d, x, n_tok) != 0;
    }
    int ok = (w->type == DS4_TENSOR_BF16)
        ? ds4_gpu_v41_matmul_bf16_tensor(out, m->map, m->size, w->abs_offset, in_d, out_d, x, n_tok)
        : ds4_gpu_v41_matmul_f32_tensor(out, m->map, m->size, w->abs_offset, in_d, out_d, x, n_tok);
    if (!ok) return false;
    if (round_bf16 && !ds4_gpu_v41_round_bf16_tensor(out, (uint64_t)n_tok * out_d)) return false;
    return true;
}
bool qwen4_proj_lora(ds4_gpu_tensor *out, const ds4_model *m, const ds4_tensor *w,
                     const ds4_gpu_tensor *x, uint32_t n_tok, int round_bf16,
                     const ds4_v41_state *st, uint32_t il, int slot) {
    if (!qwen4_proj(out, m, w, x, n_tok, round_bf16)) return false;
    return q4_lora_apply(st, il, slot, out, x, n_tok, round_bf16);
}
#define q4_proj qwen4_proj

bool qwen4_hc_pre_fwd(const ds4_model *m, ds4_v41_state *st, const ds4_tensor *wnorm,
                      const ds4_tensor *wdown, const ds4_tensor *wup, const ds4_tensor *winj,
                      ds4_gpu_tensor *mid_raw_save) {
    ds4_qwen4_state *q = st->q4;
    const ds4_qwen4_cfg *c = &g_ds4_qwen4;
    const uint32_t n = st->n, E = DS4_N_EMBD, HC = (uint32_t)c->n_hc;
    if (!ds4_gpu_qwen4_group_rmsnorm_tensor(q->hn, st->hc, m->map, m->size, wnorm->abs_offset,
                                            HC, E, n, DS4_RMS_EPS, 1))
        return false;
    if (n <= DS4_V41_GEMV_MAX_TOK && !mid_raw_save && HC == 4u && c->hc_lowrank == 256 && (E % 256u) == 0u &&
        wdown->type == DS4_TENSOR_BF16 && wup->type == DS4_TENSOR_BF16 &&
        (!winj || winj->type == DS4_TENSOR_F32)) {
        if (!ds4_gpu_qwen4_hc_down_inj_tensor(q->hc_mid, winj ? q->hc_inj : NULL, m->map, m->size,
                                              wdown->abs_offset, winj ? winj->abs_offset : 0u,
                                              q->hn, HC * E, (uint32_t)c->hc_lowrank, HC, n))
            return false;
        return ds4_gpu_qwen4_hc_up_mix_tensor(st->xn, m->map, m->size, wup->abs_offset,
                                              q->hc_mid, q->hn, E, n) != 0;
    }
    if (!q4_proj(q->hc_mid, m, wdown, q->hn, n, 0)) return false;
    if (mid_raw_save &&
        !ds4_gpu_tensor_copy(mid_raw_save, 0, q->hc_mid, 0, (uint64_t)n * (uint64_t)c->hc_lowrank * 4u))
        return false;
    if (!ds4_gpu_qwen4_hc_silu_div_tensor(q->hc_mid, (uint64_t)n * (uint64_t)c->hc_lowrank, (float)HC))
        return false;
    if (!q4_proj(q->hc_mix, m, wup, q->hc_mid, n, 0)) return false;
    if (!ds4_gpu_qwen4_hc_mix_tensor(st->xn, q->hn, q->hc_mix, HC, E, n)) return false;
    if (winj && !q4_proj(q->hc_inj, m, winj, q->hn, n, 0)) return false;
    return true;
}

bool qwen4_gdn_layer_fwd(const ds4_model *m, ds4_v41_state *st, const ds4_qwen4_layer_weights *ql, uint32_t il) {
    ds4_qwen4_state *q = st->q4;
    const uint32_t n = st->n;
    const uint32_t lil = (il < DS4_N_LAYER && ql == &g_ds4_q4_weights.layer[il]) ? il : DS4_N_LAYER;
    if (!qwen4_proj_lora(q->gdn_qkv, m, ql->ssm_in, st->xn, n, 1, st, lil, Q4L_ATTN_IN0)) return false;
    if (!qwen4_proj_lora(q->gdn_z, m, ql->ssm_gate, st->xn, n, 1, st, lil, Q4L_ATTN_IN1)) return false;
    if (n <= DS4_V41_GEMV_MAX_TOK && ql->ssm_alpha->type == DS4_TENSOR_BF16 && ql->ssm_beta->type == DS4_TENSOR_BF16 &&
        (ql->ssm_alpha->dim[0] % 256u) == 0u) {
        if (!ds4_gpu_qwen4_gdn_ab_bf16_tensor(q->gdn_a, q->gdn_b, m->map, m->size,
                                              ql->ssm_alpha->abs_offset, ql->ssm_beta->abs_offset,
                                              st->xn, (uint32_t)ql->ssm_alpha->dim[0],
                                              (uint32_t)ql->ssm_alpha->dim[1],
                                              (uint32_t)ql->ssm_beta->dim[1], n))
            return false;
    } else {
        if (!q4_proj(q->gdn_a, m, ql->ssm_alpha, st->xn, n, 1)) return false;
        if (!q4_proj(q->gdn_b, m, ql->ssm_beta, st->xn, n, 1)) return false;
    }
    if (q->spec_verify && q->gdn_conv_save[il] &&
        !ds4_gpu_qwen4_conv_save_tensor(q->gdn_conv_save[il], q->gdn_conv[il], q->gdn_qkv,
                                        (uint32_t)(g_ds4_qwen4.lin_conv - 1), 8192u, n, 0))
        return false;
    if (!ds4_gpu_qwen4_gdn_conv_silu_tensor(q->gdn_qkv_c, q->gdn_conv[il], q->gdn_qkv,
                                            m->map, m->size, ql->ssm_conv1d->abs_offset,
                                            8192u, (uint32_t)g_ds4_qwen4.lin_conv, n))
        return false;
    const ds4_qwen4_act_cache *gac = (!q->spec_verify && st->tsave && st->tsave->save_act && !st->tsave->replay &&
                                      st->tsave->q4c && st->tsave->q4c->gdn_on && n >= 32u &&
                                      il >= st->tsave->q4c->layer_lo && il <= st->tsave->q4c->layer_hi)
                                     ? st->tsave->q4c : NULL;
    if (gac) ds4_gpu_qwen4_gdn_cache_bind(&gac->gdn[il], 1);
    const int gdn_ok = q->spec_verify
        ? ds4_gpu_qwen4_gdn_step_verify_tensor(q->gdn_o, q->gdn_S[il], q->gdn_S_alt[il],
                                               q->gdn_save_qkv[il], q->gdn_save_a[il], q->gdn_save_b[il],
                                               q->gdn_qkv_c, q->gdn_a, q->gdn_b, q->gdn_z,
                                               m->map, m->size, ql->ssm_a->abs_offset,
                                               ql->ssm_dt_bias->abs_offset, ql->ssm_norm->abs_offset,
                                               n, DS4_RMS_EPS)
        : ds4_gpu_qwen4_gdn_step_tensor(q->gdn_o, q->gdn_S[il], q->gdn_qkv_c, q->gdn_a, q->gdn_b,
                                        q->gdn_z, m->map, m->size, ql->ssm_a->abs_offset,
                                        ql->ssm_dt_bias->abs_offset, ql->ssm_norm->abs_offset,
                                        n, DS4_RMS_EPS);
    if (gac) ds4_gpu_qwen4_gdn_cache_bind(NULL, 0);
    if (!gdn_ok) return false;
    return qwen4_proj_lora(q->sub, m, ql->ssm_out, q->gdn_o, n, 1, st, lil, Q4L_ATTN_OUT);
}

bool qwen4_attn_layer_fwd(const ds4_model *m, ds4_v41_state *st, const ds4_qwen4_layer_weights *ql,
                          uint32_t il, const ds4_gpu_tensor *frozen_topk) {
    ds4_qwen4_state *q = st->q4;
    const ds4_qwen4_cfg *c = &g_ds4_qwen4;
    const uint32_t n = st->n, pos0 = st->pos0;
    const float eps = DS4_RMS_EPS, theta = DS4_ROPE_FREQ_BASE;
    const uint32_t lil = (il < DS4_N_LAYER && ql == &g_ds4_q4_weights.layer[il]) ? il : DS4_N_LAYER;
    if (!qwen4_proj_lora(q->qsa_qg, m, ql->q, st->xn, n, 1, st, lil, Q4L_ATTN_IN0)) return false;
    if (!qwen4_proj_lora(q->qsa_k, m, ql->k, st->xn, n, 1, st, lil, Q4L_ATTN_IN1)) return false;
    if (!qwen4_proj_lora(q->qsa_v, m, ql->v, st->xn, n, 1, st, lil, Q4L_ATTN_IN2)) return false;

    const ds4_gpu_tensor *pd = st->graph ? st->pos : NULL;
    const uint32_t pcap = st->graph ? st->graph_pos_cap : (pos0 + n - 1u);
    const ds4_q4_mrope mr = { q->mrope_pos_dev, q->mrope_len, q->rope_delta };
    const ds4_q4_mrope *mp = (q->mrope_len || q->rope_delta) ? &mr : NULL;
    if (!ds4_gpu_qwen4_qkv_prep_tensor(q->qsa_q, q->qsa_g, q->qsa_kc[il], q->qsa_vc[il],
                                       q->qsa_qg, q->qsa_k, q->qsa_v, m->map, m->size,
                                       ql->q_norm->abs_offset, ql->k_norm->abs_offset,
                                       n, pos0, pd, DS4_N_HEAD, DS4_N_HEAD_KV, DS4_N_HEAD_DIM,
                                       DS4_N_ROT, theta, eps, mp))
        return false;
    if (frozen_topk) {
        if (!ds4_gpu_qwen4_qsa_attn_fixed_tensor(q->qsa_o, frozen_topk, q->qsa_q,
                                                 q->qsa_kc[il], q->qsa_vc[il], q->qsa_g,
                                                 n, pos0, pd, pcap, DS4_N_HEAD, DS4_N_HEAD_KV,
                                                 DS4_N_HEAD_DIM, (uint32_t)c->idx_compress_ratio,
                                                 (uint32_t)(c->idx_budget / c->idx_compress_ratio)))
            return false;
    } else {
        if (!q4_proj(q->gdn_qkv_c, m, ql->idx_q, st->xn, n, 1)) return false;
        if (!q4_proj(q->qsa_ik, m, ql->idx_k, st->xn, n, 1)) return false;
        ds4_gpu_tensor *ik_save = (q->spec_verify && il < DS4_N_LAYER) ? q->qsa_ikrem_save[il] : NULL;
        if (!ds4_gpu_qwen4_indexer_prep_verify_tensor(q->qsa_iq, q->qsa_ikc[il], q->qsa_ikrem[il], ik_save,
                                                      q->gdn_qkv_c, q->qsa_ik, m->map, m->size,
                                                      ql->idx_q_norm->abs_offset, ql->idx_k_norm->abs_offset,
                                                      n, pos0, pd, (uint32_t)c->idx_heads, (uint32_t)c->idx_dim,
                                                      (uint32_t)c->idx_compress_ratio, DS4_N_ROT, theta, eps, mp))
            return false;
        const ds4_qwen4_act_cache *qac = (st->tsave && st->tsave->save_act && !st->tsave->replay &&
                                          st->tsave->q4c && st->tsave->q4c->qsa_on && n > 10u && !pd &&
                                          il >= st->tsave->q4c->layer_lo && il <= st->tsave->q4c->layer_hi)
                                         ? st->tsave->q4c : NULL;
        ds4_q4_qsa_cache_slot qslot = { qac ? qac->qsa_lse[il] : NULL, qac ? qac->qsa_ad[il] : NULL };
        if (qac) ds4_gpu_qwen4_qsa_cache_bind(&qslot, 1);
        const int aok = ds4_gpu_qwen4_qsa_attn_tensor(q->qsa_o, q->qsa_iscr, q->qsa_topk, q->qsa_q, q->qsa_iq,
                                                      q->qsa_kc[il], q->qsa_vc[il], q->qsa_ikc[il], q->qsa_g,
                                                      n, pos0, pd, pcap, DS4_N_HEAD, DS4_N_HEAD_KV,
                                                      DS4_N_HEAD_DIM, (uint32_t)c->idx_heads, (uint32_t)c->idx_dim,
                                                      (uint32_t)c->idx_compress_ratio,
                                                      (uint32_t)(c->idx_budget / c->idx_compress_ratio));
        if (qac) ds4_gpu_qwen4_qsa_cache_bind(NULL, 0);
        if (!aok) return false;
        if (st->tsave && !st->tsave->replay && st->tsave->idx[il] &&
            !ds4_gpu_tensor_copy(st->tsave->idx[il], 0, q->qsa_topk, 0,
                                 (uint64_t)n * (uint64_t)(c->idx_budget / c->idx_compress_ratio) * 4u))
            return false;
    }
    return qwen4_proj_lora(q->sub, m, ql->o, q->qsa_o, n, 1, st, lil, Q4L_ATTN_OUT);
}

bool qwen4_moe_layer_fwd(const ds4_model *m, ds4_v41_state *st, const ds4_layer_weights *l,
                         const ds4_qwen4_layer_weights *ql, uint32_t il,
                         const ds4_gpu_tensor *frozen_sel, ds4_gpu_tensor *sh_o_save) {
    ds4_qwen4_state *q = st->q4;
    const ds4_qwen4_cfg *c = &g_ds4_qwen4;
    const uint32_t n = st->n, E = DS4_N_EMBD, NE = DS4_N_EXPERT;
    const uint32_t K = DS4_N_EXPERT_USED, MFF = DS4_N_FF_EXP, SFF = (uint32_t)c->n_shared_ff;

    if (!q4_proj(st->glog, m, l->ffn_gate_inp, st->xn, n, 1)) return false;
    if (frozen_sel) {
        if (!ds4_gpu_tensor_copy(st->sel, 0, frozen_sel, 0, (uint64_t)n * K * 4u)) return false;
        if (!ds4_gpu_qwen4_router_fixed_tensor(st->rw, st->sel, st->glog, n, NE, K)) return false;
    } else {
        if (!ds4_gpu_qwen4_router_tensor(st->sel, st->rw, st->glog, il, n, NE, K)) return false;
        if (st->tsave && !st->tsave->replay && st->tsave->sel[il] &&
            !ds4_gpu_tensor_copy(st->tsave->sel[il], 0, st->sel, 0, (uint64_t)n * K * 4u))
            return false;
    }

    if (ql->exps_vq) {
        const uint8_t *bh = (const uint8_t *)m->map + ql->exps_vq->abs_offset;
        const int is_v4 = (ds4vq_blob_ver(bh) == 4u);
        ds4_qwen4_act_cache *vac = (is_v4 && il < DS4_N_LAYER && st->tsave && st->tsave->save_act && !st->tsave->replay &&
                                    st->tsave->q4c && st->tsave->q4c->vq_on && n > DS4_V41_GEMV_MAX_TOK &&
                                    il >= st->tsave->q4c->layer_lo && il <= st->tsave->q4c->layer_hi)
                                   ? st->tsave->q4c : NULL;
        if (vac) ds4_gpu_qwen4_vq4_cache_bind(&vac->vq[il], 1);
        const int ok = is_v4
            ? ds4_gpu_qwen4_routed_moe_vq4_tensor(st->y, m->map, m->size, ql->exps_vq->abs_offset,
                                                  ql->exps_vq->bytes, E, MFF, E, st->sel, st->rw,
                                                  NE, K, st->xn, il, n)
            : ds4_gpu_v41_routed_moe_tensor(st->y, m->map, m->size, ql->exps_vq->abs_offset,
                                            ql->exps_vq->bytes, E, MFF, E, st->sel, st->rw,
                                            NE, K, 0.0f, st->xn, il, n);
        if (vac) {
            ds4_gpu_qwen4_vq4_cache_bind(NULL, 0);
            vac->vq[il].valid_tok = ok ? n : 0u;
        }
        if (!ok) return false;
    } else {
        if (!ds4_gpu_qwen4_routed_moe_bf16_tensor(st->y, m->map, m->size,
                                                  l->ffn_gate_exps->abs_offset,
                                                  l->ffn_up_exps->abs_offset,
                                                  l->ffn_down_exps->abs_offset,
                                                  st->sel, st->rw, NE, K, E, MFF, st->xn, n))
            return false;
    }

    const bool sh_lora = q4_lora_has_slot(st, il, Q4L_SH_GATE) || q4_lora_has_slot(st, il, Q4L_SH_UP);
    if (n <= DS4_V41_GEMV_MAX_TOK && !st->tsave && !sh_lora && l->ffn_gate_shexp->type == DS4_TENSOR_Q4_K &&
        l->ffn_up_shexp->type == DS4_TENSOR_Q4_K && (E % 256u) == 0u) {
        if (!ds4_gpu_qwen4_q4k_shexp_gu_swiglu_tensor(q->sh_h, m->map, m->size,
                                                      l->ffn_gate_shexp->abs_offset,
                                                      l->ffn_up_shexp->abs_offset,
                                                      st->xn, E, SFF, n))
            return false;
    } else {
        if (!qwen4_proj_lora(q->sh_g, m, l->ffn_gate_shexp, st->xn, n, 1, st, il, Q4L_SH_GATE)) return false;
        if (!qwen4_proj_lora(q->sh_u, m, l->ffn_up_shexp, st->xn, n, 1, st, il, Q4L_SH_UP)) return false;
        if (!ds4_gpu_v41_swiglu_tensor(q->sh_h, q->sh_g, q->sh_u, n, SFF, 0.0f)) return false;
    }
    if (!qwen4_proj_lora(q->sh_o, m, l->ffn_down_shexp, q->sh_h, n, 1, st, il, Q4L_SH_DOWN)) return false;
    if (sh_o_save && !ds4_gpu_tensor_copy(sh_o_save, 0, q->sh_o, 0, (uint64_t)n * E * 4u)) return false;
    if (n <= DS4_V41_GEMV_MAX_TOK && !sh_o_save && !st->tsave && ql->ffn_gate_shexp_gate->type == DS4_TENSOR_BF16 && (E % 256u) == 0u) {
        if (!ds4_gpu_qwen4_shexp_gate_add_bf16_tensor(st->y, q->sh_o, m->map, m->size,
                                                      ql->ffn_gate_shexp_gate->abs_offset,
                                                      st->xn, E, n))
            return false;
    } else {
        if (!q4_proj(q->sh_s, m, ql->ffn_gate_shexp_gate, st->xn, n, 1)) return false;
        if (!ds4_gpu_qwen4_shexp_add_tensor(st->y, q->sh_s, q->sh_o, n, E)) return false;
    }

    if (il >= DS4_N_LAYER) return true;
    if (st->tsave && st->tsave->moe_in[il] &&
        !ds4_gpu_tensor_copy(st->tsave->moe_in[il], 0, st->xn, 0, (uint64_t)n * E * 4u))
        return false;
    const int hr = v41_amp_hook(st, il);
    if (hr < 0) return false;
    if (hr > 0) return true;
    return v41_amp_apply(st, il);
}

bool qwen4_forward_body(ds4_engine *e, ds4_v41_state *st) {
    if (!e || !st || !st->q4 || st->n == 0 || st->n > st->cap_tok) return false;
    ds4_qwen4_state *q = st->q4;
    const ds4_model *m = &e->model;
    const ds4_weights *w = &e->weights;
    const ds4_qwen4_weights *qw = &g_ds4_q4_weights;
    const ds4_qwen4_cfg *c = &g_ds4_qwen4;
    const uint32_t n = st->n, E = DS4_N_EMBD, V = DS4_N_VOCAB, HC = (uint32_t)c->n_hc;

    const ds4_tensor *te = w->token_embd;
    if (te->type == DS4_TENSOR_Q4_K) {
        if (!ds4_gpu_v41_embed_q4k_tensor(st->x, st->tok, m->map, m->size, te->abs_offset, V, n, E))
            return false;
    } else {
        if (!ds4_gpu_qwen4_embed_bf16_tensor(st->x, st->tok, m->map, m->size, te->abs_offset, V, n, E))
            return false;
    }
    if (st->vrows_on && st->vimg && st->vimg->embd &&
        !ds4_gpu_v41_row_select_tensor(st->x, st->vimg->embd, st->vrows, n, E))
        return false;
    if (!ds4_gpu_v41_expand_hc_tensor(st->hc, st->x, E, HC, n)) return false;
    if (st->tsave && !st->tsave->replay && st->tsave->q4c) {
        st->tsave->q4c->valid_n = 0;
        for (uint32_t il = 0; il < DS4_N_LAYER; il++) st->tsave->q4c->vq[il].valid_tok = 0;
    }

    for (uint32_t il = 0; il < DS4_N_LAYER; il++) {
        const ds4_layer_weights *l = &w->layer[il];
        const ds4_qwen4_layer_weights *ql = &qw->layer[il];
        if (st->tsave && st->tsave->hpert && st->tsave->hpert_layer == (int32_t)il && !st->tsave->hpert_mid &&
            !ds4_gpu_bwd_axpy_tensor(st->hc, st->tsave->hpert, st->tsave->hpert_eps, (uint64_t)n * HC * E))
            return false;
        if (st->tsave && !st->tsave->replay && st->tsave->hc_in[il] &&
            !ds4_gpu_bwd_pack_bf16_tensor(st->tsave->hc_in[il], st->hc, (uint64_t)n * HC * E))
            return false;
        if ((int)il == c->ple_layer && !st->no_engram) {
            if (!qwen4_ple_apply(e, st, ql)) return false;
        }
        if (!qwen4_hc_pre_fwd(m, st, ql->hc_attn_norm, ql->hc_attn_w_down, ql->hc_attn_w_up, ql->hc_attn_inj, NULL))
            return false;
        const int is_full = (((int)il + 1) % c->full_interval == 0);
        if (!is_full) {
            if (!qwen4_gdn_layer_fwd(m, st, ql, il)) return false;
        } else {
            const ds4_gpu_tensor *ft = (st->tsave && st->tsave->replay) ? st->tsave->idx[il] : NULL;
            if (!qwen4_attn_layer_fwd(m, st, ql, il, ft)) return false;
        }
        if (st->tsave && st->tsave->save_act && !st->tsave->replay && st->tsave->q4c &&
            !qwen4_act_cache_save_attn(st, il, is_full))
            return false;
        if (!ds4_gpu_qwen4_hc_inject_tensor(st->hc, q->hc_inj, q->sub, HC, E, n)) return false;
        if (st->tsave && st->tsave->hpert && st->tsave->hpert_layer == (int32_t)il && st->tsave->hpert_mid &&
            !ds4_gpu_bwd_axpy_tensor(st->hc, st->tsave->hpert, st->tsave->hpert_eps, (uint64_t)n * HC * E))
            return false;

        if (!qwen4_hc_pre_fwd(m, st, ql->hc_ffn_norm, ql->hc_ffn_w_down, ql->hc_ffn_w_up, ql->hc_ffn_inj, NULL))
            return false;
        const ds4_gpu_tensor *fs = (st->tsave && st->tsave->replay) ? st->tsave->sel[il] : NULL;
        if (!qwen4_moe_layer_fwd(m, st, l, ql, il, fs, NULL)) return false;
        if (st->stop_early) return true;
        if (st->tsave && st->tsave->save_act && !st->tsave->replay && st->tsave->q4c &&
            !qwen4_act_cache_save_moe(st, il))
            return false;
        if (!ds4_gpu_qwen4_hc_inject_tensor(st->hc, q->hc_inj, st->y, HC, E, n)) return false;
    }
    if (st->tsave && st->tsave->save_act && !st->tsave->replay && st->tsave->q4c)
        st->tsave->q4c->valid_n = n;

    if (q->mtp_active && n <= DS4_MTP_MAX_BLOCK + 1u) {
        if (!ds4_gpu_tensor_copy(q->mtp_hc_main, 0, st->hc, 0, (uint64_t)n * (uint64_t)c->n_hc * E * 4u))
            return false;
    }
    if (!qwen4_hc_pre_fwd(m, st, qw->out_hc_norm, qw->out_hc_w_down, qw->out_hc_w_up, NULL, NULL))
        return false;
    if (st->head_last_only && !q->spec_verify && n > DS4_V41_GEMV_MAX_TOK) {
        if (!ds4_gpu_tensor_copy(st->xlast, 0, st->xn, (uint64_t)(n - 1u) * E * 4u, E * 4u))
            return false;
        if (!q4_proj(st->logits, m, w->output, st->xlast, 1u, 0)) return false;
        st->last_logit_row = 0;
    } else {
        if (!q4_proj(st->logits, m, w->output, st->xn, n, 0)) return false;
        st->last_logit_row = n - 1u;
    }
    return true;
}

bool qwen4_prepare_mrope(ds4_v41_state *st) {
    if (!st || !st->q4) return false;
    ds4_qwen4_state *q = st->q4;
    if (st->vimg && st->vimg->mrope_pos) {
        if (st->vimg->np > q->mrope_cap) {
            if (q->mrope_pos_dev) ds4_gpu_tensor_free(q->mrope_pos_dev);
            q->mrope_pos_dev = ds4_gpu_tensor_alloc((uint64_t)st->vimg->np * 3u * 4u);
            if (!q->mrope_pos_dev) return false;
            q->mrope_cap = st->vimg->np;
        }
        if (!ds4_gpu_tensor_write(q->mrope_pos_dev, 0, st->vimg->mrope_pos, (uint64_t)st->vimg->np * 3u * 4u))
            return false;
        q->mrope_len = st->vimg->np;
        q->rope_delta = st->vimg->rope_delta;
    } else {
        q->mrope_len = 0u;
        q->rope_delta = 0;
    }
    return true;
}

bool qwen4_forward(ds4_engine *e, ds4_v41_state *st, const int32_t *ids, uint32_t n) {
    if (!e || !st || !st->q4 || n == 0 || n > st->cap_tok || st->n_past + n > st->ctx) return false;
    if (!qwen4_kv_ensure(st, st->n_past + n)) return false;
    ds4_qwen4_state *q = st->q4;
    st->n = n;
    st->pos0 = st->n_past;
    st->stop_early = 0;
    memcpy(st->hist + st->pos0, ids, (size_t)n * 4u);
    if (!ds4_gpu_tensor_write(st->tok, 0, ids, (uint64_t)n * 4u)) return false;
    st->vrows_on = 0;
    if (st->pos0 == 0u && !qwen4_prepare_mrope(st)) return false;
    if (st->vimg && !st->graph && !q->spec_verify) {
        if (!v41_vision_encode(e, (struct ds4_v41_images *)st->vimg)) return false;
        int any = 0;
        int32_t rows_loc[16];
        int32_t *rows = (n <= 16u) ? rows_loc : xmalloc((size_t)n * 4u);
        for (uint32_t i = 0; i < n; i++) {
            const uint32_t p = st->pos0 + i;
            rows[i] = p < st->vimg->np ? st->vimg->row_of[p] : -1;
            any |= rows[i] >= 0;
        }
        const bool rok = !any || ds4_gpu_tensor_write(st->vrows, 0, rows, (uint64_t)n * 4u) != 0;
        if (rows != rows_loc) free(rows);
        if (!rok) return false;
        st->vrows_on = any;
    }
    if (st->dev_sample && !st->graph) {
        int32_t pb_loc[16];
        int32_t *pb = (n <= 16u) ? pb_loc : xmalloc((size_t)n * 4u);
        for (uint32_t i = 0; i < n; i++) pb[i] = (int32_t)(st->pos0 + i);
        const int pok = ds4_gpu_tensor_write(st->pos, 0, pb, (uint64_t)n * 4u);
        if (pb != pb_loc) free(pb);
        if (!pok) { st->vrows_on = 0; return false; }
    }
#ifdef __APPLE__
    if (ds4_gpu_begin_commands() == 0) { st->vrows_on = 0; return false; }
    (void)ds4_gpu_v41_set_half_prefill(st->half_prefill);
    const bool body_ok = qwen4_forward_body(e, st);
    (void)ds4_gpu_v41_set_half_prefill(0);
    const int end_ok = ds4_gpu_end_commands();
    st->vrows_on = 0;
    if (!body_ok || !end_ok) return false;
#else
    const bool body_ok = qwen4_forward_body(e, st);
    st->vrows_on = 0;
    if (!body_ok) return false;
#endif
    st->n_past += n;
    if (n == 1u && !st->stop_early && !st->tsave) st->n_direct1++;
    if (n >= 2u && n < DS4_MTP_MAX_BLOCK + 2u && !st->stop_early && !st->tsave) st->n_direct_n[n]++;
    if (q->mtp_active && !st->graph && !st->stop_early && !st->tsave && !q->spec_verify) {
        if (!qwen4_mtp_prefill_chunk(e, st, ids, n)) return false;
    }
    return true;
}
#endif
