/* core_qwen4_bwd.c — Qwen4-35B-A3B checkpointed decoder backward pass. */
#include "core_ptrain.h"
#include "core_qwen4.h"
#include "core_v41_exit.h"
#include "vq_fmt.h"
#ifndef DS4_NO_GPU

typedef struct ds4_qwen4_bwd {
    ds4_gpu_tensor *hc_in, *hc_pre_ple, *hc_attn_in, *hc_mid_state;
    ds4_gpu_tensor *attn_hn, *attn_hc_mid_raw, *attn_hc_mix, *attn_hc_inj;
    ds4_gpu_tensor *ffn_hc_mid_raw, *sh_o_raw;
    ds4_gpu_tensor *g_hn, *g_hc_mid, *g_hc_mix, *g_hc_inj, *g_sub, *g_xn;
    ds4_gpu_tensor *g_sh_o, *g_sh_s, *g_sh, *g_sg, *g_su, *g_rw, *g_glog;
    ds4_gpu_tensor *g_o4096, *g_qkv_c, *g_qkv, *g_z, *g_a, *g_b;
    ds4_gpu_tensor *g_q, *g_k, *g_v, *g_k_in;
} ds4_qwen4_bwd;

#define Q4_CP(dst, src, bytes) ds4_gpu_tensor_copy((dst), 0, (src), 0, (bytes))
#define Q4_MT(gx, w, in, out, gy, acc) \
    ds4_gpu_bwd_matmul_t_tensor((gx), m->map, m->size, (w)->type, (w)->abs_offset, (in), (out), (gy), n, (acc))

static void q4_act_cache_free(ds4_qwen4_act_cache **p) {
    ds4_qwen4_act_cache *ac = *p;
    if (!ac) return;
    for (uint32_t il = 0; il < DS4_MAX_LAYER; il++) {
        ds4_gpu_tensor **pl[] = {
            &ac->sub[il], &ac->y[il], &ac->rw[il],
            &ac->sh_g[il], &ac->sh_u[il], &ac->sh_s[il], &ac->sh_o[il],
            &ac->gdn_qkv[il], &ac->gdn_z[il], &ac->gdn_a[il], &ac->gdn_b[il],
            &ac->qsa_qg[il], &ac->qsa_k[il], &ac->qsa_v[il],
        };
        for (size_t i = 0; i < sizeof pl / sizeof pl[0]; i++)
            if (*pl[i]) { ds4_gpu_tensor_free(*pl[i]); *pl[i] = NULL; }
    }
    free(ac);
    *p = NULL;
}

static void q4_act_cache_try_alloc(const pt_cfg *c, pt_run *r) {
    if (c->poison) return;
    const ds4_qwen4_cfg *qc = &g_ds4_qwen4;
    const uint64_t n = c->maxlen, E = DS4_N_EMBD, K = DS4_N_EXPERT_USED, SFF = (uint64_t)qc->n_shared_ff;
    uint64_t need = 0;
    for (uint32_t il = c->layer_lo; il <= c->layer_hi; il++) {
        need += n * (E * 2u + E * 4u + K * 4u + SFF * 4u + 2u + E * 2u);
        if (((int)il + 1) % qc->full_interval != 0) need += n * ((8192u + 4096u + 32u + 32u) * 2u);
        else need += n * ((8192u + 512u + 512u) * 2u);
    }
    uint64_t vf = 0, vt = 0;
    ds4_gpu_query_vram(&vf, &vt);
    const long hmb = pt_mem_mb();
    uint64_t avail = vf;
    if (hmb > 0 && (!avail || ((uint64_t)hmb << 20) < avail)) avail = (uint64_t)hmb << 20;
    const uint64_t headroom = 16ull << 30;
    if (avail <= need + headroom) return;

    ds4_qwen4_act_cache *ac = xcalloc(1, sizeof *ac);
    ac->layer_lo = c->layer_lo;
    ac->layer_hi = c->layer_hi;
    bool ok = true;
    for (uint32_t il = c->layer_lo; il <= c->layer_hi && ok; il++) {
        ac->sub[il]  = v41_alloc(n * E * 2u, &ok);
        ac->y[il]    = v41_alloc(n * E * 4u, &ok);
        ac->rw[il]   = v41_alloc(n * K * 4u, &ok);
        ac->sh_g[il] = v41_alloc(n * SFF * 2u, &ok);
        ac->sh_u[il] = v41_alloc(n * SFF * 2u, &ok);
        ac->sh_s[il] = v41_alloc(n * 2u, &ok);
        ac->sh_o[il] = v41_alloc(n * E * 2u, &ok);
        if (((int)il + 1) % qc->full_interval != 0) {
            ac->gdn_qkv[il] = v41_alloc(n * 8192u * 2u, &ok);
            ac->gdn_z[il]   = v41_alloc(n * 4096u * 2u, &ok);
            ac->gdn_a[il]   = v41_alloc(n * 32u * 2u, &ok);
            ac->gdn_b[il]   = v41_alloc(n * 32u * 2u, &ok);
        } else {
            ac->qsa_qg[il]  = v41_alloc(n * 8192u * 2u, &ok);
            ac->qsa_k[il]   = v41_alloc(n * 512u * 2u, &ok);
            ac->qsa_v[il]   = v41_alloc(n * 512u * 2u, &ok);
        }
    }
    if (!ok) { q4_act_cache_free(&ac); return; }
    r->save.q4c = ac;
    fprintf(stderr, "ds4: [ptrain] Qwen4 activation cache enabled (L%u-L%u, %.2f GiB, free %.1f GiB)\n",
            c->layer_lo, c->layer_hi, (double)need / 1073741824.0, (double)avail / 1073741824.0);
}

bool qwen4_act_cache_save_attn(const ds4_v41_state *st, uint32_t il, int is_full) {
    const ds4_qwen4_act_cache *ac = st->tsave ? st->tsave->q4c : NULL;
    if (!ac || il < ac->layer_lo || il > ac->layer_hi) return true;
    const ds4_qwen4_state *q = st->q4;
    const uint64_t n = st->n, E = DS4_N_EMBD;
    if (!ds4_gpu_bwd_pack_bf16_tensor(ac->sub[il], q->sub, n * E)) return false;
    if (!is_full) {
        return ds4_gpu_bwd_pack_bf16_tensor(ac->gdn_qkv[il], q->gdn_qkv, n * 8192u) &&
               ds4_gpu_bwd_pack_bf16_tensor(ac->gdn_z[il], q->gdn_z, n * 4096u) &&
               ds4_gpu_bwd_pack_bf16_tensor(ac->gdn_a[il], q->gdn_a, n * 32u) &&
               ds4_gpu_bwd_pack_bf16_tensor(ac->gdn_b[il], q->gdn_b, n * 32u);
    }
    return ds4_gpu_bwd_pack_bf16_tensor(ac->qsa_qg[il], q->qsa_qg, n * 8192u) &&
           ds4_gpu_bwd_pack_bf16_tensor(ac->qsa_k[il], q->qsa_k, n * 512u) &&
           ds4_gpu_bwd_pack_bf16_tensor(ac->qsa_v[il], q->qsa_v, n * 512u);
}

bool qwen4_act_cache_save_moe(const ds4_v41_state *st, uint32_t il) {
    const ds4_qwen4_act_cache *ac = st->tsave ? st->tsave->q4c : NULL;
    if (!ac || il < ac->layer_lo || il > ac->layer_hi) return true;
    const ds4_qwen4_state *q = st->q4;
    const uint64_t n = st->n, E = DS4_N_EMBD, K = DS4_N_EXPERT_USED, SFF = (uint64_t)g_ds4_qwen4.n_shared_ff;
    return Q4_CP(ac->y[il], st->y, n * E * 4u) &&
           Q4_CP(ac->rw[il], st->rw, n * K * 4u) &&
           ds4_gpu_bwd_pack_bf16_tensor(ac->sh_g[il], q->sh_g, n * SFF) &&
           ds4_gpu_bwd_pack_bf16_tensor(ac->sh_u[il], q->sh_u, n * SFF) &&
           ds4_gpu_bwd_pack_bf16_tensor(ac->sh_s[il], q->sh_s, n) &&
           ds4_gpu_bwd_pack_bf16_tensor(ac->sh_o[il], q->sh_o, n * E);
}

bool qwen4_bwd_alloc(const pt_cfg *c, pt_run *r) {
    const ds4_qwen4_cfg *qc = &g_ds4_qwen4;
    const uint64_t n = c->maxlen, E = DS4_N_EMBD, HC = (uint64_t)qc->n_hc, HCE = HC * E;
    const uint64_t LR = (uint64_t)qc->hc_lowrank, SFF = (uint64_t)qc->n_shared_ff;
    const uint64_t NE = DS4_N_EXPERT, K = DS4_N_EXPERT_USED;
    const uint64_t ng_bud = (uint64_t)(qc->idx_budget / qc->idx_compress_ratio);
    ds4_qwen4_bwd *qb = xcalloc(1, sizeof *qb);
    r->lb.q4b = qb;
    bool ok = true;
    const struct { ds4_gpu_tensor **t; uint64_t bytes; } plan[] = {
        { &qb->hc_in, n * HCE * 4u },         { &qb->hc_pre_ple, n * HCE * 4u },
        { &qb->hc_attn_in, n * HCE * 4u },    { &qb->hc_mid_state, n * HCE * 4u },
        { &qb->attn_hn, n * HCE * 4u },       { &qb->attn_hc_mid_raw, n * LR * 4u },
        { &qb->attn_hc_mix, n * HCE * 4u },   { &qb->attn_hc_inj, n * HC * 4u },
        { &qb->ffn_hc_mid_raw, n * LR * 4u }, { &qb->sh_o_raw, n * E * 4u },
        { &qb->g_hn, n * HCE * 4u },          { &qb->g_hc_mid, n * LR * 4u },
        { &qb->g_hc_mix, n * HCE * 4u },      { &qb->g_hc_inj, n * HC * 4u },
        { &qb->g_sub, n * E * 4u },           { &qb->g_xn, n * E * 4u },
        { &qb->g_sh_o, n * E * 4u },          { &qb->g_sh_s, n * 4u },
        { &qb->g_sh, n * SFF * 4u },          { &qb->g_sg, n * SFF * 4u },
        { &qb->g_su, n * SFF * 4u },          { &qb->g_rw, n * K * 4u },
        { &qb->g_glog, n * NE * 4u },         { &qb->g_o4096, n * 4096u * 4u },
        { &qb->g_qkv_c, n * 8192u * 4u },     { &qb->g_qkv, n * 8192u * 4u },
        { &qb->g_z, n * 4096u * 4u },         { &qb->g_a, n * 32u * 4u },
        { &qb->g_b, n * 32u * 4u },           { &qb->g_q, n * 4096u * 4u },
        { &qb->g_k, n * 512u * 4u },          { &qb->g_v, n * 512u * 4u },
        { &qb->g_k_in, n * 512u * 4u },
    };
    for (size_t i = 0; i < sizeof plan / sizeof plan[0] && ok; i++)
        *plan[i].t = v41_alloc(plan[i].bytes, &ok);
    for (uint32_t il = c->layer_lo; il <= c->layer_hi && ok; il++) {
        r->save.hc_in[il] = v41_alloc(n * HCE * 2u, &ok);
        r->save.sel[il] = v41_alloc(n * K * 4u, &ok);
        if (ok && ((int)il + 1) % qc->full_interval == 0)
            r->save.idx[il] = v41_alloc(n * ng_bud * 4u, &ok);
        if (ok && (int)il == qc->ple_layer)
            r->save.ekv[il] = v41_alloc(n * (uint64_t)qc->ple_dim * 4u, &ok);
    }
    r->lb.ready = ok ? 1 : 0;
    if (ok) q4_act_cache_try_alloc(c, r);
    if (!ok) {
        fprintf(stderr, "ds4: [ptrain] Qwen4 backward buffer alloc failed (maxlen %u)\n", c->maxlen);
        qwen4_bwd_free(r);
    }
    return ok;
}

void qwen4_bwd_free(pt_run *r) {
    q4_act_cache_free(&r->save.q4c);
    ds4_qwen4_bwd *qb = r->lb.q4b;
    if (qb) {
        ds4_gpu_tensor **all[] = {
            &qb->hc_in, &qb->hc_pre_ple, &qb->hc_attn_in, &qb->hc_mid_state,
            &qb->attn_hn, &qb->attn_hc_mid_raw, &qb->attn_hc_mix, &qb->attn_hc_inj,
            &qb->ffn_hc_mid_raw, &qb->sh_o_raw, &qb->g_hn, &qb->g_hc_mid,
            &qb->g_hc_mix, &qb->g_hc_inj, &qb->g_sub, &qb->g_xn,
            &qb->g_sh_o, &qb->g_sh_s, &qb->g_sh, &qb->g_sg, &qb->g_su,
            &qb->g_rw, &qb->g_glog, &qb->g_o4096, &qb->g_qkv_c, &qb->g_qkv,
            &qb->g_z, &qb->g_a, &qb->g_b, &qb->g_q, &qb->g_k, &qb->g_v, &qb->g_k_in,
        };
        for (size_t i = 0; i < sizeof all / sizeof all[0]; i++)
            if (*all[i]) { ds4_gpu_tensor_free(*all[i]); *all[i] = NULL; }
        free(qb);
        r->lb.q4b = NULL;
    }
    for (uint32_t il = 0; il < DS4_MAX_LAYER; il++) {
        ds4_gpu_tensor **pl[] = { &r->save.hc_in[il], &r->save.sel[il], &r->save.idx[il], &r->save.ekv[il] };
        for (size_t i = 0; i < sizeof pl / sizeof pl[0]; i++)
            if (*pl[i]) { ds4_gpu_tensor_free(*pl[i]); *pl[i] = NULL; }
    }
    r->lb.ready = 0;
}

static bool q4_hc_pre_bwd(const ds4_model *m, ds4_qwen4_bwd *qb, ds4_gpu_tensor *g_hc,
                          const ds4_gpu_tensor *g_xn, const ds4_gpu_tensor *hc,
                          const ds4_gpu_tensor *hn, const ds4_gpu_tensor *mid_raw,
                          const ds4_gpu_tensor *mix, const ds4_tensor *wnorm,
                          const ds4_tensor *wdown, const ds4_tensor *wup,
                          const ds4_tensor *winj, const ds4_gpu_tensor *g_inj,
                          uint32_t n, int acc_hc) {
    const ds4_qwen4_cfg *qc = &g_ds4_qwen4;
    const uint32_t E = DS4_N_EMBD, HC = (uint32_t)qc->n_hc;
    const uint32_t HCE = HC * E, LR = (uint32_t)qc->hc_lowrank;
    return ds4_gpu_qwen4_bwd_hc_mix_tensor(qb->g_hn, qb->g_hc_mix, g_xn, hn, mix, HC, E, n) &&
           Q4_MT(qb->g_hc_mid, wup, LR, HCE, qb->g_hc_mix, 0) &&
           ds4_gpu_qwen4_bwd_hc_silu_div_tensor(qb->g_hc_mid, mid_raw, (uint64_t)n * LR, (float)HC) &&
           Q4_MT(qb->g_hn, wdown, HCE, LR, qb->g_hc_mid, 1) &&
           (!winj || !g_inj || Q4_MT(qb->g_hn, winj, HCE, HC, g_inj, 1)) &&
           ds4_gpu_qwen4_bwd_group_rmsnorm_tensor(g_hc, qb->g_hn, hc, m->map, m->size,
                                                  wnorm->abs_offset, HC, E, n, DS4_RMS_EPS, acc_hc);
}

bool qwen4_exit_bwd(ds4_engine *e, pt_run *r, const ds4_gpu_tensor *glog,
                    uint32_t r0, uint32_t m_rows, uint32_t n) {
    ds4_v41_state *st = &r->st;
    ds4_qwen4_state *q = st->q4;
    ds4_qwen4_bwd *qb = r->lb.q4b;
    const ds4_model *m = &e->model;
    const ds4_qwen4_weights *qw = &g_ds4_q4_weights;
    const uint32_t E = DS4_N_EMBD;
    if (!q || !qb) return false;
    ds4_gpu_tensor *gv = pt_rows(r->gxn, r0, m_rows, E);
    bool ok = gv && ds4_gpu_tensor_fill_f32(r->gxn, 0.0f, (uint64_t)n * E) &&
              v41_exit_bwd_proj(m, e->weights.output, gv, glog, m_rows);
    if (gv) ds4_gpu_tensor_free(gv);
    st->n = n;
    st->pos0 = r->pfx;
    if (ok) {
        ok = qwen4_hc_pre_fwd(m, st, qw->out_hc_norm, qw->out_hc_w_down,
                              qw->out_hc_w_up, NULL, qb->ffn_hc_mid_raw) &&
             q4_hc_pre_bwd(m, qb, r->ghc, r->gxn, st->hc, q->hn, qb->ffn_hc_mid_raw, q->hc_mix,
                           qw->out_hc_norm, qw->out_hc_w_down, qw->out_hc_w_up, NULL, NULL, n, 0);
    }
    return ok;
}

static bool q4_layer_recompute(ds4_engine *e, pt_run *r, uint32_t il, uint32_t n, int use_cache) {
    ds4_v41_state *st = &r->st;
    ds4_qwen4_state *q = st->q4;
    ds4_qwen4_bwd *qb = r->lb.q4b;
    const ds4_qwen4_act_cache *ac = use_cache ? r->save.q4c : NULL;
    const ds4_model *m = &e->model;
    const ds4_layer_weights *l = &e->weights.layer[il];
    const ds4_qwen4_layer_weights *ql = &g_ds4_q4_weights.layer[il];
    const ds4_qwen4_cfg *qc = &g_ds4_qwen4;
    const uint32_t E = DS4_N_EMBD, V = DS4_N_VOCAB, HC = (uint32_t)qc->n_hc, HCE = HC * E;
    const uint32_t K = DS4_N_EXPERT_USED, SFF = (uint32_t)qc->n_shared_ff;

    st->n = n;
    st->pos0 = 0;
    bool ok = false;
    if (il == 0u) {
        const ds4_tensor *te = e->weights.token_embd;
        ok = (te->type == DS4_TENSOR_Q4_K
              ? ds4_gpu_v41_embed_q4k_tensor(st->x, st->tok, m->map, m->size, te->abs_offset, V, n, E)
              : ds4_gpu_qwen4_embed_bf16_tensor(st->x, st->tok, m->map, m->size, te->abs_offset, V, n, E)) &&
             ds4_gpu_v41_expand_hc_tensor(qb->hc_in, st->x, E, HC, n) &&
             Q4_CP(st->hc, qb->hc_in, (uint64_t)n * HCE * 4u);
    } else {
        ok = ds4_gpu_bwd_unpack_bf16_tensor(qb->hc_in, r->save.hc_in[il], (uint64_t)n * HCE) &&
             Q4_CP(st->hc, qb->hc_in, (uint64_t)n * HCE * 4u);
    }
    if (ok && (int)il == qc->ple_layer && !st->no_engram) {
        const uint64_t phlen = (uint64_t)(qc->ple_conv_kernel - 1) * (uint64_t)qc->ple_conv_dilation;
        ok = r->save.ekv[il] &&
             ds4_gpu_tensor_fill_f32(q->ple_hist, 0.0f, phlen * HCE) &&
             Q4_CP(qb->hc_pre_ple, st->hc, (uint64_t)n * HCE * 4u) &&
             Q4_CP(q->ple_emb, r->save.ekv[il], (uint64_t)n * (uint64_t)qc->ple_dim * 4u) &&
             qwen4_ple_apply_emb(e, st, ql);
    }
    if (ok) ok = Q4_CP(qb->hc_attn_in, st->hc, (uint64_t)n * HCE * 4u) &&
                 qwen4_hc_pre_fwd(m, st, ql->hc_attn_norm, ql->hc_attn_w_down, ql->hc_attn_w_up,
                                  ql->hc_attn_inj, qb->attn_hc_mid_raw) &&
                 Q4_CP(qb->attn_hn, q->hn, (uint64_t)n * HCE * 4u) &&
                 Q4_CP(qb->attn_hc_mix, q->hc_mix, (uint64_t)n * HCE * 4u) &&
                 Q4_CP(qb->attn_hc_inj, q->hc_inj, (uint64_t)n * HC * 4u);
    if (ok) {
        if (ac) {
            ok = ds4_gpu_bwd_unpack_bf16_tensor(q->sub, ac->sub[il], (uint64_t)n * E);
            if (ok && ((int)il + 1) % qc->full_interval != 0) {
                ok = ds4_gpu_bwd_unpack_bf16_tensor(q->gdn_qkv, ac->gdn_qkv[il], (uint64_t)n * 8192u) &&
                     ds4_gpu_bwd_unpack_bf16_tensor(q->gdn_z, ac->gdn_z[il], (uint64_t)n * 4096u) &&
                     ds4_gpu_bwd_unpack_bf16_tensor(q->gdn_a, ac->gdn_a[il], (uint64_t)n * 32u) &&
                     ds4_gpu_bwd_unpack_bf16_tensor(q->gdn_b, ac->gdn_b[il], (uint64_t)n * 32u) &&
                     ds4_gpu_tensor_fill_f32(q->gdn_conv[il], 0.0f, (uint64_t)(qc->lin_conv - 1) * 8192u) &&
                     ds4_gpu_qwen4_gdn_conv_silu_tensor(q->gdn_qkv_c, q->gdn_conv[il], q->gdn_qkv,
                                                        m->map, m->size, ql->ssm_conv1d->abs_offset,
                                                        8192u, (uint32_t)qc->lin_conv, n);
            } else if (ok) {
                const ds4_q4_mrope mr = { q->mrope_pos_dev, q->mrope_len, q->rope_delta };
                const ds4_q4_mrope *mp = (q->mrope_len || q->rope_delta) ? &mr : NULL;
                ok = r->save.idx[il] &&
                     ds4_gpu_bwd_unpack_bf16_tensor(q->qsa_qg, ac->qsa_qg[il], (uint64_t)n * 8192u) &&
                     ds4_gpu_bwd_unpack_bf16_tensor(q->qsa_k, ac->qsa_k[il], (uint64_t)n * 512u) &&
                     ds4_gpu_bwd_unpack_bf16_tensor(q->qsa_v, ac->qsa_v[il], (uint64_t)n * 512u) &&
                     ds4_gpu_qwen4_qkv_prep_tensor(q->qsa_q, q->qsa_g, q->qsa_kc[il], q->qsa_vc[il],
                                                   q->qsa_qg, q->qsa_k, q->qsa_v, m->map, m->size,
                                                   ql->q_norm->abs_offset, ql->k_norm->abs_offset,
                                                   n, 0u, NULL, DS4_N_HEAD, DS4_N_HEAD_KV, DS4_N_HEAD_DIM,
                                                   DS4_N_ROT, DS4_ROPE_FREQ_BASE, DS4_RMS_EPS, mp);
            }
        } else if (((int)il + 1) % qc->full_interval != 0) {
            ok = ds4_gpu_tensor_fill_f32(q->gdn_conv[il], 0.0f, (uint64_t)(qc->lin_conv - 1) * 8192u) &&
                 ds4_gpu_tensor_fill_f32(q->gdn_S[il], 0.0f, 32ull * 128u * 128u) &&
                 qwen4_gdn_layer_fwd(m, st, ql, il);
        } else {
            ok = r->save.idx[il] && qwen4_attn_layer_fwd(m, st, ql, il, r->save.idx[il]);
        }
    }
    if (ok) ok = ds4_gpu_qwen4_hc_inject_tensor(st->hc, q->hc_inj, q->sub, HC, E, n) &&
                 Q4_CP(qb->hc_mid_state, st->hc, (uint64_t)n * HCE * 4u) &&
                 qwen4_hc_pre_fwd(m, st, ql->hc_ffn_norm, ql->hc_ffn_w_down, ql->hc_ffn_w_up,
                                  ql->hc_ffn_inj, qb->ffn_hc_mid_raw);
    if (ok) {
        if (ac) {
            ok = Q4_CP(st->y, ac->y[il], (uint64_t)n * E * 4u) &&
                 Q4_CP(st->sel, r->save.sel[il], (uint64_t)n * K * 4u) &&
                 Q4_CP(st->rw, ac->rw[il], (uint64_t)n * K * 4u) &&
                 ds4_gpu_bwd_unpack_bf16_tensor(q->sh_g, ac->sh_g[il], (uint64_t)n * SFF) &&
                 ds4_gpu_bwd_unpack_bf16_tensor(q->sh_u, ac->sh_u[il], (uint64_t)n * SFF) &&
                 ds4_gpu_bwd_unpack_bf16_tensor(q->sh_s, ac->sh_s[il], (uint64_t)n) &&
                 ds4_gpu_bwd_unpack_bf16_tensor(qb->sh_o_raw, ac->sh_o[il], (uint64_t)n * E);
        } else {
            ok = ds4_gpu_bwd_moe_capture(1) &&
                 qwen4_moe_layer_fwd(m, st, l, ql, il, r->save.sel[il], qb->sh_o_raw);
            (void)ds4_gpu_bwd_moe_capture(0);
        }
    }
    return ok;
}

static bool q4_layer_bwd(ds4_engine *e, const pt_cfg *c, pt_run *r, uint32_t il, uint32_t n) {
    ds4_v41_state *st = &r->st;
    ds4_qwen4_state *q = st->q4;
    ds4_qwen4_bwd *qb = r->lb.q4b;
    const ds4_model *m = &e->model;
    const ds4_layer_weights *l = &e->weights.layer[il];
    const ds4_qwen4_layer_weights *ql = &g_ds4_q4_weights.layer[il];
    const ds4_qwen4_cfg *qc = &g_ds4_qwen4;
    const uint32_t E = DS4_N_EMBD, HC = (uint32_t)qc->n_hc, HCE = HC * E;
    const uint32_t NE = DS4_N_EXPERT, K = DS4_N_EXPERT_USED, MFF = DS4_N_FF_EXP, SFF = (uint32_t)qc->n_shared_ff;
    const uint32_t NH = DS4_N_HEAD, NKV = DS4_N_HEAD_KV, HD = DS4_N_HEAD_DIM;

    v41_tsave *keep = st->tsave;
    st->tsave = NULL;
    const ds4_qwen4_act_cache *ac = r->save.q4c;
    const int use_cache = (ac && ac->valid_n == n && il >= ac->layer_lo && il <= ac->layer_hi && !c->poison);
    const double t0 = pt_tick(c);
    bool ok = q4_layer_recompute(e, r, il, n, use_cache);
    const double t1 = pt_tick(c);
    if (ok && c->rccheck && il < c->layer_hi && r->save.hc_in[il + 1u]) {
        double ref = 0.0, d = 0.0;
        ok = Q4_CP(qb->g_hn, qb->hc_mid_state, (uint64_t)n * HCE * 4u) &&
             ds4_gpu_qwen4_hc_inject_tensor(qb->g_hn, q->hc_inj, st->y, HC, E, n) &&
             ds4_gpu_bwd_unpack_bf16_tensor(qb->g_hc_mix, r->save.hc_in[il + 1u], (uint64_t)n * HCE) &&
             ds4_gpu_bwd_sumsq_tensor(qb->g_hc_mix, (uint64_t)n * HCE, &ref) &&
             ds4_gpu_bwd_axpy_tensor(qb->g_hn, qb->g_hc_mix, -1.0f, (uint64_t)n * HCE) &&
             ds4_gpu_bwd_sumsq_tensor(qb->g_hn, (uint64_t)n * HCE, &d);
        fprintf(stderr, "ds4: [ptrain 重算对拍] L%02u 重算出口 vs 前向存档的 L%02u 入口: 相对差 %.3e(|ref| %.3e)\n",
                il, il + 1u, sqrt(d / (ref > 0.0 ? ref : 1.0)), sqrt(ref));
    }

    if (ok) ok = ds4_gpu_qwen4_bwd_hc_inject_tensor(qb->g_sub, qb->g_hc_inj, r->ghc, q->hc_inj, st->y, HC, E, n) &&
                 ds4_gpu_tensor_fill_f32(qb->g_xn, 0.0f, (uint64_t)n * E);
    if (ok && r->gA[il])
        ok = ds4_gpu_bwd_amp_tensor(r->gA[il], r->gB[il], qb->g_xn, qb->g_sub, st->xn,
                                    st->ampA[il], st->ampB[il], r->T, r->gT, n, E, r->K);
    if (ok) ok = ds4_gpu_qwen4_bwd_shexp_add_tensor(qb->g_sh_o, qb->g_sh_s, qb->g_sub, q->sh_s, qb->sh_o_raw, n, E) &&
                 Q4_MT(qb->g_xn, ql->ffn_gate_shexp_gate, E, 1u, qb->g_sh_s, 1) &&
                 Q4_MT(qb->g_sh, l->ffn_down_shexp, SFF, E, qb->g_sh_o, 0) &&
                 ds4_gpu_bwd_swiglu_tensor(qb->g_sg, qb->g_su, qb->g_sh, q->sh_g, q->sh_u, (uint64_t)n * SFF, 0.0f) &&
                 Q4_MT(qb->g_xn, l->ffn_gate_shexp, E, SFF, qb->g_sg, 1) &&
                 Q4_MT(qb->g_xn, l->ffn_up_shexp, E, SFF, qb->g_su, 1);
    const double t2 = pt_tick(c);
    if (ok) {
        if (!ql->exps_vq) {
            fprintf(stderr, "ds4: [ptrain] Qwen4 routed MoE backward requires VQ blob (L%u)\n", il);
            ok = false;
        } else {
            const uint8_t *bh = (const uint8_t *)m->map + ql->exps_vq->abs_offset;
            const int v4 = (ds4vq_blob_ver(bh) == 4u);
            ds4_gpu_bwd_moe_vgrad(r->vg_slot[il] ? r->vg_dw : NULL, r->vg_slot[il], 0, E, MFF, E);
            ok = (v4
                  ? ds4_gpu_qwen4_bwd_routed_moe_vq4_tensor(qb->g_xn, qb->g_rw, qb->g_sub, st->xn, st->sel, st->rw,
                                                            m->map, m->size, ql->exps_vq->abs_offset, ql->exps_vq->bytes,
                                                            E, MFF, E, NE, K, 0.0f, il, n)
                  : ds4_gpu_bwd_routed_moe_tensor(qb->g_xn, qb->g_rw, qb->g_sub, st->xn, st->sel, st->rw,
                                                  m->map, m->size, ql->exps_vq->abs_offset, ql->exps_vq->bytes,
                                                  E, MFF, E, NE, K, 0.0f, il, n)) &&
                 ds4_gpu_qwen4_bwd_router_tensor(qb->g_glog, qb->g_rw, st->sel, st->rw, n, NE, K) &&
                 Q4_MT(qb->g_xn, l->ffn_gate_inp, E, NE, qb->g_glog, 1);
        }
    }
    const double t3 = pt_tick(c);
    if (ok) ok = q4_hc_pre_bwd(m, qb, r->ghc, qb->g_xn, qb->hc_mid_state, q->hn, qb->ffn_hc_mid_raw, q->hc_mix,
                               ql->hc_ffn_norm, ql->hc_ffn_w_down, ql->hc_ffn_w_up,
                               ql->hc_ffn_inj, qb->g_hc_inj, n, 1);
    if (ok && r->hcap && r->hcap_mid && r->hcap_layer == (int32_t)il)
        ok = Q4_CP(r->hcap, r->ghc, (uint64_t)n * HCE * 4u);

    if (ok) ok = ds4_gpu_qwen4_bwd_hc_inject_tensor(qb->g_sub, qb->g_hc_inj, r->ghc, qb->attn_hc_inj, q->sub, HC, E, n);
    const double t4 = pt_tick(c);
    if (ok) {
        if (((int)il + 1) % qc->full_interval != 0) {
            ok = Q4_MT(qb->g_o4096, ql->ssm_out, 4096u, E, qb->g_sub, 0) &&
                 ds4_gpu_qwen4_bwd_gdn_step_tensor(qb->g_qkv_c, qb->g_a, qb->g_b, qb->g_z, qb->g_o4096,
                                                   q->gdn_qkv_c, q->gdn_a, q->gdn_b, q->gdn_z,
                                                   m->map, m->size, ql->ssm_a->abs_offset,
                                                   ql->ssm_dt_bias->abs_offset, ql->ssm_norm->abs_offset,
                                                   n, DS4_RMS_EPS) &&
                 ds4_gpu_qwen4_bwd_gdn_conv_silu_tensor(qb->g_qkv, qb->g_qkv_c, q->gdn_qkv,
                                                        m->map, m->size, ql->ssm_conv1d->abs_offset,
                                                        8192u, (uint32_t)qc->lin_conv, n) &&
                 Q4_MT(qb->g_xn, ql->ssm_in, E, 8192u, qb->g_qkv, 0) &&
                 Q4_MT(qb->g_xn, ql->ssm_gate, E, 4096u, qb->g_z, 1) &&
                 Q4_MT(qb->g_xn, ql->ssm_alpha, E, 32u, qb->g_a, 1) &&
                 Q4_MT(qb->g_xn, ql->ssm_beta, E, 32u, qb->g_b, 1);
        } else {
            ok = Q4_MT(qb->g_o4096, ql->o, 4096u, E, qb->g_sub, 0) &&
                 ds4_gpu_qwen4_bwd_qsa_attn_tensor(qb->g_q, qb->g_z, qb->g_k, qb->g_v, qb->g_o4096,
                                                   q->qsa_q, q->qsa_kc[il], q->qsa_vc[il], q->qsa_g,
                                                   r->save.idx[il], n, 0u, NH, NKV, HD,
                                                   (uint32_t)qc->idx_compress_ratio,
                                                   (uint32_t)(qc->idx_budget / qc->idx_compress_ratio)) &&
                 ds4_gpu_qwen4_bwd_qkv_prep_tensor(qb->g_qkv, qb->g_k_in, qb->g_q, qb->g_z, qb->g_k,
                                                   q->qsa_qg, q->qsa_k, m->map, m->size,
                                                   ql->q_norm->abs_offset, ql->k_norm->abs_offset,
                                                   n, 0u, NH, NKV, HD, DS4_N_ROT,
                                                   DS4_ROPE_FREQ_BASE, DS4_RMS_EPS) &&
                 Q4_MT(qb->g_xn, ql->q, E, 8192u, qb->g_qkv, 0) &&
                 Q4_MT(qb->g_xn, ql->k, E, 512u, qb->g_k_in, 1) &&
                 Q4_MT(qb->g_xn, ql->v, E, 512u, qb->g_v, 1);
        }
    }
    const double t5 = pt_tick(c);
    if (ok) ok = q4_hc_pre_bwd(m, qb, r->ghc, qb->g_xn, qb->hc_attn_in, qb->attn_hn, qb->attn_hc_mid_raw,
                               qb->attn_hc_mix, ql->hc_attn_norm, ql->hc_attn_w_down, ql->hc_attn_w_up,
                               ql->hc_attn_inj, qb->g_hc_inj, n, 1);
    if (ok && (int)il == qc->ple_layer && !st->no_engram) {
        ok = ds4_gpu_qwen4_bwd_ple_conv_add_tensor(qb->g_hn, qb->g_hc_mix, r->ghc, q->ple_gvn,
                                                   m->map, m->size, ql->ple_conv->abs_offset, HCE,
                                                   (uint32_t)qc->ple_conv_dilation,
                                                   (uint32_t)qc->ple_conv_kernel, n) &&
             ds4_gpu_qwen4_bwd_group_rmsnorm_tensor(qb->g_hn, qb->g_hc_mix, q->ple_gv,
                                                    m->map, m->size, ql->ple_conv_norm->abs_offset,
                                                    HC, E, n, DS4_RMS_EPS, 1) &&
             ds4_gpu_qwen4_bwd_ple_gate_tensor(qb->g_hc_mix, qb->g_hn, q->ple_kn, q->ple_qn, q->ple_v,
                                               HC, E, n) &&
             ds4_gpu_qwen4_bwd_group_rmsnorm_tensor(r->ghc, qb->g_hc_mix, qb->hc_pre_ple,
                                                    m->map, m->size, ql->ple_q_norm->abs_offset,
                                                    HC, E, n, DS4_RMS_EPS, 1);
    }
    if (ok && r->hcap && !r->hcap_mid && r->hcap_layer == (int32_t)il)
        ok = Q4_CP(r->hcap, r->ghc, (uint64_t)n * HCE * 4u);
    if (c->prof && ok) {
        const double t6 = pt_tick(c);
        r->tm[PT_TM_RECOMP] += t1 - t0;
        r->tm[PT_TM_ROUTED] += t3 - t2;
        r->tm[PT_TM_ATTN] += t5 - t4;
        r->tm[PT_TM_LREST] += (t2 - t1) + (t4 - t3) + (t6 - t5);
    }
    st->tsave = keep;
    if (!ok) fprintf(stderr, "ds4: [ptrain] Qwen4 L%u backward failed (n %u)\n", il, n);
    return ok;
}

bool qwen4_layers_bwd(ds4_engine *e, const pt_cfg *c, pt_run *r, uint32_t n) {
    if (r->pfx) {
        fprintf(stderr, "ds4: [ptrain] Qwen4 backward does not support prefix chunking (pfx=%u)\n", r->pfx);
        return false;
    }
    for (uint32_t il = c->layer_hi + 1u; il-- > c->layer_lo; ) {
        (void)ds4_gpu_bwd_wcache(1);
        const bool lok = q4_layer_bwd(e, c, r, il, n);
        (void)ds4_gpu_bwd_wcache(0);
        if (!lok) return false;
    }
    return true;
}
#endif
typedef int ds4_core_qwen4_bwd_nonempty_tu;
