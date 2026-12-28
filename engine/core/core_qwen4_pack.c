/* core_qwen4_pack.c — Qwen4-35B-A3B multi-sample packing (pt_pack) & tiered high-RAM activation cache. */
#include "core_ptrain.h"
#include "core_qwen4.h"
#include "core_qwen4_lora.h"
#include "core_v41_exit.h"
#ifndef DS4_NO_GPU

static ds4_gpu_tensor *q4_rows_bf16(const ds4_gpu_tensor *t, uint32_t r0, uint32_t rows, uint64_t rowf) {
    return ds4_gpu_tensor_view(t, (uint64_t)r0 * rowf * 2u, (uint64_t)rows * rowf * 2u);
}

static void q4_free_vec(ds4_gpu_tensor **v, size_t n) {
    for (size_t i = 0; i < n; i++) {
        if (v[i]) { ds4_gpu_tensor_free(v[i]); v[i] = NULL; }
    }
}

void qwen4_act_cache_free(ds4_qwen4_act_cache **p) {
    ds4_qwen4_act_cache *ac = *p;
    if (!ac) return;
    for (uint32_t il = 0; il < DS4_MAX_LAYER; il++) {
        ds4_gpu_tensor **pl[] = {
            &ac->sub[il], &ac->y[il], &ac->rw[il],
            &ac->sh_g[il], &ac->sh_u[il], &ac->sh_s[il], &ac->sh_o[il],
            &ac->gdn_qkv[il], &ac->gdn_z[il], &ac->gdn_a[il], &ac->gdn_b[il], &ac->gdn_o[il],
            &ac->qsa_qg[il], &ac->qsa_k[il], &ac->qsa_v[il], &ac->qsa_o[il],
            &ac->vq[il].hg16, &ac->vq[il].hu16, &ac->vq[il].oa16,
            &ac->vq[il].list, &ac->vq[il].inv, &ac->vq[il].items, &ac->vq[il].nv,
            &ac->qsa_lse[il], &ac->qsa_ad[il],
            &ac->gdn[il].ckpt, &ac->gdn[il].q, &ac->gdn[il].kdec, &ac->gdn[il].w,
            &ac->gdn[il].u, &ac->gdn[il].vnew, &ac->gdn[il].oi, &ac->gdn[il].g,
        };
        for (size_t i = 0; i < sizeof pl / sizeof pl[0]; i++)
            if (*pl[i]) { ds4_gpu_tensor_free(*pl[i]); *pl[i] = NULL; }
    }
    free(ac);
    *p = NULL;
}

void qwen4_act_cache_try_alloc(const pt_cfg *c, pt_run *r) {
    if (c->poison) return;
    const ds4_qwen4_cfg *qc = &g_ds4_qwen4;
    const uint64_t n = c->maxlen, E = DS4_N_EMBD, K = DS4_N_EXPERT_USED;
    const uint64_t SFF = (uint64_t)qc->n_shared_ff, MID = DS4_N_FF_EXP, NE = DS4_N_EXPERT;
    const uint64_t npair = n * K, max_it = NE + (npair >> 6) + 2u;
    const uint64_t nc_max = (n + 31u) / 32u + PT_PACK_MAX;
    uint64_t b_base = 0, b_qsa = 0, b_vq = 0, b_gdn = 0;
    for (uint32_t il = c->layer_lo; il <= c->layer_hi; il++) {
        const int full = (((int)il + 1) % qc->full_interval == 0);
        b_base += n * (E * 2u + E * 4u + K * 4u + SFF * 4u + 2u + E * 2u);
        b_base += full ? n * ((8192u + 512u + 512u) * 2u) : n * ((8192u + 4096u + 32u + 32u) * 2u);
        if (c->lora_rank) b_base += n * 4096u * 2u;
        b_vq += npair * (MID * 4u + E * 2u + 8u) + max_it * 16u + 8u;
        if (full) b_qsa += n * (16u * 4u + 4096u * 2u);
        else b_gdn += nc_max * 32u * 16384u * 4u + 6u * 32u * n * 128u * 4u + 32u * nc_max * 32u * 4u;
    }
    uint64_t vf = 0, vt = 0;
    ds4_gpu_query_vram(&vf, &vt);
    const long hmb = pt_mem_mb();
    uint64_t avail = vf;
    if (hmb > 0 && (!avail || ((uint64_t)hmb << 20) < avail)) avail = (uint64_t)hmb << 20;
    const uint64_t headroom = 16ull << 30;
    if (avail <= b_base + headroom) return;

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
            if (c->lora_rank) ac->gdn_o[il] = v41_alloc(n * 4096u * 2u, &ok);
        } else {
            ac->qsa_qg[il]  = v41_alloc(n * 8192u * 2u, &ok);
            ac->qsa_k[il]   = v41_alloc(n * 512u * 2u, &ok);
            ac->qsa_v[il]   = v41_alloc(n * 512u * 2u, &ok);
            if (c->lora_rank) ac->qsa_o[il] = v41_alloc(n * 4096u * 2u, &ok);
        }
    }
    if (!ok) { qwen4_act_cache_free(&ac); return; }
    uint64_t used = b_base;

    if (avail > used + b_qsa + headroom) {
        bool qok = true;
        for (uint32_t il = c->layer_lo; il <= c->layer_hi && qok; il++) {
            if (((int)il + 1) % qc->full_interval != 0) continue;
            ac->qsa_lse[il] = v41_alloc(n * 16u * 4u, &qok);
            ac->qsa_ad[il]  = v41_alloc(n * 4096u * 2u, &qok);
        }
        if (qok) { ac->qsa_on = 1; used += b_qsa; }
        else for (uint32_t il = c->layer_lo; il <= c->layer_hi; il++) {
            ds4_gpu_tensor *t[2] = { ac->qsa_lse[il], ac->qsa_ad[il] };
            q4_free_vec(t, 2); ac->qsa_lse[il] = ac->qsa_ad[il] = NULL;
        }
    }
    if (avail > used + b_vq + headroom) {
        bool vok = true;
        for (uint32_t il = c->layer_lo; il <= c->layer_hi && vok; il++) {
            ac->vq[il].hg16  = v41_alloc(npair * MID * 2u, &vok);
            ac->vq[il].hu16  = v41_alloc(npair * MID * 2u, &vok);
            ac->vq[il].oa16  = v41_alloc(npair * E * 2u, &vok);
            ac->vq[il].list  = v41_alloc(npair * 4u, &vok);
            ac->vq[il].inv   = v41_alloc(npair * 4u, &vok);
            ac->vq[il].items = v41_alloc(max_it * 16u, &vok);
            ac->vq[il].nv    = v41_alloc(8u, &vok);
        }
        if (vok) { ac->vq_on = 1; used += b_vq; }
        else for (uint32_t il = c->layer_lo; il <= c->layer_hi; il++) {
            ds4_gpu_tensor *t[7] = { ac->vq[il].hg16, ac->vq[il].hu16, ac->vq[il].oa16,
                                     ac->vq[il].list, ac->vq[il].inv, ac->vq[il].items, ac->vq[il].nv };
            q4_free_vec(t, 7); memset(&ac->vq[il], 0, sizeof ac->vq[il]);
        }
    }
    if (avail > used + b_gdn + headroom) {
        bool gok = true;
        for (uint32_t il = c->layer_lo; il <= c->layer_hi && gok; il++) {
            if (((int)il + 1) % qc->full_interval == 0) continue;
            ac->gdn[il].ckpt = v41_alloc(nc_max * 32u * 16384u * 4u, &gok);
            ac->gdn[il].q    = v41_alloc(32u * n * 128u * 4u, &gok);
            ac->gdn[il].kdec = v41_alloc(32u * n * 128u * 4u, &gok);
            ac->gdn[il].w    = v41_alloc(32u * n * 128u * 4u, &gok);
            ac->gdn[il].u    = v41_alloc(32u * n * 128u * 4u, &gok);
            ac->gdn[il].vnew = v41_alloc(32u * n * 128u * 4u, &gok);
            ac->gdn[il].oi   = v41_alloc(32u * n * 128u * 4u, &gok);
            ac->gdn[il].g    = v41_alloc(32u * nc_max * 32u * 4u, &gok);
        }
        if (gok) { ac->gdn_on = 1; used += b_gdn; }
        else for (uint32_t il = c->layer_lo; il <= c->layer_hi; il++) {
            ds4_gpu_tensor *t[8] = { ac->gdn[il].ckpt, ac->gdn[il].q, ac->gdn[il].kdec, ac->gdn[il].w,
                                     ac->gdn[il].u, ac->gdn[il].vnew, ac->gdn[il].oi, ac->gdn[il].g };
            q4_free_vec(t, 8); memset(&ac->gdn[il], 0, sizeof ac->gdn[il]);
        }
    }
    r->save.q4c = ac;
    fprintf(stderr, "ds4: [ptrain] Qwen4 activation cache enabled (L%u-L%u, %.2f GiB, free %.1f GiB | qsa=%d vq4=%d gdn=%d)\n",
            c->layer_lo, c->layer_hi, (double)used / 1073741824.0, (double)avail / 1073741824.0,
            ac->qsa_on, ac->vq_on, ac->gdn_on);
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
               ds4_gpu_bwd_pack_bf16_tensor(ac->gdn_b[il], q->gdn_b, n * 32u) &&
               (!ac->gdn_o[il] || ds4_gpu_bwd_pack_bf16_tensor(ac->gdn_o[il], q->gdn_o, n * 4096u));
    }
    return ds4_gpu_bwd_pack_bf16_tensor(ac->qsa_qg[il], q->qsa_qg, n * 8192u) &&
           ds4_gpu_bwd_pack_bf16_tensor(ac->qsa_k[il], q->qsa_k, n * 512u) &&
           ds4_gpu_bwd_pack_bf16_tensor(ac->qsa_v[il], q->qsa_v, n * 512u) &&
           (!ac->qsa_o[il] || ds4_gpu_bwd_pack_bf16_tensor(ac->qsa_o[il], q->qsa_o, n * 4096u));
}

bool qwen4_act_cache_save_moe(const ds4_v41_state *st, uint32_t il) {
    const ds4_qwen4_act_cache *ac = st->tsave ? st->tsave->q4c : NULL;
    if (!ac || il < ac->layer_lo || il > ac->layer_hi) return true;
    const ds4_qwen4_state *q = st->q4;
    const uint64_t n = st->n, E = DS4_N_EMBD, K = DS4_N_EXPERT_USED, SFF = (uint64_t)g_ds4_qwen4.n_shared_ff;
    return ds4_gpu_tensor_copy(ac->y[il], 0, st->y, 0, n * E * 4u) &&
           ds4_gpu_tensor_copy(ac->rw[il], 0, st->rw, 0, n * K * 4u) &&
           ds4_gpu_bwd_pack_bf16_tensor(ac->sh_g[il], q->sh_g, n * SFF) &&
           ds4_gpu_bwd_pack_bf16_tensor(ac->sh_u[il], q->sh_u, n * SFF) &&
           ds4_gpu_bwd_pack_bf16_tensor(ac->sh_s[il], q->sh_s, n) &&
           ds4_gpu_bwd_pack_bf16_tensor(ac->sh_o[il], q->sh_o, n * E);
}

bool qwen4_gdn_cache_slice(ds4_q4_gdn_cache_slot *out, const ds4_q4_gdn_cache_slot *base,
                           uint32_t r0, uint32_t n_seg, uint32_t c0, uint32_t nc_seg) {
    memset(out, 0, sizeof *out);
    const uint64_t ro = 32ull * r0 * 128u * 4u, rb = 32ull * n_seg * 128u * 4u;
    out->ckpt = ds4_gpu_tensor_view(base->ckpt, (uint64_t)c0 * 32u * 16384u * 4u, (uint64_t)nc_seg * 32u * 16384u * 4u);
    out->q    = ds4_gpu_tensor_view(base->q, ro, rb);
    out->kdec = ds4_gpu_tensor_view(base->kdec, ro, rb);
    out->w    = ds4_gpu_tensor_view(base->w, ro, rb);
    out->u    = ds4_gpu_tensor_view(base->u, ro, rb);
    out->vnew = ds4_gpu_tensor_view(base->vnew, ro, rb);
    out->oi   = ds4_gpu_tensor_view(base->oi, ro, rb);
    out->g    = ds4_gpu_tensor_view(base->g, (uint64_t)c0 * 32u * 32u * 4u, (uint64_t)nc_seg * 32u * 32u * 4u);
    if (out->ckpt && out->q && out->kdec && out->w && out->u && out->vnew && out->oi && out->g) return true;
    qwen4_gdn_cache_slice_free(out);
    return false;
}

void qwen4_gdn_cache_slice_free(ds4_q4_gdn_cache_slot *s) {
    ds4_gpu_tensor *t[8] = { s->ckpt, s->q, s->kdec, s->w, s->u, s->vnew, s->oi, s->g };
    q4_free_vec(t, 8);
    memset(s, 0, sizeof *s);
}

bool qwen4_qsa_cache_slice(ds4_q4_qsa_cache_slot *out, const ds4_qwen4_act_cache *ac,
                           uint32_t il, uint32_t r0, uint32_t n_seg) {
    memset(out, 0, sizeof *out);
    out->lse  = pt_rows(ac->qsa_lse[il], r0, n_seg, 16u);
    out->ad16 = q4_rows_bf16(ac->qsa_ad[il], r0, n_seg, 4096u);
    if (out->lse && out->ad16) return true;
    qwen4_qsa_cache_slice_free(out);
    return false;
}

void qwen4_qsa_cache_slice_free(ds4_q4_qsa_cache_slot *s) {
    ds4_gpu_tensor *t[2] = { s->lse, s->ad16 };
    q4_free_vec(t, 2);
    memset(s, 0, sizeof *s);
}

bool qwen4_pack_alloc(const pt_cfg *c, pt_run *r) {
    (void)c;
    memset(&r->pk, 0, sizeof r->pk);
    r->pk.ready = 1;
    return true;
}

void qwen4_pack_free(pt_run *r) {
    memset(&r->pk, 0, sizeof r->pk);
}

static bool q4_pack_ple_layer(ds4_engine *e, pt_run *r, const ds4_qwen4_layer_weights *ql,
                              const pt_sample *const *ss, uint32_t il) {
    ds4_v41_state *B = &r->st;
    ds4_qwen4_state *q = B->q4;
    const pt_pack *pk = &r->pk;
    const ds4_qwen4_cfg *c = &g_ds4_qwen4;
    const uint32_t R = pk->R, HCE = (uint32_t)c->n_hc * DS4_N_EMBD;
    const uint64_t phlen = (uint64_t)(c->ple_conv_kernel - 1) * (uint64_t)c->ple_conv_dilation;
    bool ok = true;
    if (r->save.replay && r->save.ekv[il]) {
        ok = ds4_gpu_tensor_copy(q->ple_emb, 0, r->save.ekv[il], 0, (uint64_t)R * (uint64_t)c->ple_dim * 4u) != 0;
    } else {
        for (uint32_t s = 0; ok && s < pk->nb; s++) {
            const uint32_t r0 = pk->r0[s], ns = pk->n[s];
            memcpy(B->hist, ss[s]->sids, (size_t)ns * 4u);
            B->n = ns; B->pos0 = 0;
            ok = qwen4_ple_prepare_host(e, B) &&
                 ds4_gpu_tensor_write(q->ple_emb, (uint64_t)r0 * (uint64_t)c->ple_dim * 4u,
                                      q->ple_host_pin, (uint64_t)ns * (uint64_t)c->ple_dim * 4u);
        }
        B->n = R; B->pos0 = 0;
        if (ok && !r->save.replay && r->save.ekv[il])
            ok = ds4_gpu_tensor_copy(r->save.ekv[il], 0, q->ple_emb, 0, (uint64_t)R * (uint64_t)c->ple_dim * 4u) != 0;
    }
    if (ok) ok = qwen4_ple_proj_and_gate(e, B, ql);
    for (uint32_t s = 0; ok && s < pk->nb; s++) {
        const uint32_t r0 = pk->r0[s], ns = pk->n[s];
        ds4_gpu_tensor *v[3] = { pt_rows(B->hc, r0, ns, HCE), pt_rows(q->ple_gvn, r0, ns, HCE), pt_rows(q->ple_gv, r0, ns, HCE) };
        ok = v[0] && v[1] && v[2] &&
             ds4_gpu_tensor_fill_f32(q->ple_hist, 0.0f, phlen * HCE) &&
             ds4_gpu_qwen4_ple_conv_add_tensor(v[0], q->ple_hist, v[1], v[2], e->model.map, e->model.size,
                                               ql->ple_conv->abs_offset, HCE, (uint32_t)c->ple_conv_dilation,
                                               (uint32_t)c->ple_conv_kernel, ns);
        q4_free_vec(v, 3);
    }
    return ok;
}

static bool q4_pack_gdn_layer(const ds4_model *m, pt_run *r, const ds4_qwen4_layer_weights *ql, uint32_t il) {
    ds4_v41_state *B = &r->st;
    ds4_qwen4_state *q = B->q4;
    const pt_pack *pk = &r->pk;
    const ds4_qwen4_cfg *c = &g_ds4_qwen4;
    const uint32_t R = pk->R;
    ds4_qwen4_act_cache *ac = (r->save.save_act && !r->save.replay && r->save.q4c && r->save.q4c->gdn_on &&
                               il >= r->save.q4c->layer_lo && il <= r->save.q4c->layer_hi) ? r->save.q4c : NULL;
    bool ok = qwen4_proj_lora(q->gdn_qkv, m, ql->ssm_in, B->xn, R, 1, B, il, Q4L_ATTN_IN0) &&
              qwen4_proj_lora(q->gdn_z, m, ql->ssm_gate, B->xn, R, 1, B, il, Q4L_ATTN_IN1) &&
              qwen4_proj(q->gdn_a, m, ql->ssm_alpha, B->xn, R, 1) &&
              qwen4_proj(q->gdn_b, m, ql->ssm_beta, B->xn, R, 1);
    uint32_t c0 = 0u;
    for (uint32_t s = 0; ok && s < pk->nb; s++) {
        const uint32_t r0 = pk->r0[s], ns = pk->n[s], ncs = (ns + 31u) / 32u;
        ds4_gpu_tensor *v[6] = {
            pt_rows(q->gdn_qkv, r0, ns, 8192u), pt_rows(q->gdn_qkv_c, r0, ns, 8192u),
            pt_rows(q->gdn_a, r0, ns, 32u),     pt_rows(q->gdn_b, r0, ns, 32u),
            pt_rows(q->gdn_z, r0, ns, 4096u),   pt_rows(q->gdn_o, r0, ns, 4096u),
        };
        ds4_q4_gdn_cache_slot gs = {0};
        const bool bind_g = (ac && ns >= 32u);
        ok = v[0] && v[1] && v[2] && v[3] && v[4] && v[5] &&
             (!bind_g || qwen4_gdn_cache_slice(&gs, &ac->gdn[il], r0, ns, c0, ncs)) &&
             ds4_gpu_tensor_fill_f32(q->gdn_conv[il], 0.0f, (uint64_t)(c->lin_conv - 1) * 8192u) &&
             ds4_gpu_tensor_fill_f32(q->gdn_S[il], 0.0f, 32ull * 128u * 128u) &&
             ds4_gpu_qwen4_gdn_conv_silu_tensor(v[1], q->gdn_conv[il], v[0], m->map, m->size,
                                                ql->ssm_conv1d->abs_offset, 8192u, (uint32_t)c->lin_conv, ns);
        if (ok) {
            if (bind_g) ds4_gpu_qwen4_gdn_cache_bind(&gs, 1);
            ok = ds4_gpu_qwen4_gdn_step_tensor(v[5], q->gdn_S[il], v[1], v[2], v[3], v[4],
                                               m->map, m->size, ql->ssm_a->abs_offset,
                                               ql->ssm_dt_bias->abs_offset, ql->ssm_norm->abs_offset,
                                               ns, DS4_RMS_EPS) != 0;
            if (bind_g) ds4_gpu_qwen4_gdn_cache_bind(NULL, 0);
        }
        if (bind_g) qwen4_gdn_cache_slice_free(&gs);
        q4_free_vec(v, 6);
        c0 += ncs;
    }
    return ok && qwen4_proj_lora(q->sub, m, ql->ssm_out, q->gdn_o, R, 1, B, il, Q4L_ATTN_OUT);
}

static bool q4_pack_attn_layer(const ds4_model *m, pt_run *r, const ds4_qwen4_layer_weights *ql, uint32_t il) {
    ds4_v41_state *B = &r->st;
    ds4_qwen4_state *q = B->q4;
    const pt_pack *pk = &r->pk;
    const ds4_qwen4_cfg *c = &g_ds4_qwen4;
    const uint32_t R = pk->R, ratio = (uint32_t)c->idx_compress_ratio, ng_bud = (uint32_t)(c->idx_budget / c->idx_compress_ratio);
    const int replay = r->save.replay;
    ds4_qwen4_act_cache *ac = (r->save.save_act && !replay && r->save.q4c && r->save.q4c->qsa_on &&
                               il >= r->save.q4c->layer_lo && il <= r->save.q4c->layer_hi) ? r->save.q4c : NULL;
    bool ok = qwen4_proj_lora(q->qsa_qg, m, ql->q, B->xn, R, 1, B, il, Q4L_ATTN_IN0) &&
              qwen4_proj_lora(q->qsa_k, m, ql->k, B->xn, R, 1, B, il, Q4L_ATTN_IN1) &&
              qwen4_proj_lora(q->qsa_v, m, ql->v, B->xn, R, 1, B, il, Q4L_ATTN_IN2);
    if (ok && !replay) {
        ok = qwen4_proj(q->gdn_qkv_c, m, ql->idx_q, B->xn, R, 1) &&
             qwen4_proj(q->qsa_ik, m, ql->idx_k, B->xn, R, 1);
    }
    for (uint32_t s = 0; ok && s < pk->nb; s++) {
        const uint32_t r0 = pk->r0[s], ns = pk->n[s];
        ds4_gpu_tensor *v[12] = {
            pt_rows(q->qsa_q, r0, ns, 4096u), pt_rows(q->qsa_g, r0, ns, 4096u),
            q4_rows_bf16(q->qsa_kc[il], r0, ns, 512u), q4_rows_bf16(q->qsa_vc[il], r0, ns, 512u),
            pt_rows(q->qsa_qg, r0, ns, 8192u), pt_rows(q->qsa_k, r0, ns, 512u),
            pt_rows(q->qsa_v, r0, ns, 512u), pt_rows(q->qsa_o, r0, ns, 4096u),
            (!replay ? pt_rows(q->gdn_qkv_c, r0, ns, 512u) : NULL),
            (!replay ? pt_rows(q->qsa_ik, r0, ns, 128u) : NULL),
            (r->save.idx[il] ? pt_rows(r->save.idx[il], r0, ns, ng_bud) : pt_rows(q->qsa_topk, r0, ns, ng_bud)),
            (!replay ? pt_rows(q->qsa_iscr, 0u, ns, q->qsa_ng_max) : NULL),
        };
        ok = v[0] && v[1] && v[2] && v[3] && v[4] && v[5] && v[6] && v[7] && v[10] &&
             (replay || (v[8] && v[9] && v[11])) &&
             ds4_gpu_qwen4_qkv_prep_tensor(v[0], v[1], v[2], v[3], v[4], v[5], v[6], m->map, m->size,
                                           ql->q_norm->abs_offset, ql->k_norm->abs_offset, ns, 0u, NULL,
                                           DS4_N_HEAD, DS4_N_HEAD_KV, DS4_N_HEAD_DIM, DS4_N_ROT,
                                           DS4_ROPE_FREQ_BASE, DS4_RMS_EPS, NULL);
        if (ok) {
            if (replay) {
                ok = ds4_gpu_qwen4_qsa_attn_fixed_tensor(v[7], v[10], v[0], v[2], v[3], v[1], ns, 0u, NULL,
                                                         ns - 1u, DS4_N_HEAD, DS4_N_HEAD_KV, DS4_N_HEAD_DIM,
                                                         ratio, ng_bud) != 0;
            } else {
                ds4_q4_qsa_cache_slot qs = {0};
                const bool bind_q = (ac && ns > 10u);
                ok = (!bind_q || qwen4_qsa_cache_slice(&qs, ac, il, r0, ns)) &&
                     ds4_gpu_tensor_fill_f32(q->qsa_ikrem[il], 0.0f, (uint64_t)ratio * 128u) &&
                     ds4_gpu_qwen4_indexer_prep_verify_tensor(q->qsa_iq, q->qsa_ikc[il], q->qsa_ikrem[il], NULL,
                                                              v[8], v[9], m->map, m->size,
                                                              ql->idx_q_norm->abs_offset, ql->idx_k_norm->abs_offset,
                                                              ns, 0u, NULL, (uint32_t)c->idx_heads, (uint32_t)c->idx_dim,
                                                              ratio, DS4_N_ROT, DS4_ROPE_FREQ_BASE, DS4_RMS_EPS, NULL);
                if (ok) {
                    if (bind_q) ds4_gpu_qwen4_qsa_cache_bind(&qs, 1);
                    ok = ds4_gpu_qwen4_qsa_attn_tensor(v[7], v[11], v[10], v[0], q->qsa_iq, v[2], v[3],
                                                       q->qsa_ikc[il], v[1], ns, 0u, NULL, ns - 1u,
                                                       DS4_N_HEAD, DS4_N_HEAD_KV, DS4_N_HEAD_DIM,
                                                       (uint32_t)c->idx_heads, (uint32_t)c->idx_dim, ratio, ng_bud) != 0;
                    if (bind_q) ds4_gpu_qwen4_qsa_cache_bind(NULL, 0);
                }
                if (bind_q) qwen4_qsa_cache_slice_free(&qs);
            }
        }
        q4_free_vec(v, 12);
    }
    return ok && qwen4_proj_lora(q->sub, m, ql->o, q->qsa_o, R, 1, B, il, Q4L_ATTN_OUT);
}

static bool q4_pack_forward(ds4_engine *e, pt_run *r, const pt_sample *const *ss, int save_act) {
    ds4_v41_state *B = &r->st;
    ds4_qwen4_state *q = B->q4;
    const pt_pack *pk = &r->pk;
    const ds4_model *m = &e->model;
    const ds4_weights *w = &e->weights;
    const ds4_qwen4_weights *qw = &g_ds4_q4_weights;
    const ds4_qwen4_cfg *c = &g_ds4_qwen4;
    const uint32_t R = pk->R, E = DS4_N_EMBD, V = DS4_N_VOCAB, HC = (uint32_t)c->n_hc;

    pt_state_reset(B);
    r->cont_s = NULL;
    B->n = R; B->pos0 = 0; B->graph = 0; B->ced_skip = 0; B->head_last_only = 0; B->stop_early = 0;
    int32_t *tok = xmalloc((size_t)R * 4u);
    for (uint32_t s = 0; s < pk->nb; s++) memcpy(tok + pk->r0[s], ss[s]->sids, (size_t)pk->n[s] * 4u);
    bool ok = ds4_gpu_tensor_write(B->tok, 0, tok, (uint64_t)R * 4u) != 0;
    free(tok);
    if (!ok) return false;
    if (!r->save.replay && r->save.q4c) {
        r->save.q4c->valid_n = 0;
        for (uint32_t il = 0; il < DS4_N_LAYER; il++) r->save.q4c->vq[il].valid_tok = 0;
    }
    r->save.save_act = save_act ? 1 : 0;
    const ds4_tensor *te = w->token_embd;
    ok = (te->type == DS4_TENSOR_Q4_K
          ? ds4_gpu_v41_embed_q4k_tensor(B->x, B->tok, m->map, m->size, te->abs_offset, V, R, E)
          : ds4_gpu_qwen4_embed_bf16_tensor(B->x, B->tok, m->map, m->size, te->abs_offset, V, R, E)) &&
         ds4_gpu_v41_expand_hc_tensor(B->hc, B->x, E, HC, R);

    for (uint32_t il = 0; ok && il < DS4_N_LAYER; il++) {
        const ds4_layer_weights *l = &w->layer[il];
        const ds4_qwen4_layer_weights *ql = &qw->layer[il];
        if (!r->save.replay && r->save.hc_in[il])
            ok = ds4_gpu_bwd_pack_bf16_tensor(r->save.hc_in[il], B->hc, (uint64_t)R * HC * E) != 0;
        if (ok && (int)il == c->ple_layer && !B->no_engram) ok = q4_pack_ple_layer(e, r, ql, ss, il);
        if (ok) ok = qwen4_hc_pre_fwd(m, B, ql->hc_attn_norm, ql->hc_attn_w_down, ql->hc_attn_w_up, ql->hc_attn_inj, NULL);
        const int is_full = (((int)il + 1) % c->full_interval == 0);
        if (ok) ok = is_full ? q4_pack_attn_layer(m, r, ql, il) : q4_pack_gdn_layer(m, r, ql, il);
        if (ok && r->save.save_act && !r->save.replay && r->save.q4c) ok = qwen4_act_cache_save_attn(B, il, is_full);
        if (ok) ok = ds4_gpu_qwen4_hc_inject_tensor(B->hc, q->hc_inj, q->sub, HC, E, R) &&
                     qwen4_hc_pre_fwd(m, B, ql->hc_ffn_norm, ql->hc_ffn_w_down, ql->hc_ffn_w_up, ql->hc_ffn_inj, NULL);
        const ds4_gpu_tensor *fs = r->save.replay ? r->save.sel[il] : NULL;
        if (ok) ok = qwen4_moe_layer_fwd(m, B, l, ql, il, fs, NULL);
        if (ok && r->save.save_act && !r->save.replay && r->save.q4c) ok = qwen4_act_cache_save_moe(B, il);
        if (ok) ok = ds4_gpu_qwen4_hc_inject_tensor(B->hc, q->hc_inj, B->y, HC, E, R) != 0;
    }
    if (ok && r->save.save_act && !r->save.replay && r->save.q4c) r->save.q4c->valid_n = R;
    r->save.save_act = 0;
    if (ok) ok = qwen4_hc_pre_fwd(m, B, qw->out_hc_norm, qw->out_hc_w_down, qw->out_hc_w_up, NULL, NULL) &&
                 qwen4_proj(B->logits, m, w->output, B->xn, R, 0);
    if (ok) B->last_logit_row = R - 1u;
    return ok;
}

bool qwen4_pack_step(ds4_engine *e, const pt_cfg *c, pt_run *r, const pt_sample *const *ss, uint32_t nb,
                     int grad, double *loss_each, uint32_t *ntok_each) {
    pt_pack *pk = &r->pk;
    ds4_v41_state *B = &r->st;
    const uint32_t E = DS4_N_EMBD;
    if (!pk->ready || !nb || nb > PT_PACK_MAX) return false;
    uint32_t R = 0;
    for (uint32_t i = 0; i < nb; i++) {
        pk->r0[i] = R; pk->n[i] = ss[i]->sn; R += ss[i]->sn;
        loss_each[i] = 0.0; ntok_each[i] = 0;
    }
    if (R > B->cap_tok) { fprintf(stderr, "ds4: [ptrain] Qwen4 合批 %u 行超批态 %u\n", R, B->cap_tok); return false; }
    pk->nb = nb; pk->R = R; r->pfx = 0;

    const double q0 = pt_tick(c);
    bool ok = q4_pack_forward(e, r, ss, grad && !c->poison);
    const double q1 = pt_tick(c);
    ds4_gpu_tensor *glog[PT_PACK_MAX] = {0};
    for (uint32_t i = 0; ok && i < nb; i++) {
        ok = pt_loss_rows(c, r, B->logits, pk->r0[i] + ss[i]->sa0 - 1u + ss[i]->l0, ss[i], ss[i]->l0,
                          &loss_each[i], &ntok_each[i], &glog[i]);
        r->dec_slot[i] = r->dec_last;
    }
    const double q2 = pt_tick(c);
    double q3 = q2, q4 = q2;
    if (ok && grad) {
        ok = ds4_gpu_tensor_fill_f32(r->gxn, 0.f, (uint64_t)R * E) != 0;
        for (uint32_t i = 0; ok && i < nb; i++) {
            const uint32_t m_rows = ss[i]->m - ss[i]->l0, row = pk->r0[i] + ss[i]->sa0 - 1u + ss[i]->l0;
            ds4_gpu_tensor *gv = pt_rows(r->gxn, row, m_rows, E);
            ok = gv && v41_exit_bwd_proj(&e->model, e->weights.output, gv, glog[i], m_rows);
            if (gv) ds4_gpu_tensor_free(gv);
        }
        if (ok) ok = qwen4_exit_hc_bwd(e, r, R);
        q3 = pt_tick(c);
        if (ok) ok = qwen4_layers_bwd(e, c, r, R);
        q4 = pt_tick(c);
    }
    q4_free_vec(glog, nb);
    if (c->prof && grad) {
        r->tm[PT_TM_FWD] += q1 - q0; r->tm[PT_TM_LOSS] += q2 - q1;
        r->tm[PT_TM_EXIT] += q3 - q2; r->tm[PT_TM_LAYERS] += q4 - q3;
        r->tm[PT_TM_Q] += pt_tick(c) - q0; r->tm_n += nb;
    }
    pk->nb = 0;
    if (!ok) fprintf(stderr, "ds4: [ptrain] Qwen4 合批一步失败(%u 题 %u 行)\n", nb, R);
    return ok;
}
#endif /* !DS4_NO_GPU */
typedef int ds4_core_qwen4_pack_nonempty_tu;
