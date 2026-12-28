/* core_qwen4_state.c — Allocation, reset, and cleanup for Qwen4-35B-A3B state. */
#include "core_internal.h"
#include "core_qwen4.h"
#include "core_qwen4_lora.h"

#ifndef DS4_NO_GPU
bool v41_state_plugins(ds4_v41_state *st);

bool qwen4_state_alloc_kv(ds4_v41_state *st, uint32_t cap, uint32_t ctx, uint32_t kv_cap, uint32_t logits_rows) {
    const ds4_qwen4_cfg *c = &g_ds4_qwen4;
    memset(st, 0, sizeof(*st));
    if (cap == 0 || ctx < cap || ctx > c->ctx) {
        fprintf(stderr, "ds4: invalid Qwen4 state geometry (cap=%u ctx=%u max=%u)\n", cap, ctx, c->ctx);
        return false;
    }
    if (kv_cap == 0u || kv_cap > ctx) kv_cap = ctx;
    if (kv_cap < cap) kv_cap = cap;

    st->cap_tok = cap;
    st->ctx = ctx;
    st->idx_owner = -1;
    st->cand_owner = -1;
    st->no_engram = g_ds4_v41_no_engram;
    st->logits_rows = logits_rows ? logits_rows : cap;
    for (uint32_t i = 0; i < DS4_V41_MAX_ENGRAM; i++) st->eshard[i].fd = -1;

    ds4_qwen4_state *q = xcalloc(1, sizeof(*q));
    q->cap_tok = cap;
    q->ctx = ctx;
    q->kv_cap = kv_cap;
    q->ple_fd = -1;
    q->qsa_ng_max = kv_cap / (uint32_t)c->idx_compress_ratio + 2u;
    st->q4 = q;

    const uint64_t E = DS4_N_EMBD, V = DS4_N_VOCAB, K = DS4_N_EXPERT_USED;
    const uint64_t HC = (uint64_t)c->n_hc, HCE = HC * E, MFF = DS4_N_FF_EXP, NE = DS4_N_EXPERT;
    const uint64_t ng_bud = (uint64_t)(c->idx_budget / c->idx_compress_ratio);
    bool ok = true;

    st->hist = xmalloc((size_t)ctx * 4u);
    st->tok   = v41_alloc((uint64_t)cap * 4u, &ok);
    st->pos   = v41_alloc((uint64_t)cap * 4u, &ok);
    st->vrows = v41_alloc((uint64_t)cap * 4u, &ok);
    st->hc   = v41_alloc((uint64_t)cap * HCE * 4u, &ok);
    st->x    = v41_alloc((uint64_t)cap * E * 4u, &ok);
    st->xn   = v41_alloc((uint64_t)cap * E * 4u, &ok);
    st->y    = v41_alloc((uint64_t)cap * E * 4u, &ok);
    st->glog = v41_alloc((uint64_t)cap * NE * 4u, &ok);
    st->sel  = v41_alloc((uint64_t)cap * K * 4u, &ok);
    st->rw   = v41_alloc((uint64_t)cap * K * 4u, &ok);
    st->logits = v41_alloc((uint64_t)st->logits_rows * V * 4u, &ok);
    st->xlast  = v41_alloc(E * 4u, &ok);

    q->hn     = v41_alloc((uint64_t)cap * HCE * 4u, &ok);
    q->hc_mid = v41_alloc((uint64_t)cap * (uint64_t)c->hc_lowrank * 4u, &ok);
    q->hc_mix = v41_alloc((uint64_t)cap * HCE * 4u, &ok);
    q->hc_inj = v41_alloc((uint64_t)cap * HC * 4u, &ok);
    q->sub    = v41_alloc((uint64_t)cap * E * 4u, &ok);
    q->moe_lo = st->glog;
    q->sh_g   = v41_alloc((uint64_t)cap * (uint64_t)c->n_shared_ff * 4u, &ok);
    q->sh_u   = v41_alloc((uint64_t)cap * (uint64_t)c->n_shared_ff * 4u, &ok);
    q->sh_h   = v41_alloc((uint64_t)cap * (uint64_t)c->n_shared_ff * 4u, &ok);
    q->sh_s   = v41_alloc((uint64_t)cap * 4u, &ok);
    q->sh_o   = v41_alloc((uint64_t)cap * E * 4u, &ok);
    st->so    = q->sh_o;
    st->pre   = v41_alloc((uint64_t)cap * HC * 4u, &ok);
    st->post  = v41_alloc((uint64_t)cap * HC * 4u, &ok);
    if (ok && (!ds4_gpu_tensor_fill_f32(st->pre, 0.5f, (uint64_t)cap * HC) ||
               !ds4_gpu_tensor_fill_f32(st->post, 0.5f, (uint64_t)cap * HC)))
        ok = false;

    q->gdn_qkv   = v41_alloc((uint64_t)cap * 8192u * 4u, &ok);
    q->gdn_qkv_c = v41_alloc((uint64_t)cap * 8192u * 4u, &ok);
    q->gdn_z     = v41_alloc((uint64_t)cap * 4096u * 4u, &ok);
    q->gdn_a     = v41_alloc((uint64_t)cap * 32u * 4u, &ok);
    q->gdn_b     = v41_alloc((uint64_t)cap * 32u * 4u, &ok);
    q->gdn_o     = v41_alloc((uint64_t)cap * 4096u * 4u, &ok);

    q->qsa_qg   = q->gdn_qkv;   /* non-overlapping with linear layers */
    q->qsa_k    = v41_alloc((uint64_t)cap * 512u * 4u, &ok);
    q->qsa_v    = v41_alloc((uint64_t)cap * 512u * 4u, &ok);
    q->qsa_q    = v41_alloc((uint64_t)cap * 4096u * 4u, &ok);
    q->qsa_g    = q->gdn_z;
    q->qsa_iq   = v41_alloc((uint64_t)cap * 512u * 4u, &ok);
    q->qsa_ik   = v41_alloc((uint64_t)cap * 128u * 4u, &ok);
    q->qsa_iscr = v41_alloc((uint64_t)cap * (uint64_t)q->qsa_ng_max * 4u, &ok);
    q->qsa_topk = v41_alloc((uint64_t)cap * ng_bud * 4u, &ok);
    q->qsa_o    = q->gdn_o;

    const uint64_t phlen = (uint64_t)(c->ple_conv_kernel - 1) * (uint64_t)c->ple_conv_dilation;
    q->ple_emb  = v41_alloc((uint64_t)cap * (uint64_t)c->ple_dim * 4u, &ok);
    q->ple_k    = v41_alloc((uint64_t)cap * HCE * 4u, &ok);
    q->ple_kn   = v41_alloc((uint64_t)cap * HCE * 4u, &ok);
    q->ple_v    = v41_alloc((uint64_t)cap * E * 4u, &ok);
    q->ple_qn   = v41_alloc((uint64_t)cap * HCE * 4u, &ok);
    q->ple_gv   = v41_alloc((uint64_t)cap * HCE * 4u, &ok);
    q->ple_gvn  = v41_alloc((uint64_t)cap * HCE * 4u, &ok);
    q->ple_hist = v41_alloc(phlen * HCE * 4u, &ok);
    if (ok && !ds4_gpu_tensor_fill_f32(q->ple_hist, 0.0f, phlen * HCE)) ok = false;

    const int n_ple_h = 2 * c->ple_heads_per_ngram;
    q->ple_host_pin = ds4_gpu_host_alloc((uint64_t)cap * (uint64_t)c->ple_dim * 4u);
    if (!q->ple_host_pin) ok = false;
    q->ple_rows   = xmalloc((size_t)cap * (size_t)n_ple_h * sizeof(int64_t));
    q->ple_bounce = xmalloc(256u);

    uint32_t n_lin = 0;
    for (uint32_t il = 0; il < DS4_N_LAYER; il++) {
        if (((int)il + 1) % c->full_interval != 0) n_lin++;
    }
    const uint64_t s_one_elems = 32ull * 128u * 128u;
    const uint64_t s_one_bytes = s_one_elems * 4u;
    if (n_lin > 0u) {
        q->gdn_S_pool = v41_alloc((uint64_t)n_lin * s_one_bytes, &ok);
        if (ok && !ds4_gpu_tensor_fill_f32(q->gdn_S_pool, 0.0f, (uint64_t)n_lin * s_one_elems)) ok = false;
    }

    uint32_t li = 0;
    for (uint32_t il = 0; il < DS4_N_LAYER && ok; il++) {
        if (((int)il + 1) % c->full_interval != 0) {
            const uint64_t hlen = (uint64_t)(c->lin_conv - 1);
            q->gdn_conv[il] = v41_alloc(hlen * 8192u * 4u, &ok);
            q->gdn_S[il]    = ds4_gpu_tensor_view(q->gdn_S_pool, (uint64_t)li * s_one_bytes, s_one_bytes);
            if (!q->gdn_S[il]) ok = false;
            li++;
            if (ok && !ds4_gpu_tensor_fill_f32(q->gdn_conv[il], 0.0f, hlen * 8192u))
                ok = false;
        } else {
            q->qsa_kc[il]    = v41_alloc((uint64_t)kv_cap * 512u * 2u, &ok);
            q->qsa_vc[il]    = v41_alloc((uint64_t)kv_cap * 512u * 2u, &ok);
            q->qsa_ikc[il]   = v41_alloc((uint64_t)q->qsa_ng_max * 128u * 2u, &ok);
            q->qsa_ikrem[il] = v41_alloc((uint64_t)c->idx_compress_ratio * 128u * 4u, &ok);
            if (ok && !ds4_gpu_tensor_fill_f32(q->qsa_ikrem[il], 0.0f, (uint64_t)c->idx_compress_ratio * 128u))
                ok = false;
        }
    }
    (void)MFF;
    if (ok && !v41_state_plugins(st)) ok = false;
    if (!ok) {
        fprintf(stderr, "ds4: Qwen4 state alloc failed (cap=%u ctx=%u)\n", cap, ctx);
        ds4_v41_set_error("Qwen4 state alloc failed (cap=%u ctx=%u)", cap, ctx);
        qwen4_state_free(st);
    }
    return ok;
}

bool qwen4_state_alloc(ds4_v41_state *st, uint32_t cap, uint32_t ctx, uint32_t logits_rows) {
    return qwen4_state_alloc_kv(st, cap, ctx, ctx, logits_rows);
}

static bool q4_grow_tensor(ds4_gpu_tensor **slot, uint64_t copy_bytes, uint64_t new_bytes) {
    if (!slot || !*slot) return true;
    if (ds4_gpu_tensor_bytes(*slot) >= new_bytes) return true;
    ds4_gpu_tensor *nb = ds4_gpu_tensor_alloc(new_bytes);
    if (!nb) return false;
    if (copy_bytes > 0u) {
        if (!ds4_gpu_tensor_copy(nb, 0, *slot, 0, copy_bytes) || !ds4_gpu_synchronize()) {
            ds4_gpu_tensor_free(nb);
            return false;
        }
    }
    ds4_gpu_tensor_free(*slot);
    *slot = nb;
    return true;
}

static bool q4_shrink_tensor(ds4_gpu_tensor **slot, uint64_t new_bytes) {
    if (!slot || !*slot) return true;
    if (ds4_gpu_tensor_bytes(*slot) <= new_bytes) return true;
    ds4_gpu_tensor *nb = ds4_gpu_tensor_alloc(new_bytes);
    if (!nb) return false;
    ds4_gpu_tensor_free(*slot);
    *slot = nb;
    return true;
}

/* 预填完进入长解码前收缩按 cap_tok 分配的激活缓冲(512 -> 1/10 可立刻归还 ~240 MiB Metal 内存)。 */
bool qwen4_state_shrink_for_decode(ds4_v41_state *st, uint32_t new_cap) {
    if (!st || !st->q4 || new_cap == 0u || new_cap >= st->cap_tok) return true;
    ds4_qwen4_state *q = st->q4;
    if (!ds4_gpu_synchronize()) return false;
    const ds4_qwen4_cfg *c = &g_ds4_qwen4;
    const uint64_t E = DS4_N_EMBD, K = DS4_N_EXPERT_USED, NE = DS4_N_EXPERT;
    const uint64_t HC = (uint64_t)c->n_hc, HCE = HC * E, SFF = (uint64_t)c->n_shared_ff;
    const uint64_t ng_bud = (uint64_t)(c->idx_budget / c->idx_compress_ratio);
    const uint64_t nc = (uint64_t)new_cap;
    bool ok = true;
    ok = ok && q4_shrink_tensor(&st->hc, nc * HCE * 4u) && q4_shrink_tensor(&st->x, nc * E * 4u) &&
               q4_shrink_tensor(&st->xn, nc * E * 4u) && q4_shrink_tensor(&st->y, nc * E * 4u) &&
               q4_shrink_tensor(&st->glog, nc * NE * 4u) && q4_shrink_tensor(&st->sel, nc * K * 4u) &&
               q4_shrink_tensor(&st->rw, nc * K * 4u) && q4_shrink_tensor(&st->pre, nc * HC * 4u) &&
               q4_shrink_tensor(&st->post, nc * HC * 4u);
    ok = ok && q4_shrink_tensor(&q->hn, nc * HCE * 4u) && q4_shrink_tensor(&q->hc_mid, nc * (uint64_t)c->hc_lowrank * 4u) &&
               q4_shrink_tensor(&q->hc_mix, nc * HCE * 4u) && q4_shrink_tensor(&q->hc_inj, nc * HC * 4u) &&
               q4_shrink_tensor(&q->sub, nc * E * 4u) && q4_shrink_tensor(&q->sh_g, nc * SFF * 4u) &&
               q4_shrink_tensor(&q->sh_u, nc * SFF * 4u) && q4_shrink_tensor(&q->sh_h, nc * SFF * 4u) &&
               q4_shrink_tensor(&q->sh_s, nc * 4u) && q4_shrink_tensor(&q->sh_o, nc * E * 4u);
    ok = ok && q4_shrink_tensor(&q->gdn_qkv, nc * 8192u * 4u) && q4_shrink_tensor(&q->gdn_qkv_c, nc * 8192u * 4u) &&
               q4_shrink_tensor(&q->gdn_z, nc * 4096u * 4u) && q4_shrink_tensor(&q->gdn_a, nc * 32u * 4u) &&
               q4_shrink_tensor(&q->gdn_b, nc * 32u * 4u) && q4_shrink_tensor(&q->gdn_o, nc * 4096u * 4u);
    ok = ok && q4_shrink_tensor(&q->qsa_k, nc * 512u * 4u) && q4_shrink_tensor(&q->qsa_v, nc * 512u * 4u) &&
               q4_shrink_tensor(&q->qsa_q, nc * 4096u * 4u) && q4_shrink_tensor(&q->qsa_iq, nc * 512u * 4u) &&
               q4_shrink_tensor(&q->qsa_ik, nc * 128u * 4u) && q4_shrink_tensor(&q->qsa_iscr, nc * (uint64_t)q->qsa_ng_max * 4u) &&
               q4_shrink_tensor(&q->qsa_topk, nc * ng_bud * 4u);
    ok = ok && q4_shrink_tensor(&q->ple_emb, nc * (uint64_t)c->ple_dim * 4u) &&
               q4_shrink_tensor(&q->ple_k, nc * HCE * 4u) && q4_shrink_tensor(&q->ple_kn, nc * HCE * 4u) &&
               q4_shrink_tensor(&q->ple_v, nc * E * 4u) && q4_shrink_tensor(&q->ple_qn, nc * HCE * 4u) &&
               q4_shrink_tensor(&q->ple_gv, nc * HCE * 4u) && q4_shrink_tensor(&q->ple_gvn, nc * HCE * 4u);
    if (ok && st->ampT) {
        uint32_t kmax = 0u;
        for (uint32_t il = 0u; il < DS4_N_LAYER; il++) if (st->ampK[il] > kmax) kmax = st->ampK[il];
        if (kmax > 0u) ok = q4_shrink_tensor(&st->ampT, nc * (uint64_t)kmax * 4u);
    }
    if (ok && q->lora_T && q->lora && q->lora->max_rank > 0u)
        ok = q4_shrink_tensor(&q->lora_T, nc * (uint64_t)q->lora->max_rank * 4u);
    if (ok && q->mtp_active) {
        ok = q4_shrink_tensor(&q->mtp_hn_e, nc * E * 4u) && q4_shrink_tensor(&q->mtp_fe, nc * E * 4u);
    }
    q->moe_lo = st->glog; st->so = q->sh_o; q->qsa_qg = q->gdn_qkv; q->qsa_g = q->gdn_z; q->qsa_o = q->gdn_o;
    if (ok) ok = ds4_gpu_tensor_fill_f32(st->pre, 0.5f, nc * HC) && ds4_gpu_tensor_fill_f32(st->post, 0.5f, nc * HC);
    if (ok) {
        void *npin = ds4_gpu_host_alloc(nc * (uint64_t)c->ple_dim * 4u);
        if (npin) { ds4_gpu_host_free(q->ple_host_pin); q->ple_host_pin = npin; }
        st->cap_tok = new_cap; q->cap_tok = new_cap; st->iscap_gen++;
    }
    return ok;
}

bool qwen4_kv_ensure(ds4_v41_state *st, uint32_t need_pos) {
    if (!st || !st->q4) return false;
    ds4_qwen4_state *q = st->q4;
    if (need_pos <= q->kv_cap) return true;
    if (need_pos > st->ctx) return false;
    if (!ds4_gpu_synchronize()) return false;

    const ds4_qwen4_cfg *c = &g_ds4_qwen4;
    const uint32_t step = (ds4_gpu_recommended_max_working_set_bytes() > 0u) ? 2048u : 4096u;
    uint32_t new_cap = q->kv_cap + step;
    if (new_cap < need_pos) new_cap = (need_pos + 1023u) & ~1023u;
    if (new_cap > st->ctx) new_cap = st->ctx;

    const uint32_t ratio = (uint32_t)(c->idx_compress_ratio > 0 ? c->idx_compress_ratio : 1);
    const uint32_t new_ng = new_cap / ratio + 2u;

    /* Invalidate cached decode/MTP graphs before swapping KV buffer pointers. */
    st->iscap_gen++;
    for (uint32_t i = 0u; i < 10u; i++) {
        if (q->mtp_g_step0[i]) {
            ds4_gpu_decode_graph_free(q->mtp_g_step0[i]);
            q->mtp_g_step0[i] = NULL;
        }
    }
    if (q->mtp_g_chain) {
        ds4_gpu_decode_graph_free(q->mtp_g_chain);
        q->mtp_g_chain = NULL;
    }

    const uint64_t kv_copy = (uint64_t)st->n_past * 512u * 2u;
    const uint64_t kv_new = (uint64_t)new_cap * 512u * 2u;
    const uint64_t ik_copy = (uint64_t)(st->n_past / ratio) * 128u * 2u;
    const uint64_t ik_new = (uint64_t)new_ng * 128u * 2u;

    for (uint32_t il = 0; il < DS4_N_LAYER; il++) {
        if (((int)il + 1) % c->full_interval != 0) continue;
        if (!q4_grow_tensor(&q->qsa_kc[il], kv_copy, kv_new) ||
            !q4_grow_tensor(&q->qsa_vc[il], kv_copy, kv_new) ||
            !q4_grow_tensor(&q->qsa_ikc[il], ik_copy, ik_new)) {
            fprintf(stderr, "ds4: Qwen4 KV grow failed (kv_cap %u -> %u)\n", q->kv_cap, new_cap);
            ds4_v41_set_error("Qwen4 KV grow failed (%u -> %u)", q->kv_cap, new_cap);
            return false;
        }
    }
    if (q->mtp_active) {
        const uint64_t mkv_copy = (uint64_t)q->mtp_n_past * 512u * 2u;
        const uint64_t mik_copy = (uint64_t)(q->mtp_n_past / ratio) * 128u * 2u;
        if (!q4_grow_tensor(&q->mtp_qsa_kc, mkv_copy, kv_new) ||
            !q4_grow_tensor(&q->mtp_qsa_vc, mkv_copy, kv_new) ||
            !q4_grow_tensor(&q->mtp_qsa_ikc, mik_copy, ik_new)) {
            fprintf(stderr, "ds4: Qwen4 MTP KV grow failed (kv_cap %u -> %u)\n", q->kv_cap, new_cap);
            return false;
        }
    }
    ds4_gpu_tensor *new_iscr = ds4_gpu_tensor_alloc((uint64_t)q->cap_tok * (uint64_t)new_ng * 4u);
    if (!new_iscr) {
        fprintf(stderr, "ds4: Qwen4 qsa_iscr grow failed (kv_cap %u -> %u)\n", q->kv_cap, new_cap);
        return false;
    }
    ds4_gpu_tensor_free(q->qsa_iscr);
    q->qsa_iscr = new_iscr;
    q->kv_cap = new_cap;
    q->qsa_ng_max = new_ng;
    return true;
}

void qwen4_state_reset(ds4_v41_state *st) {
    ds4_qwen4_state *q = st->q4;
    if (!q) return;
    const ds4_qwen4_cfg *c = &g_ds4_qwen4;
    const uint64_t phlen = (uint64_t)(c->ple_conv_kernel - 1) * (uint64_t)c->ple_conv_dilation;
    const uint64_t HCE = (uint64_t)c->n_hc * DS4_N_EMBD;
    if (q->gdn_bank) {
        for (uint32_t il = 0; il < DS4_N_LAYER; il++) {
            ds4_gpu_tensor *tmp = q->gdn_S[il];
            q->gdn_S[il] = q->gdn_S_alt[il];
            q->gdn_S_alt[il] = tmp;
        }
        q->gdn_bank = 0;
    }
    uint64_t n_lin = 0u;
    for (uint32_t il = 0u; il < DS4_N_LAYER; il++) {
        if (((int)il + 1) % c->full_interval != 0) n_lin++;
    }
    const uint64_t s_pool_elems = n_lin * 32ull * 128u * 128u;
    if (q->ple_hist) (void)ds4_gpu_tensor_fill_f32(q->ple_hist, 0.0f, phlen * HCE);
    if (q->gdn_S_pool && s_pool_elems) (void)ds4_gpu_tensor_fill_f32(q->gdn_S_pool, 0.0f, s_pool_elems);
    if (q->gdn_S_alt_pool && s_pool_elems) (void)ds4_gpu_tensor_fill_f32(q->gdn_S_alt_pool, 0.0f, s_pool_elems);
    for (uint32_t il = 0; il < DS4_N_LAYER; il++) {
        if (q->gdn_conv[il]) (void)ds4_gpu_tensor_fill_f32(q->gdn_conv[il], 0.0f, (uint64_t)(c->lin_conv - 1) * 8192u);
        if (q->qsa_ikrem[il])(void)ds4_gpu_tensor_fill_f32(q->qsa_ikrem[il], 0.0f, (uint64_t)c->idx_compress_ratio * 128u);
    }
    q->mtp_n_past = 0;
    q->mtp_has_prev = 0;
    q->mrope_len = 0;
    q->rope_delta = 0;
    if (q->mtp_qsa_ikrem)
        (void)ds4_gpu_tensor_fill_f32(q->mtp_qsa_ikrem, 0.0f, (uint64_t)c->idx_compress_ratio * 128u);
    st->n_past = 0;
}

void qwen4_state_free(ds4_v41_state *st) {
    v41_graph_free(st);
    v41_amp_free(st);
    ds4_qwen4_state *q = st->q4;
    if (q) {
        qwen4_mtp_free(st);
        qwen4_ple_close(q);
        ds4_gpu_tensor_free(q->hn); ds4_gpu_tensor_free(q->hc_mid);
        ds4_gpu_tensor_free(q->hc_mix); ds4_gpu_tensor_free(q->hc_inj);
        ds4_gpu_tensor_free(q->sub);
        ds4_gpu_tensor_free(q->sh_g); ds4_gpu_tensor_free(q->sh_u);
        ds4_gpu_tensor_free(q->sh_h); ds4_gpu_tensor_free(q->sh_s);
        ds4_gpu_tensor_free(q->sh_o);
        ds4_gpu_tensor_free(q->gdn_qkv); ds4_gpu_tensor_free(q->gdn_qkv_c);
        ds4_gpu_tensor_free(q->gdn_z); ds4_gpu_tensor_free(q->gdn_a);
        ds4_gpu_tensor_free(q->gdn_b); ds4_gpu_tensor_free(q->gdn_o);
        ds4_gpu_tensor_free(q->qsa_k); ds4_gpu_tensor_free(q->qsa_v);
        ds4_gpu_tensor_free(q->qsa_q); ds4_gpu_tensor_free(q->qsa_iq);
        ds4_gpu_tensor_free(q->qsa_ik); ds4_gpu_tensor_free(q->qsa_iscr);
        ds4_gpu_tensor_free(q->qsa_topk);
        ds4_gpu_tensor_free(q->ple_emb); ds4_gpu_tensor_free(q->ple_k);
        ds4_gpu_tensor_free(q->ple_kn); ds4_gpu_tensor_free(q->ple_v);
        ds4_gpu_tensor_free(q->ple_qn); ds4_gpu_tensor_free(q->ple_gv);
        ds4_gpu_tensor_free(q->ple_gvn); ds4_gpu_tensor_free(q->ple_hist);
        for (uint32_t il = 0; il < DS4_MAX_LAYER; il++) {
            ds4_gpu_tensor_free(q->gdn_conv[il]);
            ds4_gpu_tensor_free(q->gdn_S[il]);
            ds4_gpu_tensor_free(q->qsa_kc[il]);
            ds4_gpu_tensor_free(q->qsa_vc[il]);
            ds4_gpu_tensor_free(q->qsa_ikc[il]);
            ds4_gpu_tensor_free(q->qsa_ikrem[il]);
        }
        ds4_gpu_tensor_free(q->gdn_S_pool);
        ds4_gpu_tensor_free(q->mrope_pos_dev);
        ds4_gpu_host_free(q->ple_host_pin); free(q->ple_rows); free(q->ple_bounce);
        free(q);
        st->q4 = NULL;
    }
    ds4_gpu_tensor_free(st->tok); ds4_gpu_tensor_free(st->pos); ds4_gpu_tensor_free(st->vrows);
    ds4_gpu_tensor_free(st->hc);  ds4_gpu_tensor_free(st->x);
    ds4_gpu_tensor_free(st->xn);  ds4_gpu_tensor_free(st->y);
    ds4_gpu_tensor_free(st->glog);ds4_gpu_tensor_free(st->sel);
    ds4_gpu_tensor_free(st->rw);  ds4_gpu_tensor_free(st->logits);
    ds4_gpu_tensor_free(st->xlast);
    ds4_gpu_tensor_free(st->pre); ds4_gpu_tensor_free(st->post);
    free(st->hist);
    free(st->himg);
    memset(st, 0, sizeof(*st));
}
#endif
