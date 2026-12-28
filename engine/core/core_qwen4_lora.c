/* core_qwen4_lora.c — Qwen4-35B-A3B multi-target LoRA (GDN, QSA, Shared-MLP) sidecar, training, and gradcheck. */
#include "core_ptrain.h"
#include "core_qwen4_lora.h"
#include "young_gpu_bwd.h"
#include <sys/stat.h>

#ifndef DS4_NO_GPU
static struct {
    int valid, refs;
    ds4_q4_lora_bank bank;
} g_q4l;

static const char *q4l_slot_name(int is_full, int sl) {
    static const char *const gn[Q4L_NSLOTS] = { "ssm_in", "ssm_gate", "-", "ssm_out", "sh_gate", "sh_up", "sh_down" };
    static const char *const qn[Q4L_NSLOTS] = { "qsa_q", "qsa_k", "qsa_v", "qsa_o", "sh_gate", "sh_up", "sh_down" };
    if (sl < 0 || sl >= Q4L_NSLOTS) return "?";
    return is_full ? qn[sl] : gn[sl];
}

static bool q4l_slot_dims(const ds4_engine *e, uint32_t il, int sl, uint32_t *din, uint32_t *dout) {
    if (il >= DS4_N_LAYER) return false;
    const ds4_layer_weights *l = &e->weights.layer[il];
    const ds4_qwen4_layer_weights *ql = &g_ds4_q4_weights.layer[il];
    const int is_full = (((int)il + 1) % g_ds4_qwen4.full_interval == 0);
    const ds4_tensor *w = NULL;
    switch (sl) {
        case Q4L_ATTN_IN0: w = is_full ? ql->q : ql->ssm_in; break;
        case Q4L_ATTN_IN1: w = is_full ? ql->k : ql->ssm_gate; break;
        case Q4L_ATTN_IN2: w = is_full ? ql->v : NULL; break;
        case Q4L_ATTN_OUT: w = is_full ? ql->o : ql->ssm_out; break;
        case Q4L_SH_GATE:  w = l->ffn_gate_shexp; break;
        case Q4L_SH_UP:    w = l->ffn_up_shexp; break;
        case Q4L_SH_DOWN:  w = l->ffn_down_shexp; break;
        default: break;
    }
    if (!w) return false;
    *din = (uint32_t)w->dim[0];
    *dout = (uint32_t)w->dim[1];
    return (*din > 0u && *dout > 0u);
}

static void q4l_bank_free(ds4_q4_lora_bank *b) {
    for (uint32_t il = 0; il < DS4_MAX_LAYER; il++) {
        for (int s = 0; s < Q4L_NSLOTS; s++) {
            if (b->A[il][s]) { ds4_gpu_tensor_free(b->A[il][s]); b->A[il][s] = NULL; }
            if (b->B[il][s]) { ds4_gpu_tensor_free(b->B[il][s]); b->B[il][s] = NULL; }
            b->rank[il][s] = b->din[il][s] = b->dout[il][s] = 0u;
        }
    }
    b->max_rank = b->n_active = 0u;
}

void q4_lora_cache_drop(void) {
    if (!g_q4l.valid) return;
    if (g_q4l.refs > 0) {
        fprintf(stderr, "ds4: [q4lora] cache still held by %d state(s), skip drop\n", g_q4l.refs);
        return;
    }
    q4l_bank_free(&g_q4l.bank);
    memset(&g_q4l, 0, sizeof g_q4l);
}

static int q4l_read_layer(const char *dir, uint32_t il, ds4_q4_lora_bank *b, int check_existing, double *mb_io) {
    char p[4200];
    snprintf(p, sizeof p, "%s/q4lora_L%02u.bin", dir, il);
    FILE *f = fopen(p, "rb");
    if (!f) return 0;
    uint32_t hd[4] = { 0 };
    if (fread(hd, 4, 4, f) != 4 || hd[0] != Q4L_MAGIC || hd[1] != Q4L_VER ||
        hd[2] == 0u || hd[2] > Q4L_NSLOTS || hd[3] == 0u || hd[3] > Q4L_MAX_RANK) {
        fprintf(stderr, "ds4: [q4lora] bad header in %s\n", p);
        fclose(f);
        return -1;
    }
    uint64_t bytes_read = 16u;
    float *buf = NULL;
    size_t bcap = 0u;
    bool ok = true;
    for (uint32_t k = 0; ok && k < hd[2]; k++) {
        uint32_t sh[4] = { 0 };
        if (fread(sh, 4, 4, f) != 4 || sh[0] >= Q4L_NSLOTS || !sh[1] || !sh[2] || !sh[3] || sh[3] > Q4L_MAX_RANK) {
            ok = false; break;
        }
        const uint32_t sl = sh[0], din = sh[1], dout = sh[2], rk = sh[3];
        const uint64_t na = (uint64_t)rk * dout, nb = (uint64_t)rk * din;
        const size_t need = (size_t)(na > nb ? na : nb) * 4u;
        if (bcap < need) { free(buf); buf = xmalloc(need); bcap = need; }
        if (check_existing) {
            if (!b->A[il][sl] || !b->B[il][sl] || b->din[il][sl] != din || b->dout[il][sl] != dout || b->rank[il][sl] != rk) {
                ok = false; break;
            }
        } else {
            if (b->A[il][sl]) { ok = false; break; }
            b->A[il][sl] = ds4_gpu_tensor_alloc(na * 4u);
            b->B[il][sl] = ds4_gpu_tensor_alloc(nb * 4u);
            if (!b->A[il][sl] || !b->B[il][sl]) { ok = false; break; }
            b->din[il][sl] = din; b->dout[il][sl] = dout; b->rank[il][sl] = rk;
            if (rk > b->max_rank) b->max_rank = rk;
            b->n_active++;
        }
        if (fread(buf, 4, (size_t)na, f) != (size_t)na || !ds4_gpu_tensor_write(b->A[il][sl], 0, buf, na * 4u) ||
            fread(buf, 4, (size_t)nb, f) != (size_t)nb || !ds4_gpu_tensor_write(b->B[il][sl], 0, buf, nb * 4u)) {
            ok = false; break;
        }
        bytes_read += 16u + (na + nb) * 4u;
    }
    free(buf);
    fclose(f);
    if (!ok) { fprintf(stderr, "ds4: [q4lora] corrupt or mismatched %s\n", p); return -1; }
    if (mb_io) *mb_io += (double)bytes_read / 1e6;
    return 1;
}

int q4_lora_cache_load(const char *pt_dir, double *mb_io) {
    q4_lora_cache_drop();
    if (!pt_dir || !pt_dir[0] || DS4_MODEL_VARIANT != DS4_VARIANT_QWEN4) return 0;
    if (g_q4l.valid) return -1;
    int n_layers = 0;
    double lmb = 0.0;
    for (uint32_t il = 0; il < DS4_N_LAYER; il++) {
        const int r = q4l_read_layer(pt_dir, il, &g_q4l.bank, 0, &lmb);
        if (r < 0) { q4l_bank_free(&g_q4l.bank); return -1; }
        n_layers += r;
    }
    if (!n_layers) return 0;
    g_q4l.valid = 1;
    if (mb_io) *mb_io += lmb;
    fprintf(stderr, "ds4: [q4lora] loaded %d layers (%u adapters, max_r=%u, %.1f MB) <- %s\n",
            n_layers, g_q4l.bank.n_active, g_q4l.bank.max_rank, lmb, pt_dir);
    return n_layers;
}

bool q4_lora_cache_attach(ds4_v41_state *st) {
    if (!st || !st->q4 || !g_q4l.valid || !g_q4l.bank.n_active) return true;
    ds4_qwen4_state *q = st->q4;
    q->lora = &g_q4l.bank;
    q->lora_shared = 1u;
    g_q4l.refs++;
    if (q->lora_T) { ds4_gpu_tensor_free(q->lora_T); q->lora_T = NULL; }
    q->lora_T = ds4_gpu_tensor_alloc((uint64_t)st->cap_tok * g_q4l.bank.max_rank * 4u);
    return q->lora_T != NULL;
}

void q4_lora_state_detach(ds4_v41_state *st) {
    if (!st || !st->q4) return;
    ds4_qwen4_state *q = st->q4;
    if (q->lora_shared) {
        q->lora_shared = 0u;
        if (g_q4l.refs > 0) g_q4l.refs--;
    }
    q->lora = NULL;
    if (q->lora_T) { ds4_gpu_tensor_free(q->lora_T); q->lora_T = NULL; }
}

bool q4_lora_has_slot(const ds4_v41_state *st, uint32_t il, int slot) {
    if (!st || !st->q4 || !st->q4->lora || il >= DS4_N_LAYER || slot < 0 || slot >= Q4L_NSLOTS) return false;
    return st->q4->lora->A[il][slot] != NULL && st->q4->lora->rank[il][slot] > 0u;
}

bool q4_lora_apply(const ds4_v41_state *st, uint32_t il, int slot,
                   ds4_gpu_tensor *y, const ds4_gpu_tensor *x, uint32_t n_tok, int round_bf16) {
    if (!q4_lora_has_slot(st, il, slot)) return true;
    const ds4_qwen4_state *q = st->q4;
    const ds4_q4_lora_bank *b = q->lora;
    const uint32_t din = b->din[il][slot], dout = b->dout[il][slot], rk = b->rank[il][slot];
    if (!ds4_gpu_v41_lora_apply_tensor(y, x, b->A[il][slot], b->B[il][slot], q->lora_T, n_tok, din, dout, rk))
        return false;
    if (round_bf16 && !ds4_gpu_v41_round_bf16_tensor(y, (uint64_t)n_tok * dout))
        return false;
    return true;
}

static uint64_t q4l_rng;
static double q4l_randn(void) {
    double u[2];
    for (int i = 0; i < 2; i++) {
        q4l_rng ^= q4l_rng >> 12; q4l_rng ^= q4l_rng << 25; q4l_rng ^= q4l_rng >> 27;
        u[i] = ((double)((q4l_rng * 2685821657736338717ull) >> 11) + 0.5) / 9007199254740992.0;
    }
    return sqrt(-2.0 * log(u[0])) * cos(6.283185307179586 * u[1]);
}

bool q4_lora_train_alloc(const ds4_engine *e, const pt_cfg *c, pt_run *r) {
    if (!c->lora_rank || DS4_MODEL_VARIANT != DS4_VARIANT_QWEN4 || !r->st.q4) return true;
    if (c->lora_rank > Q4L_MAX_RANK) {
        fprintf(stderr, "ds4: [q4lora] lora_rank %u > max %u\n", c->lora_rank, Q4L_MAX_RANK);
        return false;
    }
    ds4_q4_lora_train *lt = xcalloc(1, sizeof *lt);
    r->q4l = lt;
    bool ok = true;
    const uint32_t rk = c->lora_rank, cap = c->maxlen;
    q4l_rng = 0x517CC1B727220A95ull ^ ((uint64_t)c->seed * 0x94D049BB133111EBull);
    uint64_t tot_params = 0u;
    float *buf = NULL;
    size_t bcap = 0u;

    for (uint32_t il = c->layer_lo; il <= c->layer_hi && ok; il++) {
        for (int sl = 0; sl < Q4L_NSLOTS && ok; sl++) {
            uint32_t din = 0u, dout = 0u;
            if (!q4l_slot_dims(e, il, sl, &din, &dout)) continue;
            const uint64_t na = (uint64_t)rk * dout, nb = (uint64_t)rk * din;
            lt->bank.din[il][sl] = din; lt->bank.dout[il][sl] = dout; lt->bank.rank[il][sl] = rk;
            lt->bank.A[il][sl] = v41_alloc(na * 4u, &ok); lt->bank.B[il][sl] = v41_alloc(nb * 4u, &ok);
            lt->gA[il][sl]     = v41_alloc(na * 4u, &ok); lt->gB[il][sl]     = v41_alloc(nb * 4u, &ok);
            lt->mA[il][sl]     = v41_alloc(na * 4u, &ok); lt->vA[il][sl]     = v41_alloc(na * 4u, &ok);
            lt->mB[il][sl]     = v41_alloc(nb * 4u, &ok); lt->vB[il][sl]     = v41_alloc(nb * 4u, &ok);
            if (!ok) break;
            if (bcap < (size_t)nb * 4u) { free(buf); buf = xmalloc((size_t)nb * 4u); bcap = (size_t)nb * 4u; }
            const float std = c->init_std > 0.f ? c->init_std : (float)(1.0 / sqrt((double)din));
            for (uint64_t t = 0; t < nb; t++) buf[t] = (float)(q4l_randn() * std);
            ok = ds4_gpu_tensor_fill_f32(lt->bank.A[il][sl], 0.f, na) &&
                 ds4_gpu_tensor_write(lt->bank.B[il][sl], 0, buf, nb * 4u) &&
                 ds4_gpu_tensor_fill_f32(lt->gA[il][sl], 0.f, na) && ds4_gpu_tensor_fill_f32(lt->gB[il][sl], 0.f, nb) &&
                 ds4_gpu_tensor_fill_f32(lt->mA[il][sl], 0.f, na) && ds4_gpu_tensor_fill_f32(lt->vA[il][sl], 0.f, na) &&
                 ds4_gpu_tensor_fill_f32(lt->mB[il][sl], 0.f, nb) && ds4_gpu_tensor_fill_f32(lt->vB[il][sl], 0.f, nb);
            lt->bank.n_active++;
            tot_params += na + nb;
        }
    }
    free(buf);
    lt->bank.max_rank = rk;
    lt->T  = v41_alloc((uint64_t)cap * rk * 4u, &ok);
    lt->gT = v41_alloc((uint64_t)cap * rk * 4u, &ok);
    if (ok && c->init[0]) {
        int loaded = 0;
        for (uint32_t il = c->layer_lo; il <= c->layer_hi && ok; il++) {
            const int rd = q4l_read_layer(c->init, il, &lt->bank, 1, NULL);
            if (rd < 0) { ok = false; break; }
            loaded += rd;
        }
        if (ok && loaded > 0)
            fprintf(stderr, "ds4: [q4lora] init loaded %d layers from %s\n", loaded, c->init);
        else if (ok)
            fprintf(stderr, "ds4: [q4lora] init %s has no q4lora_Lnn.bin, starting LoRA fresh (A=0)\n", c->init);
    }
    if (ok) {
        q4_lora_state_detach(&r->st);
        r->st.q4->lora = &lt->bank;
        r->st.q4->lora_shared = 0u;
        r->st.q4->lora_T = v41_alloc((uint64_t)cap * rk * 4u, &ok);
    }
    if (!ok) {
        fprintf(stderr, "ds4: [q4lora] training alloc failed (rank=%u)\n", rk);
        q4_lora_train_free(r);
        return false;
    }
    fprintf(stderr, "ds4: [q4lora] enabled L%u-L%u rank=%u (%u adapters, %.2fM params, %.2f GiB state)\n",
            c->layer_lo, c->layer_hi, rk, lt->bank.n_active,
            (double)tot_params / 1e6, (double)tot_params * 16.0 / 1073741824.0);
    return true;
}

void q4_lora_train_free(pt_run *r) {
    ds4_q4_lora_train *lt = r->q4l;
    if (!lt) return;
    if (r->st.q4 && !r->st.q4->lora_shared && r->st.q4->lora == &lt->bank) r->st.q4->lora = NULL;
    q4l_bank_free(&lt->bank);
    for (uint32_t il = 0; il < DS4_MAX_LAYER; il++) {
        for (int s = 0; s < Q4L_NSLOTS; s++) {
            ds4_gpu_tensor **ps[] = { &lt->gA[il][s], &lt->gB[il][s], &lt->mA[il][s], &lt->vA[il][s], &lt->mB[il][s], &lt->vB[il][s] };
            for (size_t i = 0; i < 6; i++) if (*ps[i]) { ds4_gpu_tensor_free(*ps[i]); *ps[i] = NULL; }
        }
    }
    if (lt->T) ds4_gpu_tensor_free(lt->T);
    if (lt->gT) ds4_gpu_tensor_free(lt->gT);
    free(lt);
    r->q4l = NULL;
}

bool q4_lora_save(const pt_cfg *c, const pt_run *r, const char *dir) {
    const ds4_q4_lora_train *lt = r->q4l;
    if (!lt || !lt->bank.n_active) return true;
    mkdir(dir, 0755);
    float *buf = NULL;
    size_t bcap = 0u;
    bool ok = true;
    for (uint32_t il = c->layer_lo; il <= c->layer_hi && ok; il++) {
        uint32_t ns = 0u, rk_l = 0u;
        for (int s = 0; s < Q4L_NSLOTS; s++) if (lt->bank.A[il][s]) { ns++; rk_l = lt->bank.rank[il][s]; }
        if (!ns) continue;
        char p[1200];
        snprintf(p, sizeof p, "%s/q4lora_L%02u.bin", dir, il);
        FILE *f = fopen(p, "wb");
        if (!f) { ok = false; break; }
        const uint32_t hd[4] = { Q4L_MAGIC, Q4L_VER, ns, rk_l };
        ok = fwrite(hd, 4, 4, f) == 4;
        for (int s = 0; ok && s < Q4L_NSLOTS; s++) {
            if (!lt->bank.A[il][s]) continue;
            const uint32_t din = lt->bank.din[il][s], dout = lt->bank.dout[il][s], rk = lt->bank.rank[il][s];
            const uint64_t na = (uint64_t)rk * dout, nb = (uint64_t)rk * din;
            const size_t need = (size_t)(na > nb ? na : nb) * 4u;
            if (bcap < need) { free(buf); buf = xmalloc(need); bcap = need; }
            const uint32_t sh[4] = { (uint32_t)s, din, dout, rk };
            ok = fwrite(sh, 4, 4, f) == 4 &&
                 ds4_gpu_tensor_read(lt->bank.A[il][s], 0, buf, na * 4u) && fwrite(buf, 4, (size_t)na, f) == (size_t)na &&
                 ds4_gpu_tensor_read(lt->bank.B[il][s], 0, buf, nb * 4u) && fwrite(buf, 4, (size_t)nb, f) == (size_t)nb;
        }
        fclose(f);
    }
    free(buf);
    if (!ok) fprintf(stderr, "ds4: [q4lora] save failed %s\n", dir);
    return ok;
}

bool q4_lora_bwd_slot(pt_run *r, uint32_t il, int sl, ds4_gpu_tensor *gx,
                      const ds4_gpu_tensor *gy, const ds4_gpu_tensor *x, uint32_t n_tok) {
    ds4_q4_lora_train *lt = r->q4l;
    if (!lt || il >= DS4_N_LAYER || sl < 0 || sl >= Q4L_NSLOTS || !lt->bank.A[il][sl]) return true;
    return ds4_gpu_bwd_lora_tensor(lt->gA[il][sl], lt->gB[il][sl], gx, gy, x,
                                   lt->bank.A[il][sl], lt->bank.B[il][sl], lt->T, lt->gT,
                                   n_tok, lt->bank.din[il][sl], lt->bank.dout[il][sl], lt->bank.rank[il][sl]) != 0;
}

bool q4_lora_bwd_sh_down(pt_run *r, uint32_t il, ds4_gpu_tensor *g_sh, const ds4_gpu_tensor *g_sh_o,
                         ds4_gpu_tensor *sh_h, const ds4_gpu_tensor *sh_g, const ds4_gpu_tensor *sh_u,
                         uint32_t n, uint32_t SFF, int use_cache) {
    if (!r->q4l || !r->q4l->bank.A[il][Q4L_SH_DOWN]) return true;
    if (use_cache && !ds4_gpu_v41_swiglu_tensor(sh_h, sh_g, sh_u, n, SFF, 0.0f)) return false;
    return q4_lora_bwd_slot(r, il, Q4L_SH_DOWN, g_sh, g_sh_o, sh_h, n);
}

bool q4_lora_bwd_sh_gu(pt_run *r, uint32_t il, ds4_gpu_tensor *g_xn,
                       const ds4_gpu_tensor *g_sg, const ds4_gpu_tensor *g_su, const ds4_gpu_tensor *xn, uint32_t n) {
    if (!r->q4l) return true;
    return q4_lora_bwd_slot(r, il, Q4L_SH_GATE, g_xn, g_sg, xn, n) &&
           q4_lora_bwd_slot(r, il, Q4L_SH_UP, g_xn, g_su, xn, n);
}

bool q4_lora_bwd_attn_in(pt_run *r, uint32_t il, int is_full, ds4_gpu_tensor *g_xn,
                         const ds4_gpu_tensor *g0, const ds4_gpu_tensor *g1, const ds4_gpu_tensor *g2,
                         const ds4_gpu_tensor *attn_xn, uint32_t n) {
    if (!r->q4l) return true;
    bool ok = q4_lora_bwd_slot(r, il, Q4L_ATTN_IN0, g_xn, g0, attn_xn, n) &&
              q4_lora_bwd_slot(r, il, Q4L_ATTN_IN1, g_xn, g1, attn_xn, n);
    if (ok && is_full && g2) ok = q4_lora_bwd_slot(r, il, Q4L_ATTN_IN2, g_xn, g2, attn_xn, n);
    return ok;
}

bool q4_lora_zero_grad(const pt_cfg *c, pt_run *r) {
    ds4_q4_lora_train *lt = r->q4l;
    if (!lt) return true;
    for (uint32_t il = c->layer_lo; il <= c->layer_hi; il++) {
        for (int s = 0; s < Q4L_NSLOTS; s++) {
            if (!lt->gA[il][s]) continue;
            const uint64_t na = (uint64_t)lt->bank.rank[il][s] * lt->bank.dout[il][s];
            const uint64_t nb = (uint64_t)lt->bank.rank[il][s] * lt->bank.din[il][s];
            if (!ds4_gpu_tensor_fill_f32(lt->gA[il][s], 0.f, na) ||
                !ds4_gpu_tensor_fill_f32(lt->gB[il][s], 0.f, nb))
                return false;
        }
    }
    return true;
}

bool q4_lora_sumsq(const pt_cfg *c, const pt_run *r, double *ss_io) {
    const ds4_q4_lora_train *lt = r->q4l;
    if (!lt) return true;
    for (uint32_t il = c->layer_lo; il <= c->layer_hi; il++) {
        for (int s = 0; s < Q4L_NSLOTS; s++) {
            if (!lt->gA[il][s]) continue;
            double a = 0.0, b = 0.0;
            const uint64_t na = (uint64_t)lt->bank.rank[il][s] * lt->bank.dout[il][s];
            const uint64_t nb = (uint64_t)lt->bank.rank[il][s] * lt->bank.din[il][s];
            if (!ds4_gpu_bwd_sumsq_tensor(lt->gA[il][s], na, &a) ||
                !ds4_gpu_bwd_sumsq_tensor(lt->gB[il][s], nb, &b))
                return false;
            *ss_io += a + b;
        }
    }
    return true;
}

bool q4_lora_adam(const pt_cfg *c, pt_run *r, float lra, float lrb, float gs, uint32_t step) {
    ds4_q4_lora_train *lt = r->q4l;
    if (!lt) return true;
    const float la = c->lora_lr > 0.f ? pt_lr_at(c, r, step, c->lora_lr) : lra;
    const float lb = c->lora_lr > 0.f ? pt_lr_at(c, r, step, c->lora_lr) : lrb;
    for (uint32_t il = c->layer_lo; il <= c->layer_hi; il++) {
        for (int s = 0; s < Q4L_NSLOTS; s++) {
            if (!lt->bank.A[il][s]) continue;
            const uint64_t na = (uint64_t)lt->bank.rank[il][s] * lt->bank.dout[il][s];
            const uint64_t nb = (uint64_t)lt->bank.rank[il][s] * lt->bank.din[il][s];
            if (!ds4_gpu_bwd_adam_tensor(lt->bank.A[il][s], lt->gA[il][s], lt->mA[il][s], lt->vA[il][s], na, la, 0.9f, 0.999f, 1e-8f, gs, step) ||
                !ds4_gpu_bwd_adam_tensor(lt->bank.B[il][s], lt->gB[il][s], lt->mB[il][s], lt->vB[il][s], nb, lb, 0.9f, 0.999f, 1e-8f, gs, step))
                return false;
        }
    }
    return true;
}

static bool q4l_fd_one(ds4_engine *e, const pt_cfg *c, pt_run *r, const pt_sample *s,
                       uint32_t il, const char *name, char mat, ds4_gpu_tensor *W,
                       ds4_gpu_tensor *G, uint64_t nel, double norm, double l0) {
    double ss = 0.0;
    if (!ds4_gpu_bwd_sumsq_tensor(G, nel, &ss)) return false;
    const double gn = sqrt(ss);
    if (gn <= 0.0) return true;
    bool ok = true;
    ds4_gpu_tensor *D = v41_alloc(nel * 4u, &ok);
    if (ok) ok = ds4_gpu_tensor_fill_f32(D, 0.f, nel) && ds4_gpu_bwd_axpy_tensor(D, G, (float)(1.0 / gn), nel);
    const float eps[3] = { 1e-2f, 1e-1f, 3e-1f };
    r->save.replay = r->lb.ready ? 1 : 0;
    for (int q = 0; ok && q < 3; q++) {
        double lp = 0.0, lm = 0.0; uint32_t nt2 = 0u;
        ok = ds4_gpu_bwd_axpy_tensor(W, D, eps[q], nel) && pt_step_sample(e, c, r, s, 0, &lp, &nt2) &&
             ds4_gpu_bwd_axpy_tensor(W, D, -2.f * eps[q], nel) && pt_step_sample(e, c, r, s, 0, &lm, &nt2) &&
             ds4_gpu_bwd_axpy_tensor(W, D, eps[q], nel);
        const double fd = (lp - lm) * norm / (2.0 * eps[q]);
        fprintf(stderr, "ds4: [q4lora 梯度检查] L%02u %-8s.%c ε=%.0e: FD %.6g / bwd %.6g = %.4f (L0 %.5f)\n",
                il, name, mat, (double)eps[q], fd, gn, fd / gn, l0 * norm);
    }
    r->save.replay = 0;
    if (D) ds4_gpu_tensor_free(D);
    return ok;
}

bool q4_lora_gradcheck(ds4_engine *e, const pt_cfg *c, pt_run *r, const pt_sample *s, uint32_t il) {
    ds4_q4_lora_train *lt = r->q4l;
    if (!lt) return true;
    const double norm = pt_loss_scale(c, r, s->m - pt_loss_offset(r, s, NULL));
    const int is_full = (((int)il + 1) % g_ds4_qwen4.full_interval == 0);
    bool ok = q4_lora_zero_grad(c, r);
    for (uint32_t k = c->layer_lo; ok && k <= c->layer_hi; k++)
        ok = ds4_gpu_tensor_fill_f32(r->gA[k], 0.f, (uint64_t)r->K * DS4_N_EMBD) &&
             ds4_gpu_tensor_fill_f32(r->gB[k], 0.f, (uint64_t)r->K * DS4_N_EMBD);
    double l0 = 0.0; uint32_t nt = 0u;
    if (ok) ok = pt_step_sample(e, c, r, s, 1, &l0, &nt);
    for (int sl = 0; ok && sl < Q4L_NSLOTS; sl++) {
        if (!lt->bank.A[il][sl]) continue;
        const uint64_t na = (uint64_t)lt->bank.rank[il][sl] * lt->bank.dout[il][sl];
        const uint64_t nb = (uint64_t)lt->bank.rank[il][sl] * lt->bank.din[il][sl];
        const char *nm = q4l_slot_name(is_full, sl);
        ok = q4l_fd_one(e, c, r, s, il, nm, 'A', lt->bank.A[il][sl], lt->gA[il][sl], na, norm, l0) &&
             q4l_fd_one(e, c, r, s, il, nm, 'B', lt->bank.B[il][sl], lt->gB[il][sl], nb, norm, l0);
    }
    if (ok) ok = q4_lora_zero_grad(c, r);
    for (uint32_t k = c->layer_lo; ok && k <= c->layer_hi; k++)
        ok = ds4_gpu_tensor_fill_f32(r->gA[k], 0.f, (uint64_t)r->K * DS4_N_EMBD) &&
             ds4_gpu_tensor_fill_f32(r->gB[k], 0.f, (uint64_t)r->K * DS4_N_EMBD);
    return ok;
}
#endif /* !DS4_NO_GPU */
typedef int ds4_core_qwen4_lora_nonempty_tu;
