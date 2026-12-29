/* core_restoreb_gr.c — Qwen4 统一反修 A+B: 40 层逐专家 W_down 行增益 gr 端到端联合训练、FP4x32 落盘与梯度检查。 */
#include "core_restoreb.h"
#include "young_quantfmt.h"
#include "young_float.h"
#include "young_gr_fnv.h"
#include <math.h>
#include <sys/stat.h>
#ifndef DS4_NO_GPU

static bool rb_read_gr_file(const char *dir, uint32_t il, float *dst, size_t nel) {
    if (!dir || !dir[0]) return false;
    char p[4200]; snprintf(p, sizeof p, "%s/gr_L%02u.bin", dir, il);
    FILE *f = fopen(p, "rb");
    if (!f) return false;
    int32_t hd[3] = {0};
    bool ok = fread(hd, 4, 3, f) == 3 && hd[0] == (int32_t)DS4_N_EXPERT && hd[1] == (int32_t)DS4_N_EMBD;
    if (ok && hd[2] == (int32_t)DS4_GGT_FP4X32 && (nel % 32u) == 0u) {
        const size_t nb = nel / 32u, nby = nb * 17u;
        uint8_t *pk = xmalloc(nby);
        ok = fread(pk, 1, nby, f) == nby;
        if (ok) { ds4_deq_fp4x32(pk, nb, dst); for (size_t t = 0; t < nel; t++) dst[t] += 1.0f; }
        free(pk);
    } else if (ok && hd[2] == 2) {
        uint16_t *raw = xmalloc(nel * 2u);
        ok = fread(raw, 2, nel, f) == nel;
        if (ok) for (size_t t = 0; t < nel; t++) dst[t] = ds4_f16_to_f32(raw[t]);
        free(raw);
    } else if (ok && hd[2] == 1) {
        ok = fread(dst, 4, nel, f) == nel;
    } else {
        ok = false;
    }
    fclose(f);
    return ok;
}

bool rb_gr_alloc(rb_gr *gr, const pt_cfg *c, const char *base_dir, float lr, float wd, float lo, float hi) {
    memset(gr, 0, sizeof *gr);
    if (DS4_MODEL_VARIANT != DS4_VARIANT_QWEN4) {
        fprintf(stderr, "ds4: [restore-b] rb_gr=1 仅支持 Qwen4 底座\n");
        return false;
    }
    const size_t nel = (size_t)DS4_N_EXPERT * DS4_N_EMBD;
    const uint64_t bytes = (uint64_t)nel * 4u;
    float *h = xmalloc(bytes);
    gr->on = 1; gr->lr = lr > 0.f ? lr : 3e-3f; gr->wd = wd >= 0.f ? wd : 1e-2f;
    gr->lo = lo > 0.f ? lo : 0.5f; gr->hi = hi > gr->lo ? hi : 1.6f;
    gr->layer_lo = c->layer_lo; gr->layer_hi = c->layer_hi;
    bool ok = true;
    uint32_t ninit = 0;
    for (uint32_t il = c->layer_lo; ok && il <= c->layer_hi; il++) {
        gr->p[il]  = ds4_gpu_tensor_alloc(bytes);
        gr->p0[il] = ds4_gpu_tensor_alloc(bytes);
        gr->g[il]  = ds4_gpu_tensor_alloc(bytes);
        gr->m[il]  = ds4_gpu_tensor_alloc(bytes);
        gr->v[il]  = ds4_gpu_tensor_alloc(bytes);
        if (!gr->p[il] || !gr->p0[il] || !gr->g[il] || !gr->m[il] || !gr->v[il]) { ok = false; break; }
        if (rb_read_gr_file(base_dir, il, h, nel)) {
            ninit++;
            for (size_t t = 0; t < nel; t++) {
                if (h[t] < gr->lo) h[t] = gr->lo;
                if (h[t] > gr->hi) h[t] = gr->hi;
            }
        } else {
            for (size_t t = 0; t < nel; t++) h[t] = 1.0f;
        }
        ok = ds4_gpu_tensor_write(gr->p[il], 0, h, bytes) &&
             ds4_gpu_tensor_write(gr->p0[il], 0, h, bytes) &&
             ds4_gpu_tensor_fill_f32(gr->g[il], 0.f, nel) &&
             ds4_gpu_tensor_fill_f32(gr->m[il], 0.f, nel) &&
             ds4_gpu_tensor_fill_f32(gr->v[il], 0.f, nel) &&
             ds4_gpu_v41_update_gr_tensor(il, gr->p[il], DS4_N_EXPERT, DS4_N_EMBD) &&
             ds4_gpu_qwen4_bwd_gr_bind(il, gr->g[il]);
    }
    free(h);
    if (!ok) { rb_gr_free(gr); fprintf(stderr, "ds4: [restore-b] 分配/初始化 gr 端到端训练缓冲失败\n"); return false; }
    fprintf(stderr, "ds4: [restore-b] 统一 A+B 联合训练 gr: L%u..L%u(%u 层来自起点, lr %.2g, wd %.2g, clamp [%.2f,%.2f])\n",
            c->layer_lo, c->layer_hi, ninit, (double)gr->lr, (double)gr->wd, (double)gr->lo, (double)gr->hi);
    return true;
}

bool rb_gr_zero(rb_gr *gr, const pt_cfg *c) {
    if (!gr || !gr->on) return true;
    const uint64_t nel = (uint64_t)DS4_N_EXPERT * DS4_N_EMBD;
    for (uint32_t il = c->layer_lo; il <= c->layer_hi; il++)
        if (gr->g[il] && !ds4_gpu_tensor_fill_f32(gr->g[il], 0.f, nel)) return false;
    return true;
}

static float rb_gr_lr_mult(const pt_cfg *c, const pt_run *r, uint32_t step) {
    if (c->warmup > 0u && step <= c->warmup) return (float)step / (float)c->warmup;
    if (c->lr_min > 0.f && c->lr > 0.f && r->total_steps > c->warmup) {
        double t = (double)(step - c->warmup) / (double)(r->total_steps - c->warmup);
        if (t > 1.0) t = 1.0;
        const double rmin = (double)c->lr_min / (double)c->lr;
        return (float)(rmin + 0.5 * (1.0 - rmin) * (1.0 + cos(3.14159265358979323846 * t)));
    }
    return 1.0f;
}

bool rb_gr_step(rb_gr *gr, const pt_cfg *c, const pt_run *r, uint32_t step, double *gn, double *rms_d) {
    if (!gr || !gr->on) return true;
    const uint64_t nel = (uint64_t)DS4_N_EXPERT * DS4_N_EMBD;
    double sum2 = 0.0;
    for (uint32_t il = c->layer_lo; il <= c->layer_hi; il++) {
        double sq = 0.0;
        if (!ds4_gpu_bwd_sumsq_tensor(gr->g[il], nel, &sq)) return false;
        sum2 += sq;
    }
    const double nrm = sqrt(sum2);
    const float gs = (c->clip > 0.f && nrm > (double)c->clip) ? (float)((double)c->clip / nrm) : 1.0f;
    const float lr = gr->lr * rb_gr_lr_mult(c, r, step);
    const float wd_step = gr->wd * lr;
    for (uint32_t il = c->layer_lo; il <= c->layer_hi; il++) {
        if (!ds4_gpu_bwd_adam_tensor(gr->p[il], gr->g[il], gr->m[il], gr->v[il], nel, lr, 0.9f, 0.999f, 1e-8f, gs, step) ||
            !ds4_gpu_bwd_clamp_pull_tensor(gr->p[il], gr->p0[il], nel, wd_step, gr->lo, gr->hi) ||
            !ds4_gpu_v41_update_gr_tensor(il, gr->p[il], DS4_N_EXPERT, DS4_N_EMBD))
            return false;
    }
    if (gn) *gn = nrm;
    if (rms_d) *rms_d = 0.0;
    return true;
}

static bool rb_copy_file(const char *src, const char *dst) {
    FILE *fi = fopen(src, "rb");
    if (!fi) return false;
    FILE *fo = fopen(dst, "wb");
    if (!fo) { fclose(fi); return false; }
    unsigned char buf[65536]; size_t n; bool ok = true;
    while ((n = fread(buf, 1, sizeof buf, fi)) > 0)
        if (fwrite(buf, 1, n, fo) != n) { ok = false; break; }
    if (fclose(fo) != 0) ok = false;
    fclose(fi);
    return ok;
}

bool rb_gr_save(const rb_gr *gr, const pt_cfg *c, const char *dir, const char *src_rb_dir) {
    if (!gr || !gr->on) return true;
    mkdir(dir, 0755);
    const size_t nel = (size_t)DS4_N_EXPERT * DS4_N_EMBD;
    if ((nel % 32u) != 0u) return false;
    const size_t nb = nel / 32u, nby = nb * 17u;
    float *h = xmalloc(nel * 4u), *chk = xmalloc(nel * 4u);
    uint8_t *pk = xmalloc(nby);
    bool ok = true;
    double mean_dev = 0.0; uint32_t nl = 0;
    for (uint32_t il = c->layer_lo; ok && il <= c->layer_hi; il++) {
        ok = ds4_gpu_tensor_read(gr->p[il], 0, h, (uint64_t)nel * 4u);
        if (!ok) break;
        for (size_t t = 0; t < nel; t++) { h[t] -= 1.0f; mean_dev += fabs((double)h[t]); }
        ds4_quant_fp4x32(h, nb, pk);
        ds4_deq_fp4x32(pk, nb, chk);
        char p[4200]; snprintf(p, sizeof p, "%s/gr_L%02u.bin", dir, il);
        FILE *f = fopen(p, "wb");
        const int32_t hd[3] = { (int32_t)DS4_N_EXPERT, (int32_t)DS4_N_EMBD, (int32_t)DS4_GGT_FP4X32 };
        ok = f && fwrite(hd, 4, 3, f) == 3 && fwrite(pk, 1, nby, f) == nby;
        if (f && fclose(f) != 0) ok = false;
        nl++;
    }
    free(h); free(chk); free(pk);
    uint32_t nrb = 0;
    if (ok && src_rb_dir && src_rb_dir[0]) {
        for (uint32_t il = 0; il < DS4_N_LAYER; il++) {
            char sp[4200], dp[4200];
            snprintf(sp, sizeof sp, "%s/rb_L%02u.bin", src_rb_dir, il);
            struct stat st;
            if (stat(sp, &st) != 0) continue;
            snprintf(dp, sizeof dp, "%s/rb_L%02u.bin", dir, il);
            if (!rb_copy_file(sp, dp)) { ok = false; break; }
            nrb++;
        }
    }
    if (ok) {
        unsigned cnt = 0;
        const uint64_t fnv = ds4_gr_dir_fnv(dir, DS4_N_LAYER, &cnt);
        char fp[4200]; snprintf(fp, sizeof fp, "%s/base.fnv", dir);
        FILE *f = fopen(fp, "w");
        ok = f && fprintf(f, "%016llx %u\n", (unsigned long long)fnv, cnt) > 0;
        if (f && fclose(f) != 0) ok = false;
        if (ok) fprintf(stderr, "ds4: [restore-b] 落盘统一 A 面: %u 层 gr(fp4x32, |s-1|均 %.4f) + %u 层 rb, base.fnv=%016llx/%u → %s\n",
                        nl, nl ? mean_dev / ((double)nl * (double)nel) : 0.0, nrb, (unsigned long long)fnv, cnt, dir);
    }
    return ok;
}

bool rb_save_amp_fp4(const pt_cfg *c, pt_run *r, const char *dir, bool skip_fnv) {
    mkdir(dir, 0755);
    const uint32_t E = DS4_N_EMBD, K = r->K, k3 = K - r->k2;
    const uint64_t o2 = (uint64_t)r->k2 * E, n3 = (uint64_t)k3 * E;
    if (n3 == 0u || (n3 % 32u) != 0u) return pt_save_amp(c, r, dir);
    const uint64_t nb = n3 / 32u, nby = nb * 17u;
    float *buf = xmalloc((size_t)n3 * 4u);
    uint8_t *pk = xmalloc((size_t)nby);
    bool ok = true;
    for (uint32_t il = c->layer_lo; il <= c->layer_hi && ok; il++) {
        char p[1200]; snprintf(p, sizeof p, "%s/amp_L%02u.bin", dir, il);
        FILE *f = fopen(p, "wb");
        if (!f) { ok = false; break; }
        const int32_t hd[3] = { (int32_t)E, (int32_t)k3, (int32_t)DS4_GGT_FP4X32 };
        ok = fwrite(hd, 4, 3, f) == 3 &&
             ds4_gpu_tensor_read(r->st.ampA[il], o2 * 4u, buf, n3 * 4u);
        if (ok) { ds4_quant_fp4x32(buf, nb, pk); ok = fwrite(pk, 1, (size_t)nby, f) == (size_t)nby; }
        if (ok) ok = ds4_gpu_tensor_read(r->st.ampB[il], o2 * 4u, buf, n3 * 4u);
        if (ok) { ds4_quant_fp4x32(buf, nb, pk); ok = fwrite(pk, 1, (size_t)nby, f) == (size_t)nby; }
        if (fclose(f) != 0) ok = false;
    }
    free(buf); free(pk);
    if (ok && !skip_fnv) {
        unsigned n = 0;
        const uint64_t h = (g_ds4_v41_amp_dir && g_ds4_v41_amp_dir[0]) ? ds4_gr_dir_fnv(g_ds4_v41_amp_dir, DS4_N_LAYER, &n) : DS4_GR_FNV_SEED;
        char p[1200]; snprintf(p, sizeof p, "%s/base.fnv", dir);
        FILE *f = fopen(p, "w");
        ok = f && fprintf(f, "%016llx %u\n", (unsigned long long)h, n) > 0;
        if (f && fclose(f) != 0) ok = false;
    }
    return ok;
}

void rb_gr_free(rb_gr *gr) {
    if (!gr) return;
    (void)ds4_gpu_qwen4_bwd_gr_bind(UINT32_MAX, NULL);
    for (uint32_t il = 0; il < DS4_MAX_LAYER; il++) {
        if (gr->on && gr->p0[il]) (void)ds4_gpu_v41_update_gr_tensor(il, gr->p0[il], DS4_N_EXPERT, DS4_N_EMBD);
        if (gr->p[il])  ds4_gpu_tensor_free(gr->p[il]);
        if (gr->p0[il]) ds4_gpu_tensor_free(gr->p0[il]);
        if (gr->g[il])  ds4_gpu_tensor_free(gr->g[il]);
        if (gr->m[il])  ds4_gpu_tensor_free(gr->m[il]);
        if (gr->v[il])  ds4_gpu_tensor_free(gr->v[il]);
        gr->p[il] = gr->p0[il] = gr->g[il] = gr->m[il] = gr->v[il] = NULL;
    }
    gr->on = 0;
}

static bool rb_gc_one(const char *tag, uint32_t il, ds4_gpu_tensor *P, ds4_gpu_tensor *G, uint64_t nel,
                      bool sync_gr, double norm, pt_run *r, rb_eval_fn fn, void *ctx) {
    double ss = 0.0;
    if (!ds4_gpu_bwd_sumsq_tensor(G, nel, &ss)) return false;
    const double gn = sqrt(ss);
    if (gn <= 1e-12) { fprintf(stderr, "ds4: [restore-b 梯度检查] %s L%u |g|=%g, 跳过\n", tag, il, gn); return true; }
    bool ok = true;
    ds4_gpu_tensor *D = v41_alloc(nel * 4u, &ok);
    if (ok) ok = ds4_gpu_tensor_fill_f32(D, 0.f, nel) && ds4_gpu_bwd_axpy_tensor(D, G, (float)(1.0 / gn), nel);
    const float eps[3] = { 1e-2f, 5e-2f, 2e-1f };
    r->save.replay = 1;
    for (int q = 0; ok && q < 3; q++) {
        double lp = 0.0, lm = 0.0; uint32_t nt = 0;
        ok = ds4_gpu_bwd_axpy_tensor(P, D, eps[q], nel) &&
             (!sync_gr || ds4_gpu_v41_update_gr_tensor(il, P, DS4_N_EXPERT, DS4_N_EMBD)) &&
             fn(ctx, 0, &lp, &nt) &&
             ds4_gpu_bwd_axpy_tensor(P, D, -2.f * eps[q], nel) &&
             (!sync_gr || ds4_gpu_v41_update_gr_tensor(il, P, DS4_N_EXPERT, DS4_N_EMBD)) &&
             fn(ctx, 0, &lm, &nt) &&
             ds4_gpu_bwd_axpy_tensor(P, D, eps[q], nel) &&
             (!sync_gr || ds4_gpu_v41_update_gr_tensor(il, P, DS4_N_EXPERT, DS4_N_EMBD));
        const double fd = (lp - lm) * norm / (2.0 * eps[q]);
        fprintf(stderr, "ds4: [restore-b 梯度检查] %s L%02u ε=%.0e: fd=%.6g / bwd=%.6g = %.4f\n",
                tag, il, (double)eps[q], fd, gn, fd / gn);
    }
    r->save.replay = 0;
    if (D) ds4_gpu_tensor_free(D);
    return ok;
}

bool rb_gradcheck_run(const pt_cfg *c, pt_run *r, rb_gr *gr, rb_eval_fn fn, void *ctx) {
    const uint64_t nel_a = (uint64_t)r->K * DS4_N_EMBD, nel_g = (uint64_t)DS4_N_EXPERT * DS4_N_EMBD;
    double l0 = 0.0; uint32_t nt = 0;
    for (uint32_t il = c->layer_lo; il <= c->layer_hi; il++)
        if (!ds4_gpu_tensor_fill_f32(r->gA[il], 0.f, nel_a) || !ds4_gpu_tensor_fill_f32(r->gB[il], 0.f, nel_a)) return false;
    if (gr && gr->on && !rb_gr_zero(gr, c)) return false;
    if (!fn(ctx, 1, &l0, &nt) || nt == 0u) return false;
    const double norm = 1.0 / ((double)nt * (double)c->batch);
    const uint32_t ls[3] = { c->layer_lo, (c->layer_lo + c->layer_hi) / 2u, c->layer_hi };
    bool ok = true;
    for (int i = 0; ok && i < 3; i++) {
        const uint32_t il = ls[i];
        ok = rb_gc_one("ampA", il, r->st.ampA[il], r->gA[il], nel_a, false, norm, r, fn, ctx);
        if (ok && gr && gr->on)
            ok = rb_gc_one("gr  ", il, gr->p[il], gr->g[il], nel_g, true, norm, r, fn, ctx);
    }
    for (uint32_t il = c->layer_lo; ok && il <= c->layer_hi; il++)
        ok = ds4_gpu_tensor_fill_f32(r->gA[il], 0.f, nel_a) && ds4_gpu_tensor_fill_f32(r->gB[il], 0.f, nel_a);
    if (ok && gr && gr->on) ok = rb_gr_zero(gr, c);
    return ok;
}

bool rb_apply_mask(const pt_data *d, const uint32_t *ord, uint32_t n, float **gw, const char *path, FILE *lf) {
    FILE *f = fopen(path, "r");
    if (!f) { fprintf(stderr, "ds4: ★[restore-b] 读不了掩码 %s★\n", path); return false; }
    uint32_t cap = 0, nr = 0, (*rg)[2] = NULL, a, z;
    while (fscanf(f, "%u %u", &a, &z) == 2) {
        if (z <= a) continue;
        if (nr == cap) { cap = cap ? cap * 2u : 64u; rg = realloc(rg, (size_t)cap * sizeof *rg); }
        rg[nr][0] = a; rg[nr][1] = z; nr++;
    }
    fclose(f);
    if (!nr) { fprintf(stderr, "ds4: ★[restore-b] 掩码 %s 一个区间都没有★\n", path); free(rg); return false; }
    uint64_t on = 0, tot = 0;
    for (uint32_t i = 0; i < n; i++) {
        const pt_sample *s = &d->s[ord[i]];
        float *g = gw[ord[i]];
        if (!g) continue;
        for (uint32_t j = 0; j < s->m; j++) {
            const uint32_t p = s->sa0 + j;
            bool in = false;
            for (uint32_t k = 0; k < nr && !in; k++) in = p >= rg[k][0] && p < rg[k][1];
            g[j] = in ? 1.f : 0.f; on += in; tot++;
        }
    }
    free(rg);
    fprintf(stderr, "ds4: [restore-b] 位置掩码 %s: %u 个区间, 答案位 %llu 里练 %llu 位(%.1f%%), 其余权重 0\n", path, nr, (unsigned long long)tot, (unsigned long long)on, tot ? 100.0 * on / tot : 0.0);
    if (lf) { fprintf(lf, "mask ranges %u on %llu tot %llu\n", nr, (unsigned long long)on, (unsigned long long)tot); fflush(lf); }
    return on > 0;
}
#endif /* !DS4_NO_GPU */
typedef int ds4_core_restoreb_gr_nonempty_tu;
