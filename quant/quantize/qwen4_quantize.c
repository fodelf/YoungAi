/* qwen4_quantize.c — Qwen4-35B-A3B HF BF16 -> 1-bit DQVL v4 VQ experts + q4_K skeleton.
 *
 * Output directory layout: model-layer00..39.safetensors + model-common.safetensors + index.json.
 * Equal-weight (平权) quantized base:
 *   - Routed experts (gate_up_proj [NE,2*FF,E] -> w1,w3; down_proj [NE,E,FF] -> w2):
 *     dim=4, nc=512/1024 per-layer, per-expert F16 codebook + activation calib + EF.
 *   - Skeleton 2D BF16 matrices (embed_tokens, lm_head, attention/GDN/shared/PLE projections): q4_K.
 *     Note: indexer.index_qk_proj [640, 2048] is split into indexer.q_proj [512, 2048] +
 *     indexer.k_proj [128, 2048] and both quantized as q4_K.
 *   - Small control/norm/router/HC/conv/A_log/dt_bias/PLE-aux tensors: BF16/I64 pass-through.
 *   - PLE shards (ngram_embedding.shard_*) and vision (model.visual.*) are skipped (PLE packed separately).
 */
#define _POSIX_C_SOURCE 200809L
#include "young_st41.h"
#include "v41_st_write.h"
#include "v41_vq_rate.h"
#include "v41_calib.h"
#include "v41_ef.h"
#include <errno.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>

typedef int (*v41_vq_ef_fn)(void *ud, int m, float *V, int rows, int cols,
                             const float *C, int nc, int dim, const float *g, int *idx);
extern int v41_vq_expert_from_bf16(const uint16_t *const *w, const int *rows, const int *cols,
                                   int nmat, int dim, int nc, int iters, int stride,
                                   const float *cwx, const float *cwh, int cw_stats_only,
                                   v41_vq_ef_fn ef, void *ef_ud, const v41_vq_opt *opt,
                                   uint8_t **idx_out, uint16_t *cb_out, uint16_t **gain_out, double *stats);
extern int v41_vq_pool_sample_from_bf16(const uint16_t *const *w, const int *rows, const int *cols,
                                        int nmat, int dim, int stride,
                                        float *out_host, long long cap, long long *n_io);
extern int v41_vq_train_codebook(const float *V_host, long long nv, int dim, int nc,
                                 int iters, float lam, int cb_fp8, uint16_t *cb_out);
extern int v41_q4k_requant_host(const uint8_t *w, const uint8_t *s, const char *dtype,
                                int rows, int cols, int sbr, int sbc, uint8_t *blocks_out, double *stats);

typedef struct {
    int dim, nc, iters, stride, l0, l1, common, force, shared_cb, cb_fp8, mtp_vq;
    int mix_1bit, use_ef;
    float alpha;
    const char *calib;
} q4q_cfg;

enum { QJ_PASS, QJ_Q4K, QJ_IQK_SPLIT, QJ_VQ };

typedef struct {
    int kind;
    const v41_st_ent *src;
    const v41_st_ent *egu, *edn;
    int t[8];
    int e, nc;
    int split_rows0, split_rows1;
} q4q_job;

typedef struct { double sse, en, wsse, wen; uint64_t bytes; long long params; } q4q_acc;
static q4q_acc g_vq, g_q4k, g_pass;
static v41_calib *g_cal;
static v41_ef *g_ef;

static int layer_nc(const q4q_cfg *C, int L) {
    if (!C->mix_1bit || L < 0) return C->nc;
    /* Gate-1 实测因果最优 20×1024 + 20×512 (总字节与原版严格等长 12.134 GB, +0 B):
     * 保留入口 L00 + QSA 关键层 (L03, L11, L15, L19, L35, L39) + 最重误差带 L20..L31 全升 1024 + L38 */
    if (L == 0 || L == 3 || L == 11 || L == 15 || L == 19) return 1024;
    if (L >= 20 && L <= 31) return 1024;
    if (L == 35 || L == 38 || L == 39) return 1024;
    return 512;
}

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}
static int bits_of(int nc) { int b = 1; while ((1 << b) < nc) b++; return b; }
static int ends_with(const char *s, const char *suf) {
    size_t a = strlen(s), b = strlen(suf);
    return a >= b && !strcmp(s + a - b, suf);
}
static double cosv(const q4q_acc *a) {
    return a->en > 0 ? sqrt(fmax(0.0, 1.0 - a->sse / a->en)) : 1.0;
}

static int is_q4k_proj(const v41_st_ent *E, int mtp_q4k) {
    if (E->nd != 2 || strcmp(E->dtype, "BF16") != 0 || (E->shape[1] % 256) != 0) return 0;
    const char *n = E->name;
    if (!strncmp(n, "mtp.", 4) && !mtp_q4k) return 0;
    if (ends_with(n, ".in_proj_qkv.weight") || ends_with(n, ".in_proj_z.weight") ||
        ends_with(n, ".out_proj.weight") || ends_with(n, ".self_attn.q_proj.weight") ||
        ends_with(n, ".self_attn.k_proj.weight") || ends_with(n, ".self_attn.v_proj.weight") ||
        ends_with(n, ".self_attn.o_proj.weight") || ends_with(n, ".shared_expert.gate_proj.weight") ||
        ends_with(n, ".shared_expert.up_proj.weight") || ends_with(n, ".shared_expert.down_proj.weight") ||
        ends_with(n, ".ple.key_proj.weight") || ends_with(n, ".ple.value_proj.weight") ||
        !strcmp(n, "model.language_model.embed_tokens.weight") || !strcmp(n, "lm_head.weight") ||
        !strcmp(n, "mtp.fc_embedding.weight") || !strcmp(n, "mtp.fc_hidden.weight"))
        return 1;
    return 0;
}

static int plan_iqk_split(v41_stw *W, q4q_job *J, const v41_st_ent *E, const char *pre, int q4k_on) {
    if (E->nd != 2 || strcmp(E->dtype, "BF16") != 0 || E->shape[0] != 640 || (E->shape[1] % 256) != 0) {
        fprintf(stderr, "★unexpected index_qk_proj shape [%lld,%lld]★\n", (long long)E->shape[0], (long long)E->shape[1]);
        return -1;
    }
    J->kind = q4k_on ? QJ_IQK_SPLIT : QJ_PASS;
    J->src = E;
    if (!q4k_on) {
        J->t[0] = v41_stw_plan(W, E->name, E->dtype, E->nd, E->shape, E->nbytes);
        return 0;
    }
    J->split_rows0 = 512;
    J->split_rows1 = 128;
    const int64_t cols = E->shape[1];
    char nq[256], nk[256];
    snprintf(nq, sizeof nq, "%s.self_attn.indexer.q_proj.weight", pre);
    snprintf(nk, sizeof nk, "%s.self_attn.indexer.k_proj.weight", pre);
    int64_t shq[2] = {J->split_rows0, cols}, shk[2] = {J->split_rows1, cols};
    J->t[0] = v41_stw_plan(W, nq, "Q4_K", 2, shq, (uint64_t)J->split_rows0 * (cols / 256) * 144u);
    J->t[1] = v41_stw_plan(W, nk, "Q4_K", 2, shk, (uint64_t)J->split_rows1 * (cols / 256) * 144u);
    return 0;
}

static int plan_vq_q4(v41_stw *W, q4q_job *J, const v41_st_ent *egu, const v41_st_ent *edn,
                      const char *out_pre, int L, int e, const q4q_cfg *C) {
    if (!egu || !edn || egu->nd != 3 || edn->nd != 3 || strcmp(egu->dtype, "BF16") || strcmp(edn->dtype, "BF16")) {
        fprintf(stderr, "★missing/invalid fused expert tensors for %s e=%d★\n", out_pre, e);
        return -1;
    }
    const int64_t ff2 = egu->shape[1], embd = egu->shape[2];
    if (ff2 % 2 != 0 || edn->shape[1] != embd || edn->shape[2] != ff2 / 2) {
        fprintf(stderr, "★expert shape mismatch %s e=%d★\n", out_pre, e);
        return -1;
    }
    const int nc = layer_nc(C, L);
    const int64_t ff = ff2 / 2;
    const int bits = bits_of(nc);
    static const char *mats[3] = {"w1", "w3", "w2"};
    const int64_t r[3] = {ff, ff, embd}, c[3] = {embd, embd, ff};
    J->kind = QJ_VQ;
    J->egu = egu;
    J->edn = edn;
    J->e = e;
    J->nc = nc;
    char n[256];
    snprintf(n, sizeof n, "%s.ffn.experts.%d.vq.cb", out_pre, e);
    int64_t shc[2] = {nc, C->dim};
    J->t[0] = v41_stw_plan(W, n, "F16", 2, shc, (uint64_t)nc * C->dim * 2u);
    for (int m = 0; m < 3; m++) {
        if (c[m] % C->dim) { fprintf(stderr, "★cols %lld not mult of dim %d★\n", (long long)c[m], C->dim); return -1; }
        int64_t nidx = c[m] / C->dim, brow = (nidx * bits + 7) / 8;
        int64_t shi[2] = {r[m], brow}, shg[1] = {r[m]};
        snprintf(n, sizeof n, "%s.ffn.experts.%d.%s.vq.idx", out_pre, e, mats[m]);
        J->t[1 + m * 2] = v41_stw_plan(W, n, "U8", 2, shi, (uint64_t)r[m] * brow);
        snprintf(n, sizeof n, "%s.ffn.experts.%d.%s.vq.gain", out_pre, e, mats[m]);
        J->t[2 + m * 2] = v41_stw_plan(W, n, "F16", 1, shg, (uint64_t)r[m] * 2u);
    }
    return 0;
}

static void get_exp_ptrs(v41_st *S, const q4q_job *J, const uint16_t *wp[3], int rows[3], int cols[3]) {
    const uint16_t *gu = (const uint16_t *)v41_st_data(S, J->egu);
    const uint16_t *dn = (const uint16_t *)v41_st_data(S, J->edn);
    if (!gu || !dn) exit(1);
    const int64_t ff = J->egu->shape[1] / 2, embd = J->egu->shape[2];
    const size_t gu_stride = (size_t)J->egu->shape[1] * embd;
    const size_t dn_stride = (size_t)embd * ff;
    wp[0] = gu + (size_t)J->e * gu_stride;
    wp[1] = wp[0] + (size_t)ff * embd;
    wp[2] = dn + (size_t)J->e * dn_stride;
    rows[0] = (int)ff;   cols[0] = (int)embd;
    rows[1] = (int)ff;   cols[1] = (int)embd;
    rows[2] = (int)embd; cols[2] = (int)ff;
}

static uint16_t *build_layer_cb(v41_st *S, const q4q_cfg *C, const q4q_job *jobs, int nj, int L, const char *tag, double t0) {
    if (!C->shared_cb || L < 0) return NULL;
    const int nc = layer_nc(C, L);
    long long tot = 0;
    int ne = 0;
    for (int j = 0; j < nj; j++) if (jobs[j].kind == QJ_VQ) {
        const int64_t ff = jobs[j].egu->shape[1] / 2, embd = jobs[j].egu->shape[2];
        tot += (3LL * ff * embd) / C->dim;
        ne++;
    }
    if (!ne) return NULL;
    long long want = (long long)nc * 1000LL;
    if (want > 16777216LL) want = 16777216LL;
    int ps = (int)(tot / want);
    if (ps < 1) ps = 1;
    long long cap = tot / ps + (long long)ne + 64;
    float *pool = (float *)malloc((size_t)cap * C->dim * sizeof(float));
    if (!pool) { fprintf(stderr, "★oom pool★\n"); return NULL; }
    long long n = 0;
    for (int j = 0; j < nj; j++) if (jobs[j].kind == QJ_VQ) {
        const uint16_t *wp[3]; int r[3], c[3];
        get_exp_ptrs(S, &jobs[j], wp, r, c);
        if (v41_vq_pool_sample_from_bf16(wp, r, c, 3, C->dim, ps, pool, cap, &n)) { free(pool); return NULL; }
    }
    uint16_t *cb = (uint16_t *)malloc((size_t)nc * C->dim * sizeof(uint16_t));
    if (!cb || v41_vq_train_codebook(pool, n, C->dim, nc, C->iters, 0.f, C->cb_fp8, cb)) {
        free(pool); free(cb); return NULL;
    }
    free(pool);
    printf("  [共享码本] %s: %d 专家池 %lld 向量(1/%d, %.0f/码字) → nc%d%s, %.1fs\n",
           tag, ne, n, ps, (double)n / nc, nc, C->cb_fp8 ? " E4M3" : "", now_s() - t0);
    fflush(stdout);
    return cb;
}

static int run_job(v41_stw *W, v41_st *S, const q4q_job *J, const q4q_cfg *C,
                   const uint16_t *shcb, q4q_acc *avq, q4q_acc *aq4k) {
    double st[4] = {0, 0, 0, 0};
    if (J->kind == QJ_PASS) {
        const uint8_t *d = v41_st_data(S, J->src);
        if (!d || v41_stw_write(W, J->t[0], d, J->src->nbytes)) return -1;
        g_pass.bytes += J->src->nbytes;
        g_pass.params += (long long)v41_st_numel(J->src);
        return 0;
    }
    if (J->kind == QJ_Q4K || J->kind == QJ_IQK_SPLIT) {
        const uint8_t *w = v41_st_data(S, J->src);
        if (!w) return -1;
        const int cols = (int)J->src->shape[1];
        const int parts = (J->kind == QJ_IQK_SPLIT) ? 2 : 1;
        const int r0 = (J->kind == QJ_IQK_SPLIT) ? J->split_rows0 : (int)J->src->shape[0];
        const int r1 = J->split_rows1;
        for (int p = 0; p < parts; p++) {
            const int rows = (p == 0) ? r0 : r1;
            const uint8_t *wp = w + (p == 0 ? 0 : (size_t)r0 * cols * 2u);
            uint64_t nb = (uint64_t)rows * (cols / 256) * 144u;
            uint8_t *blk = (uint8_t *)malloc(nb);
            if (!blk) return -1;
            if (v41_q4k_requant_host(wp, NULL, "BF16", rows, cols, 1, 1, blk, st)) { free(blk); return -1; }
            if (v41_stw_write(W, J->t[p], blk, nb)) { free(blk); return -1; }
            free(blk);
            aq4k->sse += st[0]; aq4k->en += st[1];
            aq4k->bytes += nb; aq4k->params += (long long)rows * cols;
        }
        return 0;
    }
    const uint16_t *wp[3]; int rows[3], cols[3];
    get_exp_ptrs(S, J, wp, rows, cols);
    const int nc = J->nc, bits = bits_of(nc);
    uint8_t *idx[3]; uint16_t *gain[3];
    for (int m = 0; m < 3; m++) {
        idx[m] = (uint8_t *)malloc((size_t)rows[m] * ((cols[m] / C->dim * bits + 7) / 8));
        gain[m] = (uint16_t *)malloc((size_t)rows[m] * sizeof(uint16_t));
    }
    uint16_t *cb = (uint16_t *)malloc((size_t)nc * C->dim * sizeof(uint16_t));
    const float *cwx = NULL, *cwh = NULL;
    static float cwh_buf[65536];
    if (g_cal) {
        cwx = v41_calib_colw_x(g_cal);
        int nh = v41_calib_colw_h_bf16(g_cal, J->e, wp[0], wp[1], rows[0], cols[0], cwh_buf);
        if (nh < 0) return -1;
        if (nh >= 8) cwh = cwh_buf;
    }
    if (g_ef) v41_ef_set_expert(g_ef, J->e);
    const v41_vq_opt opt = {0.f, shcb, C->cb_fp8, NULL, C->mix_1bit ? 1 : 0};
    if (v41_vq_expert_from_bf16(wp, rows, cols, 3, C->dim, nc, C->iters, C->stride,
                                cwx, cwh, 0, g_ef ? v41_ef_callback : NULL, g_ef, &opt, idx, cb, gain, st)) {
        free(cb);
        for (int m = 0; m < 3; m++) { free(idx[m]); free(gain[m]); }
        return -1;
    }
    if (v41_stw_write(W, J->t[0], cb, (uint64_t)nc * C->dim * 2u)) { free(cb); return -1; }
    for (int m = 0; m < 3; m++) {
        uint64_t nb = (uint64_t)rows[m] * ((cols[m] / C->dim * bits + 7) / 8);
        if (v41_stw_write(W, J->t[1 + m * 2], idx[m], nb) ||
            v41_stw_write(W, J->t[2 + m * 2], gain[m], (uint64_t)rows[m] * 2u)) return -1;
        avq->bytes += nb + (uint64_t)rows[m] * 2u;
        avq->params += (long long)rows[m] * cols[m];
        free(idx[m]); free(gain[m]);
    }
    avq->bytes += (uint64_t)nc * C->dim * 2u;
    avq->sse += st[0]; avq->en += st[1];
    avq->wsse += st[2]; avq->wen += st[3];
    free(cb);
    return 0;
}

static int do_shard(v41_st *S, const q4q_cfg *C, const char *out, int L, int nexp) {
    char path[4200];
    if (L >= 0) snprintf(path, sizeof path, "%s/model-layer%02d.safetensors", out, L);
    else snprintf(path, sizeof path, "%s/model-common.safetensors", out);
    struct stat sb;
    if (!C->force && !stat(path, &sb)) {
        printf("[跳过] %s 已完成 (%.2f GB)\n", path, sb.st_size / 1e9);
        return 0;
    }
    double t0 = now_s();
    v41_stw W;
    if (v41_stw_begin(&W, path)) return -1;
    if (L >= 0 && C->calib) {
        char err[256];
        g_cal = v41_calib_open(C->calib, L, nexp, err, sizeof err);
        if (!g_cal) { fprintf(stderr, "★calib open L%02d: %s★\n", L, err); v41_stw_abort(&W); return -1; }
        if (C->use_ef) {
            static const float betas[4] = {0.01f, 0.1f, 0.5f, 1.0f};
            g_ef = v41_ef_open(g_cal, betas, 4);
            if (!g_ef) { v41_calib_close(g_cal); g_cal = NULL; v41_stw_abort(&W); return -1; }
        }
    }
    q4q_job *jobs = (q4q_job *)calloc((size_t)nexp + 2048, sizeof(q4q_job));
    int nj = 0, nvq_plan = 0;
    char pre[96] = "", out_pre[64] = "";
    int plen = 0;
    if (L >= 0) {
        plen = snprintf(pre, sizeof pre, "model.language_model.layers.%d.", L);
        snprintf(out_pre, sizeof out_pre, "layers.%d", L);
    } else if (C->mtp_vq) {
        snprintf(out_pre, sizeof out_pre, "mtp.0");
    }
    if (L >= 0 || C->mtp_vq) {
        const char *mpre = (L >= 0) ? pre : "mtp.layers.0.";
        char gu_n[192], dn_n[192];
        snprintf(gu_n, sizeof gu_n, "%smlp.experts.gate_up_proj", mpre);
        snprintf(dn_n, sizeof dn_n, "%smlp.experts.down_proj", mpre);
        const v41_st_ent *egu = v41_st_find(S, gu_n), *edn = v41_st_find(S, dn_n);
        if (L >= 0 || (egu && edn)) {
            for (int e = 0; e < nexp; e++) {
                if (plan_vq_q4(&W, &jobs[nj++], egu, edn, out_pre, L, e, C)) { free(jobs); v41_stw_abort(&W); return -1; }
                nvq_plan++;
            }
        }
    }
    for (int i = 0; i < S->ne; i++) {
        const v41_st_ent *E = &S->e[i];
        const char *n = E->name;
        if (!strncmp(n, "model.visual.", 13) || strstr(n, ".ngram_embedding.shard_")) continue;
        if (L >= 0 ? strncmp(n, pre, (size_t)plen) != 0 : !strncmp(n, "model.language_model.layers.", 28)) continue;
        if ((L >= 0 || C->mtp_vq) && (ends_with(n, ".mlp.experts.gate_up_proj") || ends_with(n, ".mlp.experts.down_proj"))) continue;
        if (L >= 0 && ends_with(n, ".self_attn.indexer.index_qk_proj.weight")) {
            char ipre[96]; snprintf(ipre, sizeof ipre, "model.language_model.layers.%d", L);
            if (plan_iqk_split(&W, &jobs[nj++], E, ipre, 1)) { free(jobs); v41_stw_abort(&W); return -1; }
            continue;
        }
        if (L < 0 && !strcmp(n, "mtp.layers.0.self_attn.indexer.index_qk_proj.weight")) {
            if (plan_iqk_split(&W, &jobs[nj++], E, "mtp.layers.0", C->mtp_vq ? 1 : 0)) { free(jobs); v41_stw_abort(&W); return -1; }
            continue;
        }
        if (is_q4k_proj(E, L < 0 ? C->mtp_vq : 0)) {
            q4q_job *J = &jobs[nj++];
            J->kind = QJ_Q4K; J->src = E;
            J->t[0] = v41_stw_plan(&W, E->name, "Q4_K", 2, E->shape,
                                   (uint64_t)E->shape[0] * (E->shape[1] / 256) * 144u);
        } else {
            q4q_job *J = &jobs[nj++];
            J->kind = QJ_PASS; J->src = E;
            J->t[0] = v41_stw_plan(&W, E->name, E->dtype, E->nd, E->shape, E->nbytes);
        }
    }
    const char *meta = C->mix_1bit
        ? "\"format\":\"pt\",\"qwen4_recipe\":\"routed=vq4_mix512_1024_optnc_perexp_f16_lloyd_ls_noef skeleton=q4_K ple=iq4nl128\""
        : "\"format\":\"pt\",\"qwen4_recipe\":\"routed=vq8x4096 sharedcb cbfp8 skeleton=q4_K ple=dse4v2 nocal\"";
    if (v41_stw_write_header(&W, meta)) { free(jobs); v41_stw_abort(&W); return -1; }
    uint16_t *shcb = build_layer_cb(S, C, jobs, nj, L, L >= 0 ? out_pre : "common", t0);
    if (C->shared_cb && L >= 0 && !shcb) { free(jobs); v41_stw_abort(&W); return -1; }
    v41_st_release_idle(S);
    q4q_acc avq = {0}, aq4k = {0};
    int nvq = 0;
    for (int j = 0; j < nj; j++) {
        if (run_job(&W, S, &jobs[j], C, shcb, &avq, &aq4k)) {
            free(shcb); free(jobs); v41_stw_abort(&W);
            if (g_ef) { v41_ef_close(g_ef); g_ef = NULL; }
            if (g_cal) { v41_calib_close(g_cal); g_cal = NULL; }
            return -1;
        }
        if (jobs[j].kind == QJ_VQ && (++nvq % 64 == 0 || nvq == nvq_plan)) {
            printf("  %s 专家 %3d/%d  %5.1fs  VQ cos %.4f\n", out_pre, nvq, nvq_plan, now_s() - t0, cosv(&avq));
            fflush(stdout);
        }
    }
    if (g_ef) {
        char ebuf[256];
        v41_ef_report(g_ef, ebuf, sizeof ebuf);
        printf("  [级2] %s %s\n", out_pre, ebuf);
        v41_ef_close(g_ef); g_ef = NULL;
    }
    if (g_cal) { v41_calib_close(g_cal); g_cal = NULL; }
    free(shcb);
    if (v41_stw_end(&W)) { free(jobs); return -1; }
    free(jobs);
    v41_st_release_idle(S);
    g_vq.sse += avq.sse; g_vq.en += avq.en; g_vq.wsse += avq.wsse; g_vq.wen += avq.wen;
    g_vq.bytes += avq.bytes; g_vq.params += avq.params;
    g_q4k.sse += aq4k.sse; g_q4k.en += aq4k.en; g_q4k.bytes += aq4k.bytes; g_q4k.params += aq4k.params;
    const double wcos = avq.wen > 0 ? sqrt(fmax(0.0, 1.0 - avq.wsse / avq.wen)) : cosv(&avq);
    printf("[分片] %s  %.3f GB  %.1fs  | VQ nc%d %.3fB cos %.4f wcos %.4f %.4f bpw | q4_K %.3fB cos %.4f\n",
           path + strlen(out) + 1, W.total / 1e9, now_s() - t0,
           layer_nc(C, L), avq.params / 1e9, cosv(&avq), wcos,
           avq.params ? avq.bytes * 8.0 / avq.params : 0.0,
           aq4k.params / 1e9, cosv(&aq4k));
    fflush(stdout);
    return 0;
}

static int write_index(const char *out) {
    v41_st O;
    if (v41_st_open(&O, out)) return -1;
    char p[4200];
    snprintf(p, sizeof p, "%s/model.safetensors.index.json", out);
    FILE *f = fopen(p, "w");
    if (!f) { v41_st_close(&O); return -1; }
    uint64_t tot = 0;
    for (int i = 0; i < O.ne; i++) tot += O.e[i].nbytes;
    fprintf(f, "{\"metadata\":{\"total_size\":%llu},\"weight_map\":{", (unsigned long long)tot);
    for (int i = 0; i < O.ne; i++)
        fprintf(f, "%s\"%s\":\"%s\"", i ? "," : "", O.e[i].name, O.sh[O.e[i].shard].file);
    fprintf(f, "}}\n");
    fclose(f);
    printf("[index] %d 张量 / %d 文件 / %.3f GB → %s\n", O.ne, O.nsh, tot / 1e9, p);
    v41_st_close(&O);
    return 0;
}

int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "Usage: %s <hf-dir> <out-dir> [--layers a:b] [--dim N] [--nc N] [--per-exp-cb] [--1bit] [--mtp-vq] [--calib dir] [--calib-alpha F] [--no-ef] [--iters N] [--force]\n", argv[0]);
        return 2;
    }
    q4q_cfg C = {4, 1024, 20, 2, 0, -1, 1, 0, 0, 0, 0, 1, 0, 0.5f, NULL};
    for (int i = 3; i < argc; i++) {
        if (!strcmp(argv[i], "--no-common")) C.common = 0;
        else if (!strcmp(argv[i], "--force")) C.force = 1;
        else if (!strcmp(argv[i], "--per-exp-cb")) { C.shared_cb = 0; C.cb_fp8 = 0; }
        else if (!strcmp(argv[i], "--1bit") || !strcmp(argv[i], "--mix21g")) {
            C.mix_1bit = 1; C.dim = 4; C.nc = 1024; C.shared_cb = 0; C.cb_fp8 = 0;
        }
        else if (!strcmp(argv[i], "--mtp-vq")) { C.mtp_vq = 1; }
        else if (!strcmp(argv[i], "--no-ef")) C.use_ef = 0;
        else if (!strcmp(argv[i], "--dim") && i + 1 < argc) { C.dim = atoi(argv[++i]); C.mix_1bit = 0; }
        else if (!strcmp(argv[i], "--nc") && i + 1 < argc) { C.nc = atoi(argv[++i]); C.mix_1bit = 0; }
        else if (!strcmp(argv[i], "--calib") && i + 1 < argc) C.calib = argv[++i];
        else if (!strcmp(argv[i], "--calib-alpha") && i + 1 < argc) C.alpha = (float)atof(argv[++i]);
        else if (!strcmp(argv[i], "--layers") && i + 1 < argc) {
            if (sscanf(argv[++i], "%d:%d", &C.l0, &C.l1) != 2) return 2;
        } else if (!strcmp(argv[i], "--iters") && i + 1 < argc) C.iters = atoi(argv[++i]);
        else { fprintf(stderr, "unknown arg %s\n", argv[i]); return 2; }
    }
    if (C.calib) v41_calib_set_alpha(C.alpha);
    setvbuf(stdout, NULL, _IOLBF, 0);
    v41_st S;
    double t0 = now_s();
    if (v41_st_open(&S, argv[1])) return 1;
    int nlayers = 0, nexp = 0;
    for (int i = 0; i < S.ne; i++) {
        int L = -1, nch = 0;
        if (sscanf(S.e[i].name, "model.language_model.layers.%d.mlp.experts.gate_up_proj%n",
                   &L, &nch) == 1 && nch > 0 && S.e[i].name[nch] == '\0') {
            if (L + 1 > nlayers) nlayers = L + 1;
            if (L == 0) nexp = (int)S.e[i].shape[0];
        }
    }
    if (nlayers <= 0 || nexp <= 0) { fprintf(stderr, "★no Qwen4 expert layers found★\n"); return 1; }
    if (C.l1 < 0) C.l1 = nlayers;
    printf("[qwen4_quantize] %d tensors, %d layers x %d experts, VQ dim%d nc%d%s %s + q4_K skel%s\n",
           S.ne, nlayers, nexp, C.dim, C.nc, C.mix_1bit ? "(1bit 512/1024)" : "",
           C.shared_cb ? (C.cb_fp8 ? "shared E4M3" : "shared F16") : "per-exp F16",
           C.calib ? (C.use_ef ? " + calib+EF" : " + calib") : "");
    if (mkdir(argv[2], 0775) && errno != EEXIST) { perror(argv[2]); return 1; }
    for (int L = C.l0; L < C.l1; L++) if (do_shard(&S, &C, argv[2], L, nexp)) return 1;
    if (C.common && do_shard(&S, &C, argv[2], -1, nexp)) return 1;
    v41_st_close(&S);
    if (write_index(argv[2])) return 1;
    const double gwcos = g_vq.wen > 0 ? sqrt(fmax(0.0, 1.0 - g_vq.wsse / g_vq.wen)) : cosv(&g_vq);
    printf("[总账] VQ %.3fB -> %.3f GB (%.4f bpw) cos %.4f wcos %.4f | q4_K %.3fB -> %.3f GB cos %.4f | pass %.3f GB | %.1fs\n",
           g_vq.params / 1e9, g_vq.bytes / 1e9, g_vq.params ? g_vq.bytes * 8.0 / g_vq.params : 0.0, cosv(&g_vq), gwcos,
           g_q4k.params / 1e9, g_q4k.bytes / 1e9, cosv(&g_q4k), g_pass.bytes / 1e9, now_s() - t0);
    return 0;
}
