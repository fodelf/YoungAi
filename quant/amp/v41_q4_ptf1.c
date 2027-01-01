/* v41_q4_ptf1.c — Qwen4 FP teacher helpers (--dump-x for Stage A, --make-ptf1 for Stage B). */
#define _POSIX_C_SOURCE 200809L
#include "../../engine/core/core_ptrain.h"
#include "../../engine/core/core_q4rs.h"
#include "young_gpu_bwd.h"
#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#ifndef DS4_NO_GPU

typedef struct {
    int fd[64];
    long got[64];
    int nl, ntok, D, bad;
} dx_ctx;

static int pwrite_all(int fd, const void *buf, size_t n, off_t off) {
    const char *p = (const char *)buf;
    while (n) {
        ssize_t w = pwrite(fd, p, n, off);
        if (w <= 0) return -1;
        p += w; n -= (size_t)w; off += w;
    }
    return 0;
}

static int dx_hook(void *ud, int il, int pos0, int n, int D, int n_used, float clamp, const float *x,
                   const float *y, const int *sel, const float *rw, const float *alpha,
                   const float *ye, const float *ysh) {
    dx_ctx *d = (dx_ctx *)ud;
    (void)n_used; (void)clamp; (void)y; (void)sel; (void)rw; (void)alpha; (void)ye; (void)ysh;
    if (d->bad) return -1;
    if (il < 0 || il >= d->nl) return 0;
    if (D != d->D || pos0 < 0 || pos0 + n > d->ntok) { d->bad = 1; return -1; }
    if (pwrite_all(d->fd[il], x, (size_t)n * D * 4u, (off_t)pos0 * D * 4u)) { d->bad = 1; return -1; }
    d->got[il] += n;
    return 0;
}

int v41_q4_dump_x(ds4_engine *e, const int *ids, int ntok, const char *dump_dir,
                  const char *out_logits, int no_engram) {
    if (!e || !ids || ntok < 2 || !dump_dir || !out_logits) return 1;
    if (mkdir(dump_dir, 0775) && errno != EEXIST) {
        fprintf(stderr, "ds4: cannot mkdir %s\n", dump_dir); return 1;
    }
    dx_ctx d;
    memset(&d, 0, sizeof d);
    d.nl = (int)DS4_N_LAYER; d.ntok = ntok; d.D = (int)DS4_N_EMBD;
    for (int il = 0; il < d.nl; il++) d.fd[il] = -1;
    char p[4200];
    for (int il = 0; il < d.nl; il++) {
        snprintf(p, sizeof p, "%s/x_L%02d.bin", dump_dir, il);
        d.fd[il] = open(p, O_WRONLY | O_CREAT | O_TRUNC, 0644);
        if (d.fd[il] < 0) { fprintf(stderr, "ds4: open failed %s\n", p); return 1; }
    }
    ds4_engine_v41_set_amp_dir(NULL);
    ds4_engine_v41_set_moe_hook(dx_hook, &d);
    ds4_engine_v41_set_moe_hook_layer(-1);
    const int rc = ds4_engine_v41_score_ids(e, ids, ntok, out_logits, no_engram, 0);
    ds4_engine_v41_set_moe_hook(NULL, NULL);
    for (int il = 0; il < d.nl; il++) if (d.fd[il] >= 0) close(d.fd[il]);
    if (rc != 0 || d.bad) return 1;
    for (int il = 0; il < d.nl; il++) {
        if (d.got[il] != ntok) {
            fprintf(stderr, "ds4: dump-x L%02d got %ld/%d rows\n", il, d.got[il], ntok); return 1;
        }
    }
    printf("[dump-x] %d layers x %d rows (D=%d) -> %s, logits -> %s\n", d.nl, ntok, d.D, dump_dir, out_logits);
    return 0;
}

typedef struct { int32_t *ids; uint32_t n; } ptf_seq;

static int parse_seq_line(const char *ln, ptf_seq *out) {
    uint32_t cap = 1024, n = 0;
    int32_t *v = (int32_t *)malloc((size_t)cap * 4u);
    if (!v) return -1;
    const char *p = ln;
    while (*p) {
        while (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n') p++;
        if (!*p) break;
        char *end = NULL;
        long val = strtol(p, &end, 10);
        if (end == p) { free(v); return -1; }
        if (n == cap) { cap *= 2u; v = (int32_t *)realloc(v, (size_t)cap * 4u); if (!v) return -1; }
        v[n++] = (int32_t)val;
        p = end;
    }
    if (n < 2) { free(v); return 1; }
    out->ids = v; out->n = n;
    return 0;
}

typedef struct {
    ds4_gpu_tensor *d_rows;
    uint8_t *h_layers[DS4_MAX_LAYER];
    uint32_t c0, rk, nl;
} rtk_cap_ctx;

static bool rtk_glog_cb(void *ud, uint32_t il, const ds4_gpu_tensor *glog, uint32_t n_tok) {
    rtk_cap_ctx *rc = (rtk_cap_ctx *)ud;
    if (il >= rc->nl || !rc->h_layers[il]) return true;
    const size_t rb = (size_t)rc->rk * 3u;
    return ds4_gpu_qwen4_router_topk_u8f16_tensor(rc->d_rows, glog, n_tok, DS4_N_EXPERT, rc->rk) &&
           ds4_gpu_tensor_read(rc->d_rows, 0, rc->h_layers[il] + (size_t)rc->c0 * rb, (uint64_t)n_tok * rb);
}

int v41_q4_make_ptf1(ds4_engine *e, const char *seqs_path, const char *out_path, uint32_t K,
                     const char *rtk_out_path, uint32_t rtk_k, int no_engram) {
    FILE *fi = fopen(seqs_path, "r");
    if (!fi) { fprintf(stderr, "ds4: cannot open %s\n", seqs_path); return 1; }
    ptf_seq *seqs = NULL; uint32_t ns = 0, cs = 0, max_l = 0;
    char *line = NULL; size_t lcap = 0;
    while (getline(&line, &lcap, fi) > 0) {
        ptf_seq s = {0};
        const int pr = parse_seq_line(line, &s);
        if (pr < 0) { free(line); fclose(fi); return 1; }
        if (pr > 0) continue;
        if (ns == cs) { cs = cs ? cs * 2u : 128u; seqs = (ptf_seq *)realloc(seqs, (size_t)cs * sizeof *seqs); }
        seqs[ns++] = s;
        if (s.n > max_l) max_l = s.n;
    }
    free(line); fclose(fi);
    if (!ns || max_l < 2) { fprintf(stderr, "ds4: no valid sequences in %s\n", seqs_path); return 1; }
    const uint32_t cap = max_l - 1u < 1024u ? (max_l - 1u) : 1024u;
    ds4_v41_state st;
    if (!v41_state_alloc(&st, cap, max_l + 8u, 0)) return 1;
    st.no_engram = no_engram || g_ds4_v41_no_engram;
    st.half_prefill = 1; st.head_last_only = 0;

    const uint32_t M = max_l - 1u, V = DS4_N_VOCAB;
    ds4_gpu_tensor *dtid = ds4_gpu_tensor_alloc((uint64_t)cap * K * 4u);
    ds4_gpu_tensor *dtp  = ds4_gpu_tensor_alloc((uint64_t)cap * K * 4u);
    ds4_gpu_tensor *dtr  = ds4_gpu_tensor_alloc((uint64_t)cap * 4u);
    int32_t *htid = (int32_t *)malloc((size_t)M * K * 4u);
    float   *htp  = (float *)malloc((size_t)M * K * 4u);
    float   *htr  = (float *)malloc((size_t)M * 4u);
    FILE *fo = fopen(out_path, "wb");
    FILE *fr = (rtk_out_path && rtk_out_path[0]) ? fopen(rtk_out_path, "wb") : NULL;
    const bool do_rtk = (rtk_out_path && rtk_out_path[0]);
    const uint32_t RK = rtk_k > 0u && rtk_k <= 32u ? rtk_k : 16u;
    const uint32_t NL = DS4_N_LAYER;
    rtk_cap_ctx rctx;
    memset(&rctx, 0, sizeof rctx);
    rctx.rk = RK; rctx.nl = NL;
    bool ok = dtid && dtp && dtr && htid && htp && htr && fo && (!do_rtk || fr);
    if (ok && do_rtk) {
        rctx.d_rows = ds4_gpu_tensor_alloc((uint64_t)cap * RK * 3u);
        ok = rctx.d_rows != NULL;
        for (uint32_t il = 0; ok && il < NL; il++) {
            rctx.h_layers[il] = (uint8_t *)malloc((size_t)M * RK * 3u);
            if (!rctx.h_layers[il]) ok = false;
        }
        if (ok) {
            const uint32_t rhd[4] = { Q4RS_RTK_MAGIC, NL, RK, ns };
            ok = fwrite(rhd, 4, 4, fr) == 4;
        }
    }
    if (ok) {
        const uint32_t hd[3] = { 0x31465450u, K, ns };
        ok = fwrite(hd, 4, 3, fo) == 3;
    }
    if (ok && do_rtk) q4rs_set_glog_hook(rtk_glog_cb, &rctx);
    uint64_t tot_rows = 0;
    for (uint32_t i = 0; ok && i < ns; i++) {
        const uint32_t L = seqs[i].n, mm = L - 1u;
        pt_state_reset(&st);
        for (uint32_t c0 = 0; ok && c0 < mm; ) {
            const uint32_t nc = (mm - c0 < cap) ? (mm - c0) : cap;
            rctx.c0 = c0;
            ok = v41_forward(e, &st, seqs[i].ids + c0, nc) &&
                 ds4_gpu_bwd_topk_tensor(dtid, dtp, dtr, st.logits, 0, nc, V, K) &&
                 ds4_gpu_tensor_read(dtid, 0, htid + (size_t)c0 * K, (uint64_t)nc * K * 4u) &&
                 ds4_gpu_tensor_read(dtp, 0, htp + (size_t)c0 * K, (uint64_t)nc * K * 4u) &&
                 ds4_gpu_tensor_read(dtr, 0, htr + c0, (uint64_t)nc * 4u);
            c0 += nc;
        }
        if (ok) {
            ok = fwrite(&L, 4, 1, fo) == 1 && fwrite(seqs[i].ids, 4, L, fo) == L &&
                 fwrite(htid, 4, (size_t)mm * K, fo) == (size_t)mm * K &&
                 fwrite(htp, 4, (size_t)mm * K, fo) == (size_t)mm * K &&
                 fwrite(htr, 4, mm, fo) == mm;
            if (ok && do_rtk) {
                const size_t lbytes = (size_t)mm * RK * 3u;
                ok = fwrite(&L, 4, 1, fr) == 1 && fwrite(seqs[i].ids, 4, L, fr) == L;
                for (uint32_t il = 0; ok && il < NL; il++)
                    ok = fwrite(rctx.h_layers[il], 1, lbytes, fr) == lbytes;
            }
            tot_rows += mm;
            if ((i + 1u) % 25u == 0u || i + 1u == ns)
                fprintf(stderr, "ds4: [make-ptf1] %u/%u seqs (%llu rows%s)\n",
                        i + 1u, ns, (unsigned long long)tot_rows, do_rtk ? " +RTK1" : "");
        }
    }
    if (do_rtk) q4rs_set_glog_hook(NULL, NULL);
    if (fo) fclose(fo);
    if (fr) fclose(fr);
    for (uint32_t il = 0; il < NL; il++) free(rctx.h_layers[il]);
    if (rctx.d_rows) ds4_gpu_tensor_free(rctx.d_rows);
    free(htid); free(htp); free(htr);
    if (dtid) ds4_gpu_tensor_free(dtid);
    if (dtp) ds4_gpu_tensor_free(dtp);
    if (dtr) ds4_gpu_tensor_free(dtr);
    v41_state_free(&st);
    for (uint32_t i = 0; i < ns; i++) free(seqs[i].ids);
    free(seqs);
    if (!ok) { fprintf(stderr, "ds4: make-ptf1 failed\n"); return 1; }
    printf("[make-ptf1] %u seqs, %llu rows (K=%u) -> %s%s%s\n",
           ns, (unsigned long long)tot_rows, K, out_path, do_rtk ? " + RTK1 -> " : "", do_rtk ? rtk_out_path : "");
    return 0;
}

#endif
