/* core_q4rs.c — Qwen4 Q4RS v1/v2 single-file sidecar loader, joint end-to-end trainer
 * (non-uniform MoE amp + routed S[NE][K] + per-expert gr[e] + b[e] + 40L explicit router LoRA+bias +
 *  Attn/GDN output LoRA + final exit LoRA+diag + 40L RTK1 Router-KL), compact FP4x32 writer,
 * and full finite-difference gradcheck. */
#include "core_q4rs.h"
#include "core_restoreb.h"
#include "young_quantfmt.h"
#include <fcntl.h>
#include <math.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#ifndef DS4_NO_GPU

static bool q4rs_read_tensor(FILE *f, bool fp4, size_t nel, float *buf, uint8_t *pk) {
    if (fp4) {
        if ((nel % 32u) != 0u) return false;
        const size_t nb = nel / 32u, nby = nb * 17u;
        if (fread(pk, 1, nby, f) != nby) return false;
        ds4_deq_fp4x32(pk, nb, buf);
        return true;
    }
    return fread(buf, 4, nel, f) == nel;
}

static bool q4rs_write_tensor(FILE *f, bool fp4, size_t nel, const float *buf, uint8_t *pk) {
    if (fp4) {
        if ((nel % 32u) != 0u) return false;
        const size_t nb = nel / 32u, nby = nb * 17u;
        ds4_quant_fp4x32(buf, nb, pk);
        return fwrite(pk, 1, nby, f) == nby;
    }
    return fwrite(buf, 4, nel, f) == nel;
}

bool q4rs_is_file(const char *path) {
    if (!path || !path[0]) return false;
    struct stat st;
    if (stat(path, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < (off_t)sizeof(q4rs_hdr))
        return false;
    FILE *f = fopen(path, "rb");
    if (!f) return false;
    q4rs_hdr h;
    const bool ok = fread(&h, sizeof h, 1, f) == 1 && h.magic == Q4RS_MAGIC &&
                    (h.ver == Q4RS_VER || h.ver == Q4RS_VER2);
    fclose(f);
    return ok;
}

bool q4rs_load_file(const char *path, float scale,
                    float *As[DS4_MAX_LAYER], float *Bs[DS4_MAX_LAYER],
                    float *Ss[DS4_MAX_LAYER], int ks[DS4_MAX_LAYER],
                    q4rs_load_info *info) {
    for (uint32_t il = 0; il < DS4_MAX_LAYER; il++) { As[il] = Bs[il] = Ss[il] = NULL; ks[il] = 0; }
    memset(info, 0, sizeof *info);
    info->tyname = "";
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "ds4: [Q4RS] 打不开 %s\n", path); return false; }
    fseek(f, 0, SEEK_END);
    const long fsz = ftell(f);
    fseek(f, 0, SEEK_SET);
    q4rs_hdr h;
    if (fread(&h, sizeof h, 1, f) != 1 || h.magic != Q4RS_MAGIC ||
        (h.ver != Q4RS_VER && h.ver != Q4RS_VER2)) {
        fprintf(stderr, "ds4: [Q4RS] %s 头损坏\n", path);
        fclose(f); return false;
    }
    if (h.n_layer == 0 || h.n_layer > DS4_N_LAYER || h.n_embd != DS4_N_EMBD ||
        h.n_expert != DS4_N_EXPERT || h.attn_in != Q4RS_ATTN_IN) {
        fprintf(stderr, "ds4: [Q4RS] %s 维度不匹配(L=%u E=%u NE=%u Ain=%u; 期望 ≤%u/%u/%u/%u)\n",
                path, h.n_layer, h.n_embd, h.n_expert, h.attn_in,
                (unsigned)DS4_N_LAYER, (unsigned)DS4_N_EMBD, (unsigned)DS4_N_EXPERT, (unsigned)Q4RS_ATTN_IN);
        fclose(f); return false;
    }
    const bool fp4 = (h.flags & Q4RS_FLAG_FP4X32) != 0u;
    const bool v2  = (h.ver >= Q4RS_VER2);
    uint16_t moe_K[DS4_MAX_LAYER] = {0}, attn_K[DS4_MAX_LAYER] = {0}, rt_K[DS4_MAX_LAYER] = {0};
    uint8_t  has_be[DS4_MAX_LAYER] = {0}, has_gr[DS4_MAX_LAYER] = {0}, has_s[DS4_MAX_LAYER] = {0};
    if (fread(moe_K, 2, h.n_layer, f) != h.n_layer ||
        fread(attn_K, 2, h.n_layer, f) != h.n_layer ||
        fread(has_be, 1, h.n_layer, f) != h.n_layer ||
        (v2 && (fread(has_gr, 1, h.n_layer, f) != h.n_layer ||
                fread(has_s,  1, h.n_layer, f) != h.n_layer ||
                fread(rt_K,   2, h.n_layer, f) != h.n_layer))) {
        fprintf(stderr, "ds4: [Q4RS] %s 目录表截断\n", path);
        fclose(f); return false;
    }
    size_t max_nel = (size_t)h.n_expert * h.n_embd;
    for (uint32_t il = 0; il < h.n_layer; il++) {
        const size_t nm = (size_t)moe_K[il] * h.n_embd;
        const size_t na = (size_t)attn_K[il] * h.attn_in;
        const size_t nr = (size_t)rt_K[il] * h.n_embd;
        const size_t ns = (size_t)h.n_expert * moe_K[il];
        if (nm > max_nel) max_nel = nm;
        if (na > max_nel) max_nel = na;
        if (nr > max_nel) max_nel = nr;
        if (ns > max_nel) max_nel = ns;
    }
    if (v2 && (h.flags & Q4RS_FLAG_EXIT_AMP)) {
        const size_t ne = (size_t)h.exit_K * h.n_embd;
        if (ne > max_nel) max_nel = ne;
    }
    uint8_t *pk = fp4 ? xmalloc((max_nel / 32u + 1u) * 17u) : NULL;
    float *tmpA = xmalloc(max_nel * 4u);
    float *tmpB = xmalloc(max_nel * 4u);
    float *tmpC = xmalloc((size_t)(h.n_expert > h.n_embd ? h.n_expert : h.n_embd) * 4u);
    bool ok = true;
    for (uint32_t il = 0; ok && il < h.n_layer; il++) {
        if (moe_K[il] > 0u) {
            if (moe_K[il] > 8192u) { ok = false; break; }
            const size_t nel = (size_t)moe_K[il] * h.n_embd;
            float *a = xmalloc(nel * 4u), *b = xmalloc(nel * 4u);
            if (!q4rs_read_tensor(f, fp4, nel, a, pk) || !q4rs_read_tensor(f, fp4, nel, b, pk)) {
                free(a); free(b); ok = false; break;
            }
            if (scale != 1.0f) for (size_t t = 0; t < nel; t++) a[t] *= scale;
            As[il] = a; Bs[il] = b; ks[il] = (int)moe_K[il];
        }
        if (has_be[il]) {
            const size_t nel = (size_t)h.n_expert * h.n_embd;
            if (!q4rs_read_tensor(f, fp4, nel, tmpA, pk)) { ok = false; break; }
            if (scale != 1.0f) for (size_t t = 0; t < nel; t++) tmpA[t] *= scale;
            if (!ds4_gpu_qwen4_set_be_override(il, tmpA, h.n_expert, h.n_embd)) { ok = false; break; }
            info->n_be++;
        }
        if (attn_K[il] > 0u) {
            if (attn_K[il] > 2048u) { ok = false; break; }
            const size_t nA = (size_t)attn_K[il] * h.n_embd;
            const size_t nB = (size_t)attn_K[il] * h.attn_in;
            if (!q4rs_read_tensor(f, fp4, nA, tmpA, pk) || !q4rs_read_tensor(f, fp4, nB, tmpB, pk)) {
                ok = false; break;
            }
            if (scale != 1.0f) for (size_t t = 0; t < nA; t++) tmpA[t] *= scale;
            if (!ds4_gpu_qwen4_set_attn_amp(il, tmpA, tmpB, h.attn_in, h.n_embd, attn_K[il])) {
                ok = false; break;
            }
            if (!info->n_aa || attn_K[il] < info->aa_kmin) info->aa_kmin = attn_K[il];
            if (attn_K[il] > info->aa_kmax) info->aa_kmax = attn_K[il];
            info->n_aa++;
        }
        if (v2 && has_gr[il]) {
            const size_t nel = (size_t)h.n_expert * h.n_embd;
            if (!q4rs_read_tensor(f, fp4, nel, tmpA, pk)) { ok = false; break; }
            for (size_t t = 0; t < nel; t++) tmpA[t] = 1.0f + scale * tmpA[t];
            if (!ds4_gpu_v41_set_gr_override(il, tmpA, h.n_expert, h.n_embd)) { ok = false; break; }
            info->n_gr++;
        }
        if (v2 && has_s[il] && moe_K[il] > 0u) {
            const size_t nel = (size_t)h.n_expert * moe_K[il];
            float *sbuf = xmalloc(nel * 4u);
            if (!q4rs_read_tensor(f, fp4, nel, sbuf, pk)) { free(sbuf); ok = false; break; }
            if (scale != 1.0f) for (size_t t = 0; t < nel; t++) sbuf[t] *= scale;
            Ss[il] = sbuf;
            info->n_s++;
        }
        if (v2 && rt_K[il] > 0u) {
            if (rt_K[il] > 512u) { ok = false; break; }
            const size_t nA = (size_t)rt_K[il] * h.n_expert;
            const size_t nB = (size_t)rt_K[il] * h.n_embd;
            const size_t nb = (size_t)h.n_expert;
            if (!q4rs_read_tensor(f, fp4, nA, tmpA, pk) ||
                !q4rs_read_tensor(f, fp4, nB, tmpB, pk) ||
                !q4rs_read_tensor(f, fp4, nb, tmpC, pk)) {
                ok = false; break;
            }
            if (scale != 1.0f) {
                for (size_t t = 0; t < nA; t++) tmpA[t] *= scale;
                for (size_t t = 0; t < nb; t++) tmpC[t] *= scale;
            }
            if (!ds4_gpu_qwen4_set_rt_amp(il, tmpA, tmpB, tmpC, h.n_embd, h.n_expert, rt_K[il])) {
                ok = false; break;
            }
            if (!info->n_rt || rt_K[il] < info->rt_kmin) info->rt_kmin = rt_K[il];
            if (rt_K[il] > info->rt_kmax) info->rt_kmax = rt_K[il];
            info->n_rt++;
        }
    }
    if (ok && v2 && (h.flags & Q4RS_FLAG_EXIT_AMP)) {
        if (h.exit_K > 1024u) {
            ok = false;
        } else {
            const size_t ndg = h.n_embd, nAB = (size_t)h.exit_K * h.n_embd;
            ok = q4rs_read_tensor(f, fp4, ndg, tmpC, pk);
            if (ok && h.exit_K > 0u)
                ok = q4rs_read_tensor(f, fp4, nAB, tmpA, pk) && q4rs_read_tensor(f, fp4, nAB, tmpB, pk);
            if (ok && scale != 1.0f) {
                for (size_t t = 0; t < ndg; t++) tmpC[t] *= scale;
                for (size_t t = 0; t < nAB; t++) tmpA[t] *= scale;
            }
            if (ok) ok = ds4_gpu_qwen4_set_exit_amp(tmpC, h.exit_K ? tmpA : NULL, h.exit_K ? tmpB : NULL,
                                                    h.n_embd, h.exit_K) != 0;
            if (ok) { info->has_exit = 1; info->exit_K = h.exit_K; }
        }
    }
    free(pk); free(tmpA); free(tmpB); free(tmpC);
    fclose(f);
    if (!ok) {
        fprintf(stderr, "ds4: [Q4RS] %s 读取或上设备失败\n", path);
        for (uint32_t il = 0; il < DS4_MAX_LAYER; il++) {
            free(As[il]); free(Bs[il]); free(Ss[il]);
            As[il] = Bs[il] = Ss[il] = NULL; ks[il] = 0;
            (void)ds4_gpu_v41_set_gr_override(il, NULL, 0, 0);
        }
        (void)ds4_gpu_qwen4_set_be_override(UINT32_MAX, NULL, 0, 0);
        (void)ds4_gpu_qwen4_set_attn_amp(UINT32_MAX, NULL, NULL, 0, 0, 0);
        (void)ds4_gpu_qwen4_set_rt_amp(UINT32_MAX, NULL, NULL, NULL, 0, 0, 0);
        (void)ds4_gpu_qwen4_set_exit_amp(NULL, NULL, NULL, 0, 0);
        return false;
    }
    info->mb = fsz > 0 ? (double)fsz / 1e6 : 0.0;
    info->tyname = fp4 ? "fp4x32" : "f32";
    return true;
}

/* ==================== Joint Trainer + RTK1 Router-KL ==================== */

static uint64_t q4rs_rng;
static double q4rs_randn(void) {
    double u[2];
    for (int i = 0; i < 2; i++) {
        q4rs_rng ^= q4rs_rng >> 12; q4rs_rng ^= q4rs_rng << 25; q4rs_rng ^= q4rs_rng >> 27;
        u[i] = ((double)((q4rs_rng * 2685821657736338717ull) >> 11) + 0.5) / 9007199254740992.0;
    }
    return sqrt(-2.0 * log(u[0])) * cos(6.283185307179586 * u[1]);
}

static float q4rs_lr_mult(const pt_cfg *c, const pt_run *r, uint32_t step) {
    if (c->warmup > 0u && step <= c->warmup) return (float)step / (float)c->warmup;
    if (c->lr_min > 0.f && c->lr > 0.f && r->total_steps > c->warmup) {
        double t = (double)(step - c->warmup) / (double)(r->total_steps - c->warmup);
        if (t > 1.0) t = 1.0;
        const double rmin = (double)c->lr_min / (double)c->lr;
        return (float)(rmin + 0.5 * (1.0 - rmin) * (1.0 + cos(3.14159265358979323846 * t)));
    }
    return 1.0f;
}

typedef struct { uint64_t *k; uint32_t *v, mask; } q4rs_map;
static void q4rs_map_init(q4rs_map *m, uint32_t n) {
    uint32_t cap = 16; while (cap < 2u * n) cap <<= 1;
    m->k = xmalloc((size_t)cap * 8u); m->v = xmalloc((size_t)cap * 4u);
    memset(m->v, 0xff, (size_t)cap * 4u); m->mask = cap - 1u;
}
static uint32_t *q4rs_map_slot(q4rs_map *m, uint64_t key) {
    uint32_t i = (uint32_t)(key ^ (key >> 29)) & m->mask;
    while (m->v[i] != UINT32_MAX && m->k[i] != key) i = (i + 1u) & m->mask;
    m->k[i] = key;
    return &m->v[i];
}

struct rb_q4rs_rt_step {
    struct rb_q4rs *q4;
    const uint8_t  *rec_layers;
    uint32_t rec_L, rec_row0, r0, m;
    uint32_t layer_lo, layer_hi;
    float scale;
    int eval_loss;
    double loss_sum;
};

struct rb_q4rs {
    int on;
    uint32_t layer_lo, layer_hi;
    float moe_wd;
    /* Per-expert bias b[e] */
    int be_on;
    float be_lr, be_wd, be_clip;
    ds4_gpu_tensor *be_p[DS4_MAX_LAYER], *be_g[DS4_MAX_LAYER], *be_m[DS4_MAX_LAYER], *be_v[DS4_MAX_LAYER];
    /* Per-expert W_down multiplicative row gain gr[e] */
    int gr_on;
    float gr_lr, gr_wd, gr_lo, gr_hi;
    ds4_gpu_tensor *gr_one;
    ds4_gpu_tensor *gr_p[DS4_MAX_LAYER], *gr_g[DS4_MAX_LAYER], *gr_m[DS4_MAX_LAYER], *gr_v[DS4_MAX_LAYER];
    /* Input-dependent routed MoE amp modulation S[NE][K] (parameter lives in r->st.ampS[il]) */
    int s_on;
    uint32_t s_K[DS4_MAX_LAYER];
    float s_lr, s_wd, s_clip;
    ds4_gpu_tensor *s_g[DS4_MAX_LAYER], *s_m[DS4_MAX_LAYER], *s_v[DS4_MAX_LAYER];
    /* 40-layer explicit low-rank router residual + bias */
    int rta_on;
    uint32_t rta_K[DS4_MAX_LAYER];
    float rta_lr, rta_wd, rta_bclip;
    ds4_gpu_tensor *rta_A[DS4_MAX_LAYER], *rta_B[DS4_MAX_LAYER], *rta_b[DS4_MAX_LAYER];
    ds4_gpu_tensor *rta_gA[DS4_MAX_LAYER], *rta_gB[DS4_MAX_LAYER], *rta_gb[DS4_MAX_LAYER];
    ds4_gpu_tensor *rta_mA[DS4_MAX_LAYER], *rta_vA[DS4_MAX_LAYER];
    ds4_gpu_tensor *rta_mB[DS4_MAX_LAYER], *rta_vB[DS4_MAX_LAYER];
    ds4_gpu_tensor *rta_mb[DS4_MAX_LAYER], *rta_vb[DS4_MAX_LAYER];
    /* Contextual Attn/GDN output LoRA */
    int aa_on;
    uint32_t aa_K[DS4_MAX_LAYER];
    float aa_lr, aa_wd;
    ds4_gpu_tensor *aa_A[DS4_MAX_LAYER], *aa_B[DS4_MAX_LAYER];
    ds4_gpu_tensor *aa_gA[DS4_MAX_LAYER], *aa_gB[DS4_MAX_LAYER];
    ds4_gpu_tensor *aa_mA[DS4_MAX_LAYER], *aa_vA[DS4_MAX_LAYER];
    ds4_gpu_tensor *aa_mB[DS4_MAX_LAYER], *aa_vB[DS4_MAX_LAYER];
    /* Final exit hidden LoRA + diag before lm_head */
    int ex_on;
    uint32_t ex_K;
    float ex_lr, ex_wd, ex_dclip;
    ds4_gpu_tensor *ex_dg, *ex_A, *ex_B;
    ds4_gpu_tensor *ex_gdg, *ex_gA, *ex_gB;
    ds4_gpu_tensor *ex_mdg, *ex_vdg, *ex_mA, *ex_vA, *ex_mB, *ex_vB;
    /* 40-layer RTK1 FP router targets (mmap) */
    int rt_on;
    float rt_w;
    int rt_fd;
    const uint8_t *rt_map;
    size_t rt_size;
    uint32_t rt_nl, rt_rk, rt_nseq;
    q4rs_map rt_map_idx;
    size_t *rt_off;
    ds4_gpu_tensor *rt_ids_dev, *rt_p16_dev;
    uint8_t *rt_ids_h;
    uint16_t *rt_p16_h;
    struct rb_q4rs_rt_step rt_step;
};

static bool q4rs_rtkl_open(rb_q4rs *q4, const char *path, float weight, uint32_t cap_tok) {
    q4->rt_fd = open(path, O_RDONLY);
    if (q4->rt_fd < 0) { fprintf(stderr, "ds4: [Q4RS] 打不开 Router-KL 表 %s\n", path); return false; }
    struct stat st;
    if (fstat(q4->rt_fd, &st) != 0 || st.st_size <= 16) {
        fprintf(stderr, "ds4: [Q4RS] Router-KL 表 %s 过小\n", path);
        close(q4->rt_fd); q4->rt_fd = -1; return false;
    }
    q4->rt_size = (size_t)st.st_size;
    void *mp = mmap(NULL, q4->rt_size, PROT_READ, MAP_PRIVATE, q4->rt_fd, 0);
    if (mp == MAP_FAILED) {
        fprintf(stderr, "ds4: [Q4RS] mmap %s 失败\n", path);
        close(q4->rt_fd); q4->rt_fd = -1; return false;
    }
    q4->rt_map = (const uint8_t *)mp;
    size_t off = 0; uint32_t nseq = 0, nl0 = 0, rk0 = 0;
    while (off + 16u <= q4->rt_size) {
        uint32_t hd[4]; memcpy(hd, q4->rt_map + off, 16u); off += 16u;
        if (hd[0] != Q4RS_RTK_MAGIC || hd[1] == 0 || hd[1] > DS4_N_LAYER || hd[2] == 0 || hd[2] > 32u) {
            fprintf(stderr, "ds4: [Q4RS] Router-KL 表 %s 偏移 %zu 段头无效\n", path, off - 16u);
            return false;
        }
        if (!nl0) { nl0 = hd[1]; rk0 = hd[2]; }
        else if (hd[1] != nl0 || hd[2] != rk0) {
            fprintf(stderr, "ds4: [Q4RS] Router-KL 表 %s 段维度不一致\n", path);
            return false;
        }
        const size_t row_bytes = (size_t)rk0 * 3u;
        for (uint32_t i = 0; i < hd[3]; i++) {
            if (off + 4u > q4->rt_size) return false;
            uint32_t L; memcpy(&L, q4->rt_map + off, 4u);
            const size_t need = 4u + (size_t)L * 4u + (size_t)nl0 * (size_t)(L - 1u) * row_bytes;
            if (L < 2u || off + need > q4->rt_size) {
                fprintf(stderr, "ds4: [Q4RS] Router-KL 表 %s 第 %u 条截断(L=%u)\n", path, nseq, L);
                return false;
            }
            off += need; nseq++;
        }
    }
    if (!nseq) return false;
    q4->rt_nl = nl0; q4->rt_rk = rk0; q4->rt_nseq = nseq;
    q4rs_map_init(&q4->rt_map_idx, nseq);
    q4->rt_off = xmalloc((size_t)nseq * sizeof(size_t));
    off = 0; uint32_t idx = 0;
    const size_t row_bytes = (size_t)rk0 * 3u;
    while (off + 16u <= q4->rt_size) {
        uint32_t hd[4]; memcpy(hd, q4->rt_map + off, 16u); off += 16u;
        for (uint32_t i = 0; i < hd[3]; i++) {
            uint32_t L; memcpy(&L, q4->rt_map + off, 4u);
            const int32_t *ids = (const int32_t *)(q4->rt_map + off + 4u);
            *q4rs_map_slot(&q4->rt_map_idx, pt_ids_fnv(ids, L)) = idx;
            q4->rt_off[idx++] = off;
            off += 4u + (size_t)L * 4u + (size_t)nl0 * (size_t)(L - 1u) * row_bytes;
        }
    }
    q4->rt_ids_dev = ds4_gpu_tensor_alloc((uint64_t)cap_tok * rk0);
    q4->rt_p16_dev = ds4_gpu_tensor_alloc((uint64_t)cap_tok * rk0 * 2u);
    q4->rt_ids_h = xmalloc((size_t)cap_tok * rk0);
    q4->rt_p16_h = xmalloc((size_t)cap_tok * rk0 * 2u);
    if (!q4->rt_ids_dev || !q4->rt_p16_dev) return false;
    q4->rt_w = weight > 0.f ? weight : 0.15f;
    q4->rt_on = 1;
    fprintf(stderr, "ds4: [Q4RS] 载入 Router-KL 表 %s: %u 条序列, %u 层, top-%u (%.2f MB, λ=%.3g)\n",
            path, nseq, nl0, rk0, (double)q4->rt_size / 1e6, (double)q4->rt_w);
    return true;
}

static bool q4rs_rtkl_upload_layer(const struct rb_q4rs_rt_step *rs, uint32_t il) {
    rb_q4rs *q4 = rs->q4;
    if (il >= q4->rt_nl) return false;
    const uint32_t rk = q4->rt_rk, m = rs->m;
    const size_t row_bytes = (size_t)rk * 3u;
    const size_t layer_stride = (size_t)(rs->rec_L - 1u) * row_bytes;
    const uint8_t *src = rs->rec_layers + (size_t)il * layer_stride + (size_t)rs->rec_row0 * row_bytes;
    for (uint32_t k = 0; k < m; k++) {
        const uint8_t *row = src + (size_t)k * row_bytes;
        memcpy(q4->rt_ids_h + (size_t)k * rk, row, rk);
        memcpy(q4->rt_p16_h + (size_t)k * rk, row + rk, (size_t)rk * 2u);
    }
    return ds4_gpu_tensor_write(q4->rt_ids_dev, 0, q4->rt_ids_h, (uint64_t)m * rk) &&
           ds4_gpu_tensor_write(q4->rt_p16_dev, 0, q4->rt_p16_h, (uint64_t)m * rk * 2u);
}

static q4rs_glog_hook_fn g_q4rs_glog_hook = NULL;
static void *g_q4rs_glog_ud = NULL;

void q4rs_set_glog_hook(q4rs_glog_hook_fn fn, void *ud) {
    g_q4rs_glog_hook = fn;
    g_q4rs_glog_ud = ud;
}

bool q4rs_glog_fwd_hook(ds4_v41_state *st, uint32_t il, uint32_t n_tok) {
    if (st->q4_rtkl && !q4rs_rtkl_fwd_layer(st, il)) return false;
    if (g_q4rs_glog_hook && !g_q4rs_glog_hook(g_q4rs_glog_ud, il, st->glog, n_tok)) return false;
    return true;
}

bool q4rs_rtkl_fwd_layer(ds4_v41_state *st, uint32_t il) {
    struct rb_q4rs_rt_step *rs = (struct rb_q4rs_rt_step *)st->q4_rtkl;
    if (!rs || !rs->eval_loss || il < rs->layer_lo || il > rs->layer_hi || il >= rs->q4->rt_nl)
        return true;
    if (!q4rs_rtkl_upload_layer(rs, il)) return false;
    return ds4_gpu_qwen4_router_kl_tensor(NULL, st->glog, rs->q4->rt_ids_dev, rs->q4->rt_p16_dev,
                                          rs->r0, rs->m, DS4_N_EXPERT, rs->q4->rt_rk, 0.0f, &rs->loss_sum) != 0;
}

bool q4rs_rtkl_bwd_layer(const ds4_model *m, ds4_v41_state *st, const ds4_layer_weights *l,
                         ds4_gpu_tensor *g_glog, uint32_t il, uint32_t n) {
    struct rb_q4rs_rt_step *rs = (struct rb_q4rs_rt_step *)st->q4_rtkl;
    if (!rs || il < rs->layer_lo || il > rs->layer_hi || il >= rs->q4->rt_nl)
        return true;
    if (!qwen4_proj(st->glog, m, l->ffn_gate_inp, st->xn, n, 1)) return false;
    if (!ds4_gpu_qwen4_rt_amp_apply_tensor(st->glog, st->xn, il, n, DS4_N_EMBD, DS4_N_EXPERT, 1))
        return false;
    if (!q4rs_rtkl_upload_layer(rs, il)) return false;
    return ds4_gpu_qwen4_router_kl_tensor(g_glog, st->glog, rs->q4->rt_ids_dev, rs->q4->rt_p16_dev,
                                          rs->r0, rs->m, DS4_N_EXPERT, rs->q4->rt_rk, rs->scale, NULL) != 0;
}

void rb_q4rs_rtkl_bind(rb_q4rs *q4, ds4_v41_state *st, const pt_cfg *c, const pt_sample *s,
                       uint32_t off, uint32_t r0, uint32_t m, int eval_loss) {
    st->q4_rtkl = NULL;
    if (!q4 || !q4->rt_on || m == 0) return;
    const uint64_t key = s->fpkey ? s->fpkey : pt_ids_fnv(s->tids, s->tn);
    const uint32_t *slot = q4rs_map_slot(&q4->rt_map_idx, key);
    if (*slot == UINT32_MAX) return;
    const uint8_t *rec = q4->rt_map + q4->rt_off[*slot];
    uint32_t L = 0; memcpy(&L, rec, 4u);
    if ((s->fpkey ? L < s->tn : L != s->tn) || memcmp(rec + 4u, s->tids, (size_t)s->tn * 4u) != 0)
        return;
    const uint32_t rec_row0 = s->ta0 - 1u + off;
    if (rec_row0 + m > L - 1u) return;
    const uint32_t lo = q4->layer_lo;
    const uint32_t hi = q4->layer_hi < q4->rt_nl - 1u ? q4->layer_hi : q4->rt_nl - 1u;
    const uint32_t n_act = hi >= lo ? (hi - lo + 1u) : 1u;
    q4->rt_step.q4 = q4;
    q4->rt_step.rec_layers = rec + 4u + (size_t)L * 4u;
    q4->rt_step.rec_L = L;
    q4->rt_step.rec_row0 = rec_row0;
    q4->rt_step.r0 = r0;
    q4->rt_step.m = m;
    q4->rt_step.layer_lo = lo;
    q4->rt_step.layer_hi = hi;
    q4->rt_step.scale = q4->rt_w / ((float)n_act * (float)m * (float)c->batch);
    q4->rt_step.eval_loss = eval_loss;
    q4->rt_step.loss_sum = 0.0;
    st->q4_rtkl = &q4->rt_step;
}

double rb_q4rs_rtkl_take_loss(rb_q4rs *q4, ds4_v41_state *st, bool scaled_for_gc) {
    if (!q4 || !q4->rt_on || !st->q4_rtkl) return 0.0;
    struct rb_q4rs_rt_step *rs = &q4->rt_step;
    const uint32_t n_act = rs->layer_hi >= rs->layer_lo ? (rs->layer_hi - rs->layer_lo + 1u) : 1u;
    const double raw = rs->loss_sum;
    rs->eval_loss = 0;
    if (scaled_for_gc) return ((double)q4->rt_w / (double)n_act) * raw;
    return rs->m ? raw / ((double)n_act * (double)rs->m) : 0.0;
}

void rb_q4rs_rtkl_unbind(ds4_v41_state *st) {
    if (st) st->q4_rtkl = NULL;
}

static uint32_t q4rs_prof_rank(const char *prof, uint32_t il, uint32_t def_rank) {
    if (!prof || !prof[0] || !strcmp(prof, "uniform")) return def_rank;
    if (!strcmp(prof, "q4_opt")) {
        if (il <= 9u)  return 64u;
        if (il <= 17u) return 128u;
        if (il <= 35u) return 224u;
        return 128u;
    }
    return def_rank;
}

static bool q4rs_load_init_file(rb_q4rs *q4, const pt_cfg *c, pt_run *r, const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "ds4: [Q4RS] 打不开起点 %s\n", path); return false; }
    q4rs_hdr h;
    if (fread(&h, sizeof h, 1, f) != 1 || h.magic != Q4RS_MAGIC ||
        (h.ver != Q4RS_VER && h.ver != Q4RS_VER2) ||
        h.n_layer > DS4_N_LAYER || h.n_embd != DS4_N_EMBD || h.n_expert != DS4_N_EXPERT) {
        fprintf(stderr, "ds4: [Q4RS] 起点 %s 头不匹配\n", path);
        fclose(f); return false;
    }
    const bool fp4 = (h.flags & Q4RS_FLAG_FP4X32) != 0u;
    const bool v2  = (h.ver >= Q4RS_VER2);
    uint16_t moe_K[DS4_MAX_LAYER] = {0}, attn_K[DS4_MAX_LAYER] = {0}, rt_K[DS4_MAX_LAYER] = {0};
    uint8_t  has_be[DS4_MAX_LAYER] = {0}, has_gr[DS4_MAX_LAYER] = {0}, has_s[DS4_MAX_LAYER] = {0};
    if (fread(moe_K, 2, h.n_layer, f) != h.n_layer ||
        fread(attn_K, 2, h.n_layer, f) != h.n_layer ||
        fread(has_be, 1, h.n_layer, f) != h.n_layer ||
        (v2 && (fread(has_gr, 1, h.n_layer, f) != h.n_layer ||
                fread(has_s,  1, h.n_layer, f) != h.n_layer ||
                fread(rt_K,   2, h.n_layer, f) != h.n_layer))) { fclose(f); return false; }
    size_t max_nel = (size_t)h.n_expert * h.n_embd;
    for (uint32_t il = 0; il < h.n_layer; il++) {
        const size_t nm = (size_t)moe_K[il] * h.n_embd, na = (size_t)attn_K[il] * h.attn_in;
        const size_t nr = (size_t)rt_K[il] * h.n_embd, ns = (size_t)h.n_expert * moe_K[il];
        if (nm > max_nel) max_nel = nm;
        if (na > max_nel) max_nel = na;
        if (nr > max_nel) max_nel = nr;
        if (ns > max_nel) max_nel = ns;
    }
    if (v2 && (h.flags & Q4RS_FLAG_EXIT_AMP) && (size_t)h.exit_K * h.n_embd > max_nel)
        max_nel = (size_t)h.exit_K * h.n_embd;
    uint8_t *pk = fp4 ? xmalloc((max_nel / 32u + 1u) * 17u) : NULL;
    float *buf = xmalloc(max_nel * 4u);
    bool ok = true;
    for (uint32_t il = 0; ok && il < h.n_layer; il++) {
        const bool in_rng = (il >= c->layer_lo && il <= c->layer_hi);
        if (moe_K[il] > 0u) {
            const size_t nel = (size_t)moe_K[il] * h.n_embd;
            ok = q4rs_read_tensor(f, fp4, nel, buf, pk);
            if (ok && in_rng && r->st.ampA[il] && r->st.ampK[il] == moe_K[il])
                ok = ds4_gpu_tensor_write(r->st.ampA[il], 0, buf, (uint64_t)nel * 4u);
            if (ok) ok = q4rs_read_tensor(f, fp4, nel, buf, pk);
            if (ok && in_rng && r->st.ampB[il] && r->st.ampK[il] == moe_K[il])
                ok = ds4_gpu_tensor_write(r->st.ampB[il], 0, buf, (uint64_t)nel * 4u);
        }
        if (ok && has_be[il]) {
            const size_t nel = (size_t)h.n_expert * h.n_embd;
            ok = q4rs_read_tensor(f, fp4, nel, buf, pk);
            if (ok && in_rng && q4->be_on && q4->be_p[il])
                ok = ds4_gpu_tensor_write(q4->be_p[il], 0, buf, (uint64_t)nel * 4u) &&
                     ds4_gpu_qwen4_update_be_tensor(il, q4->be_p[il], DS4_N_EXPERT, DS4_N_EMBD);
        }
        if (ok && attn_K[il] > 0u) {
            const size_t nA = (size_t)attn_K[il] * h.n_embd, nB = (size_t)attn_K[il] * h.attn_in;
            ok = q4rs_read_tensor(f, fp4, nA, buf, pk);
            if (ok && in_rng && q4->aa_on && q4->aa_A[il] && q4->aa_K[il] == attn_K[il])
                ok = ds4_gpu_tensor_write(q4->aa_A[il], 0, buf, (uint64_t)nA * 4u);
            if (ok) ok = q4rs_read_tensor(f, fp4, nB, buf, pk);
            if (ok && in_rng && q4->aa_on && q4->aa_B[il] && q4->aa_K[il] == attn_K[il])
                ok = ds4_gpu_tensor_write(q4->aa_B[il], 0, buf, (uint64_t)nB * 4u) &&
                     ds4_gpu_qwen4_update_attn_amp_tensors(il, q4->aa_A[il], q4->aa_B[il],
                                                           Q4RS_ATTN_IN, DS4_N_EMBD, q4->aa_K[il]);
        }
        if (ok && v2 && has_gr[il]) {
            const size_t nel = (size_t)h.n_expert * h.n_embd;
            ok = q4rs_read_tensor(f, fp4, nel, buf, pk);
            if (ok && in_rng && q4->gr_on && q4->gr_p[il]) {
                for (size_t t = 0; t < nel; t++) {
                    float v = 1.0f + buf[t];
                    if (v < q4->gr_lo) v = q4->gr_lo;
                    if (v > q4->gr_hi) v = q4->gr_hi;
                    buf[t] = v;
                }
                ok = ds4_gpu_tensor_write(q4->gr_p[il], 0, buf, (uint64_t)nel * 4u) &&
                     ds4_gpu_v41_update_gr_tensor(il, q4->gr_p[il], DS4_N_EXPERT, DS4_N_EMBD);
            }
        }
        if (ok && v2 && has_s[il] && moe_K[il] > 0u) {
            const size_t nel = (size_t)h.n_expert * moe_K[il];
            ok = q4rs_read_tensor(f, fp4, nel, buf, pk);
            if (ok && in_rng && q4->s_on && r->st.ampS[il] && r->st.ampK[il] == moe_K[il])
                ok = ds4_gpu_tensor_write(r->st.ampS[il], 0, buf, (uint64_t)nel * 4u);
        }
        if (ok && v2 && rt_K[il] > 0u) {
            const size_t nA = (size_t)rt_K[il] * h.n_expert, nB = (size_t)rt_K[il] * h.n_embd, nb = h.n_expert;
            ok = q4rs_read_tensor(f, fp4, nA, buf, pk);
            if (ok && in_rng && q4->rta_on && q4->rta_A[il] && q4->rta_K[il] == rt_K[il])
                ok = ds4_gpu_tensor_write(q4->rta_A[il], 0, buf, (uint64_t)nA * 4u);
            if (ok) ok = q4rs_read_tensor(f, fp4, nB, buf, pk);
            if (ok && in_rng && q4->rta_on && q4->rta_B[il] && q4->rta_K[il] == rt_K[il])
                ok = ds4_gpu_tensor_write(q4->rta_B[il], 0, buf, (uint64_t)nB * 4u);
            if (ok) ok = q4rs_read_tensor(f, fp4, nb, buf, pk);
            if (ok && in_rng && q4->rta_on && q4->rta_b[il] && q4->rta_K[il] == rt_K[il])
                ok = ds4_gpu_tensor_write(q4->rta_b[il], 0, buf, (uint64_t)nb * 4u) &&
                     ds4_gpu_qwen4_update_rt_amp_tensors(il, q4->rta_A[il], q4->rta_B[il], q4->rta_b[il],
                                                         DS4_N_EMBD, DS4_N_EXPERT, q4->rta_K[il]);
        }
    }
    if (ok && v2 && (h.flags & Q4RS_FLAG_EXIT_AMP)) {
        const size_t ndg = h.n_embd, nAB = (size_t)h.exit_K * h.n_embd;
        ok = q4rs_read_tensor(f, fp4, ndg, buf, pk);
        if (ok && q4->ex_on && q4->ex_dg) ok = ds4_gpu_tensor_write(q4->ex_dg, 0, buf, (uint64_t)ndg * 4u);
        if (ok && h.exit_K > 0u) {
            ok = q4rs_read_tensor(f, fp4, nAB, buf, pk);
            if (ok && q4->ex_on && q4->ex_K == h.exit_K && q4->ex_A)
                ok = ds4_gpu_tensor_write(q4->ex_A, 0, buf, (uint64_t)nAB * 4u);
            if (ok) ok = q4rs_read_tensor(f, fp4, nAB, buf, pk);
            if (ok && q4->ex_on && q4->ex_K == h.exit_K && q4->ex_B)
                ok = ds4_gpu_tensor_write(q4->ex_B, 0, buf, (uint64_t)nAB * 4u);
        }
        if (ok && q4->ex_on)
            ok = ds4_gpu_qwen4_update_exit_amp_tensors(q4->ex_dg, q4->ex_A, q4->ex_B, DS4_N_EMBD, q4->ex_K);
    }
    free(pk); free(buf); fclose(f);
    if (ok) fprintf(stderr, "ds4: [Q4RS] 已从起点 %s 载入权重\n", path);
    return ok;
}

rb_q4rs *rb_q4rs_alloc(const pt_cfg *c, pt_run *r, const rb_q4rs_cfg *qc) {
    if (DS4_MODEL_VARIANT != DS4_VARIANT_QWEN4) {
        fprintf(stderr, "ds4: [Q4RS] 仅支持 Qwen4 底座\n");
        return NULL;
    }
    rb_q4rs *q4 = xcalloc(1, sizeof *q4);
    q4->on = 1;
    q4->rt_fd = -1;
    q4->layer_lo = c->layer_lo;
    q4->layer_hi = c->layer_hi;
    q4->moe_wd = qc->moe_wd >= 0.f ? qc->moe_wd : 0.f;

    const uint32_t E = DS4_N_EMBD, NE = DS4_N_EXPERT, cap = r->st.cap_tok;
    bool ok = true;

    /* 1. Non-uniform per-layer MoE amp rank profile */
    uint32_t kmax = r->K, kmin = UINT32_MAX, ksum = 0, nl = 0;
    uint32_t target_k[DS4_MAX_LAYER] = {0};
    for (uint32_t il = c->layer_lo; il <= c->layer_hi; il++) {
        target_k[il] = q4rs_prof_rank(qc->rank_prof, il, c->rank);
        if (target_k[il] > kmax) kmax = target_k[il];
        if (target_k[il] < kmin) kmin = target_k[il];
        ksum += target_k[il]; nl++;
    }
    if (kmax > r->K) {
        if (r->st.ampT) ds4_gpu_tensor_free(r->st.ampT);
        if (r->T) ds4_gpu_tensor_free(r->T);
        if (r->gT) ds4_gpu_tensor_free(r->gT);
        r->st.ampT = v41_alloc((uint64_t)cap * kmax * 4u, &ok);
        r->T       = v41_alloc((uint64_t)cap * kmax * 4u, &ok);
        r->gT      = v41_alloc((uint64_t)cap * kmax * 4u, &ok);
        r->K = kmax;
    }
    q4rs_rng = 0xD1B54A32D192ED03ull ^ ((uint64_t)c->seed * 0x9E3779B97F4A7C15ull);
    const float moe_std = c->init_std > 0.f ? c->init_std : (float)(1.0 / sqrt((double)E));
    float *hbuf = xmalloc((size_t)kmax * E * 4u);
    for (uint32_t il = c->layer_lo; ok && il <= c->layer_hi; il++) {
        const uint32_t kl = target_k[il];
        if (kl == r->st.ampK[il]) continue;
        ds4_gpu_tensor **old[8] = {
            &r->st.ampA[il], &r->st.ampB[il], &r->gA[il], &r->gB[il],
            &r->mA[il], &r->vA[il], &r->mB[il], &r->vB[il]
        };
        for (int j = 0; j < 8; j++) { if (*old[j]) { ds4_gpu_tensor_free(*old[j]); *old[j] = NULL; } }
        r->st.ampK[il] = kl;
        if (kl == 0u) continue;
        const uint64_t nel = (uint64_t)kl * E;
        for (int j = 0; j < 8 && ok; j++) *old[j] = v41_alloc(nel * 4u, &ok);
        if (!ok) break;
        for (uint64_t t = 0; t < nel; t++) hbuf[t] = (float)(q4rs_randn() * moe_std);
        ok = ds4_gpu_tensor_fill_f32(r->st.ampA[il], 0.f, nel) &&
             ds4_gpu_tensor_write(r->st.ampB[il], 0, hbuf, nel * 4u) &&
             ds4_gpu_tensor_fill_f32(r->gA[il], 0.f, nel) && ds4_gpu_tensor_fill_f32(r->gB[il], 0.f, nel) &&
             ds4_gpu_tensor_fill_f32(r->mA[il], 0.f, nel) && ds4_gpu_tensor_fill_f32(r->vA[il], 0.f, nel) &&
             ds4_gpu_tensor_fill_f32(r->mB[il], 0.f, nel) && ds4_gpu_tensor_fill_f32(r->vB[il], 0.f, nel);
    }
    free(hbuf);

    /* 2. Per-expert bias b[e] (optional) */
    if (ok && qc->be) {
        q4->be_on = 1;
        q4->be_lr = qc->be_lr > 0.f ? qc->be_lr : 3e-3f;
        q4->be_wd = qc->be_wd >= 0.f ? qc->be_wd : 1e-2f;
        q4->be_clip = qc->be_clip > 0.f ? qc->be_clip : 2.0f;
        const uint64_t nel = (uint64_t)NE * E;
        for (uint32_t il = c->layer_lo; ok && il <= c->layer_hi; il++) {
            q4->be_p[il] = v41_alloc(nel * 4u, &ok); q4->be_g[il] = v41_alloc(nel * 4u, &ok);
            q4->be_m[il] = v41_alloc(nel * 4u, &ok); q4->be_v[il] = v41_alloc(nel * 4u, &ok);
            if (!ok) break;
            ok = ds4_gpu_tensor_fill_f32(q4->be_p[il], 0.f, nel) &&
                 ds4_gpu_tensor_fill_f32(q4->be_g[il], 0.f, nel) &&
                 ds4_gpu_tensor_fill_f32(q4->be_m[il], 0.f, nel) &&
                 ds4_gpu_tensor_fill_f32(q4->be_v[il], 0.f, nel) &&
                 ds4_gpu_qwen4_update_be_tensor(il, q4->be_p[il], NE, E) &&
                 ds4_gpu_qwen4_bwd_be_bind(il, q4->be_g[il]);
        }
    }

    /* 3. Per-expert W_down multiplicative row gain gr[e] (input-dependent!) */
    if (ok && qc->gr) {
        q4->gr_on = 1;
        q4->gr_lr = qc->gr_lr > 0.f ? qc->gr_lr : 1.5e-3f;
        q4->gr_wd = qc->gr_wd >= 0.f ? qc->gr_wd : 4.0f;
        q4->gr_lo = qc->gr_lo > 0.f ? qc->gr_lo : 0.6f;
        q4->gr_hi = qc->gr_hi > q4->gr_lo ? qc->gr_hi : 1.5f;
        const uint64_t nel = (uint64_t)NE * E;
        q4->gr_one = v41_alloc(nel * 4u, &ok);
        if (ok) ok = ds4_gpu_tensor_fill_f32(q4->gr_one, 1.0f, nel);
        for (uint32_t il = c->layer_lo; ok && il <= c->layer_hi; il++) {
            q4->gr_p[il] = v41_alloc(nel * 4u, &ok); q4->gr_g[il] = v41_alloc(nel * 4u, &ok);
            q4->gr_m[il] = v41_alloc(nel * 4u, &ok); q4->gr_v[il] = v41_alloc(nel * 4u, &ok);
            if (!ok) break;
            ok = ds4_gpu_tensor_fill_f32(q4->gr_p[il], 1.0f, nel) &&
                 ds4_gpu_tensor_fill_f32(q4->gr_g[il], 0.f, nel) &&
                 ds4_gpu_tensor_fill_f32(q4->gr_m[il], 0.f, nel) &&
                 ds4_gpu_tensor_fill_f32(q4->gr_v[il], 0.f, nel) &&
                 ds4_gpu_v41_update_gr_tensor(il, q4->gr_p[il], NE, E) &&
                 ds4_gpu_qwen4_bwd_gr_bind(il, q4->gr_g[il]);
        }
    }

    /* 4. Input-dependent routed MoE amp modulation S[NE][K] */
    if (ok && qc->route_s) {
        q4->s_on = 1;
        q4->s_lr = qc->s_lr > 0.f ? qc->s_lr : 2.5e-3f;
        q4->s_wd = qc->s_wd >= 0.f ? qc->s_wd : 4.0f;
        q4->s_clip = qc->s_clip > 0.f ? qc->s_clip : 1.0f;
        for (uint32_t il = c->layer_lo; ok && il <= c->layer_hi; il++) {
            const uint32_t kl = r->st.ampK[il] ? r->st.ampK[il] : r->K;
            if (!kl) continue;
            q4->s_K[il] = kl;
            const uint64_t nel = (uint64_t)NE * kl;
            if (r->st.ampS[il]) ds4_gpu_tensor_free(r->st.ampS[il]);
            r->st.ampS[il] = v41_alloc(nel * 4u, &ok);
            q4->s_g[il]    = v41_alloc(nel * 4u, &ok);
            q4->s_m[il]    = v41_alloc(nel * 4u, &ok);
            q4->s_v[il]    = v41_alloc(nel * 4u, &ok);
            if (!ok) break;
            ok = ds4_gpu_tensor_fill_f32(r->st.ampS[il], 0.f, nel) &&
                 ds4_gpu_tensor_fill_f32(q4->s_g[il], 0.f, nel) &&
                 ds4_gpu_tensor_fill_f32(q4->s_m[il], 0.f, nel) &&
                 ds4_gpu_tensor_fill_f32(q4->s_v[il], 0.f, nel) &&
                 ds4_gpu_qwen4_bwd_amp_s_bind(il, q4->s_g[il]);
        }
    }

    /* 5. 40-layer explicit low-rank router residual + bias (2048 -> K_r -> 256) */
    if (ok && qc->rt_rank > 0u) {
        q4->rta_on = 1;
        q4->rta_lr = qc->rt_lr > 0.f ? qc->rt_lr : 3e-4f;
        q4->rta_wd = qc->rt_wd >= 0.f ? qc->rt_wd : 4.0f;
        q4->rta_bclip = qc->rt_bclip > 0.f ? qc->rt_bclip : 2.0f;
        const uint32_t kr = qc->rt_rank;
        const uint64_t nA = (uint64_t)kr * NE, nB = (uint64_t)kr * E, nb = NE;
        const float rt_std = (float)(1.0 / sqrt((double)E));
        float *binit = xmalloc((size_t)nB * 4u);
        for (uint32_t il = c->layer_lo; ok && il <= c->layer_hi; il++) {
            q4->rta_K[il] = kr;
            q4->rta_A[il]  = v41_alloc(nA * 4u, &ok); q4->rta_B[il]  = v41_alloc(nB * 4u, &ok); q4->rta_b[il]  = v41_alloc(nb * 4u, &ok);
            q4->rta_gA[il] = v41_alloc(nA * 4u, &ok); q4->rta_gB[il] = v41_alloc(nB * 4u, &ok); q4->rta_gb[il] = v41_alloc(nb * 4u, &ok);
            q4->rta_mA[il] = v41_alloc(nA * 4u, &ok); q4->rta_vA[il] = v41_alloc(nA * 4u, &ok);
            q4->rta_mB[il] = v41_alloc(nB * 4u, &ok); q4->rta_vB[il] = v41_alloc(nB * 4u, &ok);
            q4->rta_mb[il] = v41_alloc(nb * 4u, &ok); q4->rta_vb[il] = v41_alloc(nb * 4u, &ok);
            if (!ok) break;
            for (uint64_t t = 0; t < nB; t++) binit[t] = (float)(q4rs_randn() * rt_std);
            ok = ds4_gpu_tensor_fill_f32(q4->rta_A[il], 0.f, nA) &&
                 ds4_gpu_tensor_write(q4->rta_B[il], 0, binit, nB * 4u) &&
                 ds4_gpu_tensor_fill_f32(q4->rta_b[il], 0.f, nb) &&
                 ds4_gpu_tensor_fill_f32(q4->rta_gA[il], 0.f, nA) && ds4_gpu_tensor_fill_f32(q4->rta_gB[il], 0.f, nB) && ds4_gpu_tensor_fill_f32(q4->rta_gb[il], 0.f, nb) &&
                 ds4_gpu_tensor_fill_f32(q4->rta_mA[il], 0.f, nA) && ds4_gpu_tensor_fill_f32(q4->rta_vA[il], 0.f, nA) &&
                 ds4_gpu_tensor_fill_f32(q4->rta_mB[il], 0.f, nB) && ds4_gpu_tensor_fill_f32(q4->rta_vB[il], 0.f, nB) &&
                 ds4_gpu_tensor_fill_f32(q4->rta_mb[il], 0.f, nb) && ds4_gpu_tensor_fill_f32(q4->rta_vb[il], 0.f, nb) &&
                 ds4_gpu_qwen4_update_rt_amp_tensors(il, q4->rta_A[il], q4->rta_B[il], q4->rta_b[il], E, NE, kr) &&
                 ds4_gpu_qwen4_bwd_rt_amp_bind(il, q4->rta_gA[il], q4->rta_gB[il], q4->rta_gb[il]);
        }
        free(binit);
    }

    /* 6. Contextual Attn/GDN output LoRA (4096 -> K_a -> 2048) */
    if (ok && qc->attn_rank > 0u) {
        q4->aa_on = 1;
        q4->aa_lr = qc->attn_lr > 0.f ? qc->attn_lr : c->lr;
        q4->aa_wd = qc->attn_wd >= 0.f ? qc->attn_wd : 0.0f;
        const uint32_t ka = qc->attn_rank;
        const uint64_t nA = (uint64_t)ka * E, nB = (uint64_t)ka * Q4RS_ATTN_IN;
        const float aa_std = (float)(1.0 / sqrt((double)Q4RS_ATTN_IN));
        float *binit = xmalloc((size_t)nB * 4u);
        for (uint32_t il = c->layer_lo; ok && il <= c->layer_hi; il++) {
            q4->aa_K[il] = ka;
            q4->aa_A[il]  = v41_alloc(nA * 4u, &ok); q4->aa_B[il]  = v41_alloc(nB * 4u, &ok);
            q4->aa_gA[il] = v41_alloc(nA * 4u, &ok); q4->aa_gB[il] = v41_alloc(nB * 4u, &ok);
            q4->aa_mA[il] = v41_alloc(nA * 4u, &ok); q4->aa_vA[il] = v41_alloc(nA * 4u, &ok);
            q4->aa_mB[il] = v41_alloc(nB * 4u, &ok); q4->aa_vB[il] = v41_alloc(nB * 4u, &ok);
            if (!ok) break;
            for (uint64_t t = 0; t < nB; t++) binit[t] = (float)(q4rs_randn() * aa_std);
            ok = ds4_gpu_tensor_fill_f32(q4->aa_A[il], 0.f, nA) &&
                 ds4_gpu_tensor_write(q4->aa_B[il], 0, binit, nB * 4u) &&
                 ds4_gpu_tensor_fill_f32(q4->aa_gA[il], 0.f, nA) && ds4_gpu_tensor_fill_f32(q4->aa_gB[il], 0.f, nB) &&
                 ds4_gpu_tensor_fill_f32(q4->aa_mA[il], 0.f, nA) && ds4_gpu_tensor_fill_f32(q4->aa_vA[il], 0.f, nA) &&
                 ds4_gpu_tensor_fill_f32(q4->aa_mB[il], 0.f, nB) && ds4_gpu_tensor_fill_f32(q4->aa_vB[il], 0.f, nB) &&
                 ds4_gpu_qwen4_update_attn_amp_tensors(il, q4->aa_A[il], q4->aa_B[il], Q4RS_ATTN_IN, E, ka) &&
                 ds4_gpu_qwen4_bwd_attn_amp_bind(il, q4->aa_gA[il], q4->aa_gB[il]);
        }
        free(binit);
    }

    /* 7. Final exit hidden residual (diag dg[E] + LoRA K_e) before lm_head */
    if (ok && qc->exit_rank > 0u) {
        q4->ex_on = 1;
        q4->ex_K = qc->exit_rank;
        q4->ex_lr = qc->exit_lr > 0.f ? qc->exit_lr : 1.5e-4f;
        q4->ex_wd = qc->exit_wd >= 0.f ? qc->exit_wd : 6.0f;
        q4->ex_dclip = qc->exit_dclip > 0.f ? qc->exit_dclip : 0.5f;
        const uint64_t nAB = (uint64_t)q4->ex_K * E;
        const float ex_std = (float)(1.0 / sqrt((double)E));
        float *binit = xmalloc((size_t)nAB * 4u);
        for (uint64_t t = 0; t < nAB; t++) binit[t] = (float)(q4rs_randn() * ex_std);
        q4->ex_dg  = v41_alloc((uint64_t)E * 4u, &ok); q4->ex_gdg = v41_alloc((uint64_t)E * 4u, &ok);
        q4->ex_mdg = v41_alloc((uint64_t)E * 4u, &ok); q4->ex_vdg = v41_alloc((uint64_t)E * 4u, &ok);
        q4->ex_A   = v41_alloc(nAB * 4u, &ok); q4->ex_B  = v41_alloc(nAB * 4u, &ok);
        q4->ex_gA  = v41_alloc(nAB * 4u, &ok); q4->ex_gB = v41_alloc(nAB * 4u, &ok);
        q4->ex_mA  = v41_alloc(nAB * 4u, &ok); q4->ex_vA = v41_alloc(nAB * 4u, &ok);
        q4->ex_mB  = v41_alloc(nAB * 4u, &ok); q4->ex_vB = v41_alloc(nAB * 4u, &ok);
        if (ok)
            ok = ds4_gpu_tensor_fill_f32(q4->ex_dg, 0.f, E) && ds4_gpu_tensor_fill_f32(q4->ex_gdg, 0.f, E) &&
                 ds4_gpu_tensor_fill_f32(q4->ex_mdg, 0.f, E) && ds4_gpu_tensor_fill_f32(q4->ex_vdg, 0.f, E) &&
                 ds4_gpu_tensor_fill_f32(q4->ex_A, 0.f, nAB) && ds4_gpu_tensor_write(q4->ex_B, 0, binit, nAB * 4u) &&
                 ds4_gpu_tensor_fill_f32(q4->ex_gA, 0.f, nAB) && ds4_gpu_tensor_fill_f32(q4->ex_gB, 0.f, nAB) &&
                 ds4_gpu_tensor_fill_f32(q4->ex_mA, 0.f, nAB) && ds4_gpu_tensor_fill_f32(q4->ex_vA, 0.f, nAB) &&
                 ds4_gpu_tensor_fill_f32(q4->ex_mB, 0.f, nAB) && ds4_gpu_tensor_fill_f32(q4->ex_vB, 0.f, nAB) &&
                 ds4_gpu_qwen4_update_exit_amp_tensors(q4->ex_dg, q4->ex_A, q4->ex_B, E, q4->ex_K) &&
                 ds4_gpu_qwen4_bwd_exit_amp_bind(q4->ex_gdg, q4->ex_gA, q4->ex_gB);
        free(binit);
    }

    if (ok && qc->init_file[0]) ok = q4rs_load_init_file(q4, c, r, qc->init_file);
    if (ok && qc->rtkl_path[0]) ok = q4rs_rtkl_open(q4, qc->rtkl_path, qc->rtkl_w, cap);

    if (!ok) { rb_q4rs_free(q4); return NULL; }
    fprintf(stderr, "ds4: [Q4RS] 联合训练已就绪: MoE amp L%u-L%u K=%u~%u(均 %.1f, wd=%.2g) | S=%d(lr=%.2g wd=%.2g) | gr=%d(lr=%.2g wd=%.2g [%.2f,%.2f]) | b[e]=%d | RtLoRA K=%u(lr=%.2g wd=%.2g) | AttnLoRA K=%u(lr=%.2g wd=%.2g) | Exit K=%u(lr=%.2g wd=%.2g) | Router-KL=%d(w=%.3g)\n",
            c->layer_lo, c->layer_hi, kmin == UINT32_MAX ? 0u : kmin, kmax, nl ? (double)ksum / nl : 0.0, (double)q4->moe_wd,
            q4->s_on, (double)q4->s_lr, (double)q4->s_wd,
            q4->gr_on, (double)q4->gr_lr, (double)q4->gr_wd, (double)q4->gr_lo, (double)q4->gr_hi,
            q4->be_on,
            q4->rta_on ? qc->rt_rank : 0u, (double)q4->rta_lr, (double)q4->rta_wd,
            q4->aa_on ? qc->attn_rank : 0u, (double)q4->aa_lr, (double)q4->aa_wd,
            q4->ex_on ? q4->ex_K : 0u, (double)q4->ex_lr, (double)q4->ex_wd,
            q4->rt_on, (double)q4->rt_w);
    return q4;
}

bool rb_q4rs_zero(rb_q4rs *q4, const pt_cfg *c) {
    if (!q4 || !q4->on) return true;
    const uint64_t nbe = (uint64_t)DS4_N_EXPERT * DS4_N_EMBD;
    for (uint32_t il = c->layer_lo; il <= c->layer_hi; il++) {
        if (q4->be_on && q4->be_g[il] && !ds4_gpu_tensor_fill_f32(q4->be_g[il], 0.f, nbe)) return false;
        if (q4->gr_on && q4->gr_g[il] && !ds4_gpu_tensor_fill_f32(q4->gr_g[il], 0.f, nbe)) return false;
        if (q4->s_on && q4->s_g[il] && q4->s_K[il] &&
            !ds4_gpu_tensor_fill_f32(q4->s_g[il], 0.f, (uint64_t)DS4_N_EXPERT * q4->s_K[il])) return false;
        if (q4->rta_on && q4->rta_K[il]) {
            const uint64_t nA = (uint64_t)q4->rta_K[il] * DS4_N_EXPERT;
            const uint64_t nB = (uint64_t)q4->rta_K[il] * DS4_N_EMBD;
            if (!ds4_gpu_tensor_fill_f32(q4->rta_gA[il], 0.f, nA) ||
                !ds4_gpu_tensor_fill_f32(q4->rta_gB[il], 0.f, nB) ||
                !ds4_gpu_tensor_fill_f32(q4->rta_gb[il], 0.f, DS4_N_EXPERT)) return false;
        }
        if (q4->aa_on && q4->aa_K[il]) {
            const uint64_t nA = (uint64_t)q4->aa_K[il] * DS4_N_EMBD;
            const uint64_t nB = (uint64_t)q4->aa_K[il] * Q4RS_ATTN_IN;
            if (!ds4_gpu_tensor_fill_f32(q4->aa_gA[il], 0.f, nA) ||
                !ds4_gpu_tensor_fill_f32(q4->aa_gB[il], 0.f, nB)) return false;
        }
    }
    if (q4->ex_on) {
        const uint64_t nAB = (uint64_t)q4->ex_K * DS4_N_EMBD;
        if (!ds4_gpu_tensor_fill_f32(q4->ex_gdg, 0.f, DS4_N_EMBD) ||
            (nAB && (!ds4_gpu_tensor_fill_f32(q4->ex_gA, 0.f, nAB) ||
                     !ds4_gpu_tensor_fill_f32(q4->ex_gB, 0.f, nAB)))) return false;
    }
    return true;
}

bool rb_q4rs_step(rb_q4rs *q4, const pt_cfg *c, const pt_run *r, uint32_t step,
                  double *gn_be_out, double *gn_aa_out) {
    if (!q4 || !q4->on) return true;
    const float mult = q4rs_lr_mult(c, r, step);
    const uint32_t E = DS4_N_EMBD, NE = DS4_N_EXPERT;

    if (q4->moe_wd > 0.f) {
        const float wd_step = q4->moe_wd * (c->lr * mult);
        for (uint32_t il = c->layer_lo; il <= c->layer_hi; il++) {
            const uint32_t kl = r->st.ampK[il] ? r->st.ampK[il] : r->K;
            if (!kl || !r->st.ampA[il]) continue;
            const uint64_t nel = (uint64_t)kl * E;
            if (!ds4_gpu_bwd_clamp_pull_tensor(r->st.ampA[il], NULL, nel, wd_step, -1e6f, 1e6f) ||
                !ds4_gpu_bwd_clamp_pull_tensor(r->st.ampB[il], NULL, nel, wd_step, -1e6f, 1e6f))
                return false;
        }
    }

    if (q4->be_on) {
        const uint64_t nel = (uint64_t)NE * E;
        double ss = 0.0;
        for (uint32_t il = c->layer_lo; il <= c->layer_hi; il++) {
            double sq = 0.0;
            if (!ds4_gpu_bwd_sumsq_tensor(q4->be_g[il], nel, &sq)) return false;
            ss += sq;
        }
        const double gn = sqrt(ss);
        const float gs = (c->clip > 0.f && gn > (double)c->clip) ? (float)((double)c->clip / gn) : 1.0f;
        const float lr = q4->be_lr * mult, wd_step = q4->be_wd * lr;
        for (uint32_t il = c->layer_lo; il <= c->layer_hi; il++) {
            if (!ds4_gpu_bwd_adam_tensor(q4->be_p[il], q4->be_g[il], q4->be_m[il], q4->be_v[il],
                                         nel, lr, 0.9f, 0.999f, 1e-8f, gs, step) ||
                !ds4_gpu_bwd_clamp_pull_tensor(q4->be_p[il], NULL, nel, wd_step, -q4->be_clip, q4->be_clip) ||
                !ds4_gpu_qwen4_update_be_tensor(il, q4->be_p[il], NE, E))
                return false;
        }
        if (gn_be_out) *gn_be_out = gn;
    }

    if (q4->gr_on) {
        const uint64_t nel = (uint64_t)NE * E;
        double ss = 0.0;
        for (uint32_t il = c->layer_lo; il <= c->layer_hi; il++) {
            double sq = 0.0;
            if (!ds4_gpu_bwd_sumsq_tensor(q4->gr_g[il], nel, &sq)) return false;
            ss += sq;
        }
        const double gn = sqrt(ss);
        const float gs = (c->clip > 0.f && gn > (double)c->clip) ? (float)((double)c->clip / gn) : 1.0f;
        const float lr = q4->gr_lr * mult, wd_step = q4->gr_wd * lr;
        for (uint32_t il = c->layer_lo; il <= c->layer_hi; il++) {
            if (!ds4_gpu_bwd_adam_tensor(q4->gr_p[il], q4->gr_g[il], q4->gr_m[il], q4->gr_v[il],
                                         nel, lr, 0.9f, 0.999f, 1e-8f, gs, step) ||
                !ds4_gpu_bwd_clamp_pull_tensor(q4->gr_p[il], q4->gr_one, nel, wd_step, q4->gr_lo, q4->gr_hi) ||
                !ds4_gpu_v41_update_gr_tensor(il, q4->gr_p[il], NE, E))
                return false;
        }
        if (gn_be_out && !q4->be_on) *gn_be_out = gn;
    }

    if (q4->s_on) {
        double ss = 0.0;
        for (uint32_t il = c->layer_lo; il <= c->layer_hi; il++) {
            if (!r->st.ampS[il] || !q4->s_g[il] || !q4->s_K[il]) continue;
            double sq = 0.0;
            if (!ds4_gpu_bwd_sumsq_tensor(q4->s_g[il], (uint64_t)NE * q4->s_K[il], &sq)) return false;
            ss += sq;
        }
        const double gn = sqrt(ss);
        const float gs = (c->clip > 0.f && gn > (double)c->clip) ? (float)((double)c->clip / gn) : 1.0f;
        const float lr = q4->s_lr * mult, wd_step = q4->s_wd * lr;
        for (uint32_t il = c->layer_lo; il <= c->layer_hi; il++) {
            if (!r->st.ampS[il] || !q4->s_g[il] || !q4->s_K[il]) continue;
            const uint64_t nel = (uint64_t)NE * q4->s_K[il];
            if (!ds4_gpu_bwd_adam_tensor(r->st.ampS[il], q4->s_g[il], q4->s_m[il], q4->s_v[il],
                                         nel, lr, 0.9f, 0.999f, 1e-8f, gs, step) ||
                !ds4_gpu_bwd_clamp_pull_tensor(r->st.ampS[il], NULL, nel, wd_step, -q4->s_clip, q4->s_clip))
                return false;
        }
    }

    if (q4->rta_on) {
        double ss = 0.0;
        for (uint32_t il = c->layer_lo; il <= c->layer_hi; il++) {
            const uint32_t kr = q4->rta_K[il];
            if (!kr) continue;
            double sa = 0.0, sb = 0.0, sc = 0.0;
            if (!ds4_gpu_bwd_sumsq_tensor(q4->rta_gA[il], (uint64_t)kr * NE, &sa) ||
                !ds4_gpu_bwd_sumsq_tensor(q4->rta_gB[il], (uint64_t)kr * E,  &sb) ||
                !ds4_gpu_bwd_sumsq_tensor(q4->rta_gb[il], (uint64_t)NE,      &sc)) return false;
            ss += sa + sb + sc;
        }
        const double gn = sqrt(ss);
        const float gs = (c->clip > 0.f && gn > (double)c->clip) ? (float)((double)c->clip / gn) : 1.0f;
        const float lr = q4->rta_lr * mult, wd_step = q4->rta_wd * lr;
        for (uint32_t il = c->layer_lo; il <= c->layer_hi; il++) {
            const uint32_t kr = q4->rta_K[il];
            if (!kr) continue;
            const uint64_t nA = (uint64_t)kr * NE, nB = (uint64_t)kr * E, nb = NE;
            if (!ds4_gpu_bwd_adam_tensor(q4->rta_A[il], q4->rta_gA[il], q4->rta_mA[il], q4->rta_vA[il],
                                         nA, lr, 0.9f, 0.999f, 1e-8f, gs, step) ||
                !ds4_gpu_bwd_adam_tensor(q4->rta_B[il], q4->rta_gB[il], q4->rta_mB[il], q4->rta_vB[il],
                                         nB, lr, 0.9f, 0.999f, 1e-8f, gs, step) ||
                !ds4_gpu_bwd_adam_tensor(q4->rta_b[il], q4->rta_gb[il], q4->rta_mb[il], q4->rta_vb[il],
                                         nb, lr, 0.9f, 0.999f, 1e-8f, gs, step))
                return false;
            if (wd_step > 0.f) {
                if (!ds4_gpu_bwd_clamp_pull_tensor(q4->rta_A[il], NULL, nA, wd_step, -1e6f, 1e6f) ||
                    !ds4_gpu_bwd_clamp_pull_tensor(q4->rta_B[il], NULL, nB, wd_step, -1e6f, 1e6f))
                    return false;
            }
            if (!ds4_gpu_bwd_clamp_pull_tensor(q4->rta_b[il], NULL, nb, wd_step, -q4->rta_bclip, q4->rta_bclip) ||
                !ds4_gpu_qwen4_update_rt_amp_tensors(il, q4->rta_A[il], q4->rta_B[il], q4->rta_b[il], E, NE, kr))
                return false;
        }
    }

    if (q4->aa_on) {
        double ss = 0.0;
        for (uint32_t il = c->layer_lo; il <= c->layer_hi; il++) {
            const uint32_t ka = q4->aa_K[il];
            if (!ka) continue;
            double sa = 0.0, sb = 0.0;
            if (!ds4_gpu_bwd_sumsq_tensor(q4->aa_gA[il], (uint64_t)ka * E, &sa) ||
                !ds4_gpu_bwd_sumsq_tensor(q4->aa_gB[il], (uint64_t)ka * Q4RS_ATTN_IN, &sb)) return false;
            ss += sa + sb;
        }
        const double gn = sqrt(ss);
        const float gs = (c->clip > 0.f && gn > (double)c->clip) ? (float)((double)c->clip / gn) : 1.0f;
        const float lr = q4->aa_lr * mult, wd_step = q4->aa_wd * lr;
        for (uint32_t il = c->layer_lo; il <= c->layer_hi; il++) {
            const uint32_t ka = q4->aa_K[il];
            if (!ka) continue;
            const uint64_t nA = (uint64_t)ka * E, nB = (uint64_t)ka * Q4RS_ATTN_IN;
            if (!ds4_gpu_bwd_adam_tensor(q4->aa_A[il], q4->aa_gA[il], q4->aa_mA[il], q4->aa_vA[il],
                                         nA, lr, 0.9f, 0.999f, 1e-8f, gs, step) ||
                !ds4_gpu_bwd_adam_tensor(q4->aa_B[il], q4->aa_gB[il], q4->aa_mB[il], q4->aa_vB[il],
                                         nB, lr, 0.9f, 0.999f, 1e-8f, gs, step))
                return false;
            if (wd_step > 0.f) {
                if (!ds4_gpu_bwd_clamp_pull_tensor(q4->aa_A[il], NULL, nA, wd_step, -1e6f, 1e6f) ||
                    !ds4_gpu_bwd_clamp_pull_tensor(q4->aa_B[il], NULL, nB, wd_step, -1e6f, 1e6f))
                    return false;
            }
            if (!ds4_gpu_qwen4_update_attn_amp_tensors(il, q4->aa_A[il], q4->aa_B[il], Q4RS_ATTN_IN, E, ka))
                return false;
        }
        if (gn_aa_out) *gn_aa_out = gn;
    }

    if (q4->ex_on) {
        const uint64_t nAB = (uint64_t)q4->ex_K * E;
        double sd = 0.0, sa = 0.0, sb = 0.0;
        if (!ds4_gpu_bwd_sumsq_tensor(q4->ex_gdg, E, &sd) ||
            (nAB && (!ds4_gpu_bwd_sumsq_tensor(q4->ex_gA, nAB, &sa) ||
                     !ds4_gpu_bwd_sumsq_tensor(q4->ex_gB, nAB, &sb)))) return false;
        const double gn = sqrt(sd + sa + sb);
        const float gs = (c->clip > 0.f && gn > (double)c->clip) ? (float)((double)c->clip / gn) : 1.0f;
        const float lr = q4->ex_lr * mult, wd_step = q4->ex_wd * lr;
        if (!ds4_gpu_bwd_adam_tensor(q4->ex_dg, q4->ex_gdg, q4->ex_mdg, q4->ex_vdg,
                                     E, lr, 0.9f, 0.999f, 1e-8f, gs, step) ||
            !ds4_gpu_bwd_clamp_pull_tensor(q4->ex_dg, NULL, E, wd_step, -q4->ex_dclip, q4->ex_dclip))
            return false;
        if (nAB) {
            if (!ds4_gpu_bwd_adam_tensor(q4->ex_A, q4->ex_gA, q4->ex_mA, q4->ex_vA,
                                         nAB, lr, 0.9f, 0.999f, 1e-8f, gs, step) ||
                !ds4_gpu_bwd_adam_tensor(q4->ex_B, q4->ex_gB, q4->ex_mB, q4->ex_vB,
                                         nAB, lr, 0.9f, 0.999f, 1e-8f, gs, step))
                return false;
            if (wd_step > 0.f) {
                if (!ds4_gpu_bwd_clamp_pull_tensor(q4->ex_A, NULL, nAB, wd_step, -1e6f, 1e6f) ||
                    !ds4_gpu_bwd_clamp_pull_tensor(q4->ex_B, NULL, nAB, wd_step, -1e6f, 1e6f))
                    return false;
            }
        }
        if (!ds4_gpu_qwen4_update_exit_amp_tensors(q4->ex_dg, q4->ex_A, q4->ex_B, E, q4->ex_K))
            return false;
    }
    return true;
}

bool rb_q4rs_save(const rb_q4rs *q4, const pt_cfg *c, const pt_run *r, const char *path, bool fp4) {
    if (!q4 || !q4->on || !path || !path[0]) return false;
    const uint32_t NL = DS4_N_LAYER, E = DS4_N_EMBD, NE = DS4_N_EXPERT;
    const bool use_v2 = (q4->gr_on || q4->s_on || q4->rta_on || q4->ex_on);
    q4rs_hdr h;
    memset(&h, 0, sizeof h);
    h.magic = Q4RS_MAGIC;
    h.ver = use_v2 ? Q4RS_VER2 : Q4RS_VER;
    h.n_layer = NL;
    h.n_embd = E;
    h.n_expert = NE;
    h.attn_in = Q4RS_ATTN_IN;
    h.flags = Q4RS_FLAG_MOE_AMP | (q4->be_on ? Q4RS_FLAG_BE : 0u) |
              (q4->aa_on ? Q4RS_FLAG_ATTN_AMP : 0u) | (fp4 ? Q4RS_FLAG_FP4X32 : 0u) |
              (q4->gr_on ? Q4RS_FLAG_GR : 0u) | (q4->s_on ? Q4RS_FLAG_ROUTE_S : 0u) |
              (q4->rta_on ? Q4RS_FLAG_RT_AMP : 0u) | (q4->ex_on ? Q4RS_FLAG_EXIT_AMP : 0u);
    h.exit_K = q4->ex_on ? q4->ex_K : 0u;

    uint16_t moe_K[DS4_MAX_LAYER] = {0}, attn_K[DS4_MAX_LAYER] = {0}, rt_K[DS4_MAX_LAYER] = {0};
    uint8_t  has_be[DS4_MAX_LAYER] = {0}, has_gr[DS4_MAX_LAYER] = {0}, has_s[DS4_MAX_LAYER] = {0};
    size_t max_nel = (size_t)NE * E;
    for (uint32_t il = c->layer_lo; il <= c->layer_hi && il < NL; il++) {
        const uint32_t km = r->st.ampA[il] ? (r->st.ampK[il] ? r->st.ampK[il] : r->K) : 0u;
        moe_K[il] = (uint16_t)km;
        if (q4->be_on && q4->be_p[il]) has_be[il] = 1u;
        if (q4->aa_on && q4->aa_K[il] && q4->aa_A[il]) attn_K[il] = (uint16_t)q4->aa_K[il];
        if (q4->gr_on && q4->gr_p[il]) has_gr[il] = 1u;
        if (q4->s_on && km > 0u && r->st.ampS[il]) has_s[il] = 1u;
        if (q4->rta_on && q4->rta_K[il] && q4->rta_A[il]) rt_K[il] = (uint16_t)q4->rta_K[il];
        const size_t nm = (size_t)km * E, na = (size_t)attn_K[il] * Q4RS_ATTN_IN;
        const size_t nr = (size_t)rt_K[il] * E, ns = (size_t)NE * km;
        if (nm > max_nel) max_nel = nm;
        if (na > max_nel) max_nel = na;
        if (nr > max_nel) max_nel = nr;
        if (ns > max_nel) max_nel = ns;
    }
    if (q4->ex_on && (size_t)q4->ex_K * E > max_nel) max_nel = (size_t)q4->ex_K * E;

    FILE *f = fopen(path, "wb");
    if (!f) { fprintf(stderr, "ds4: [Q4RS] 写不了 %s\n", path); return false; }
    bool ok = fwrite(&h, sizeof h, 1, f) == 1 &&
              fwrite(moe_K, 2, NL, f) == NL &&
              fwrite(attn_K, 2, NL, f) == NL &&
              fwrite(has_be, 1, NL, f) == NL &&
              (!use_v2 || (fwrite(has_gr, 1, NL, f) == NL &&
                           fwrite(has_s,  1, NL, f) == NL &&
                           fwrite(rt_K,   2, NL, f) == NL));

    float *buf = xmalloc(max_nel * 4u);
    uint8_t *pk = fp4 ? xmalloc((max_nel / 32u + 1u) * 17u) : NULL;
    double gr_rms = 0.0, s_rms = 0.0, rt_b_rms = 0.0;
    uint64_t gr_cnt = 0, s_cnt = 0, rt_b_cnt = 0;
    for (uint32_t il = 0; ok && il < NL; il++) {
        if (moe_K[il] > 0u) {
            const size_t nel = (size_t)moe_K[il] * E;
            ok = ds4_gpu_tensor_read(r->st.ampA[il], 0, buf, (uint64_t)nel * 4u) &&
                 q4rs_write_tensor(f, fp4, nel, buf, pk) &&
                 ds4_gpu_tensor_read(r->st.ampB[il], 0, buf, (uint64_t)nel * 4u) &&
                 q4rs_write_tensor(f, fp4, nel, buf, pk);
        }
        if (ok && has_be[il]) {
            const size_t nel = (size_t)NE * E;
            ok = ds4_gpu_tensor_read(q4->be_p[il], 0, buf, (uint64_t)nel * 4u) &&
                 q4rs_write_tensor(f, fp4, nel, buf, pk);
        }
        if (ok && attn_K[il] > 0u) {
            const size_t nA = (size_t)attn_K[il] * E, nB = (size_t)attn_K[il] * Q4RS_ATTN_IN;
            ok = ds4_gpu_tensor_read(q4->aa_A[il], 0, buf, (uint64_t)nA * 4u) &&
                 q4rs_write_tensor(f, fp4, nA, buf, pk) &&
                 ds4_gpu_tensor_read(q4->aa_B[il], 0, buf, (uint64_t)nB * 4u) &&
                 q4rs_write_tensor(f, fp4, nB, buf, pk);
        }
        if (ok && use_v2 && has_gr[il]) {
            const size_t nel = (size_t)NE * E;
            ok = ds4_gpu_tensor_read(q4->gr_p[il], 0, buf, (uint64_t)nel * 4u);
            if (ok) {
                for (size_t t = 0; t < nel; t++) { buf[t] -= 1.0f; gr_rms += (double)buf[t] * (double)buf[t]; }
                gr_cnt += nel;
                ok = q4rs_write_tensor(f, fp4, nel, buf, pk);
            }
        }
        if (ok && use_v2 && has_s[il]) {
            const size_t nel = (size_t)NE * moe_K[il];
            ok = ds4_gpu_tensor_read(r->st.ampS[il], 0, buf, (uint64_t)nel * 4u);
            if (ok) {
                for (size_t t = 0; t < nel; t++) s_rms += (double)buf[t] * (double)buf[t];
                s_cnt += nel;
                ok = q4rs_write_tensor(f, fp4, nel, buf, pk);
            }
        }
        if (ok && use_v2 && rt_K[il] > 0u) {
            const size_t nA = (size_t)rt_K[il] * NE, nB = (size_t)rt_K[il] * E, nb = NE;
            ok = ds4_gpu_tensor_read(q4->rta_A[il], 0, buf, (uint64_t)nA * 4u) &&
                 q4rs_write_tensor(f, fp4, nA, buf, pk) &&
                 ds4_gpu_tensor_read(q4->rta_B[il], 0, buf, (uint64_t)nB * 4u) &&
                 q4rs_write_tensor(f, fp4, nB, buf, pk) &&
                 ds4_gpu_tensor_read(q4->rta_b[il], 0, buf, (uint64_t)nb * 4u);
            if (ok) {
                for (size_t t = 0; t < nb; t++) rt_b_rms += (double)buf[t] * (double)buf[t];
                rt_b_cnt += nb;
                ok = q4rs_write_tensor(f, fp4, nb, buf, pk);
            }
        }
    }
    if (ok && use_v2 && q4->ex_on) {
        const size_t nAB = (size_t)q4->ex_K * E;
        ok = ds4_gpu_tensor_read(q4->ex_dg, 0, buf, (uint64_t)E * 4u) &&
             q4rs_write_tensor(f, fp4, E, buf, pk);
        if (ok && nAB)
            ok = ds4_gpu_tensor_read(q4->ex_A, 0, buf, (uint64_t)nAB * 4u) &&
                 q4rs_write_tensor(f, fp4, nAB, buf, pk) &&
                 ds4_gpu_tensor_read(q4->ex_B, 0, buf, (uint64_t)nAB * 4u) &&
                 q4rs_write_tensor(f, fp4, nAB, buf, pk);
    }
    const long fsz = ftell(f);
    if (fclose(f) != 0) ok = false;
    free(buf); free(pk);
    if (ok) {
        fprintf(stderr, "ds4: [Q4RS] 已落盘单文件侧车 %s (v%u, %.2f MB, %s | gr-1 rms=%.4f | S rms=%.4f | rtb rms=%.4f)\n",
                path, h.ver, (double)fsz / 1e6, fp4 ? "fp4x32" : "f32",
                gr_cnt ? sqrt(gr_rms / (double)gr_cnt) : 0.0,
                s_cnt ? sqrt(s_rms / (double)s_cnt) : 0.0,
                rt_b_cnt ? sqrt(rt_b_rms / (double)rt_b_cnt) : 0.0);
    } else {
        fprintf(stderr, "ds4: [Q4RS] 落盘 %s 失败\n", path);
    }
    return ok;
}

/* sync_kind: 0=direct(ampA/B/S), 1=be, 2=attn, 3=gr, 4=rt_amp, 5=exit_amp */
static bool q4rs_gc_sync(int sync_kind, uint32_t il, rb_q4rs *q4) {
    if (sync_kind == 1) return ds4_gpu_qwen4_update_be_tensor(il, q4->be_p[il], DS4_N_EXPERT, DS4_N_EMBD) != 0;
    if (sync_kind == 2) return ds4_gpu_qwen4_update_attn_amp_tensors(il, q4->aa_A[il], q4->aa_B[il], Q4RS_ATTN_IN, DS4_N_EMBD, q4->aa_K[il]) != 0;
    if (sync_kind == 3) return ds4_gpu_v41_update_gr_tensor(il, q4->gr_p[il], DS4_N_EXPERT, DS4_N_EMBD) != 0;
    if (sync_kind == 4) return ds4_gpu_qwen4_update_rt_amp_tensors(il, q4->rta_A[il], q4->rta_B[il], q4->rta_b[il], DS4_N_EMBD, DS4_N_EXPERT, q4->rta_K[il]) != 0;
    if (sync_kind == 5) return ds4_gpu_qwen4_update_exit_amp_tensors(q4->ex_dg, q4->ex_A, q4->ex_B, DS4_N_EMBD, q4->ex_K) != 0;
    return true;
}

static bool q4rs_gc_param(const char *tag, uint32_t il, ds4_gpu_tensor *P, ds4_gpu_tensor *G, uint64_t nel,
                          int sync_kind, rb_q4rs *q4, double norm, pt_run *r, rb_eval_fn fn, void *ctx) {
    double ss = 0.0;
    if (!ds4_gpu_bwd_sumsq_tensor(G, nel, &ss)) return false;
    const double gn = sqrt(ss);
    if (gn <= 1e-12) { fprintf(stderr, "ds4: [Q4RS 梯度检查] %s L%02u |g|=%g, 跳过\n", tag, il, gn); return true; }
    bool ok = true;
    ds4_gpu_tensor *D = v41_alloc(nel * 4u, &ok);
    if (ok) ok = ds4_gpu_tensor_fill_f32(D, 0.f, nel) && ds4_gpu_bwd_axpy_tensor(D, G, (float)(1.0 / gn), nel);
    const float eps[3] = { 1e-2f, 5e-2f, 2e-1f };
    r->save.replay = 1;
    for (int q = 0; ok && q < 3; q++) {
        double lp = 0.0, lm = 0.0; uint32_t nt = 0;
        ok = ds4_gpu_bwd_axpy_tensor(P, D, eps[q], nel) && q4rs_gc_sync(sync_kind, il, q4) && fn(ctx, 0, &lp, &nt);
        if (ok) ok = ds4_gpu_bwd_axpy_tensor(P, D, -2.f * eps[q], nel) && q4rs_gc_sync(sync_kind, il, q4) && fn(ctx, 0, &lm, &nt);
        if (ok) ok = ds4_gpu_bwd_axpy_tensor(P, D, eps[q], nel) && q4rs_gc_sync(sync_kind, il, q4);
        const double fd = (lp - lm) * norm / (2.0 * eps[q]);
        fprintf(stderr, "ds4: [Q4RS 梯度检查] %s L%02u ε=%.0e: fd=%.6g / bwd=%.6g = %.4f\n",
                tag, il, (double)eps[q], fd, gn, fd / gn);
    }
    r->save.replay = 0;
    if (D) ds4_gpu_tensor_free(D);
    return ok;
}

bool rb_q4rs_gradcheck(rb_q4rs *q4, const pt_cfg *c, pt_run *r, rb_eval_fn fn, void *ctx) {
    if (!q4 || !q4->on) return false;
    const uint32_t E = DS4_N_EMBD, NE = DS4_N_EXPERT;
    const uint32_t ls[3] = { c->layer_lo, (c->layer_lo + c->layer_hi) / 2u, c->layer_hi };
    const uint32_t lmid = ls[1];

    float *sv_ampA = NULL, *sv_S = NULL, *sv_be = NULL, *sv_gr = NULL;
    float *sv_aaA = NULL, *sv_rtA = NULL, *sv_rtb = NULL, *sv_exdg = NULL, *sv_exA = NULL;
    const uint32_t km_mid = r->st.ampK[lmid] ? r->st.ampK[lmid] : r->K;
    const uint64_t n_amp_mid = (uint64_t)km_mid * E;
    const uint64_t n_s_mid   = (uint64_t)NE * km_mid;
    const uint64_t n_be      = (uint64_t)NE * E;
    const uint64_t n_aaA_mid = q4->aa_on ? (uint64_t)q4->aa_K[lmid] * E : 0u;
    const uint64_t n_rtA_mid = q4->rta_on ? (uint64_t)q4->rta_K[lmid] * NE : 0u;
    const uint64_t n_exA     = q4->ex_on ? (uint64_t)q4->ex_K * E : 0u;
    bool ok = true;
    q4rs_rng = 0x123456789ABCDEF0ull;
    if (r->st.ampA[lmid] && km_mid > 0u) {
        sv_ampA = xmalloc((size_t)n_amp_mid * 4u);
        float *tmp = xmalloc((size_t)n_amp_mid * 4u);
        for (uint64_t t = 0; t < n_amp_mid; t++) tmp[t] = (float)(q4rs_randn() * 5e-3);
        ok = ds4_gpu_tensor_read(r->st.ampA[lmid], 0, sv_ampA, n_amp_mid * 4u) &&
             ds4_gpu_tensor_write(r->st.ampA[lmid], 0, tmp, n_amp_mid * 4u);
        free(tmp);
    }
    if (ok && q4->s_on && r->st.ampS[lmid] && n_s_mid > 0u) {
        sv_S = xmalloc((size_t)n_s_mid * 4u);
        float *tmp = xmalloc((size_t)n_s_mid * 4u);
        for (uint64_t t = 0; t < n_s_mid; t++) tmp[t] = (float)(q4rs_randn() * 5e-2);
        ok = ds4_gpu_tensor_read(r->st.ampS[lmid], 0, sv_S, n_s_mid * 4u) &&
             ds4_gpu_tensor_write(r->st.ampS[lmid], 0, tmp, n_s_mid * 4u);
        free(tmp);
    }
    if (ok && q4->be_on && q4->be_p[lmid]) {
        sv_be = xmalloc((size_t)n_be * 4u);
        float *tmp = xmalloc((size_t)n_be * 4u);
        for (uint64_t t = 0; t < n_be; t++) tmp[t] = (float)(q4rs_randn() * 2e-2);
        ok = ds4_gpu_tensor_read(q4->be_p[lmid], 0, sv_be, n_be * 4u) &&
             ds4_gpu_tensor_write(q4->be_p[lmid], 0, tmp, n_be * 4u) && q4rs_gc_sync(1, lmid, q4);
        free(tmp);
    }
    if (ok && q4->gr_on && q4->gr_p[lmid]) {
        sv_gr = xmalloc((size_t)n_be * 4u);
        float *tmp = xmalloc((size_t)n_be * 4u);
        for (uint64_t t = 0; t < n_be; t++) tmp[t] = 1.0f + (float)(q4rs_randn() * 3e-2);
        ok = ds4_gpu_tensor_read(q4->gr_p[lmid], 0, sv_gr, n_be * 4u) &&
             ds4_gpu_tensor_write(q4->gr_p[lmid], 0, tmp, n_be * 4u) && q4rs_gc_sync(3, lmid, q4);
        free(tmp);
    }
    if (ok && q4->rta_on && q4->rta_A[lmid] && n_rtA_mid > 0u) {
        sv_rtA = xmalloc((size_t)n_rtA_mid * 4u);
        sv_rtb = xmalloc((size_t)NE * 4u);
        float *tmp = xmalloc((size_t)n_rtA_mid * 4u), *tb = xmalloc((size_t)NE * 4u);
        for (uint64_t t = 0; t < n_rtA_mid; t++) tmp[t] = (float)(q4rs_randn() * 1e-2);
        for (uint64_t t = 0; t < NE; t++) tb[t] = (float)(q4rs_randn() * 2e-2);
        ok = ds4_gpu_tensor_read(q4->rta_A[lmid], 0, sv_rtA, n_rtA_mid * 4u) &&
             ds4_gpu_tensor_read(q4->rta_b[lmid], 0, sv_rtb, (uint64_t)NE * 4u) &&
             ds4_gpu_tensor_write(q4->rta_A[lmid], 0, tmp, n_rtA_mid * 4u) &&
             ds4_gpu_tensor_write(q4->rta_b[lmid], 0, tb, (uint64_t)NE * 4u) && q4rs_gc_sync(4, lmid, q4);
        free(tmp); free(tb);
    }
    if (ok && q4->aa_on && q4->aa_A[lmid] && n_aaA_mid > 0u) {
        sv_aaA = xmalloc((size_t)n_aaA_mid * 4u);
        float *tmp = xmalloc((size_t)n_aaA_mid * 4u);
        for (uint64_t t = 0; t < n_aaA_mid; t++) tmp[t] = (float)(q4rs_randn() * 5e-3);
        ok = ds4_gpu_tensor_read(q4->aa_A[lmid], 0, sv_aaA, n_aaA_mid * 4u) &&
             ds4_gpu_tensor_write(q4->aa_A[lmid], 0, tmp, n_aaA_mid * 4u) && q4rs_gc_sync(2, lmid, q4);
        free(tmp);
    }
    if (ok && q4->ex_on) {
        sv_exdg = xmalloc((size_t)E * 4u);
        float *td = xmalloc((size_t)E * 4u);
        for (uint64_t t = 0; t < E; t++) td[t] = (float)(q4rs_randn() * 2e-2);
        ok = ds4_gpu_tensor_read(q4->ex_dg, 0, sv_exdg, (uint64_t)E * 4u) &&
             ds4_gpu_tensor_write(q4->ex_dg, 0, td, (uint64_t)E * 4u);
        free(td);
        if (ok && n_exA > 0u) {
            sv_exA = xmalloc((size_t)n_exA * 4u);
            float *ta = xmalloc((size_t)n_exA * 4u);
            for (uint64_t t = 0; t < n_exA; t++) ta[t] = (float)(q4rs_randn() * 5e-3);
            ok = ds4_gpu_tensor_read(q4->ex_A, 0, sv_exA, n_exA * 4u) &&
                 ds4_gpu_tensor_write(q4->ex_A, 0, ta, n_exA * 4u);
            free(ta);
        }
        if (ok) ok = q4rs_gc_sync(5, 0, q4);
    }

    for (uint32_t il = c->layer_lo; ok && il <= c->layer_hi; il++) {
        const uint32_t km = r->st.ampK[il] ? r->st.ampK[il] : r->K;
        if (km && r->gA[il])
            ok = ds4_gpu_tensor_fill_f32(r->gA[il], 0.f, (uint64_t)km * E) &&
                 ds4_gpu_tensor_fill_f32(r->gB[il], 0.f, (uint64_t)km * E);
    }
    if (ok) ok = rb_q4rs_zero(q4, c);

    double l0 = 0.0; uint32_t nt = 0;
    if (ok) ok = fn(ctx, 1, &l0, &nt) && nt > 0u;
    const double norm = nt ? (1.0 / ((double)nt * (double)c->batch)) : 1.0;

    for (int i = 0; ok && i < 3; i++) {
        const uint32_t il = ls[i];
        const uint32_t km = r->st.ampK[il] ? r->st.ampK[il] : r->K;
        if (km && r->st.ampA[il])
            ok = q4rs_gc_param("ampA", il, r->st.ampA[il], r->gA[il], (uint64_t)km * E, 0, q4, norm, r, fn, ctx);
        if (ok && il == lmid && km && r->st.ampB[il])
            ok = q4rs_gc_param("ampB", il, r->st.ampB[il], r->gB[il], (uint64_t)km * E, 0, q4, norm, r, fn, ctx);
        if (ok && q4->s_on && r->st.ampS[il] && il == lmid)
            ok = q4rs_gc_param("ampS", il, r->st.ampS[il], q4->s_g[il], (uint64_t)NE * km, 0, q4, norm, r, fn, ctx);
        if (ok && q4->gr_on && q4->gr_p[il])
            ok = q4rs_gc_param("gr  ", il, q4->gr_p[il], q4->gr_g[il], n_be, 3, q4, norm, r, fn, ctx);
        if (ok && q4->be_on && q4->be_p[il])
            ok = q4rs_gc_param("b[e]", il, q4->be_p[il], q4->be_g[il], n_be, 1, q4, norm, r, fn, ctx);
        if (ok && q4->rta_on && q4->rta_K[il]) {
            ok = q4rs_gc_param("rtA ", il, q4->rta_A[il], q4->rta_gA[il], (uint64_t)q4->rta_K[il] * NE, 4, q4, norm, r, fn, ctx);
            if (ok && il == lmid)
                ok = q4rs_gc_param("rtB ", il, q4->rta_B[il], q4->rta_gB[il], (uint64_t)q4->rta_K[il] * E, 4, q4, norm, r, fn, ctx);
            if (ok)
                ok = q4rs_gc_param("rtb ", il, q4->rta_b[il], q4->rta_gb[il], (uint64_t)NE, 4, q4, norm, r, fn, ctx);
        }
        if (ok && q4->aa_on && q4->aa_K[il]) {
            ok = q4rs_gc_param("aaA ", il, q4->aa_A[il], q4->aa_gA[il], (uint64_t)q4->aa_K[il] * E, 2, q4, norm, r, fn, ctx);
            if (ok && il == lmid)
                ok = q4rs_gc_param("aaB ", il, q4->aa_B[il], q4->aa_gB[il], (uint64_t)q4->aa_K[il] * Q4RS_ATTN_IN, 2, q4, norm, r, fn, ctx);
        }
    }
    if (ok && q4->ex_on) {
        ok = q4rs_gc_param("exdg", 99, q4->ex_dg, q4->ex_gdg, E, 5, q4, norm, r, fn, ctx);
        if (ok && n_exA)
            ok = q4rs_gc_param("exA ", 99, q4->ex_A, q4->ex_gA, n_exA, 5, q4, norm, r, fn, ctx) &&
                 q4rs_gc_param("exB ", 99, q4->ex_B, q4->ex_gB, n_exA, 5, q4, norm, r, fn, ctx);
    }

    if (sv_ampA) { ok = ds4_gpu_tensor_write(r->st.ampA[lmid], 0, sv_ampA, n_amp_mid * 4u) && ok; free(sv_ampA); }
    if (sv_S)    { ok = ds4_gpu_tensor_write(r->st.ampS[lmid], 0, sv_S, n_s_mid * 4u) && ok; free(sv_S); }
    if (sv_be)   { ok = ds4_gpu_tensor_write(q4->be_p[lmid], 0, sv_be, n_be * 4u) && q4rs_gc_sync(1, lmid, q4) && ok; free(sv_be); }
    if (sv_gr)   { ok = ds4_gpu_tensor_write(q4->gr_p[lmid], 0, sv_gr, n_be * 4u) && q4rs_gc_sync(3, lmid, q4) && ok; free(sv_gr); }
    if (sv_rtA)  {
        ok = ds4_gpu_tensor_write(q4->rta_A[lmid], 0, sv_rtA, n_rtA_mid * 4u) &&
             ds4_gpu_tensor_write(q4->rta_b[lmid], 0, sv_rtb, (uint64_t)NE * 4u) && q4rs_gc_sync(4, lmid, q4) && ok;
        free(sv_rtA); free(sv_rtb);
    }
    if (sv_aaA)  { ok = ds4_gpu_tensor_write(q4->aa_A[lmid], 0, sv_aaA, n_aaA_mid * 4u) && q4rs_gc_sync(2, lmid, q4) && ok; free(sv_aaA); }
    if (sv_exdg) {
        ok = ds4_gpu_tensor_write(q4->ex_dg, 0, sv_exdg, (uint64_t)E * 4u) &&
             (!sv_exA || ds4_gpu_tensor_write(q4->ex_A, 0, sv_exA, n_exA * 4u)) && q4rs_gc_sync(5, 0, q4) && ok;
        free(sv_exdg); free(sv_exA);
    }
    for (uint32_t il = c->layer_lo; ok && il <= c->layer_hi; il++) {
        const uint32_t km = r->st.ampK[il] ? r->st.ampK[il] : r->K;
        if (km && r->gA[il])
            ok = ds4_gpu_tensor_fill_f32(r->gA[il], 0.f, (uint64_t)km * E) &&
                 ds4_gpu_tensor_fill_f32(r->gB[il], 0.f, (uint64_t)km * E);
    }
    if (ok) ok = rb_q4rs_zero(q4, c);
    return ok;
}

void rb_q4rs_free(rb_q4rs *q4) {
    if (!q4) return;
    (void)ds4_gpu_qwen4_bwd_be_bind(UINT32_MAX, NULL);
    (void)ds4_gpu_qwen4_bwd_gr_bind(UINT32_MAX, NULL);
    (void)ds4_gpu_qwen4_bwd_amp_s_bind(UINT32_MAX, NULL);
    (void)ds4_gpu_qwen4_bwd_rt_amp_bind(UINT32_MAX, NULL, NULL, NULL);
    (void)ds4_gpu_qwen4_bwd_attn_amp_bind(UINT32_MAX, NULL, NULL);
    (void)ds4_gpu_qwen4_bwd_exit_amp_bind(NULL, NULL, NULL);
    (void)ds4_gpu_qwen4_set_be_override(UINT32_MAX, NULL, 0, 0);
    (void)ds4_gpu_qwen4_set_attn_amp(UINT32_MAX, NULL, NULL, 0, 0, 0);
    (void)ds4_gpu_qwen4_set_rt_amp(UINT32_MAX, NULL, NULL, NULL, 0, 0, 0);
    (void)ds4_gpu_qwen4_set_exit_amp(NULL, NULL, NULL, 0, 0);
    for (uint32_t il = 0; il < DS4_MAX_LAYER; il++) {
        if (q4->gr_on && il < DS4_N_LAYER) (void)ds4_gpu_v41_set_gr_override(il, NULL, 0, 0);
        ds4_gpu_tensor **pl[] = {
            &q4->be_p[il], &q4->be_g[il], &q4->be_m[il], &q4->be_v[il],
            &q4->gr_p[il], &q4->gr_g[il], &q4->gr_m[il], &q4->gr_v[il],
            &q4->s_g[il],  &q4->s_m[il],  &q4->s_v[il],
            &q4->rta_A[il],  &q4->rta_B[il],  &q4->rta_b[il],
            &q4->rta_gA[il], &q4->rta_gB[il], &q4->rta_gb[il],
            &q4->rta_mA[il], &q4->rta_vA[il], &q4->rta_mB[il], &q4->rta_vB[il], &q4->rta_mb[il], &q4->rta_vb[il],
            &q4->aa_A[il], &q4->aa_B[il], &q4->aa_gA[il], &q4->aa_gB[il],
            &q4->aa_mA[il], &q4->aa_vA[il], &q4->aa_mB[il], &q4->aa_vB[il],
        };
        for (size_t i = 0; i < sizeof pl / sizeof pl[0]; i++)
            if (*pl[i]) { ds4_gpu_tensor_free(*pl[i]); *pl[i] = NULL; }
    }
    ds4_gpu_tensor **ex[] = {
        &q4->gr_one, &q4->ex_dg, &q4->ex_A, &q4->ex_B, &q4->ex_gdg, &q4->ex_gA, &q4->ex_gB,
        &q4->ex_mdg, &q4->ex_vdg, &q4->ex_mA, &q4->ex_vA, &q4->ex_mB, &q4->ex_vB,
        &q4->rt_ids_dev, &q4->rt_p16_dev,
    };
    for (size_t i = 0; i < sizeof ex / sizeof ex[0]; i++)
        if (*ex[i]) { ds4_gpu_tensor_free(*ex[i]); *ex[i] = NULL; }
    free(q4->rt_ids_h); free(q4->rt_p16_h);
    free(q4->rt_map_idx.k); free(q4->rt_map_idx.v); free(q4->rt_off);
    if (q4->rt_map && q4->rt_size) munmap((void *)q4->rt_map, q4->rt_size);
    if (q4->rt_fd >= 0) close(q4->rt_fd);
    free(q4);
}
#endif /* !DS4_NO_GPU */
typedef int ds4_core_q4rs_nonempty_tu;
