/* core_qwen4_ple.c — Qwen4 Per-Layer Embedding (PLE): hash + mmap/parallel fetch + gated conv1d. */
#include "core_internal.h"
#include "core_qwen4.h"
#include "young_engram4.h"
#include "young_float.h"
#include "young_st41.h"

#ifndef DS4_NO_GPU
#include <dirent.h>
#include <fcntl.h>
#include <pthread.h>
#ifdef __APPLE__
#include <dispatch/dispatch.h>
#endif
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#define Q4_PLE_MAX_SHARDS 256
#define Q4_PLE_MAX_THREADS 32

struct ds4_qwen4_ple_hf {
    v41_st st;
    const v41_st_ent *sh[Q4_PLE_MAX_SHARDS];
    int n_sh;
    uint64_t rows_per_shard;
};

static pthread_mutex_t g_q4_ple_mu = PTHREAD_MUTEX_INITIALIZER;
static struct {
    char path[4096];
    uint8_t *map;
    size_t bytes;
    uint32_t ver, head_dim;
    int refs;
} g_q4_ple_cache;

static bool dir_has_safetensors(const char *dir) {
    DIR *dp = opendir(dir);
    if (!dp) return false;
    struct dirent *de;
    bool has = false;
    while ((de = readdir(dp)) != NULL) {
        size_t n = strlen(de->d_name);
        if (n > 12 && strcmp(de->d_name + n - 12, ".safetensors") == 0) { has = true; break; }
    }
    closedir(dp);
    return has;
}

static bool q4_pread_all(int fd, void *buf, size_t n, uint64_t off) {
    uint8_t *p = (uint8_t *)buf;
    size_t got = 0;
    while (got < n) {
        ssize_t r = pread(fd, p + got, n - got, (off_t)(off + got));
        if (r <= 0) return false;
        got += (size_t)r;
    }
    return true;
}

bool qwen4_ple_open(ds4_engine *e, ds4_v41_state *st) {
    (void)e;
    ds4_qwen4_state *q = st->q4;
    if (!q || st->no_engram) { if (q) q->ple_mode = 0; return true; }

    const char *edir = ds4_engine_v41_engram_dir();
    if (edir && !edir[0]) edir = NULL;
    struct stat sb;
    if (edir && stat(edir, &sb) == 0 && S_ISDIR(sb.st_mode) && dir_has_safetensors(edir)) {
        ds4_qwen4_ple_hf *hf = xcalloc(1, sizeof(*hf));
        if (v41_st_open(&hf->st, edir) != 0) { free(hf); return false; }
        for (int s = 0; s < Q4_PLE_MAX_SHARDS; s++) {
            char nm[256];
            snprintf(nm, sizeof nm,
                     "model.language_model.layers.%d.ple.ple_embedding.ngram_embedding.shard_%d.weight",
                     g_ds4_qwen4.ple_layer, s);
            const v41_st_ent *ent = v41_st_find(&hf->st, nm);
            if (!ent) break;
            hf->sh[hf->n_sh++] = ent;
        }
        if (hf->n_sh == 0) {
            fprintf(stderr, "ds4: Qwen4 HF dir %s missing PLE shards\n", edir);
            v41_st_close(&hf->st); free(hf);
            return false;
        }
        hf->rows_per_shard = (uint64_t)hf->sh[0]->shape[0];
        q->ple_hf = hf;
        q->ple_mode = 2;
        return true;
    }

    char path[4096];
    qwen4_ple_resolve_path(path, sizeof path);

    const uint32_t hd = (uint32_t)g_ds4_qwen4.idx_dim;
    pthread_mutex_lock(&g_q4_ple_mu);
    if (g_q4_ple_cache.map && g_q4_ple_cache.head_dim == hd && strcmp(g_q4_ple_cache.path, path) == 0) {
        q->ple_map = g_q4_ple_cache.map;
        q->ple_map_bytes = g_q4_ple_cache.bytes;
        q->ple_ver = g_q4_ple_cache.ver;
        q->ple_off = sizeof(ds4_engram4_hdr);
        q->ple_mode = 1;
        g_q4_ple_cache.refs++;
        pthread_mutex_unlock(&g_q4_ple_mu);
        return true;
    }
    pthread_mutex_unlock(&g_q4_ple_mu);

    int fd = open(path, O_RDONLY);
    if (fd < 0) {
        fprintf(stderr, "ds4: cannot open Qwen4 PLE table %s\n", path);
        ds4_v41_set_error("cannot open Qwen4 PLE table (%s)", path);
        return false;
    }
    ds4_engram4_hdr hdr;
    struct stat fsb;
    if (!q4_pread_all(fd, &hdr, sizeof(hdr), 0) || hdr.magic != DS4_ENGRAM4_MAGIC ||
        (hdr.version != DS4_ENGRAM4_VER_IQ4NL && hdr.version != DS4_ENGRAM4_VER_IQ4NL_128) ||
        hdr.head_dim != hd ||
        (hdr.version == DS4_ENGRAM4_VER_IQ4NL_128 && (hdr.head_dim % 128u) != 0u) ||
        fstat(fd, &fsb) != 0) {
        fprintf(stderr, "ds4: invalid Qwen4 DSE4v2/v3 PLE header in %s\n", path);
        ds4_v41_set_error("invalid Qwen4 PLE header (%s)", path);
        close(fd);
        return false;
    }
    const uint32_t rb = ds4_engram4_row_bytes_ver(hd, hdr.version);
    const size_t need = sizeof(hdr) + (size_t)hdr.n_rows * rb;
    if ((uint64_t)fsb.st_size < (uint64_t)need) {
        fprintf(stderr, "ds4: truncated Qwen4 PLE table %s (%.2f / %.2f GiB)\n",
                path, (double)fsb.st_size / 1073741824.0, (double)need / 1073741824.0);
        ds4_v41_set_error("truncated Qwen4 PLE table (%.2f/%.2f GiB)",
                          (double)fsb.st_size / 1073741824.0, (double)need / 1073741824.0);
        close(fd);
        return false;
    }
    const ds4_tier_plan *tp = ds4_tier_active_plan();
    bool allow_mmap = false;
    if (tp) {
        allow_mmap = (tp->engram_in_ram != 0);
    } else {
        ds4_tier_hw hw;
        uint64_t vf = 0, vt = 0;
        ds4_gpu_query_vram(&vf, &vt);
        ds4_tier_probe_hw(&hw, path, vf, vt, ds4_gpu_unified_memory_host());
        const uint64_t msz = (e && e->model.size) ? e->model.size : 0ull;
        const uint64_t ram = hw.ram_total;
        const uint64_t os_floor = ram >= (32ull << 30) ? (8ull << 30) : (ram / 6u);
        const uint64_t margin = ram >= (32ull << 30) ? (4ull << 30) : (ram / 8u);
        allow_mmap = (ram == 0u || ram > msz + (uint64_t)fsb.st_size + os_floor + margin);
    }
    void *mp = (allow_mmap && (uint64_t)fsb.st_size >= (uint64_t)need)
        ? mmap(NULL, (size_t)fsb.st_size, PROT_READ, MAP_PRIVATE, fd, 0)
        : MAP_FAILED;
    if (mp != MAP_FAILED) {
        (void)posix_madvise(mp, (size_t)fsb.st_size, POSIX_MADV_RANDOM);
        close(fd);
        pthread_mutex_lock(&g_q4_ple_mu);
        if (g_q4_ple_cache.map && g_q4_ple_cache.head_dim == hd && strcmp(g_q4_ple_cache.path, path) == 0) {
            munmap(mp, (size_t)fsb.st_size);
        } else {
            if (g_q4_ple_cache.map && g_q4_ple_cache.refs == 0) {
                munmap(g_q4_ple_cache.map, g_q4_ple_cache.bytes);
                g_q4_ple_cache.map = NULL;
            }
            if (!g_q4_ple_cache.map) {
                snprintf(g_q4_ple_cache.path, sizeof g_q4_ple_cache.path, "%s", path);
                g_q4_ple_cache.map = (uint8_t *)mp;
                g_q4_ple_cache.bytes = (size_t)fsb.st_size;
                g_q4_ple_cache.ver = hdr.version;
                g_q4_ple_cache.head_dim = hd;
            } else {
                munmap(mp, (size_t)fsb.st_size);
                q->ple_fd = open(path, O_RDONLY);
            }
        }
        if (q->ple_fd < 0 && g_q4_ple_cache.map && strcmp(g_q4_ple_cache.path, path) == 0) {
            q->ple_map = g_q4_ple_cache.map;
            q->ple_map_bytes = g_q4_ple_cache.bytes;
            g_q4_ple_cache.refs++;
        }
        pthread_mutex_unlock(&g_q4_ple_mu);
    } else {
        q->ple_fd = fd;
#ifdef F_NOCACHE
        (void)fcntl(fd, F_NOCACHE, 1);
#endif
        static int nocache_logged = 0;
        if (!nocache_logged) {
            nocache_logged = 1;
            fprintf(stderr, "ds4: [ple] 字典走 SSD 直读 (F_NOCACHE pread, %.2f GiB 不占统一内存)\n",
                    (double)fsb.st_size / 1073741824.0);
        }
    }
    q->ple_ver = hdr.version;
    q->ple_off = sizeof(hdr);
    q->ple_mode = 1;
    return true;
}

void qwen4_ple_close(ds4_qwen4_state *q) {
    if (!q) return;
    if (q->ple_map) {
        pthread_mutex_lock(&g_q4_ple_mu);
        if (q->ple_map == g_q4_ple_cache.map && g_q4_ple_cache.refs > 0) g_q4_ple_cache.refs--;
        pthread_mutex_unlock(&g_q4_ple_mu);
        q->ple_map = NULL;
        q->ple_map_bytes = 0;
    }
    if (q->ple_fd >= 0) { close(q->ple_fd); q->ple_fd = -1; }
    if (q->ple_hf) {
        v41_st_close(&q->ple_hf->st);
        free(q->ple_hf);
        q->ple_hf = NULL;
    }
    q->ple_mode = 0;
}

static void q4_ple_hash_token(const ds4_v41_state *st, uint32_t p, int64_t *rows_out) {
    const ds4_qwen4_cfg *c = &g_ds4_qwen4;
    const int32_t eos = c->ple_eos_id;
    int32_t w[3];
    w[0] = st->hist[p];
    w[1] = (p >= 1u && st->hist[p - 1u] != eos) ? st->hist[p - 1u] : eos;
    w[2] = (p >= 2u && w[1] != eos && st->hist[p - 2u] != eos) ? st->hist[p - 2u] : eos;

    const int nh = c->ple_heads_per_ngram;
    for (int ng = 2; ng <= c->ple_ngram_size; ng++) {
        uint64_t u = (uint64_t)(int64_t)w[0] * c->ple_mult[0];
        for (int j = 1; j < ng; j++) {
            u ^= (uint64_t)(int64_t)w[j] * c->ple_mult[j];
        }
        const int64_t mixed = (int64_t)u;
        const int h0 = (ng - 2) * nh;
        for (int h = h0; h < h0 + nh; h++) {
            const int64_t vsz = c->ple_vocab_sizes[h];
            int64_t rem = mixed % vsz;
            if (rem < 0) rem += vsz;
            rows_out[h] = rem + c->ple_offsets[h];
        }
    }
}

typedef struct {
    const ds4_v41_state *st;
    ds4_qwen4_state *q;
    uint32_t t0, t1, hd, rb;
    int n_ple_h;
    bool is_v3;
} q4_ple_job;

static void *q4_ple_worker(void *arg) {
    q4_ple_job *j = (q4_ple_job *)arg;
    const ds4_v41_state *st = j->st;
    ds4_qwen4_state *q = j->q;
    const uint8_t *base = q->ple_map + q->ple_off;
    for (uint32_t t = j->t0; t < j->t1; t++) {
        int64_t *rrow = q->ple_rows + (size_t)t * (size_t)j->n_ple_h;
        q4_ple_hash_token(st, st->pos0 + t, rrow);
        for (int h = 0; h < j->n_ple_h; h++) {
            const uint8_t *src = base + (uint64_t)rrow[h] * j->rb;
            float *dst = q->ple_host_pin + ((size_t)t * (size_t)j->n_ple_h + (size_t)h) * j->hd;
            if (j->is_v3) ds4_engram4_deq_row_v3_f32(src, j->hd, dst);
            else ds4_engram4_deq_row_v2_f32(src, j->hd, dst);
        }
    }
    return NULL;
}

#ifdef __APPLE__
typedef struct {
    const ds4_qwen4_state *q;
    uint32_t hd, rb;
    bool is_v3;
    int err;
} q4_ple_pread_ctx;

static void q4_ple_pread_one(void *arg, size_t idx) {
    q4_ple_pread_ctx *ctx = (q4_ple_pread_ctx *)arg;
    const ds4_qwen4_state *q = ctx->q;
    uint8_t bounce[256];
    const uint64_t r = (uint64_t)q->ple_rows[idx];
    if (!q4_pread_all(q->ple_fd, bounce, ctx->rb, q->ple_off + r * ctx->rb)) {
        __atomic_store_n(&ctx->err, 1, __ATOMIC_RELAXED);
        return;
    }
    float *dst = q->ple_host_pin + idx * ctx->hd;
    if (ctx->is_v3) ds4_engram4_deq_row_v3_f32(bounce, ctx->hd, dst);
    else ds4_engram4_deq_row_v2_f32(bounce, ctx->hd, dst);
}
#endif

bool qwen4_ple_prepare_host(ds4_engine *e, ds4_v41_state *st) {
    ds4_qwen4_state *q = st->q4;
    const ds4_qwen4_cfg *c = &g_ds4_qwen4;
    if (!q || st->no_engram) return true;
    if (st->tsave && st->tsave->replay && st->tsave->ekv[c->ple_layer]) return true;
    if (q->ple_mode == 0 && !qwen4_ple_open(e, st)) return false;

    const uint32_t n = st->n;
    const int n_ple_h = 2 * c->ple_heads_per_ngram;
    const uint32_t hd = (uint32_t)c->idx_dim;
    const uint32_t rb = (q->ple_mode == 1) ? ds4_engram4_row_bytes_ver(hd, q->ple_ver) : 0u;
    const bool is_v3 = (q->ple_ver == DS4_ENGRAM4_VER_IQ4NL_128);

    if (q->ple_mode == 1 && q->ple_map) {
        if (n >= 16u) {
            uint32_t nth = (n >= 64u) ? Q4_PLE_MAX_THREADS : (n < 16u ? n : 16u);
            if (nth > n) nth = n;
            pthread_t th[Q4_PLE_MAX_THREADS];
            q4_ple_job jobs[Q4_PLE_MAX_THREADS];
            for (uint32_t i = 0; i < nth; i++) {
                jobs[i] = (q4_ple_job){
                    .st = st, .q = q,
                    .t0 = (n * i) / nth, .t1 = (n * (i + 1u)) / nth,
                    .hd = hd, .rb = rb, .n_ple_h = n_ple_h, .is_v3 = is_v3
                };
                if (i > 0u) pthread_create(&th[i], NULL, q4_ple_worker, &jobs[i]);
            }
            q4_ple_worker(&jobs[0]);
            for (uint32_t i = 1u; i < nth; i++) pthread_join(th[i], NULL);
        } else {
            q4_ple_job j0 = { st, q, 0u, n, hd, rb, n_ple_h, is_v3 };
            q4_ple_worker(&j0);
        }
        return true;
    }

    for (uint32_t t = 0; t < n; t++) {
        q4_ple_hash_token(st, st->pos0 + t, q->ple_rows + (size_t)t * (size_t)n_ple_h);
    }
    if (q->ple_mode == 2) {
        ds4_qwen4_ple_hf *hf = q->ple_hf;
        for (uint32_t t = 0; t < n; t++) {
            for (int h = 0; h < n_ple_h; h++) {
                const uint64_t r = (uint64_t)q->ple_rows[(size_t)t * (size_t)n_ple_h + h];
                const int si = (int)(r / hf->rows_per_shard);
                const uint64_t ri = r % hf->rows_per_shard;
                if (si >= hf->n_sh) return false;
                const uint8_t *base = v41_st_data(&hf->st, hf->sh[si]);
                if (!base) return false;
                const uint16_t *src = (const uint16_t *)(base + ri * hd * 2u);
                float *dst = q->ple_host_pin + ((size_t)t * (size_t)n_ple_h + (size_t)h) * hd;
                for (uint32_t d = 0; d < hd; d++) dst[d] = ds4_bf16_to_f32(src[d]);
            }
        }
    } else {
#ifdef __APPLE__
        q4_ple_pread_ctx pctx = { q, hd, rb, is_v3, 0 };
        dispatch_apply_f((size_t)n * (size_t)n_ple_h,
                         dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0),
                         &pctx, q4_ple_pread_one);
        if (pctx.err) return false;
#else
        for (uint32_t t = 0; t < n; t++) {
            for (int h = 0; h < n_ple_h; h++) {
                const uint64_t r = (uint64_t)q->ple_rows[(size_t)t * (size_t)n_ple_h + h];
                if (!q4_pread_all(q->ple_fd, q->ple_bounce, rb, q->ple_off + r * rb)) return false;
                float *dst = q->ple_host_pin + ((size_t)t * (size_t)n_ple_h + (size_t)h) * hd;
                if (is_v3) ds4_engram4_deq_row_v3_f32(q->ple_bounce, hd, dst);
                else ds4_engram4_deq_row_v2_f32(q->ple_bounce, hd, dst);
            }
        }
#endif
    }
    return true;
}

bool qwen4_ple_proj_and_gate(ds4_engine *e, ds4_v41_state *st, const ds4_qwen4_layer_weights *ql) {
    ds4_qwen4_state *q = st->q4;
    const ds4_qwen4_cfg *c = &g_ds4_qwen4;
    const ds4_model *m = &e->model;
    const uint32_t n = st->n, E = DS4_N_EMBD, HC = (uint32_t)c->n_hc, HCE = HC * E;
    const float eps = DS4_RMS_EPS;

    /* key_proj + norm_key, value_proj, norm_query(hc) */
    const ds4_tensor *tk = ql->ple_k, *tv = ql->ple_v;
    int ok = (tk->type == DS4_TENSOR_Q4_K)
        ? ds4_gpu_v41_matmul_q4k_tensor(q->ple_k, m->map, m->size, tk->abs_offset, E, HCE, q->ple_emb, n, 1)
        : (ds4_gpu_v41_matmul_bf16_tensor(q->ple_k, m->map, m->size, tk->abs_offset, E, HCE, q->ple_emb, n) &&
           ds4_gpu_v41_round_bf16_tensor(q->ple_k, (uint64_t)n * HCE));
    if (!ok) return false;
    if (!ds4_gpu_qwen4_group_rmsnorm_tensor(q->ple_kn, q->ple_k, m->map, m->size,
                                            ql->ple_k_norm->abs_offset, HC, E, n, eps, 1))
        return false;

    ok = (tv->type == DS4_TENSOR_Q4_K)
        ? ds4_gpu_v41_matmul_q4k_tensor(q->ple_v, m->map, m->size, tv->abs_offset, E, E, q->ple_emb, n, 1)
        : (ds4_gpu_v41_matmul_bf16_tensor(q->ple_v, m->map, m->size, tv->abs_offset, E, E, q->ple_emb, n) &&
           ds4_gpu_v41_round_bf16_tensor(q->ple_v, (uint64_t)n * E));
    if (!ok) return false;

    if (!ds4_gpu_qwen4_group_rmsnorm_tensor(q->ple_qn, st->hc, m->map, m->size,
                                            ql->ple_q_norm->abs_offset, HC, E, n, eps, 1))
        return false;
    if (!ds4_gpu_qwen4_ple_gate_tensor(q->ple_gv, q->ple_kn, q->ple_qn, q->ple_v, HC, E, n))
        return false;
    return ds4_gpu_qwen4_group_rmsnorm_tensor(q->ple_gvn, q->ple_gv, m->map, m->size,
                                              ql->ple_conv_norm->abs_offset, HC, E, n, eps, 1) != 0;
}

bool qwen4_ple_apply_emb(ds4_engine *e, ds4_v41_state *st, const ds4_qwen4_layer_weights *ql) {
    ds4_qwen4_state *q = st->q4;
    const ds4_qwen4_cfg *c = &g_ds4_qwen4;
    const ds4_model *m = &e->model;
    const uint32_t n = st->n, HCE = (uint32_t)c->n_hc * DS4_N_EMBD;
    if (!qwen4_ple_proj_and_gate(e, st, ql)) return false;
    if (q->spec_verify && q->ple_hist_save &&
        !ds4_gpu_qwen4_conv_save_tensor(q->ple_hist_save, q->ple_hist, q->ple_gvn,
                                        (uint32_t)((c->ple_conv_kernel - 1) * c->ple_conv_dilation), HCE, n, 0))
        return false;
    return ds4_gpu_qwen4_ple_conv_add_tensor(st->hc, q->ple_hist, q->ple_gvn, q->ple_gv,
                                             m->map, m->size, ql->ple_conv->abs_offset, HCE,
                                             (uint32_t)c->ple_conv_dilation,
                                             (uint32_t)c->ple_conv_kernel, n) != 0;
}

bool qwen4_ple_apply(ds4_engine *e, ds4_v41_state *st, const ds4_qwen4_layer_weights *ql) {
    ds4_qwen4_state *q = st->q4;
    const ds4_qwen4_cfg *c = &g_ds4_qwen4;
    if (!q || st->no_engram) return true;
    if (st->tsave && st->tsave->replay && st->tsave->ekv[c->ple_layer]) {
        if (!ds4_gpu_tensor_copy(q->ple_emb, 0, st->tsave->ekv[c->ple_layer], 0,
                                 (uint64_t)st->n * (uint64_t)c->ple_dim * 4u))
            return false;
        return qwen4_ple_apply_emb(e, st, ql);
    }
    if (!st->graph && !qwen4_ple_prepare_host(e, st)) return false;

    const uint64_t bytes = (uint64_t)st->n * (uint64_t)c->ple_dim * 4u;
    const int wr_ok = st->graph
        ? ds4_gpu_tensor_write_zerocopy(q->ple_emb, 0, q->ple_host_pin, bytes)
        : ds4_gpu_tensor_write(q->ple_emb, 0, q->ple_host_pin, bytes);
    if (!wr_ok) return false;
    if (st->tsave && !st->tsave->replay && st->tsave->ekv[c->ple_layer] &&
        !ds4_gpu_tensor_copy(st->tsave->ekv[c->ple_layer], 0, q->ple_emb, 0, bytes))
        return false;
    return qwen4_ple_apply_emb(e, st, ql);
}
#endif
