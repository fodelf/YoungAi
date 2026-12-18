/* qwen4_ple_pack.c — Pack Qwen4 BF16 PLE n-gram shards (0..127) into DSE4 v2 (IQ4_NL, 72 B/row).
 *
 * Reads model.safetensors.index.json or directory shards via ds4_st41.h, validates
 * all shard_0 .. shard_(N-1) BF16 [rows_shard, 128] tensors and ple aux metadata,
 * packs rows in parallel with ds4_engram4_pack_row_v2(), writes an atomic .part
 * file before renaming, and reports sampled IQ4_NL reconstruction cosine similarity.
 */
#define _POSIX_C_SOURCE 200809L
#include <errno.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#include "../../src/common/ds4_engram4.h"
#include "../../src/common/ds4_float.h"
#include "../../src/common/ds4_st41.h"

#define PLE_CHUNK_ROWS 16384u
#define PLE_MAX_SHARDS 256

typedef struct {
    const uint16_t *bf16_in;
    uint8_t *out;
    uint32_t r0, r1, hd, ver;
    double sse, en;
} ple_pack_arg;

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

static void *ple_pack_worker(void *p) {
    ple_pack_arg *a = (ple_pack_arg *)p;
    const uint32_t hd = a->hd, ver = a->ver;
    const uint32_t rb = ds4_engram4_row_bytes_ver(hd, ver);
    float f32[1024], rec[1024];
    double sse = 0.0, en = 0.0;
    for (uint32_t r = a->r0; r < a->r1; r++) {
        const uint16_t *src = a->bf16_in + (size_t)r * hd;
        for (uint32_t j = 0; j < hd; j++) f32[j] = ds4_bf16_to_f32(src[j]);
        uint8_t *dst = a->out + (size_t)r * rb;
        if (ver == DS4_ENGRAM4_VER_IQ4NL_128) ds4_engram4_pack_row_v3(f32, hd, dst);
        else ds4_engram4_pack_row_v2(f32, hd, dst);
        if ((r & 255u) == 0u) {
            if (ver == DS4_ENGRAM4_VER_IQ4NL_128) ds4_engram4_deq_row_v3_f32(dst, hd, rec);
            else ds4_engram4_deq_row_v2_f32(dst, hd, rec);
            for (uint32_t j = 0; j < hd; j++) {
                double d = (double)f32[j] - (double)rec[j];
                sse += d * d;
                en += (double)f32[j] * (double)f32[j];
            }
        }
    }
    a->sse = sse;
    a->en = en;
    return NULL;
}

static const v41_st_ent *find_ple_shard(const v41_st *S, int ple_layer, int idx) {
    char name[256];
    snprintf(name, sizeof name,
             "model.language_model.layers.%d.ple.ple_embedding.ngram_embedding.shard_%d.weight",
             ple_layer, idx);
    return v41_st_find(S, name);
}

static int find_ple_layer(const v41_st *S) {
    for (int i = 0; i < S->ne; i++) {
        int L = -1, nch = 0;
        if (sscanf(S->e[i].name, "model.language_model.layers.%d.ple.ple_embedding.ngram_embedding.shard_0.weight%n",
                   &L, &nch) == 1 && nch > 0 && S->e[i].name[nch] == '\0')
            return L;
    }
    return -1;
}

static void check_aux_bounds(v41_st *S, int ple_layer, uint64_t total_rows) {
    char oname[256], vname[256];
    snprintf(oname, sizeof oname, "model.language_model.layers.%d.ple.ple_embedding.ngram_heads_offsets", ple_layer);
    snprintf(vname, sizeof vname, "model.language_model.layers.%d.ple.ple_embedding.ngram_heads_vocab_sizes", ple_layer);
    const v41_st_ent *eo = v41_st_find(S, oname);
    const v41_st_ent *ev = v41_st_find(S, vname);
    if (!eo || !ev || eo->shape[0] != ev->shape[0] || strcmp(eo->dtype, "I64") || strcmp(ev->dtype, "I64")) {
        fprintf(stderr, "qwen4_ple_pack: missing or invalid ple offsets/vocab_sizes\n");
        exit(1);
    }
    const int64_t *offs = (const int64_t *)v41_st_data(S, eo);
    const int64_t *vocs = (const int64_t *)v41_st_data(S, ev);
    if (!offs || !vocs) exit(1);
    int64_t need = 0;
    for (int64_t i = 0; i < eo->shape[0]; i++) {
        if (offs[i] + vocs[i] > need) need = offs[i] + vocs[i];
    }
    if ((uint64_t)need > total_rows) {
        fprintf(stderr, "qwen4_ple_pack: need %lld rows > total_rows %llu\n",
                (long long)need, (unsigned long long)total_rows);
        exit(1);
    }
}

int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "Usage: %s <hf-dir> <out.engram4> [threads] [--blk128]\n", argv[0]);
        return 2;
    }
    const char *hf_dir = argv[1], *out_path = argv[2];
#ifdef _SC_NPROCESSORS_ONLN
    long ncpu = sysconf(_SC_NPROCESSORS_ONLN);
#else
    long ncpu = 8;
#endif
    int nth = ncpu > 0 ? (int)ncpu : 8, blk128 = 0;
    for (int i = 3; i < argc; i++) {
        if (!strcmp(argv[i], "--blk128")) blk128 = 1;
        else nth = atoi(argv[i]);
    }
    if (nth < 1) nth = 1;
    if (nth > 32) nth = 32;
    const uint32_t ver = blk128 ? DS4_ENGRAM4_VER_IQ4NL_128 : DS4_ENGRAM4_VER_IQ4NL;

    double t0 = now_s();
    v41_st S;
    if (v41_st_open(&S, hf_dir)) return 1;
    const int ple_layer = find_ple_layer(&S);
    if (ple_layer < 0) {
        fprintf(stderr, "qwen4_ple_pack: cannot find PLE shard_0 in %s\n", hf_dir);
        return 1;
    }
    const v41_st_ent *shards[PLE_MAX_SHARDS];
    int nshards = 0;
    uint64_t total_rows = 0;
    uint32_t hd = 0;
    for (int i = 0; i < PLE_MAX_SHARDS; i++) {
        const v41_st_ent *e = find_ple_shard(&S, ple_layer, i);
        if (!e) break;
        if (e->nd != 2 || strcmp(e->dtype, "BF16") || (e->shape[1] % 32) != 0 ||
            (blk128 && (e->shape[1] % 128) != 0) || e->shape[1] > 1024) {
            fprintf(stderr, "qwen4_ple_pack: invalid shard_%d dtype=%s shape=[%lld,%lld]\n",
                    i, e->dtype, (long long)e->shape[0], (long long)e->shape[1]);
            return 1;
        }
        if (hd == 0) hd = (uint32_t)e->shape[1];
        else if (hd != (uint32_t)e->shape[1]) {
            fprintf(stderr, "qwen4_ple_pack: mismatched head_dim at shard_%d\n", i);
            return 1;
        }
        shards[nshards++] = e;
        total_rows += (uint64_t)e->shape[0];
    }
    if (nshards == 0) return 1;
    check_aux_bounds(&S, ple_layer, total_rows);

    const uint32_t rb = ds4_engram4_row_bytes_ver(hd, ver);
    printf("[ple_pack] layer=%d shards=%d rows=%llu head_dim=%u DSE4v%u(IQ4_NL blk%u) %u B/row -> %.3f GB (threads=%d)\n",
           ple_layer, nshards, (unsigned long long)total_rows, hd, ver, blk128 ? 128u : 32u, rb,
           (32.0 + (double)total_rows * rb) / 1e9, nth);

    char tmp_path[4310];
    snprintf(tmp_path, sizeof tmp_path, "%s.part", out_path);
    FILE *of = fopen(tmp_path, "wb");
    if (!of) { perror(tmp_path); return 1; }

    ds4_engram4_hdr hdr;
    memset(&hdr, 0, sizeof hdr);
    hdr.magic = DS4_ENGRAM4_MAGIC;
    hdr.version = ver;
    hdr.n_rows = total_rows;
    hdr.head_dim = hd;
    if (fwrite(&hdr, sizeof hdr, 1, of) != 1) { perror("fwrite header"); fclose(of); return 1; }

    uint8_t *o_buf = (uint8_t *)malloc((size_t)PLE_CHUNK_ROWS * rb);
    if (!o_buf) { fprintf(stderr, "oom\n"); fclose(of); return 1; }

    uint64_t done = 0;
    double tot_sse = 0.0, tot_en = 0.0;
    pthread_t th[32];
    ple_pack_arg args[32];
    for (int s = 0; s < nshards; s++) {
        const uint16_t *sp = (const uint16_t *)v41_st_data(&S, shards[s]);
        if (!sp) { fclose(of); free(o_buf); return 1; }
        const uint64_t srows = (uint64_t)shards[s]->shape[0];
        for (uint64_t base = 0; base < srows; base += PLE_CHUNK_ROWS) {
            const uint32_t nr = (uint32_t)(srows - base < PLE_CHUNK_ROWS ? srows - base : PLE_CHUNK_ROWS);
            const uint32_t use_th = (uint32_t)nth < nr ? (uint32_t)nth : 1u;
            for (uint32_t t = 0; t < use_th; t++) {
                args[t] = (ple_pack_arg){
                    sp + base * hd, o_buf,
                    (nr * t) / use_th, (nr * (t + 1u)) / use_th, hd, ver, 0.0, 0.0
                };
                if (t > 0) pthread_create(&th[t], NULL, ple_pack_worker, &args[t]);
            }
            ple_pack_worker(&args[0]);
            for (uint32_t t = 1; t < use_th; t++) pthread_join(th[t], NULL);
            for (uint32_t t = 0; t < use_th; t++) { tot_sse += args[t].sse; tot_en += args[t].en; }
            if (fwrite(o_buf, 1, (size_t)nr * rb, of) != (size_t)nr * rb) {
                perror("fwrite chunk"); fclose(of); free(o_buf); return 1;
            }
            done += nr;
        }
        v41_st_release_idle(&S);
        if ((s & 15) == 15 || s + 1 == nshards) {
            printf("  [ple_pack] shard %3d/%d  rows %llu/%llu (%.1f%%)  %.1fs\n",
                   s + 1, nshards, (unsigned long long)done, (unsigned long long)total_rows,
                   100.0 * (double)done / (double)total_rows, now_s() - t0);
            fflush(stdout);
        }
    }

    if (fflush(of) || fclose(of)) { perror("fclose"); free(o_buf); return 1; }
    if (rename(tmp_path, out_path)) { perror("rename"); free(o_buf); return 1; }
    free(o_buf);
    v41_st_close(&S);
    const double cosv = tot_en > 0.0 ? sqrt(fmax(0.0, 1.0 - tot_sse / tot_en)) : 1.0;
    const double rrmse = tot_en > 0.0 ? sqrt(tot_sse / tot_en) : 0.0;
    printf("[ple_pack] done -> %s (%llu B, %.3f GB), sample cos=%.5f rel_rmse=%.4f%%, %.1fs\n",
           out_path, (unsigned long long)(32ull + total_rows * rb),
           (32.0 + (double)total_rows * rb) / 1e9, cosv, 100.0 * rrmse, now_s() - t0);
    return 0;
}
