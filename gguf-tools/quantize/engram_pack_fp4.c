/* engram_pack_fp4.c — 将 V4.1 官方 FP8 engram 分片(203 GB)流式压缩为 DSE4 紧凑 FP4 分片(104.5 GB)。
 *
 * 解决什么问题:
 *   官方 model-00047/00048-of-00048.safetensors 两张表共 203.07 GB(每行 256B E4M3 + 8B UE8M0 = 264 B),
 *   加上 113.56 GB 的 GGUF 主模型合计 316.6 GB, 超出 250 GB 硬盘上限。
 *   本工具按 4 MB 流式窗口读取源分片并调用引擎标准 ds4_quant_fp4x32(最优均方误差尺度搜索)压成 136 B/行的
 *   .engram4 文件(两张表合计 104.45 GB, 总盘占 218.0 GB <= 250 GB), 峰值内存占用 < 32 MB。
 *
 * 用法:
 *   ./engram_pack_fp4 [--iq4nl|--v2] <in.safetensors> <weight_off> <scale_off> <n_rows> <head_dim> <out.engram4> [threads]
 *   (weight_off / scale_off / n_rows / head_dim 可由 `./ds4 -m model.gguf --inspect` 或 GGUF 元数据直接查得)
 */
#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "src/common/ds4_engram4.h"
#include "src/common/ds4_fp8.h"
#include "src/common/ds4_quantfmt.h"

#define CHUNK_ROWS 16384u

typedef struct {
    const uint8_t *w_in;
    const uint8_t *s_in;
    uint8_t       *out;
    uint32_t       r0, r1, hd, ver;
} pack_worker_arg;

static int pread_all(int fd, void *buf, size_t len, uint64_t off) {
    size_t done = 0;
    while (done < len) {
        ssize_t n = pread(fd, (char *)buf + done, len - done, (off_t)(off + done));
        if (n < 0) { if (errno == EINTR) continue; return 0; }
        if (n == 0) return 0;
        done += (size_t)n;
    }
    return 1;
}

static int write_all(int fd, const void *buf, size_t len) {
    size_t done = 0;
    while (done < len) {
        ssize_t n = write(fd, (const char *)buf + done, len - done);
        if (n < 0) { if (errno == EINTR) continue; return 0; }
        done += (size_t)n;
    }
    return 1;
}

static void *pack_worker(void *p) {
    const pack_worker_arg *a = (const pack_worker_arg *)p;
    const uint32_t hd = a->hd, nsc = hd / 32u, out_rb = ds4_engram4_row_bytes_ver(hd, a->ver);
    float f32[1024];
    for (uint32_t r = a->r0; r < a->r1; r++) {
        const uint8_t *wr = a->w_in + (size_t)r * hd;
        const uint8_t *sr = a->s_in + (size_t)r * nsc;
        for (uint32_t b = 0; b < nsc; b++) {
            const float sc = (sr[b] == 255u) ? 0.0f : ds4_e8m0_to_f32(sr[b]);
            for (uint32_t j = 0; j < 32u; j++) {
                const uint8_t wb = wr[b * 32u + j];
                f32[b * 32u + j] = ((wb & 0x7Fu) == 0x7Fu) ? 0.0f : (ds4_e4m3fn_to_f32(wb) * sc);
            }
        }
        uint8_t *dst = a->out + (size_t)r * out_rb;
        if (a->ver == DS4_ENGRAM4_VER_IQ4NL) ds4_engram4_pack_row_v2(f32, hd, dst);
        else ds4_quant_fp4x32(f32, nsc, dst);
    }
    return NULL;
}

int main(int argc, char **argv) {
    uint32_t ver = DS4_ENGRAM4_VER;
    int argi = 1;
    if (argi < argc && (!strcmp(argv[argi], "--iq4nl") || !strcmp(argv[argi], "--v2"))) {
        ver = DS4_ENGRAM4_VER_IQ4NL;
        argi++;
    }
    if (argc - argi < 6) {
        fprintf(stderr, "Usage: %s [--iq4nl|--v2] <in.safetensors> <weight_off> <scale_off> <n_rows> <head_dim> <out.engram4> [threads]\n", argv[0]);
        return 2;
    }
    const char *in_path = argv[argi], *out_path = argv[argi + 5];
    const uint64_t w_off = (uint64_t)strtoull(argv[argi + 1], NULL, 0);
    const uint64_t s_off = (uint64_t)strtoull(argv[argi + 2], NULL, 0);
    const uint64_t n_rows = (uint64_t)strtoull(argv[argi + 3], NULL, 0);
    const uint32_t hd = (uint32_t)strtoul(argv[argi + 4], NULL, 0);
    long ncpu = sysconf(_SC_NPROCESSORS_ONLN);
    int nth = (argc - argi) >= 7 ? atoi(argv[argi + 6]) : (ncpu > 0 ? (int)ncpu : 4);
    if (nth < 1) nth = 1;
    if (nth > 32) nth = 32;
    if (hd == 0 || (hd % 32u) != 0 || hd > 1024u || n_rows == 0) {
        fprintf(stderr, "engram_pack_fp4: invalid head_dim=%u or n_rows=%llu\n", hd, (unsigned long long)n_rows);
        return 2;
    }

    int ifd = open(in_path, O_RDONLY);
    if (ifd < 0) { perror(in_path); return 1; }
    int ofd = open(out_path, O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (ofd < 0) { perror(out_path); close(ifd); return 1; }

    ds4_engram4_hdr hdr;
    memset(&hdr, 0, sizeof hdr);
    hdr.magic = DS4_ENGRAM4_MAGIC;
    hdr.version = ver;
    hdr.n_rows = n_rows;
    hdr.head_dim = hd;
    if (!write_all(ofd, &hdr, sizeof hdr)) { perror("write header"); close(ifd); close(ofd); return 1; }

    const uint32_t nsc = hd / 32u, out_rb = ds4_engram4_row_bytes_ver(hd, ver);
    uint8_t *w_buf = (uint8_t *)malloc((size_t)CHUNK_ROWS * hd);
    uint8_t *s_buf = (uint8_t *)malloc((size_t)CHUNK_ROWS * nsc);
    uint8_t *o_buf = (uint8_t *)malloc((size_t)CHUNK_ROWS * out_rb);
    if (!w_buf || !s_buf || !o_buf) { fprintf(stderr, "oom\n"); return 1; }

    pthread_t th[32];
    pack_worker_arg args[32];
    int rc = 0;
    for (uint64_t base = 0; base < n_rows; base += CHUNK_ROWS) {
        const uint32_t nr = (uint32_t)(n_rows - base < CHUNK_ROWS ? n_rows - base : CHUNK_ROWS);
        if (!pread_all(ifd, w_buf, (size_t)nr * hd, w_off + base * hd) ||
            !pread_all(ifd, s_buf, (size_t)nr * nsc, s_off + base * nsc)) {
            fprintf(stderr, "engram_pack_fp4: read error at row %llu\n", (unsigned long long)base);
            rc = 1; break;
        }
        const uint32_t use_th = (uint32_t)nth < nr ? (uint32_t)nth : 1u;
        for (uint32_t t = 0; t < use_th; t++) {
            args[t] = (pack_worker_arg){ w_buf, s_buf, o_buf, (nr * t) / use_th, (nr * (t + 1u)) / use_th, hd, ver };
            if (t > 0) pthread_create(&th[t], NULL, pack_worker, &args[t]);
        }
        pack_worker(&args[0]);
        for (uint32_t t = 1; t < use_th; t++) pthread_join(th[t], NULL);
        if (!write_all(ofd, o_buf, (size_t)nr * out_rb)) { perror("write chunk"); rc = 1; break; }
        if (((base / CHUNK_ROWS) & 255u) == 255u || base + nr == n_rows) {
            fprintf(stderr, "\rengram_pack_fp4: %llu / %llu rows (%.1f%%)",
                    (unsigned long long)(base + nr), (unsigned long long)n_rows,
                    100.0 * (double)(base + nr) / (double)n_rows);
            fflush(stderr);
        }
    }
    fprintf(stderr, "engram_pack_fp4: %s (ver=%u, %llu rows, %u B/row)\n",
            out_path, ver, (unsigned long long)n_rows, out_rb);
    fputc('\n', stderr);
    free(w_buf); free(s_buf); free(o_buf);
    close(ifd); close(ofd);
    return rc;
}
