/* core_v41_engram4.c — V4.1 engram 分片打开、紧凑 FP4('DSE4')行解包、紧凑 RAM 热门行缓存与批内去重。 */
#include <fcntl.h>
#include <pthread.h>
#if defined(__APPLE__)
#include <sys/sysctl.h>
#endif
#include "core_internal.h"
#include "src/common/ds4_engram4.h"

#ifndef DS4_NO_GPU

typedef struct {
    int64_t row_id;
    uint8_t data[152];
} v41_ecache_ent;

typedef struct {
    pthread_mutex_t mu;
    v41_ecache_ent *ents;
    size_t nslots;
    uint32_t shift;
    uint64_t sig_size;
    uint32_t sig_hd;
    uint8_t sig_fp4;
    int ready;
} v41_ecache_tab;

static v41_ecache_tab g_ecache[DS4_V41_MAX_ENGRAM] = {
    { PTHREAD_MUTEX_INITIALIZER, NULL, 0, 0, 0, 0, 0, 0 },
    { PTHREAD_MUTEX_INITIALIZER, NULL, 0, 0, 0, 0, 0, 0 }
};

static uint64_t ecache_host_ram_bytes(void) {
#if defined(__APPLE__)
    uint64_t mem = 0; size_t len = sizeof mem;
    if (sysctlbyname("hw.memsize", &mem, &len, NULL, 0) == 0) return mem;
#elif defined(__linux__)
    FILE *mf = fopen("/proc/meminfo", "r");
    if (mf) {
        char line[256]; unsigned long long kb = 0;
        while (fgets(line, sizeof line, mf)) {
            if (sscanf(line, "MemTotal: %llu kB", &kb) == 1) { fclose(mf); return (uint64_t)kb * 1024ull; }
        }
        fclose(mf);
    }
#endif
    return 0ull;
}

static v41_ecache_tab *ecache_acquire(const ds4_v41_state *st, uint32_t ei, uint32_t rb, uint32_t hd) {
    if (ei >= DS4_V41_MAX_ENGRAM || !st->eshard[ei].fp4 || rb == 0u || rb > sizeof(g_ecache[0].ents[0].data)) return NULL;
    v41_ecache_tab *c = &g_ecache[ei];
    pthread_mutex_lock(&c->mu);
    if (!c->ready) {
        const uint64_t ram = ecache_host_ram_bytes();
        const uint32_t bits = ram >= (48ull << 30) ? 19u : (ram >= (24ull << 30) ? 17u : 0u);
        if (bits) {
            const size_t nslots = (size_t)1u << bits;
            v41_ecache_ent *ents = (v41_ecache_ent *)malloc(nslots * sizeof(v41_ecache_ent));
            if (ents) {
                for (size_t i = 0; i < nslots; i++) ents[i].row_id = -1;
                c->ents = ents;
                c->nslots = nslots;
                c->shift = 64u - bits;
            }
        }
        c->ready = 1;
    }
    if (c->nslots == 0) {
        pthread_mutex_unlock(&c->mu);
        return NULL;
    }
    if (c->sig_size != st->eshard[ei].size || c->sig_fp4 != st->eshard[ei].fp4 || c->sig_hd != hd) {
        for (size_t i = 0; i < c->nslots; i++) c->ents[i].row_id = -1;
        c->sig_size = st->eshard[ei].size;
        c->sig_fp4 = st->eshard[ei].fp4;
        c->sig_hd = hd;
    }
    return c;
}

static inline size_t ecache_slot(const v41_ecache_tab *c, int64_t r) {
    return (size_t)(((uint64_t)r * 0x9e3779b97f4a7c15ULL) >> c->shift);
}

static int edio_pread_unaligned(int fd, uint8_t *bounce, void *dst, uint64_t off, uint32_t len) {
    const uint64_t a = off & ~(uint64_t)(V41_EDIO_ALIGN - 1u);
    const uint64_t span = off + len - a;
    const uint32_t nb = (uint32_t)((span + V41_EDIO_ALIGN - 1u) / V41_EDIO_ALIGN) * V41_EDIO_ALIGN;
    const ssize_t got = pread(fd, bounce, nb, (off_t)a);
    if (got < (ssize_t)((off - a) + len)) return 0;
    memcpy(dst, bounce + (off - a), len);
    return 1;
}

bool v41_engram_open_ext(ds4_v41_state *st, uint32_t ei) {
    if (st->eshard[ei].fd >= 0) return true;
    const ds4_v41_cfg *v = &g_ds4_v41;
    const char *path = v->engram_table_path[ei];
    int fd = -1, dio = 1;
#ifdef O_DIRECT
    fd = open(path, O_RDONLY | O_DIRECT);
#endif
    if (fd < 0) { dio = 0; fd = open(path, O_RDONLY); }
    if (fd < 0) {
        fprintf(stderr, "ds4: engram 表打不开 %s —— 用 --engram-dir 指定目录或加 --v41-no-engram\n", path);
        return false;
    }
    struct stat sb;
    if (fstat(fd, &sb) != 0) { close(fd); return false; }

    /* 用普通读探头 32 B 识别紧凑 FP4('DSE4')格式(O_DIRECT fd 不适合直接读 32 B 未对齐短头) */
    ds4_engram4_hdr hdr;
    memset(&hdr, 0, sizeof hdr);
    int pfd = open(path, O_RDONLY);
    if (pfd >= 0) {
        if (pread(pfd, &hdr, sizeof hdr, 0) != (ssize_t)sizeof hdr) memset(&hdr, 0, sizeof hdr);
        close(pfd);
    }
    uint8_t is_fp4 = 0;
    if (hdr.magic == DS4_ENGRAM4_MAGIC) {
        const int ver_ok = (hdr.version == DS4_ENGRAM4_VER || hdr.version == DS4_ENGRAM4_VER_IQ4NL);
        if (!ver_ok || hdr.n_rows != v->engram_rows[ei] || hdr.head_dim != v->engram_head_dim) {
            fprintf(stderr, "ds4: 紧凑 4-bit engram 头参数不匹配 %s (ver=%u rows=%llu hd=%u)\n",
                    path, hdr.version, (unsigned long long)hdr.n_rows, hdr.head_dim);
            close(fd);
            return false;
        }
        const uint64_t need = sizeof(ds4_engram4_hdr) + hdr.n_rows * ds4_engram4_row_bytes_ver(hdr.head_dim, hdr.version);
        if ((uint64_t)sb.st_size < need) {
            fprintf(stderr, "ds4: 紧凑 4-bit engram 文件截断 %s\n", path);
            close(fd);
            return false;
        }
        is_fp4 = (uint8_t)hdr.version;
    }

    const ds4_tier_plan *tp = ds4_tier_active_plan();
    const uint8_t *rmap = NULL;
    if (tp && tp->engram_in_ram) {
        int mfd = open(path, O_RDONLY);
        if (mfd >= 0) {
            void *mp = mmap(NULL, (size_t)sb.st_size, PROT_READ, MAP_PRIVATE, mfd, 0);
            close(mfd);
            if (mp != MAP_FAILED) {
                (void)madvise(mp, (size_t)sb.st_size, MADV_WILLNEED);
                rmap = (const uint8_t *)mp;
                fprintf(stderr, "ds4: [engram] 表 %u 内存富余, 已映射常驻 RAM (%.2f GiB%s)\n",
                        ei, (double)sb.st_size / 1073741824.0,
                        is_fp4 == DS4_ENGRAM4_VER_IQ4NL ? ", DSE4v2 IQ4_NL" :
                        (is_fp4 ? ", DSE4 紧凑 FP4" : ""));
            }
        }
    }
    if (!rmap && !dio) {
#ifdef POSIX_FADV_RANDOM
        (void)posix_fadvise(fd, 0, 0, POSIX_FADV_RANDOM);
#endif
    }
    st->eshard[ei].fd = fd;
    st->eshard[ei].dio = dio;
    st->eshard[ei].fp4 = is_fp4;
    st->eshard[ei].size = (uint64_t)sb.st_size;
    st->eshard[ei].ram_map = rmap;
    return true;
}

void v41_engram_close_ext(ds4_v41_state *st, uint32_t ei) {
    if (st->eshard[ei].ram_map) {
        munmap((void *)st->eshard[ei].ram_map, (size_t)st->eshard[ei].size);
        st->eshard[ei].ram_map = NULL;
    }
    if (st->eshard[ei].fd >= 0) {
        close(st->eshard[ei].fd);
        st->eshard[ei].fd = -1;
    }
    st->eshard[ei].fp4 = 0;
}

int v41_engram_fetch_row_ext(const ds4_v41_state *st, uint32_t ei, int64_t r, uint32_t hd, uint8_t *bounce, uint8_t *dst_row) {
    const ds4_v41_cfg *v = &g_ds4_v41;
    const uint32_t nsc = hd / 32u;
    if (st->eshard[ei].fp4) {
        const uint32_t rb = ds4_engram4_row_bytes_ver(hd, st->eshard[ei].fp4);
        const uint64_t off = sizeof(ds4_engram4_hdr) + (uint64_t)r * rb;
        if (st->eshard[ei].ram_map) {
            ds4_engram4_unpack_row_ver(st->eshard[ei].ram_map + off, hd, st->eshard[ei].fp4, dst_row);
            return 1;
        }
        uint8_t pk[256];
        if (rb > sizeof pk) return 0;
        v41_ecache_tab *c = ecache_acquire(st, ei, rb, hd);
        if (c) {
            const size_t slot = ecache_slot(c, r);
            if (c->ents[slot].row_id == r) {
                memcpy(pk, c->ents[slot].data, rb);
                pthread_mutex_unlock(&c->mu);
                ds4_engram4_unpack_row_ver(pk, hd, st->eshard[ei].fp4, dst_row);
                return 1;
            }
            pthread_mutex_unlock(&c->mu);
        }
        if (st->eshard[ei].dio) {
            if (!edio_pread_unaligned(st->eshard[ei].fd, bounce, pk, off, rb)) return 0;
        } else if (pread(st->eshard[ei].fd, pk, rb, (off_t)off) != (ssize_t)rb) return 0;
        if ((c = ecache_acquire(st, ei, rb, hd)) != NULL) {
            const size_t slot = ecache_slot(c, r);
            c->ents[slot].row_id = r;
            memcpy(c->ents[slot].data, pk, rb);
            pthread_mutex_unlock(&c->mu);
        }
        ds4_engram4_unpack_row_ver(pk, hd, st->eshard[ei].fp4, dst_row);
        return 1;
    }
    if (st->eshard[ei].ram_map) {
        const uint8_t *mp = st->eshard[ei].ram_map;
        memcpy(dst_row, mp + v->engram_weight_off[ei] + (uint64_t)r * hd, hd);
        memcpy(dst_row + hd, mp + v->engram_scale_off[ei] + (uint64_t)r * nsc, nsc);
        return 1;
    }
    return 0;
}

uint32_t v41_engram4_row_bytes_ext(const ds4_v41_state *st, uint32_t ei, uint32_t hd) {
    return ds4_engram4_row_bytes_ver(hd, st->eshard[ei].fp4);
}

uint64_t v41_engram4_hdr_bytes_ext(void) {
    return (uint64_t)sizeof(ds4_engram4_hdr);
}

void v41_engram4_unpack_ring_rows(const ds4_v41_state *st, uint32_t ei, uint8_t *raw_buf, uint32_t n_total, uint32_t hd) {
    if (!st->eshard[ei].fp4 || !raw_buf || !n_total) return;
    const uint32_t rb = ds4_engram4_row_bytes_ver(hd, st->eshard[ei].fp4);
    const size_t stride = (size_t)hd + (size_t)(hd / 32u);
    if (rb > 256u) return;
    uint8_t pk[256];
    for (uint32_t i = 0; i < n_total; i++) {
        uint8_t *dst = raw_buf + (size_t)i * stride;
        memcpy(pk, dst, rb);
        ds4_engram4_unpack_row_ver(pk, hd, st->eshard[ei].fp4, dst);
    }
}

uint32_t v41_engram4_prepare_ring_reqs(const ds4_v41_state *st, uint32_t ei, const int64_t *rows, uint32_t n_total, uint32_t hd,
                                       uint8_t *raw_buf, v41_ering_req *reqs, uint32_t *miss_idx, uint32_t *dup_src) {
    const uint32_t rb = ds4_engram4_row_bytes_ver(hd, st->eshard[ei].fp4);
    const size_t stride = (size_t)hd + (size_t)(hd / 32u);
    const uint64_t hdr = (uint64_t)sizeof(ds4_engram4_hdr);
    const int fd = st->eshard[ei].fd, dio = st->eshard[ei].dio;
    uint32_t nreq = 0u;
    if (!n_total || !rb) return 0u;

    int64_t stk_k[512]; uint32_t stk_v[512];
    int64_t *ht_k = NULL; uint32_t *ht_v = NULL;
    uint32_t ht_mask = 0u;
    int ht_heap = 0;
    uint32_t ht_cap = 64u;
    while (ht_cap < n_total * 2u) ht_cap *= 2u;
    if (ht_cap <= 512u) { ht_k = stk_k; ht_v = stk_v; }
    else {
        ht_k = (int64_t *)malloc((size_t)ht_cap * sizeof(int64_t));
        ht_v = (uint32_t *)malloc((size_t)ht_cap * sizeof(uint32_t));
        if (ht_k && ht_v) ht_heap = 1;
        else { free(ht_k); free(ht_v); ht_k = NULL; ht_v = NULL; }
    }
    if (ht_k) {
        ht_mask = ht_cap - 1u;
        for (uint32_t s = 0; s < ht_cap; s++) ht_k[s] = -1;
    }

    v41_ecache_tab *c = ecache_acquire(st, ei, rb, hd);
    for (uint32_t i = 0; i < n_total; i++) {
        const int64_t r = rows[i];
        uint8_t *dst = raw_buf + (size_t)i * stride;
        dup_src[i] = UINT32_MAX;
        if (c) {
            const size_t slot = ecache_slot(c, r);
            if (c->ents[slot].row_id == r) {
                memcpy(dst, c->ents[slot].data, rb);
                continue;
            }
        }
        if (ht_k) {
            uint32_t p = (uint32_t)(((uint64_t)r * 0x9e3779b97f4a7c15ULL) & (uint64_t)ht_mask);
            while (ht_k[p] != -1 && ht_k[p] != r) p = (p + 1u) & ht_mask;
            if (ht_k[p] == r) { dup_src[i] = ht_v[p]; continue; }
            ht_k[p] = r; ht_v[p] = i;
        }
        miss_idx[nreq] = i;
        reqs[nreq++] = (v41_ering_req){ fd, dio, rb, hdr + (uint64_t)r * rb, dst };
    }
    if (c) pthread_mutex_unlock(&c->mu);
    if (ht_heap) { free(ht_k); free(ht_v); }
    return nreq;
}

void v41_engram4_finish_ring_rows(const ds4_v41_state *st, uint32_t ei, const int64_t *rows, uint32_t n_total, uint32_t hd,
                                  uint8_t *raw_buf, const uint32_t *miss_idx, uint32_t n_miss, const uint32_t *dup_src) {
    if (!st->eshard[ei].fp4 || !raw_buf || !n_total) return;
    const uint32_t rb = ds4_engram4_row_bytes_ver(hd, st->eshard[ei].fp4);
    const size_t stride = (size_t)hd + (size_t)(hd / 32u);
    v41_ecache_tab *c = (n_miss > 0u) ? ecache_acquire(st, ei, rb, hd) : NULL;
    if (c) {
        for (uint32_t k = 0; k < n_miss; k++) {
            const uint32_t i = miss_idx[k];
            const int64_t r = rows[i];
            const size_t slot = ecache_slot(c, r);
            c->ents[slot].row_id = r;
            memcpy(c->ents[slot].data, raw_buf + (size_t)i * stride, rb);
        }
        pthread_mutex_unlock(&c->mu);
    }
    for (uint32_t i = 0; i < n_total; i++) {
        if (dup_src[i] != UINT32_MAX) memcpy(raw_buf + (size_t)i * stride, raw_buf + (size_t)dup_src[i] * stride, rb);
    }
    v41_engram4_unpack_ring_rows(st, ei, raw_buf, n_total, hd);
}
#endif
typedef int ds4_core_v41_engram4_nonempty_tu;
