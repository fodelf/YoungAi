/* cuda_v41_q4k_cache.inc.cu — Per-layer ring and persistent cross-layer Q4_K -> BF16 weight caches.
 * Included immediately before cuda_v41_q4k.inc.cu so both forward GEMM and backward transpose GEMM
 * reuse the exact same dequantized BF16 weights with zero redundant Q4_K unpacking. */

#define V41_WCACHE_BYTES (384ull << 20)
#define V41_WCACHE_SLOTS 32u
#define V41_PWC_SLOTS    512u
#define V41_PWC_MAX_BYTES (5ull << 30)
#define V41_PWC_HEADROOM  (12ull << 30)

static struct {
    int on;
    uint8_t *buf;
    uint64_t cap, head;
    uint32_t n;
    uint64_t key[V41_WCACHE_SLOTS], at[V41_WCACHE_SLOTS], bytes[V41_WCACHE_SLOTS];
} g_v41_wc;

static struct {
    int on;
    uint32_t n;
    uint64_t used, cap;
    const void *map[V41_PWC_SLOTS];
    uint64_t off[V41_PWC_SLOTS], elems[V41_PWC_SLOTS];
    __nv_bfloat16 *ptr[V41_PWC_SLOTS];
} g_v41_pwc;

static void v41_pwc_clear(void) {
    if (g_v41_pwc.n) {
        (void)cudaDeviceSynchronize();
        for (uint32_t i = 0; i < g_v41_pwc.n; i++) {
            if (g_v41_pwc.ptr[i]) cudaFree(g_v41_pwc.ptr[i]);
            g_v41_pwc.ptr[i] = NULL;
        }
    }
    g_v41_pwc.n = 0u;
    g_v41_pwc.used = 0u;
    g_v41_pwc.on = 0;
}

static const __nv_bfloat16 *v41_pwc_find(const void *model_map, uint64_t off, uint64_t elems) {
    if (!g_v41_pwc.on) return NULL;
    for (uint32_t i = 0; i < g_v41_pwc.n; i++) {
        if (g_v41_pwc.off[i] == off && g_v41_pwc.elems[i] == elems && g_v41_pwc.map[i] == model_map)
            return g_v41_pwc.ptr[i];
    }
    return NULL;
}

static __nv_bfloat16 *v41_pwc_alloc(const void *model_map, uint64_t off, uint64_t elems) {
    if (!g_v41_pwc.on || g_v41_pwc.n >= V41_PWC_SLOTS) return NULL;
    const uint64_t bytes = elems * sizeof(__nv_bfloat16);
    if (bytes == 0u || bytes > g_v41_pwc.cap || g_v41_pwc.used + bytes > g_v41_pwc.cap) return NULL;
    __nv_bfloat16 *p = NULL;
    if (cudaMalloc((void **)&p, bytes) != cudaSuccess) {
        (void)cudaGetLastError();
        return NULL;
    }
    const uint32_t i = g_v41_pwc.n++;
    g_v41_pwc.map[i] = model_map;
    g_v41_pwc.off[i] = off;
    g_v41_pwc.elems[i] = elems;
    g_v41_pwc.ptr[i] = p;
    g_v41_pwc.used += bytes;
    return p;
}

/* mode=1: per-layer ring cache; mode=0: disable ring cache;
 * mode=2: enable persistent cross-layer Q4_K->BF16 cache (dynamic VRAM check);
 * mode=-1: disable and release persistent cache. */
int ds4_gpu_bwd_wcache(int mode) {
    static uint64_t said;
    if (mode < 0) {
        if (g_v41_pwc.n) {
            fprintf(stderr, "ds4: [bwd] releasing persistent Q4_K->BF16 cache (%u tensors, %.2f GiB)\n",
                    g_v41_pwc.n, (double)g_v41_pwc.used / 1073741824.0);
        }
        v41_pwc_clear();
        g_v41_wc.on = 0;
        return 1;
    }
    if (mode == 2) {
        if (g_v41_pwc.on) return 1;
        size_t free_b = 0, total_b = 0;
        if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) {
            (void)cudaGetLastError();
            return 1;
        }
        if ((uint64_t)free_b > V41_PWC_HEADROOM + (1ull << 30)) {
            uint64_t cap = (uint64_t)free_b - V41_PWC_HEADROOM;
            if (cap > V41_PWC_MAX_BYTES) cap = V41_PWC_MAX_BYTES;
            g_v41_pwc.cap = cap;
            g_v41_pwc.on = 1;
            fprintf(stderr, "ds4: [bwd] persistent Q4_K->BF16 cache enabled (cap %.2f GiB, free %.1f GiB)\n",
                    (double)cap / 1073741824.0, (double)free_b / 1073741824.0);
        }
        return 1;
    }
    if (g_v41_pwc.on) {
        g_v41_wc.on = 0;
        return 1;
    }
    if (!mode && g_v41_wc.on && g_v41_wc.head > said) {
        said = g_v41_wc.head;
        fprintf(stderr, "ds4: [bwd] 层内 bf16 权重缓存: 一层 %u 块 %.0f MB(池 %.0f MB)\n",
                g_v41_wc.n, (double)said / 1048576.0, (double)V41_WCACHE_BYTES / 1048576.0);
    }
    g_v41_wc.on = mode ? 1 : 0;
    if (mode) { g_v41_wc.n = 0; g_v41_wc.head = 0; }
    return 1;
}

static const __nv_bfloat16 *v41_wc_find(uint64_t off) {
    if (!g_v41_wc.on) return NULL;
    for (uint32_t i = 0; i < g_v41_wc.n; i++)
        if (g_v41_wc.key[i] == off) return (const __nv_bfloat16 *)(g_v41_wc.buf + g_v41_wc.at[i]);
    return NULL;
}

static __nv_bfloat16 *v41_wc_alloc(uint64_t off, uint64_t elems) {
    if (!g_v41_wc.on) return NULL;
    const uint64_t bytes = (elems * 2u + 255u) & ~255ull;
    if (bytes > V41_WCACHE_BYTES / 2u) return NULL;
    if (!g_v41_wc.buf) {
        if (cudaMalloc((void **)&g_v41_wc.buf, V41_WCACHE_BYTES) != cudaSuccess) {
            (void)cudaGetLastError();
            g_v41_wc.on = 0;
            return NULL;
        }
        g_v41_wc.cap = V41_WCACHE_BYTES;
    }
    if (g_v41_wc.head + bytes > g_v41_wc.cap) g_v41_wc.head = 0;
    const uint64_t a = g_v41_wc.head, b = a + bytes;
    uint32_t k = 0;
    for (uint32_t i = 0; i < g_v41_wc.n; i++) {
        const uint64_t x = g_v41_wc.at[i], y = x + g_v41_wc.bytes[i];
        if (y <= a || x >= b) {
            g_v41_wc.key[k] = g_v41_wc.key[i];
            g_v41_wc.at[k] = x;
            g_v41_wc.bytes[k] = g_v41_wc.bytes[i];
            k++;
        }
    }
    g_v41_wc.n = k;
    if (g_v41_wc.n == V41_WCACHE_SLOTS) return NULL;
    g_v41_wc.key[g_v41_wc.n] = off;
    g_v41_wc.at[g_v41_wc.n] = a;
    g_v41_wc.bytes[g_v41_wc.n] = bytes;
    g_v41_wc.n++;
    g_v41_wc.head = b;
    return (__nv_bfloat16 *)(g_v41_wc.buf + a);
}
