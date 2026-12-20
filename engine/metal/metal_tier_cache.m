/* metal_tier_cache.m — Apple Silicon Strata 专家级自适应分层缓存池 (L1 统一内存虚拟 Arena + L3 SSD F_NOCACHE 并发直读)。
 * 由 core_tier_plan.c 动态规划求解出的 (total_hot_slots, bounce_slots, exp_slot_bytes, layer_tiers) 完全驱动，零硬编码。
 * 仅分配一块 MTLResourceStorageModeShared 虚拟 Arena: 前段存每层 DQVL 头表 + 码本前缀，后段为全局热专家槽 + 周转槽。 */
#import "metal_v41.h"
#import <dispatch/dispatch.h>
#include "vq_fmt.h"

#define MTIER_MAX_LAYERS 64u
#define MTIER_MAX_BATCH  512u

typedef struct { uint64_t blob_off[3], span_off; uint32_t pay_len[3], rel_off[3], span_len; uint8_t contig; } mtier_exp;
typedef struct { int16_t layer, exp_id; uint8_t ref_bit, pinned; } mtier_slot;
typedef struct {
    uint8_t tier; uint32_t ver, n_exp, max_nc;
    uint64_t v3_cb_off, file_blob_off, file_blob_bytes, prefix_bytes;
    const uint8_t *host_blob; mtier_exp *exps; int32_t *exp_to_slot; uint16_t *exp_score;
} mtier_layer;
typedef struct { uint64_t off; uint32_t k; } mtier_pl_ent;

static id<MTLBuffer> g_mtier_arena;
static id g_mtier_res_set;

static struct {
    int active, io_fd, io_fd_owned;
    uint32_t n_layer, n_expert, total_hot_slots, total_slots, bounce_slots, hot_used, clock_hand, n_free;
    uint32_t *free_stack;
    uint64_t hdr_stride, slots_base, exp_slot_bytes, arena_bytes;
    uint8_t *arena_ptr;
    uint64_t vram_hits, ram_hits, ssd_hits, total_dec_layers;
    mtier_slot *slots; mtier_layer layers[MTIER_MAX_LAYERS];
} g_mtier;

static int mtier_pl_cmp(const void *a, const void *b) {
    const mtier_pl_ent *x = (const mtier_pl_ent *)a, *y = (const mtier_pl_ent *)b;
    if (x->off != y->off) return x->off < y->off ? -1 : 1;
    return x->k < y->k ? -1 : (x->k > y->k ? 1 : 0);
}

static int mtier_pread_all(int fd, void *dst, size_t len, uint64_t file_off) {
    uint8_t *p = (uint8_t *)dst;
    size_t got = 0;
    while (got < len) {
        ssize_t n = pread(fd, p + got, len - got, (off_t)(file_off + got));
        if (n < 0) { if (errno == EINTR) continue; return 0; }
        if (n == 0) return 0;
        got += (size_t)n;
    }
    return 1;
}

static int mtier_read_blob(uint64_t file_off, void *dst, size_t len, const uint8_t *fallback_src) {
    if (g_mtier.io_fd >= 0) return mtier_pread_all(g_mtier.io_fd, dst, len, file_off);
    if (!fallback_src) return 0;
    memcpy(dst, fallback_src, len);
    return 1;
}

static inline void mtier_write_slot_tab(uint32_t layer, uint32_t e, uint32_t arena_slot) {
    const mtier_exp *ex = &g_mtier.layers[layer].exps[e];
    const uint64_t vblob_abs = (uint64_t)layer * g_mtier.hdr_stride;
    const uint64_t slot_abs = g_mtier.slots_base + (uint64_t)arena_slot * g_mtier.exp_slot_bytes;
    uint64_t *tab = (uint64_t *)(g_mtier.arena_ptr + vblob_abs + 16u + (size_t)e * 24u);
    for (int w = 0; w < 3; w++)
        tab[w] = ex->pay_len[w] ? ((slot_abs - vblob_abs) + (uint64_t)ex->rel_off[w]) : 0ull;
}

static inline void mtier_clear_slot_tab(uint32_t layer, uint32_t e) {
    uint64_t *tab = (uint64_t *)(g_mtier.arena_ptr + (uint64_t)layer * g_mtier.hdr_stride + 16u + (size_t)e * 24u);
    tab[0] = 0ull; tab[1] = 0ull; tab[2] = 0ull;
}

static inline void mtier_score_bump(mtier_layer *ls, uint32_t e, uint16_t delta) {
    const uint32_t nv = (uint32_t)ls->exp_score[e] + (uint32_t)delta;
    ls->exp_score[e] = nv > 65000u ? 65000u : (uint16_t)nv;
}

static void mtier_maybe_age_scores(void) {
    if ((++g_mtier.total_dec_layers & 4095ull) != 0ull) return;
    for (uint32_t l = 0; l < g_mtier.n_layer; l++) {
        mtier_layer *ls = &g_mtier.layers[l];
        if (!ls->tier || !ls->exp_score) continue;
        for (uint32_t e = 0; e < ls->n_exp; e++) ls->exp_score[e] >>= 1;
    }
}

/* <50us MTLSharedEvent 同步: 等待已排入的路由核与前层 MoE 核彻底完工，同时保持批编码器打开。 */
static int mtier_sync_fast(void) {
    if (!g_initialized) return 1;
    if (!g_batch_cb) return v41_host_sync();
    @autoreleasepool {
        const uint64_t ev = ds4_gpu_tp_signal_after_batch();
        if (!ev) return v41_host_sync();
        ds4_gpu_close_batch_encoder();
        id<MTLCommandBuffer> cb = g_batch_cb;
        g_batch_cb = nil;
        [cb commit];
        if (!ds4_gpu_tp_host_wait(ev) && !ds4_gpu_wait_command_buffer(cb, "tier sync")) return 0;
        int ok = ds4_gpu_wait_pending_command_buffers("tier sync");
        [g_pending_cbs addObject:cb];
        g_batch_cb = [g_queue commandBuffer];
        return (g_batch_cb != nil) && ok;
    }
}

void ds4_metal_tier_shutdown(void) {
#if TARGET_OS_OSX
    if (@available(macOS 15.0, *)) {
        if (g_mtier_res_set) {
            if (g_queue) [g_queue removeResidencySet:g_mtier_res_set];
            [g_mtier_res_set endResidency];
            [g_mtier_res_set removeAllAllocations];
            g_mtier_res_set = nil;
        }
    }
#endif
    g_mtier_arena = nil; g_mtier.arena_ptr = NULL;
    if (g_mtier.io_fd_owned && g_mtier.io_fd >= 0) close(g_mtier.io_fd);
    free(g_mtier.free_stack); free(g_mtier.slots);
    for (uint32_t l = 0; l < MTIER_MAX_LAYERS; l++) {
        free(g_mtier.layers[l].exps); free(g_mtier.layers[l].exp_to_slot); free(g_mtier.layers[l].exp_score);
    }
    memset(&g_mtier, 0, sizeof g_mtier); g_mtier.io_fd = -1;
}

static int mtier_parse_layer(uint32_t l, const uint8_t *hb, uint64_t f_off, uint64_t f_bytes,
                             uint8_t tier, uint64_t *max_prefix, uint64_t *max_slot_b) {
    uint8_t h16[16];
    if (!mtier_read_blob(f_off, h16, 16u, hb) || !ds4vq_blob_ok(h16, (size_t)f_bytes)) {
        fprintf(stderr, "ds4: [tier-metal] L%u VQ blob 头不合法\n", l);
        return 0;
    }
    if (g_mtier.io_fd >= 0 && hb) {
        const size_t pg = (size_t)getpagesize();
        const uintptr_t base = (uintptr_t)hb & ~(pg - 1u);
        (void)madvise((void *)base, (size_t)(((uintptr_t)hb - base) + (size_t)f_bytes), MADV_RANDOM);
    }
    mtier_layer *ls = &g_mtier.layers[l];
    ls->tier = tier; ls->ver = ds4vq_blob_ver(h16); ls->n_exp = ds4vq_blob_nexp(h16);
    ls->file_blob_off = f_off; ls->file_blob_bytes = f_bytes; ls->host_blob = hb;

    const uint32_t ns = ls->n_exp * 3u;
    uint64_t *offs = (uint64_t *)malloc((size_t)ns * sizeof(uint64_t));
    mtier_pl_ent *pl = (mtier_pl_ent *)malloc((size_t)ns * sizeof(mtier_pl_ent));
    if (!offs || !pl || !mtier_read_blob(f_off + 16u, offs, (size_t)ns * 8u, hb ? hb + 16u : NULL)) {
        free(offs); free(pl); return 0;
    }
    uint32_t npl = 0u;
    for (uint32_t k = 0; k < ns; k++) {
        if (!offs[k]) continue;
        if (offs[k] + 32u > f_bytes) { free(offs); free(pl); return 0; }
        pl[npl++] = (mtier_pl_ent){ offs[k], k };
    }
    free(offs);
    if (npl == 0u) { free(pl); return 0; }
    qsort(pl, npl, sizeof(mtier_pl_ent), mtier_pl_cmp);
    ls->prefix_bytes = pl[0].off;
    if (ls->prefix_bytes > *max_prefix) *max_prefix = ls->prefix_bytes;

    /* 采样首个矩阵头获取码本大小与 v3 cb_off (零全盘 mmap 扫描) */
    uint8_t mh[32];
    if (mtier_read_blob(f_off + pl[0].off, mh, 32u, hb ? hb + pl[0].off : NULL)) {
        uint16_t n16 = 0; uint64_t cbo = 0;
        memcpy(&n16, mh + 6, 2); memcpy(&cbo, mh + 24, 8);
        ls->max_nc = n16;
        if (ls->ver == 3u && cbo + (uint64_t)n16 * 8u <= ls->prefix_bytes) ls->v3_cb_off = cbo;
    }

    ls->exps = (mtier_exp *)calloc(ls->n_exp, sizeof(mtier_exp));
    ls->exp_to_slot = (int32_t *)malloc((size_t)ls->n_exp * sizeof(int32_t));
    ls->exp_score = (uint16_t *)calloc(ls->n_exp, sizeof(uint16_t));
    if (!ls->exps || !ls->exp_to_slot || !ls->exp_score) { free(pl); return 0; }
    for (uint32_t e = 0; e < ls->n_exp; e++) ls->exp_to_slot[e] = -1;

    for (uint32_t i = 0; i < npl; i++) {
        const uint64_t o = pl[i].off, plen = (i + 1u < npl ? pl[i + 1u].off : f_bytes) - o;
        ls->exps[pl[i].k / 3u].blob_off[pl[i].k % 3u] = o;
        ls->exps[pl[i].k / 3u].pay_len[pl[i].k % 3u] = (uint32_t)plen;
    }
    free(pl);

    for (uint32_t e = 0; e < ls->n_exp; e++) {
        mtier_exp *ex = &ls->exps[e];
        uint64_t mn = UINT64_MAX, mx = 0ull, sum = 0ull;
        for (int w = 0; w < 3; w++) {
            if (!ex->pay_len[w]) continue;
            if (ex->blob_off[w] < mn) mn = ex->blob_off[w];
            if (ex->blob_off[w] + ex->pay_len[w] > mx) mx = ex->blob_off[w] + ex->pay_len[w];
            sum += ex->pay_len[w];
        }
        uint64_t need = 0ull;
        if (sum > 0ull && mx - mn == sum) {
            ex->contig = 1u; ex->span_off = mn; ex->span_len = (uint32_t)sum;
            for (int w = 0; w < 3; w++) ex->rel_off[w] = ex->pay_len[w] ? (uint32_t)(ex->blob_off[w] - mn) : 0u;
            need = (sum + 127ull) & ~127ull;
        } else {
            uint32_t cur = 0u;
            for (int w = 0; w < 3; w++) {
                if (!ex->pay_len[w]) continue;
                cur = (cur + 15u) & ~15u; ex->rel_off[w] = cur; cur += ex->pay_len[w];
            }
            need = ((uint64_t)cur + 127ull) & ~127ull;
        }
        if (need > *max_slot_b) *max_slot_b = need;
    }
    return 1;
}

static void mtier_open_io_fd(const void *model_map, uint64_t model_size, uint64_t probe_off) {
    g_mtier.io_fd = -1; g_mtier.io_fd_owned = 0;
    if (g_model_fd < 0 || g_model_fd_conflict || model_map != g_model_map_ptr || model_size != g_model_map_size) return;
    char path[MAXPATHLEN];
    memset(path, 0, sizeof path);
    int fd = -1, owned = 0;
    if (fcntl(g_model_fd, F_GETPATH, path) == 0 && path[0]) {
        int nfd = open(path, O_RDONLY);
        if (nfd >= 0) {
            if (fcntl(nfd, F_NOCACHE, 1) != -1) { fd = nfd; owned = 1; }
            else close(nfd);
        }
    }
    if (fd < 0) fd = g_model_fd;
    uint8_t f16[16];
    if (probe_off + 16u > model_size || !mtier_pread_all(fd, f16, 16u, probe_off) ||
        memcmp(f16, (const uint8_t *)model_map + probe_off, 16u) != 0) {
        if (owned) close(fd);
        return;
    }
    g_mtier.io_fd = fd; g_mtier.io_fd_owned = owned;
}

void ds4_gpu_tier_set_vram_cap(uint64_t bytes) { (void)bytes; }
int  ds4_gpu_tier_active(void) { return g_mtier.active; }
void ds4_gpu_tier_stats(uint64_t *vh, uint64_t *rh, uint64_t *sh) {
    if (vh) *vh = __atomic_load_n(&g_mtier.vram_hits, __ATOMIC_RELAXED);
    if (rh) *rh = __atomic_load_n(&g_mtier.ram_hits, __ATOMIC_RELAXED);
    if (sh) *sh = __atomic_load_n(&g_mtier.ssd_hits, __ATOMIC_RELAXED);
}
void ds4_gpu_tier_usage(uint32_t *vu, uint32_t *vc, uint32_t *ru, uint32_t *rc) {
    if (vu) *vu = g_mtier.hot_used; if (vc) *vc = g_mtier.total_slots; if (ru) *ru = 0u; if (rc) *rc = 0u;
}
void ds4_gpu_tier_prefetch(uint32_t l, const ds4_gpu_tensor *s, const ds4_gpu_tensor *w, uint32_t ne, uint32_t ku) {
    (void)l; (void)s; (void)w; (void)ne; (void)ku;
}

int ds4_gpu_tier_init(const void *model_map, uint64_t model_size, uint32_t n_layer, uint32_t n_expert,
                      uint32_t total_hot_slots, uint32_t total_ram_slots, uint32_t bounce_slots,
                      uint64_t exp_slot_bytes, int preload_ram_all, const uint8_t *layer_tiers,
                      const uint64_t *blob_offsets, const uint64_t *blob_bytes) {
    (void)total_ram_slots; (void)preload_ram_all;
    ds4_metal_tier_shutdown();
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!model_map || n_layer == 0 || n_layer > MTIER_MAX_LAYERS || bounce_slots == 0 || !layer_tiers) return 0;

    const double t0 = ds4_gpu_now_ms();
    g_mtier.n_layer = n_layer; g_mtier.n_expert = n_expert ? n_expert : 256u; g_mtier.bounce_slots = bounce_slots;
    uint64_t first_off = UINT64_MAX;
    for (uint32_t l = 0; l < n_layer; l++) if (layer_tiers[l] != 0u && blob_bytes[l] > 0u) { first_off = blob_offsets[l]; break; }
    if (first_off == UINT64_MAX) return 1;
    mtier_open_io_fd(model_map, model_size, first_off);

    uint64_t max_prefix = 65536ull, max_slot_b = exp_slot_bytes;
    uint32_t total_exp_all = 0u, tiered_layers = 0u;
    for (uint32_t l = 0; l < n_layer; l++) {
        if (layer_tiers[l] == 0u) continue;
        if (blob_offsets[l] > model_size || blob_bytes[l] > model_size - blob_offsets[l] ||
            !mtier_parse_layer(l, (const uint8_t *)model_map + blob_offsets[l], blob_offsets[l],
                               blob_bytes[l], layer_tiers[l], &max_prefix, &max_slot_b)) { ds4_metal_tier_shutdown(); return 0; }
        total_exp_all += g_mtier.layers[l].n_exp; tiered_layers++;
    }

    g_mtier.hdr_stride = (max_prefix + 255ull) & ~127ull;
    g_mtier.slots_base = ((uint64_t)n_layer * g_mtier.hdr_stride + 255ull) & ~127ull;
    g_mtier.exp_slot_bytes = (max_slot_b + 127ull) & ~127ull;

    const uint64_t est_slot = exp_slot_bytes ? exp_slot_bytes : g_mtier.exp_slot_bytes;
    const uint64_t v_budget = (uint64_t)(total_hot_slots + bounce_slots) * est_slot;
    const uint64_t b_bytes = (uint64_t)bounce_slots * g_mtier.exp_slot_bytes;
    uint32_t adj_hot = v_budget > b_bytes ? (uint32_t)((v_budget - b_bytes) / g_mtier.exp_slot_bytes) : 0u;
    if (adj_hot > total_exp_all) adj_hot = total_exp_all;

    /* 严格守住 Metal 单块缓冲硬上限 maxBufferLength (如 M1 Pro 8 GiB / M4 8.88 GiB) */
    const uint64_t max_buf_raw = (uint64_t)[g_device maxBufferLength];
    const uint64_t max_buf = max_buf_raw > (32ull << 20) ? max_buf_raw - (16ull << 20) : max_buf_raw;
    if (max_buf > g_mtier.slots_base) {
        const uint64_t cap_slots = (max_buf - g_mtier.slots_base) / g_mtier.exp_slot_bytes;
        if ((uint64_t)adj_hot + (uint64_t)bounce_slots > cap_slots)
            adj_hot = cap_slots > bounce_slots ? (uint32_t)(cap_slots - bounce_slots) : 0u;
    }

    for (int attempt = 0; attempt < 4; attempt++) {
        g_mtier.total_hot_slots = adj_hot;
        g_mtier.total_slots = adj_hot + bounce_slots;
        g_mtier.arena_bytes = g_mtier.slots_base + (uint64_t)g_mtier.total_slots * g_mtier.exp_slot_bytes;
        g_mtier_arena = [g_device newBufferWithLength:(NSUInteger)g_mtier.arena_bytes options:MTLResourceStorageModeShared];
        if (g_mtier_arena || adj_hot == 0u) break;
        adj_hot = (adj_hot * 4u) / 5u;
    }
    if (!g_mtier_arena) {
        fprintf(stderr, "ds4: [tier-metal] 虚拟专家缓存池分配失败 (%.2f GiB)\n", (double)g_mtier.arena_bytes / 1073741824.0);
        ds4_metal_tier_shutdown(); return 0;
    }
    g_mtier_arena.label = @"ds4_strata_expert_arena";
    g_mtier.arena_ptr = (uint8_t *)[g_mtier_arena contents];
    memset(g_mtier.arena_ptr, 0, (size_t)g_mtier.slots_base);

    for (uint32_t l = 0; l < n_layer; l++) {
        mtier_layer *ls = &g_mtier.layers[l];
        if (!ls->tier) continue;
        uint8_t *vblob = g_mtier.arena_ptr + (uint64_t)l * g_mtier.hdr_stride;
        if (!mtier_read_blob(ls->file_blob_off, vblob, (size_t)ls->prefix_bytes, ls->host_blob)) {
            ds4_metal_tier_shutdown(); return 0;
        }
        memset(vblob + 16u, 0, (size_t)ls->n_exp * 24u);
    }

    g_mtier.slots = (mtier_slot *)malloc((size_t)g_mtier.total_slots * sizeof(mtier_slot));
    g_mtier.free_stack = (uint32_t *)malloc((size_t)g_mtier.total_slots * sizeof(uint32_t));
    if (!g_mtier.slots || !g_mtier.free_stack) { ds4_metal_tier_shutdown(); return 0; }
    for (uint32_t i = 0; i < g_mtier.total_slots; i++) {
        g_mtier.slots[i] = (mtier_slot){ -1, -1, 0u, 0u };
        g_mtier.free_stack[i] = g_mtier.total_slots - 1u - i;
    }
    g_mtier.n_free = g_mtier.total_slots;

#if TARGET_OS_OSX
    if (!ds4_gpu_no_residency()) {
        if (@available(macOS 15.0, *)) {
            MTLResidencySetDescriptor *desc = [[MTLResidencySetDescriptor alloc] init];
            desc.label = @"ds4_strata_arena"; desc.initialCapacity = 1;
            NSError *err = nil;
            g_mtier_res_set = [g_device newResidencySetWithDescriptor:desc error:&err];
            if (g_mtier_res_set) {
                [g_mtier_res_set addAllocation:g_mtier_arena];
                [g_mtier_res_set commit];
                [g_mtier_res_set requestResidency];
                [g_queue addResidencySet:g_mtier_res_set];
            }
        }
    }
#endif
    g_mtier.active = 1;
    fprintf(stderr,
            "ds4: [tier-metal] Strata 虚拟专家池就绪: %.2f GiB (热槽 %u/%u + 周转 %u, 槽宽 %.2f MiB, 前缀 %.2f MiB×%u, %s) 用时 %.2fs\n",
            (double)g_mtier.arena_bytes / 1073741824.0, g_mtier.total_hot_slots, total_exp_all, g_mtier.bounce_slots,
            (double)g_mtier.exp_slot_bytes / 1048576.0, (double)g_mtier.hdr_stride / 1048576.0, tiered_layers,
            g_mtier.io_fd_owned ? "F_NOCACHE 并发直读" : (g_mtier.io_fd >= 0 ? "pread 直读" : "内存视图拷贝"),
            (ds4_gpu_now_ms() - t0) / 1000.0);
    return 1;
}

static int mtier_find_victim(uint32_t *out_slot) {
    const uint32_t N = g_mtier.total_slots;
    if (N == 0u) return 0;
    uint32_t victim = N, inspected = 0u;
    uint16_t best_sc = 0xffffu;
    for (uint32_t pass = 0; pass < N * 2u; pass++) {
        const uint32_t c = g_mtier.clock_hand;
        g_mtier.clock_hand = (c + 1u) % N;
        mtier_slot *sl = &g_mtier.slots[c];
        if (sl->layer < 0 || sl->exp_id < 0 || sl->pinned) continue;
        if (sl->ref_bit) { sl->ref_bit = 0u; continue; }
        const uint16_t sc = g_mtier.layers[sl->layer].exp_score[sl->exp_id];
        if (victim >= N || sc < best_sc) { victim = c; best_sc = sc; }
        if (++inspected >= 64u || best_sc == 0u) break;
    }
    if (victim >= N) return 0;
    *out_slot = victim;
    return 1;
}

static int mtier_load_one_expert(uint32_t layer, uint32_t e, uint32_t slot) {
    const mtier_layer *ls = &g_mtier.layers[layer];
    const mtier_exp *ex = &ls->exps[e];
    uint8_t *dst = g_mtier.arena_ptr + g_mtier.slots_base + (uint64_t)slot * g_mtier.exp_slot_bytes;
    if (ex->contig) {
        return !ex->span_len || mtier_read_blob(ls->file_blob_off + ex->span_off, dst, ex->span_len,
                                                ls->host_blob ? ls->host_blob + ex->span_off : NULL);
    }
    for (int w = 0; w < 3; w++) {
        if (!ex->pay_len[w]) continue;
        if (!mtier_read_blob(ls->file_blob_off + ex->blob_off[w], dst + ex->rel_off[w], ex->pay_len[w],
                             ls->host_blob ? ls->host_blob + ex->blob_off[w] : NULL)) return 0;
    }
    return 1;
}

static int mtier_stage_experts(uint32_t layer, const uint32_t *uniq, uint32_t n_uniq,
                               const uint32_t *cnts, int is_decode) {
    mtier_layer *ls = &g_mtier.layers[layer];
    if (n_uniq > g_mtier.total_slots) return 0;
    if (is_decode) mtier_maybe_age_scores();

    uint32_t miss_e[MTIER_MAX_BATCH], miss_s[MTIER_MAX_BATCH], pinned_s[MTIER_MAX_BATCH];
    uint32_t n_miss = 0u, n_pin = 0u;
    uint64_t hits = 0u;
    for (uint32_t i = 0; i < n_uniq; i++) {
        const uint32_t e = uniq[i];
        if (e >= ls->n_exp) continue;
        const uint16_t bump = is_decode ? 8u : (uint16_t)(cnts ? (cnts[i] > 16u ? 16u : cnts[i]) : 1u);
        mtier_score_bump(ls, e, bump);
        const int32_t s = ls->exp_to_slot[e];
        if (s >= 0) { g_mtier.slots[s].ref_bit = 1u; g_mtier.slots[s].pinned = 1u; pinned_s[n_pin++] = (uint32_t)s; hits++; }
        else miss_e[n_miss++] = e;
    }
    if (hits) __atomic_add_fetch(&g_mtier.vram_hits, hits, __ATOMIC_RELAXED);

    int alloc_ok = 1;
    for (uint32_t i = 0; i < n_miss; i++) {
        uint32_t s = 0u;
        if (g_mtier.n_free > 0u) { s = g_mtier.free_stack[--g_mtier.n_free]; g_mtier.hot_used++; }
        else if (mtier_find_victim(&s)) {
            const uint32_t vl = (uint32_t)g_mtier.slots[s].layer, ve = (uint32_t)g_mtier.slots[s].exp_id;
            g_mtier.layers[vl].exp_to_slot[ve] = -1;
            mtier_clear_slot_tab(vl, ve);
        } else { alloc_ok = 0; break; }
        g_mtier.slots[s] = (mtier_slot){ (int16_t)layer, (int16_t)miss_e[i], 1u, 1u };
        ls->exp_to_slot[miss_e[i]] = (int32_t)s;
        miss_s[i] = s;
        pinned_s[n_pin++] = s;
    }
    for (uint32_t i = 0; i < n_pin; i++) g_mtier.slots[pinned_s[i]].pinned = 0u;
    if (!alloc_ok) return 0;

    if (n_miss > 0u) {
        __atomic_add_fetch(&g_mtier.ssd_hits, (uint64_t)n_miss, __ATOMIC_RELAXED);
        __block int io_ok = 1;
        if (n_miss == 1u) {
            io_ok = mtier_load_one_expert(layer, miss_e[0], miss_s[0]);
        } else {
            const uint32_t *me = miss_e, *ms = miss_s;
            dispatch_apply(n_miss, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t idx) {
                if (!mtier_load_one_expert(layer, me[idx], ms[idx])) __atomic_store_n(&io_ok, 0, __ATOMIC_RELAXED);
            });
        }
        if (!io_ok) {
            for (uint32_t i = 0; i < n_miss; i++) {
                const uint32_t e = miss_e[i], s = miss_s[i];
                ls->exp_to_slot[e] = -1; mtier_clear_slot_tab(layer, e);
                g_mtier.slots[s] = (mtier_slot){ -1, -1, 0u, 0u };
                g_mtier.free_stack[g_mtier.n_free++] = s;
                if (g_mtier.hot_used > 0u) g_mtier.hot_used--;
            }
            return 0;
        }
        for (uint32_t i = 0; i < n_miss; i++) mtier_write_slot_tab(layer, miss_e[i], miss_s[i]);
    }
    return 1;
}

int ds4_metal_tier_layer_active(uint32_t layer) {
    return g_mtier.active && layer < g_mtier.n_layer && g_mtier.layers[layer].tier != 0u;
}
uint32_t ds4_metal_tier_max_batch(void) {
    return g_mtier.total_slots > MTIER_MAX_BATCH ? MTIER_MAX_BATCH : g_mtier.total_slots;
}
int ds4_metal_tier_v3_cb(uint32_t layer, const uint8_t **vblob_out, uint64_t *cb_off_out, uint32_t *nc_out) {
    if (!ds4_metal_tier_layer_active(layer)) return 0;
    const mtier_layer *ls = &g_mtier.layers[layer];
    if (ls->ver != 3u || !ls->max_nc || ls->v3_cb_off + (uint64_t)ls->max_nc * 8u > ls->prefix_bytes) return 0;
    if (vblob_out) *vblob_out = g_mtier.arena_ptr + (uint64_t)layer * g_mtier.hdr_stride;
    if (cb_off_out) *cb_off_out = ls->v3_cb_off;
    if (nc_out) *nc_out = ls->max_nc;
    return 1;
}

int ds4_metal_tier_prepare_decode(uint32_t layer, const ds4_gpu_tensor *sel, uint32_t n_tok, uint32_t k_used,
                                  id<MTLBuffer> __strong *arena_out, uint64_t *blob_off_out, uint32_t *max_nc_out) {
    if (!ds4_metal_tier_layer_active(layer) || !sel || !arena_out || !blob_off_out) return 0;
    const uint64_t npair = (uint64_t)n_tok * (uint64_t)k_used;
    if (npair == 0u || npair > MTIER_MAX_BATCH || !mtier_sync_fast()) return 0;
    id<MTLBuffer> sb = ds4_gpu_tensor_buffer(sel);
    if (!sb) return 0;
    const int32_t *sp = (const int32_t *)((const uint8_t *)[sb contents] + ds4_gpu_tensor_offset(sel));
    const mtier_layer *ls = &g_mtier.layers[layer];
    uint32_t uniq[MTIER_MAX_BATCH], n_uniq = 0u;
    for (uint64_t p = 0; p < npair; p++) {
        const int32_t e = sp[p];
        if (e < 0 || (uint32_t)e >= ls->n_exp) continue;
        int dup = 0;
        for (uint32_t j = 0; j < n_uniq; j++) if (uniq[j] == (uint32_t)e) { dup = 1; break; }
        if (!dup) uniq[n_uniq++] = (uint32_t)e;
    }
    if (n_uniq > 0u && !mtier_stage_experts(layer, uniq, n_uniq, NULL, 1)) return 0;
    *arena_out = g_mtier_arena;
    *blob_off_out = (uint64_t)layer * g_mtier.hdr_stride;
    if (max_nc_out) *max_nc_out = ls->max_nc;
    return 1;
}

int ds4_metal_tier_prepare_prefill(uint32_t layer, const uint32_t *exps, const uint32_t *cnts, uint32_t n_exps,
                                   int need_sync, id<MTLBuffer> __strong *arena_out, uint64_t *blob_off_out, uint32_t *max_nc_out) {
    if (!ds4_metal_tier_layer_active(layer) || !arena_out || !blob_off_out) return 0;
    if (need_sync && !mtier_sync_fast()) return 0;
    if (n_exps > 0u && !mtier_stage_experts(layer, exps, n_exps, cnts, 0)) return 0;
    *arena_out = g_mtier_arena;
    *blob_off_out = (uint64_t)layer * g_mtier.hdr_stride;
    if (max_nc_out) *max_nc_out = g_mtier.layers[layer].max_nc;
    return 1;
}
