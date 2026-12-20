/* cuda_tier_io.inc.cu — Strata v4 专家级全局三层缓存: 无锁预锁页池/直拷双条带 O_DIRECT/元数据。 */

#define TIER_MAX_LAYERS 64u
#define TIER_DMA_SLOTS  32u
#define TIER_IO_WORKERS 8u
#define TIER_MAX_SLABS  1024u
#define TIER_MAX_BATCH  512u

typedef struct {
    uint64_t blob_off[3];
    uint32_t pay_len[3];
    uint32_t rel_off[3];
    uint32_t rows[3];
    uint32_t slot_used_b;
} tier_exp_meta;

typedef struct {
    int16_t  layer;
    int16_t  exp_id;
    uint16_t freq;
    uint8_t  ref_bit;
    uint8_t  pinned_batch;
} tier_vram_entry;

typedef struct {
    int16_t  layer;
    int16_t  exp_id;
    uint16_t freq;
    uint8_t  ref_bit;
    uint8_t  pinned_io;
} tier_ram_entry;

typedef struct {
    uint8_t *base;
    size_t   bytes;
    uint32_t n_slots;
    int      pinned;
    int      ready;
} tier_ram_slab;

typedef struct {
    uint8_t        tier;
    uint32_t       ver, nc, n_exp;
    uint64_t       file_blob_off, file_blob_bytes;
    uint64_t       prefix_bytes;
    const uint8_t *host_blob;
    tier_exp_meta *exps;
    uint16_t      *exp_score;
    int32_t       *exp_to_vram;
    int32_t       *exp_to_ram;
    uint64_t      *slot_tab;
    uint64_t      *pinned_slot_tab;
    int            slot_tab_dirty;
} tier_layer_state;

typedef struct {
    uint32_t layer;
    uint32_t exp_id;
    uint8_t *dst;
    int32_t  ram_slot;
    uint32_t vram_slot;
    int      from_mmap;
    int      ok;
    int      done;
    int8_t   stripe_id;
    int8_t   stripe_half;
    uint32_t parent_idx;
    uint64_t stripe_off;
    uint64_t stripe_len;
} tier_fetch_job;

typedef struct {
    pthread_t th;
    uint32_t  id;
    uint8_t  *io_buf;
    size_t    io_cap;
    int       started;
} tier_worker_ctx;

typedef struct {
    uint32_t exp_id;
    uint32_t _pad;
    uint64_t off[3];
} tier_slot_patch;

static struct {
    int              active, preload_ram_all, preload_excl, ram_pin_disabled, cuda_dev;
    uint32_t         n_layer, n_expert;
    uint32_t         total_hot_slots, total_vram_slots, bounce_slots, vram_hot_used, vram_clock;
    uint32_t        *vram_free, n_vram_free;
    uint32_t         total_ram_slots, ram_used_cnt, ram_swap_reserve, ram_clock;
    uint32_t        *ram_free, n_ram_free;
    uint32_t         slab_slots, n_slabs;
    uint64_t         hdr_stride, slots_base, exp_slot_bytes, arena_bytes;
    uint64_t         ram_pin_budget, ram_bytes_pinned, ram_bytes_alloc;
    uint8_t         *vram_arena;
    tier_vram_entry *vram_slots;
    tier_ram_entry  *ram_slots;
    tier_ram_slab    slabs[TIER_MAX_SLABS];
    uint8_t         *pinned_dma[TIER_DMA_SLOTS];
    uint32_t         n_dma_slots;
    uint64_t        *pinned_slot_pool;
    uint64_t         layer_tab_stride_u64;
    int32_t         *pinned_sel;
    cudaStream_t     h2d_st, d2h_st;
    cudaEvent_t      h2d_ev, d2h_ev, comp_done_ev, pipe_h2d_ev[2], pipe_comp_ev[2];
    int              h2d_ev_pending, d2h_ev_pending, comp_ev_pending;
    tier_slot_patch *patch_h, *patch_d;
    int32_t         *dec_sel_h[2], *dec_sel_d[2];
    int32_t         *pf_perm_h, *pf_inv_h;
    uint64_t         pf_perm_cap, pf_inv_cap;
    vqp_item        *pf_items_h;
    uint64_t         pf_items_cap;
    uint32_t         batch_vram_pinned[TIER_MAX_BATCH], n_batch_vram_pinned;
    uint32_t         inflight_ram_pinned[TIER_MAX_BATCH], n_inflight_ram_pinned;
    uint32_t         pending_ram_free[TIER_MAX_BATCH], n_pending_ram_free;
    uint32_t         pending_ram_unpin[TIER_MAX_BATCH], n_pending_ram_unpin;
    uint32_t         pending_vram_free[TIER_MAX_BATCH], n_pending_vram_free;
    uint32_t         prev_bounce_vslots[TIER_MAX_BATCH], prev_bounce_layers[TIER_MAX_BATCH];
    uint32_t         prev_bounce_exps[TIER_MAX_BATCH], n_prev_bounce;
    uint64_t         vram_hits, ram_hits, ssd_hits, total_decode_layers;
    uint64_t         l1_demotions, l1_admit_rejects, l2_admit_rejects, init_slabs_pinned;
    double           prof_ssd_ms, prof_h2d_ms, prof_pin_ms, prof_sync_ms, prof_sel_ms;
    tier_layer_state layers[TIER_MAX_LAYERS];

    uint32_t         stripe_done[3];
    int              stripe_ok[3];
    pthread_mutex_t  mu;
    pthread_cond_t   cv_work, cv_done, cv_step;
    int              pool_up, pool_stop;
    tier_fetch_job  *caller_jobs, pool_jobs[TIER_MAX_BATCH + 8u];
    uint32_t         n_jobs, n_pool_jobs, next_idx, done_cnt;
    tier_worker_ctx  workers[TIER_IO_WORKERS];
} g_tier;

static void tier_apply_vsp_expert(const tier_layer_state *ls, uint32_t e, uint8_t *slot_buf);

void ds4_gpu_query_vram(uint64_t *free_b, uint64_t *total_b) {
    size_t fb = 0, tb = 0;
    if (cudaMemGetInfo(&fb, &tb) != cudaSuccess) { (void)cudaGetLastError(); fb = 0; tb = 0; }
    if (free_b) *free_b = (uint64_t)fb;
    if (total_b) *total_b = (uint64_t)tb;
}

void ds4_gpu_tier_set_vram_cap(uint64_t bytes) { g_tier_vram_cache_cap = bytes; }
int  ds4_gpu_tier_active(void) { return g_tier.active; }
void ds4_gpu_tier_stats(uint64_t *vh, uint64_t *rh, uint64_t *sh) {
    if (vh) *vh = __atomic_load_n(&g_tier.vram_hits, __ATOMIC_RELAXED);
    if (rh) *rh = __atomic_load_n(&g_tier.ram_hits, __ATOMIC_RELAXED);
    if (sh) *sh = __atomic_load_n(&g_tier.ssd_hits, __ATOMIC_RELAXED);
}
void ds4_gpu_tier_usage(uint32_t *vu, uint32_t *vc, uint32_t *ru, uint32_t *rc) {
    if (vu) *vu = g_tier.vram_hot_used;
    if (vc) *vc = g_tier.total_hot_slots;
    if (ru) *ru = g_tier.ram_used_cnt;
    if (rc) *rc = g_tier.total_ram_slots;
}

static int cuda_tier_handles_layer(uint32_t layer) {
    return g_tier.active && layer < g_tier.n_layer && g_tier.layers[layer].tier != 0u;
}

static inline int32_t tier_vram_pop_free(void) {
    return g_tier.n_vram_free > 0u ? (int32_t)g_tier.vram_free[--g_tier.n_vram_free] : -1;
}
static inline void tier_vram_push_free(uint32_t vs) {
    if (vs < g_tier.total_vram_slots && g_tier.n_vram_free < g_tier.total_vram_slots) {
        g_tier.vram_slots[vs] = (tier_vram_entry){ -1, -1, 0u, 0u, 0u };
        g_tier.vram_free[g_tier.n_vram_free++] = vs;
    }
}
static inline int32_t tier_ram_pop_free(void) {
    return g_tier.n_ram_free > 0u ? (int32_t)g_tier.ram_free[--g_tier.n_ram_free] : -1;
}
static inline void tier_ram_push_free(uint32_t rs) {
    if (rs < g_tier.total_ram_slots && g_tier.n_ram_free < g_tier.total_ram_slots) {
        g_tier.ram_slots[rs] = (tier_ram_entry){ -1, -1, 0u, 0u, 0u };
        g_tier.ram_free[g_tier.n_ram_free++] = rs;
    }
}

static uint64_t tier_host_mem_avail(void) {
#if defined(__linux__)
    FILE *mf = fopen("/proc/meminfo", "r");
    if (mf) {
        char line[256];
        unsigned long long kb = 0;
        while (fgets(line, sizeof line, mf)) {
            if (sscanf(line, "MemAvailable: %llu kB", &kb) == 1) { fclose(mf); return (uint64_t)kb * 1024ull; }
        }
        fclose(mf);
    }
#endif
    return 0ull;
}

struct tier_touch_arg { uint8_t *p; size_t a, b; };
static void *tier_touch_worker(void *arg) {
    const tier_touch_arg *ta = (const tier_touch_arg *)arg;
    for (size_t off = ta->a; off < ta->b; off += 4096u) {
        ((volatile uint8_t *)ta->p)[off] = 0u;
    }
    return NULL;
}

static void tier_touch_pages_parallel(uint8_t *base, size_t bytes) {
    if (!base || bytes == 0) return;
    if (bytes < (8u << 20)) {
        for (size_t off = 0; off < bytes; off += 4096u) ((volatile uint8_t *)base)[off] = 0u;
        return;
    }
    pthread_t th[8];
    tier_touch_arg args[8];
    const size_t step = ((bytes / 8u) + 4095u) & ~(size_t)4095u;
    for (int i = 0; i < 8; i++) {
        const size_t a = (size_t)i * step;
        const size_t b = (a + step < bytes) ? (a + step) : bytes;
        args[i] = (tier_touch_arg){ base, a < bytes ? a : bytes, a < bytes ? b : bytes };
        if (i > 0) (void)pthread_create(&th[i], NULL, tier_touch_worker, &args[i]);
    }
    tier_touch_worker(&args[0]);
    for (int i = 1; i < 8; i++) (void)pthread_join(th[i], NULL);
}

static void tier_alloc_slab_body(uint32_t si, int allow_pin, uint8_t **out_base, int *out_pinned) {
    *out_base = NULL; *out_pinned = 0;
    if (si >= g_tier.n_slabs) return;
    const size_t bytes = g_tier.slabs[si].bytes;
    const size_t align = bytes >= (2u << 20) ? (2u << 20) : 4096u;
    uint8_t *base = NULL;
    if (posix_memalign((void **)&base, align, bytes) != 0 || !base) return;
#if defined(__linux__) && defined(MADV_HUGEPAGE)
    if (bytes >= (2u << 20)) (void)madvise(base, bytes, MADV_HUGEPAGE);
#endif
    tier_touch_pages_parallel(base, bytes);
    int pinned = 0;
    if (allow_pin && !__atomic_load_n(&g_tier.ram_pin_disabled, __ATOMIC_RELAXED) &&
        g_tier.ram_bytes_pinned + bytes <= g_tier.ram_pin_budget) {
        const uint64_t avail = tier_host_mem_avail();
        const uint64_t margin = g_tier.ram_pin_budget >= (4ull << 30) ? (3584ull << 20) : (128ull << 20);
        if (avail == 0ull || avail > margin + (64ull << 20)) {
            if (cudaHostRegister(base, bytes, cudaHostRegisterDefault) == cudaSuccess) {
                pinned = 1;
            } else {
                (void)cudaGetLastError();
                __atomic_store_n(&g_tier.ram_pin_disabled, 1, __ATOMIC_RELAXED);
            }
        } else {
            __atomic_store_n(&g_tier.ram_pin_disabled, 1, __ATOMIC_RELAXED);
        }
    }
    *out_base = base; *out_pinned = pinned;
}

/* 运行期严禁调用 cudaHostRegister(会锁住全局 CUDA 上下文互斥量导致主线程 cudaMemcpyAsync 抖动 ~39ms) */
static uint8_t *tier_ram_slot_ptr(uint32_t rs, int ensure_alloc, int *is_pinned) {
    if (rs >= g_tier.total_ram_slots || g_tier.slab_slots == 0) { if (is_pinned) *is_pinned = 0; return NULL; }
    const uint32_t si = rs / g_tier.slab_slots, off = rs % g_tier.slab_slots;
    if (si >= g_tier.n_slabs) { if (is_pinned) *is_pinned = 0; return NULL; }
    tier_ram_slab *s = &g_tier.slabs[si];
    if (__atomic_load_n(&s->ready, __ATOMIC_ACQUIRE)) {
        if (is_pinned) *is_pinned = s->pinned;
        return s->base ? (s->base + (size_t)off * g_tier.exp_slot_bytes) : NULL;
    }
    if (!ensure_alloc) { if (is_pinned) *is_pinned = 0; return NULL; }
    uint8_t *base = NULL; int pinned = 0;
    const double tp0 = cuda_wall_sec();
    tier_alloc_slab_body(si, 0, &base, &pinned);
    g_tier.prof_pin_ms += (cuda_wall_sec() - tp0) * 1e3;
    s->base = base; s->pinned = 0;
    if (base) g_tier.ram_bytes_alloc += s->bytes;
    __atomic_store_n(&s->ready, 1, __ATOMIC_RELEASE);
    if (is_pinned) *is_pinned = 0;
    return base ? (base + (size_t)off * g_tier.exp_slot_bytes) : NULL;
}

static int tier_pread_range(uint64_t file_off, uint64_t bytes, uint8_t *io_buf, size_t io_cap, const uint8_t **out_ptr) {
    if (bytes == 0) { *out_ptr = io_buf; return 1; }
#if defined(__linux__) && defined(O_DIRECT)
    const int dfd = __atomic_load_n(&g_model_direct_fd, __ATOMIC_RELAXED);
    const uint64_t align = g_model_direct_align > 4096u ? g_model_direct_align : 4096u;
    if (dfd >= 0 && g_model_file_size > 0) {
        const uint64_t a_off = file_off & ~(align - 1ull);
        const uint64_t delta = file_off - a_off;
        const uint64_t r_len = (delta + bytes + align - 1ull) & ~(align - 1ull);
        if (r_len <= io_cap && a_off < g_model_file_size) {
            uint64_t got = 0;
            int err_code = 0;
            while (got < r_len) {
                const ssize_t n = pread(dfd, io_buf + got, (size_t)(r_len - got), (off_t)(a_off + got));
                if (n < 0) { if (errno == EINTR) continue; err_code = errno; break; }
                if (n == 0) break;
                got += (uint64_t)n;
            }
            if (err_code == 0 && got >= delta + bytes) { *out_ptr = io_buf + delta; return 1; }
            if (err_code == EINVAL || err_code == ENOTSUP || err_code == EOPNOTSUPP)
                __atomic_store_n(&g_model_direct_fd, -1, __ATOMIC_RELAXED);
        }
    }
#endif
    if (bytes > io_cap || g_model_fd < 0 || !cuda_pread_full(g_model_fd, io_buf, bytes, file_off)) return 0;
    cuda_model_drop_file_pages(file_off, bytes);
    *out_ptr = io_buf;
    return 1;
}

static int tier_exec_fetch_job(const tier_fetch_job *j, uint8_t *io_buf, size_t io_cap) {
    const tier_layer_state *ls = &g_tier.layers[j->layer];
    const tier_exp_meta *em = &ls->exps[j->exp_id];
    if (j->from_mmap) {
        memset(j->dst, 0, em->slot_used_b);
        for (int w = 0; w < 3; w++)
            if (em->pay_len[w]) memcpy(j->dst + em->rel_off[w], ls->host_blob + em->blob_off[w], em->pay_len[w]);
        tier_apply_vsp_expert(ls, j->exp_id, j->dst);
        return 1;
    }
    uint64_t lo = UINT64_MAX, hi = 0, sum_b = 0;
    for (int w = 0; w < 3; w++) {
        if (!em->pay_len[w]) continue;
        if (em->blob_off[w] < lo) lo = em->blob_off[w];
        if (em->blob_off[w] + em->pay_len[w] > hi) hi = em->blob_off[w] + em->pay_len[w];
        sum_b += em->pay_len[w];
    }
    if (sum_b == 0) return 1;
    if (hi - lo <= sum_b + 65536ull && hi - lo + 8192ull <= io_cap) {
        const uint8_t *src = NULL;
        if (!tier_pread_range(ls->file_blob_off + lo, hi - lo, io_buf, io_cap, &src)) return 0;
        for (int w = 0; w < 3; w++)
            if (em->pay_len[w]) memcpy(j->dst + em->rel_off[w], src + (em->blob_off[w] - lo), em->pay_len[w]);
    } else {
        for (int w = 0; w < 3; w++) {
            if (!em->pay_len[w]) continue;
            const uint8_t *src = NULL;
            if (!tier_pread_range(ls->file_blob_off + em->blob_off[w], em->pay_len[w], io_buf, io_cap, &src)) return 0;
            memcpy(j->dst + em->rel_off[w], src, em->pay_len[w]);
        }
    }
    tier_apply_vsp_expert(ls, j->exp_id, j->dst);
    return 1;
}

/* 直拷双条带 O_DIRECT: 两半 [lo, mid) 与 [mid, hi) 严格不交, 直接拷进 orig->dst 对应区间, 消除二次 memcpy */
static void tier_exec_striped_half(const tier_fetch_job *pj, uint8_t *io_buf, size_t io_cap) {
    const uint32_t sid = (uint32_t)pj->stripe_id;
    const tier_layer_state *ls = &g_tier.layers[pj->layer];
    tier_fetch_job *orig = &g_tier.caller_jobs[pj->parent_idx];
    const uint8_t *src = NULL;
    const int ok = tier_pread_range(ls->file_blob_off + pj->stripe_off, pj->stripe_len, io_buf, io_cap, &src);
    if (ok) {
        const tier_exp_meta *em = &ls->exps[orig->exp_id];
        const uint64_t r0 = pj->stripe_off, r1 = pj->stripe_off + pj->stripe_len;
        for (int w = 0; w < 3; w++) {
            if (!em->pay_len[w]) continue;
            const uint64_t w0 = em->blob_off[w], w1 = w0 + em->pay_len[w];
            const uint64_t ov0 = w0 > r0 ? w0 : r0;
            const uint64_t ov1 = w1 < r1 ? w1 : r1;
            if (ov1 > ov0) {
                memcpy(orig->dst + em->rel_off[w] + (ov0 - w0), src + (ov0 - r0), (size_t)(ov1 - ov0));
            }
        }
        __atomic_fetch_add(&g_tier.stripe_ok[sid], 1, __ATOMIC_RELAXED);
    }
    if (__atomic_add_fetch(&g_tier.stripe_done[sid], 1u, __ATOMIC_ACQ_REL) == 2u) {
        const int full_ok = (__atomic_load_n(&g_tier.stripe_ok[sid], __ATOMIC_RELAXED) == 2);
        if (full_ok) tier_apply_vsp_expert(ls, orig->exp_id, orig->dst);
        pthread_mutex_lock(&g_tier.mu);
        orig->ok = full_ok; orig->done = 1; g_tier.done_cnt++;
        pthread_cond_signal(&g_tier.cv_step);
        if (g_tier.done_cnt == g_tier.n_jobs) pthread_cond_signal(&g_tier.cv_done);
        pthread_mutex_unlock(&g_tier.mu);
    }
}

static void *tier_worker_main(void *arg) {
    tier_worker_ctx *w = (tier_worker_ctx *)arg;
    pthread_mutex_lock(&g_tier.mu);
    for (;;) {
        while (!g_tier.pool_stop && g_tier.next_idx >= g_tier.n_pool_jobs) pthread_cond_wait(&g_tier.cv_work, &g_tier.mu);
        if (g_tier.pool_stop) break;
        const uint32_t idx = g_tier.next_idx++;
        const tier_fetch_job pj = g_tier.pool_jobs[idx];
        pthread_mutex_unlock(&g_tier.mu);
        if (pj.stripe_id >= 0) { tier_exec_striped_half(&pj, w->io_buf, w->io_cap); pthread_mutex_lock(&g_tier.mu); continue; }
        const int ok = tier_exec_fetch_job(&pj, w->io_buf, w->io_cap);
        pthread_mutex_lock(&g_tier.mu);
        g_tier.caller_jobs[pj.parent_idx].ok = ok;
        g_tier.caller_jobs[pj.parent_idx].done = 1;
        g_tier.done_cnt++;
        pthread_cond_signal(&g_tier.cv_step);
        if (g_tier.done_cnt == g_tier.n_jobs) pthread_cond_signal(&g_tier.cv_done);
    }
    pthread_mutex_unlock(&g_tier.mu);
    return NULL;
}

static int tier_pool_start(uint64_t slot_bytes) {
    const size_t align = g_model_direct_align > 4096u ? (size_t)g_model_direct_align : 4096u;
    const size_t cap = (size_t)((slot_bytes + 65536ull + align * 2u + 4095ull) & ~4095ull);
    pthread_mutex_init(&g_tier.mu, NULL);
    pthread_cond_init(&g_tier.cv_work, NULL); pthread_cond_init(&g_tier.cv_done, NULL); pthread_cond_init(&g_tier.cv_step, NULL);
    g_tier.pool_stop = 0; g_tier.n_jobs = 0; g_tier.n_pool_jobs = 0;
    for (uint32_t i = 0; i < TIER_IO_WORKERS; i++) {
        g_tier.workers[i].id = i; g_tier.workers[i].io_cap = cap;
        if (posix_memalign((void **)&g_tier.workers[i].io_buf, align, cap) != 0) return 0;
        if (pthread_create(&g_tier.workers[i].th, NULL, tier_worker_main, &g_tier.workers[i]) != 0) return 0;
        g_tier.workers[i].started = 1;
    }
    g_tier.pool_up = 1;
    return 1;
}

static void tier_pool_submit(tier_fetch_job *jobs, uint32_t njob, int allow_stripe, size_t max_io_cap) {
    uint32_t np = 0;
    if (allow_stripe && njob >= 1u && njob <= 3u && !g_tier.preload_ram_all) {
        for (uint32_t i = 0; i < njob; i++) {
            const tier_exp_meta *em = &g_tier.layers[jobs[i].layer].exps[jobs[i].exp_id];
            uint64_t lo = UINT64_MAX, hi = 0, sum_b = 0;
            for (int w = 0; w < 3; w++) if (em->pay_len[w]) {
                if (em->blob_off[w] < lo) lo = em->blob_off[w];
                if (em->blob_off[w] + em->pay_len[w] > hi) hi = em->blob_off[w] + em->pay_len[w];
                sum_b += em->pay_len[w];
            }
            if (!jobs[i].from_mmap && sum_b > 0 && hi - lo <= sum_b + 65536ull &&
                hi - lo >= (2ull << 20) && hi - lo + 8192ull <= max_io_cap) {
                const uint64_t mid = ((lo + hi) / 2ull + 4095ull) & ~4095ull;
                if (mid > lo && mid < hi) {
                    g_tier.stripe_done[i] = 0u; g_tier.stripe_ok[i] = 0;
                    for (int8_t h = 0; h < 2; h++) {
                        tier_fetch_job pj = jobs[i];
                        pj.stripe_id = (int8_t)i; pj.stripe_half = h; pj.parent_idx = i;
                        pj.stripe_off = (h == 0) ? lo : mid;
                        pj.stripe_len = (h == 0) ? (mid - lo) : (hi - mid);
                        g_tier.pool_jobs[np++] = pj;
                    }
                    continue;
                }
            }
            tier_fetch_job pj = jobs[i];
            pj.stripe_id = -1; pj.parent_idx = i;
            g_tier.pool_jobs[np++] = pj;
        }
    } else {
        for (uint32_t i = 0; i < njob; i++) {
            g_tier.pool_jobs[np] = jobs[i];
            g_tier.pool_jobs[np].stripe_id = -1;
            g_tier.pool_jobs[np].parent_idx = i;
            np++;
        }
    }
    pthread_mutex_lock(&g_tier.mu);
    g_tier.caller_jobs = jobs;
    g_tier.n_jobs = njob;
    g_tier.n_pool_jobs = np;
    g_tier.next_idx = 0;
    g_tier.done_cnt = 0;
    pthread_cond_broadcast(&g_tier.cv_work);
    pthread_mutex_unlock(&g_tier.mu);
}

static int tier_pool_run(tier_fetch_job *jobs, uint32_t njob) {
    uint32_t off = 0;
    while (off < njob) {
        const uint32_t cnt = (njob - off) > TIER_MAX_BATCH ? TIER_MAX_BATCH : (njob - off);
        tier_pool_submit(jobs + off, cnt, 0, g_tier.workers[0].io_cap);
        pthread_mutex_lock(&g_tier.mu);
        while (g_tier.done_cnt < cnt) pthread_cond_wait(&g_tier.cv_done, &g_tier.mu);
        pthread_mutex_unlock(&g_tier.mu);
        for (uint32_t i = 0; i < cnt; i++) if (!jobs[off + i].ok) return 0;
        off += cnt;
    }
    return 1;
}
