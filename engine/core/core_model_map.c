/* core_model_map.c — model summary/find_tensor/加速器 span/tensor_data (机械拆分自 ds4.c, 重构阶段4)。 */
#include "core_internal.h"
#include "core_qwen4.h"
#include "vq_fmt.h"
#include <sys/statvfs.h>
static void print_size(uint64_t bytes) {
    const double gib = 1024.0 * 1024.0 * 1024.0;
    printf("%.2f GiB", (double)bytes / gib);
}

void model_summary(const ds4_model *m) {
    ds4_str name = {0};
    ds4_str arch = {0};
    uint32_t layers = 0;
    uint64_t ctx_train = 0;
    uint32_t n_head = 0;
    uint32_t n_head_kv = 0;
    uint32_t head_dim = 0;
    uint32_t n_swa = 0;
    uint32_t indexer_heads = 0;
    uint32_t indexer_head_dim = 0;
    uint32_t indexer_top_k = 0;
    uint32_t n_expert = 0;
    uint32_t n_expert_used = 0;
    uint32_t n_expert_groups = 0;
    uint32_t n_group_used = 0;
    uint64_t tensor_bytes = 0;
    uint64_t params = 0;

    model_get_string(m, "general.name", &name);
    model_get_string(m, "general.architecture", &arch);
    model_get_u32(m, "deepseek4.block_count", &layers);
    model_get_u64(m, "deepseek4.context_length", &ctx_train);
    model_get_u32(m, "deepseek4.attention.head_count", &n_head);
    model_get_u32(m, "deepseek4.attention.head_count_kv", &n_head_kv);
    model_get_u32(m, "deepseek4.attention.key_length", &head_dim);
    model_get_u32(m, "deepseek4.attention.sliding_window", &n_swa);
    model_get_u32(m, "deepseek4.attention.indexer.head_count", &indexer_heads);
    model_get_u32(m, "deepseek4.attention.indexer.key_length", &indexer_head_dim);
    model_get_u32(m, "deepseek4.attention.indexer.top_k", &indexer_top_k);
    model_get_u32(m, "deepseek4.expert_count", &n_expert);
    model_get_u32(m, "deepseek4.expert_used_count", &n_expert_used);
    model_get_u32(m, "deepseek4.expert_group_count", &n_expert_groups);
    model_get_u32(m, "deepseek4.expert_group_used_count", &n_group_used);

    for (uint64_t i = 0; i < m->n_tensors; i++) {
        tensor_bytes += m->tensors[i].bytes;
        params += m->tensors[i].elements;
    }

    printf("model: %.*s\n", (int)name.len, name.ptr);
    printf("arch:  %.*s\n", (int)arch.len, arch.ptr);
    printf("gguf:  v%u, %" PRIu64 " metadata keys, %" PRIu64 " tensors\n",
        m->version, m->n_kv, m->n_tensors);
    if (layers) printf("layers: %u\n", layers);
    if (ctx_train) printf("train context: %" PRIu64 "\n", ctx_train);
    if (n_head || n_head_kv || head_dim || n_swa) {
        printf("attention: heads=%u kv_heads=%u head_dim=%u swa=%u\n",
               n_head, n_head_kv, head_dim, n_swa);
    }
    if (indexer_heads || indexer_head_dim || indexer_top_k) {
        printf("indexer: heads=%u head_dim=%u top_k=%u\n",
               indexer_heads, indexer_head_dim, indexer_top_k);
    }
    if (n_expert || n_expert_used || n_expert_groups || n_group_used) {
        printf("experts: count=%u used=%u groups=%u groups_used=%u\n",
               n_expert, n_expert_used, n_expert_groups, n_group_used);
    }
    printf("file size: ");
    print_size(m->size);
    printf("\n");
    printf("tensor bytes described by GGUF: ");
    print_size(tensor_bytes);
    printf("\n");
    printf("logical parameters: %.2f B\n", (double)params / 1000000000.0);

    printf("tensor types:\n");
    for (uint32_t type = 0; type < sizeof(gguf_types)/sizeof(gguf_types[0]); type++) {
        uint64_t count = 0;
        uint64_t bytes = 0;
        for (uint64_t i = 0; i < m->n_tensors; i++) {
            if (m->tensors[i].type == type) {
                count++;
                bytes += m->tensors[i].bytes;
            }
        }
        if (count != 0) {
            printf("  %-8s %5" PRIu64 " tensors, ", tensor_type_name(type), count);
            print_size(bytes);
            printf("\n");
        }
    }

}

ds4_tensor *model_find_tensor(const ds4_model *m, const char *name) {
    const size_t len = strlen(name);
    for (uint64_t i = 0; i < m->n_tensors; i++) {
        if (m->tensors[i].name.len == len &&
            memcmp(m->tensors[i].name.ptr, name, len) == 0) {
            return &m->tensors[i];
        }
    }
    return NULL;
}

#ifndef DS4_NO_GPU
static bool parse_blk_vq_layer(ds4_str name, uint32_t *layer_out) {
    if (name.len < 22 || memcmp(name.ptr, "blk.", 4) != 0) return false;
    if (!memmem(name.ptr, name.len, ".ffn_exps_vq.blob", 17)) return false;
    uint32_t v = 0, i = 4;
    while (i < name.len && name.ptr[i] >= '0' && name.ptr[i] <= '9') v = v * 10u + (uint32_t)(name.ptr[i++] - '0');
    if (i == 4 || name.ptr[i] != '.' || v >= DS4_TIER_MAX_LAYERS) return false;
    *layer_out = v;
    return true;
}

static uint64_t v41_calc_kv_scratch_bytes(uint64_t v_avail, uint64_t dense_bytes) {
    if (DS4_MODEL_VARIANT == DS4_VARIANT_QWEN4 && DS4_N_LAYER > 0 && DS4_N_EMBD > 0) {
        const uint64_t ck = g_ds4_v41_chunk > 0 ? (uint64_t)g_ds4_v41_chunk : (uint64_t)DS4_V41_CHUNK;
        const uint64_t E = (uint64_t)DS4_N_EMBD, K = (uint64_t)DS4_N_EXPERT_USED, FF = (uint64_t)DS4_N_FF_EXP;
        /* KV 缓存按工作集 1/16(与 qwen4_clamp_ctx_for_mem 同口径, 封顶 1 GiB) + GDN 线性态 + 侧车 + 预填暂存 */
        const uint64_t kv_est = v_avail ? ((v_avail / 16u) < (1ull << 30) ? (v_avail / 16u) : (1ull << 30)) : (256ull << 20);
        const uint64_t gdn_sc = (uint64_t)DS4_N_LAYER * 6ull * (1ull << 20);
        uint64_t pf = ck * E * 64ull + ck * K * (E + FF * 4ull) + (128ull << 20);
        if (pf > (384ull << 20)) pf = 384ull << 20;
        uint64_t need = kv_est + gdn_sc + pf;
        if (v_avail > dense_bytes) {
            const uint64_t cap = (v_avail - dense_bytes) / 4u + (256ull << 20);
            if (need > cap) need = cap;
        }
        return need > (256ull << 20) ? need : (256ull << 20);
    }
    if (DS4_MODEL_VARIANT == DS4_VARIANT_V41 && DS4_N_LAYER > 0 && DS4_N_EMBD > 0) {
        const uint64_t ck = g_ds4_v41_chunk > 0 ? (uint64_t)g_ds4_v41_chunk : (uint64_t)DS4_V41_CHUNK;
        const uint64_t K = DS4_N_EXPERT_USED ? (uint64_t)DS4_N_EXPERT_USED : 6ull;
        const uint64_t E = (uint64_t)DS4_N_EMBD, FF = (uint64_t)DS4_N_FF_EXP;
        const uint64_t st_b = ds4_v41_req_prefill_bytes((int)ck);
        const uint64_t res_b = ds4_v41_req_resident_bytes();
        const uint64_t st_adj = st_b > res_b / 2u ? (st_b - res_b / 2u) : st_b;
        /* MoE 预填张量核暂存(g_vqp.ys + g_vqm.{xs16,h16,g32}, 不在 ds4_v41_req_prefill_bytes 账上) */
        const uint64_t moe_pf = (ck * K + 2048ull) * E * 4ull + ck * K * (E * 2ull + FF * 6ull);
        uint64_t need = st_adj + moe_pf;
        /* 小显存保护: 单块预填暂存至多占扣骨架后余量的 20%, 为 L1 热专家池留出 80% 预算 */
        if (v_avail > dense_bytes) {
            const uint64_t rem = v_avail - dense_bytes;
            const uint64_t floor_kv = st_b / 2u + (256ull << 20);
            const uint64_t cap = rem / 5u > floor_kv ? rem / 5u : floor_kv;
            if (need > cap) need = cap;
        }
        return need > (128ull << 20) ? need : (128ull << 20);
    }
    return dense_bytes * 2u > (128ull << 20) ? dense_bytes * 2u : (128ull << 20);
}

static uint64_t probe_vq_blob_prefix(const ds4_model *m, uint64_t off, uint64_t bytes) {
    if (!m || bytes < 16u || off > m->size || bytes > m->size - off) return 0ull;
    uint8_t h16[16];
    if (m->fd >= 0) {
        if (pread(m->fd, h16, 16u, (off_t)off) != 16) return 0ull;
    } else if (m->map) {
        memcpy(h16, (const uint8_t *)m->map + off, 16u);
    } else return 0ull;
    if (!ds4vq_blob_ok(h16, (size_t)bytes)) return 0ull;
    const uint32_t ne = ds4vq_blob_nexp(h16);
    const size_t tab_b = (size_t)ne * 3u * 8u;
    uint64_t *tab = xmalloc(tab_b);
    bool ok = false;
    if (m->fd >= 0) ok = pread(m->fd, tab, tab_b, (off_t)(off + 16u)) == (ssize_t)tab_b;
    else if (m->map) { memcpy(tab, (const uint8_t *)m->map + off + 16u, tab_b); ok = true; }
    uint64_t min_o = UINT64_MAX;
    if (ok) {
        for (uint32_t k = 0; k < ne * 3u; k++)
            if (tab[k] && tab[k] < bytes && tab[k] < min_o) min_o = tab[k];
    }
    free(tab);
    return min_o < bytes ? min_o : 0ull;
}

static bool accelerator_solve_tier_plan(const ds4_model *m, ds4_tier_model_spec *spec,
                                        ds4_tier_plan *plan, bool *has_vq_out) {
    memset(spec, 0, sizeof *spec);
    memset(plan, 0, sizeof *plan);
    spec->n_expert = DS4_N_EXPERT ? DS4_N_EXPERT : 384u;
    spec->n_expert_used = DS4_N_EXPERT_USED ? DS4_N_EXPERT_USED : 6u;
    spec->mtp_mode = g_ds4_v41_dspark;
    uint32_t max_vq_l = 0;
    bool has_vq_layers = false;
    for (uint64_t i = 0; i < m->n_tensors; i++) {
        const ds4_tensor *t = &m->tensors[i];
        if (t->bytes == 0) continue;
        if (t->abs_offset > m->size || t->bytes > m->size - t->abs_offset) return false;
        uint32_t lv = 0;
        if (parse_blk_vq_layer(t->name, &lv)) {
            spec->layer_bytes[lv] = t->bytes;
            spec->layer_off[lv] = t->abs_offset;
            has_vq_layers = true;
            if (lv + 1u > max_vq_l) max_vq_l = lv + 1u;
        } else if (t->name.len > 4 && memcmp(t->name.ptr, "mtp.", 4) == 0) {
            spec->mtp_bytes += t->bytes;
        } else if (memmem(t->name.ptr, t->name.len, "_exps.", 6) == NULL) {
            spec->dense_bytes += t->bytes;
        }
    }
    if (has_vq_out) *has_vq_out = has_vq_layers;
    if (!has_vq_layers) return true;

    spec->n_layer = max_vq_l;
    for (uint32_t l = 0; l < spec->n_layer; l++) {
        if (!spec->layer_bytes[l]) continue;
        spec->layer_prefix_bytes = probe_vq_blob_prefix(m, spec->layer_off[l], spec->layer_bytes[l]);
        if (spec->layer_prefix_bytes) break;
    }
    uint64_t vfree = 0, vtotal = 0;
    ds4_gpu_query_vram(&vfree, &vtotal);
#ifdef __APPLE__
    const uint64_t pre_gpu_alloc = ds4_gpu_current_allocated_bytes();
    if (ds4_gpu_unified_memory_host() && vtotal > 0) vfree = vtotal;
#endif
    spec->kv_scratch_bytes = v41_calc_kv_scratch_bytes(vfree > 0 ? vfree : vtotal, spec->dense_bytes);
    if (DS4_MODEL_VARIANT == DS4_VARIANT_V41 && !g_ds4_v41_no_engram) {
        for (uint32_t k = 0; k < g_ds4_v41.n_engram; k++) {
            struct stat est;
            if (stat(g_ds4_v41.engram_table_path[k], &est) == 0 && est.st_size > 0)
                spec->engram_bytes += (uint64_t)est.st_size;
        }
    } else if (DS4_MODEL_VARIANT == DS4_VARIANT_QWEN4 && !g_ds4_v41_no_engram) {
        char ple_p[4096];
        struct stat est;
        if (qwen4_ple_resolve_path(ple_p, sizeof ple_p) && stat(ple_p, &est) == 0 && S_ISREG(est.st_mode) && est.st_size > 0)
            spec->engram_bytes += (uint64_t)est.st_size;
    }
    ds4_tier_hw hw;
    ds4_tier_probe_hw(&hw, NULL, vfree, vtotal, ds4_gpu_unified_memory_host());
#ifdef __APPLE__
    /* 骨架视图在 core_engine_open 已先驻留 GPU, 加回已占字节避免与 spec->dense_bytes 重复扣除 */
    if (hw.unified_memory && pre_gpu_alloc > 0 && hw.ram_avail < hw.ram_total) {
        const uint64_t sum = hw.ram_avail + pre_gpu_alloc;
        hw.ram_avail = sum < hw.ram_total ? sum : hw.ram_total;
    }
#endif
    struct statvfs vfs;
    if (m->fd >= 0 && fstatvfs(m->fd, &vfs) == 0)
        hw.disk_free = (uint64_t)vfs.f_bavail * (uint64_t)vfs.f_frsize;
    if (!ds4_tier_plan_solve(&hw, ds4_tier_get_user_cfg(), spec, plan)) {
        fprintf(stderr, "ds4: [分层规划] 显存预算不足以放下稠密骨架(%.2f GiB) + 运行暂存(%.2f GiB)\n",
                (double)spec->dense_bytes / 1073741824.0, (double)spec->kv_scratch_bytes / 1073741824.0);
        return false;
    }
    ds4_tier_set_active_plan(plan);
    ds4_tier_plan_print(&hw, spec, plan);
    return true;
}

#ifndef __APPLE__
typedef struct {
    uint64_t off;
    uint64_t end;
    /* 0 = 主干骨架(每步必读, 永远先拷)。后面两档谁先谁后看投机开不开:
     * 投机关: 1 主干专家/blob, 3 DSpark 三塔(一次都不读, 排最后)
     * 投机开: 1 DSpark 三塔(每轮都读, 只有 7.3 GiB), 2 主干专家/blob(98 GiB, 挤掉尾巴只丢 3%) */
    uint32_t prio;
    /* 1 = VQ 专家 blob: 自成一段(不与邻居合并), 走 ds4_gpu_cache_vq_blob —— 它装载时把载荷挪到位流 128 B 对齐的位置,
     * 重写的是 blob 自己的槽表, 段里要是混进别的张量, 它们的设备地址就跟着错位(见 cuda_vq_align.inc.cu)。 */
    uint32_t blob;
} accelerator_tensor_span;

static int accelerator_tensor_span_cmp(const void *a, const void *b) {
    const accelerator_tensor_span *x = a, *y = b;
    if (x->prio != y->prio) return x->prio < y->prio ? -1 : 1;   /* 骨架优先 */
    if (x->off != y->off) return x->off < y->off ? -1 : 1;
    return 0;
}

/* 装载期的内存地板(single.md S1 §4 第一条): 拷进设备副本的那一刻, 源 mmap 页还没被回收,
 * 同一份字节短暂占两份 —— 实测 109.79 GiB 装完时 MemAvailable 谷底 10.5 GB, 只比地板(10 GB, 09-08
 * 实撞 5 GB 时 swap、解码 21.6 → 12.5)高 0.5 GB。所以每装一段就看一眼真实余量, 低于 12 GB 就收手:
 * 剩下的张量走主机映射(慢, 但对账会大声报), 总比把机器推进 swap 强。★别 OOM 是最高约束★ */
#define DS4_CACHE_AVAIL_FLOOR_BYTES (12ull * 1000000000ull)   /* 十进制 GB, 与 /proc/meminfo 同口径 */
static uint64_t accelerator_mem_available_bytes(void) {
    FILE *f = fopen("/proc/meminfo", "r");
    if (!f) return UINT64_MAX;   /* 读不到就不闸(别把功能建在探测上) */
    char line[256];
    uint64_t kb = 0;
    while (fgets(line, sizeof line, f))
        if (sscanf(line, "MemAvailable: %llu kB", (unsigned long long *)&kb) == 1) break;
    fclose(f);
    return kb ? kb * 1024ull : UINT64_MAX;
}

static uint64_t accelerator_cuda_preload_span_bytes(void) {
    /* 1 GiB/段: 单段 cudaMalloc 足够大到吃满预载带宽, 又不至于让 arena
     * 一次性要走巨块(超大张量自成整段, 见下方分组逻辑)。 */
    return 1024ull * 1048576ull;
}

static bool accelerator_cache_model_tensor_spans(const ds4_model *m, uint64_t *cached_out, uint64_t *want_out) {
    ds4_tier_model_spec spec;
    ds4_tier_plan plan;
    bool has_vq_layers = false;
    if (!accelerator_solve_tier_plan(m, &spec, &plan, &has_vq_layers)) return false;
    if (has_vq_layers) {
        ds4_gpu_tier_set_vram_cap(plan.use_virtual_arena
            ? (plan.vram_dense_bytes + plan.vram_layers_bytes + 256ull * 1048576ull) : 0ull);
    }

    accelerator_tensor_span *spans = xmalloc((size_t)m->n_tensors * sizeof(spans[0]));
    uint64_t nspan = 0;
    const int unified = ds4_gpu_unified_memory_host();
    const uint64_t page = (uint64_t)sysconf(_SC_PAGESIZE);
    const uint64_t total_ram = (uint64_t)sysconf(_SC_PHYS_PAGES) * page;
    const int cache_exps = (unified && m->size + 20ull * 1073741824ull <= total_ram) ? 1 : 0;
    const int use_mtp = (has_vq_layers && plan.valid) ? plan.mtp_active : (g_ds4_v41_dspark != 0);
    for (uint64_t i = 0; i < m->n_tensors; i++) {
        const ds4_tensor *t = &m->tensors[i];
        if (t->bytes == 0) continue;
        const bool is_exp = memmem(t->name.ptr, t->name.len, "_exps.", 6) != NULL;
        const bool is_blob = memmem(t->name.ptr, t->name.len, "_exps_vq.", 9) != NULL;
        if (!cache_exps && is_exp) continue;
        const bool is_mtp = t->name.len > 4 && memcmp(t->name.ptr, "mtp.", 4) == 0;
        if (is_mtp && !use_mtp) continue;
        uint32_t lv = 0;
        if (has_vq_layers && plan.valid && parse_blk_vq_layer(t->name, &lv)) {
            if (plan.layer_tier[lv] != DS4_LAYER_TIER_VRAM) continue;   /* RAM/SSD 层交由虚拟专家池按需搬运 */
        }
        const uint32_t mtp_prio = use_mtp ? 1u : 3u;
        const uint32_t exp_prio = use_mtp ? 2u : 1u;
        spans[nspan++] = (accelerator_tensor_span){
            .off = t->abs_offset,
            .end = t->abs_offset + t->bytes,
            .prio = is_mtp ? mtp_prio : ((is_exp || is_blob) ? exp_prio : 0u),
            .blob = is_blob ? 1u : 0u,
        };
    }
    qsort(spans, (size_t)nspan, sizeof(spans[0]), accelerator_tensor_span_cmp);

    const uint64_t max_span = accelerator_cuda_preload_span_bytes();
    /* 12 GB 内存地板仅对统一内存生效(cudaMalloc 吃主机内存); 独显 cudaMalloc 吃显存且拷完立刻 MADV_DONTNEED, 只守 512 MiB 应急线 */
    const uint64_t avail_floor = unified ? DS4_CACHE_AVAIL_FLOOR_BYTES : (512ull * 1048576ull);
    uint64_t total_bytes = 0;
    for (uint64_t i = 0; i < nspan; i++) total_bytes += spans[i].end - spans[i].off;
    uint64_t cached = 0;
    uint64_t merged = 0;
    for (uint64_t i = 0; i < nspan;) {
        const uint64_t g0 = i;
        uint64_t end = spans[i].end;
        i++;
        while (i < nspan && !spans[g0].blob && !spans[i].blob && spans[i].off <= end + 65536u) {
            if (spans[i].end > end) end = spans[i].end;
            i++;
        }
        uint64_t j = g0;
        while (j < i) {
            const uint64_t off = spans[j].off;
            uint64_t chunk_end = spans[j].end;
            j++;
            while (j < i && spans[j].end - off <= max_span) {
                if (spans[j].end > chunk_end) chunk_end = spans[j].end;
                j++;
            }
            char label[96];
            snprintf(label, sizeof(label), "tensor-span:%" PRIu64, merged);
            if (accelerator_mem_available_bytes() < avail_floor) {
                fprintf(stderr,
                        "ds4: ★内存地板★ MemAvailable 已低于 %.1f GB, 停止把权重拷进设备副本; 余下 %.2f GiB 走映射/流式\n",
                        (double)avail_floor / 1e9, (double)(total_bytes - cached) / 1073741824.0);
                free(spans);
                if (cached_out) *cached_out = cached;
                if (want_out) *want_out = total_bytes;
                return true;
            }
            const int ok = spans[g0].blob ? ds4_gpu_cache_vq_blob(m->map, m->size, off, chunk_end - off, label)
                                          : ds4_gpu_cache_model_range(m->map, m->size, off, chunk_end - off, label);
            if (ok == 0) {
                fprintf(stderr, "ds4: accelerator failed to cache model tensor span %" PRIu64 " at offset %" PRIu64 "\n", merged, off);
                free(spans);
                return false;
            }
            cached += chunk_end - off;
            merged++;
        }
    }
    free(spans);
    if (has_vq_layers && plan.use_virtual_arena) {
        uint8_t ltiers[DS4_TIER_MAX_LAYERS];
        for (uint32_t l = 0; l < plan.n_layer; l++) ltiers[l] = (uint8_t)plan.layer_tier[l];
        if (!ds4_gpu_tier_init(m->map, m->size, plan.n_layer, spec.n_expert, plan.total_hot_slots,
                               plan.total_ram_slots, plan.bounce_slots, plan.max_expert_bytes,
                               plan.preload_ram_all, ltiers, spec.layer_off, spec.layer_bytes)) {
            fprintf(stderr, "ds4: [分层规划] Strata 专家缓存池初始化失败\n");
            return false;
        }
    }
    if (cached_out) *cached_out = cached;
    if (want_out) *want_out = total_bytes;
    return true;
}

bool accelerator_cache_model_tensors(ds4_backend backend, const ds4_model *m) {
    if (backend != DS4_BACKEND_CUDA) return true;
    if (!m || !m->map || m->size == 0) return false;

    const double t0 = now_sec();
    uint64_t cached = 0, want = 0;
    if (!accelerator_cache_model_tensor_spans(m, &cached, &want)) return false;
    {   /* q8 repack 预建(decode gemv 快路): 必须先于 token graph capture */
        uint64_t q8r_bytes = 0;
        for (uint64_t i = 0; i < m->n_tensors; i++) {
            const ds4_tensor *t = &m->tensors[i];
            if (t->type != DS4_TENSOR_Q8_0 || t->ndim != 2 || t->bytes == 0) continue;
            if (memmem(t->name.ptr, t->name.len, "_exps.", 6) != NULL) continue;
            if (ds4_gpu_q8r_preload(m->map, m->size, t->abs_offset, t->dim[0], t->dim[1]))
                q8r_bytes += t->bytes;
        }
        if (q8r_bytes)
            fprintf(stderr, "ds4: CUDA q8 repack preloaded %.2f GiB\n",
                    (double)q8r_bytes / 1073741824.0);
    }
    if (cached != 0) {
        const double t1 = now_sec();
        if (ds4_log_is_tty(stderr)) fputc('\n', stderr);
        /* ★对账(single.md S1)★: `cached` 是我们**请求**装的字节, `ds4_gpu_model_cache_bytes()` 是
         * 真正拷进设备副本的。超预算的段是静默走主机映射的 —— 那几 GiB 就是每步 5~25 ms 的长尾,
         * 而以前的日志一个字都看不见。差值 >0 必须大声说, 否则后面每一刀的速度读数都被它糊掉。 */
        const uint64_t in_dev = ds4_gpu_model_cache_bytes();
        /* ★分母是"该装的全部"(want), 不是"这趟装成了的"(cached)★ —— 拿 cached 当分母, 闸一提前收手
         * 差值就恒为 0, 对账等于没做(2026-09-15 第一版就这么写错过)。 */
        const uint64_t mapped = want > in_dev ? want - in_dev : 0;
        fprintf(stderr,
                "ds4: CUDA startup model cache prepared %.2f GiB of tensor spans in %.3fs\n",
                (double)cached / 1073741824.0,
                t1 - t0);
        fprintf(stderr, "ds4: [缓存对账] 装进设备 %.2f GiB / 走主机映射 %.2f GiB\n",
                (double)in_dev / 1073741824.0, (double)mapped / 1073741824.0);
        if (mapped > 0)
            fprintf(stderr,
                    "ds4: ★%.2f GiB 权重没进设备副本。缓存封顶模式(--weight-cache-mb)下这些专家 blob 换层时由 CPU 拷进锁页暂存;\n"
                    "     否则走 cudaHostRegister 映射 —— 若解码路会读它, 每步要被页回收, 拖出几毫秒到几十毫秒的长尾(single.md §2.1)。\n"
                    "     被挤出的是最后装的那批(装载优先级: 主干骨架 > 主干专家 blob > DSpark 三塔), 三塔被挤出时解码不受影响(它一次都不读)。★\n",
                    (double)mapped / 1073741824.0);
    }
    return true;
}
#else
bool accelerator_cache_model_tensors(ds4_backend backend, const ds4_model *m) {
    if (backend != DS4_BACKEND_METAL || !m) return true;
    ds4_tier_model_spec spec;
    ds4_tier_plan plan;
    bool has_vq = false;
    if (!accelerator_solve_tier_plan(m, &spec, &plan, &has_vq)) return false;
    if (has_vq && plan.use_virtual_arena) {
        uint8_t ltiers[DS4_TIER_MAX_LAYERS];
        for (uint32_t l = 0; l < plan.n_layer; l++) ltiers[l] = (uint8_t)plan.layer_tier[l];
        if (!ds4_gpu_tier_init(m->map, m->size, plan.n_layer, spec.n_expert, plan.total_hot_slots,
                               plan.total_ram_slots, plan.bounce_slots, plan.max_expert_bytes,
                               plan.preload_ram_all, ltiers, spec.layer_off, spec.layer_bytes)) {
            fprintf(stderr, "ds4: [分层规划] Metal Strata 专家缓存池初始化失败\n");
            return false;
        }
    }
    return true;
}
#endif
#endif

/* Return the in-place tensor payload inside the mapped GGUF. */
const void *tensor_data(const ds4_model *m, const ds4_tensor *t) {
    return m->map + t->abs_offset;
}


/* 09-07(1M 投机剖面): drafter 的 q8_0 投影走 cuBLAS f16 影子 GEMM, 影子原本在首个投机轮里才懒建(dequant + cudaMalloc ~0.5 s),
 * 短尺被首轮拖 10%。这里按后端运行时同一形状规则预建(不满足规则的张量后端自己跳过, Metal 是空实现), 把一次性开销挪到加载期。
 * 主模型的影子随 prefill 首块建, 不在这里。 */
void model_preload_q8_f16_shadows(const ds4_model *m) {
#ifndef DS4_NO_GPU
    if (!m || !m->tensors) return;
    for (uint64_t i = 0; i < m->n_tensors; i++) {
        const ds4_tensor *t = &m->tensors[i];
        if (t->type != DS4_TENSOR_Q8_0 || t->ndim != 2 || t->bytes == 0) continue;
        if (memmem(t->name.ptr, t->name.len, "_exps.", 6) != NULL) continue;
        (void)ds4_gpu_cache_q8_f16_range(m->map, m->size, t->abs_offset, t->bytes, t->dim[0], t->dim[1], "q8_0");
    }
#else
    (void)m;
#endif
}
