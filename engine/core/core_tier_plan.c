/* core_tier_plan.c — 显存/内存/硬盘三层动态规划求解器与启动预算审计(纯 C99, 零 env)。 */
#include "core_tier_plan.h"
#include "young.h"
#include "young_v41_api.h"
#include <float.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/statvfs.h>
#include <unistd.h>
#if defined(__APPLE__)
#include <mach/mach.h>
#include <sys/sysctl.h>
#endif

#define TIER_MIB (1024ull * 1024ull)
#define TIER_GIB (1024ull * 1024ull * 1024ull)
#define DP_GRID_MAX 256u

static ds4_tier_user_cfg g_tier_cfg = { DS4_TIER_MODE_AUTO, 0, 0, 0, 0 };
static ds4_tier_plan     g_active_plan;

void ds4_tier_set_mode(ds4_tier_mode mode) { g_tier_cfg.mode = mode; }
void ds4_tier_set_vram_budget_mb(uint64_t mb) { g_tier_cfg.vram_budget_bytes = mb * TIER_MIB; }
void ds4_tier_set_ram_budget_mb(uint64_t mb) { g_tier_cfg.ram_budget_bytes = mb * TIER_MIB; }
void ds4_tier_set_disk_budget_mb(uint64_t mb) { g_tier_cfg.disk_budget_bytes = mb * TIER_MIB; }
void ds4_tier_set_expert_cache_mb(uint64_t mb) { g_tier_cfg.expert_cache_bytes = mb * TIER_MIB; }
const ds4_tier_user_cfg *ds4_tier_get_user_cfg(void) { return &g_tier_cfg; }
const ds4_tier_plan *ds4_tier_active_plan(void) { return g_active_plan.valid ? &g_active_plan : NULL; }
void ds4_tier_set_active_plan(const ds4_tier_plan *plan) {
    if (plan) g_active_plan = *plan;
    else memset(&g_active_plan, 0, sizeof g_active_plan);
}

static uint64_t parse_u64_cli(const char *s, const char *flag) {
    char *end = NULL;
    unsigned long long v = strtoull(s ? s : "", &end, 10);
    if (!s || !s[0] || (end && *end)) {
        fprintf(stderr, "ds4: invalid integer for %s: %s\n", flag, s ? s : "(null)");
        exit(2);
    }
    return (uint64_t)v;
}

int ds4_tier_parse_cli_arg(const char *arg, int *i, int argc, char **argv) {
    if (!arg || !i) return 0;
    if (!strcmp(arg, "--vram-budget-mb") || !strcmp(arg, "--ram-budget-mb") ||
        !strcmp(arg, "--disk-budget-mb") || !strcmp(arg, "--expert-cache-mb") ||
        !strcmp(arg, "--tier-mode")) {
        if (*i + 1 >= argc) { fprintf(stderr, "ds4: missing value for %s\n", arg); exit(2); }
        const char *val = argv[++(*i)];
        if (!strcmp(arg, "--vram-budget-mb")) ds4_tier_set_vram_budget_mb(parse_u64_cli(val, arg));
        else if (!strcmp(arg, "--ram-budget-mb")) ds4_tier_set_ram_budget_mb(parse_u64_cli(val, arg));
        else if (!strcmp(arg, "--disk-budget-mb")) ds4_tier_set_disk_budget_mb(parse_u64_cli(val, arg));
        else if (!strcmp(arg, "--expert-cache-mb")) ds4_tier_set_expert_cache_mb(parse_u64_cli(val, arg));
        else {
            if (!strcmp(val, "auto")) ds4_tier_set_mode(DS4_TIER_MODE_AUTO);
            else if (!strcmp(val, "resident") || !strcmp(val, "spark")) ds4_tier_set_mode(DS4_TIER_MODE_RESIDENT);
            else if (!strcmp(val, "tiered") || !strcmp(val, "strata")) ds4_tier_set_mode(DS4_TIER_MODE_TIERED);
            else { fprintf(stderr, "ds4: unknown --tier-mode '%s' (use auto|resident|tiered)\n", val); exit(2); }
        }
        return 1;
    }
    if (!strcmp(arg, "--v41-no-engram")) {
        ds4_engine_v41_set_no_engram(1);
        return 1;
    }
    return 0;
}

void ds4_tier_probe_hw(ds4_tier_hw *hw, const char *model_path,
                       uint64_t vram_free_b, uint64_t vram_total_b, int unified) {
    memset(hw, 0, sizeof *hw);
    hw->unified_memory = unified ? 1 : 0;
    hw->vram_free = vram_free_b;
    hw->vram_total = vram_total_b;
#if defined(__APPLE__)
    uint64_t mem = 0; size_t len = sizeof mem;
    if (sysctlbyname("hw.memsize", &mem, &len, NULL, 0) == 0) hw->ram_total = mem;
    hw->ram_avail = hw->ram_total ? (hw->ram_total * 4u) / 5u : 0;
    vm_size_t pg = 0;
    vm_statistics64_data_t vm;
    mach_msg_type_number_t cnt = HOST_VM_INFO64_COUNT;
    if (host_page_size(mach_host_self(), &pg) == KERN_SUCCESS &&
        host_statistics64(mach_host_self(), HOST_VM_INFO64, (host_info64_t)&vm, &cnt) == KERN_SUCCESS && pg > 0) {
        const uint64_t anon = vm.internal_page_count > vm.purgeable_count
            ? (uint64_t)(vm.internal_page_count - vm.purgeable_count) : 0ull;
        const uint64_t used = ((uint64_t)vm.wire_count + anon + (uint64_t)vm.compressor_page_count) * (uint64_t)pg;
        const uint64_t reclaim = hw->ram_total > used ? (hw->ram_total - used) : 0ull;
        const uint64_t floor_av = hw->ram_total / 4u;
        hw->ram_avail = reclaim > hw->ram_total ? hw->ram_total : (reclaim < floor_av ? floor_av : reclaim);
    }
#else
    FILE *mf = fopen("/proc/meminfo", "r");
    if (mf) {
        char line[256];
        unsigned long long kb = 0;
        while (fgets(line, sizeof line, mf)) {
            if (sscanf(line, "MemTotal: %llu kB", &kb) == 1) hw->ram_total = (uint64_t)kb * 1024ull;
            else if (sscanf(line, "MemAvailable: %llu kB", &kb) == 1) hw->ram_avail = (uint64_t)kb * 1024ull;
        }
        fclose(mf);
    }
    if (!hw->ram_total) {
        const long pg = sysconf(_SC_PAGESIZE), np = sysconf(_SC_PHYS_PAGES);
        if (pg > 0 && np > 0) hw->ram_total = (uint64_t)pg * (uint64_t)np;
    }
    if (!hw->ram_avail) hw->ram_avail = (hw->ram_total * 3u) / 4u;
#endif
    if (hw->unified_memory && hw->ram_total > hw->vram_total) {
#if defined(__APPLE__)
        if (hw->vram_total == 0) {
            hw->vram_total = hw->ram_total;
            hw->vram_free = hw->ram_avail;
        }
#else
        hw->vram_total = hw->ram_total;
        hw->vram_free = hw->ram_avail;
#endif
    }
    char dir[4096] = ".";
    if (model_path && model_path[0]) {
        const char *sl = strrchr(model_path, '/');
        if (sl && (size_t)(sl - model_path) < sizeof dir) {
            size_t n = (size_t)(sl - model_path);
            memcpy(dir, model_path, n ? n : 1u);
            dir[n ? n : 1u] = '\0';
        }
    }
    struct statvfs vfs;
    if (statvfs(dir, &vfs) == 0) hw->disk_free = (uint64_t)vfs.f_bavail * (uint64_t)vfs.f_frsize;
    hw->bw_vram_gbps = hw->unified_memory ? 240.0 : 360.0;
    hw->bw_pcie_gbps = hw->unified_memory ? 240.0 : 22.0;
    hw->bw_ssd_gbps  = 4.0;
}

/* 热专家缓存命中率模型: 同一会话/领域下路由呈偏斜分布(TECHNICAL §2.2: 20~80× 跨度),
 * c=0 → 0, c=N → 1.0。Strata 全局按专家热度淘汰下, 有限槽优先留给全模型最热专家。 */
static double hot_hit_rate(uint32_t c, uint32_t n_exp) {
    if (n_exp == 0 || c == 0) return 0.0;
    if (c >= n_exp) return 1.0;
    const double f = (double)c / (double)n_exp;
    return 1.0 - pow(1.0 - f, 2.2);
}

static bool strata_solve_branch(const ds4_tier_hw *hw, const ds4_tier_user_cfg *cfg,
                                const ds4_tier_model_spec *spec, int mtp_on, ds4_tier_plan *out) {
    memset(out, 0, sizeof *out);
    const uint32_t L = spec->n_layer, E = spec->n_expert ? spec->n_expert : 384u;
    const uint32_t K = spec->n_expert_used ? spec->n_expert_used : 6u;
    const uint32_t total_exp = L * E;
    uint64_t max_lb = 0, total_exp_bytes = 0;
    for (uint32_t l = 0; l < L; l++) {
        if (spec->layer_bytes[l] > max_lb) max_lb = spec->layer_bytes[l];
        total_exp_bytes += spec->layer_bytes[l];
    }
    const uint64_t exp_slot_b = (((max_lb + E - 1u) / E) + 4096u + 127u) & ~127ull;
    uint64_t hw_vram = hw->vram_free > 0
        ? (hw->vram_free > 256ull * TIER_MIB ? hw->vram_free - 256ull * TIER_MIB : hw->vram_free)
        : hw->vram_total;
    if (hw->unified_memory) {
        /* 统一内存下 GPU 工作集与系统物理内存共用一池:
         * 1) 相对 GPU 工作集上限留 20% 余量(至少 512 MiB)给命令缓冲/侧车/预填尖峰/驱动页表;
         * 2) 小内存统一主机(<=24 GiB)将 GPU 规划预算钳在物理内存 50% 以内, 避免 wired 过半把 macOS 推入 CRITICAL;
         * 3) 相对系统当前可回收物理内存留足 OS/压缩器/主机 KV 检查点余量(min(4 GiB, ram/4))。 */
        const uint64_t ws_tot = hw->vram_total ? hw->vram_total : hw_vram;
        const uint64_t ws_mgn = (ws_tot * 20u / 100u) > 512ull * TIER_MIB ? (ws_tot * 20u / 100u) : 512ull * TIER_MIB;
        uint64_t u_cap = ws_tot > ws_mgn ? ws_tot - ws_mgn : 0ull;
        if (hw->ram_total > 0 && hw->ram_total <= 24ull * TIER_GIB) {
            const uint64_t half_ram = hw->ram_total / 2u;
            if (half_ram < u_cap) u_cap = half_ram;
        }
        if (hw->ram_avail > 0) {
            const uint64_t os_mgn = hw->ram_total / 4u < 4ull * TIER_GIB ? hw->ram_total / 4u : 4ull * TIER_GIB;
            const uint64_t r_cap = hw->ram_avail > os_mgn ? hw->ram_avail - os_mgn : 0ull;
            if (r_cap < u_cap) u_cap = r_cap;
        }
        hw_vram = u_cap;
    }
    const uint64_t eff_vram = cfg->vram_budget_bytes ? cfg->vram_budget_bytes : hw_vram;
    const uint64_t fixed_vram = spec->dense_bytes + (mtp_on ? spec->mtp_bytes : 0) + spec->kv_scratch_bytes;
    if (eff_vram > 0 && fixed_vram > eff_vram) {
        if (mtp_on) return false;
    }
    uint64_t v_pool = eff_vram > fixed_vram ? eff_vram - fixed_vram : 0;
    if (cfg->expert_cache_bytes > 0 && cfg->expert_cache_bytes < v_pool) v_pool = cfg->expert_cache_bytes;

    /* 周转槽服务单步瞬态冷未命中或预填/投机验证分批(大显存开 64 槽供双缓冲乒乓预填, 其馀保 16/32 槽) */
    const uint32_t min_bounce = E < K * 2u ? E : (K * 2u < 8u ? (E < 8u ? E : 8u) : K * 2u);
    uint32_t bounce = min_bounce;
    const uint32_t want_bounce = (v_pool >= 20ull * TIER_GIB) ? 64u : ((v_pool >= 10ull * TIER_GIB || mtp_on) ? 32u : 16u);
    const uint32_t target_bounce = v_pool >= 512ull * TIER_MIB ? (E < want_bounce ? E : want_bounce) : (E < 12u ? E : 12u);
    if (target_bounce > bounce && (uint64_t)target_bounce * exp_slot_b <= v_pool / 4u) bounce = target_bounce;

    const uint64_t pref_est = spec->layer_prefix_bytes ? spec->layer_prefix_bytes : (16ull + (uint64_t)E * 3ull * 8ull + 65536ull);
    const uint64_t hdr_each = (pref_est + 255ull) & ~127ull;
    const uint64_t arena_base = (uint64_t)L * hdr_each + (uint64_t)bounce * exp_slot_b;
    const uint64_t v_cache = v_pool > arena_base ? v_pool - arena_base : 0;

    uint32_t total_hot = exp_slot_b ? (uint32_t)(v_cache / exp_slot_b) : 0u;
    if (total_hot > total_exp) total_hot = total_exp;

    uint64_t r_usable = 0;
    if (cfg->ram_budget_bytes > 0) {
        const uint64_t r_floor = cfg->ram_budget_bytes >= 32ull * TIER_GIB
            ? (cfg->ram_budget_bytes * 15u / 100u < 10ull * TIER_GIB ? cfg->ram_budget_bytes * 15u / 100u : 10ull * TIER_GIB)
            : cfg->ram_budget_bytes / 8u;
        r_usable = cfg->ram_budget_bytes > r_floor ? cfg->ram_budget_bytes - r_floor : 0;
    } else if (!hw->unified_memory) {
        const uint64_t r_floor = hw->ram_total >= 96ull * TIER_GIB ? 8ull * TIER_GIB
                               : (hw->ram_total >= 32ull * TIER_GIB ? 4096ull * TIER_MIB : hw->ram_total / 5u);
        r_usable = hw->ram_avail > r_floor ? hw->ram_avail - r_floor : 0;
    }
    const uint32_t dma_slots = E < 16u ? E : 16u;
    const uint64_t dma_bytes = (uint64_t)dma_slots * exp_slot_b;
    const uint64_t r_pool = r_usable > dma_bytes ? r_usable - dma_bytes : 0;

    uint32_t total_ram = exp_slot_b ? (uint32_t)(r_pool / exp_slot_b) : 0u;
    if (total_ram > total_exp) total_ram = total_exp;
    const int ram_covers_all = (total_ram >= total_exp) ? 1 : 0;
    const uint32_t excl_swap = total_exp >= 256u ? 32u : (total_exp / 8u + 4u);
    const int excl_covers_all = (!ram_covers_all && total_hot > 0u && total_ram > excl_swap &&
        (uint64_t)total_hot + (uint64_t)total_ram >= (uint64_t)total_exp + (uint64_t)excl_swap) ? 1 : 0;
    if (excl_covers_all) {
        const uint32_t keep_swap = total_exp >= 256u ? 256u : excl_swap;
        const uint32_t need_ram = (total_exp - total_hot) + keep_swap;
        if (total_ram > need_ram) total_ram = need_ram;
    }
    const int zero_ssd = (ram_covers_all || excl_covers_all) ? 1 : 0;
    const uint32_t cold_exp = zero_ssd ? 0u
        : (total_exp > (total_hot + total_ram) ? (total_exp - total_hot - total_ram) : 0u);

    /* 预期每 token 专家访存耗时: 按全局 L1(VRAM) 命中率 + (L1+L2) 联合覆盖率建模 */
    const double h1 = hot_hit_rate(total_hot, total_exp);
    const uint32_t cov_ram = total_hot + total_ram > total_exp ? total_exp : total_hot + total_ram;
    const double h12 = zero_ssd ? 1.0 : hot_hit_rate(cov_ram, total_exp);
    const double p_ram = h12 > h1 ? (h12 - h1) : 0.0;
    const double p_ssd = 1.0 > h12 ? (1.0 - h12) : 0.0;
    const double act_gb_all = ((double)total_exp_bytes * (double)K / (double)E) / 1e9;
    const double bw_v = hw->bw_vram_gbps > 1.0 ? hw->bw_vram_gbps : 300.0;
    const double bw_p = hw->bw_pcie_gbps > 1.0 ? hw->bw_pcie_gbps : 20.0;
    const double bw_s = hw->bw_ssd_gbps  > 0.1 ? hw->bw_ssd_gbps  : 2.0;

    out->valid = 1;
    out->use_virtual_arena = 1;
    out->unified_expert_cache = 1;
    out->preload_ram_all = ram_covers_all ? 1 : (excl_covers_all ? 2 : 0);
    out->mtp_active = mtp_on;
    out->n_layer = L;
    out->total_experts = total_exp;
    out->bounce_slots = bounce;
    out->total_hot_slots = total_hot;
    out->total_ram_slots = total_ram;
    out->ssd_cold_experts = cold_exp;
    out->max_expert_bytes = exp_slot_b;
    out->vram_dense_bytes = spec->dense_bytes + (mtp_on ? spec->mtp_bytes : 0);
    out->vram_arena_bytes = arena_base + (uint64_t)total_hot * exp_slot_b;
    out->ram_pool_bytes = (uint64_t)total_ram * exp_slot_b;
    out->ram_dma_bytes = dma_bytes;
    out->ssd_stream_bytes = (uint64_t)cold_exp * exp_slot_b;
    out->est_moe_ms_per_tok = (act_gb_all * (h1 / bw_v + p_ram / bw_p + p_ssd / bw_s)) * 1e3
                            + (double)L * (p_ram * 0.03 + p_ssd * 0.25);

    if (zero_ssd) {
        out->n_ram_layers = L;
        out->n_ssd_layers = 0;
    } else {
        out->n_ram_layers = 0;
        out->n_ssd_layers = L;
    }
    const uint16_t base_hot = (uint16_t)(total_hot / L);
    const uint32_t rem_hot = total_hot % L;
    for (uint32_t l = 0; l < L; l++) {
        out->layer_tier[l] = zero_ssd ? DS4_LAYER_TIER_RAM : DS4_LAYER_TIER_SSD;
        out->hot_slots[l] = (uint16_t)(base_hot + (l < rem_hot ? 1u : 0u));
    }
    if (spec->engram_bytes > 0 && cold_exp == 0 && r_pool > out->ram_pool_bytes + spec->engram_bytes + 4ull * TIER_GIB)
        out->engram_in_ram = 1;
    return true;
}

bool ds4_tier_plan_solve(const ds4_tier_hw *hw, const ds4_tier_user_cfg *cfg,
                         const ds4_tier_model_spec *spec, ds4_tier_plan *out) {
    if (!hw || !spec || !out) return false;
    ds4_tier_user_cfg def_cfg = { DS4_TIER_MODE_AUTO, 0, 0, 0, 0 };
    if (!cfg) cfg = &def_cfg;
    memset(out, 0, sizeof *out);
    if (spec->n_layer == 0 || spec->n_layer > DS4_TIER_MAX_LAYERS) { out->valid = 1; return true; }

    uint64_t total_exp = 0;
    for (uint32_t l = 0; l < spec->n_layer; l++) total_exp += spec->layer_bytes[l];
    if (total_exp == 0) { out->valid = 1; out->mtp_active = (spec->mtp_bytes > 0 && spec->mtp_mode != 0); return true; }

    const int want_mtp = (spec->mtp_bytes > 0 && spec->mtp_mode != 0) ? 1 : 0;
    const uint64_t full_model = spec->dense_bytes + (want_mtp ? spec->mtp_bytes : 0) + total_exp;

    /* 快路 1: 统一内存(DGX Spark / 24G+ Mac)同时满足系统内存与 GPU 工作集上限 → 100% 常驻内存, 零读盘 */
    if (cfg->mode != DS4_TIER_MODE_TIERED && hw->unified_memory) {
        const uint64_t sys_cap = cfg->ram_budget_bytes ? cfg->ram_budget_bytes : hw->ram_total;
        const uint64_t floor_b = sys_cap >= 32ull * TIER_GIB ? 8ull * TIER_GIB : sys_cap / 6u;
        uint64_t cap = sys_cap > floor_b ? sys_cap - floor_b : 0ull;
        if (hw->vram_total > 0) {
            const uint64_t ws_mgn = hw->vram_total / 16u < 4ull * TIER_GIB ? hw->vram_total / 16u : 4ull * TIER_GIB;
            const uint64_t ws_cap = hw->vram_total > ws_mgn ? hw->vram_total - ws_mgn : 0ull;
            if (ws_cap < cap) cap = ws_cap;
        }
        if (cfg->vram_budget_bytes > 0) cap = cfg->vram_budget_bytes;
        const uint64_t full_need = full_model + spec->kv_scratch_bytes;
        if (cfg->mode == DS4_TIER_MODE_RESIDENT || (cap > 0 && full_need <= cap)) {
            out->valid = 1; out->unified_full = 1; out->mtp_active = want_mtp;
            out->n_layer = spec->n_layer; out->n_vram_layers = spec->n_layer;
            out->total_experts = spec->n_layer * (spec->n_expert ? spec->n_expert : 384u);
            out->vram_dense_bytes = spec->dense_bytes + (want_mtp ? spec->mtp_bytes : 0);
            out->vram_layers_bytes = total_exp;
            for (uint32_t l = 0; l < spec->n_layer; l++) {
                out->layer_tier[l] = DS4_LAYER_TIER_VRAM;
                out->hot_slots[l] = (uint16_t)(spec->n_expert ? spec->n_expert : 384u);
                const double act_gb = ((double)spec->layer_bytes[l] * (double)(spec->n_expert_used ? spec->n_expert_used : 6u) /
                                       (double)(spec->n_expert ? spec->n_expert : 384u)) / 1e9;
                out->est_moe_ms_per_tok += (act_gb / hw->bw_vram_gbps) * 1e3;
            }
            if (spec->engram_bytes > 0 && sys_cap > full_model + floor_b + spec->engram_bytes + 4ull * TIER_GIB)
                out->engram_in_ram = 1;
            return true;
        }
    }

    /* 快路 2: 独显显存本身能放下整模型(如 H200 141G 或小模型未限显存) → 100% 显存常驻, 零 RAM/SSD 开销 */
    if (cfg->mode != DS4_TIER_MODE_TIERED && !hw->unified_memory) {
        const uint64_t hw_vram = hw->vram_free > 0
            ? (hw->vram_free > 256ull * TIER_MIB ? hw->vram_free - 256ull * TIER_MIB : hw->vram_free)
            : hw->vram_total;
        const uint64_t eff_vram = cfg->vram_budget_bytes ? cfg->vram_budget_bytes : hw_vram;
        if (cfg->mode == DS4_TIER_MODE_RESIDENT ||
            (eff_vram > spec->kv_scratch_bytes && full_model <= eff_vram - spec->kv_scratch_bytes)) {
            out->valid = 1; out->vram_full = 1; out->mtp_active = want_mtp;
            out->n_layer = spec->n_layer; out->n_vram_layers = spec->n_layer;
            out->total_experts = spec->n_layer * (spec->n_expert ? spec->n_expert : 384u);
            out->vram_dense_bytes = spec->dense_bytes + (want_mtp ? spec->mtp_bytes : 0);
            out->vram_layers_bytes = total_exp;
            for (uint32_t l = 0; l < spec->n_layer; l++) {
                out->layer_tier[l] = DS4_LAYER_TIER_VRAM;
                out->hot_slots[l] = (uint16_t)(spec->n_expert ? spec->n_expert : 384u);
                const double act_gb = ((double)spec->layer_bytes[l] * (double)(spec->n_expert_used ? spec->n_expert_used : 6u) /
                                       (double)(spec->n_expert ? spec->n_expert : 384u)) / 1e9;
                out->est_moe_ms_per_tok += (act_gb / hw->bw_vram_gbps) * 1e3;
            }
            const uint64_t ram_cap = cfg->ram_budget_bytes ? cfg->ram_budget_bytes : hw->ram_avail;
            if (spec->engram_bytes > 0 && ram_cap > spec->engram_bytes + 4ull * TIER_GIB)
                out->engram_in_ram = 1;
            return true;
        }
    }

    /* Strata 专家级分层路径: 若存在 SSD 冷长尾则关闭 MTP 以换取 +2.56G 热专家槽与零 2.9× 冷读取放大 */
    ds4_tier_plan p0, p1;
    const bool ok0 = (spec->mtp_mode == 2 && spec->mtp_bytes > 0) ? false : strata_solve_branch(hw, cfg, spec, 0, &p0);
    const bool ok1 = (spec->mtp_bytes > 0 && spec->mtp_mode != 0) ? strata_solve_branch(hw, cfg, spec, 1, &p1) : false;
    if (!ok0 && !ok1) return false;
    if (ok0 && ok1) {
        const double dense_ms = ((double)spec->dense_bytes / 1e9 / hw->bw_vram_gbps) * 1e3;
        const double draft_ms = ((double)spec->mtp_bytes * 0.55 / 1e9 / hw->bw_vram_gbps) * 1e3;
        const double t_plain  = dense_ms + p0.est_moe_ms_per_tok;
        const double t_spec   = (draft_ms + dense_ms + 2.90 * p1.est_moe_ms_per_tok) / 2.80;
        *out = (t_spec < t_plain && p1.ssd_cold_experts == 0) ? p1 : p0;
    } else {
        *out = ok1 ? p1 : p0;
    }
    return true;
}

void ds4_tier_plan_print(const ds4_tier_hw *hw, const ds4_tier_model_spec *spec, const ds4_tier_plan *p) {
    if (!hw || !spec || !p || !p->valid) return;
    const char *tag = p->unified_full        ? "UNIFIED-FULL (Spark 整模型常驻·零读盘)"
                    : p->vram_full           ? "VRAM-FULL (独显整模型常驻·零读盘)"
                    : p->preload_ram_all == 1 ? "TIERED-VRAM+RAM (Strata 显存 L1 热池 + 内存 L2 全量专家·零读盘)"
                    : p->preload_ram_all == 2 ? "TIERED-VRAM+RAM-EXCL (Strata 显存 L1 + 内存 L2 排他全量预装·零读盘)"
                                              : "TIERED-3LEVEL (Strata 专家级显存 L1 + 内存 L2 + SSD L3 冷长尾)";
    const char *ram_str = p->preload_ram_all == 1 ? "全量预装·零盘读"
                        : p->preload_ram_all == 2 ? "排他全量预装·锁页 DMA·零盘读"
                                                  : "按需晋升·slab 锁页 DMA";
    const uint32_t uniq_cov = p->total_hot_slots + p->total_ram_slots > p->total_experts
        ? p->total_experts : (p->total_hot_slots + p->total_ram_slots);
    const double cov_pct = p->total_experts ? (100.0 * (double)uniq_cov / (double)p->total_experts) : 100.0;
    fprintf(stderr,
            "ds4: [分层规划] 模式 = %s\n"
            "     硬件探测: %s | VRAM %.2f GiB | RAM 可用 %.2f / %.2f GiB | 磁盘空闲 %.1f GB\n"
            "     Tier 1 (VRAM L1): 骨架 %.2f GiB + 整层常驻 %u 层(%.2f GiB) + 全局热专家池 %.2f GiB(热槽 %u/%u + 周转 %u) + KV/暂存 %.2f GiB\n"
            "     Tier 2 (RAM  L2): 全局温专家池 %u 槽(%.2f GiB, %s) + DMA 环 %.2f MiB%s\n"
            "     Tier 3 (SSD  L3): %s (冷长尾配额 %u/%u 专家 %.2f GiB, L1+L2 峰值覆盖 %.1f%%) | 投机塔 %s | 预估访存 %.1f ms/tok\n",
            tag, hw->unified_memory ? "统一内存" : "独立显存",
            (double)hw->vram_total / (double)TIER_GIB,
            (double)hw->ram_avail / (double)TIER_GIB, (double)hw->ram_total / (double)TIER_GIB,
            (double)hw->disk_free / 1e9,
            (double)p->vram_dense_bytes / (double)TIER_GIB,
            p->n_vram_layers, (double)p->vram_layers_bytes / (double)TIER_GIB,
            (double)p->vram_arena_bytes / (double)TIER_GIB, p->total_hot_slots, p->total_experts, p->bounce_slots,
            (double)spec->kv_scratch_bytes / (double)TIER_GIB,
            p->total_ram_slots, (double)p->ram_pool_bytes / (double)TIER_GIB,
            ram_str,
            (double)p->ram_dma_bytes / (double)TIER_MIB,
            p->engram_in_ram ? " + engram 驻留内存" : "",
            (p->preload_ram_all || p->unified_full || p->vram_full) ? "全关闭 (零 SSD 读取)" : "O_DIRECT 并发直读未命中冷专家 + 流式 H2D",
            p->ssd_cold_experts, p->total_experts, (double)p->ssd_stream_bytes / (double)TIER_GIB,
            cov_pct,
            p->mtp_active ? "ON" : "OFF(省显存与冷专家放大)",
            p->est_moe_ms_per_tok);
}
