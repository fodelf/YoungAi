/* core_tier_plan.h — 参考 Strata 的显存/内存/硬盘三层动态规划加载器(纯 C99, 零 env)。
 *
 * 解决什么问题:
 *   113.6 GB 的 V4.1 底座(5.8 GB 稠密骨架 + 2.6 GB 草稿塔 + 105.2 GB VQ 路由专家)在 128 GB 统一内存(DGX Spark)
 *   上可整份常驻设备(零读盘); 而在 24G 显存 + 64G 内存 + 250G 硬盘(或 Colab L4/T4)上整模型装不进显存甚至装不进内存。
 *   本模块在加载期按真实硬件容量与带宽求二维动态规划(VRAM × RAM 容量背包), 自动决定:
 *     - Tier 1 (VRAM): 稠密骨架 + 侧车必驻; 剩余显存分配给整层常驻或按层自适应热专家缓存槽(优先补贴 SSD 层)
 *     - Tier 2 (RAM) : 锁页/对齐主机专家池(内存够放整个模型时 SSD 层数恒为 0, 绝不走盘读)
 *     - Tier 3 (SSD) : 仅当 VRAM + RAM 仍放不下时, 剩余层走 O_DIRECT 按需只读每步选中的 top-K 专家(6×6.8 MB/层)
 */
#ifndef DS4_CORE_TIER_PLAN_H
#define DS4_CORE_TIER_PLAN_H

#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define DS4_TIER_MAX_LAYERS 64u

typedef enum {
    DS4_TIER_MODE_AUTO     = 0, /* 默认: 按硬件容量与模型参数动态规划 */
    DS4_TIER_MODE_RESIDENT = 1, /* 强制全常驻(统一内存/超大显存快路) */
    DS4_TIER_MODE_TIERED   = 2  /* 强制启用三层虚拟专家池(供小模型对拍验证) */
} ds4_tier_mode;

typedef enum {
    DS4_LAYER_TIER_VRAM = 0,    /* 整层专家 blob 常驻显存/统一内存(零 PCIe/SSD, 支持 CUDA Graph) */
    DS4_LAYER_TIER_RAM  = 1,    /* 整层驻留主机 RAM 专家池, 显存配 hot_slots 个热专家缓存槽 */
    DS4_LAYER_TIER_SSD  = 2     /* 整层留盘(O_DIRECT 并发直读选中专家), 显存配 hot_slots 个热缓存槽 */
} ds4_layer_tier;

typedef struct {
    ds4_tier_mode mode;
    uint64_t vram_budget_bytes;   /* 0 = 自动探测 GPU 显存 */
    uint64_t ram_budget_bytes;    /* 0 = 自动探测系统可用内存 */
    uint64_t disk_budget_bytes;   /* 0 = 自动探测磁盘剩余空间 */
    uint64_t expert_cache_bytes;  /* 0 = 由规划器按剩余显存自动切分 */
} ds4_tier_user_cfg;

typedef struct {
    int      unified_memory;      /* 1 = GB10/Grace/Apple 统一内存, 0 = 独显 */
    uint64_t vram_total;
    uint64_t vram_free;
    uint64_t ram_total;
    uint64_t ram_avail;
    uint64_t disk_free;
    double   bw_vram_gbps;
    double   bw_pcie_gbps;
    double   bw_ssd_gbps;
} ds4_tier_hw;

typedef struct {
    uint32_t n_layer;
    uint32_t n_expert;            /* 每层总专家数(V4.1 = 384) */
    uint32_t n_expert_used;       /* 每 token 激活专家数(V4.1 = 6) */
    uint64_t dense_bytes;         /* 骨架 + 输出头 + 已挂侧车字节 */
    uint64_t mtp_bytes;           /* DSpark 三塔字节(无则 0) */
    int      mtp_mode;            /* 0=关, 1=自动按收益判, 2=强制开 */
    uint64_t kv_scratch_bytes;    /* 运行期 KV + 激活暂存预留 */
    uint64_t engram_bytes;        /* 外部 engram 表总字节(no_engram 或 V4 为 0) */
    uint64_t layer_prefix_bytes;  /* 单层 DQVL blob 前缀(头+槽表+常驻码本)上限, 0=按 64 KiB 估算 */
    uint64_t layer_bytes[DS4_TIER_MAX_LAYERS];
    uint64_t layer_off[DS4_TIER_MAX_LAYERS];
} ds4_tier_model_spec;

typedef struct {
    int            valid;
    int            unified_full;         /* 1 = 统一内存整模型常驻(Spark 默认路, 零改动零读盘) */
    int            vram_full;            /* 1 = 独显显存整模型常驻(零 RAM 池, 零读盘) */
    int            use_virtual_arena;    /* 1 = 启用专家级分层缓存与按需搬运 */
    int            unified_expert_cache; /* 1 = Strata 专家级全局 L1(VRAM) + L2(RAM) + L3(SSD) 统一缓存 */
    int            preload_ram_all;      /* 0 = 按需三级; 1 = RAM 全量包纳(0盘读); 2 = L1+L2 排他全量预装(0盘读) */
    int            mtp_active;           /* 规划裁定的投机塔开关 */
    int            engram_in_ram;        /* 1 = 内存富余可把 engram 常驻内存免读盘 */
    uint32_t       n_layer;
    uint32_t       total_experts;        /* 全模型总专家数(L * E) */
    uint32_t       n_vram_layers;
    uint32_t       n_ram_layers;
    uint32_t       n_ssd_layers;
    uint32_t       bounce_slots;         /* 显存瞬态周转专家槽数(解码兜底 + 预填分批共用) */
    uint32_t       total_hot_slots;      /* Tier 1 (VRAM) 全局专家热缓存槽数 */
    uint32_t       total_ram_slots;      /* Tier 2 (RAM) 全局温专家缓存槽数 */
    uint32_t       ssd_cold_experts;     /* Tier 3 (SSD) 超出 VRAM+RAM 后留盘冷长尾专家数 */
    uint64_t       max_expert_bytes;     /* 单个专家对齐后的槽位字节 */
    uint64_t       vram_dense_bytes;
    uint64_t       vram_arena_bytes;     /* 虚拟专家池总显存(头表 + 热缓存槽 + 周转槽) */
    uint64_t       vram_layers_bytes;    /* 整层常驻显存的专家层总字节 */
    uint64_t       ram_pool_bytes;       /* Tier 2 主机内存池总字节 */
    uint64_t       ram_dma_bytes;        /* 主机锁页 DMA 周转环字节 */
    uint64_t       ssd_stream_bytes;     /* Tier 3 留盘按需直读冷长尾字节 */
    double         est_moe_ms_per_tok;   /* 规划器估计的每 token 专家访存耗时(ms) */
    ds4_layer_tier layer_tier[DS4_TIER_MAX_LAYERS];
    uint16_t       hot_slots[DS4_TIER_MAX_LAYERS];
} ds4_tier_plan;

/* CLI/Server 共用的参数设值与解析入口(不读任何环境变量) */
void ds4_tier_set_mode(ds4_tier_mode mode);
void ds4_tier_set_vram_budget_mb(uint64_t mb);
void ds4_tier_set_ram_budget_mb(uint64_t mb);
void ds4_tier_set_disk_budget_mb(uint64_t mb);
void ds4_tier_set_expert_cache_mb(uint64_t mb);
const ds4_tier_user_cfg *ds4_tier_get_user_cfg(void);
int  ds4_tier_parse_cli_arg(const char *arg, int *i, int argc, char **argv);

/* 硬件探测 + 纯函数二维动态规划求解(单测可直接喂合成 hw/spec 校验各档硬件决策) */
void ds4_tier_probe_hw(ds4_tier_hw *hw, const char *model_path, uint64_t vram_free_b, uint64_t vram_total_b, int unified);
bool ds4_tier_plan_solve(const ds4_tier_hw *hw, const ds4_tier_user_cfg *cfg,
                         const ds4_tier_model_spec *spec, ds4_tier_plan *out);
void ds4_tier_plan_print(const ds4_tier_hw *hw, const ds4_tier_model_spec *spec, const ds4_tier_plan *plan);
const ds4_tier_plan *ds4_tier_active_plan(void);
void ds4_tier_set_active_plan(const ds4_tier_plan *plan);

#ifdef __cplusplus
}
#endif

#endif
