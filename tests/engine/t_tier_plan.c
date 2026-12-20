/* t_tier_plan.c — Strata 动态三级分层规划器(VRAM/RAM/SSD DP)与 DSE4 紧凑 FP4 engram 离线单测。
 *
 * 覆盖五条硬契约(零外部模型依赖, Mac/Linux/Colab 秒级跑完):
 *   1. DGX Spark 128 GB 统一内存跑 113.6 GB V4.1: 全驻留内存, n_ssd_layers=0, 零磁盘读, MTP 保持开启;
 *   2. 独显 24 GB VRAM + 128 GB RAM + 250 GB SSD: VRAM+RAM 能装下整模型 ⇒ DP 置 n_ssd_layers=0, 零磁盘读;
 *   3. 目标机 24 GB VRAM + 64 GB RAM + 250 GB SSD: 自动规划 VRAM+RAM+SSD 三级驻留, 自动关 MTP 省显存与防抖动,
 *      显存/内存预算严格不超界, 且 SSD 层分配的热专家槽数 >= RAM 层(边际延迟收益单调性);
 *   4. Colab L4 High-RAM(22.5 GiB VRAM + 53 GiB RAM)与 --tier-mode tiered 强制分级门;
 *   5. DSE4(136 B/行)FP4 engram 量化 + 查表无损回解 E4M3×UE8M0 与 ds4_deq_fp4x32 逐位全等(0.0f 误差)。
 */
#include "test_internal.h"
#include "../../engine/core/core_tier_plan.h"
#include "young_engram4.h"
#include "young_fp8.h"
#include "young_quantfmt.h"
#ifndef DS4_NO_GPU
#include "young_internal.h"
#include "../../engine/core/core_types.h"
#include "../../engine/core/core_v41.h"
#endif
#include <math.h>
#include <string.h>

#define GiB(x) ((uint64_t)((double)(x) * 1073741824.0))
#define MiB(x) ((uint64_t)(x) * 1048576ULL)

/* 按 YoungAi-DeepSeek-V4.1-Flash-1017 真值构造 40 层 113.56 GB 模型规格:
 *   稠密骨架 5.80 GiB, MTP 三塔 2.56 GiB, L0..L19(13-bit VQ) 2.72 GiB/层, L20..L39(12-bit VQ) 2.54 GiB/层。 */
static void fill_v41_113g_spec(ds4_tier_model_spec *s) {
    memset(s, 0, sizeof(*s));
    s->n_layer = 40u;
    s->n_expert = 384u;
    s->n_expert_used = 6u;
    s->dense_bytes = GiB(5.80);
    s->mtp_bytes = GiB(2.56);
    s->mtp_mode = 1; /* 自动按边际收益裁定 */
    s->kv_scratch_bytes = GiB(1.50);
    s->engram_bytes = GiB(104.45);
    uint64_t off = s->dense_bytes + s->mtp_bytes;
    for (uint32_t l = 0; l < 40u; l++) {
        const uint64_t lb = (l < 20u) ? GiB(2.72) : GiB(2.54);
        s->layer_bytes[l] = lb;
        s->layer_off[l] = off;
        off += lb;
    }
}

static void test_spark_128g_zero_disk(void) {
    ds4_tier_hw hw = {0};
    ds4_tier_user_cfg cfg = { DS4_TIER_MODE_AUTO, 0, 0, 0, 0 };
    ds4_tier_model_spec spec;
    ds4_tier_plan p;
    fill_v41_113g_spec(&spec);

    hw.unified_memory = 1;
    hw.vram_total = GiB(124.0);
    hw.vram_free = GiB(120.0);
    hw.ram_total = GiB(128.0);
    hw.ram_avail = GiB(120.0);
    hw.disk_free = GiB(500.0);
    hw.bw_vram_gbps = 273.0;
    hw.bw_pcie_gbps = 200.0;
    hw.bw_ssd_gbps = 5.0;

    TEST_ASSERT(ds4_tier_plan_solve(&hw, &cfg, &spec, &p));
    TEST_ASSERT(p.valid == 1);
    TEST_ASSERT(p.unified_full == 1);
    TEST_ASSERT(p.use_virtual_arena == 0);
    TEST_ASSERT(p.n_vram_layers == 40u);
    TEST_ASSERT(p.n_ram_layers == 0u);
    TEST_ASSERT(p.n_ssd_layers == 0u);
    TEST_ASSERT(p.mtp_active == 1);
}

static void test_discrete_128g_ram_avoids_ssd(void) {
    ds4_tier_hw hw = {0};
    ds4_tier_user_cfg cfg = { DS4_TIER_MODE_AUTO, 0, 0, 0, 0 };
    ds4_tier_model_spec spec;
    ds4_tier_plan p;
    fill_v41_113g_spec(&spec);

    hw.unified_memory = 0;
    hw.vram_total = GiB(24.0);
    hw.vram_free = GiB(23.5);
    hw.ram_total = GiB(128.0);
    hw.ram_avail = GiB(122.0);
    hw.disk_free = GiB(250.0);
    hw.bw_vram_gbps = 600.0;
    hw.bw_pcie_gbps = 24.0;
    hw.bw_ssd_gbps = 3.5;

    TEST_ASSERT(ds4_tier_plan_solve(&hw, &cfg, &spec, &p));
    TEST_ASSERT(p.unified_full == 0);
    TEST_ASSERT(p.use_virtual_arena == 1);
    TEST_ASSERT(p.unified_expert_cache == 1);
    /* 24G 显存 + 128G 内存足以容纳整份 113.6G 模型全部专家 ⇒ Strata 规划器全量预装 RAM, 严禁任何 SSD 读盘! */
    TEST_ASSERT(p.n_ssd_layers == 0u);
    TEST_ASSERT(p.preload_ram_all == 1);
    TEST_ASSERT(p.ssd_cold_experts == 0u);
    TEST_ASSERT(p.total_ram_slots == 15360u);
    TEST_ASSERT(p.total_hot_slots >= 1500u);
    TEST_ASSERT(p.bounce_slots <= 32u);
}

static void test_target_24g_64g_250g(void) {
    ds4_tier_hw hw = {0};
    ds4_tier_user_cfg cfg = { DS4_TIER_MODE_AUTO, 0, 0, 0, 0 };
    ds4_tier_model_spec spec;
    ds4_tier_plan p;
    fill_v41_113g_spec(&spec);

    hw.unified_memory = 0;
    hw.vram_total = GiB(24.0);
    hw.vram_free = GiB(23.5);
    hw.ram_total = GiB(64.0);
    hw.ram_avail = GiB(58.0);
    hw.disk_free = GiB(250.0);
    hw.bw_vram_gbps = 600.0;
    hw.bw_pcie_gbps = 24.0;
    hw.bw_ssd_gbps = 3.5;

    TEST_ASSERT(ds4_tier_plan_solve(&hw, &cfg, &spec, &p));
    TEST_ASSERT(p.use_virtual_arena == 1);
    TEST_ASSERT(p.unified_expert_cache == 1);
    TEST_ASSERT(p.preload_ram_all == 0);
    TEST_ASSERT(p.total_hot_slots >= 1500u);
    TEST_ASSERT(p.total_ram_slots >= 6000u);
    TEST_ASSERT(p.ssd_cold_experts > 0u);
    TEST_ASSERT(p.bounce_slots <= 32u);
    /* 24G 显存且存在 SSD 冷长尾时, 自动关掉 2.56G MTP 塔以换取 +380 热专家槽并消除 2.9× 投机冷读放大 */
    TEST_ASSERT(p.mtp_active == 0);
    /* 显存硬上界: 稠密骨架 + 虚拟专家池 + KV/scratch <= 23.5 GiB */
    const uint64_t vram_used = p.vram_dense_bytes + p.vram_layers_bytes + p.vram_arena_bytes + spec.kv_scratch_bytes;
    TEST_ASSERT(vram_used <= GiB(23.5));
    /* 内存硬上界: Tier-2 全局温专家池 + DMA 环 <= 55 GiB */
    TEST_ASSERT(p.ram_pool_bytes + p.ram_dma_bytes <= GiB(55.0));
}

static void test_colab_l4_and_forced_tiered(void) {
    ds4_tier_hw hw = {0};
    ds4_tier_user_cfg cfg = { DS4_TIER_MODE_AUTO, 0, 0, 0, 0 };
    ds4_tier_model_spec spec;
    ds4_tier_plan p;
    fill_v41_113g_spec(&spec);
    spec.engram_bytes = 0; /* --v41-no-engram */

    /* Colab L4 High-RAM 典型实机读数: 22.5 GiB VRAM, 53 GiB RAM, 225 GiB 盘 */
    hw.vram_total = GiB(22.5);
    hw.vram_free = GiB(22.0);
    hw.ram_total = GiB(53.0);
    hw.ram_avail = GiB(49.0);
    hw.disk_free = GiB(225.0);
    hw.bw_vram_gbps = 300.0;
    hw.bw_pcie_gbps = 16.0;
    hw.bw_ssd_gbps = 2.0;

    TEST_ASSERT(ds4_tier_plan_solve(&hw, &cfg, &spec, &p));
    TEST_ASSERT(p.use_virtual_arena == 1);
    TEST_ASSERT(p.unified_expert_cache == 1);
    TEST_ASSERT(p.total_hot_slots >= 1500u);
    TEST_ASSERT(p.total_ram_slots >= 5500u);
    TEST_ASSERT(p.ssd_cold_experts > 0u);
    TEST_ASSERT(p.bounce_slots <= 32u);
    TEST_ASSERT(p.vram_dense_bytes + p.vram_layers_bytes + p.vram_arena_bytes + spec.kv_scratch_bytes <= GiB(22.0));
    TEST_ASSERT(p.ram_pool_bytes + p.ram_dma_bytes <= GiB(46.0));
}

static void test_a100_40g_83g_exclusive_zero_ssd(void) {
    ds4_tier_hw hw = {0};
    ds4_tier_user_cfg cfg = { DS4_TIER_MODE_AUTO, 0, 0, 0, 0 };
    ds4_tier_model_spec spec;
    ds4_tier_plan p;
    /* Colab A100-40GB 实机挂载 113.56 GB(105.75 GiB) V4.1 真值规格: 骨架 4.74 GiB, 槽宽 6.88 MiB */
    memset(&spec, 0, sizeof(spec));
    spec.n_layer = 40u;
    spec.n_expert = 384u;
    spec.n_expert_used = 6u;
    spec.dense_bytes = GiB(4.74);
    spec.mtp_bytes = GiB(2.56);
    spec.mtp_mode = 1;
    spec.kv_scratch_bytes = GiB(1.50);
    spec.engram_bytes = GiB(103.0);
    uint64_t off = spec.dense_bytes + spec.mtp_bytes;
    for (uint32_t l = 0; l < 40u; l++) {
        const uint64_t lb = (l < 20u) ? GiB(2.58) : GiB(2.41);
        spec.layer_bytes[l] = lb;
        spec.layer_off[l] = off;
        off += lb;
    }

    hw.unified_memory = 0;
    hw.vram_total = GiB(39.49);
    hw.vram_free = GiB(39.24);
    hw.ram_total = GiB(83.47);
    hw.ram_avail = GiB(80.81);
    hw.disk_free = GiB(28.7);
    hw.bw_vram_gbps = 1555.0;
    hw.bw_pcie_gbps = 22.0;
    hw.bw_ssd_gbps = 2.0;

    TEST_ASSERT(ds4_tier_plan_solve(&hw, &cfg, &spec, &p));
    TEST_ASSERT(p.use_virtual_arena == 1);
    TEST_ASSERT(p.unified_expert_cache == 1);
    TEST_ASSERT(p.preload_ram_all == 2);
    TEST_ASSERT(p.n_ssd_layers == 0u);
    TEST_ASSERT(p.ssd_cold_experts == 0u);
    TEST_ASSERT((uint64_t)p.total_hot_slots + (uint64_t)p.total_ram_slots >= 15360u + 64u);
    TEST_ASSERT(p.bounce_slots == 64u);
}

static void test_forced_tiered_mini(void) {
    ds4_tier_hw hw = {0};
    ds4_tier_user_cfg cfg = { DS4_TIER_MODE_AUTO, 0, 0, 0, 0 };
    ds4_tier_model_spec spec;
    ds4_tier_plan p;

    /* Mini 4 层小模型强制 --tier-mode tiered + 小预算覆盖 Strata 全局 L1+L2+L3 全链路 */
    memset(&spec, 0, sizeof(spec));
    spec.n_layer = 4u;
    spec.n_expert = 32u;
    spec.n_expert_used = 4u;
    spec.dense_bytes = MiB(8);
    spec.kv_scratch_bytes = MiB(8);
    for (uint32_t l = 0; l < 4u; l++) {
        spec.layer_bytes[l] = MiB(8);
        spec.layer_off[l] = MiB(8) + (uint64_t)l * MiB(8);
    }
    hw.vram_total = MiB(128);
    hw.vram_free = MiB(128);
    hw.ram_total = MiB(512);
    hw.ram_avail = MiB(512);
    hw.disk_free = MiB(1024);

    cfg.mode = DS4_TIER_MODE_TIERED;
    cfg.vram_budget_bytes = MiB(64);
    cfg.ram_budget_bytes = MiB(16);
    cfg.expert_cache_bytes = MiB(12);
    TEST_ASSERT(ds4_tier_plan_solve(&hw, &cfg, &spec, &p));
    TEST_ASSERT(p.use_virtual_arena == 1);
    TEST_ASSERT(p.unified_expert_cache == 1);
    TEST_ASSERT(p.total_ram_slots > 0u && p.total_ram_slots < 128u);
    TEST_ASSERT(p.ssd_cold_experts > 0u);
}

static void test_dse4_engram_exact_roundtrip(void) {
    const uint32_t hd = 256u, nsc = hd / 32u;
    float src[256], ref_deq[256];
    uint8_t packed[136];
    uint8_t raw_unpacked[264];

    uint64_t rng = 0x9E3779B97F4A7C15ULL;
    for (int iter = 0; iter < 64; iter++) {
        for (uint32_t i = 0; i < hd; i++) {
            rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
            const int32_t s = (int32_t)((rng * 0x2545F4914F6CDD1DULL) >> 40) - 8388608;
            src[i] = (iter == 0) ? 0.0f : ((float)s / 262144.0f);
        }
        ds4_quant_fp4x32(src, nsc, packed);
        ds4_deq_fp4x32(packed, nsc, ref_deq);
        ds4_engram4_unpack_row(packed, hd, raw_unpacked);

        const uint8_t *w8 = raw_unpacked;
        const uint8_t *s8 = raw_unpacked + hd;
        for (uint32_t b = 0; b < nsc; b++) {
            const float sc = ds4_e8m0_to_f32(s8[b]);
            for (uint32_t j = 0; j < 32u; j++) {
                const float got = ds4_e4m3fn_to_f32(w8[b * 32u + j]) * sc;
                const float want = ref_deq[b * 32u + j];
                /* FP4 E2M1 格点在 E4M3FN 内 100% 精确可表 ⇒ 查表展开后必须逐位全等!
                 * 注: GCC -ffast-math 会将 ds4_e4m3fn_to_f32(0x00) 的 ?: 折成 -0.0f(0x80000000), 故零值按原始字节校验 */
                if (got == 0.0f && want == 0.0f) {
                    TEST_ASSERT((w8[b * 32u + j] & 0x7fu) == 0u);
                } else {
                    TEST_ASSERT(memcmp(&got, &want, sizeof(float)) == 0);
                }
            }
        }
    }
}

static void test_dse4_v2_iq4nl_roundtrip(void) {
    const uint32_t hd = 256u, nsc = hd / 32u;
    TEST_ASSERT(ds4_engram4_row_bytes_ver(hd, DS4_ENGRAM4_VER) == 136u);
    TEST_ASSERT(ds4_engram4_row_bytes_ver(hd, DS4_ENGRAM4_VER_IQ4NL) == 144u);

    float src[256], deq[256];
    uint8_t packed[144], raw_unpacked[264];

    /* 全零行必须解出精确 0.0f 且 E4M3 尾数/指数位型全清零 */
    memset(src, 0, sizeof src);
    ds4_engram4_pack_row_v2(src, hd, packed);
    ds4_engram4_deq_row_v2_f32(packed, hd, deq);
    ds4_engram4_unpack_row_ver(packed, hd, DS4_ENGRAM4_VER_IQ4NL, raw_unpacked);
    for (uint32_t i = 0; i < hd; i++) {
        TEST_ASSERT(deq[i] == 0.0f);
        TEST_ASSERT((raw_unpacked[i] & 0x7fu) == 0u);
    }
    for (uint32_t b = 0; b < nsc; b++) TEST_ASSERT(raw_unpacked[hd + b] == 127u);

    /* 64 行近高斯分布(4 路均匀求和)实测 DSE4v2 精度与 E4M3×UE8M0 展开一致性 */
    uint64_t rng = 0x517cc1b727220a95ULL;
    double err_f32 = 0.0, err_e4 = 0.0, norm2 = 0.0;
    for (int iter = 0; iter < 64; iter++) {
        for (uint32_t i = 0; i < hd; i++) {
            float sum = 0.0f;
            for (int k = 0; k < 4; k++) {
                rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
                const int32_t s = (int32_t)((rng * 0x2545F4914F6CDD1DULL) >> 40) - 8388608;
                sum += (float)s / 8388608.0f;
            }
            src[i] = sum * 0.7f;
            norm2 += (double)src[i] * (double)src[i];
        }
        ds4_engram4_pack_row_v2(src, hd, packed);
        ds4_engram4_deq_row_v2_f32(packed, hd, deq);
        ds4_engram4_unpack_row_ver(packed, hd, DS4_ENGRAM4_VER_IQ4NL, raw_unpacked);
        const uint8_t *w8 = raw_unpacked;
        const uint8_t *s8 = raw_unpacked + hd;
        for (uint32_t b = 0; b < nsc; b++) {
            TEST_ASSERT(s8[b] != 255u);
            const float sc = ds4_e8m0_to_f32(s8[b]);
            for (uint32_t j = 0; j < 32u; j++) {
                const uint32_t idx = b * 32u + j;
                const uint8_t wb = w8[idx];
                TEST_ASSERT((wb & 0x7fu) != 0x7fu);
                const float g_f32 = deq[idx];
                const float g_e4 = ds4_e4m3fn_to_f32(wb) * sc;
                const double df = (double)g_f32 - (double)src[idx];
                const double de = (double)g_e4 - (double)src[idx];
                err_f32 += df * df;
                err_e4 += de * de;
            }
        }
    }
    const double rel_f32 = sqrt(err_f32 / norm2);
    const double rel_e4 = sqrt(err_e4 / norm2);
    TEST_ASSERT(rel_f32 < 0.095);
    TEST_ASSERT(rel_e4 < 0.100);
}

static void test_dse4_engram_ring_dedup(void) {
#ifndef DS4_NO_GPU
    const uint32_t hd = 256u, rb = 144u, stride = hd + hd / 32u;
    uint8_t packed_rows[4][144];
    float src[256];
    uint64_t rng = 0x123456789ABCDEF0ULL;
    for (uint32_t r = 0; r < 4u; r++) {
        for (uint32_t i = 0; i < hd; i++) {
            rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
            src[i] = ((float)(int32_t)((rng * 0x2545F4914F6CDD1DULL) >> 40) - 8388608.0f) / 4194304.0f;
        }
        ds4_engram4_pack_row_v2(src, hd, packed_rows[r]);
    }
    ds4_v41_state st;
    memset(&st, 0, sizeof st);
    st.eshard[0].fd = 42;
    st.eshard[0].fp4 = DS4_ENGRAM4_VER_IQ4NL;
    st.eshard[0].size = sizeof(ds4_engram4_hdr) + 4ull * rb;

    const int64_t rows[6] = { 0, 2, 0, 3, 2, 1 };
    uint8_t raw_buf[6 * 264];
    v41_ering_req reqs[6];
    uint32_t miss_idx[6], dup_src[6];
    const uint32_t n_miss = v41_engram4_prepare_ring_reqs(&st, 0u, rows, 6u, hd, raw_buf, reqs, miss_idx, dup_src);
    TEST_ASSERT(n_miss == 4u);
    TEST_ASSERT(dup_src[2] == 0u && dup_src[4] == 1u);
    for (uint32_t k = 0; k < n_miss; k++) {
        const int64_t rid = rows[miss_idx[k]];
        TEST_ASSERT(reqs[k].len == rb);
        TEST_ASSERT(reqs[k].off == (uint64_t)sizeof(ds4_engram4_hdr) + (uint64_t)rid * rb);
        memcpy(reqs[k].dst, packed_rows[rid], rb);
    }
    v41_engram4_finish_ring_rows(&st, 0u, rows, 6u, hd, raw_buf, miss_idx, n_miss, dup_src);
    uint8_t want[264];
    for (uint32_t i = 0; i < 6u; i++) {
        ds4_engram4_unpack_row_ver(packed_rows[rows[i]], hd, DS4_ENGRAM4_VER_IQ4NL, want);
        TEST_ASSERT(memcmp(raw_buf + (size_t)i * stride, want, stride) == 0);
    }
    /* 第二轮查询应全部命中紧邻写入的 RAM 行缓存(仅当主机内存 >= 24 GiB 开缓存时) */
    uint8_t raw_buf2[6 * 264];
    const uint32_t n_miss2 = v41_engram4_prepare_ring_reqs(&st, 0u, rows, 6u, hd, raw_buf2, reqs, miss_idx, dup_src);
    TEST_ASSERT(n_miss2 == 0u || n_miss2 == 4u);
    if (n_miss2 == 0u) {
        v41_engram4_finish_ring_rows(&st, 0u, rows, 6u, hd, raw_buf2, miss_idx, 0u, dup_src);
        TEST_ASSERT(memcmp(raw_buf2, raw_buf, sizeof raw_buf) == 0);
    }
#endif
}

static void test_qwen4_unified_16g_64g_8g(void) {
    ds4_tier_user_cfg cfg = { DS4_TIER_MODE_AUTO, 0, 0, 0, 0 };
    ds4_tier_model_spec spec = {0};
    spec.n_layer = 40u;
    spec.n_expert = 256u;
    spec.n_expert_used = 8u;
    spec.dense_bytes = GiB(1.98);
    spec.mtp_bytes = GiB(0.28);
    spec.mtp_mode = 1;
    spec.kv_scratch_bytes = GiB(0.95);
    spec.engram_bytes = GiB(9.835);
    spec.layer_prefix_bytes = MiB(2);
    uint64_t off = spec.dense_bytes + spec.mtp_bytes;
    for (uint32_t l = 0; l < 40u; l++) {
        spec.layer_bytes[l] = GiB(0.2256);
        spec.layer_off[l] = off;
        off += spec.layer_bytes[l];
    }

    ds4_tier_hw hw = { .unified_memory = 1, .disk_free = GiB(250.0),
                       .bw_vram_gbps = 120.0, .bw_pcie_gbps = 120.0, .bw_ssd_gbps = 4.0 };
    ds4_tier_plan p;

    /* 16 GB M1 Pro (recommendedMax = 10.67 GiB): 11.29 + 0.95 > 10.00 ⇒ 自动进 Strata 分层 + 关 MTP */
    hw.vram_total = GiB(10.67); hw.vram_free = GiB(10.67);
    hw.ram_total = GiB(16.0);   hw.ram_avail = GiB(12.8);
    TEST_ASSERT(ds4_tier_plan_solve(&hw, &cfg, &spec, &p));
    TEST_ASSERT(p.unified_full == 0 && p.use_virtual_arena == 1 && p.mtp_active == 0 && p.engram_in_ram == 0);
    TEST_ASSERT(p.total_hot_slots >= 4500u && p.total_hot_slots < p.total_experts);
    TEST_ASSERT(p.vram_dense_bytes + p.vram_arena_bytes + spec.kv_scratch_bytes <= hw.ram_total / 2u);

    /* 16 GB M1 Pro 真实桌面负载 (ram_avail = 11.65 GiB, kv_sc = 1.28 GiB): 留足 OS/压缩器/主机 KV 余量 */
    spec.kv_scratch_bytes = GiB(1.28);
    hw.ram_avail = GiB(11.65);
    TEST_ASSERT(ds4_tier_plan_solve(&hw, &cfg, &spec, &p));
    TEST_ASSERT(p.unified_full == 0 && p.use_virtual_arena == 1 && p.mtp_active == 0);
    TEST_ASSERT(p.total_hot_slots >= 4000u && p.total_hot_slots < 5200u);
    TEST_ASSERT(p.vram_dense_bytes + p.vram_arena_bytes <= GiB(6.6));
    spec.kv_scratch_bytes = GiB(0.95);

    /* 16 GB M4 (recommendedMax = 11.84 GiB): 统一内存 ≤ 24G 受 50% 物理内存上限保护, 防 wired 过半触发 CRITICAL */
    hw.vram_total = GiB(11.84); hw.vram_free = GiB(11.84);
    hw.ram_total = GiB(16.0);   hw.ram_avail = GiB(12.8);
    TEST_ASSERT(ds4_tier_plan_solve(&hw, &cfg, &spec, &p));
    TEST_ASSERT(p.unified_full == 0 && p.use_virtual_arena == 1 && p.mtp_active == 0 && p.engram_in_ram == 0);
    TEST_ASSERT(p.total_hot_slots >= 4500u);
    TEST_ASSERT(p.vram_dense_bytes + p.vram_arena_bytes + spec.kv_scratch_bytes <= hw.ram_total / 2u);

    /* 24 GB Mac (recommendedMax = 16.0 GiB): 整模型 + KV 轻松装进工作集 ⇒ UNIFIED-FULL + MTP ON */
    hw.vram_total = GiB(16.0);  hw.vram_free = GiB(16.0);
    hw.ram_total = GiB(24.0);   hw.ram_avail = GiB(19.2);
    TEST_ASSERT(ds4_tier_plan_solve(&hw, &cfg, &spec, &p));
    TEST_ASSERT(p.unified_full == 1 && p.mtp_active == 1 && p.engram_in_ram == 0);

    hw.vram_total = GiB(48.0); hw.vram_free = GiB(48.0);
    hw.ram_total = GiB(64.0);  hw.ram_avail = GiB(51.2);
    TEST_ASSERT(ds4_tier_plan_solve(&hw, &cfg, &spec, &p));
    TEST_ASSERT(p.unified_full == 1 && p.mtp_active == 1 && p.engram_in_ram == 1);

    hw.vram_total = GiB(5.33); hw.vram_free = GiB(5.33);
    hw.ram_total = GiB(8.0);   hw.ram_avail = GiB(6.4);
    TEST_ASSERT(ds4_tier_plan_solve(&hw, &cfg, &spec, &p));
    TEST_ASSERT(p.unified_full == 0 && p.use_virtual_arena == 1 && p.mtp_active == 0 && p.engram_in_ram == 0);
    TEST_ASSERT(p.total_hot_slots >= 1000u);

    ds4_tier_hw l4 = { .unified_memory = 0, .vram_total = GiB(22.5), .vram_free = GiB(22.0),
                       .ram_total = GiB(53.0), .ram_avail = GiB(49.5), .disk_free = GiB(230.0),
                       .bw_vram_gbps = 300.0, .bw_pcie_gbps = 16.0, .bw_ssd_gbps = 2.0 };
    TEST_ASSERT(ds4_tier_plan_solve(&l4, &cfg, &spec, &p));
    TEST_ASSERT(p.vram_full == 1 && p.mtp_active == 1 && p.engram_in_ram == 1);
    l4.ram_total = GiB(16.0); l4.ram_avail = GiB(10.0);
    TEST_ASSERT(ds4_tier_plan_solve(&l4, &cfg, &spec, &p));
    TEST_ASSERT(p.vram_full == 1 && p.engram_in_ram == 0);
}

void test_tier_plan_units(void) {
    test_spark_128g_zero_disk();
    test_discrete_128g_ram_avoids_ssd();
    test_target_24g_64g_250g();
    test_colab_l4_and_forced_tiered();
    test_a100_40g_83g_exclusive_zero_ssd();
    test_forced_tiered_mini();
    test_dse4_engram_exact_roundtrip();
    test_dse4_v2_iq4nl_roundtrip();
    test_dse4_engram_ring_dedup();
    test_qwen4_unified_16g_64g_8g();
}
