/* ds4_engram4.h — 紧凑 4-bit engram 分片格式('DSE4', 104.5 GB v1 FP4 / 110.6 GB v2 IQ4_NL)。
 *
 * 为什么零改 GPU 核就能跑:
 *   - v1 (DS4_ENGRAM4_VER = 1, 136 B/行 = 8×17B fp4x32 + ue8m0):
 *     FP4 E2M1 的全部 16 个值 {0, ±0.5, ±1, ±1.5, ±2, ±3, ±4, ±6} 都是 FP8 E4M3FN 的精确子集;
 *   - v2 (DS4_ENGRAM4_VER_IQ4NL = 2, 144 B/行 = 8×18B iq4_nl + fp16 scale):
 *     每 32 元素存储 1 个小端 FP16 正缩放因子 + 16 字节 4-bit 非线性码表索引(误差较 v1 低约 30%)。
 *     主机侧取回 144 B 后按块取 2 的幂 UE8M0 缩放因子并在 16 项查找表里原地展开成 264 B(256 B E4M3 + 8 B UE8M0),
 *     下游 CUDA / Metal 解码核与 CUDA Graph 零拷贝上传一字不改。
 */
#ifndef DS4_COMMON_ENGRAM4_H
#define DS4_COMMON_ENGRAM4_H

#include <math.h>
#include <stdint.h>
#include <string.h>

#include "young_float.h"
#include "young_fp8.h"

#define DS4_ENGRAM4_MAGIC          0x34455344u /* 'DSE4' LE */
#define DS4_ENGRAM4_VER            1u          /* FP4 E2M1 + UE8M0, 136 B/row (HD=256) */
#define DS4_ENGRAM4_VER_IQ4NL      2u          /* IQ4_NL 16-level + FP16 scale, 18 B/32 el */
#define DS4_ENGRAM4_VER_IQ4NL_128  3u          /* IQ4_NL 16-level + FP16 scale, 66 B/128 el */

typedef struct {
    uint32_t magic;
    uint32_t version;
    uint64_t n_rows;
    uint32_t head_dim;
    uint32_t reserved[3];
} ds4_engram4_hdr; /* 32 B 固定头 */

static inline uint32_t ds4_engram4_row_bytes(uint32_t head_dim) {
    return (head_dim / 32u) * 17u; /* HD=256 → 136 B (v1 兼容默认值) */
}

static inline uint32_t ds4_engram4_row_bytes_ver(uint32_t head_dim, uint32_t version) {
    if (version == DS4_ENGRAM4_VER_IQ4NL_128) return (head_dim / 128u) * 66u;
    if (version == DS4_ENGRAM4_VER_IQ4NL) return (head_dim / 32u) * 18u;
    return (head_dim / 32u) * 17u;
}

static inline const int8_t *ds4_iq4nl_kvalues_table(void) {
    static const int8_t kvalues[16] = {
        -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
    };
    return kvalues;
}

static inline const float *ds4_iq4nl_mids_table(void) {
    static const float mids[15] = {
        -115.5f, -93.5f, -74.0f, -57.0f, -42.0f, -28.5f, -16.0f,
        -4.5f, 7.0f, 19.0f, 31.5f, 45.5f, 61.0f, 79.0f, 101.0f
    };
    return mids;
}

static inline uint8_t ds4_iq4nl_nearest_idx(float v, const float *mids) {
    int lo = 0, hi = 15;
    while (lo < hi) {
        const int mid = (lo + hi) >> 1;
        if (v >= mids[mid]) lo = mid + 1;
        else hi = mid;
    }
    return (uint8_t)lo;
}

static inline int ds4_engram4_f16_pos_finite(uint16_t d16) {
    return (d16 & 0x8000u) == 0u && (d16 & 0x7FFFu) != 0u && (d16 & 0x7C00u) != 0x7C00u;
}

/* E2M1 nibble(0..15) → 精确等价的 E4M3FN 字节(s.eeee.mmm, bias=7) */
static inline void ds4_engram4_unpack_row(const uint8_t *src136, uint32_t head_dim, uint8_t *dst_raw) {
    static const uint8_t lut[16] = {
        0x00u, 0x30u, 0x38u, 0x3cu, 0x40u, 0x44u, 0x48u, 0x4cu, /* +0, +0.5, +1, +1.5, +2, +3, +4, +6 */
        0x80u, 0xb0u, 0xb8u, 0xbcu, 0xc0u, 0xc4u, 0xc8u, 0xccu  /* -0, -0.5, -1, -1.5, -2, -3, -4, -6 */
    };
    const uint32_t nblk = head_dim / 32u;
    uint8_t *w_out = dst_raw;
    uint8_t *s_out = dst_raw + head_dim;
    for (uint32_t b = 0; b < nblk; b++) {
        const uint8_t *blk = src136 + b * 17u;
        uint8_t *wo = w_out + b * 32u;
        for (uint32_t j = 0; j < 16u; j++) {
            const uint8_t v = blk[j];
            wo[2u * j]      = lut[v & 0x0fu];
            wo[2u * j + 1u] = lut[v >> 4];
        }
        s_out[b] = blk[16];
    }
}

/* f32 block → IQ4_NL + FP16 scale (2 + blk_sz/2 bytes): 4 档初值 × 2 轮交替最小二乘搜最优块缩放 */
static inline void ds4_engram4_pack_blk(const float *in, uint32_t blk_sz, uint8_t *blk) {
    static const float mults[4] = { 0.70f, 0.85f, 1.00f, 1.15f };
    const int8_t *kv = ds4_iq4nl_kvalues_table();
    const float *mids = ds4_iq4nl_mids_table();
    const uint32_t half_blk = blk_sz >> 1;
    float amax = 0.0f;
    for (uint32_t j = 0; j < blk_sz; j++) {
        const float a = fabsf(in[j]);
        if (a > amax) amax = a;
    }
    if (!(amax > 0.0f)) {
        memset(blk, 0, 2u + half_blk);
        return;
    }
    const float s0 = amax / 127.0f;
    uint16_t best_d16 = 0;
    uint8_t best_idx[128];
    memset(best_idx, 0, sizeof best_idx);
    double best_err = -1.0;
    for (int m = 0; m < 4; m++) {
        uint16_t d16 = ds4_f64_to_f16((double)(s0 * mults[m]));
        if (!ds4_engram4_f16_pos_finite(d16)) d16 = 0x0001u;
        float d = ds4_f16_to_f32(d16);
        uint8_t idx[128];
        for (int it = 0; it < 2; it++) {
            const float inv_d = 1.0f / d;
            double num = 0.0, den = 0.0;
            for (uint32_t j = 0; j < blk_sz; j++) {
                const uint8_t k = ds4_iq4nl_nearest_idx(in[j] * inv_d, mids);
                idx[j] = k;
                const double q = (double)kv[k];
                num += (double)in[j] * q;
                den += q * q;
            }
            if (num > 0.0 && den > 0.0) {
                const uint16_t cand = ds4_f64_to_f16(num / den);
                if (ds4_engram4_f16_pos_finite(cand)) {
                    d16 = cand;
                    d = ds4_f16_to_f32(d16);
                }
            }
        }
        const float inv_d = 1.0f / d;
        double err = 0.0;
        for (uint32_t j = 0; j < blk_sz; j++) {
            const uint8_t k = ds4_iq4nl_nearest_idx(in[j] * inv_d, mids);
            idx[j] = k;
            const double diff = (double)kv[k] * (double)d - (double)in[j];
            err += diff * diff;
        }
        if (best_err < 0.0 || err < best_err) {
            best_err = err;
            best_d16 = d16;
            memcpy(best_idx, idx, blk_sz);
        }
    }
    blk[0] = (uint8_t)(best_d16 & 0xFFu);
    blk[1] = (uint8_t)(best_d16 >> 8);
    for (uint32_t j = 0; j < half_blk; j++) {
        blk[2u + j] = (uint8_t)((best_idx[2u * j] & 0x0Fu) | (uint8_t)(best_idx[2u * j + 1u] << 4));
    }
}

static inline void ds4_engram4_pack_row_v2(const float *src_f32, uint32_t head_dim, uint8_t *dst144) {
    const uint32_t nblk = head_dim / 32u;
    for (uint32_t b = 0; b < nblk; b++) {
        ds4_engram4_pack_blk(src_f32 + b * 32u, 32u, dst144 + b * 18u);
    }
}

/* f32 → DSE4 v3 (IQ4_NL blk=128 + FP16 scale, 66 B/128 元素) */
static inline void ds4_engram4_pack_row_v3(const float *src_f32, uint32_t head_dim, uint8_t *dst) {
    const uint32_t nblk = head_dim / 128u;
    for (uint32_t b = 0; b < nblk; b++) {
        ds4_engram4_pack_blk(src_f32 + b * 128u, 128u, dst + b * 66u);
    }
}

static inline void ds4_engram4_deq_blk_f32(const uint8_t *blk, uint32_t blk_sz, float *o) {
    const int8_t *kv = ds4_iq4nl_kvalues_table();
    const uint32_t half_blk = blk_sz >> 1;
    const uint16_t d16 = (uint16_t)blk[0] | ((uint16_t)blk[1] << 8);
    if (!ds4_engram4_f16_pos_finite(d16)) {
        memset(o, 0, (size_t)blk_sz * sizeof(float));
        return;
    }
    const float d = ds4_f16_to_f32(d16);
    for (uint32_t j = 0; j < half_blk; j++) {
        const uint8_t v = blk[2u + j];
        o[2u * j]      = (float)kv[v & 0x0Fu] * d;
        o[2u * j + 1u] = (float)kv[v >> 4]    * d;
    }
}

/* DSE4 v2 → f32 直接反量化(供单测与参考对拍) */
static inline void ds4_engram4_deq_row_v2_f32(const uint8_t *src144, uint32_t head_dim, float *dst_f32) {
    const uint32_t nblk = head_dim / 32u;
    for (uint32_t b = 0; b < nblk; b++) {
        ds4_engram4_deq_blk_f32(src144 + b * 18u, 32u, dst_f32 + b * 32u);
    }
}

/* DSE4 v3 (IQ4_NL blk=128) → f32 直接反量化 */
static inline void ds4_engram4_deq_row_v3_f32(const uint8_t *src, uint32_t head_dim, float *dst_f32) {
    const uint32_t nblk = head_dim / 128u;
    for (uint32_t b = 0; b < nblk; b++) {
        ds4_engram4_deq_blk_f32(src + b * 66u, 128u, dst_f32 + b * 128u);
    }
}

/* DSE4 v2 (144 B/行) → 原生 E4M3FN(256 B) + UE8M0(8 B) 查表展开, 下游 GPU 核零改动 */
static inline void ds4_engram4_unpack_row_v2(const uint8_t *src144, uint32_t head_dim, uint8_t *dst_raw) {
    const int8_t *kv = ds4_iq4nl_kvalues_table();
    const uint32_t nblk = head_dim / 32u;
    uint8_t *w_out = dst_raw;
    uint8_t *s_out = dst_raw + head_dim;
    for (uint32_t b = 0; b < nblk; b++) {
        const uint8_t *blk = src144 + b * 18u;
        const uint16_t d16 = (uint16_t)blk[0] | ((uint16_t)blk[1] << 8);
        uint8_t *wo = w_out + b * 32u;
        /* -ffast-math 下 isfinite(float) 会被优化掉, 必须检查原始 FP16 位型 */
        if (!ds4_engram4_f16_pos_finite(d16)) {
            memset(wo, 0, 32u);
            s_out[b] = 127u;
            continue;
        }
        const float d = ds4_f16_to_f32(d16);
        int e = (int)ceilf(log2f((127.0f * d) / 448.0f));
        if (e < -126) e = -126;
        if (e > 127) e = 127;
        float inv_sc = ldexpf(1.0f, -e);
        while (127.0f * d * inv_sc > 448.0f && e < 127) {
            e++;
            inv_sc *= 0.5f;
        }
        uint8_t lut[16];
        const float d_scaled = d * inv_sc;
        for (int k = 0; k < 16; k++) {
            lut[k] = ds4_e4m3fn_f32_to_byte((float)kv[k] * d_scaled);
        }
        for (uint32_t j = 0; j < 16u; j++) {
            const uint8_t v = blk[2u + j];
            wo[2u * j]      = lut[v & 0x0Fu];
            wo[2u * j + 1u] = lut[v >> 4];
        }
        s_out[b] = (uint8_t)(e + 127);
    }
}

static inline void ds4_engram4_unpack_row_ver(const uint8_t *src, uint32_t head_dim, uint32_t version, uint8_t *dst_raw) {
    if (version == DS4_ENGRAM4_VER_IQ4NL) ds4_engram4_unpack_row_v2(src, head_dim, dst_raw);
    else ds4_engram4_unpack_row(src, head_dim, dst_raw);
}

#endif
