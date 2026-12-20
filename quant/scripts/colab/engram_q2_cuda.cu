#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

__constant__ float c_e4_lut[256];
__constant__ float c_e8_lut[256];
__constant__ float c_iq4[16] = {
    -127.0f, -104.0f, -83.0f, -65.0f, -49.0f, -35.0f, -22.0f, -10.0f,
       1.0f,   13.0f,  25.0f,  38.0f,  53.0f,  69.0f,  89.0f, 113.0f
};
__constant__ float c_mids[15] = {
    -115.5f, -93.5f, -74.0f, -57.0f, -42.0f, -28.5f, -16.0f,
      -4.5f,   7.0f,  19.0f,  31.5f,  45.5f,  61.0f,  79.0f, 101.0f
};
__constant__ float c_mults[4] = { 0.70f, 0.85f, 1.00f, 1.15f };

__device__ __forceinline__ int f16_pos_finite(uint16_t d16) {
    return (d16 & 0x8000u) == 0u && (d16 & 0x7FFFu) != 0u && (d16 & 0x7C00u) != 0x7C00u;
}

__device__ __forceinline__ uint8_t nearest_iq4(float v) {
    int lo = 0, hi = 15;
    #pragma unroll
    for (int step = 0; step < 4; step++) {
        int mid = (lo + hi) >> 1;
        if (v >= c_mids[mid]) lo = mid + 1;
        else hi = mid;
    }
    return (uint8_t)lo;
}

__global__ void quantize_iq4nl_blocks(
    const uint8_t * __restrict__ w_in,
    const uint8_t * __restrict__ s_in,
    uint8_t * __restrict__ out,
    uint32_t n_blocks
) {
    const uint32_t blk_id = (uint32_t)(blockIdx.x * blockDim.x + threadIdx.x);
    if (blk_id >= n_blocks) return;

    const float sc_raw = c_e8_lut[s_in[blk_id]];
    const uint8_t *wr = w_in + (size_t)blk_id * 32u;
    float in[32];
    float amax = 0.0f;
    #pragma unroll
    for (int j = 0; j < 32; j++) {
        const float val = c_e4_lut[wr[j]] * sc_raw;
        in[j] = val;
        const float av = fabsf(val);
        if (av > amax) amax = av;
    }

    uint8_t *dst = out + (size_t)blk_id * 18u;
    if (!(amax > 0.0f)) {
        #pragma unroll
        for (int i = 0; i < 18; i++) dst[i] = 0u;
        return;
    }

    const float s0 = amax / 127.0f;
    uint16_t best_d16 = 0x0001u;
    uint8_t best_idx[32];
    double best_err = -1.0;

    for (int m = 0; m < 4; m++) {
        uint16_t d16 = __half_as_ushort(__float2half_rn(s0 * c_mults[m]));
        if (!f16_pos_finite(d16)) d16 = 0x0001u;
        float d = __half2float(__ushort_as_half(d16));
        uint8_t idx[32];

        for (int it = 0; it < 2; it++) {
            const float inv_d = 1.0f / d;
            double num = 0.0, den = 0.0;
            #pragma unroll
            for (int j = 0; j < 32; j++) {
                const uint8_t k = nearest_iq4(in[j] * inv_d);
                idx[j] = k;
                const double q = (double)c_iq4[k];
                num += (double)in[j] * q;
                den += q * q;
            }
            if (num > 0.0 && den > 0.0) {
                const uint16_t cand = __half_as_ushort(__float2half_rn((float)(num / den)));
                if (f16_pos_finite(cand)) {
                    d16 = cand;
                    d = __half2float(__ushort_as_half(d16));
                }
            }
        }

        const float inv_d = 1.0f / d;
        double err = 0.0;
        #pragma unroll
        for (int j = 0; j < 32; j++) {
            const uint8_t k = nearest_iq4(in[j] * inv_d);
            idx[j] = k;
            const double diff = (double)c_iq4[k] * (double)d - (double)in[j];
            err += diff * diff;
        }
        if (best_err < 0.0 || err < best_err) {
            best_err = err;
            best_d16 = d16;
            #pragma unroll
            for (int j = 0; j < 32; j++) best_idx[j] = idx[j];
        }
    }

    dst[0] = (uint8_t)(best_d16 & 0xFFu);
    dst[1] = (uint8_t)(best_d16 >> 8);
    #pragma unroll
    for (int j = 0; j < 16; j++) {
        dst[2 + j] = (uint8_t)((best_idx[2 * j] & 0x0Fu) | (uint8_t)(best_idx[2 * j + 1] << 4));
    }
}

static int g_inited = 0;
static uint8_t *g_d_w = NULL;
static uint8_t *g_d_s = NULL;
static uint8_t *g_d_o = NULL;
static uint32_t g_cap_rows = 0;

static void init_luts(void) {
    if (g_inited) return;
    float e4[256], e8[256];
    for (int x = 0; x < 256; x++) {
        const int a = x & 0x7f;
        const float s = (x & 0x80) ? -1.0f : 1.0f;
        if (a == 0 || a == 0x7f) e4[x] = 0.0f;
        else {
            const int exp = (x >> 3) & 0xf, man = x & 7;
            const float val = (exp == 0) ? ldexpf((float)man, -9)
                                         : ldexpf(1.0f + (float)man / 8.0f, exp - 7);
            e4[x] = s * val;
        }
        if (x == 0) e8[x] = ldexpf(1.0f, -127);
        else if (x == 255) e8[x] = 0.0f;
        else e8[x] = ldexpf(1.0f, x - 127);
    }
    cudaMemcpyToSymbol(c_e4_lut, e4, sizeof(e4));
    cudaMemcpyToSymbol(c_e8_lut, e8, sizeof(e8));
    g_inited = 1;
}

extern "C" int quantize_engram_v2_cuda(
    const uint8_t *h_w,
    const uint8_t *h_s,
    uint8_t *h_out,
    uint32_t n_rows
) {
    if (n_rows == 0) return 0;
    init_luts();
    if (n_rows > g_cap_rows) {
        if (g_d_w) cudaFree(g_d_w);
        if (g_d_s) cudaFree(g_d_s);
        if (g_d_o) cudaFree(g_d_o);
        g_d_w = g_d_s = g_d_o = NULL;
        if (cudaMalloc(&g_d_w, (size_t)n_rows * 256u) != cudaSuccess ||
            cudaMalloc(&g_d_s, (size_t)n_rows * 8u)   != cudaSuccess ||
            cudaMalloc(&g_d_o, (size_t)n_rows * 144u) != cudaSuccess) {
            return -1;
        }
        g_cap_rows = n_rows;
    }
    if (cudaMemcpy(g_d_w, h_w, (size_t)n_rows * 256u, cudaMemcpyHostToDevice) != cudaSuccess) return -2;
    if (cudaMemcpy(g_d_s, h_s, (size_t)n_rows * 8u, cudaMemcpyHostToDevice) != cudaSuccess) return -3;
    const uint32_t n_blocks = n_rows * 8u;
    const uint32_t threads = 256u;
    const uint32_t grid = (n_blocks + threads - 1u) / threads;
    quantize_iq4nl_blocks<<<grid, threads>>>(g_d_w, g_d_s, g_d_o, n_blocks);
    if (cudaGetLastError() != cudaSuccess) return -4;
    if (cudaMemcpy(h_out, g_d_o, (size_t)n_rows * 144u, cudaMemcpyDeviceToHost) != cudaSuccess) return -5;
    return 0;
}
