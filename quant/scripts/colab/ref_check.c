#include <math.h>
#include <stdint.h>
#include <string.h>

#include "young_engram4.h"

int ref_pack_and_eval(
    const uint8_t *w_in,
    const uint8_t *s_in,
    const uint8_t *cuda_out,
    uint32_t n_rows,
    uint32_t head_dim,
    double *out_stats /* [0]=rel_f32_c, [1]=rel_f32_cuda, [2]=rel_e4_cuda, [3]=nan_cnt, [4]=exact_byte_matches */
) {
    const uint32_t nsc = head_dim / 32u;
    const uint32_t rb = ds4_engram4_row_bytes_ver(head_dim, DS4_ENGRAM4_VER_IQ4NL);
    float f32[1024], deq_c[1024], deq_cu[1024];
    uint8_t pk_c[256], raw_cu[512];
    double norm2 = 0.0, ec_f32 = 0.0, ecu_f32 = 0.0, ecu_e4 = 0.0;
    uint64_t nan_cnt = 0, exact_bytes = 0;

    for (uint32_t r = 0; r < n_rows; r++) {
        const uint8_t *wr = w_in + (size_t)r * head_dim;
        const uint8_t *sr = s_in + (size_t)r * nsc;
        for (uint32_t b = 0; b < nsc; b++) {
            const float sc = (sr[b] == 255u) ? 0.0f : ds4_e8m0_to_f32(sr[b]);
            for (uint32_t j = 0; j < 32u; j++) {
                const uint8_t wb = wr[b * 32u + j];
                f32[b * 32u + j] = ((wb & 0x7Fu) == 0x7Fu) ? 0.0f : (ds4_e4m3fn_to_f32(wb) * sc);
            }
        }
        const uint8_t *cu = cuda_out + (size_t)r * rb;
        ds4_engram4_pack_row_v2(f32, head_dim, pk_c);
        ds4_engram4_deq_row_v2_f32(pk_c, head_dim, deq_c);
        ds4_engram4_deq_row_v2_f32(cu, head_dim, deq_cu);
        ds4_engram4_unpack_row_ver(cu, head_dim, DS4_ENGRAM4_VER_IQ4NL, raw_cu);

        for (uint32_t i = 0; i < rb; i++) {
            if (pk_c[i] == cu[i]) exact_bytes++;
        }
        for (uint32_t b = 0; b < nsc; b++) {
            if (raw_cu[head_dim + b] == 255u) nan_cnt++;
            const float sc = ds4_e8m0_to_f32(raw_cu[head_dim + b]);
            for (uint32_t j = 0; j < 32u; j++) {
                const uint32_t idx = b * 32u + j;
                const uint8_t wb = raw_cu[idx];
                if ((wb & 0x7Fu) == 0x7Fu) nan_cnt++;
                const float g_e4 = ds4_e4m3fn_to_f32(wb) * sc;
                if (!isfinite(deq_cu[idx]) || !isfinite(g_e4)) nan_cnt++;
                const double x = (double)f32[idx];
                const double dc = (double)deq_c[idx] - x;
                const double du = (double)deq_cu[idx] - x;
                const double de = (double)g_e4 - x;
                norm2 += x * x;
                ec_f32 += dc * dc;
                ecu_f32 += du * du;
                ecu_e4 += de * de;
            }
        }
    }

    out_stats[0] = sqrt(ec_f32 / (norm2 > 0.0 ? norm2 : 1.0));
    out_stats[1] = sqrt(ecu_f32 / (norm2 > 0.0 ? norm2 : 1.0));
    out_stats[2] = sqrt(ecu_e4 / (norm2 > 0.0 ? norm2 : 1.0));
    out_stats[3] = (double)nan_cnt;
    out_stats[4] = (double)exact_bytes / (double)((size_t)n_rows * rb);
    return 0;
}
