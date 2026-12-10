/* metal_qwen4_args.h — Parameter structs mirrored between Metal Qwen4 launchers and shaders. */
#ifndef DS4_METAL_QWEN4_ARGS_H
#define DS4_METAL_QWEN4_ARGS_H
#include <stdint.h>

typedef struct {
    uint64_t off0, off1, off2;
    uint32_t u0, u1, u2, u3, u4, u5, u6, u7;
    float    f0, f1, f2, f3;
} q4_k_args;

typedef struct {
    uint64_t qn_off, kn_off;
    uint32_t n_tok, pos0, n_head, n_kv, head_dim, n_rot;
    uint32_t idx_heads, idx_dim, ratio, ng_budget, ng_max, n_seg;
    uint32_t g_first, tail_start, pos1, has_pos_dev, has_save, accept;
    float    rope_theta, eps;
    uint32_t has_mrope, mrope_len;
    int32_t  rope_delta;
    uint32_t mrope_pad;
} q4_qsa_args;

typedef struct {
    uint64_t blob_off;
    uint32_t IN, MID, OUT, K, n_tok, n_act, has_gov, mode, max_nc, pad0;
} q4_vq4_args;

#endif /* DS4_METAL_QWEN4_ARGS_H */
