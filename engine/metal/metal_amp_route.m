/* metal_amp_route.m — Routed low-rank amplifier forward (Metal) for Q4RS v2/v3 & routed amp sidecars. */
#import "metal_v41.h"
#include "metal_qwen4_args.h"

int ds4_gpu_v41_amp_route_apply_tensor(ds4_gpu_tensor *y, const ds4_gpu_tensor *x, const ds4_gpu_tensor *A, const ds4_gpu_tensor *B,
                                       const ds4_gpu_tensor *S, const ds4_gpu_tensor *sel, const ds4_gpu_tensor *rw, ds4_gpu_tensor *T,
                                       uint32_t n_tok, uint32_t D, uint32_t K, uint32_t NU, uint32_t NE) {
    if (!y || !x || !A || !B || !S || !sel || !rw || !T || !n_tok || !D || !K || !NU || !NE) return 0;
    if (ds4_gpu_tensor_bytes(T) < (uint64_t)n_tok * K * 4u || ds4_gpu_tensor_bytes(S) < (uint64_t)NE * K * 4u ||
        ds4_gpu_tensor_bytes(y) < (uint64_t)n_tok * D * 4u || ds4_gpu_tensor_bytes(x) < (uint64_t)n_tok * D * 4u) return 0;
    if (n_tok <= DS4_V41_GEMV_MAX_TOK) {
        v41_n_args a = { D, K, n_tok * K, 0, 0, 0, 0, 0 };
        v41_bind bt[] = { V41_A(a), V41_T(T), V41_T(x), V41_T(B) };
        if (!v41_launch_1d("kernel_v41_lowrank_t", bt, 4, (uint64_t)n_tok * K * 32u)) return 0;
    } else {
        if (!v41_sgemm(x, D, 0, B, D, 1, T, K, n_tok, K, D, 1.0f, 0.0f, "v41 ampr T=xB")) return 0;
    }
    q4_k_args sa = {0}; sa.u0 = n_tok; sa.u1 = K; sa.u2 = NU; sa.u3 = NE;
    v41_bind bs[] = { V41_A(sa), V41_T(T), V41_T(S), V41_T(sel), V41_T(rw) };
    if (!v41_launch_1d("kernel_q4_amp_route_scale", bs, 5, (uint64_t)n_tok * K)) return 0;
    if (n_tok <= DS4_V41_GEMV_MAX_TOK) {
        v41_n_args a = { D, K, n_tok * K, 0, 0, 0, 0, 0 };
        v41_bind by[] = { V41_A(a), V41_T(y), V41_T(T), V41_T(A) };
        return v41_launch("kernel_v41_lowrank_y", by, 4, MTLSizeMake((D + 255u) / 256u, n_tok, 1), MTLSizeMake(256, 1, 1));
    }
    return v41_sgemm(T, K, 0, A, D, 0, y, D, n_tok, D, K, 1.0f, 1.0f, "v41 ampr y+=TA");
}

int ds4_gpu_bwd_amp_route_tensor(ds4_gpu_tensor *gA, ds4_gpu_tensor *gB, ds4_gpu_tensor *gS, ds4_gpu_tensor *gx, const ds4_gpu_tensor *gy,
                                 const ds4_gpu_tensor *x, const ds4_gpu_tensor *A, const ds4_gpu_tensor *B, const ds4_gpu_tensor *S,
                                 const ds4_gpu_tensor *sel, const ds4_gpu_tensor *rw, ds4_gpu_tensor *T, ds4_gpu_tensor *gT,
                                 uint32_t n_tok, uint32_t D, uint32_t K, uint32_t NU, uint32_t NE) {
    (void)gA; (void)gB; (void)gS; (void)gx; (void)gy; (void)x; (void)A; (void)B; (void)S; (void)sel; (void)rw; (void)T; (void)gT;
    (void)n_tok; (void)D; (void)K; (void)NU; (void)NE;
    fprintf(stderr, "ds4: ★带路由的放大器反向在 Metal 上还没实现★\n");
    return 0;
}
