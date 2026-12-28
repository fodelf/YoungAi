/* metal_v41_dense.m — V4.1 稠密线性层的 Metal 发射(2026-10-08): fp4x32 / q4_K / bf16 / f32 / fp8blk 的 GEMV(n ≤ 8)与预填 GEMM、
 * 分组块对角(wo_a)、嵌入取行、出口头列平方和、f32 GEMM(放大器)。契约 ds4_gpu_v41.h; 核在 metal/v41_dense.metal。
 * 与 CUDA 的差别只有发法: CUDA 预填把权重解成 bf16 再 cuBLAS, 这里的 wgemm 边解边乘(值同一张表, 累加序不同 ⇒ 门是 NLL 不是 cmp)。 */
#import "metal_v41.h"

/* 一个 [rows][cols] 矩阵在盘上占多少字节(fp8blk 另有缩放平面, 由调用方加) */
static uint64_t v41_wbytes(uint32_t wtype, uint64_t rows, uint64_t cols) {
    switch (wtype) {
        case V41_WT_FP4X32: return rows * (cols / 32u) * 17u;
        case V41_WT_Q4K:    return rows * (cols / 256u) * 144u;
        case V41_WT_BF16:   return rows * cols * 2u;
        case V41_WT_F32:    return rows * cols * 4u;
        default:            return rows * cols;   /* fp8 e4m3 平面 */
    }
}
static int v41_wtype_ok(uint32_t wtype, uint64_t cols, const char *what) {
    const uint64_t need = wtype == V41_WT_Q4K ? 256u : (wtype == V41_WT_FP4X32 || wtype == V41_WT_FP8BLK ? 32u : 8u);
    if (cols % need) { fprintf(stderr, "ds4: [v41-metal] %s: 列数 %llu 不是 %llu 的倍数\n", what, (unsigned long long)cols, (unsigned long long)need); return 0; }
    return 1;
}

int v41_gemv(const void *model_map, uint64_t model_size, uint32_t wtype, uint64_t off, uint64_t in_dim, uint64_t out_dim,
             const ds4_gpu_tensor *x, uint32_t x_stride, ds4_gpu_tensor *out, uint32_t out_stride, uint32_t n_tok,
             uint32_t n_groups, uint64_t w_gstride, uint32_t x_gstride, uint32_t out_gstride, int round_out, const ds4_gpu_tensor *skip, const char *what) {
    if (!x || !out || n_tok == 0 || n_tok > DS4_V41_GEMV_MAX_TOK || n_groups == 0 || !v41_wtype_ok(wtype, in_dim, what)) return 0;
    const uint64_t wg = v41_wbytes(wtype, out_dim, in_dim);
    uint64_t total = wtype == V41_WT_FP8BLK ? wg * n_groups + (uint64_t)n_groups * ((out_dim + 31u) / 32u) * ((in_dim + 31u) / 32u) : wg * n_groups;
    if (n_groups > 1u && wtype != V41_WT_FP8BLK) total = w_gstride * (n_groups - 1u) + wg;
    uint64_t inner = 0;
    id<MTLBuffer> wb = v41_model_buf(model_map, model_size, off, total, &inner, what);
    if (!wb) return 0;
    uint32_t ksplit = 1;
    while (ksplit < 8u && out_dim * ksplit * n_groups < 8192u) ksplit <<= 1;
    const uint32_t nchunk = (uint32_t)((in_dim + 255u) / 256u);
    while (ksplit > 1u && ksplit > nchunk) ksplit >>= 1;
    v41_gemv_args a;
    memset(&a, 0, sizeof a);
    a.w_off = inner; a.w_gstride = wtype == V41_WT_FP8BLK ? in_dim * out_dim : w_gstride;
    a.sbc = (uint32_t)((in_dim + 31u) / 32u);
    a.sc_off = wtype == V41_WT_FP8BLK ? inner + in_dim * out_dim * n_groups : inner;
    a.sc_gstride = wtype == V41_WT_FP8BLK ? (uint64_t)((out_dim + 31u) / 32u) * a.sbc : 0;
    a.in_dim = (uint32_t)in_dim; a.out_dim = (uint32_t)out_dim; a.x_stride = x_stride; a.out_stride = out_stride; a.ksplit = ksplit;
    a.x_gstride = x_gstride; a.out_gstride = out_gstride; a.n_tok = n_tok; a.round_out = round_out ? 1u : 0u; a.wtype = wtype; a.has_skip = skip ? 1u : 0u;
    /* q4_K、n_tok == 1: llama.cpp kernel_mul_mv_q4_K_f32 移植核(f32 激活, 只差加法次序; M5 解码 33.7 → 38 tok/s 的一半来自这里) */
    if (wtype == V41_WT_Q4K && n_tok == 1u && (out_dim % 4u) == 0u && (in_dim % 256u) == 0u) {
        v41_bind bq[] = { V41_A(a), V41_B(wb, 0), V41_T(x), V41_T(out), V41_T(skip) };
        return v41_launch("kernel_v41_gemv_q4k_ll", bq, 5, MTLSizeMake((NSUInteger)(out_dim / 4u), n_groups, 1), MTLSizeMake(64, 1, 1));
    }
    /* q4_K、2 ≤ n_tok ≤ 8(投机验证批): 8 行同块广播 x + 权重整解一次的核(f32 激活) */
    if (wtype == V41_WT_Q4K && n_tok >= 2u && (out_dim % 8u) == 0u && (in_dim % 256u) == 0u && (x_stride % 4u) == 0u &&
        (x_gstride % 4u) == 0u && (ds4_gpu_tensor_offset(x) % 16u) == 0u) {
        char qn[40]; snprintf(qn, sizeof qn, "kernel_v41_gemv_q4k_w%u", n_tok);
        v41_bind bq[] = { V41_A(a), V41_B(wb, 0), V41_T(x), V41_T(out), V41_T(skip) };
        return v41_launch(qn, bq, 5, MTLSizeMake((NSUInteger)(out_dim / 8u), n_groups, 1), MTLSizeMake(128, 1, 1));
    }
    char name[48]; snprintf(name, sizeof name, "kernel_v41_gemv_nt%u", n_tok);
    const uint32_t rpb = 8u / ksplit;
    v41_bind b[] = { V41_A(a), V41_B(wb, 0), V41_T(x), V41_T(out), V41_T(skip), V41_B(wb, 0) };
    return v41_launch(name, b, 6, MTLSizeMake((NSUInteger)((out_dim + rpb - 1u) / rpb), n_groups, 1), MTLSizeMake(256, 1, 1));
}

/* fp8blk 矩阵的缩放平面里, E8M0 指数的范围能否让所有 e4m3×2^s 在 half 里精确(|v| ≤ 448·2^smax < 65504 且最小非零 ≥ 2^-21)。按权重偏移缓存。 */
static int v41_fp8_half_safe(const uint8_t *scales, uint64_t n) {
    static struct { const uint8_t *p; int ok; } cache[64]; static int nc = 0;
    for (int i = 0; i < nc; i++) if (cache[i].p == scales) return cache[i].ok;
    int mn = 255, mx = 0;
    for (uint64_t i = 0; i < n; i++) { const int e = scales[i]; if (e < mn) mn = e; if (e > mx) mx = e; }
    const int smin = mn - 127, smax = mx - 127;
    const int ok = mx != 255 && smax <= 7 && smin >= -12;
    if (nc < 64) { cache[nc].p = scales; cache[nc].ok = ok; nc++; }
    fprintf(stderr, "ds4: [v41-metal] fp8 缩放指数范围 [%d, %d] → half 预填 %s\n", smin, smax, ok ? "启用" : "不用");
    return ok;
}

/* 推理路预填快核的分发(调用方已判 half 开关、wnn == 0、x 16 B 对齐)。返回 1/0 = 发了(成败), -1 = 没有合形状的快核。
 * 次序按 M5 实测: TensorOps(Metal 4 才有)> simdgroup half 瓦片 > 窄输出核。 */
static int v41_wgemm_half(const v41_wgemm_args *a, const void *model_map, uint64_t off, uint64_t wg, id<MTLBuffer> wb, uint64_t inner,
                          const ds4_gpu_tensor *x, ds4_gpu_tensor *out, uint32_t n_groups, uint32_t x_gstride, uint32_t lda, uint32_t ldc,
                          int beta, int round_out) {
    const uint32_t wtype = a->wtype, M = a->M, N = a->N, K = a->K;
    const MTLSize grid_mm = MTLSizeMake((M + 31u) / 32u, (N + 63u) / 64u, n_groups), tg_mm = MTLSizeMake(128, 1, 1);
    v41_bind bm[] = { V41_A(*a), V41_B(wb, 0), V41_T(x), V41_T(out) };
    /* q4_K / bf16 走 Metal 4 TensorOps(matmul2d): 单组、紧排、无 beta、维度对齐时; 不对齐的 token 数 = 对齐前缀走 TensorOps, 余下 < 32 行走 half 瓦片 */
    const int is_bf = wtype == V41_WT_BF16;
    if ((wtype == V41_WT_Q4K || is_bf) && n_groups == 1u && lda == K && ldc == N && !beta && ds4_gpu_mpp_available() &&
        (K % 32u) == 0u && (N % 64u) == 0u && M >= 32u) {
        const uint32_t Mal = M & ~31u, Mtail = M - Mal;
        const uint32_t tile = (Mal % 128u) == 0u ? 128u : ((Mal % 64u) == 0u ? 64u : 32u);
        const char *fn = is_bf ? (tile == 128u ? "kernel_v41_mm_bf16_mpp_n128" : (tile == 64u ? "kernel_v41_mm_bf16_mpp_n64" : "kernel_v41_mm_bf16_mpp"))
                               : (tile == 128u ? "kernel_v41_mm_q4K_mpp_n128" : (tile == 64u ? "kernel_v41_mm_q4K_mpp_n64" : "kernel_v41_mm_q4K_mpp"));
        id<MTLComputePipelineState> pl = ds4_gpu_get_mul_mm_pipeline(fn, false, false);
        if (pl) {
            ds4_gpu_mul_mm_args ma = ds4_gpu_make_mm_args(K, N, Mal, is_bf ? (uint64_t)K * 2u : (uint64_t)(K / 256u) * 144u);
            int owned = 0;
            id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
            id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
            [enc setComputePipelineState:pl];
            [enc setBytes:&ma length:sizeof(ma) atIndex:0];
            [enc setBuffer:wb offset:(NSUInteger)inner atIndex:1];
            [enc setBuffer:ds4_gpu_tensor_buffer(x) offset:ds4_gpu_tensor_offset(x) atIndex:2];
            [enc setBuffer:ds4_gpu_tensor_buffer(out) offset:ds4_gpu_tensor_offset(out) atIndex:3];
            [enc setThreadgroupMemoryLength:64u * 32u * sizeof(uint16_t) atIndex:0];
            [enc dispatchThreadgroups:MTLSizeMake(Mal / tile, N / 64u, 1) threadsPerThreadgroup:tg_mm];
            ds4_gpu_end_compute_encoder(cb, enc);
            if (!ds4_gpu_submit_command_buffer_async(cb, owned)) return 0;
            if (round_out && !ds4_gpu_v41_round_bf16_tensor(out, (uint64_t)Mal * N)) return 0;
            if (!Mtail) return 1;
            v41_wgemm_args at = *a; at.M = Mtail;
            v41_bind bt[] = { V41_A(at), V41_B(wb, 0), V41_TO(x, (uint64_t)Mal * lda * 4u), V41_TO(out, (uint64_t)Mal * ldc * 4u) };
            return v41_launch(is_bf ? "kernel_v41_wgemm_bf16_mm" : "kernel_v41_wgemm_q4k_mm", bt, 4,
                              MTLSizeMake((Mtail + 31u) / 32u, (N + 63u) / 64u, 1), tg_mm);
        }
    }
    const int k4 = (lda % 4u) == 0u && (x_gstride % 4u) == 0u;
    if (wtype == V41_WT_Q4K && (K % 256u) == 0u && k4) return v41_launch("kernel_v41_wgemm_q4k_mm", bm, 4, grid_mm, tg_mm);
    if (wtype == V41_WT_FP8BLK && (K % 32u) == 0u && k4) {   /* 缩放后值在 half 里精确才用 half 权重瓦片, 否则仅 Apple9+/macOS 14+ 用 bf16 瓦片 */
        const uint64_t sbc = (K + 31u) / 32u, sbr = (N + 31u) / 32u;
        const int half_ok = v41_fp8_half_safe((const uint8_t *)model_map + off + wg * n_groups, (uint64_t)n_groups * sbr * sbc);
        if (half_ok) return v41_launch("kernel_v41_wgemm_w8_mm", bm, 4, grid_mm, tg_mm);
        if (g_metal_has_bfloat_mm) return v41_launch("kernel_v41_wgemm_w8_mmbf", bm, 4, grid_mm, tg_mm);
        return -1;
    }
    if (is_bf && N > 64u && (K % 32u) == 0u && k4 && (inner % 2u) == 0u) return v41_launch("kernel_v41_wgemm_bf16_mm", bm, 4, grid_mm, tg_mm);
    /* 窄输出(N ≤ 64)f32/bf16: 原瓦片核 64×64 网格只开几十个 threadgroup */
    if ((wtype == V41_WT_F32 || is_bf) && n_groups == 1u && N <= 64u && (K % 4u) == 0u && (lda % 4u) == 0u && (inner % 8u) == 0u)
        return v41_launch("kernel_v41_wgemm_skinny", bm, 4, MTLSizeMake((M + 7u) / 8u, (N + 7u) / 8u, 1), MTLSizeMake(256, 1, 1));
    return -1;
}

int v41_wgemm(const void *model_map, uint64_t model_size, uint32_t wtype, uint64_t off, uint32_t wnn, uint32_t M, uint32_t N, uint32_t K,
              const ds4_gpu_tensor *x, uint32_t lda, ds4_gpu_tensor *out, uint32_t ldc, uint32_t n_groups, uint64_t w_gstride,
              uint32_t x_gstride, uint32_t out_gstride, int beta, int round_out, const char *what) {
    if (!x || !out || M == 0 || N == 0 || K == 0 || n_groups == 0) return 0;
    const uint32_t wrows = wnn ? K : N, wcols = wnn ? N : K;
    if (!v41_wtype_ok(wtype, wcols, what)) return 0;
    const uint64_t wg = v41_wbytes(wtype, wrows, wcols);
    const uint64_t sbc = (wcols + 31u) / 32u, sbr = (wrows + 31u) / 32u;
    uint64_t total = wtype == V41_WT_FP8BLK ? wg * n_groups + (uint64_t)n_groups * sbr * sbc : (n_groups > 1u ? w_gstride * (n_groups - 1u) + wg : wg);
    uint64_t inner = 0;
    id<MTLBuffer> wb = v41_model_buf(model_map, model_size, off, total, &inner, what);
    if (!wb) return 0;
    v41_wgemm_args a;
    memset(&a, 0, sizeof a);
    a.w_off = inner; a.w_gstride = wtype == V41_WT_FP8BLK ? wg : w_gstride;
    a.sc_off = wtype == V41_WT_FP8BLK ? inner + wg * n_groups : inner; a.sc_gstride = wtype == V41_WT_FP8BLK ? sbr * sbc : 0;
    a.M = M; a.N = N; a.K = K; a.lda = lda; a.ldc = ldc; a.x_gstride = x_gstride; a.out_gstride = out_gstride;
    a.wtype = wtype; a.wnn = wnn; a.wcols = wcols; a.sbc = (uint32_t)sbc; a.beta = beta ? 1u : 0u; a.round_out = round_out ? 1u : 0u;
    /* ★推理路的预填快核(metal/v41_prefill_mm.metal)★: 权重解成 half、激活在 threadgroup 里舍成 half(llama.cpp kernel_mul_mm 同法),
     * 相对误差 ~1e-3, 门是 NLL。训练原语(反传重算、--metal-v41 的精确界)要 f32 精确, 所以只有推理调用方开着
     * ds4_gpu_v41_set_half_prefill(1) 时才走; 关着、或形状不合(返回 -1), 落到下面原来的 f32 kernel_v41_wgemm。 */
    if (g_v41_half_prefill && !wnn && (ds4_gpu_tensor_offset(x) % 16u) == 0u) {
        const int r = v41_wgemm_half(&a, model_map, off, wg, wb, inner, x, out, n_groups, x_gstride, lda, ldc, beta, round_out);
        if (r >= 0) return r;
    }
    v41_bind b[] = { V41_A(a), V41_B(wb, 0), V41_T(x), V41_T(out), V41_B(wb, 0) };
    return v41_launch("kernel_v41_wgemm", b, 5, MTLSizeMake((N + 63u) / 64u, (M + 63u) / 64u, n_groups), MTLSizeMake(128, 1, 1));
}

int v41_sgemm(const ds4_gpu_tensor *A, uint32_t lda, int transA, const ds4_gpu_tensor *B, uint32_t ldb, int transB, ds4_gpu_tensor *C, uint32_t ldc,
              uint32_t M, uint32_t N, uint32_t K, float alpha, float beta, const char *what) {
    (void)what;
    if (!A || !B || !C || M == 0 || N == 0 || K == 0) return 0;
    v41_sgemm_args a;
    memset(&a, 0, sizeof a);
    a.M = M; a.N = N; a.K = K; a.lda = lda; a.ldb = ldb; a.ldc = ldc; a.transA = transA ? 1u : 0u; a.transB = transB ? 1u : 0u; a.alpha = alpha; a.beta = beta;
    v41_bind b[] = { V41_A(a), V41_T(A), V41_T(B), V41_T(C) };
    return v41_launch("kernel_v41_sgemm", b, 4, MTLSizeMake((N + 63u) / 64u, (M + 63u) / 64u, 1), MTLSizeMake(128, 1, 1));
}
/* 设备 f32 权重的 GEMV(权重不在模型映射里, 直接绑张量) */
int v41_f32_gemv_dev(const ds4_gpu_tensor *W, uint64_t in_dim, uint64_t out_dim, const ds4_gpu_tensor *x, ds4_gpu_tensor *out, uint32_t n_tok, const char *what) {
    (void)what;
    if (!W || !x || !out || n_tok == 0 || n_tok > DS4_V41_GEMV_MAX_TOK || (in_dim % 8u)) return 0;
    uint32_t ksplit = 1;
    while (ksplit < 8u && out_dim * ksplit < 8192u) ksplit <<= 1;
    const uint32_t nchunk = (uint32_t)((in_dim + 255u) / 256u);
    while (ksplit > 1u && ksplit > nchunk) ksplit >>= 1;
    v41_gemv_args a;
    memset(&a, 0, sizeof a);
    a.in_dim = (uint32_t)in_dim; a.out_dim = (uint32_t)out_dim; a.x_stride = (uint32_t)in_dim; a.out_stride = (uint32_t)out_dim; a.ksplit = ksplit; a.n_tok = n_tok; a.wtype = V41_WT_F32;
    char name[48]; snprintf(name, sizeof name, "kernel_v41_gemv_nt%u", n_tok);
    const uint32_t rpb = 8u / ksplit;
    v41_bind b[] = { V41_A(a), V41_T(W), V41_T(x), V41_T(out), V41_T(NULL), V41_T(W) };
    return v41_launch(name, b, 6, MTLSizeMake((NSUInteger)((out_dim + rpb - 1u) / rpb), 1, 1), MTLSizeMake(256, 1, 1));
}

/* ---- 契约入口: 按类型分发到 GEMV(n ≤ 8)/GEMM ---- */
static int v41_matmul(uint32_t wtype, ds4_gpu_tensor *out, const void *model_map, uint64_t model_size, uint64_t off, uint64_t in_dim, uint64_t out_dim,
                      const ds4_gpu_tensor *x, uint32_t n_tok, int round_out, const char *what) {
    if (!out || !x || n_tok == 0) return 0;
    if (ds4_gpu_tensor_bytes(x) < (uint64_t)n_tok * in_dim * 4 || ds4_gpu_tensor_bytes(out) < (uint64_t)n_tok * out_dim * 4) return 0;
    if (n_tok <= DS4_V41_GEMV_MAX_TOK)
        return v41_gemv(model_map, model_size, wtype, off, in_dim, out_dim, x, (uint32_t)in_dim, out, (uint32_t)out_dim, n_tok, 1u, 0, 0, 0, round_out, NULL, what);
    return v41_wgemm(model_map, model_size, wtype, off, 0u, n_tok, (uint32_t)out_dim, (uint32_t)in_dim, x, (uint32_t)in_dim, out, (uint32_t)out_dim, 1u, 0, 0, 0, 0, round_out, what);
}
static int v41_grouped(uint32_t wtype, ds4_gpu_tensor *low, const void *model_map, uint64_t model_size, uint64_t off, uint32_t n_groups, uint64_t group_dim,
                       uint64_t rank, const ds4_gpu_tensor *heads, uint32_t n_tok, int round_out, const char *what) {
    if (!low || !heads || n_tok == 0 || n_groups == 0) return 0;
    const uint64_t in_all = (uint64_t)n_groups * group_dim, out_all = (uint64_t)n_groups * rank;
    if (ds4_gpu_tensor_bytes(heads) < (uint64_t)n_tok * in_all * 4 || ds4_gpu_tensor_bytes(low) < (uint64_t)n_tok * out_all * 4) return 0;
    const uint64_t wg = v41_wbytes(wtype, rank, group_dim);
    if (n_tok <= DS4_V41_GEMV_MAX_TOK)
        return v41_gemv(model_map, model_size, wtype, off, group_dim, rank, heads, (uint32_t)in_all, low, (uint32_t)out_all, n_tok, n_groups, wg,
                        (uint32_t)group_dim, (uint32_t)rank, round_out, NULL, what);
    return v41_wgemm(model_map, model_size, wtype, off, 0u, n_tok, (uint32_t)rank, (uint32_t)group_dim, heads, (uint32_t)in_all, low, (uint32_t)out_all,
                     n_groups, wg, (uint32_t)group_dim, (uint32_t)rank, 0, round_out, what);
}
int ds4_gpu_v41_matmul_fp4x32_tensor(ds4_gpu_tensor *out, const void *model_map, uint64_t model_size, uint64_t weight_offset, uint64_t in_dim, uint64_t out_dim,
                                     const ds4_gpu_tensor *x, uint32_t n_tok, int round_out) {
    return v41_matmul(V41_WT_FP4X32, out, model_map, model_size, weight_offset, in_dim, out_dim, x, n_tok, round_out, "v41 fp4x32 matmul");
}
int ds4_gpu_v41_grouped_matmul_fp4x32_tensor(ds4_gpu_tensor *low, const void *model_map, uint64_t model_size, uint64_t weight_offset, uint32_t n_groups,
                                             uint64_t group_dim, uint64_t rank, const ds4_gpu_tensor *heads, uint32_t n_tok, int round_out) {
    return v41_grouped(V41_WT_FP4X32, low, model_map, model_size, weight_offset, n_groups, group_dim, rank, heads, n_tok, round_out, "v41 wo_a fp4x32");
}
/* 合批 9~16 行的张量核形态只有 CUDA 有(cuda_v41_q4k_mma.inc.cu); Metal 没有合批路, 开关不起作用 */
int ds4_gpu_v41_set_multi_rows(int on) { (void)on; return 1; }

int ds4_gpu_v41_matmul_q4k_tensor(ds4_gpu_tensor *out, const void *model_map, uint64_t model_size, uint64_t weight_offset, uint64_t in_dim, uint64_t out_dim,
                                  const ds4_gpu_tensor *x, uint32_t n_tok, int round_out) {
    return v41_matmul(V41_WT_Q4K, out, model_map, model_size, weight_offset, in_dim, out_dim, x, n_tok, round_out, "v41 q4k matmul");
}
int ds4_gpu_v41_grouped_matmul_q4k_tensor(ds4_gpu_tensor *low, const void *model_map, uint64_t model_size, uint64_t weight_offset, uint32_t n_groups,
                                          uint64_t group_dim, uint64_t rank, const ds4_gpu_tensor *heads, uint32_t n_tok, int round_out) {
    return v41_grouped(V41_WT_Q4K, low, model_map, model_size, weight_offset, n_groups, group_dim, rank, heads, n_tok, round_out, "v41 wo_a q4k");
}
int ds4_gpu_v41_matmul_f32_tensor(ds4_gpu_tensor *out, const void *model_map, uint64_t model_size, uint64_t weight_offset, uint64_t in_dim, uint64_t out_dim,
                                  const ds4_gpu_tensor *x, uint32_t n_tok) {
    return v41_matmul(V41_WT_F32, out, model_map, model_size, weight_offset, in_dim, out_dim, x, n_tok, 0, "v41 f32 matmul");
}
int ds4_gpu_v41_matmul_bf16_tensor(ds4_gpu_tensor *out, const void *model_map, uint64_t model_size, uint64_t weight_offset, uint64_t in_dim, uint64_t out_dim,
                                   const ds4_gpu_tensor *x, uint32_t n_tok) {
    return v41_matmul(V41_WT_BF16, out, model_map, model_size, weight_offset, in_dim, out_dim, x, n_tok, 0, "v41 bf16 matmul");
}
int ds4_gpu_v41_matmul_bf16_skip_tensor(ds4_gpu_tensor *out, const void *model_map, uint64_t model_size, uint64_t weight_offset, uint64_t in_dim, uint64_t out_dim,
                                        const ds4_gpu_tensor *x, uint32_t n_tok, const ds4_gpu_tensor *skip) {
    if (!skip || n_tok > DS4_V41_GEMV_MAX_TOK) return 0;
    return v41_gemv(model_map, model_size, V41_WT_BF16, weight_offset, in_dim, out_dim, x, (uint32_t)in_dim, out, (uint32_t)out_dim, n_tok, 1u, 0, 0, 0, 0, skip, "v41 bf16 gemv(skip)");
}
int ds4_gpu_v41_matmul_fp8blk_tensor(ds4_gpu_tensor *out, const void *model_map, uint64_t model_size, uint64_t weight_offset, uint64_t in_dim, uint64_t out_dim,
                                     const ds4_gpu_tensor *x, uint32_t n_tok) {
    return v41_matmul(V41_WT_FP8BLK, out, model_map, model_size, weight_offset, in_dim, out_dim, x, n_tok, 0, "v41 fp8blk matmul");
}
int ds4_gpu_v41_matmul_fp8blk_round_tensor(ds4_gpu_tensor *out, const void *model_map, uint64_t model_size, uint64_t weight_offset, uint64_t in_dim, uint64_t out_dim,
                                           const ds4_gpu_tensor *x, uint32_t n_tok, int round_out) {
    return v41_matmul(V41_WT_FP8BLK, out, model_map, model_size, weight_offset, in_dim, out_dim, x, n_tok, round_out, "v41 mtp fp8 matmul");
}
int ds4_gpu_v41_grouped_matmul_fp8blk_tensor(ds4_gpu_tensor *low, const void *model_map, uint64_t model_size, uint64_t weight_offset, uint32_t n_groups,
                                             uint64_t group_dim, uint64_t rank, const ds4_gpu_tensor *heads, uint32_t n_tok, int round_out) {
    return v41_grouped(V41_WT_FP8BLK, low, model_map, model_size, weight_offset, n_groups, group_dim, rank, heads, n_tok, round_out, "v41 mtp wo_a fp8");
}

/* ---- 嵌入 / 列平方和 / bf16 舍入 ---- */
static int v41_embed(uint32_t wtype, ds4_gpu_tensor *out, const ds4_gpu_tensor *tokens, const void *model_map, uint64_t model_size, uint64_t off,
                     uint64_t n_vocab, uint32_t n_tok, uint64_t dim) {
    if (!out || !tokens || n_tok == 0 || !v41_wtype_ok(wtype, dim, "v41 embed")) return 0;
    if (ds4_gpu_tensor_bytes(out) < (uint64_t)n_tok * dim * 4) return 0;
    uint64_t inner = 0;
    id<MTLBuffer> wb = v41_model_buf(model_map, model_size, off, v41_wbytes(wtype, n_vocab, dim), &inner, "v41 embed");
    if (!wb) return 0;
    v41_n_args a = { (uint32_t)n_vocab, (uint32_t)dim, wtype, 0, 0, 0, 0, 0 };
    v41_bind b[] = { V41_A(a), V41_B(wb, 0), V41_T(tokens), V41_T(out), V41_A(inner) };
    return v41_launch("kernel_v41_embed", b, 5, MTLSizeMake((NSUInteger)((dim / 8u + 255u) / 256u), n_tok, 1), MTLSizeMake(256, 1, 1));
}
int ds4_gpu_v41_embed_fp4x32_tensor(ds4_gpu_tensor *out, const ds4_gpu_tensor *tokens, const void *model_map, uint64_t model_size, uint64_t weight_offset,
                                    uint32_t n_vocab, uint32_t n_tok, uint32_t n_embd) {
    return v41_embed(V41_WT_FP4X32, out, tokens, model_map, model_size, weight_offset, n_vocab, n_tok, n_embd);
}
int ds4_gpu_v41_embed_q4k_tensor(ds4_gpu_tensor *out, const ds4_gpu_tensor *tokens, const void *model_map, uint64_t model_size, uint64_t weight_offset,
                                 uint64_t n_vocab, uint32_t n_tok, uint64_t dim) {
    return v41_embed(V41_WT_Q4K, out, tokens, model_map, model_size, weight_offset, n_vocab, n_tok, dim);
}
static int v41_colnorm(uint32_t wtype, ds4_gpu_tensor *out, const void *model_map, uint64_t model_size, uint64_t off, uint32_t n_vocab, uint32_t n_embd) {
    if (!out || !v41_wtype_ok(wtype, n_embd, "v41 head colnorm") || ds4_gpu_tensor_bytes(out) < (uint64_t)n_embd * 4) return 0;
    uint64_t inner = 0;
    id<MTLBuffer> wb = v41_model_buf(model_map, model_size, off, v41_wbytes(wtype, n_vocab, n_embd), &inner, "v41 head colnorm");
    if (!wb) return 0;
    v41_n_args a = { n_vocab, n_embd, wtype, 0, 0, 0, 0, 0 };
    v41_bind b[] = { V41_A(a), V41_B(wb, 0), V41_T(out), V41_A(inner) };
    return v41_launch("kernel_v41_colnorm", b, 4, MTLSizeMake(n_embd, 1, 1), MTLSizeMake(256, 1, 1));
}
int ds4_gpu_v41_head_colnorm_tensor(ds4_gpu_tensor *out, const void *model_map, uint64_t model_size, uint64_t weight_offset, uint32_t n_vocab, uint32_t n_embd) {
    return v41_colnorm(V41_WT_FP4X32, out, model_map, model_size, weight_offset, n_vocab, n_embd);
}
int ds4_gpu_v41_head_colnorm_q4k_tensor(ds4_gpu_tensor *out, const void *model_map, uint64_t model_size, uint64_t weight_offset, uint32_t n_vocab, uint32_t n_embd) {
    return v41_colnorm(V41_WT_Q4K, out, model_map, model_size, weight_offset, n_vocab, n_embd);
}
int ds4_gpu_v41_round_bf16_tensor(ds4_gpu_tensor *x, uint64_t n) {
    if (!x || ds4_gpu_tensor_bytes(x) < n * 4) return 0;
    v41_bind b[] = { V41_T(x), V41_A(n) };
    return v41_launch_1d("kernel_v41_round_bf16", b, 2, n);
}
/* 反修放大器: y[n][D] += x[n][D]·(B·A), A/B 设备 [K][D] 行主序 ⇒ T[n][K] = x·Bᵀ, y += T·A */
int ds4_gpu_v41_amp_apply_tensor(ds4_gpu_tensor *y, const ds4_gpu_tensor *x, const ds4_gpu_tensor *A, const ds4_gpu_tensor *B, ds4_gpu_tensor *T,
                                 uint32_t n_tok, uint32_t D, uint32_t K) {
    if (!y || !x || !A || !B || !T || n_tok == 0 || K == 0) return 0;
    if (ds4_gpu_tensor_bytes(T) < (uint64_t)n_tok * K * 4 || ds4_gpu_tensor_bytes(y) < (uint64_t)n_tok * D * 4 || ds4_gpu_tensor_bytes(x) < (uint64_t)n_tok * D * 4) return 0;
    if (n_tok <= DS4_V41_GEMV_MAX_TOK) {
        v41_n_args a = { D, K, n_tok * K, 0, 0, 0, 0, 0 };
        v41_bind bt[] = { V41_A(a), V41_T(T), V41_T(x), V41_T(B) };
        if (!v41_launch_1d("kernel_v41_lowrank_t", bt, 4, (uint64_t)n_tok * K * 32u)) return 0;
        v41_bind by[] = { V41_A(a), V41_T(y), V41_T(T), V41_T(A) };
        return v41_launch("kernel_v41_lowrank_y", by, 4, MTLSizeMake((D + 255u) / 256u, n_tok, 1), MTLSizeMake(256, 1, 1));
    }
    if (!v41_sgemm(x, D, 0, B, D, 1, T, K, n_tok, K, D, 1.0f, 0.0f, "v41 amp T=xB")) return 0;
    return v41_sgemm(T, K, 0, A, D, 0, y, D, n_tok, D, K, 1.0f, 1.0f, "v41 amp y+=TA");
}
int ds4_gpu_v41_lora_apply_tensor(ds4_gpu_tensor *y, const ds4_gpu_tensor *x, const ds4_gpu_tensor *A, const ds4_gpu_tensor *B, ds4_gpu_tensor *T,
                                  uint32_t n_tok, uint32_t D_in, uint32_t D_out, uint32_t K) {
    if (!y || !x || !A || !B || !T || !n_tok || !K || !D_in || !D_out) return 0;
    if (ds4_gpu_tensor_bytes(T) < (uint64_t)n_tok * K * 4u || ds4_gpu_tensor_bytes(y) < (uint64_t)n_tok * D_out * 4u ||
        ds4_gpu_tensor_bytes(x) < (uint64_t)n_tok * D_in * 4u) return 0;
    if (!v41_sgemm(x, D_in, 0, B, D_in, 1, T, K, n_tok, K, D_in, 1.0f, 0.0f, "v41 lora T=xB")) return 0;
    return v41_sgemm(T, K, 0, A, D_out, 0, y, D_out, n_tok, D_out, K, 1.0f, 1.0f, "v41 lora y+=TA");
}
int ds4_gpu_v41_amp_apply_bf16_tensor(ds4_gpu_tensor *y, const ds4_gpu_tensor *x, const ds4_gpu_tensor *A16, const ds4_gpu_tensor *B16, ds4_gpu_tensor *T,
                                      uint32_t n_tok, uint32_t D, uint32_t K) {
    if (!y || !x || !A16 || !B16 || !T || !n_tok || !K || (D & 7u)) return 0;
    if (ds4_gpu_tensor_bytes(T) < (uint64_t)n_tok * K * 4u || ds4_gpu_tensor_bytes(y) < (uint64_t)n_tok * D * 4u ||
        ds4_gpu_tensor_bytes(x) < (uint64_t)n_tok * D * 4u || ds4_gpu_tensor_bytes(A16) < (uint64_t)K * D * 2u ||
        ds4_gpu_tensor_bytes(B16) < (uint64_t)K * D * 2u) return 0;
    if (n_tok <= DS4_V41_GEMV_MAX_TOK) {
        v41_n_args a = { n_tok, D, K, 0, 0, 0, 0, 0 };
        v41_bind bt[] = { V41_A(a), V41_T(T), V41_T(x), V41_T(B16) };
        if (!v41_launch("kernel_q4_amp_bf16_t", bt, 4, MTLSizeMake((K + 7u) / 8u, 1, 1), MTLSizeMake(256, 1, 1))) return 0;
        v41_bind by[] = { V41_A(a), V41_T(y), V41_T(T), V41_T(A16) };
        return v41_launch("kernel_q4_amp_bf16_y", by, 4, MTLSizeMake((D + 7u) / 8u, 1, 1), MTLSizeMake(256, 1, 1));
    }
    if ((K % 32u) || (D % 32u)) return 0;
    v41_wgemm_args a1 = { 0 };
    a1.M = n_tok; a1.N = K; a1.K = D; a1.lda = D; a1.ldc = K; a1.wtype = V41_WT_BF16; a1.wcols = D;
    v41_bind b1[] = { V41_A(a1), V41_T(B16), V41_T(x), V41_T(T) };
    if (!v41_launch("kernel_v41_wgemm_bf16_mm", b1, 4, MTLSizeMake((n_tok + 31u) / 32u, (K + 63u) / 64u, 1), MTLSizeMake(128, 1, 1))) return 0;
    v41_wgemm_args a2 = { 0 };
    a2.M = n_tok; a2.N = D; a2.K = K; a2.lda = K; a2.ldc = D; a2.wtype = V41_WT_BF16; a2.wcols = K; a2.beta = 1u; a2.round_out = 1u;
    v41_bind b2[] = { V41_A(a2), V41_T(A16), V41_T(T), V41_T(y) };
    return v41_launch("kernel_v41_wgemm_bf16_mm", b2, 4, MTLSizeMake((n_tok + 31u) / 32u, (D + 63u) / 64u, 1), MTLSizeMake(128, 1, 1));
}
int ds4_gpu_v41_exit_delta_h_tensor(ds4_gpu_tensor *dh, ds4_gpu_tensor *T, const ds4_gpu_tensor *x,
                                    const ds4_gpu_tensor *dg, const ds4_gpu_tensor *A, const ds4_gpu_tensor *B,
                                    uint32_t n_tok, uint32_t D, uint32_t K) {
    if (!dh || !x || n_tok == 0 || D == 0) return 0;
    const uint64_t tot = (uint64_t)n_tok * D;
    if (ds4_gpu_tensor_bytes(dh) < tot * 4 || ds4_gpu_tensor_bytes(x) < tot * 4 || (dg && ds4_gpu_tensor_bytes(dg) < (uint64_t)D * 4)) return 0;
    v41_n_args a = { n_tok, D, dg ? 1u : 0u, 0, 0, 0, 0, 0 };
    const ds4_gpu_tensor *dg_bind = dg ? dg : x;
    v41_bind b[] = { V41_A(a), V41_T(dh), V41_T(x), V41_T(dg_bind) };
    if (!v41_launch_1d("kernel_v41_exit_diag", b, 4, tot)) return 0;
    if (K > 0u) return ds4_gpu_v41_amp_apply_tensor(dh, x, A, B, T, n_tok, D, K);
    return 1;
}
