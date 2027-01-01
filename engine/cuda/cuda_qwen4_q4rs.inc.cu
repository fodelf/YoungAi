/* cuda_qwen4_q4rs.inc.cu — Qwen4 Q4RS v1 single-file sidecar kernels:
 * 1) Per-expert output bias b[e] ([NE, E], zero matmuls) forward & backward
 * 2) Contextual Attention/GDN output LoRA (4096 -> K_a -> 2048) forward (BF16 fast decode + F32) & backward
 * 3) 40-layer Router-KL distillation forward loss & exact softmax-KL logit gradient */

#include <cuda_fp16.h>

/* ---- 1. Per-expert output bias b[e]: y[t, d] += sum_k rw[t, k] * b_e[sel[t, k], d] ---- */
static float   *g_q4_be[Q4_MAX_LAYERS];
static uint32_t g_q4_be_ne[Q4_MAX_LAYERS];
static uint32_t g_q4_be_e[Q4_MAX_LAYERS];
static uint8_t  g_q4_be_on[Q4_MAX_LAYERS];
static float   *g_q4_gbe[Q4_MAX_LAYERS];

static int q4_be_ensure_dev(uint32_t layer, uint32_t n_expert, uint32_t embd) {
    const uint64_t need = (uint64_t)n_expert * embd * 4u;
    const uint64_t have = (uint64_t)g_q4_be_ne[layer] * g_q4_be_e[layer] * 4u;
    if (g_q4_be[layer] && have < need) {
        cudaFree(g_q4_be[layer]);
        g_q4_be[layer] = NULL;
        g_q4_be_ne[layer] = g_q4_be_e[layer] = 0;
    }
    if (!g_q4_be[layer]) {
        if (cudaMalloc((void **)&g_q4_be[layer], (size_t)need) != cudaSuccess) {
            (void)cudaGetLastError();
            g_q4_be[layer] = NULL;
            return 0;
        }
    }
    g_q4_be_ne[layer] = n_expert;
    g_q4_be_e[layer] = embd;
    return 1;
}

int ds4_gpu_qwen4_set_be_override(uint32_t layer, const float *host_be, uint32_t n_expert, uint32_t embd) {
    if (layer == UINT32_MAX) {
        for (uint32_t il = 0; il < Q4_MAX_LAYERS; il++) g_q4_be_on[il] = 0;
        return 1;
    }
    if (layer >= Q4_MAX_LAYERS) return 0;
    if (!host_be || n_expert == 0 || embd == 0) {
        g_q4_be_on[layer] = 0;
        return 1;
    }
    if (!q4_be_ensure_dev(layer, n_expert, embd)) return 0;
    if (cudaMemcpy(g_q4_be[layer], host_be, (size_t)n_expert * embd * 4u, cudaMemcpyHostToDevice) != cudaSuccess) {
        (void)cudaGetLastError();
        return 0;
    }
    g_q4_be_on[layer] = 1;
    return 1;
}

int ds4_gpu_qwen4_update_be_tensor(uint32_t layer, const ds4_gpu_tensor *be, uint32_t n_expert, uint32_t embd) {
    if (layer >= Q4_MAX_LAYERS || !be || n_expert == 0 || embd == 0) return 0;
    const size_t nb = (size_t)n_expert * embd * 4u;
    if (be->bytes < nb) return 0;
    if (!q4_be_ensure_dev(layer, n_expert, embd)) return 0;
    cudaStream_t cs = g_cur_stream ? g_cur_stream : cudaStreamPerThread;
    if (!cuda_ok(cudaMemcpyAsync(g_q4_be[layer], be->ptr, nb, cudaMemcpyDeviceToDevice, cs), "q4 update be d2d"))
        return 0;
    g_q4_be_on[layer] = 1;
    return 1;
}

__global__ static void q4_be_apply_kernel(float *y, const int32_t *sel, const float *rw,
                                          const float *be, uint32_t n_tok, uint32_t n_expert,
                                          uint32_t k_used, uint32_t embd) {
    v41_pdl_wait();
    if ((embd & 3u) == 0u) {
        const uint32_t e4 = embd >> 2;
        const uint64_t idx4 = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
        if (idx4 >= (uint64_t)n_tok * e4) return;
        const uint32_t t = (uint32_t)(idx4 / e4);
        const uint32_t d4 = (uint32_t)(idx4 - (uint64_t)t * e4);
        const int32_t *st = sel + (uint64_t)t * k_used;
        const float *wt = rw + (uint64_t)t * k_used;
        float sx = 0.0f, sy = 0.0f, sz = 0.0f, sw = 0.0f;
        const float4 *be4 = (const float4 *)be;
        for (uint32_t k = 0; k < k_used; k++) {
            const int32_t e = st[k];
            if (e >= 0 && (uint32_t)e < n_expert) {
                const float w = wt[k];
                const float4 bv = __ldg(be4 + (uint64_t)(uint32_t)e * e4 + d4);
                sx += w * bv.x; sy += w * bv.y; sz += w * bv.z; sw += w * bv.w;
            }
        }
        float4 yv = ((const float4 *)y)[idx4];
        ((float4 *)y)[idx4] = make_float4(v41_bf16r(yv.x + sx), v41_bf16r(yv.y + sy),
                                          v41_bf16r(yv.z + sz), v41_bf16r(yv.w + sw));
        return;
    }
    const uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (uint64_t)n_tok * embd) return;
    const uint32_t t = (uint32_t)(idx / embd);
    const uint32_t d = (uint32_t)(idx - (uint64_t)t * embd);
    float acc = 0.0f;
    for (uint32_t k = 0; k < k_used; k++) {
        const int32_t e = sel[(uint64_t)t * k_used + k];
        if (e >= 0 && (uint32_t)e < n_expert)
            acc += rw[(uint64_t)t * k_used + k] * be[(uint64_t)(uint32_t)e * embd + d];
    }
    y[idx] = v41_bf16r(y[idx] + acc);
}

int ds4_gpu_qwen4_be_apply_tensor(ds4_gpu_tensor *y, const ds4_gpu_tensor *sel, const ds4_gpu_tensor *rw,
                                  uint32_t layer, uint32_t n_tok, uint32_t n_expert,
                                  uint32_t k_used, uint32_t embd) {
    if (layer >= Q4_MAX_LAYERS || !g_q4_be_on[layer] || !g_q4_be[layer]) return 1;
    if (!y || !sel || !rw || n_tok == 0) return 0;
    if (g_q4_be_ne[layer] != n_expert || g_q4_be_e[layer] != embd) return 0;
    const uint64_t tot = (embd & 3u) ? ((uint64_t)n_tok * embd) : ((uint64_t)n_tok * (embd >> 2));
    const uint32_t nth = (n_tok == 1u && !(embd & 3u)) ? 64u : 256u;
    q4_be_apply_kernel<<<(unsigned)((tot + nth - 1u) / nth), nth, 0, g_cur_stream>>>(
        (float *)y->ptr, (const int32_t *)sel->ptr, (const float *)rw->ptr,
        g_q4_be[layer], n_tok, n_expert, k_used, embd);
    return cuda_ok(cudaGetLastError(), "q4 be apply");
}

int ds4_gpu_qwen4_bwd_be_bind(uint32_t layer, ds4_gpu_tensor *g_be) {
    if (layer == UINT32_MAX) {
        for (uint32_t il = 0; il < Q4_MAX_LAYERS; il++) g_q4_gbe[il] = NULL;
        return 1;
    }
    if (layer >= Q4_MAX_LAYERS) return 0;
    g_q4_gbe[layer] = g_be ? (float *)g_be->ptr : NULL;
    return 1;
}

__global__ static void q4_bwd_be_kernel(float *g_rw, float *g_be, const float *g_y,
                                        const int32_t *sel, const float *rw, const float *be,
                                        uint32_t n_expert, uint32_t k_used, uint32_t embd) {
    __shared__ float sh[32];
    const uint32_t pair = blockIdx.x;
    const uint32_t t = pair / k_used;
    const int32_t e = sel[pair];
    if (e < 0 || (uint32_t)e >= n_expert) return;
    const float w = rw[pair];
    const float *gy = g_y + (uint64_t)t * embd;
    const float *ber = be + (uint64_t)(uint32_t)e * embd;
    float *gber = g_be ? (g_be + (uint64_t)(uint32_t)e * embd) : NULL;
    float dot = 0.0f;
    for (uint32_t d = threadIdx.x; d < embd; d += blockDim.x) {
        const float g = gy[d];
        dot += g * ber[d];
        if (gber) atomicAdd(gber + d, w * g);
    }
    dot = bwd_block_sum(dot, sh);
    if (threadIdx.x == 0 && g_rw) g_rw[pair] += dot;
}

int ds4_gpu_qwen4_bwd_be_tensor(ds4_gpu_tensor *g_rw, const ds4_gpu_tensor *g_y,
                                const ds4_gpu_tensor *sel, const ds4_gpu_tensor *rw,
                                uint32_t layer, uint32_t n_tok, uint32_t n_expert,
                                uint32_t k_used, uint32_t embd) {
    if (layer >= Q4_MAX_LAYERS || !g_q4_be_on[layer] || !g_q4_be[layer]) return 1;
    if (!g_y || !sel || !rw || n_tok == 0) return 0;
    if (g_q4_be_ne[layer] != n_expert || g_q4_be_e[layer] != embd) return 0;
    const uint32_t np = n_tok * k_used;
    q4_bwd_be_kernel<<<np, 256u, 0, g_cur_stream>>>(
        g_rw ? (float *)g_rw->ptr : NULL, g_q4_gbe[layer], (const float *)g_y->ptr,
        (const int32_t *)sel->ptr, (const float *)rw->ptr, g_q4_be[layer],
        n_expert, k_used, embd);
    return cuda_ok(cudaGetLastError(), "q4 bwd be");
}

/* ---- 2. Contextual Attn/GDN output LoRA: y[n, Dout] += x[n, Din] * B_a^T * A_a ---- */
static float         *g_q4_aa_A[Q4_MAX_LAYERS];
static float         *g_q4_aa_B[Q4_MAX_LAYERS];
static __nv_bfloat16 *g_q4_aa_A16[Q4_MAX_LAYERS];
static __nv_bfloat16 *g_q4_aa_B16[Q4_MAX_LAYERS];
static uint32_t       g_q4_aa_K[Q4_MAX_LAYERS];
static uint32_t       g_q4_aa_Din[Q4_MAX_LAYERS];
static uint32_t       g_q4_aa_Dout[Q4_MAX_LAYERS];
static uint64_t       g_q4_aa_capA[Q4_MAX_LAYERS];
static uint64_t       g_q4_aa_capB[Q4_MAX_LAYERS];
static uint8_t        g_q4_aa_has16[Q4_MAX_LAYERS];
static float         *g_q4_gaa_A[Q4_MAX_LAYERS];
static float         *g_q4_gaa_B[Q4_MAX_LAYERS];
static v41_scratch    g_q4_aa_T, g_q4_aa_gT;

static int q4_aa_ensure_f32(uint32_t layer, uint64_t nA, uint64_t nB) {
    if (g_q4_aa_capA[layer] < nA) {
        if (g_q4_aa_A[layer]) { cudaFree(g_q4_aa_A[layer]); g_q4_aa_A[layer] = NULL; }
        if (g_q4_aa_A16[layer]) { cudaFree(g_q4_aa_A16[layer]); g_q4_aa_A16[layer] = NULL; }
        g_q4_aa_capA[layer] = 0;
        if (cudaMalloc((void **)&g_q4_aa_A[layer], (size_t)nA * 4u) != cudaSuccess) {
            (void)cudaGetLastError(); g_q4_aa_A[layer] = NULL; return 0;
        }
        g_q4_aa_capA[layer] = nA;
    }
    if (g_q4_aa_capB[layer] < nB) {
        if (g_q4_aa_B[layer]) { cudaFree(g_q4_aa_B[layer]); g_q4_aa_B[layer] = NULL; }
        if (g_q4_aa_B16[layer]) { cudaFree(g_q4_aa_B16[layer]); g_q4_aa_B16[layer] = NULL; }
        g_q4_aa_capB[layer] = 0;
        if (cudaMalloc((void **)&g_q4_aa_B[layer], (size_t)nB * 4u) != cudaSuccess) {
            (void)cudaGetLastError(); g_q4_aa_B[layer] = NULL; return 0;
        }
        g_q4_aa_capB[layer] = nB;
    }
    return 1;
}

static inline uint16_t q4_host_f32_to_bf16(float x) {
    uint32_t u; memcpy(&u, &x, 4);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return (uint16_t)((u >> 16) | 0x0040u);
    return (uint16_t)((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

int ds4_gpu_qwen4_set_attn_amp(uint32_t layer, const float *host_A, const float *host_B,
                               uint32_t in_dim, uint32_t out_dim, uint32_t K) {
    if (layer == UINT32_MAX) {
        for (uint32_t il = 0; il < Q4_MAX_LAYERS; il++) { g_q4_aa_K[il] = 0; g_q4_aa_has16[il] = 0; }
        return 1;
    }
    if (layer >= Q4_MAX_LAYERS) return 0;
    if (!host_A || !host_B || K == 0 || in_dim == 0 || out_dim == 0) {
        g_q4_aa_K[layer] = 0;
        g_q4_aa_has16[layer] = 0;
        return 1;
    }
    const uint64_t nA = (uint64_t)K * out_dim, nB = (uint64_t)K * in_dim;
    if (!q4_aa_ensure_f32(layer, nA, nB)) return 0;
    if (cudaMemcpy(g_q4_aa_A[layer], host_A, (size_t)nA * 4u, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(g_q4_aa_B[layer], host_B, (size_t)nB * 4u, cudaMemcpyHostToDevice) != cudaSuccess) {
        (void)cudaGetLastError();
        return 0;
    }
    g_q4_aa_has16[layer] = 0;
    if (!g_q4_aa_A16[layer]) (void)cudaMalloc((void **)&g_q4_aa_A16[layer], (size_t)g_q4_aa_capA[layer] * 2u);
    if (!g_q4_aa_B16[layer]) (void)cudaMalloc((void **)&g_q4_aa_B16[layer], (size_t)g_q4_aa_capB[layer] * 2u);
    if (g_q4_aa_A16[layer] && g_q4_aa_B16[layer]) {
        uint16_t *a16 = (uint16_t *)malloc((size_t)nA * 2u);
        uint16_t *b16 = (uint16_t *)malloc((size_t)nB * 2u);
        if (a16 && b16) {
            for (uint32_t k = 0; k < K; k++)
                for (uint32_t d = 0; d < out_dim; d++)
                    a16[(uint64_t)d * K + k] = q4_host_f32_to_bf16(host_A[(uint64_t)k * out_dim + d]);
            for (uint64_t i = 0; i < nB; i++) b16[i] = q4_host_f32_to_bf16(host_B[i]);
            if (cudaMemcpy(g_q4_aa_A16[layer], a16, (size_t)nA * 2u, cudaMemcpyHostToDevice) == cudaSuccess &&
                cudaMemcpy(g_q4_aa_B16[layer], b16, (size_t)nB * 2u, cudaMemcpyHostToDevice) == cudaSuccess)
                g_q4_aa_has16[layer] = 1;
        }
        free(a16); free(b16);
    }
    if (!v41_grow(&g_q4_aa_T, (uint64_t)DS4_V41_GEMV_MAX_TOK * K * 4u, "q4 aa T pre")) return 0;
    g_q4_aa_K[layer] = K;
    g_q4_aa_Din[layer] = in_dim;
    g_q4_aa_Dout[layer] = out_dim;
    return 1;
}

int ds4_gpu_qwen4_update_attn_amp_tensors(uint32_t layer, const ds4_gpu_tensor *A, const ds4_gpu_tensor *B,
                                          uint32_t in_dim, uint32_t out_dim, uint32_t K) {
    if (layer >= Q4_MAX_LAYERS) return 0;
    if (!A || !B || K == 0 || in_dim == 0 || out_dim == 0) {
        g_q4_aa_K[layer] = 0;
        g_q4_aa_has16[layer] = 0;
        return 1;
    }
    const uint64_t nA = (uint64_t)K * out_dim, nB = (uint64_t)K * in_dim;
    if (A->bytes < nA * 4u || B->bytes < nB * 4u) return 0;
    if (!q4_aa_ensure_f32(layer, nA, nB)) return 0;
    cudaStream_t cs = g_cur_stream ? g_cur_stream : cudaStreamPerThread;
    if (!cuda_ok(cudaMemcpyAsync(g_q4_aa_A[layer], A->ptr, (size_t)nA * 4u, cudaMemcpyDeviceToDevice, cs), "q4 update aa A") ||
        !cuda_ok(cudaMemcpyAsync(g_q4_aa_B[layer], B->ptr, (size_t)nB * 4u, cudaMemcpyDeviceToDevice, cs), "q4 update aa B"))
        return 0;
    g_q4_aa_has16[layer] = 0;
    if (!v41_grow(&g_q4_aa_T, (uint64_t)DS4_V41_GEMV_MAX_TOK * K * 4u, "q4 aa T pre")) return 0;
    g_q4_aa_K[layer] = K;
    g_q4_aa_Din[layer] = in_dim;
    g_q4_aa_Dout[layer] = out_dim;
    return 1;
}

int ds4_gpu_qwen4_attn_amp_apply_tensor(ds4_gpu_tensor *y, const ds4_gpu_tensor *x, uint32_t layer,
                                        uint32_t n_tok, uint32_t in_dim, uint32_t out_dim, int use_f32) {
    if (layer >= Q4_MAX_LAYERS || g_q4_aa_K[layer] == 0) return 1;
    if (!y || !x || n_tok == 0) return 0;
    const uint32_t K = g_q4_aa_K[layer];
    if (g_q4_aa_Din[layer] != in_dim || g_q4_aa_Dout[layer] != out_dim) return 0;
    float *T = (float *)v41_grow(&g_q4_aa_T, (uint64_t)n_tok * K * 4u, "q4 aa T");
    if (!T) return 0;
    if (!use_f32 && g_q4_aa_has16[layer] && n_tok <= DS4_V41_GEMV_MAX_TOK && !(in_dim & 7u) && !(out_dim & 7u)) {
        cudaStream_t cs = g_cur_stream ? g_cur_stream : cudaStreamPerThread;
        v41_amp_dec_t_bf16_kernel<<<dim3(K, n_tok), 256u, 0, cs>>>(
            T, (const float *)x->ptr, g_q4_aa_B16[layer], n_tok, in_dim, K);
        if (!cuda_ok(cudaGetLastError(), "q4 aa bf16 T")) return 0;
        v41_amp_dec_y_bf16_kernel<<<dim3((out_dim + 7u) / 8u, n_tok), 256u, 0, cs>>>(
            (float *)y->ptr, g_q4_aa_A16[layer], T, n_tok, out_dim, K);
        return cuda_ok(cudaGetLastError(), "q4 aa bf16 y");
    }
    if (!g_cublas_ready) return 0;
    const float a1 = 1.0f, b0 = 0.0f, b1 = 1.0f;
    (void)cublasSetStream(g_cublas, v41_cublas_stream());
    cublasStatus_t st = cublasSgemm(g_cublas, CUBLAS_OP_T, CUBLAS_OP_N, (int)K, (int)n_tok, (int)in_dim, &a1,
                                    g_q4_aa_B[layer], (int)in_dim, (const float *)x->ptr, (int)in_dim, &b0, T, (int)K);
    if (!cublas_ok(st, "q4 aa T=xB")) return 0;
    st = cublasSgemm(g_cublas, CUBLAS_OP_N, CUBLAS_OP_N, (int)out_dim, (int)n_tok, (int)K, &a1,
                     g_q4_aa_A[layer], (int)out_dim, T, (int)K, &b1, (float *)y->ptr, (int)out_dim);
    if (!cublas_ok(st, "q4 aa y+=TA")) return 0;
    return ds4_gpu_v41_round_bf16_tensor(y, (uint64_t)n_tok * out_dim);
}

int ds4_gpu_qwen4_bwd_attn_amp_bind(uint32_t layer, ds4_gpu_tensor *gA, ds4_gpu_tensor *gB) {
    if (layer == UINT32_MAX) {
        for (uint32_t il = 0; il < Q4_MAX_LAYERS; il++) { g_q4_gaa_A[il] = NULL; g_q4_gaa_B[il] = NULL; }
        return 1;
    }
    if (layer >= Q4_MAX_LAYERS) return 0;
    g_q4_gaa_A[layer] = gA ? (float *)gA->ptr : NULL;
    g_q4_gaa_B[layer] = gB ? (float *)gB->ptr : NULL;
    return 1;
}

int ds4_gpu_qwen4_bwd_attn_amp_tensor(ds4_gpu_tensor *gx, const ds4_gpu_tensor *gy, const ds4_gpu_tensor *x,
                                      uint32_t layer, uint32_t n_tok, uint32_t in_dim, uint32_t out_dim) {
    if (layer >= Q4_MAX_LAYERS || g_q4_aa_K[layer] == 0) return 1;
    if (!gy || !x || !g_cublas_ready || n_tok == 0) return 0;
    const uint32_t K = g_q4_aa_K[layer];
    if (g_q4_aa_Din[layer] != in_dim || g_q4_aa_Dout[layer] != out_dim) return 0;
    float *T  = (float *)v41_grow(&g_q4_aa_T,  (uint64_t)n_tok * K * 4u, "q4 bwd aa T");
    float *gT = (float *)v41_grow(&g_q4_aa_gT, (uint64_t)n_tok * K * 4u, "q4 bwd aa gT");
    if (!T || !gT) return 0;
    const float one = 1.0f, zero = 0.0f;
    (void)cublasSetStream(g_cublas, v41_cublas_stream());
    cublasStatus_t st = cublasSgemm(g_cublas, CUBLAS_OP_T, CUBLAS_OP_N, (int)K, (int)n_tok, (int)in_dim, &one,
                                    g_q4_aa_B[layer], (int)in_dim, (const float *)x->ptr, (int)in_dim, &zero, T, (int)K);
    if (st == CUBLAS_STATUS_SUCCESS)
        st = cublasSgemm(g_cublas, CUBLAS_OP_T, CUBLAS_OP_N, (int)K, (int)n_tok, (int)out_dim, &one,
                         g_q4_aa_A[layer], (int)out_dim, (const float *)gy->ptr, (int)out_dim, &zero, gT, (int)K);
    if (st == CUBLAS_STATUS_SUCCESS && g_q4_gaa_A[layer])
        st = cublasSgemm(g_cublas, CUBLAS_OP_N, CUBLAS_OP_T, (int)out_dim, (int)K, (int)n_tok, &one,
                         (const float *)gy->ptr, (int)out_dim, T, (int)K, &one, g_q4_gaa_A[layer], (int)out_dim);
    if (st == CUBLAS_STATUS_SUCCESS && g_q4_gaa_B[layer])
        st = cublasSgemm(g_cublas, CUBLAS_OP_N, CUBLAS_OP_T, (int)in_dim, (int)K, (int)n_tok, &one,
                         (const float *)x->ptr, (int)in_dim, gT, (int)K, &one, g_q4_gaa_B[layer], (int)in_dim);
    if (st == CUBLAS_STATUS_SUCCESS && gx)
        st = cublasSgemm(g_cublas, CUBLAS_OP_N, CUBLAS_OP_N, (int)in_dim, (int)n_tok, (int)K, &one,
                         g_q4_aa_B[layer], (int)in_dim, gT, (int)K, &one, (float *)gx->ptr, (int)in_dim);
    return cublas_ok(st, "q4 bwd aa");
}

/* ---- 3. 40-Layer Router-KL Distillation: KL(p_fp || softmax(glog)) ---- */
__global__ static void q4_router_kl_kernel(float *g_glog, double *loss_sum, const float *glog,
                                           const uint8_t *rt_ids, const uint16_t *rt_p16,
                                           uint32_t row0, uint32_t n_expert, uint32_t rk, float scale) {
    __shared__ uint8_t s_id[32];
    __shared__ float s_p[32];
    __shared__ float sh[32];
    const uint32_t k = blockIdx.x;
    const uint32_t e = threadIdx.x;
    if (e < rk) {
        s_id[e] = rt_ids[(uint64_t)k * rk + e];
        __half hv;
        memcpy(&hv, rt_p16 + (uint64_t)k * rk + e, 2u);
        s_p[e] = fmaxf(0.0f, __half2float(hv));
    }
    __syncthreads();
    const uint64_t row = (uint64_t)(row0 + k) * n_expert;
    const float z = (e < n_expert) ? glog[row + e] : -INFINITY;
    const float mx = bwd_block_max(z, sh);
    const float ex = (e < n_expert) ? expf(z - mx) : 0.0f;
    const float sm = bwd_block_sum(ex, sh);
    const float inv_sm = sm > 0.0f ? (1.0f / sm) : 0.0f;
    const float log_sm = logf(sm > 1e-30f ? sm : 1e-30f);

    float p_e = 0.0f;
    if (e < n_expert) {
        float sum_top = 0.0f, p_hit = -1.0f;
        for (uint32_t j = 0; j < rk; j++) {
            const float pj = s_p[j];
            sum_top += pj;
            if ((uint32_t)s_id[j] == e) p_hit = pj;
        }
        const float rest = fmaxf(0.0f, 1.0f - sum_top);
        const float sum_p = sum_top + rest;
        const uint32_t n_rem = n_expert > rk ? (n_expert - rk) : 1u;
        const float raw_p = (p_hit >= 0.0f) ? p_hit : (rest / (float)n_rem);
        p_e = sum_p > 0.0f ? (raw_p / sum_p) : (1.0f / (float)n_expert);
        const float q_e = ex * inv_sm;
        if (g_glog) g_glog[row + e] += scale * (q_e - p_e);
    }
    if (loss_sum) {
        float term = 0.0f;
        if (e < n_expert && p_e > 1e-12f) {
            const float log_q = (z - mx) - log_sm;
            term = p_e * (logf(p_e) - log_q);
        }
        const float rkl = bwd_block_sum(term, sh);
        if (e == 0) atomicAdd(loss_sum, (double)rkl);
    }
}

static v41_scratch g_q4_rtkl_dsum;

int ds4_gpu_qwen4_router_kl_tensor(ds4_gpu_tensor *g_glog, const ds4_gpu_tensor *glog,
                                   const ds4_gpu_tensor *rt_ids, const ds4_gpu_tensor *rt_p16,
                                   uint32_t row0, uint32_t m, uint32_t n_expert, uint32_t rk,
                                   float scale, double *loss_out) {
    if (!glog || !rt_ids || !rt_p16 || m == 0 || n_expert == 0 || n_expert > 256u || rk == 0 || rk > 32u)
        return 0;
    double *d_sum = NULL;
    if (loss_out) {
        d_sum = (double *)v41_grow(&g_q4_rtkl_dsum, sizeof(double), "q4 rtkl sum");
        if (!d_sum || !cuda_ok(cudaMemsetAsync(d_sum, 0, sizeof(double), v41_cublas_stream()), "q4 rtkl zero"))
            return 0;
    }
    q4_router_kl_kernel<<<m, 256u, 0, g_cur_stream>>>(
        g_glog ? (float *)g_glog->ptr : NULL, d_sum, (const float *)glog->ptr,
        (const uint8_t *)rt_ids->ptr, (const uint16_t *)rt_p16->ptr,
        row0, n_expert, rk, scale);
    if (!cuda_ok(cudaGetLastError(), "q4 router kl")) return 0;
    if (loss_out) {
        double h = 0.0;
        if (!cuda_ok(cudaMemcpyAsync(&h, d_sum, sizeof(double), cudaMemcpyDeviceToHost, v41_cublas_stream()), "q4 rtkl d2h") ||
            !cuda_ok(cudaStreamSynchronize(v41_cublas_stream()), "q4 rtkl sync"))
            return 0;
        *loss_out += h;
    }
    return 1;
}

/* Top-rk FP router softmax extractor for RTK1 teacher generation:
 * packs per token [u8 id[rk] | u16 prob_f16[rk]] (rk * 3 bytes/tok). */
__global__ static void q4_router_topk_u8f16_kernel(uint8_t *out_rows, const float *logits,
                                                   uint32_t n_tok, uint32_t n_expert, uint32_t rk) {
    const uint32_t t = (uint32_t)blockIdx.x * blockDim.y + threadIdx.y;
    const uint32_t lane = threadIdx.x;
    if (t >= n_tok) return;
    const float *row = logits + (uint64_t)t * n_expert;
    float p[8];
    float mx = -INFINITY;
    for (int i = 0; i < 8; i++) {
        const uint32_t e = lane + (uint32_t)i * 32u;
        const float v = (e < n_expert) ? v41_bf16r(row[e]) : -INFINITY;
        p[i] = v;
        if (v > mx) mx = v;
    }
    mx = q4_warp_max(mx);
    float sm = 0.0f;
    for (int i = 0; i < 8; i++) {
        const uint32_t e = lane + (uint32_t)i * 32u;
        p[i] = (e < n_expert) ? expf(p[i] - mx) : 0.0f;
        sm += p[i];
    }
    sm = q4_warp_sum(sm);
    const float inv = sm > 0.0f ? (1.0f / sm) : 0.0f;
    for (int i = 0; i < 8; i++) p[i] *= inv;

    uint8_t *dst = out_rows + (uint64_t)t * (rk * 3u);
    for (uint32_t k = 0; k < rk; k++) {
        float bm = -1.0f;
        uint32_t be = n_expert;
        for (int i = 0; i < 8; i++) {
            const uint32_t e = lane + (uint32_t)i * 32u;
            if (e < n_expert && (p[i] > bm || (p[i] == bm && e < be))) { bm = p[i]; be = e; }
        }
        const float gm = q4_warp_max(bm);
        uint32_t cand = (bm == gm) ? be : n_expert;
        for (int m = 16; m > 0; m >>= 1) {
            const uint32_t o = __shfl_xor_sync(0xffffffffu, cand, m);
            if (o < cand) cand = o;
        }
        float pw = 0.0f;
        for (int i = 0; i < 8; i++) {
            if (lane + (uint32_t)i * 32u == cand) { pw = p[i]; p[i] = -1.0f; }
        }
        pw = q4_warp_sum(pw);
        if (lane == 0) {
            dst[k] = (uint8_t)(cand < n_expert ? cand : 0u);
            __half hv = __float2half_rn(pw);
            uint16_t bits;
            memcpy(&bits, &hv, 2u);
            memcpy(dst + rk + k * 2u, &bits, 2u);
        }
    }
}

int ds4_gpu_qwen4_router_topk_u8f16_tensor(ds4_gpu_tensor *out_rows, const ds4_gpu_tensor *glog,
                                           uint32_t n_tok, uint32_t n_expert, uint32_t rk) {
    if (!out_rows || !glog || n_tok == 0 || n_expert == 0 || n_expert > 256u || rk == 0 || rk > 32u)
        return 0;
    if (out_rows->bytes < (uint64_t)n_tok * rk * 3u) return 0;
    const dim3 blk(32u, 4u), grid((n_tok + 3u) / 4u);
    q4_router_topk_u8f16_kernel<<<grid, blk, 0, g_cur_stream>>>(
        (uint8_t *)out_rows->ptr, (const float *)glog->ptr, n_tok, n_expert, rk);
    return cuda_ok(cudaGetLastError(), "q4 router topk u8f16");
}

/* ---- 4. Fast BF16 Routed MoE Amp S[NE][K] Decode & Exact g_rw Backward ---- */
static float *g_q4_amp_gs[Q4_MAX_LAYERS];

int ds4_gpu_qwen4_bwd_amp_s_bind(uint32_t layer, ds4_gpu_tensor *gS) {
    if (layer == UINT32_MAX) {
        for (uint32_t il = 0; il < Q4_MAX_LAYERS; il++) g_q4_amp_gs[il] = NULL;
        return 1;
    }
    if (layer >= Q4_MAX_LAYERS) return 0;
    g_q4_amp_gs[layer] = gS ? (float *)gS->ptr : NULL;
    return 1;
}

__global__ static void q4_amp_route_scale_pdl_kernel(float *T, const float *S, const int32_t *sel,
                                                     const float *rw, uint32_t K, uint32_t NU) {
    v41_pdl_wait();
    const uint32_t t = blockIdx.x;
    for (uint32_t k = threadIdx.x; k < K; k += blockDim.x) {
        float u = 1.0f;
        for (uint32_t j = 0; j < NU; j++) {
            const int32_t e = sel[(uint64_t)t * NU + j];
            if (e >= 0) u += rw[(uint64_t)t * NU + j] * S[(uint64_t)(uint32_t)e * K + k];
        }
        T[(uint64_t)t * K + k] *= u;
    }
}

int ds4_gpu_qwen4_amp_route_apply_bf16_tensor(ds4_gpu_tensor *y, const ds4_gpu_tensor *x,
                                              const ds4_gpu_tensor *A16, const ds4_gpu_tensor *B16,
                                              const ds4_gpu_tensor *S, const ds4_gpu_tensor *sel,
                                              const ds4_gpu_tensor *rw, ds4_gpu_tensor *T,
                                              uint32_t n_tok, uint32_t D, uint32_t K,
                                              uint32_t NU, uint32_t NE) {
    if (!y || !x || !A16 || !B16 || !S || !sel || !rw || !T || n_tok == 0 || K == 0 || NU == 0 || (D & 7u))
        return 0;
    if (T->bytes < (uint64_t)n_tok * K * 4u || S->bytes < (uint64_t)NE * K * 4u) return 0;
    cudaStream_t cs = g_cur_stream ? g_cur_stream : cudaStreamPerThread;
    v41_amp_dec_t_bf16_kernel<<<dim3(K, n_tok), 256u, 0, cs>>>(
        (float *)T->ptr, (const float *)x->ptr, (const __nv_bfloat16 *)B16->ptr, n_tok, D, K);
    if (!cuda_ok(cudaGetLastError(), "q4 amp route bf16 T")) return 0;
    q4_amp_route_scale_pdl_kernel<<<n_tok, K < 256u ? K : 256u, 0, cs>>>(
        (float *)T->ptr, (const float *)S->ptr, (const int32_t *)sel->ptr, (const float *)rw->ptr, K, NU);
    if (!cuda_ok(cudaGetLastError(), "q4 amp route bf16 scale")) return 0;
    v41_amp_dec_y_bf16_kernel<<<dim3((D + 7u) / 8u, n_tok), 256u, 0, cs>>>(
        (float *)y->ptr, (const __nv_bfloat16 *)A16->ptr, (const float *)T->ptr, n_tok, D, K);
    return cuda_ok(cudaGetLastError(), "q4 amp route bf16 y");
}

__global__ static void q4_amp_route_bwd_kernel(float *T, float *gT, float *gS, float *g_rw,
                                               const float *S, const int32_t *sel, const float *rw,
                                               uint32_t K, uint32_t NU, uint32_t NE) {
    __shared__ float sh_rw[16][8];
    const uint32_t t = blockIdx.x;
    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u, nw = blockDim.x >> 5;
    float drw[16];
    for (uint32_t j = 0; j < NU; j++) drw[j] = 0.0f;
    for (uint32_t k = tid; k < K; k += blockDim.x) {
        const uint64_t i = (uint64_t)t * K + k;
        float u = 1.0f;
        for (uint32_t j = 0; j < NU; j++) {
            const int32_t e = sel[(uint64_t)t * NU + j];
            if (e >= 0 && (uint32_t)e < NE)
                u += rw[(uint64_t)t * NU + j] * S[(uint64_t)(uint32_t)e * K + k];
        }
        const float t0 = T[i], g1 = gT[i], gc = g1 * t0;
        for (uint32_t j = 0; j < NU; j++) {
            const int32_t e = sel[(uint64_t)t * NU + j];
            if (e >= 0 && (uint32_t)e < NE) {
                const uint64_t si = (uint64_t)(uint32_t)e * K + k;
                if (gS) atomicAdd(gS + si, rw[(uint64_t)t * NU + j] * gc);
                if (g_rw) drw[j] += gc * S[si];
            }
        }
        T[i] = t0 * u;
        gT[i] = g1 * u;
    }
    if (g_rw) {
        for (uint32_t j = 0; j < NU; j++) {
            float v = drw[j];
            for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
            if (lane == 0) sh_rw[j][warp] = v;
        }
        __syncthreads();
        if (tid < NU) {
            float tot = 0.0f;
            for (uint32_t w = 0; w < nw; w++) tot += sh_rw[tid][w];
            g_rw[(uint64_t)t * NU + tid] += tot;
        }
    }
}

int ds4_gpu_qwen4_bwd_amp_route_tensor(ds4_gpu_tensor *gA, ds4_gpu_tensor *gB, ds4_gpu_tensor *gx,
                                       ds4_gpu_tensor *g_rw, const ds4_gpu_tensor *gy,
                                       const ds4_gpu_tensor *x, const ds4_gpu_tensor *A,
                                       const ds4_gpu_tensor *B, const ds4_gpu_tensor *S,
                                       const ds4_gpu_tensor *sel, const ds4_gpu_tensor *rw,
                                       ds4_gpu_tensor *T, ds4_gpu_tensor *gT, uint32_t layer,
                                       uint32_t n_tok, uint32_t D, uint32_t K,
                                       uint32_t NU, uint32_t NE) {
    if (layer >= Q4_MAX_LAYERS || !gA || !gB || !gy || !x || !A || !B || !S || !sel || !rw || !T || !gT ||
        !g_cublas_ready || n_tok == 0 || K == 0 || NU == 0 || NU > 16u) return 0;
    if (S->bytes < (uint64_t)NE * K * 4u) return 0;
    const float one = 1.0f, zero = 0.0f;
    cudaStream_t cs = v41_cublas_stream();
    (void)cublasSetStream(g_cublas, cs);
    cublasStatus_t st = cublasSgemm(g_cublas, CUBLAS_OP_T, CUBLAS_OP_N, (int)K, (int)n_tok, (int)D, &one,
                                    (const float *)B->ptr, (int)D, (const float *)x->ptr, (int)D, &zero, (float *)T->ptr, (int)K);
    if (st == CUBLAS_STATUS_SUCCESS)
        st = cublasSgemm(g_cublas, CUBLAS_OP_T, CUBLAS_OP_N, (int)K, (int)n_tok, (int)D, &one,
                         (const float *)A->ptr, (int)D, (const float *)gy->ptr, (int)D, &zero, (float *)gT->ptr, (int)K);
    if (!cublas_ok(st, "q4 bwd amp route T/gT")) return 0;
    q4_amp_route_bwd_kernel<<<n_tok, 256u, 0, cs>>>(
        (float *)T->ptr, (float *)gT->ptr, g_q4_amp_gs[layer], g_rw ? (float *)g_rw->ptr : NULL,
        (const float *)S->ptr, (const int32_t *)sel->ptr, (const float *)rw->ptr, K, NU, NE);
    if (!cuda_ok(cudaGetLastError(), "q4 bwd amp route mid")) return 0;
    st = cublasSgemm(g_cublas, CUBLAS_OP_N, CUBLAS_OP_T, (int)D, (int)K, (int)n_tok, &one,
                     (const float *)gy->ptr, (int)D, (const float *)T->ptr, (int)K, &one, (float *)gA->ptr, (int)D);
    if (st == CUBLAS_STATUS_SUCCESS)
        st = cublasSgemm(g_cublas, CUBLAS_OP_N, CUBLAS_OP_T, (int)D, (int)K, (int)n_tok, &one,
                         (const float *)x->ptr, (int)D, (const float *)gT->ptr, (int)K, &one, (float *)gB->ptr, (int)D);
    if (st == CUBLAS_STATUS_SUCCESS && gx)
        st = cublasSgemm(g_cublas, CUBLAS_OP_N, CUBLAS_OP_N, (int)D, (int)n_tok, (int)K, &one,
                         (const float *)B->ptr, (int)D, (const float *)gT->ptr, (int)K, &one, (float *)gx->ptr, (int)D);
    return cublas_ok(st, "q4 bwd amp route gA/gB/gx");
}

/* ---- 5. 40-Layer Explicit Router Low-Rank Residual: glog += (xn * B_r^T) * A_r + b_r ---- */
static float         *g_q4_rt_A[Q4_MAX_LAYERS];
static float         *g_q4_rt_B[Q4_MAX_LAYERS];
static float         *g_q4_rt_b[Q4_MAX_LAYERS];
static __nv_bfloat16 *g_q4_rt_A16[Q4_MAX_LAYERS];
static __nv_bfloat16 *g_q4_rt_B16[Q4_MAX_LAYERS];
static uint32_t       g_q4_rt_K[Q4_MAX_LAYERS];
static uint32_t       g_q4_rt_Din[Q4_MAX_LAYERS];
static uint32_t       g_q4_rt_Dout[Q4_MAX_LAYERS];
static uint64_t       g_q4_rt_capA[Q4_MAX_LAYERS];
static uint64_t       g_q4_rt_capB[Q4_MAX_LAYERS];
static uint64_t       g_q4_rt_capb[Q4_MAX_LAYERS];
static uint8_t        g_q4_rt_has16[Q4_MAX_LAYERS];
static float         *g_q4_grt_A[Q4_MAX_LAYERS];
static float         *g_q4_grt_B[Q4_MAX_LAYERS];
static float         *g_q4_grt_b[Q4_MAX_LAYERS];
static v41_scratch    g_q4_rt_T, g_q4_rt_gT;

static int q4_rt_ensure_f32(uint32_t layer, uint64_t nA, uint64_t nB, uint64_t nb) {
    if (g_q4_rt_capA[layer] < nA) {
        if (g_q4_rt_A[layer]) { cudaFree(g_q4_rt_A[layer]); g_q4_rt_A[layer] = NULL; }
        if (g_q4_rt_A16[layer]) { cudaFree(g_q4_rt_A16[layer]); g_q4_rt_A16[layer] = NULL; }
        g_q4_rt_capA[layer] = 0;
        if (cudaMalloc((void **)&g_q4_rt_A[layer], (size_t)nA * 4u) != cudaSuccess) {
            (void)cudaGetLastError(); g_q4_rt_A[layer] = NULL; return 0;
        }
        g_q4_rt_capA[layer] = nA;
    }
    if (g_q4_rt_capB[layer] < nB) {
        if (g_q4_rt_B[layer]) { cudaFree(g_q4_rt_B[layer]); g_q4_rt_B[layer] = NULL; }
        if (g_q4_rt_B16[layer]) { cudaFree(g_q4_rt_B16[layer]); g_q4_rt_B16[layer] = NULL; }
        g_q4_rt_capB[layer] = 0;
        if (cudaMalloc((void **)&g_q4_rt_B[layer], (size_t)nB * 4u) != cudaSuccess) {
            (void)cudaGetLastError(); g_q4_rt_B[layer] = NULL; return 0;
        }
        g_q4_rt_capB[layer] = nB;
    }
    if (g_q4_rt_capb[layer] < nb) {
        if (g_q4_rt_b[layer]) { cudaFree(g_q4_rt_b[layer]); g_q4_rt_b[layer] = NULL; }
        g_q4_rt_capb[layer] = 0;
        if (cudaMalloc((void **)&g_q4_rt_b[layer], (size_t)nb * 4u) != cudaSuccess) {
            (void)cudaGetLastError(); g_q4_rt_b[layer] = NULL; return 0;
        }
        g_q4_rt_capb[layer] = nb;
    }
    return 1;
}

int ds4_gpu_qwen4_set_rt_amp(uint32_t layer, const float *host_A, const float *host_B,
                             const float *host_b, uint32_t in_dim, uint32_t out_dim, uint32_t K) {
    if (layer == UINT32_MAX) {
        for (uint32_t il = 0; il < Q4_MAX_LAYERS; il++) { g_q4_rt_K[il] = 0; g_q4_rt_has16[il] = 0; }
        return 1;
    }
    if (layer >= Q4_MAX_LAYERS) return 0;
    if (!host_A || !host_B || !host_b || K == 0 || in_dim == 0 || out_dim == 0) {
        g_q4_rt_K[layer] = 0; g_q4_rt_has16[layer] = 0; return 1;
    }
    const uint64_t nA = (uint64_t)K * out_dim, nB = (uint64_t)K * in_dim, nb = out_dim;
    if (!q4_rt_ensure_f32(layer, nA, nB, nb)) return 0;
    if (cudaMemcpy(g_q4_rt_A[layer], host_A, (size_t)nA * 4u, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(g_q4_rt_B[layer], host_B, (size_t)nB * 4u, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(g_q4_rt_b[layer], host_b, (size_t)nb * 4u, cudaMemcpyHostToDevice) != cudaSuccess) {
        (void)cudaGetLastError(); return 0;
    }
    g_q4_rt_has16[layer] = 0;
    if (!g_q4_rt_A16[layer]) (void)cudaMalloc((void **)&g_q4_rt_A16[layer], (size_t)g_q4_rt_capA[layer] * 2u);
    if (!g_q4_rt_B16[layer]) (void)cudaMalloc((void **)&g_q4_rt_B16[layer], (size_t)g_q4_rt_capB[layer] * 2u);
    if (g_q4_rt_A16[layer] && g_q4_rt_B16[layer]) {
        uint16_t *a16 = (uint16_t *)malloc((size_t)nA * 2u);
        uint16_t *b16 = (uint16_t *)malloc((size_t)nB * 2u);
        if (a16 && b16) {
            for (uint32_t k = 0; k < K; k++)
                for (uint32_t d = 0; d < out_dim; d++)
                    a16[(uint64_t)d * K + k] = q4_host_f32_to_bf16(host_A[(uint64_t)k * out_dim + d]);
            for (uint64_t i = 0; i < nB; i++) b16[i] = q4_host_f32_to_bf16(host_B[i]);
            if (cudaMemcpy(g_q4_rt_A16[layer], a16, (size_t)nA * 2u, cudaMemcpyHostToDevice) == cudaSuccess &&
                cudaMemcpy(g_q4_rt_B16[layer], b16, (size_t)nB * 2u, cudaMemcpyHostToDevice) == cudaSuccess)
                g_q4_rt_has16[layer] = 1;
        }
        free(a16); free(b16);
    }
    if (!v41_grow(&g_q4_rt_T, (uint64_t)DS4_V41_GEMV_MAX_TOK * K * 4u, "q4 rt T pre")) return 0;
    g_q4_rt_K[layer] = K; g_q4_rt_Din[layer] = in_dim; g_q4_rt_Dout[layer] = out_dim;
    return 1;
}

int ds4_gpu_qwen4_update_rt_amp_tensors(uint32_t layer, const ds4_gpu_tensor *A,
                                        const ds4_gpu_tensor *B, const ds4_gpu_tensor *b,
                                        uint32_t in_dim, uint32_t out_dim, uint32_t K) {
    if (layer >= Q4_MAX_LAYERS) return 0;
    if (!A || !B || !b || K == 0 || in_dim == 0 || out_dim == 0) {
        g_q4_rt_K[layer] = 0; g_q4_rt_has16[layer] = 0; return 1;
    }
    const uint64_t nA = (uint64_t)K * out_dim, nB = (uint64_t)K * in_dim, nb = out_dim;
    if (A->bytes < nA * 4u || B->bytes < nB * 4u || b->bytes < nb * 4u) return 0;
    if (!q4_rt_ensure_f32(layer, nA, nB, nb)) return 0;
    cudaStream_t cs = g_cur_stream ? g_cur_stream : cudaStreamPerThread;
    if (!cuda_ok(cudaMemcpyAsync(g_q4_rt_A[layer], A->ptr, (size_t)nA * 4u, cudaMemcpyDeviceToDevice, cs), "q4 upd rtA") ||
        !cuda_ok(cudaMemcpyAsync(g_q4_rt_B[layer], B->ptr, (size_t)nB * 4u, cudaMemcpyDeviceToDevice, cs), "q4 upd rtB") ||
        !cuda_ok(cudaMemcpyAsync(g_q4_rt_b[layer], b->ptr, (size_t)nb * 4u, cudaMemcpyDeviceToDevice, cs), "q4 upd rtb"))
        return 0;
    g_q4_rt_has16[layer] = 0;
    if (!v41_grow(&g_q4_rt_T, (uint64_t)DS4_V41_GEMV_MAX_TOK * K * 4u, "q4 rt T pre")) return 0;
    g_q4_rt_K[layer] = K; g_q4_rt_Din[layer] = in_dim; g_q4_rt_Dout[layer] = out_dim;
    return 1;
}

__global__ static void q4_rt_amp_dec_y_bf16_kernel(float *y, const __nv_bfloat16 *A16, const float *br,
                                                   const float *T, uint32_t n_tok, uint32_t D, uint32_t K) {
    const uint32_t warp = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    const uint32_t d = blockIdx.x * 8u + warp, t = blockIdx.y;
    const __nv_bfloat16 *ar = (d < D) ? (A16 + (uint64_t)d * K) : NULL;
    v41_pdl_wait();
    __shared__ __align__(16) float sT[512];
    const float *Tr = T + (uint64_t)t * K;
    const float *Tp = (K <= 512u) ? sT : Tr;
    if (K <= 512u && t < n_tok) {
        for (uint32_t k = threadIdx.x; k < K; k += blockDim.x) sT[k] = Tr[k];
        __syncthreads();
    }
    if (t >= n_tok || d >= D) return;
    float acc = 0.0f;
    for (uint32_t k = lane; k < K; k += 32u) acc += Tp[k] * __bfloat162float(ar[k]);
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
    if (lane == 0) {
        const uint64_t idx = (uint64_t)t * D + d;
        y[idx] = v41_bf16r(y[idx] + acc + (br ? br[d] : 0.0f));
    }
}

__global__ static void q4_add_bias_bf16r_kernel(float *y, const float *b, uint32_t n_tok, uint32_t D) {
    const uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (uint64_t)n_tok * D) return;
    const uint32_t d = (uint32_t)(idx % D);
    y[idx] = v41_bf16r(y[idx] + b[d]);
}

int ds4_gpu_qwen4_rt_amp_apply_tensor(ds4_gpu_tensor *glog, const ds4_gpu_tensor *xn, uint32_t layer,
                                      uint32_t n_tok, uint32_t in_dim, uint32_t out_dim, int use_f32) {
    if (layer >= Q4_MAX_LAYERS || g_q4_rt_K[layer] == 0) return 1;
    if (!glog || !xn || n_tok == 0) return 0;
    const uint32_t K = g_q4_rt_K[layer];
    if (g_q4_rt_Din[layer] != in_dim || g_q4_rt_Dout[layer] != out_dim) return 0;
    float *T = (float *)v41_grow(&g_q4_rt_T, (uint64_t)n_tok * K * 4u, "q4 rt T");
    if (!T) return 0;
    if (!use_f32 && g_q4_rt_has16[layer] && n_tok <= DS4_V41_GEMV_MAX_TOK && !(in_dim & 7u) && !(out_dim & 7u)) {
        cudaStream_t cs = g_cur_stream ? g_cur_stream : cudaStreamPerThread;
        v41_amp_dec_t_bf16_kernel<<<dim3(K, n_tok), 256u, 0, cs>>>(
            T, (const float *)xn->ptr, g_q4_rt_B16[layer], n_tok, in_dim, K);
        if (!cuda_ok(cudaGetLastError(), "q4 rt bf16 T")) return 0;
        q4_rt_amp_dec_y_bf16_kernel<<<dim3((out_dim + 7u) / 8u, n_tok), 256u, 0, cs>>>(
            (float *)glog->ptr, g_q4_rt_A16[layer], g_q4_rt_b[layer], T, n_tok, out_dim, K);
        return cuda_ok(cudaGetLastError(), "q4 rt bf16 y");
    }
    if (!g_cublas_ready) return 0;
    const float a1 = 1.0f, b0 = 0.0f, b1 = 1.0f;
    cudaStream_t cs = v41_cublas_stream();
    (void)cublasSetStream(g_cublas, cs);
    cublasStatus_t st = cublasSgemm(g_cublas, CUBLAS_OP_T, CUBLAS_OP_N, (int)K, (int)n_tok, (int)in_dim, &a1,
                                    g_q4_rt_B[layer], (int)in_dim, (const float *)xn->ptr, (int)in_dim, &b0, T, (int)K);
    if (!cublas_ok(st, "q4 rt T=xB")) return 0;
    st = cublasSgemm(g_cublas, CUBLAS_OP_N, CUBLAS_OP_N, (int)out_dim, (int)n_tok, (int)K, &a1,
                     g_q4_rt_A[layer], (int)out_dim, T, (int)K, &b1, (float *)glog->ptr, (int)out_dim);
    if (!cublas_ok(st, "q4 rt y+=TA")) return 0;
    const uint64_t tot = (uint64_t)n_tok * out_dim;
    q4_add_bias_bf16r_kernel<<<(unsigned)((tot + 255ull) / 256ull), 256u, 0, cs>>>(
        (float *)glog->ptr, g_q4_rt_b[layer], n_tok, out_dim);
    return cuda_ok(cudaGetLastError(), "q4 rt bias bf16r");
}

int ds4_gpu_qwen4_bwd_rt_amp_bind(uint32_t layer, ds4_gpu_tensor *gA, ds4_gpu_tensor *gB, ds4_gpu_tensor *gb) {
    if (layer == UINT32_MAX) {
        for (uint32_t il = 0; il < Q4_MAX_LAYERS; il++) { g_q4_grt_A[il] = g_q4_grt_B[il] = g_q4_grt_b[il] = NULL; }
        return 1;
    }
    if (layer >= Q4_MAX_LAYERS) return 0;
    g_q4_grt_A[layer] = gA ? (float *)gA->ptr : NULL;
    g_q4_grt_B[layer] = gB ? (float *)gB->ptr : NULL;
    g_q4_grt_b[layer] = gb ? (float *)gb->ptr : NULL;
    return 1;
}

__global__ static void q4_bwd_bias_sum_kernel(float *gb, const float *gy, uint32_t n_tok, uint32_t D) {
    const uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= D) return;
    float s = 0.0f;
    for (uint32_t t = 0; t < n_tok; t++) s += gy[(uint64_t)t * D + d];
    gb[d] += s;
}

int ds4_gpu_qwen4_bwd_rt_amp_tensor(ds4_gpu_tensor *gx, const ds4_gpu_tensor *g_glog,
                                    const ds4_gpu_tensor *xn, uint32_t layer,
                                    uint32_t n_tok, uint32_t in_dim, uint32_t out_dim) {
    if (layer >= Q4_MAX_LAYERS || g_q4_rt_K[layer] == 0) return 1;
    if (!g_glog || !xn || !g_cublas_ready || n_tok == 0) return 0;
    const uint32_t K = g_q4_rt_K[layer];
    if (g_q4_rt_Din[layer] != in_dim || g_q4_rt_Dout[layer] != out_dim) return 0;
    float *T  = (float *)v41_grow(&g_q4_rt_T,  (uint64_t)n_tok * K * 4u, "q4 bwd rt T");
    float *gT = (float *)v41_grow(&g_q4_rt_gT, (uint64_t)n_tok * K * 4u, "q4 bwd rt gT");
    if (!T || !gT) return 0;
    const float one = 1.0f, zero = 0.0f;
    cudaStream_t cs = v41_cublas_stream();
    (void)cublasSetStream(g_cublas, cs);
    cublasStatus_t st = cublasSgemm(g_cublas, CUBLAS_OP_T, CUBLAS_OP_N, (int)K, (int)n_tok, (int)in_dim, &one,
                                    g_q4_rt_B[layer], (int)in_dim, (const float *)xn->ptr, (int)in_dim, &zero, T, (int)K);
    if (st == CUBLAS_STATUS_SUCCESS)
        st = cublasSgemm(g_cublas, CUBLAS_OP_T, CUBLAS_OP_N, (int)K, (int)n_tok, (int)out_dim, &one,
                         g_q4_rt_A[layer], (int)out_dim, (const float *)g_glog->ptr, (int)out_dim, &zero, gT, (int)K);
    if (st == CUBLAS_STATUS_SUCCESS && g_q4_grt_A[layer])
        st = cublasSgemm(g_cublas, CUBLAS_OP_N, CUBLAS_OP_T, (int)out_dim, (int)K, (int)n_tok, &one,
                         (const float *)g_glog->ptr, (int)out_dim, T, (int)K, &one, g_q4_grt_A[layer], (int)out_dim);
    if (st == CUBLAS_STATUS_SUCCESS && g_q4_grt_B[layer])
        st = cublasSgemm(g_cublas, CUBLAS_OP_N, CUBLAS_OP_T, (int)in_dim, (int)K, (int)n_tok, &one,
                         (const float *)xn->ptr, (int)in_dim, gT, (int)K, &one, g_q4_grt_B[layer], (int)in_dim);
    if (st == CUBLAS_STATUS_SUCCESS && gx)
        st = cublasSgemm(g_cublas, CUBLAS_OP_N, CUBLAS_OP_N, (int)in_dim, (int)n_tok, (int)K, &one,
                         g_q4_rt_B[layer], (int)in_dim, gT, (int)K, &one, (float *)gx->ptr, (int)in_dim);
    if (!cublas_ok(st, "q4 bwd rt")) return 0;
    if (g_q4_grt_b[layer]) {
        q4_bwd_bias_sum_kernel<<<(out_dim + 255u) / 256u, 256u, 0, cs>>>(
            g_q4_grt_b[layer], (const float *)g_glog->ptr, n_tok, out_dim);
        if (!cuda_ok(cudaGetLastError(), "q4 bwd rt bias")) return 0;
    }
    return 1;
}

/* ---- 6. Final Exit Residual before lm_head: xn += xn * dg + (xn * B_e^T) * A_e ---- */
static float         *g_q4_ex_dg, *g_q4_ex_A, *g_q4_ex_B;
static __nv_bfloat16 *g_q4_ex_A16, *g_q4_ex_B16;
static uint32_t       g_q4_ex_on, g_q4_ex_E, g_q4_ex_K, g_q4_ex_has16;
static uint64_t       g_q4_ex_capE, g_q4_ex_capAB;
static float         *g_q4_gex_dg, *g_q4_gex_A, *g_q4_gex_B;
static v41_scratch    g_q4_ex_T, g_q4_ex_gT;

static int q4_ex_ensure(uint32_t embd, uint32_t K) {
    if (g_q4_ex_capE < embd) {
        if (g_q4_ex_dg) { cudaFree(g_q4_ex_dg); g_q4_ex_dg = NULL; }
        g_q4_ex_capE = 0;
        if (cudaMalloc((void **)&g_q4_ex_dg, (size_t)embd * 4u) != cudaSuccess) {
            (void)cudaGetLastError(); g_q4_ex_dg = NULL; return 0;
        }
        g_q4_ex_capE = embd;
    }
    const uint64_t nAB = (uint64_t)K * embd;
    if (nAB > 0 && g_q4_ex_capAB < nAB) {
        if (g_q4_ex_A) { cudaFree(g_q4_ex_A); g_q4_ex_A = NULL; }
        if (g_q4_ex_B) { cudaFree(g_q4_ex_B); g_q4_ex_B = NULL; }
        if (g_q4_ex_A16) { cudaFree(g_q4_ex_A16); g_q4_ex_A16 = NULL; }
        if (g_q4_ex_B16) { cudaFree(g_q4_ex_B16); g_q4_ex_B16 = NULL; }
        g_q4_ex_capAB = 0;
        if (cudaMalloc((void **)&g_q4_ex_A, (size_t)nAB * 4u) != cudaSuccess ||
            cudaMalloc((void **)&g_q4_ex_B, (size_t)nAB * 4u) != cudaSuccess) {
            (void)cudaGetLastError();
            if (g_q4_ex_A) { cudaFree(g_q4_ex_A); g_q4_ex_A = NULL; }
            if (g_q4_ex_B) { cudaFree(g_q4_ex_B); g_q4_ex_B = NULL; }
            return 0;
        }
        g_q4_ex_capAB = nAB;
    }
    return 1;
}

int ds4_gpu_qwen4_set_exit_amp(const float *host_dg, const float *host_A, const float *host_B,
                               uint32_t embd, uint32_t K) {
    if (!host_dg || embd == 0) { g_q4_ex_on = 0; g_q4_ex_has16 = 0; return 1; }
    if (K > 0 && (!host_A || !host_B)) return 0;
    if (!q4_ex_ensure(embd, K)) return 0;
    if (cudaMemcpy(g_q4_ex_dg, host_dg, (size_t)embd * 4u, cudaMemcpyHostToDevice) != cudaSuccess) {
        (void)cudaGetLastError(); return 0;
    }
    g_q4_ex_has16 = 0;
    if (K > 0) {
        const uint64_t nAB = (uint64_t)K * embd;
        if (cudaMemcpy(g_q4_ex_A, host_A, (size_t)nAB * 4u, cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(g_q4_ex_B, host_B, (size_t)nAB * 4u, cudaMemcpyHostToDevice) != cudaSuccess) {
            (void)cudaGetLastError(); return 0;
        }
        if (!g_q4_ex_A16) (void)cudaMalloc((void **)&g_q4_ex_A16, (size_t)g_q4_ex_capAB * 2u);
        if (!g_q4_ex_B16) (void)cudaMalloc((void **)&g_q4_ex_B16, (size_t)g_q4_ex_capAB * 2u);
        if (g_q4_ex_A16 && g_q4_ex_B16) {
            uint16_t *a16 = (uint16_t *)malloc((size_t)nAB * 2u);
            uint16_t *b16 = (uint16_t *)malloc((size_t)nAB * 2u);
            if (a16 && b16) {
                for (uint32_t k = 0; k < K; k++)
                    for (uint32_t d = 0; d < embd; d++)
                        a16[(uint64_t)d * K + k] = q4_host_f32_to_bf16(host_A[(uint64_t)k * embd + d]);
                for (uint64_t i = 0; i < nAB; i++) b16[i] = q4_host_f32_to_bf16(host_B[i]);
                if (cudaMemcpy(g_q4_ex_A16, a16, (size_t)nAB * 2u, cudaMemcpyHostToDevice) == cudaSuccess &&
                    cudaMemcpy(g_q4_ex_B16, b16, (size_t)nAB * 2u, cudaMemcpyHostToDevice) == cudaSuccess)
                    g_q4_ex_has16 = 1;
            }
            free(a16); free(b16);
        }
        if (!v41_grow(&g_q4_ex_T, (uint64_t)DS4_V41_GEMV_MAX_TOK * K * 4u, "q4 ex T pre")) return 0;
    }
    g_q4_ex_E = embd; g_q4_ex_K = K; g_q4_ex_on = 1;
    return 1;
}

int ds4_gpu_qwen4_update_exit_amp_tensors(const ds4_gpu_tensor *dg, const ds4_gpu_tensor *A,
                                          const ds4_gpu_tensor *B, uint32_t embd, uint32_t K) {
    if (!dg || embd == 0) { g_q4_ex_on = 0; g_q4_ex_has16 = 0; return 1; }
    if (K > 0 && (!A || !B)) return 0;
    const uint64_t nAB = (uint64_t)K * embd;
    if (dg->bytes < (uint64_t)embd * 4u || (K > 0 && (A->bytes < nAB * 4u || B->bytes < nAB * 4u))) return 0;
    if (!q4_ex_ensure(embd, K)) return 0;
    cudaStream_t cs = g_cur_stream ? g_cur_stream : cudaStreamPerThread;
    if (!cuda_ok(cudaMemcpyAsync(g_q4_ex_dg, dg->ptr, (size_t)embd * 4u, cudaMemcpyDeviceToDevice, cs), "q4 upd ex dg"))
        return 0;
    if (K > 0) {
        if (!cuda_ok(cudaMemcpyAsync(g_q4_ex_A, A->ptr, (size_t)nAB * 4u, cudaMemcpyDeviceToDevice, cs), "q4 upd ex A") ||
            !cuda_ok(cudaMemcpyAsync(g_q4_ex_B, B->ptr, (size_t)nAB * 4u, cudaMemcpyDeviceToDevice, cs), "q4 upd ex B"))
            return 0;
    }
    g_q4_ex_has16 = 0; g_q4_ex_E = embd; g_q4_ex_K = K; g_q4_ex_on = 1;
    return 1;
}

__global__ static void q4_exit_amp_dec_y_bf16_kernel(float *xn, const float *dg, const __nv_bfloat16 *A16,
                                                     const float *T, uint32_t n_tok, uint32_t D, uint32_t K) {
    const uint32_t warp = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    const uint32_t d = blockIdx.x * 8u + warp, t = blockIdx.y;
    const __nv_bfloat16 *ar = (d < D && A16) ? (A16 + (uint64_t)d * K) : NULL;
    v41_pdl_wait();
    __shared__ __align__(16) float sT[512];
    const float *Tr = (K > 0 && T) ? (T + (uint64_t)t * K) : NULL;
    const float *Tp = (K <= 512u) ? sT : Tr;
    if (K > 0 && K <= 512u && t < n_tok) {
        for (uint32_t k = threadIdx.x; k < K; k += blockDim.x) sT[k] = Tr[k];
        __syncthreads();
    }
    if (t >= n_tok || d >= D) return;
    float acc = 0.0f;
    if (K > 0 && ar) {
        for (uint32_t k = lane; k < K; k += 32u) acc += Tp[k] * __bfloat162float(ar[k]);
        for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
    }
    if (lane == 0) {
        const uint64_t idx = (uint64_t)t * D + d;
        const float xv = xn[idx];
        xn[idx] = xv * (1.0f + dg[d]) + acc;
    }
}

__global__ static void q4_exit_diag_inplace_kernel(float *xn, const float *dg, uint32_t n_tok, uint32_t D) {
    const uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (uint64_t)n_tok * D) return;
    const uint32_t d = (uint32_t)(idx % D);
    xn[idx] *= (1.0f + dg[d]);
}

int ds4_gpu_qwen4_exit_amp_apply_tensor(ds4_gpu_tensor *xn, uint32_t n_tok, uint32_t embd, int use_f32) {
    if (!g_q4_ex_on || n_tok == 0) return 1;
    if (!xn || g_q4_ex_E != embd) return 0;
    const uint32_t K = g_q4_ex_K;
    cudaStream_t cs = g_cur_stream ? g_cur_stream : cudaStreamPerThread;
    if (!use_f32 && n_tok <= DS4_V41_GEMV_MAX_TOK && !(embd & 7u) && (K == 0 || g_q4_ex_has16)) {
        float *T = NULL;
        if (K > 0) {
            T = (float *)v41_grow(&g_q4_ex_T, (uint64_t)n_tok * K * 4u, "q4 ex T");
            if (!T) return 0;
            v41_amp_dec_t_bf16_kernel<<<dim3(K, n_tok), 256u, 0, cs>>>(
                T, (const float *)xn->ptr, g_q4_ex_B16, n_tok, embd, K);
            if (!cuda_ok(cudaGetLastError(), "q4 ex bf16 T")) return 0;
        }
        q4_exit_amp_dec_y_bf16_kernel<<<dim3((embd + 7u) / 8u, n_tok), 256u, 0, cs>>>(
            (float *)xn->ptr, g_q4_ex_dg, g_q4_ex_A16, T, n_tok, embd, K);
        return cuda_ok(cudaGetLastError(), "q4 ex bf16 y");
    }
    float *T = NULL;
    if (K > 0) {
        if (!g_cublas_ready) return 0;
        T = (float *)v41_grow(&g_q4_ex_T, (uint64_t)n_tok * K * 4u, "q4 ex T");
        if (!T) return 0;
        const float a1 = 1.0f, b0 = 0.0f;
        (void)cublasSetStream(g_cublas, v41_cublas_stream());
        cublasStatus_t st = cublasSgemm(g_cublas, CUBLAS_OP_T, CUBLAS_OP_N, (int)K, (int)n_tok, (int)embd, &a1,
                                        g_q4_ex_B, (int)embd, (const float *)xn->ptr, (int)embd, &b0, T, (int)K);
        if (!cublas_ok(st, "q4 ex T=xB")) return 0;
    }
    const uint64_t tot = (uint64_t)n_tok * embd;
    q4_exit_diag_inplace_kernel<<<(unsigned)((tot + 255ull) / 256ull), 256u, 0, v41_cublas_stream()>>>(
        (float *)xn->ptr, g_q4_ex_dg, n_tok, embd);
    if (!cuda_ok(cudaGetLastError(), "q4 ex diag")) return 0;
    if (K > 0) {
        const float a1 = 1.0f, b1 = 1.0f;
        cublasStatus_t st = cublasSgemm(g_cublas, CUBLAS_OP_N, CUBLAS_OP_N, (int)embd, (int)n_tok, (int)K, &a1,
                                        g_q4_ex_A, (int)embd, T, (int)K, &b1, (float *)xn->ptr, (int)embd);
        if (!cublas_ok(st, "q4 ex y+=TA")) return 0;
    }
    return 1;
}

int ds4_gpu_qwen4_bwd_exit_amp_bind(ds4_gpu_tensor *g_dg, ds4_gpu_tensor *gA, ds4_gpu_tensor *gB) {
    g_q4_gex_dg = g_dg ? (float *)g_dg->ptr : NULL;
    g_q4_gex_A  = gA   ? (float *)gA->ptr   : NULL;
    g_q4_gex_B  = gB   ? (float *)gB->ptr   : NULL;
    return 1;
}

__global__ static void q4_bwd_exit_diag_kernel(float *g_xn, float *g_dg, const float *xn_raw,
                                               const float *dg, uint32_t n_tok, uint32_t D) {
    const uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= D) return;
    const float sc = 1.0f + dg[d];
    float acc = 0.0f;
    for (uint32_t t = 0; t < n_tok; t++) {
        const uint64_t idx = (uint64_t)t * D + d;
        const float gy = g_xn[idx];
        acc += gy * xn_raw[idx];
        g_xn[idx] = gy * sc;
    }
    if (g_dg) g_dg[d] += acc;
}

int ds4_gpu_qwen4_bwd_exit_amp_tensor(ds4_gpu_tensor *g_xn, const ds4_gpu_tensor *xn_raw,
                                      uint32_t n_tok, uint32_t embd) {
    if (!g_q4_ex_on || n_tok == 0) return 1;
    if (!g_xn || !xn_raw || g_q4_ex_E != embd) return 0;
    const uint32_t K = g_q4_ex_K;
    cudaStream_t cs = v41_cublas_stream();
    float *T = NULL, *gT = NULL;
    if (K > 0) {
        if (!g_cublas_ready) return 0;
        T  = (float *)v41_grow(&g_q4_ex_T,  (uint64_t)n_tok * K * 4u, "q4 bwd ex T");
        gT = (float *)v41_grow(&g_q4_ex_gT, (uint64_t)n_tok * K * 4u, "q4 bwd ex gT");
        if (!T || !gT) return 0;
        const float one = 1.0f, zero = 0.0f;
        (void)cublasSetStream(g_cublas, cs);
        cublasStatus_t st = cublasSgemm(g_cublas, CUBLAS_OP_T, CUBLAS_OP_N, (int)K, (int)n_tok, (int)embd, &one,
                                        g_q4_ex_B, (int)embd, (const float *)xn_raw->ptr, (int)embd, &zero, T, (int)K);
        if (st == CUBLAS_STATUS_SUCCESS)
            st = cublasSgemm(g_cublas, CUBLAS_OP_T, CUBLAS_OP_N, (int)K, (int)n_tok, (int)embd, &one,
                             g_q4_ex_A, (int)embd, (const float *)g_xn->ptr, (int)embd, &zero, gT, (int)K);
        if (st == CUBLAS_STATUS_SUCCESS && g_q4_gex_A)
            st = cublasSgemm(g_cublas, CUBLAS_OP_N, CUBLAS_OP_T, (int)embd, (int)K, (int)n_tok, &one,
                             (const float *)g_xn->ptr, (int)embd, T, (int)K, &one, g_q4_gex_A, (int)embd);
        if (st == CUBLAS_STATUS_SUCCESS && g_q4_gex_B)
            st = cublasSgemm(g_cublas, CUBLAS_OP_N, CUBLAS_OP_T, (int)embd, (int)K, (int)n_tok, &one,
                             (const float *)xn_raw->ptr, (int)embd, gT, (int)K, &one, g_q4_gex_B, (int)embd);
        if (!cublas_ok(st, "q4 bwd ex AB")) return 0;
    }
    q4_bwd_exit_diag_kernel<<<(embd + 255u) / 256u, 256u, 0, cs>>>(
        (float *)g_xn->ptr, g_q4_gex_dg, (const float *)xn_raw->ptr, g_q4_ex_dg, n_tok, embd);
    if (!cuda_ok(cudaGetLastError(), "q4 bwd ex diag")) return 0;
    if (K > 0) {
        const float one = 1.0f;
        cublasStatus_t st = cublasSgemm(g_cublas, CUBLAS_OP_N, CUBLAS_OP_N, (int)embd, (int)n_tok, (int)K, &one,
                                        g_q4_ex_B, (int)embd, gT, (int)K, &one, (float *)g_xn->ptr, (int)embd);
        if (!cublas_ok(st, "q4 bwd ex gx")) return 0;
    }
    return 1;
}
