/* cuda_qwen4_bwd_moe.inc.cu — Qwen4 router (softmax + frozen replay) & shared gate backward. */

__global__ static void q4_router_fixed_kernel(float *weights, const int32_t *sel, const float *logits,
                                              uint32_t n_tok, uint32_t n_expert, uint32_t k_used) {
    const uint32_t t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n_tok) return;
    float vv[16], mx = -INFINITY;
    for (uint32_t k = 0; k < k_used; k++) {
        const int32_t e = sel[(uint64_t)t * k_used + k];
        const float v = (e >= 0 && (uint32_t)e < n_expert) ? v41_bf16r(logits[(uint64_t)t * n_expert + e]) : -INFINITY;
        vv[k] = v;
        if (v > mx) mx = v;
    }
    float sm = 0.0f;
    for (uint32_t k = 0; k < k_used; k++) { vv[k] = (vv[k] > -INFINITY) ? expf(vv[k] - mx) : 0.0f; sm += vv[k]; }
    const float inv = sm > 0.0f ? (1.0f / sm) : 0.0f;
    for (uint32_t k = 0; k < k_used; k++) weights[(uint64_t)t * k_used + k] = v41_bf16r(vv[k] * inv);
}

int ds4_gpu_qwen4_router_fixed_tensor(ds4_gpu_tensor *weights, const ds4_gpu_tensor *sel,
                                      const ds4_gpu_tensor *logits, uint32_t n_tok,
                                      uint32_t n_expert, uint32_t k_used) {
    if (!weights || !sel || !logits || k_used > 16u || n_tok == 0) return 0;
    q4_router_fixed_kernel<<<(n_tok + 127u) / 128u, 128u, 0, g_cur_stream>>>(
        (float *)weights->ptr, (const int32_t *)sel->ptr, (const float *)logits->ptr,
        n_tok, n_expert, k_used);
    return cuda_ok(cudaGetLastError(), "q4 router fixed");
}

__global__ static void q4_bwd_router_kernel(float *g_logits, const float *g_rw, const int32_t *sel,
                                            const float *rw, uint32_t n_expert, uint32_t k_used) {
    const uint32_t t = blockIdx.x;
    float *gr = g_logits + (uint64_t)t * n_expert;
    for (uint32_t e = threadIdx.x; e < n_expert; e += blockDim.x) gr[e] = 0.0f;
    __syncthreads();
    if (threadIdx.x != 0) return;
    float dot = 0.0f;
    for (uint32_t k = 0; k < k_used; k++) dot += rw[(uint64_t)t * k_used + k] * g_rw[(uint64_t)t * k_used + k];
    for (uint32_t k = 0; k < k_used; k++) {
        const int32_t e = sel[(uint64_t)t * k_used + k];
        if (e >= 0 && (uint32_t)e < n_expert) {
            const float w = rw[(uint64_t)t * k_used + k];
            gr[e] += w * (g_rw[(uint64_t)t * k_used + k] - dot);
        }
    }
}

int ds4_gpu_qwen4_bwd_router_tensor(ds4_gpu_tensor *g_logits, const ds4_gpu_tensor *g_rw,
                                    const ds4_gpu_tensor *sel, const ds4_gpu_tensor *rw,
                                    uint32_t n_tok, uint32_t n_expert, uint32_t k_used) {
    if (!g_logits || !g_rw || !sel || !rw || n_tok == 0) return 0;
    q4_bwd_router_kernel<<<n_tok, 128u, 0, g_cur_stream>>>(
        (float *)g_logits->ptr, (const float *)g_rw->ptr, (const int32_t *)sel->ptr,
        (const float *)rw->ptr, n_expert, k_used);
    return cuda_ok(cudaGetLastError(), "q4 bwd router");
}

__global__ static void q4_bwd_shexp_add_kernel(float *g_sh_o_raw, float *g_sh_s,
                                               const float *g_y, const float *sg,
                                               const float *sh_o_raw, uint32_t embd) {
    __shared__ float sh[32];
    const uint32_t t = blockIdx.x;
    const float g = 1.0f / (1.0f + expf(-v41_bf16r(sg[t])));
    const uint64_t base = (uint64_t)t * embd;
    float dot = 0.0f;
    for (uint32_t d = threadIdx.x; d < embd; d += blockDim.x) {
        const uint64_t idx = base + d;
        const float gy = g_y[idx];
        g_sh_o_raw[idx] = g * gy;
        dot += gy * v41_bf16r(sh_o_raw[idx]);
    }
    dot = bwd_block_sum(dot, sh);
    if (threadIdx.x == 0) g_sh_s[t] = dot * g * (1.0f - g);
}

int ds4_gpu_qwen4_bwd_shexp_add_tensor(ds4_gpu_tensor *g_sh_o_raw, ds4_gpu_tensor *g_sh_s,
                                       const ds4_gpu_tensor *g_y, const ds4_gpu_tensor *sg,
                                       const ds4_gpu_tensor *sh_o_raw, uint32_t n_tok,
                                       uint32_t embd) {
    if (!g_sh_o_raw || !g_sh_s || !g_y || !sg || !sh_o_raw || n_tok == 0) return 0;
    q4_bwd_shexp_add_kernel<<<n_tok, 256u, 0, g_cur_stream>>>(
        (float *)g_sh_o_raw->ptr, (float *)g_sh_s->ptr, (const float *)g_y->ptr,
        (const float *)sg->ptr, (const float *)sh_o_raw->ptr, embd);
    return cuda_ok(cudaGetLastError(), "q4 bwd shexp add");
}

/* ---- Qwen4 统一反修 A+B: 40 层逐专家 W_down 行增益 gr 端到端梯度与设备更新 ---- */
static float *g_q4_ggr[Q4_MAX_LAYERS];

int ds4_gpu_qwen4_bwd_gr_bind(uint32_t layer, ds4_gpu_tensor *g_gr) {
    if (layer == UINT32_MAX) {
        for (uint32_t il = 0; il < Q4_MAX_LAYERS; il++) g_q4_ggr[il] = NULL;
        return 1;
    }
    if (layer >= Q4_MAX_LAYERS) return 0;
    g_q4_ggr[layer] = g_gr ? (float *)g_gr->ptr : NULL;
    return 1;
}

template <typename TO>
__global__ static void q4_vq4_bwd_gr_acc_kernel(float *g_gr, const float *gy, const float *rw, const TO *O,
                                                const int32_t *sel, const int32_t *pair, const uint32_t *d_nv,
                                                const float *gr_all, uint32_t K, uint32_t D) {
    const uint32_t r = blockIdx.x;
    if (d_nv && r >= *d_nv) return;
    const int32_t p = pair[r];
    const int32_t e = sel[p];
    if (e < 0) return;
    const uint32_t t = (uint32_t)p / K;
    const float w = rw[p];
    const float *g = gy + (uint64_t)t * D;
    const TO *o = O + (uint64_t)r * D;
    const uint64_t eoff = (uint64_t)(uint32_t)e * D;
    for (uint32_t d = threadIdx.x; d < D; d += blockDim.x) {
        const float s = gr_all ? gr_all[eoff + d] : 1.0f;
        if (fabsf(s) > 1e-4f) {
            const float ov = sizeof(TO) == 2u ? __bfloat162float(*(const __nv_bfloat16 *)(o + d)) : *(const float *)(o + d);
            atomicAdd(g_gr + eoff + d, (w * g[d] * ov) / s);
        }
    }
}

int ds4_gpu_v41_update_gr_tensor(uint32_t layer, const ds4_gpu_tensor *gr, uint32_t n_expert, uint32_t out_dim) {
    if (layer >= 64u || !gr || n_expert == 0 || out_dim == 0) return 0;
    const size_t nb = (size_t)n_expert * out_dim * 4u;
    if (gr->bytes < nb) return 0;
    if (!g_v41_gr[layer] && cudaMalloc((void **)&g_v41_gr[layer], nb) != cudaSuccess) {
        (void)cudaGetLastError(); g_v41_gr[layer] = NULL; return 0;
    }
    cudaStream_t cs = g_cur_stream ? g_cur_stream : cudaStreamPerThread;
    return cuda_ok(cudaMemcpyAsync(g_v41_gr[layer], gr->ptr, nb, cudaMemcpyDeviceToDevice, cs), "v41 update gr d2d");
}

__global__ static void bwd_clamp_pull_kernel(float *p, const float *p0, uint64_t n, float wd, float lo, float hi) {
    const uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = p[i];
    if (wd > 0.0f) v -= wd * (v - (p0 ? p0[i] : 0.0f));
    if (v < lo) v = lo;
    if (v > hi) v = hi;
    p[i] = v;
}

int ds4_gpu_bwd_clamp_pull_tensor(ds4_gpu_tensor *p, const ds4_gpu_tensor *p0, uint64_t n, float wd, float lo, float hi) {
    if (!p || n == 0 || lo > hi) return 0;
    cudaStream_t cs = g_cur_stream ? g_cur_stream : cudaStreamPerThread;
    bwd_clamp_pull_kernel<<<(unsigned)((n + 255ull) / 256ull), 256u, 0, cs>>>(
        (float *)p->ptr, p0 ? (const float *)p0->ptr : NULL, n, wd, lo, hi);
    return cuda_ok(cudaGetLastError(), "bwd clamp pull");
}
