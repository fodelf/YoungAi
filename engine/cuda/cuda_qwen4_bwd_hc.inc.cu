/* cuda_qwen4_bwd_hc.inc.cu — Qwen4 Hyper-Connection & grouped RMSNorm backward kernels. */

__global__ static void q4_bwd_group_rmsnorm_kernel(float *gx, const float *g_out, const float *x,
                                                   const float *w, uint32_t n_groups,
                                                   uint32_t group_dim, float eps, int acc) {
    __shared__ float sh[32];
    const uint32_t tg = blockIdx.x, g = tg % n_groups;
    const float *xr = x + (uint64_t)tg * group_dim;
    const float *gr = g_out + (uint64_t)tg * group_dim;
    const float *wr = w + (uint64_t)g * group_dim;
    float *ox = gx + (uint64_t)tg * group_dim;
    float ss = 0.0f, dot = 0.0f;
    for (uint32_t d = threadIdx.x; d < group_dim; d += blockDim.x) {
        const float xv = xr[d];
        ss += xv * xv;
        dot += wr[d] * gr[d] * xv;
    }
    ss = bwd_block_sum(ss, sh);
    dot = bwd_block_sum(dot, sh);
    const float inv = rsqrtf(ss / (float)group_dim + eps);
    const float c = inv * inv * inv * dot / (float)group_dim;
    for (uint32_t d = threadIdx.x; d < group_dim; d += blockDim.x) {
        const float v = inv * wr[d] * gr[d] - xr[d] * c;
        ox[d] = acc ? (ox[d] + v) : v;
    }
}

int ds4_gpu_qwen4_bwd_group_rmsnorm_tensor(ds4_gpu_tensor *gx, const ds4_gpu_tensor *g_out,
                                           const ds4_gpu_tensor *x, const void *model_map,
                                           uint64_t model_size, uint64_t weight_offset,
                                           uint32_t n_groups, uint32_t group_dim,
                                           uint32_t n_tok, float eps, int accumulate) {
    if (!gx || !g_out || !x || n_tok == 0 || n_groups == 0 || group_dim == 0) return 0;
    const uint64_t wbytes = (uint64_t)n_groups * group_dim * 4u;
    if (weight_offset > model_size || wbytes > model_size - weight_offset) return 0;
    const float *w = (const float *)cuda_model_range_ptr(model_map, weight_offset, wbytes, "q4 bwd grprms");
    if (!w) return 0;
    const uint32_t nth = group_dim < 256u ? 128u : 256u;
    q4_bwd_group_rmsnorm_kernel<<<n_tok * n_groups, nth, 0, g_cur_stream>>>(
        (float *)gx->ptr, (const float *)g_out->ptr, (const float *)x->ptr, w,
        n_groups, group_dim, eps, accumulate);
    return cuda_ok(cudaGetLastError(), "q4 bwd group rmsnorm");
}

__global__ static void q4_bwd_hc_silu_div_kernel(float *gm, const float *mid_raw, uint64_t n, float inv) {
    const uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float x = v41_bf16r(v41_bf16r(mid_raw[i]) * inv);
    const float s = 1.0f / (1.0f + expf(-x));
    gm[i] *= inv * s * (1.0f + x * (1.0f - s));
}

int ds4_gpu_qwen4_bwd_hc_silu_div_tensor(ds4_gpu_tensor *g_mid, const ds4_gpu_tensor *mid_raw,
                                         uint64_t n, float div) {
    if (!g_mid || !mid_raw || n == 0 || div == 0.0f) return 0;
    q4_bwd_hc_silu_div_kernel<<<(unsigned)((n + 255u) / 256u), 256u, 0, g_cur_stream>>>(
        (float *)g_mid->ptr, (const float *)mid_raw->ptr, n, 1.0f / div);
    return cuda_ok(cudaGetLastError(), "q4 bwd hc silu div");
}

__global__ static void q4_bwd_hc_mix_kernel(float *g_hn, float *g_up, const float *g_x,
                                            const float *hn, const float *up, uint32_t n_hc,
                                            uint32_t embd, uint32_t n_tok) {
    const uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const uint64_t tot = (uint64_t)n_tok * embd;
    if (idx >= tot) return;
    const uint32_t t = (uint32_t)(idx / embd), d = (uint32_t)(idx % embd);
    const uint64_t base = (uint64_t)t * n_hc * embd + d;
    const float s = g_x[idx] / (float)n_hc;
    for (uint32_t c = 0; c < n_hc; c++) {
        const uint64_t off = base + (uint64_t)c * embd;
        const float u = v41_bf16r(up[off]);
        const float m = 1.0f / (1.0f + expf(-u));
        const float m_bf = v41_bf16r(m);
        g_hn[off] = s * m_bf;
        g_up[off] = s * hn[off] * m * (1.0f - m);
    }
}

int ds4_gpu_qwen4_bwd_hc_mix_tensor(ds4_gpu_tensor *g_hn, ds4_gpu_tensor *g_up,
                                    const ds4_gpu_tensor *g_x, const ds4_gpu_tensor *hn,
                                    const ds4_gpu_tensor *up_logits, uint32_t n_hc,
                                    uint32_t embd, uint32_t n_tok) {
    if (!g_hn || !g_up || !g_x || !hn || !up_logits || n_tok == 0) return 0;
    const uint64_t tot = (uint64_t)n_tok * embd;
    q4_bwd_hc_mix_kernel<<<(unsigned)((tot + 255u) / 256u), 256u, 0, g_cur_stream>>>(
        (float *)g_hn->ptr, (float *)g_up->ptr, (const float *)g_x->ptr,
        (const float *)hn->ptr, (const float *)up_logits->ptr, n_hc, embd, n_tok);
    return cuda_ok(cudaGetLastError(), "q4 bwd hc mix");
}

#define Q4_BWD_HC_MAX 8u
__global__ static void q4_bwd_hc_inject_kernel(float *g_sub, float *g_inj, const float *g_hc,
                                               const float *inj_raw, const float *sub,
                                               uint32_t n_hc, uint32_t embd) {
    __shared__ float sh[32];
    const uint32_t t = blockIdx.x;
    float g_arr[Q4_BWD_HC_MAX], dg_dr[Q4_BWD_HC_MAX], acc[Q4_BWD_HC_MAX];
    for (uint32_t c = 0; c < n_hc; c++) {
        const float r = v41_bf16r(v41_bf16r(inj_raw[(uint64_t)t * n_hc + c]) / (float)n_hc);
        const float sig = 1.0f / (1.0f + expf(-r));
        g_arr[c] = v41_bf16r(2.0f * sig);
        dg_dr[c] = (2.0f / (float)n_hc) * sig * (1.0f - sig);
        acc[c] = 0.0f;
    }
    const uint64_t sbase = (uint64_t)t * embd;
    for (uint32_t d = threadIdx.x; d < embd; d += blockDim.x) {
        const float sv = v41_bf16r(sub[sbase + d]);
        float gs = 0.0f;
        for (uint32_t c = 0; c < n_hc; c++) {
            const float go = g_hc[((uint64_t)t * n_hc + c) * embd + d];
            gs += g_arr[c] * go;
            acc[c] += go * sv;
        }
        g_sub[sbase + d] = gs;
    }
    for (uint32_t c = 0; c < n_hc; c++) {
        const float dot = bwd_block_sum(acc[c], sh);
        if (threadIdx.x == 0) g_inj[(uint64_t)t * n_hc + c] = dot * dg_dr[c];
    }
}

int ds4_gpu_qwen4_bwd_hc_inject_tensor(ds4_gpu_tensor *g_sub, ds4_gpu_tensor *g_inj_raw,
                                       const ds4_gpu_tensor *g_hc, const ds4_gpu_tensor *inj_raw,
                                       const ds4_gpu_tensor *sub, uint32_t n_hc,
                                       uint32_t embd, uint32_t n_tok) {
    if (!g_sub || !g_inj_raw || !g_hc || !inj_raw || !sub || n_tok == 0 || n_hc > Q4_BWD_HC_MAX) return 0;
    q4_bwd_hc_inject_kernel<<<n_tok, 256u, 0, g_cur_stream>>>(
        (float *)g_sub->ptr, (float *)g_inj_raw->ptr, (const float *)g_hc->ptr,
        (const float *)inj_raw->ptr, (const float *)sub->ptr, n_hc, embd);
    return cuda_ok(cudaGetLastError(), "q4 bwd hc inject");
}
