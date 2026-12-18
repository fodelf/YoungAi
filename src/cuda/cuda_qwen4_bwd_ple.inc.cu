/* cuda_qwen4_bwd_ple.inc.cu — Qwen4 PLE gate and causal dilated conv1d backward kernels. */

static v41_scratch g_q4_bwd_conv_acc;

__global__ static void q4_bwd_conv_dacc_kernel(float *g_acc, float *g_skip, const float *g_out,
                                               const float *x_in, const float *w, uint32_t ch,
                                               uint32_t dilation, uint32_t kernel, uint32_t n_tok,
                                               int round_in) {
    const uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const uint64_t tot = (uint64_t)n_tok * ch;
    if (idx >= tot) return;
    const uint32_t t = (uint32_t)(idx / ch), c = (uint32_t)(idx % ch);
    const float *wr = w + (uint64_t)c * kernel;
    float acc = 0.0f;
    for (uint32_t k = 0; k < kernel; k++) {
        const int src_t = (int)t - (int)((kernel - 1u - k) * dilation);
        float xv = 0.0f;
        if (src_t >= 0) {
            xv = x_in[(uint64_t)src_t * ch + c];
            if (round_in) xv = v41_bf16r(xv);
        }
        acc += xv * wr[k];
    }
    const float ab = v41_bf16r(acc);
    const float s = 1.0f / (1.0f + expf(-ab));
    const float go = g_out[idx];
    g_acc[idx] = go * s * (1.0f + ab * (1.0f - s));
    if (g_skip) g_skip[idx] = go;
}

__global__ static void q4_bwd_conv_dx_kernel(float *g_in, const float *g_acc, const float *w,
                                             uint32_t ch, uint32_t dilation, uint32_t kernel,
                                             uint32_t n_tok) {
    const uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const uint64_t tot = (uint64_t)n_tok * ch;
    if (idx >= tot) return;
    const uint32_t src_t = (uint32_t)(idx / ch), c = (uint32_t)(idx % ch);
    const float *wr = w + (uint64_t)c * kernel;
    float sum = 0.0f;
    for (uint32_t k = 0; k < kernel; k++) {
        const uint32_t dst_t = src_t + (kernel - 1u - k) * dilation;
        if (dst_t < n_tok) sum += g_acc[(uint64_t)dst_t * ch + c] * wr[k];
    }
    g_in[idx] = sum;
}

static int q4_bwd_conv_silu_impl(float *g_in, float *g_skip, const float *g_out, const float *x_in,
                                 const void *model_map, uint64_t model_size, uint64_t conv_w_off,
                                 uint32_t ch, uint32_t dilation, uint32_t kernel, uint32_t n_tok,
                                 int round_in) {
    if (!g_in || !g_out || !x_in || n_tok == 0 || kernel == 0) return 0;
    const uint64_t wbytes = (uint64_t)ch * kernel * 4u;
    if (conv_w_off > model_size || wbytes > model_size - conv_w_off) return 0;
    const float *w = (const float *)cuda_model_range_ptr(model_map, conv_w_off, wbytes, "q4 bwd conv");
    if (!w) return 0;
    const uint64_t tot = (uint64_t)n_tok * ch;
    float *g_acc = (float *)v41_grow(&g_q4_bwd_conv_acc, tot * 4u, "q4 bwd conv acc");
    if (!g_acc) return 0;
    q4_bwd_conv_dacc_kernel<<<(unsigned)((tot + 255u) / 256u), 256u, 0, g_cur_stream>>>(
        g_acc, g_skip, g_out, x_in, w, ch, dilation, kernel, n_tok, round_in);
    if (!cuda_ok(cudaGetLastError(), "q4 bwd conv dacc")) return 0;
    q4_bwd_conv_dx_kernel<<<(unsigned)((tot + 255u) / 256u), 256u, 0, g_cur_stream>>>(
        g_in, g_acc, w, ch, dilation, kernel, n_tok);
    return cuda_ok(cudaGetLastError(), "q4 bwd conv dx");
}

int ds4_gpu_qwen4_bwd_ple_conv_add_tensor(ds4_gpu_tensor *g_gv, ds4_gpu_tensor *g_gvn,
                                          const ds4_gpu_tensor *g_hc, const ds4_gpu_tensor *gvn,
                                          const void *model_map, uint64_t model_size,
                                          uint64_t conv_w_off, uint32_t ch, uint32_t dilation,
                                          uint32_t kernel, uint32_t n_tok) {
    if (!g_gv || !g_gvn || !g_hc || !gvn) return 0;
    return q4_bwd_conv_silu_impl((float *)g_gvn->ptr, (float *)g_gv->ptr, (const float *)g_hc->ptr,
                                 (const float *)gvn->ptr, model_map, model_size, conv_w_off,
                                 ch, dilation, kernel, n_tok, 0);
}

int ds4_gpu_qwen4_bwd_gdn_conv_silu_tensor(ds4_gpu_tensor *g_in_qkv, const ds4_gpu_tensor *g_out,
                                           const ds4_gpu_tensor *in_qkv, const void *model_map,
                                           uint64_t model_size, uint64_t conv_w_off,
                                           uint32_t ch, uint32_t kernel, uint32_t n_tok) {
    if (!g_in_qkv || !g_out || !in_qkv) return 0;
    return q4_bwd_conv_silu_impl((float *)g_in_qkv->ptr, NULL, (const float *)g_out->ptr,
                                 (const float *)in_qkv->ptr, model_map, model_size, conv_w_off,
                                 ch, 1u, kernel, n_tok, 1);
}

__global__ static void q4_bwd_ple_gate_kernel(float *g_qn, const float *g_gv, const float *kn,
                                              const float *qn, const float *val,
                                              uint32_t n_hc, uint32_t embd) {
    __shared__ float sh[32];
    const uint32_t t = blockIdx.x, c = blockIdx.y;
    const uint64_t row_off = ((uint64_t)t * n_hc + c) * embd;
    const float *kr = kn + row_off, *qr = qn + row_off, *gr = g_gv + row_off;
    const float *vr = val + (uint64_t)t * embd;
    float *gq = g_qn + row_off;
    float dot = 0.0f, gs = 0.0f;
    for (uint32_t d = threadIdx.x; d < embd; d += blockDim.x) {
        dot += v41_bf16r(kr[d] * qr[d]);
        gs += gr[d] * v41_bf16r(vr[d]);
    }
    dot = bwd_block_sum(dot, sh);
    gs = bwd_block_sum(gs, sh);
    const float inv_e = rsqrtf((float)embd);
    const float a = dot * inv_e;
    const float aa = fabsf(a);
    const float g = copysignf(sqrtf(fmaxf(aa, 1.0e-6f)), a);
    const float s = 1.0f / (1.0f + expf(-v41_bf16r(g)));
    const float dg_da = (aa > 1.0e-6f) ? (0.5f / sqrtf(aa)) : 0.0f;
    const float sc = gs * s * (1.0f - s) * dg_da * inv_e;
    for (uint32_t d = threadIdx.x; d < embd; d += blockDim.x) {
        gq[d] = sc * kr[d];
    }
}

int ds4_gpu_qwen4_bwd_ple_gate_tensor(ds4_gpu_tensor *g_qn, const ds4_gpu_tensor *g_gv,
                                      const ds4_gpu_tensor *kn, const ds4_gpu_tensor *qn,
                                      const ds4_gpu_tensor *val, uint32_t n_hc,
                                      uint32_t embd, uint32_t n_tok) {
    if (!g_qn || !g_gv || !kn || !qn || !val || n_tok == 0) return 0;
    q4_bwd_ple_gate_kernel<<<dim3(n_tok, n_hc), 256u, 0, g_cur_stream>>>(
        (float *)g_qn->ptr, (const float *)g_gv->ptr, (const float *)kn->ptr,
        (const float *)qn->ptr, (const float *)val->ptr, n_hc, embd);
    return cuda_ok(cudaGetLastError(), "q4 bwd ple gate");
}
