/* cuda_qwen4_ple.inc.cu — Qwen4 Per-Layer Embedding (PLE) gating and dilated conv1d kernels. */

static v41_scratch g_q4_ple_htmp;

__global__ static void q4_ple_gate_kernel(float *gv, const float *kn, const float *qn,
                                          const float *val, uint32_t n_hc, uint32_t embd) {
    const uint32_t t = blockIdx.x, c = blockIdx.y;
    const float *kr = kn + ((uint64_t)t * n_hc + c) * embd;
    const float *qr = qn + ((uint64_t)t * n_hc + c) * embd;
    const float *vr = val + (uint64_t)t * embd;
    float *orow = gv + ((uint64_t)t * n_hc + c) * embd;
    __shared__ float sdot[256];
    float dot = 0.0f;
    for (uint32_t d = threadIdx.x; d < embd; d += blockDim.x) dot += v41_bf16r(kr[d] * qr[d]);
    sdot[threadIdx.x] = dot;
    __syncthreads();
    for (uint32_t off = blockDim.x >> 1; off > 0; off >>= 1) {
        if (threadIdx.x < off) sdot[threadIdx.x] += sdot[threadIdx.x + off];
        __syncthreads();
    }
    __shared__ float ssig;
    if (threadIdx.x == 0) {
        float g = sdot[0] * rsqrtf((float)embd);
        g = copysignf(sqrtf(fmaxf(fabsf(g), 1.0e-6f)), g);
        g = v41_bf16r(g);
        ssig = v41_bf16r(1.0f / (1.0f + expf(-g)));
    }
    __syncthreads();
    const float s = ssig;
    for (uint32_t d = threadIdx.x; d < embd; d += blockDim.x) {
        orow[d] = v41_bf16r(s * v41_bf16r(vr[d]));
    }
}

int ds4_gpu_qwen4_ple_gate_tensor(ds4_gpu_tensor *gv, const ds4_gpu_tensor *kn,
                                  const ds4_gpu_tensor *qn, const ds4_gpu_tensor *val,
                                  uint32_t n_hc, uint32_t embd, uint32_t n_tok) {
    if (!gv || !kn || !qn || !val || n_tok == 0) return 0;
    const dim3 grid(n_tok, n_hc);
    q4_ple_gate_kernel<<<grid, 256u, 0, g_cur_stream>>>(
        (float *)gv->ptr, (const float *)kn->ptr, (const float *)qn->ptr,
        (const float *)val->ptr, n_hc, embd);
    return cuda_ok(cudaGetLastError(), "q4 ple gate");
}

__global__ static void q4_ple_conv_add_kernel(float *hc, const float *hist, const float *gvn,
                                              const float *gv, const float *w, uint32_t ch,
                                              uint32_t dilation, uint32_t kernel, uint32_t n_tok) {
    const uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const uint64_t tot = (uint64_t)n_tok * ch;
    if (idx >= tot) return;
    const uint32_t t = (uint32_t)(idx / ch), c = (uint32_t)(idx % ch);
    const uint32_t hlen = (kernel - 1u) * dilation;
    const float *wr = w + (uint64_t)c * kernel;
    float acc = 0.0f;
    for (uint32_t k = 0; k < kernel; k++) {
        const int src_t = (int)t - (int)((kernel - 1u - k) * dilation);
        const float xv = src_t < 0
            ? hist[(uint64_t)(hlen + (uint32_t)src_t) * ch + c]
            : gvn[(uint64_t)src_t * ch + c];
        acc += xv * wr[k];
    }
    const float ab = v41_bf16r(acc);
    const float act = v41_bf16r(ab / (1.0f + expf(-ab)));
    hc[idx] = v41_bf16r(hc[idx] + v41_bf16r(gv[idx] + act));
}

__global__ static void q4_conv_hist_shift_kernel(float *hist, const float *src,
                                                 uint32_t hlen, uint32_t ch, uint32_t n_tok) {
    const uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const uint64_t tot = (uint64_t)hlen * ch;
    if (idx >= tot) return;
    const uint32_t r = (uint32_t)(idx / ch), c = (uint32_t)(idx % ch);
    const int sidx = (int)r + (int)n_tok - (int)hlen;
    hist[idx] = src[(uint64_t)sidx * ch + c];
}

__global__ static void q4_conv_hist_shift_small_kernel(float *hist, const float *src,
                                                       uint32_t hlen, uint32_t ch, uint32_t n_tok) {
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= ch) return;
    float prev[16];
    for (uint32_t r = 0; r < hlen; r++) prev[r] = hist[(uint64_t)r * ch + c];
    for (uint32_t r = 0; r < hlen; r++) {
        const uint32_t s = r + n_tok;
        hist[(uint64_t)r * ch + c] = (s < hlen) ? prev[s] : src[(uint64_t)(s - hlen) * ch + c];
    }
}

int ds4_gpu_qwen4_ple_conv_add_tensor(ds4_gpu_tensor *hc, ds4_gpu_tensor *hist,
                                      const ds4_gpu_tensor *gvn, const ds4_gpu_tensor *gv,
                                      const void *model_map, uint64_t model_size,
                                      uint64_t conv_w_off, uint32_t ch, uint32_t dilation,
                                      uint32_t kernel, uint32_t n_tok) {
    if (!hc || !hist || !gvn || !gv || n_tok == 0) return 0;
    const uint64_t wbytes = (uint64_t)ch * kernel * 4u;
    if (conv_w_off > model_size || wbytes > model_size - conv_w_off) return 0;
    const float *w = (const float *)cuda_model_range_ptr(model_map, conv_w_off, wbytes, "q4 ple conv");
    if (!w) return 0;
    const uint32_t hlen = (kernel - 1u) * dilation;
    if (hlen > 16u) return 0;
    const uint64_t tot = (uint64_t)n_tok * ch;
    q4_ple_conv_add_kernel<<<(unsigned)((tot + 255u) / 256u), 256u, 0, g_cur_stream>>>(
        (float *)hc->ptr, (const float *)hist->ptr, (const float *)gvn->ptr,
        (const float *)gv->ptr, w, ch, dilation, kernel, n_tok);
    if (!cuda_ok(cudaGetLastError(), "q4 ple conv add")) return 0;
    if (n_tok < hlen) {
        q4_conv_hist_shift_small_kernel<<<(ch + 255u) / 256u, 256u, 0, g_cur_stream>>>(
            (float *)hist->ptr, (const float *)gvn->ptr, hlen, ch, n_tok);
    } else {
        const uint64_t htot = (uint64_t)hlen * ch;
        q4_conv_hist_shift_kernel<<<(unsigned)((htot + 255u) / 256u), 256u, 0, g_cur_stream>>>(
            (float *)hist->ptr, (const float *)gvn->ptr, hlen, ch, n_tok);
    }
    return cuda_ok(cudaGetLastError(), "q4 ple hist");
}
