/* cuda_qwen4_hc.inc.cu — Qwen4 BF16 embedding, group RMSNorm, and Hyper-Connection ops. */

__global__ static void q4_embed_bf16_kernel(float *out, const int32_t *tok, const __nv_bfloat16 *w,
                                            uint32_t n_vocab, uint32_t dim, uint32_t n_tok) {
    const uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const uint64_t tot = (uint64_t)n_tok * dim;
    if (idx >= tot) return;
    const uint32_t t = (uint32_t)(idx / dim), d = (uint32_t)(idx % dim);
    const int32_t tid = tok[t];
    if (tid < 0 || (uint32_t)tid >= n_vocab) { out[idx] = 0.0f; return; }
    out[idx] = __bfloat162float(w[(uint64_t)tid * dim + d]);
}

int ds4_gpu_qwen4_embed_bf16_tensor(ds4_gpu_tensor *out, const ds4_gpu_tensor *tokens,
                                    const void *model_map, uint64_t model_size,
                                    uint64_t weight_offset, uint64_t n_vocab,
                                    uint32_t n_tok, uint64_t dim) {
    if (!out || !tokens || n_tok == 0) return 0;
    const uint64_t wbytes = n_vocab * dim * 2u;
    if (weight_offset > model_size || wbytes > model_size - weight_offset) return 0;
    const __nv_bfloat16 *w = (const __nv_bfloat16 *)cuda_model_range_ptr(model_map, weight_offset, wbytes, "q4 embed bf16");
    if (!w) return 0;
    const uint64_t tot = (uint64_t)n_tok * dim;
    q4_embed_bf16_kernel<<<(unsigned)((tot + 255u) / 256u), 256u, 0, g_cur_stream>>>(
        (float *)out->ptr, (const int32_t *)tokens->ptr, w, (uint32_t)n_vocab, (uint32_t)dim, n_tok);
    return cuda_ok(cudaGetLastError(), "q4 embed bf16");
}

__global__ static void q4_group_rmsnorm_kernel(float *out, const float *x, const float *w,
                                               uint32_t n_groups, uint32_t group_dim,
                                               float eps, int round_bf16) {
    v41_pdl_wait();
    const uint32_t tg = blockIdx.x, g = tg % n_groups;
    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    const float *xr = x + (uint64_t)tg * group_dim, *wr = w + (uint64_t)g * group_dim;
    float *orow = out + (uint64_t)tg * group_dim;
    float ss = 0.0f;
    if ((group_dim & 3u) == 0u) {
        const uint32_t gd4 = group_dim >> 2;
        const float4 *x4 = (const float4 *)xr;
        for (uint32_t d4 = tid; d4 < gd4; d4 += blockDim.x) {
            const float4 v = x4[d4];
            ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        }
    } else {
        for (uint32_t d = tid; d < group_dim; d += blockDim.x) { const float v = xr[d]; ss += v * v; }
    }
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    __shared__ float ws[8];
    if (lane == 0) ws[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        const uint32_t nw = blockDim.x >> 5;
        float tot = (lane < nw) ? ws[lane] : 0.0f;
        for (int o = 4; o > 0; o >>= 1) tot += __shfl_xor_sync(0xffffffffu, tot, o);
        if (lane == 0) ws[0] = rsqrtf(tot / (float)group_dim + eps);
    }
    __syncthreads();
    const float inv = ws[0];
    if ((group_dim & 3u) == 0u) {
        const uint32_t gd4 = group_dim >> 2;
        const float4 *x4 = (const float4 *)xr, *w4 = (const float4 *)wr;
        float4 *o4 = (float4 *)orow;
        for (uint32_t d4 = tid; d4 < gd4; d4 += blockDim.x) {
            const float4 xv = x4[d4], wv = w4[d4];
            float4 y = make_float4((xv.x * inv) * wv.x, (xv.y * inv) * wv.y, (xv.z * inv) * wv.z, (xv.w * inv) * wv.w);
            if (round_bf16) { y.x = v41_bf16r(y.x); y.y = v41_bf16r(y.y); y.z = v41_bf16r(y.z); y.w = v41_bf16r(y.w); }
            o4[d4] = y;
        }
    } else {
        for (uint32_t d = tid; d < group_dim; d += blockDim.x) {
            const float y = (xr[d] * inv) * wr[d];
            orow[d] = round_bf16 ? v41_bf16r(y) : y;
        }
    }
}

int ds4_gpu_qwen4_group_rmsnorm_tensor(ds4_gpu_tensor *out, const ds4_gpu_tensor *x,
                                       const void *model_map, uint64_t model_size,
                                       uint64_t weight_offset, uint32_t n_groups,
                                       uint32_t group_dim, uint32_t n_tok, float eps, int round_bf16) {
    if (!out || !x || n_tok == 0 || n_groups == 0 || group_dim == 0) return 0;
    const uint64_t wbytes = (uint64_t)n_groups * group_dim * 4u;
    if (weight_offset > model_size || wbytes > model_size - weight_offset) return 0;
    const float *w = (const float *)cuda_model_range_ptr(model_map, weight_offset, wbytes, "q4 grprms");
    if (!w) return 0;
    const uint32_t nth = group_dim < 256u ? 128u : 256u;
    q4_group_rmsnorm_kernel<<<n_tok * n_groups, nth, 0, g_cur_stream>>>(
        (float *)out->ptr, (const float *)x->ptr, w, n_groups, group_dim, eps, round_bf16);
    return cuda_ok(cudaGetLastError(), "q4 group rmsnorm");
}

__global__ static void q4_hc_silu_div_kernel(float *m, uint64_t n, float inv) {
    v41_pdl_wait();
    const uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float x = v41_bf16r(v41_bf16r(m[i]) * inv);
    m[i] = v41_bf16r(x / (1.0f + expf(-x)));
}

int ds4_gpu_qwen4_hc_silu_div_tensor(ds4_gpu_tensor *mid, uint64_t n, float div) {
    if (!mid || n == 0 || div == 0.0f) return 0;
    q4_hc_silu_div_kernel<<<(unsigned)((n + 255u) / 256u), 256u, 0, g_cur_stream>>>(
        (float *)mid->ptr, n, 1.0f / div);
    return cuda_ok(cudaGetLastError(), "q4 hc silu div");
}

__global__ static void q4_hc_mix_kernel(float *x_out, const float *hn, const float *up,
                                        uint32_t n_hc, uint32_t embd, uint32_t n_tok) {
    v41_pdl_wait();
    if ((embd & 3u) == 0u) {
        const uint32_t e4 = embd >> 2;
        const uint64_t idx4 = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
        if (idx4 >= (uint64_t)n_tok * e4) return;
        const uint32_t t = (uint32_t)(idx4 / e4), d4 = (uint32_t)(idx4 % e4);
        const uint64_t base4 = (uint64_t)t * n_hc * e4 + d4;
        float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        const float inv_hc = 1.0f / (float)n_hc;
        for (uint32_t c = 0; c < n_hc; c++) {
            const uint64_t off4 = base4 + (uint64_t)c * e4;
            const float4 uv = ((const float4 *)up)[off4], hv = ((const float4 *)hn)[off4];
            const float ux = v41_bf16r(uv.x), uy = v41_bf16r(uv.y), uz = v41_bf16r(uv.z), uw = v41_bf16r(uv.w);
            acc.x += v41_bf16r(v41_bf16r(1.0f / (1.0f + expf(-ux))) * hv.x);
            acc.y += v41_bf16r(v41_bf16r(1.0f / (1.0f + expf(-uy))) * hv.y);
            acc.z += v41_bf16r(v41_bf16r(1.0f / (1.0f + expf(-uz))) * hv.z);
            acc.w += v41_bf16r(v41_bf16r(1.0f / (1.0f + expf(-uw))) * hv.w);
        }
        ((float4 *)x_out)[idx4] = make_float4(v41_bf16r(acc.x * inv_hc), v41_bf16r(acc.y * inv_hc),
                                              v41_bf16r(acc.z * inv_hc), v41_bf16r(acc.w * inv_hc));
        return;
    }
    const uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const uint64_t tot = (uint64_t)n_tok * embd;
    if (idx >= tot) return;
    const uint32_t t = (uint32_t)(idx / embd), d = (uint32_t)(idx % embd);
    const uint64_t base = (uint64_t)t * n_hc * embd + d;
    float acc = 0.0f;
    for (uint32_t c = 0; c < n_hc; c++) {
        const uint64_t off = base + (uint64_t)c * embd;
        const float u = v41_bf16r(up[off]);
        const float m = v41_bf16r(1.0f / (1.0f + expf(-u)));
        acc += v41_bf16r(m * hn[off]);
    }
    x_out[idx] = v41_bf16r(acc / (float)n_hc);
}

int ds4_gpu_qwen4_hc_mix_tensor(ds4_gpu_tensor *x_out, const ds4_gpu_tensor *hn,
                                const ds4_gpu_tensor *up_logits, uint32_t n_hc,
                                uint32_t embd, uint32_t n_tok) {
    if (!x_out || !hn || !up_logits || n_tok == 0) return 0;
    const uint64_t tot = (embd & 3u) ? ((uint64_t)n_tok * embd) : ((uint64_t)n_tok * (embd >> 2));
    const uint32_t nth = (n_tok == 1u && !(embd & 3u)) ? 64u : 256u;
    q4_hc_mix_kernel<<<(unsigned)((tot + nth - 1u) / nth), nth, 0, g_cur_stream>>>(
        (float *)x_out->ptr, (const float *)hn->ptr, (const float *)up_logits->ptr, n_hc, embd, n_tok);
    return cuda_ok(cudaGetLastError(), "q4 hc mix");
}

__global__ static void q4_hc_inject_kernel(float *hc, const float *inj_raw, const float *sub,
                                           uint32_t n_hc, uint32_t embd, uint32_t n_tok) {
    v41_pdl_wait();
    if ((embd & 3u) == 0u) {
        const uint32_t e4 = embd >> 2;
        const uint64_t idx4 = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
        if (idx4 >= (uint64_t)n_tok * n_hc * e4) return;
        const uint32_t tc = (uint32_t)(idx4 / e4), d4 = (uint32_t)(idx4 % e4), t = tc / n_hc;
        const float r = v41_bf16r(v41_bf16r(inj_raw[tc]) / (float)n_hc);
        const float g = v41_bf16r(2.0f / (1.0f + expf(-r)));
        const float4 sv = ((const float4 *)sub)[(uint64_t)t * e4 + d4];
        const float4 hv = ((const float4 *)hc)[idx4];
        ((float4 *)hc)[idx4] = make_float4(
            v41_bf16r(hv.x + v41_bf16r(g * v41_bf16r(sv.x))), v41_bf16r(hv.y + v41_bf16r(g * v41_bf16r(sv.y))),
            v41_bf16r(hv.z + v41_bf16r(g * v41_bf16r(sv.z))), v41_bf16r(hv.w + v41_bf16r(g * v41_bf16r(sv.w))));
        return;
    }
    const uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const uint64_t tot = (uint64_t)n_tok * n_hc * embd;
    if (idx >= tot) return;
    const uint32_t tc = (uint32_t)(idx / embd), d = (uint32_t)(idx % embd);
    const uint32_t t = tc / n_hc;
    const float r = v41_bf16r(v41_bf16r(inj_raw[tc]) / (float)n_hc);
    const float g = v41_bf16r(2.0f / (1.0f + expf(-r)));
    const float s = v41_bf16r(sub[(uint64_t)t * embd + d]);
    hc[idx] = v41_bf16r(hc[idx] + v41_bf16r(g * s));
}

int ds4_gpu_qwen4_hc_inject_tensor(ds4_gpu_tensor *hc, const ds4_gpu_tensor *inj_raw,
                                   const ds4_gpu_tensor *sub, uint32_t n_hc,
                                   uint32_t embd, uint32_t n_tok) {
    if (!hc || !inj_raw || !sub || n_tok == 0) return 0;
    const uint64_t tot = (embd & 3u) ? ((uint64_t)n_tok * n_hc * embd) : ((uint64_t)n_tok * n_hc * (embd >> 2));
    const uint32_t nth = (n_tok == 1u && !(embd & 3u)) ? 64u : 256u;
    q4_hc_inject_kernel<<<(unsigned)((tot + nth - 1u) / nth), nth, 0, g_cur_stream>>>(
        (float *)hc->ptr, (const float *)inj_raw->ptr, (const float *)sub->ptr, n_hc, embd, n_tok);
    return cuda_ok(cudaGetLastError(), "q4 hc inject");
}
