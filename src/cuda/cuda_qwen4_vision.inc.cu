/* cuda_qwen4_vision.inc.cu — Qwen4 vision kernels & shared 3D interleaved M-RoPE device helpers. */

__device__ __forceinline__ static int32_t q4_mrope_pos(
    uint32_t kv_pos, uint32_t pair, const int32_t *mrope_pos, uint32_t mrope_len, int32_t rope_delta) {
    if (mrope_pos && kv_pos < mrope_len) {
        const uint32_t axis = (pair < 32u) ? (pair % 3u) : 0u;
        return mrope_pos[(size_t)kv_pos * 3u + axis];
    }
    return (int32_t)kv_pos + rope_delta;
}

__device__ __forceinline__ static float q4_mrope_rot(
    const float *sx, uint32_t d, uint32_t n_rot, uint32_t kv_pos, float theta,
    const int32_t *mrope_pos, uint32_t mrope_len, int32_t rope_delta) {
    const uint32_t half_rot = n_rot >> 1;
    float r = sx[d];
    if (d < half_rot) {
        const int32_t p = q4_mrope_pos(kv_pos, d, mrope_pos, mrope_len, rope_delta);
        const float ang = (float)p * powf(theta, -2.0f * (float)d / (float)n_rot);
        const float c = v41_bf16r(cosf(ang)), s = v41_bf16r(sinf(ang));
        r = v41_bf16r(v41_bf16r(sx[d] * c) - v41_bf16r(sx[d + half_rot] * s));
    } else if (d < n_rot) {
        const uint32_t pair = d - half_rot;
        const int32_t p = q4_mrope_pos(kv_pos, pair, mrope_pos, mrope_len, rope_delta);
        const float ang = (float)p * powf(theta, -2.0f * (float)pair / (float)n_rot);
        const float c = v41_bf16r(cosf(ang)), s = v41_bf16r(sinf(ang));
        r = v41_bf16r(v41_bf16r(sx[d] * c) + v41_bf16r(sx[pair] * s));
    }
    return r;
}

__global__ static void q4_layer_norm_dev_kernel(float *out, const float *x, const float *w, const float *b,
                                                uint32_t dim, float eps) {
    v41_pdl_wait();
    __shared__ float sm[256], sv[256];
    const uint32_t t = blockIdx.x, tid = threadIdx.x;
    const float *xr = x + (uint64_t)t * dim;
    float *orow = out + (uint64_t)t * dim;
    float ls = 0.0f;
    for (uint32_t d = tid; d < dim; d += blockDim.x) ls += xr[d];
    sm[tid] = ls;
    __syncthreads();
    for (uint32_t o = 128u; o > 0u; o >>= 1) {
        if (tid < o) sm[tid] += sm[tid + o];
        __syncthreads();
    }
    const float mu = sm[0] / (float)dim;
    float lv = 0.0f;
    for (uint32_t d = tid; d < dim; d += blockDim.x) {
        const float dv = xr[d] - mu;
        lv += dv * dv;
    }
    sv[tid] = lv;
    __syncthreads();
    for (uint32_t o = 128u; o > 0u; o >>= 1) {
        if (tid < o) sv[tid] += sv[tid + o];
        __syncthreads();
    }
    const float inv = rsqrtf(sv[0] / (float)dim + eps);
    for (uint32_t d = tid; d < dim; d += blockDim.x) {
        const float y = (xr[d] - mu) * inv * w[d] + (b ? b[d] : 0.0f);
        orow[d] = v41_bf16r(y);
    }
}

int ds4_gpu_qwen4_layer_norm_dev_tensor(ds4_gpu_tensor *out, const ds4_gpu_tensor *x,
                                        const ds4_gpu_tensor *w, const ds4_gpu_tensor *b,
                                        uint32_t dim, uint32_t n_tok, float eps) {
    if (!out || !x || !w || !dim || !n_tok || w->bytes < (uint64_t)dim * 4u) return 0;
    if (b && b->bytes < (uint64_t)dim * 4u) return 0;
    q4_layer_norm_dev_kernel<<<n_tok, 256u, 0, g_cur_stream>>>(
        (float *)out->ptr, (const float *)x->ptr, (const float *)w->ptr,
        b ? (const float *)b->ptr : NULL, dim, eps);
    return cuda_ok(cudaGetLastError(), "q4 vision layer norm");
}

__global__ static void q4_gelu_tanh_kernel(float *x, uint64_t n) {
    v41_pdl_wait();
    const uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float v = x[i];
    const float z = fminf(fmaxf(0.7978845608028654f * (v + 0.044715f * v * v * v), -15.0f), 15.0f);
    x[i] = v41_bf16r(0.5f * v * (1.0f + tanhf(z)));
}

int ds4_gpu_qwen4_gelu_tanh_tensor(ds4_gpu_tensor *x, uint64_t n) {
    if (!x || !n) return 0;
    q4_gelu_tanh_kernel<<<(unsigned)((n + 255u) / 256u), 256u, 0, g_cur_stream>>>((float *)x->ptr, n);
    return cuda_ok(cudaGetLastError(), "q4 vision gelu tanh");
}

__global__ static void q4_vis_pos_embed_add_kernel(float *x, const __nv_bfloat16 *pos_tbl,
                                                   uint32_t n_h, uint32_t n_w, uint32_t dim,
                                                   uint32_t base_grid, uint32_t merge) {
    v41_pdl_wait();
    const uint64_t total = (uint64_t)n_h * n_w * dim;
    const uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const uint32_t d = (uint32_t)(i % dim), t = (uint32_t)(i / dim);
    const uint32_t blocks_w = n_w / merge, m2 = merge * merge;
    const uint32_t in_col = t % merge, in_row = (t / merge) % merge;
    const uint32_t block_col = (t / m2) % blocks_w, block_row = t / (m2 * blocks_w);
    const uint32_t row = block_row * merge + in_row, col = block_col * merge + in_col;

    const float srch = (n_h > 1u) ? ((float)row * (float)(base_grid - 1u) / (float)(n_h - 1u)) : 0.0f;
    const float srcw = (n_w > 1u) ? ((float)col * (float)(base_grid - 1u) / (float)(n_w - 1u)) : 0.0f;
    uint32_t h0 = (uint32_t)floorf(srch), w0 = (uint32_t)floorf(srcw);
    if (h0 >= base_grid) h0 = base_grid - 1u;
    if (w0 >= base_grid) w0 = base_grid - 1u;
    const uint32_t h1 = (h0 + 1u < base_grid) ? (h0 + 1u) : (base_grid - 1u);
    const uint32_t w1 = (w0 + 1u < base_grid) ? (w0 + 1u) : (base_grid - 1u);
    const float dh = srch - (float)h0, dw = srcw - (float)w0;
    const float wh1 = fmaxf(0.0f, dh), wh0 = fmaxf(0.0f, 1.0f - dh);
    const float ww1 = fmaxf(0.0f, dw), ww0 = fmaxf(0.0f, 1.0f - dw);

    const float p00 = __bfloat162float(pos_tbl[((uint64_t)h0 * base_grid + w0) * dim + d]);
    const float p01 = __bfloat162float(pos_tbl[((uint64_t)h0 * base_grid + w1) * dim + d]);
    const float p10 = __bfloat162float(pos_tbl[((uint64_t)h1 * base_grid + w0) * dim + d]);
    const float p11 = __bfloat162float(pos_tbl[((uint64_t)h1 * base_grid + w1) * dim + d]);
    const float pe = wh0 * ww0 * p00 + wh0 * ww1 * p01 + wh1 * ww0 * p10 + wh1 * ww1 * p11;
    x[i] = v41_bf16r(x[i] + v41_bf16r(pe));
}

int ds4_gpu_qwen4_vis_pos_embed_add_tensor(ds4_gpu_tensor *x, const ds4_gpu_tensor *pos_tbl,
                                           uint32_t n_h, uint32_t n_w, uint32_t dim,
                                           uint32_t base_grid, uint32_t merge) {
    if (!x || !pos_tbl || !n_h || !n_w || !dim || !base_grid || !merge) return 0;
    if ((n_w % merge) != 0u || pos_tbl->bytes < (uint64_t)base_grid * base_grid * dim * 2u) return 0;
    const uint64_t total = (uint64_t)n_h * n_w * dim;
    q4_vis_pos_embed_add_kernel<<<(unsigned)((total + 255u) / 256u), 256u, 0, g_cur_stream>>>(
        (float *)x->ptr, (const __nv_bfloat16 *)pos_tbl->ptr, n_h, n_w, dim, base_grid, merge);
    return cuda_ok(cudaGetLastError(), "q4 vision pos embed");
}

__global__ static void q4_vis_rope_kernel(float *qkv, uint32_t n_tok, uint32_t n_w, uint32_t n_head,
                                          uint32_t head_dim, uint32_t merge, float theta) {
    v41_pdl_wait();
    const uint32_t rd = head_dim >> 1, nf = rd >> 1;
    const uint64_t total = (uint64_t)n_tok * n_head * rd;
    const uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const uint32_t j = (uint32_t)(i % rd), h = (uint32_t)((i / rd) % n_head);
    const uint32_t t = (uint32_t)(i / ((uint64_t)rd * n_head));
    const uint32_t blocks_w = n_w / merge, m2 = merge * merge;
    const uint32_t in_col = t % merge, in_row = (t / merge) % merge;
    const uint32_t block_col = (t / m2) % blocks_w, block_row = t / (m2 * blocks_w);
    const uint32_t row = block_row * merge + in_row, col = block_col * merge + in_col;
    const uint32_t fi = (j < nf) ? j : (j - nf);
    const float pos = (j < nf) ? (float)row : (float)col;
    const float inv = 1.0f / powf(theta, (float)(2u * fi) / (float)rd);
    const float ang = pos * inv, c = cosf(ang), s = sinf(ang);
    const uint64_t row_off = (uint64_t)t * 3u * n_head * head_dim;
    #pragma unroll
    for (uint32_t part = 0u; part < 2u; part++) {
        float *b = qkv + row_off + (uint64_t)part * n_head * head_dim + (uint64_t)h * head_dim;
        const float x1 = b[j], x2 = b[j + rd];
        b[j] = v41_bf16r(x1 * c - x2 * s);
        b[j + rd] = v41_bf16r(x2 * c + x1 * s);
    }
}

int ds4_gpu_qwen4_vis_rope_tensor(ds4_gpu_tensor *qkv, uint32_t n_tok, uint32_t n_w,
                                  uint32_t n_head, uint32_t head_dim, uint32_t merge, float theta) {
    if (!qkv || !n_tok || !n_w || !n_head || !merge || (n_w % merge) != 0u || (head_dim % 4u) != 0u) return 0;
    const uint64_t total = (uint64_t)n_tok * n_head * (head_dim >> 1);
    q4_vis_rope_kernel<<<(unsigned)((total + 255u) / 256u), 256u, 0, g_cur_stream>>>(
        (float *)qkv->ptr, n_tok, n_w, n_head, head_dim, merge, theta);
    return cuda_ok(cudaGetLastError(), "q4 vision rope");
}
