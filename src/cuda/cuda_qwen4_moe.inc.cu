/* cuda_qwen4_moe.inc.cu — Qwen4 router (w/ rb override), BF16 MoE (--fp-ref), shared gate add. */

#define Q4_MAX_LAYERS 64u
#define Q4_MAX_EXPERTS 512u
static float *g_q4_rb_dev[Q4_MAX_LAYERS];
static uint8_t g_q4_rb_on[Q4_MAX_LAYERS];
static v41_scratch g_q4_moemid;

int ds4_gpu_qwen4_set_rb_override(uint32_t layer, const float *host_delta, uint32_t n_expert) {
    if (layer == UINT32_MAX || !host_delta) {
        for (uint32_t il = 0; il < Q4_MAX_LAYERS; il++) g_q4_rb_on[il] = 0;
        return 1;
    }
    if (layer >= Q4_MAX_LAYERS || n_expert == 0 || n_expert > Q4_MAX_EXPERTS) return 0;
    if (!g_q4_rb_dev[layer]) {
        if (cudaMalloc(&g_q4_rb_dev[layer], (size_t)Q4_MAX_EXPERTS * 4u) != cudaSuccess) return 0;
    }
    if (cudaMemcpy(g_q4_rb_dev[layer], host_delta, (size_t)n_expert * 4u, cudaMemcpyHostToDevice) != cudaSuccess)
        return 0;
    g_q4_rb_on[layer] = 1;
    return 1;
}

__device__ __forceinline__ static float q4_warp_max(float v) {
    for (int m = 16; m > 0; m >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, m));
    return v;
}
__device__ __forceinline__ static float q4_warp_sum(float v) {
    for (int m = 16; m > 0; m >>= 1) v += __shfl_xor_sync(0xffffffffu, v, m);
    return v;
}

__global__ static void q4_router_kernel(int32_t *sel, float *weights, const float *logits,
                                        const float *rb, uint32_t n_tok, uint32_t n_expert,
                                        uint32_t k_used) {
    const uint32_t t = (uint32_t)blockIdx.x * blockDim.y + threadIdx.y;
    const uint32_t lane = threadIdx.x;
    if (t >= n_tok) return;
    const float *row = logits + (uint64_t)t * n_expert;
    float p[8], s[8];
    float mx = -INFINITY;
    for (int i = 0; i < 8; i++) {
        const uint32_t e = lane + (uint32_t)i * 32u;
        const float v = e < n_expert ? v41_bf16r(row[e]) : -INFINITY;
        p[i] = v;
        s[i] = (rb && e < n_expert) ? (v + rb[e]) : v;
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
    const float inv = 1.0f / sm;
    for (int i = 0; i < 8; i++) p[i] *= inv;

    float wsum = 0.0f;
    for (uint32_t k = 0; k < k_used; k++) {
        float bm = -INFINITY;
        uint32_t be = n_expert;
        for (int i = 0; i < 8; i++) {
            const uint32_t e = lane + (uint32_t)i * 32u;
            if (e < n_expert && (s[i] > bm || (s[i] == bm && e < be))) { bm = s[i]; be = e; }
        }
        const float gm = q4_warp_max(bm);
        uint32_t cand = (bm == gm) ? be : n_expert;
        for (int m = 16; m > 0; m >>= 1) {
            const uint32_t o = __shfl_xor_sync(0xffffffffu, cand, m);
            if (o < cand) cand = o;
        }
        float pw = 0.0f;
        for (int i = 0; i < 8; i++) {
            if (lane + (uint32_t)i * 32u == cand) { pw = p[i]; s[i] = -INFINITY; }
        }
        pw = q4_warp_sum(pw);
        if (lane == 0) {
            sel[(uint64_t)t * k_used + k] = (int32_t)cand;
            weights[(uint64_t)t * k_used + k] = pw;
        }
        wsum += pw;
    }
    if (lane == 0 && wsum > 0.0f) {
        const float wi = 1.0f / wsum;
        for (uint32_t k = 0; k < k_used; k++) {
            weights[(uint64_t)t * k_used + k] = v41_bf16r(weights[(uint64_t)t * k_used + k] * wi);
        }
    }
}

int ds4_gpu_qwen4_router_tensor(ds4_gpu_tensor *sel, ds4_gpu_tensor *weights,
                                const ds4_gpu_tensor *logits, uint32_t layer,
                                uint32_t n_tok, uint32_t n_expert, uint32_t k_used) {
    if (!sel || !weights || !logits || n_tok == 0 || n_expert > 256u) return 0;
    const float *rb = (layer < Q4_MAX_LAYERS && g_q4_rb_on[layer]) ? g_q4_rb_dev[layer] : NULL;
    const dim3 blk(32u, 4u), grid((n_tok + 3u) / 4u);
    q4_router_kernel<<<grid, blk, 0, g_cur_stream>>>(
        (int32_t *)sel->ptr, (float *)weights->ptr, (const float *)logits->ptr, rb,
        n_tok, n_expert, k_used);
    return cuda_ok(cudaGetLastError(), "q4 router");
}

__global__ static void q4_moe_bf16_gu_kernel(float *mid, const __nv_bfloat16 *wg,
                                             const __nv_bfloat16 *wu, const float *x,
                                             const int32_t *sel, uint32_t np, uint32_t k_used,
                                             uint32_t in_dim, uint32_t mid_dim) {
    const uint32_t pair = blockIdx.x, row_blk = blockIdx.y;
    const uint32_t warp = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    const uint32_t r = row_blk * 8u + warp;
    if (pair >= np || r >= mid_dim) return;
    const uint32_t t = pair / k_used;
    const int32_t e = sel[pair];
    const float *xr = x + (uint64_t)t * in_dim;
    const __nv_bfloat16 *gr = wg + ((uint64_t)e * mid_dim + r) * in_dim;
    const __nv_bfloat16 *ur = wu + ((uint64_t)e * mid_dim + r) * in_dim;
    float sg = 0.0f, su = 0.0f;
    for (uint32_t c = lane; c < in_dim; c += 32u) {
        const float xv = xr[c];
        sg += xv * __bfloat162float(gr[c]);
        su += xv * __bfloat162float(ur[c]);
    }
    sg = q4_warp_sum(sg);
    su = q4_warp_sum(su);
    if (lane == 0) {
        const float gb = v41_bf16r(sg), ub = v41_bf16r(su);
        const float act = v41_bf16r(gb / (1.0f + expf(-gb)));
        mid[(uint64_t)pair * mid_dim + r] = v41_bf16r(act * ub);
    }
}

__global__ static void q4_moe_bf16_dn_kernel(float *out, const __nv_bfloat16 *wd,
                                             const float *mid, const int32_t *sel,
                                             const float *rw, uint32_t n_tok, uint32_t k_used,
                                             uint32_t mid_dim, uint32_t out_dim) {
    const uint32_t t = blockIdx.x, r = blockIdx.y * 8u + (threadIdx.x >> 5);
    const uint32_t lane = threadIdx.x & 31u;
    if (t >= n_tok || r >= out_dim) return;
    float tot = 0.0f;
    for (uint32_t k = 0; k < k_used; k++) {
        const uint32_t pair = t * k_used + k;
        const int32_t e = sel[pair];
        const float *mr = mid + (uint64_t)pair * mid_dim;
        const __nv_bfloat16 *dr = wd + ((uint64_t)e * out_dim + r) * mid_dim;
        float sd = 0.0f;
        for (uint32_t c = lane; c < mid_dim; c += 32u) sd += mr[c] * __bfloat162float(dr[c]);
        sd = q4_warp_sum(sd);
        if (lane == 0) tot += v41_bf16r(rw[pair] * v41_bf16r(sd));
    }
    if (lane == 0) out[(uint64_t)t * out_dim + r] = v41_bf16r(tot);
}

int ds4_gpu_qwen4_routed_moe_bf16_tensor(ds4_gpu_tensor *out, const void *model_map,
                                         uint64_t model_size, uint64_t g_off, uint64_t u_off,
                                         uint64_t d_off, const ds4_gpu_tensor *sel,
                                         const ds4_gpu_tensor *w, uint32_t n_expert,
                                         uint32_t k_used, uint32_t in_dim, uint32_t mid_dim,
                                         const ds4_gpu_tensor *x, uint32_t n_tok) {
    if (!out || !sel || !w || !x || n_tok == 0) return 0;
    const uint64_t gu_b = (uint64_t)n_expert * mid_dim * in_dim * 2u;
    const uint64_t dn_b = (uint64_t)n_expert * in_dim * mid_dim * 2u;
    if (g_off + gu_b > model_size || u_off + gu_b > model_size || d_off + dn_b > model_size) return 0;
    const __nv_bfloat16 *wg = (const __nv_bfloat16 *)cuda_model_range_ptr(model_map, g_off, gu_b, "q4 moe g");
    const __nv_bfloat16 *wu = (const __nv_bfloat16 *)cuda_model_range_ptr(model_map, u_off, gu_b, "q4 moe u");
    const __nv_bfloat16 *wd = (const __nv_bfloat16 *)cuda_model_range_ptr(model_map, d_off, dn_b, "q4 moe d");
    if (!wg || !wu || !wd) return 0;
    const uint32_t np = n_tok * k_used;
    float *mid = (float *)v41_grow(&g_q4_moemid, (uint64_t)np * mid_dim * 4u, "q4 moe bf16 mid");
    if (!mid) return 0;
    q4_moe_bf16_gu_kernel<<<dim3(np, (mid_dim + 7u) / 8u), 256u, 0, g_cur_stream>>>(
        mid, wg, wu, (const float *)x->ptr, (const int32_t *)sel->ptr, np, k_used, in_dim, mid_dim);
    if (!cuda_ok(cudaGetLastError(), "q4 moe bf16 gu")) return 0;
    q4_moe_bf16_dn_kernel<<<dim3(n_tok, (in_dim + 7u) / 8u), 256u, 0, g_cur_stream>>>(
        (float *)out->ptr, wd, mid, (const int32_t *)sel->ptr, (const float *)w->ptr,
        n_tok, k_used, mid_dim, in_dim);
    return cuda_ok(cudaGetLastError(), "q4 moe bf16 dn");
}

__global__ static void q4_shexp_add_kernel(float *moe_out, const float *sg, float *sh_o,
                                           uint32_t n_tok, uint32_t embd) {
    v41_pdl_wait();
    if ((embd & 3u) == 0u) {
        const uint32_t e4 = embd >> 2;
        const uint64_t idx4 = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
        if (idx4 >= (uint64_t)n_tok * e4) return;
        const uint32_t t = (uint32_t)(idx4 / e4);
        const float g = 1.0f / (1.0f + expf(-v41_bf16r(sg[t])));
        const float4 sv = ((const float4 *)sh_o)[idx4], mv = ((const float4 *)moe_out)[idx4];
        const float4 res = make_float4(v41_bf16r(g * v41_bf16r(sv.x)), v41_bf16r(g * v41_bf16r(sv.y)),
                                       v41_bf16r(g * v41_bf16r(sv.z)), v41_bf16r(g * v41_bf16r(sv.w)));
        ((float4 *)sh_o)[idx4] = res;
        ((float4 *)moe_out)[idx4] = make_float4(v41_bf16r(mv.x + res.x), v41_bf16r(mv.y + res.y),
                                                v41_bf16r(mv.z + res.z), v41_bf16r(mv.w + res.w));
        return;
    }
    const uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const uint64_t tot = (uint64_t)n_tok * embd;
    if (idx >= tot) return;
    const uint32_t t = (uint32_t)(idx / embd);
    const float g = 1.0f / (1.0f + expf(-v41_bf16r(sg[t])));
    const float sv = v41_bf16r(g * v41_bf16r(sh_o[idx]));
    sh_o[idx] = sv;
    moe_out[idx] = v41_bf16r(moe_out[idx] + sv);
}

int ds4_gpu_qwen4_shexp_add_tensor(ds4_gpu_tensor *moe_out, const ds4_gpu_tensor *sg,
                                   ds4_gpu_tensor *sh_o, uint32_t n_tok, uint32_t embd) {
    if (!moe_out || !sg || !sh_o || n_tok == 0) return 0;
    const uint64_t tot = (embd & 3u) ? ((uint64_t)n_tok * embd) : ((uint64_t)n_tok * (embd >> 2));
    const uint32_t nth = (n_tok == 1u && !(embd & 3u)) ? 64u : 256u;
    q4_shexp_add_kernel<<<(unsigned)((tot + nth - 1u) / nth), nth, 0, g_cur_stream>>>(
        (float *)moe_out->ptr, (const float *)sg->ptr, (float *)sh_o->ptr, n_tok, embd);
    return cuda_ok(cudaGetLastError(), "q4 shexp add");
}
