/* cuda_qwen4_attn.inc.cu — Qwen4 Sparse Attention (QSA) + compressed indexer CUDA kernels. */

__device__ __forceinline__ static float q4_rope_theta_pow(float theta, uint32_t pair, uint32_t n_rot) {
    return powf(theta, -2.0f * (float)pair / (float)n_rot);
}

__global__ static void q4_qkv_prep_kernel(float *q_out, float *g_out, __nv_bfloat16 *kc, __nv_bfloat16 *vc,
                                          const float *qg_in, const float *k_in, const float *v_in,
                                          const float *qn_w, const float *kn_w, uint32_t n_tok,
                                          uint32_t pos0, const int32_t *pos_dev, uint32_t n_head, uint32_t n_kv,
                                          uint32_t hd, uint32_t n_rot, float theta, float eps) {
    const uint32_t t = blockIdx.x;
    const uint32_t h = blockIdx.y;
    const uint32_t pos = pos_dev ? (uint32_t)pos_dev[t] : (pos0 + t);
    const uint32_t half_rot = n_rot >> 1;
    __shared__ float ssum[256], sx[256];

    if (h < n_head) {
        const float *qr = qg_in + ((uint64_t)t * n_head + h) * (2u * hd);
        const float *gr = qr + hd;
        float *qo = q_out + ((uint64_t)t * n_head + h) * hd;
        float *go = g_out + ((uint64_t)t * n_head + h) * hd;
        const float xq = qr[threadIdx.x];
        ssum[threadIdx.x] = xq * xq;
        __syncthreads();
        for (uint32_t off = 128u; off > 0; off >>= 1) {
            if (threadIdx.x < off) ssum[threadIdx.x] += ssum[threadIdx.x + off];
            __syncthreads();
        }
        const float inv = rsqrtf(ssum[0] / (float)hd + eps);
        sx[threadIdx.x] = v41_bf16r((xq * inv) * qn_w[threadIdx.x]);
        __syncthreads();
        float rv = sx[threadIdx.x];
        if (threadIdx.x < half_rot) {
            const float ang = (float)pos * q4_rope_theta_pow(theta, threadIdx.x, n_rot);
            const float c = v41_bf16r(cosf(ang)), s = v41_bf16r(sinf(ang));
            rv = v41_bf16r(v41_bf16r(sx[threadIdx.x] * c) - v41_bf16r(sx[threadIdx.x + half_rot] * s));
        } else if (threadIdx.x < n_rot) {
            const uint32_t pair = threadIdx.x - half_rot;
            const float ang = (float)pos * q4_rope_theta_pow(theta, pair, n_rot);
            const float c = v41_bf16r(cosf(ang)), s = v41_bf16r(sinf(ang));
            rv = v41_bf16r(v41_bf16r(sx[threadIdx.x] * c) + v41_bf16r(sx[pair] * s));
        }
        qo[threadIdx.x] = rv;
        go[threadIdx.x] = v41_bf16r(gr[threadIdx.x]);
    } else {
        const uint32_t kvh = h - n_head;
        const float *kr = k_in + ((uint64_t)t * n_kv + kvh) * hd;
        const float *vr = v_in + ((uint64_t)t * n_kv + kvh) * hd;
        const float xk = kr[threadIdx.x];
        ssum[threadIdx.x] = xk * xk;
        __syncthreads();
        for (uint32_t off = 128u; off > 0; off >>= 1) {
            if (threadIdx.x < off) ssum[threadIdx.x] += ssum[threadIdx.x + off];
            __syncthreads();
        }
        const float inv = rsqrtf(ssum[0] / (float)hd + eps);
        sx[threadIdx.x] = v41_bf16r((xk * inv) * kn_w[threadIdx.x]);
        __syncthreads();
        float rk = sx[threadIdx.x];
        if (threadIdx.x < half_rot) {
            const float ang = (float)pos * q4_rope_theta_pow(theta, threadIdx.x, n_rot);
            const float c = v41_bf16r(cosf(ang)), s = v41_bf16r(sinf(ang));
            rk = v41_bf16r(v41_bf16r(sx[threadIdx.x] * c) - v41_bf16r(sx[threadIdx.x + half_rot] * s));
        } else if (threadIdx.x < n_rot) {
            const uint32_t pair = threadIdx.x - half_rot;
            const float ang = (float)pos * q4_rope_theta_pow(theta, pair, n_rot);
            const float c = v41_bf16r(cosf(ang)), s = v41_bf16r(sinf(ang));
            rk = v41_bf16r(v41_bf16r(sx[threadIdx.x] * c) + v41_bf16r(sx[pair] * s));
        }
        const uint64_t co = ((uint64_t)pos * n_kv + kvh) * hd + threadIdx.x;
        kc[co] = __float2bfloat16(rk);
        vc[co] = __float2bfloat16(vr[threadIdx.x]);
    }
}

int ds4_gpu_qwen4_qkv_prep_tensor(ds4_gpu_tensor *q, ds4_gpu_tensor *g,
                                  ds4_gpu_tensor *kc, ds4_gpu_tensor *vc,
                                  const ds4_gpu_tensor *qg_in, const ds4_gpu_tensor *k_in,
                                  const ds4_gpu_tensor *v_in, const void *model_map,
                                  uint64_t model_size, uint64_t qn_off, uint64_t kn_off,
                                  uint32_t n_tok, uint32_t pos0, const ds4_gpu_tensor *pos_dev,
                                  uint32_t n_head, uint32_t n_kv, uint32_t head_dim, uint32_t n_rot,
                                  float rope_theta, float eps) {
    if (!q || !g || !kc || !vc || !qg_in || !k_in || !v_in || n_tok == 0) return 0;
    const uint64_t nw_b = (uint64_t)head_dim * 4u;
    if (qn_off + nw_b > model_size || kn_off + nw_b > model_size) return 0;
    const float *qn = (const float *)cuda_model_range_ptr(model_map, qn_off, nw_b, "q4 qnorm");
    const float *kn = (const float *)cuda_model_range_ptr(model_map, kn_off, nw_b, "q4 knorm");
    if (!qn || !kn) return 0;
    const dim3 grid(n_tok, n_head + n_kv);
    const int32_t *pd = pos_dev ? (const int32_t *)pos_dev->ptr : NULL;
    q4_qkv_prep_kernel<<<grid, head_dim, 0, g_cur_stream>>>(
        (float *)q->ptr, (float *)g->ptr, (__nv_bfloat16 *)kc->ptr, (__nv_bfloat16 *)vc->ptr,
        (const float *)qg_in->ptr, (const float *)k_in->ptr, (const float *)v_in->ptr,
        qn, kn, n_tok, pos0, pd, n_head, n_kv, head_dim, n_rot, rope_theta, eps);
    return cuda_ok(cudaGetLastError(), "q4 qkv prep");
}

__global__ static void q4_idx_q_prep_kernel(float *iq, const float *iq_in, const float *iqn_w,
                                            uint32_t n_tok, uint32_t pos0, const int32_t *pos_dev,
                                            uint32_t idx_heads, uint32_t idx_dim, uint32_t n_rot,
                                            float theta, float eps) {
    const uint32_t t = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
    const uint32_t pos = pos_dev ? (uint32_t)pos_dev[t] : (pos0 + t), half_rot = n_rot >> 1;
    const float *ir = iq_in + ((uint64_t)t * idx_heads + h) * idx_dim;
    float *io = iq + ((uint64_t)t * idx_heads + h) * idx_dim;
    __shared__ float ssum[128], sx[128];
    const float xv = ir[d];
    ssum[d] = xv * xv;
    __syncthreads();
    for (uint32_t off = 64u; off > 0; off >>= 1) {
        if (d < off) ssum[d] += ssum[d + off];
        __syncthreads();
    }
    const float inv = rsqrtf(ssum[0] / (float)idx_dim + eps);
    sx[d] = v41_bf16r((xv * inv) * iqn_w[d]);
    __syncthreads();
    float rx = sx[d];
    if (d < half_rot) {
        const float ang = (float)pos * q4_rope_theta_pow(theta, d, n_rot);
        const float c = v41_bf16r(cosf(ang)), s = v41_bf16r(sinf(ang));
        rx = v41_bf16r(v41_bf16r(sx[d] * c) - v41_bf16r(sx[d + half_rot] * s));
    } else if (d < n_rot) {
        const uint32_t pair = d - half_rot;
        const float ang = (float)pos * q4_rope_theta_pow(theta, pair, n_rot);
        const float c = v41_bf16r(cosf(ang)), s = v41_bf16r(sinf(ang));
        rx = v41_bf16r(v41_bf16r(sx[d] * c) + v41_bf16r(sx[pair] * s));
    }
    io[d] = rx;
}

__global__ static void q4_idx_k_group_kernel(__nv_bfloat16 *ikc, const float *ik_in, const float *ik_rem,
                                             const float *ikn_w, uint32_t pos0, uint32_t g_first,
                                             uint32_t idx_dim, uint32_t ratio, uint32_t n_rot,
                                             float theta, float eps) {
    const uint32_t g = g_first + blockIdx.x, d = threadIdx.x;
    const uint32_t gpos = g * ratio, half_rot = n_rot >> 1;
    __shared__ float ssum[128], sx[128];
    float acc = 0.0f;
    for (uint32_t u = 0; u < ratio; u++) {
        const uint32_t p = gpos + u;
        const float v = (p >= pos0) ? v41_bf16r(ik_in[(uint64_t)(p - pos0) * idx_dim + d])
                                    : ik_rem[(uint64_t)u * idx_dim + d];
        acc += v;
    }
    const float mean = v41_bf16r(acc / (float)ratio);
    ssum[d] = mean * mean;
    __syncthreads();
    for (uint32_t off = 64u; off > 0; off >>= 1) {
        if (d < off) ssum[d] += ssum[d + off];
        __syncthreads();
    }
    const float inv = rsqrtf(ssum[0] / (float)idx_dim + eps);
    sx[d] = v41_bf16r((mean * inv) * ikn_w[d]);
    __syncthreads();
    float rk = sx[d];
    if (d < half_rot) {
        const float ang = (float)gpos * q4_rope_theta_pow(theta, d, n_rot);
        const float c = v41_bf16r(cosf(ang)), s = v41_bf16r(sinf(ang));
        rk = v41_bf16r(v41_bf16r(sx[d] * c) - v41_bf16r(sx[d + half_rot] * s));
    } else if (d < n_rot) {
        const uint32_t pair = d - half_rot;
        const float ang = (float)gpos * q4_rope_theta_pow(theta, pair, n_rot);
        const float c = v41_bf16r(cosf(ang)), s = v41_bf16r(sinf(ang));
        rk = v41_bf16r(v41_bf16r(sx[d] * c) + v41_bf16r(sx[pair] * s));
    }
    ikc[(uint64_t)g * idx_dim + d] = __float2bfloat16(rk);
}

__global__ static void q4_idx_k_save_rem_kernel(float *ik_rem, const float *ik_in, uint32_t pos0,
                                                uint32_t tail_start, uint32_t pos1, uint32_t idx_dim) {
    const uint32_t u = blockIdx.x, d = threadIdx.x;
    const uint32_t p = tail_start + u;
    if (p < pos1 && p >= pos0) {
        ik_rem[(uint64_t)u * idx_dim + d] = v41_bf16r(ik_in[(uint64_t)(p - pos0) * idx_dim + d]);
    }
}

int ds4_gpu_qwen4_indexer_prep_verify_tensor(ds4_gpu_tensor *iq, ds4_gpu_tensor *ikc,
                                             ds4_gpu_tensor *ik_rem, ds4_gpu_tensor *ik_rem_save,
                                             const ds4_gpu_tensor *iq_in, const ds4_gpu_tensor *ik_in,
                                             const void *model_map, uint64_t model_size,
                                             uint64_t iqn_off, uint64_t ikn_off, uint32_t n_tok,
                                             uint32_t pos0, const ds4_gpu_tensor *pos_dev,
                                             uint32_t idx_heads, uint32_t idx_dim, uint32_t ratio,
                                             uint32_t n_rot, float rope_theta, float eps) {
    if (!iq || !ikc || !ik_rem || !iq_in || !ik_in || n_tok == 0u) return 0;
    const uint64_t nw_b = (uint64_t)idx_dim * 4u;
    if (iqn_off + nw_b > model_size || ikn_off + nw_b > model_size) return 0;
    const float *iqn = (const float *)cuda_model_range_ptr(model_map, iqn_off, nw_b, "q4 iqnorm");
    const float *ikn = (const float *)cuda_model_range_ptr(model_map, ikn_off, nw_b, "q4 iknorm");
    if (!iqn || !ikn) return 0;
    const int32_t *pd = pos_dev ? (const int32_t *)pos_dev->ptr : NULL;
    q4_idx_q_prep_kernel<<<dim3(n_tok, idx_heads), idx_dim, 0, g_cur_stream>>>(
        (float *)iq->ptr, (const float *)iq_in->ptr, iqn, n_tok, pos0, pd, idx_heads, idx_dim, n_rot, rope_theta, eps);
    if (!cuda_ok(cudaGetLastError(), "q4 idx q prep")) return 0;

    if (pd && n_tok == 1u && !ik_rem_save) {
        q4_idx_k_step_kernel<<<1u, idx_dim, 0, g_cur_stream>>>(
            (__nv_bfloat16 *)ikc->ptr, (float *)ik_rem->ptr, (const float *)ik_in->ptr,
            ikn, pd, idx_dim, ratio, n_rot, rope_theta, eps);
        return cuda_ok(cudaGetLastError(), "q4 idx k step");
    }
    if (n_tok <= 10u && (pd || ik_rem_save)) {
        q4_idx_k_step_n_kernel<<<1u, idx_dim, 0, g_cur_stream>>>(
            (__nv_bfloat16 *)ikc->ptr, (float *)ik_rem->ptr,
            ik_rem_save ? (float *)ik_rem_save->ptr : NULL, (const float *)ik_in->ptr,
            ikn, n_tok, pos0, pd, idx_dim, ratio, n_rot, rope_theta, eps);
        return cuda_ok(cudaGetLastError(), "q4 idx k step n");
    }
    const uint32_t pos1 = pos0 + n_tok;
    const uint32_t g_first = pos0 / ratio, g_last = pos1 / ratio;
    if (g_last > g_first) {
        q4_idx_k_group_kernel<<<g_last - g_first, idx_dim, 0, g_cur_stream>>>(
            (__nv_bfloat16 *)ikc->ptr, (const float *)ik_in->ptr, (const float *)ik_rem->ptr,
            ikn, pos0, g_first, idx_dim, ratio, n_rot, rope_theta, eps);
        if (!cuda_ok(cudaGetLastError(), "q4 idx k grp")) return 0;
    }
    const uint32_t tail_start = g_last * ratio;
    if (tail_start < pos1) {
        q4_idx_k_save_rem_kernel<<<pos1 - tail_start, idx_dim, 0, g_cur_stream>>>(
            (float *)ik_rem->ptr, (const float *)ik_in->ptr, pos0, tail_start, pos1, idx_dim);
        if (!cuda_ok(cudaGetLastError(), "q4 idx k rem")) return 0;
    }
    return 1;
}

int ds4_gpu_qwen4_indexer_prep_tensor(ds4_gpu_tensor *iq, ds4_gpu_tensor *ikc,
                                      ds4_gpu_tensor *ik_rem, const ds4_gpu_tensor *iq_in,
                                      const ds4_gpu_tensor *ik_in, const void *model_map,
                                      uint64_t model_size, uint64_t iqn_off, uint64_t ikn_off,
                                      uint32_t n_tok, uint32_t pos0, const ds4_gpu_tensor *pos_dev,
                                      uint32_t idx_heads, uint32_t idx_dim, uint32_t ratio,
                                      uint32_t n_rot, float rope_theta, float eps) {
    return ds4_gpu_qwen4_indexer_prep_verify_tensor(iq, ikc, ik_rem, NULL, iq_in, ik_in,
        model_map, model_size, iqn_off, ikn_off, n_tok, pos0, pos_dev, idx_heads, idx_dim,
        ratio, n_rot, rope_theta, eps);
}

__global__ static void q4_idx_select_kernel(int32_t *topk, float *scores, const float *iq,
                                            const __nv_bfloat16 *ikc, uint32_t pos0,
                                            uint32_t idx_heads, uint32_t idx_dim, uint32_t ratio,
                                            uint32_t ng_budget, uint32_t ng_max) {
    const uint32_t t = blockIdx.x, pos = pos0 + t;
    const uint32_t ng_comp = (pos + 1u) / ratio;
    if (ng_comp <= ng_budget) return;
    float *sc = scores + (uint64_t)t * ng_max;
    const float *qr = iq + (uint64_t)t * idx_heads * idx_dim;
    const float inv_s = rsqrtf((float)idx_dim);
    for (uint32_t g = threadIdx.x; g < ng_comp; g += blockDim.x) {
        const __nv_bfloat16 *kr = ikc + (uint64_t)g * idx_dim;
        float tot = 0.0f;
        for (uint32_t h = 0; h < idx_heads; h++) {
            float dot = 0.0f;
            const float *qh = qr + (uint64_t)h * idx_dim;
            for (uint32_t d = 0; d < idx_dim; d++) dot += qh[d] * __bfloat162float(kr[d]);
            tot += fmaxf(0.0f, dot * inv_s);
        }
        sc[g] = tot;
    }
    __syncthreads();

    __shared__ uint32_t scnt[256], sbits;
    uint32_t thresh = 0u;
    for (int bit = 30; bit >= 0; bit--) {
        const uint32_t cand = thresh | (1u << bit);
        uint32_t cnt = 0u;
        for (uint32_t g = threadIdx.x; g < ng_comp; g += blockDim.x) {
            if (__float_as_uint(sc[g]) >= cand) cnt++;
        }
        scnt[threadIdx.x] = cnt;
        __syncthreads();
        for (uint32_t off = blockDim.x >> 1; off > 0; off >>= 1) {
            if (threadIdx.x < off) scnt[threadIdx.x] += scnt[threadIdx.x + off];
            __syncthreads();
        }
        if (threadIdx.x == 0 && scnt[0] >= ng_budget) sbits = cand;
        else if (threadIdx.x == 0) sbits = thresh;
        __syncthreads();
        thresh = sbits;
    }
    if (threadIdx.x == 0) {
        int32_t *dst = topk + (uint64_t)t * ng_budget;
        uint32_t out_n = 0u;
        for (uint32_t g = 0u; g < ng_comp && out_n < ng_budget; g++) {
            if (__float_as_uint(sc[g]) > thresh) dst[out_n++] = (int32_t)g;
        }
        for (uint32_t g = 0u; g < ng_comp && out_n < ng_budget; g++) {
            if (__float_as_uint(sc[g]) == thresh) dst[out_n++] = (int32_t)g;
        }
    }
}

__global__ static void q4_qsa_attn_kernel(float *out, const float *q, const __nv_bfloat16 *kc,
                                          const __nv_bfloat16 *vc, const float *gate,
                                          const int32_t *topk, uint32_t pos0, uint32_t n_head,
                                          uint32_t n_kv, uint32_t hd, uint32_t ratio,
                                          uint32_t ng_budget) {
    const uint32_t h = blockIdx.x, t = blockIdx.y, d = threadIdx.x;
    const uint32_t pos = pos0 + t, kvh = h / (n_head / n_kv);
    const uint32_t ng_comp = (pos + 1u) / ratio, tail_s = ng_comp * ratio;
    const float qv = q[((uint64_t)t * n_head + h) * hd + d];
    const float scale = rsqrtf((float)hd);
    __shared__ float sd[256];

    float m = -INFINITY, l = 0.0f, acc = 0.0f;
    if (ng_comp <= ng_budget) {
        for (uint32_t kp = 0u; kp <= pos; kp++) {
            const uint64_t ko = ((uint64_t)kp * n_kv + kvh) * hd + d;
            sd[d] = qv * __bfloat162float(kc[ko]);
            __syncthreads();
            for (uint32_t off = 128u; off > 0; off >>= 1) {
                if (d < off) sd[d] += sd[d + off];
                __syncthreads();
            }
            const float s = sd[0] * scale;
            const float mn = fmaxf(m, s), al = expf(m - mn), w = expf(s - mn);
            m = mn; l = l * al + w;
            acc = acc * al + w * __bfloat162float(vc[ko]);
            __syncthreads();
        }
    } else {
        const int32_t *gt = topk + (uint64_t)t * ng_budget;
        for (uint32_t j = 0u; j < ng_budget; j++) {
            const uint32_t base = (uint32_t)gt[j] * ratio;
            for (uint32_t u = 0u; u < ratio; u++) {
                const uint32_t kp = base + u;
                const uint64_t ko = ((uint64_t)kp * n_kv + kvh) * hd + d;
                sd[d] = qv * __bfloat162float(kc[ko]);
                __syncthreads();
                for (uint32_t off = 128u; off > 0; off >>= 1) {
                    if (d < off) sd[d] += sd[d + off];
                    __syncthreads();
                }
                const float s = sd[0] * scale;
                const float mn = fmaxf(m, s), al = expf(m - mn), w = expf(s - mn);
                m = mn; l = l * al + w;
                acc = acc * al + w * __bfloat162float(vc[ko]);
                __syncthreads();
            }
        }
        for (uint32_t kp = tail_s; kp <= pos; kp++) {
            const uint64_t ko = ((uint64_t)kp * n_kv + kvh) * hd + d;
            sd[d] = qv * __bfloat162float(kc[ko]);
            __syncthreads();
            for (uint32_t off = 128u; off > 0; off >>= 1) {
                if (d < off) sd[d] += sd[d + off];
                __syncthreads();
            }
            const float s = sd[0] * scale;
            const float mn = fmaxf(m, s), al = expf(m - mn), w = expf(s - mn);
            m = mn; l = l * al + w;
            acc = acc * al + w * __bfloat162float(vc[ko]);
            __syncthreads();
        }
    }
    const uint64_t oo = ((uint64_t)t * n_head + h) * hd + d;
    const float gv = v41_bf16r(1.0f / (1.0f + expf(-gate[oo])));
    out[oo] = v41_bf16r(v41_bf16r(acc / l) * v41_bf16r(gv));
}

static int q4_qsa_attn_dispatch(ds4_gpu_tensor *out, const ds4_gpu_tensor *topk, const ds4_gpu_tensor *q,
                                const ds4_gpu_tensor *kc, const ds4_gpu_tensor *vc, const ds4_gpu_tensor *gate,
                                uint32_t n_tok, uint32_t pos0, const ds4_gpu_tensor *pos_dev, uint32_t pos_cap,
                                uint32_t n_head, uint32_t n_kv, uint32_t head_dim, uint32_t ratio,
                                uint32_t ng_budget) {
    const int32_t *pd = pos_dev ? (const int32_t *)pos_dev->ptr : NULL;
    if (head_dim == 256u && n_head == 16u && n_kv == 2u) {
        if (n_tok == 1u) {
            const uint32_t ng_cap = (pos_cap + 1u) / ratio;
            const uint32_t mk = (ng_cap <= ng_budget) ? (pos_cap + 1u)
                : (pd ? (ng_budget * ratio + ratio) : (ng_budget * ratio + (pos0 + 1u - ng_cap * ratio)));
            const uint32_t n_seg = (mk + 63u) / 64u;
            if (!ds4_gpu_qwen4_attn_scratch_prepare(pos_cap)) return 0;
            q4_qsa_dec_split_kernel<<<dim3(n_seg, n_kv), 256u, 0, g_cur_stream>>>(
                (float *)g_q4_attn_pacc.p, (float *)g_q4_attn_pmax.p, (float *)g_q4_attn_psum.p,
                (const float *)q->ptr, (const __nv_bfloat16 *)kc->ptr, (const __nv_bfloat16 *)vc->ptr,
                (const int32_t *)topk->ptr, pos0, pd, n_kv, ratio, ng_budget, n_seg);
            if (!cuda_ok(cudaGetLastError(), "q4 qsa dec split")) return 0;
            q4_qsa_dec_merge_kernel<<<n_head, 256u, 0, g_cur_stream>>>(
                (float *)out->ptr, (const float *)g_q4_attn_pacc.p, (const float *)g_q4_attn_pmax.p,
                (const float *)g_q4_attn_psum.p, (const float *)gate->ptr, n_seg);
            return cuda_ok(cudaGetLastError(), "q4 qsa dec merge");
        }
        if (n_tok <= 10u) {
            return ds4_gpu_qwen4_qsa_dec_n_launch(out, topk, q, kc, vc, gate, n_tok, pos0, pd, pos_cap,
                                                  n_head, n_kv, ratio, ng_budget);
        }
        if (!pd) {
            const uint32_t p_dense_max = ng_budget * ratio + ratio - 2u;
            const uint32_t dense_tok = (pos0 > p_dense_max) ? 0u
                : ((n_tok < p_dense_max - pos0 + 1u) ? n_tok : (p_dense_max - pos0 + 1u));
            if (dense_tok > 0u) {
                q4_qsa_prefill_mma_kernel<<<dim3((dense_tok + 31u) / 32u, n_head), 256u, 39296u, g_cur_stream>>>(
                    (float *)out->ptr, (const float *)q->ptr, (const __nv_bfloat16 *)kc->ptr,
                    (const __nv_bfloat16 *)vc->ptr, (const float *)gate->ptr,
                    pos0, n_head, n_kv, dense_tok);
                if (!cuda_ok(cudaGetLastError(), "q4 qsa mma prefill")) return 0;
            }
            if (dense_tok < n_tok) {
                const uint64_t qoff = (uint64_t)dense_tok * n_head * 256u;
                const uint64_t toff = (uint64_t)dense_tok * ng_budget;
                q4_qsa_sparse_prefill_kernel<<<dim3(n_tok - dense_tok, n_kv), 256u, 0, g_cur_stream>>>(
                    (float *)out->ptr + qoff, (const float *)q->ptr + qoff,
                    (const __nv_bfloat16 *)kc->ptr, (const __nv_bfloat16 *)vc->ptr,
                    (const float *)gate->ptr + qoff, (const int32_t *)topk->ptr + toff,
                    pos0 + dense_tok, n_head, n_kv, ratio, ng_budget);
                if (!cuda_ok(cudaGetLastError(), "q4 qsa sparse prefill")) return 0;
            }
            return 1;
        }
    }
    q4_qsa_attn_kernel<<<dim3(n_head, n_tok), head_dim, 0, g_cur_stream>>>(
        (float *)out->ptr, (const float *)q->ptr, (const __nv_bfloat16 *)kc->ptr,
        (const __nv_bfloat16 *)vc->ptr, (const float *)gate->ptr, (const int32_t *)topk->ptr,
        pos0, n_head, n_kv, head_dim, ratio, ng_budget);
    return cuda_ok(cudaGetLastError(), "q4 qsa attn");
}

int ds4_gpu_qwen4_qsa_attn_tensor(ds4_gpu_tensor *out, ds4_gpu_tensor *scores,
                                  ds4_gpu_tensor *topk, const ds4_gpu_tensor *q,
                                  const ds4_gpu_tensor *iq, const ds4_gpu_tensor *kc,
                                  const ds4_gpu_tensor *vc, const ds4_gpu_tensor *ikc,
                                  const ds4_gpu_tensor *gate, uint32_t n_tok, uint32_t pos0,
                                  const ds4_gpu_tensor *pos_dev, uint32_t pos_cap,
                                  uint32_t n_head, uint32_t n_kv, uint32_t head_dim,
                                  uint32_t idx_heads, uint32_t idx_dim, uint32_t ratio,
                                  uint32_t ng_budget) {
    if (!out || !scores || !topk || !q || !iq || !kc || !vc || !ikc || !gate || n_tok == 0) return 0;
    const uint32_t ng_max = (uint32_t)(scores->bytes / ((uint64_t)n_tok * 4u));
    const int32_t *pd = pos_dev ? (const int32_t *)pos_dev->ptr : NULL;
    const uint32_t p_lim = pd ? pos_cap : (pos0 + n_tok - 1u);
    if ((p_lim + 1u) / ratio > ng_budget) {
        if (idx_dim == 128u && idx_heads <= 8u) {
            const uint32_t ng_grid = (p_lim + 1u) / ratio;
            q4_idx_score_fast_kernel<<<dim3((ng_grid + 7u) / 8u, n_tok), 256u, 0, g_cur_stream>>>(
                (float *)scores->ptr, (const float *)iq->ptr, (const __nv_bfloat16 *)ikc->ptr,
                pos0, pd, idx_heads, ratio, ng_budget, ng_max);
            if (!cuda_ok(cudaGetLastError(), "q4 idx score fast")) return 0;
            q4_idx_topk_fast_kernel<<<n_tok, 256u, 0, g_cur_stream>>>(
                (int32_t *)topk->ptr, (const float *)scores->ptr, pos0, pd, ratio, ng_budget, ng_max);
            if (!cuda_ok(cudaGetLastError(), "q4 idx topk fast")) return 0;
        } else {
            q4_idx_select_kernel<<<n_tok, 256u, 0, g_cur_stream>>>(
                (int32_t *)topk->ptr, (float *)scores->ptr, (const float *)iq->ptr,
                (const __nv_bfloat16 *)ikc->ptr, pos0, idx_heads, idx_dim, ratio, ng_budget, ng_max);
            if (!cuda_ok(cudaGetLastError(), "q4 idx select")) return 0;
        }
    }
    return q4_qsa_attn_dispatch(out, topk, q, kc, vc, gate, n_tok, pos0, pos_dev, p_lim,
                                n_head, n_kv, head_dim, ratio, ng_budget);
}

int ds4_gpu_qwen4_qsa_attn_fixed_tensor(ds4_gpu_tensor *out, const ds4_gpu_tensor *topk,
                                        const ds4_gpu_tensor *q, const ds4_gpu_tensor *kc,
                                        const ds4_gpu_tensor *vc, const ds4_gpu_tensor *gate,
                                        uint32_t n_tok, uint32_t pos0, const ds4_gpu_tensor *pos_dev,
                                        uint32_t pos_cap, uint32_t n_head, uint32_t n_kv,
                                        uint32_t head_dim, uint32_t ratio, uint32_t ng_budget) {
    if (!out || !topk || !q || !kc || !vc || !gate || n_tok == 0) return 0;
    const uint32_t p_lim = pos_dev ? pos_cap : (pos0 + n_tok - 1u);
    return q4_qsa_attn_dispatch(out, topk, q, kc, vc, gate, n_tok, pos0, pos_dev, p_lim,
                                n_head, n_kv, head_dim, ratio, ng_budget);
}
