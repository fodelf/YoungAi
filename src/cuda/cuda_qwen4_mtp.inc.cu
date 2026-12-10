/* cuda_qwen4_mtp.inc.cu — Native Qwen4 MTP & speculative verify/rollback CUDA kernels. */

__global__ static void q4_mtp_fuse_add_kernel(float *hc, const float *fe,
                                              uint32_t n_tok, uint32_t n_hc, uint32_t embd) {
    v41_pdl_wait();
    const uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const uint64_t tot = (uint64_t)n_tok * n_hc * embd;
    if (idx >= tot) return;
    const uint32_t t = (uint32_t)(idx / ((uint64_t)n_hc * embd));
    const uint32_t d = (uint32_t)(idx % embd);
    hc[idx] = v41_bf16r(v41_bf16r(hc[idx]) + v41_bf16r(fe[(uint64_t)t * embd + d]));
}

int ds4_gpu_qwen4_mtp_fuse_add_tensor(ds4_gpu_tensor *hc, const ds4_gpu_tensor *fe,
                                      uint32_t n_tok, uint32_t n_hc, uint32_t embd) {
    if (!hc || !fe || n_tok == 0u || n_hc == 0u || embd == 0u) return 0;
    const uint64_t tot = (uint64_t)n_tok * n_hc * embd;
    q4_mtp_fuse_add_kernel<<<(unsigned)((tot + 255u) / 256u), 256u, 0, g_cur_stream>>>(
        (float *)hc->ptr, (const float *)fe->ptr, n_tok, n_hc, embd);
    return cuda_ok(cudaGetLastError(), "q4 mtp fuse add");
}

__global__ static void q4_conv_save_hist_kernel(float *save, const float *hist, const float *src,
                                                uint32_t hlen, uint32_t ch, uint32_t n_tok, int round_src) {
    const uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const uint64_t htot = (uint64_t)hlen * ch, tot = htot + (uint64_t)n_tok * ch;
    if (idx >= tot) return;
    if (idx < htot) {
        save[idx] = hist[idx];
    } else {
        const float v = src[idx - htot];
        save[idx] = round_src ? v41_bf16r(v) : v;
    }
}

__global__ static void q4_conv_restore_hist_kernel(float *hist, const float *save,
                                                   uint32_t hlen, uint32_t ch, uint32_t accept) {
    const uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const uint64_t tot = (uint64_t)hlen * ch;
    if (idx >= tot) return;
    hist[idx] = save[(uint64_t)accept * ch + idx];
}

int ds4_gpu_qwen4_conv_save_tensor(ds4_gpu_tensor *save, const ds4_gpu_tensor *hist,
                                   const ds4_gpu_tensor *src, uint32_t hlen,
                                   uint32_t ch, uint32_t n_tok, int round_src) {
    if (!save || !hist || !src || hlen == 0u || ch == 0u || n_tok == 0u) return 0;
    const uint64_t tot = (uint64_t)(hlen + n_tok) * ch;
    q4_conv_save_hist_kernel<<<(unsigned)((tot + 255u) / 256u), 256u, 0, g_cur_stream>>>(
        (float *)save->ptr, (const float *)hist->ptr, (const float *)src->ptr, hlen, ch, n_tok, round_src);
    return cuda_ok(cudaGetLastError(), "q4 conv save");
}

int ds4_gpu_qwen4_conv_restore_tensor(ds4_gpu_tensor *hist, const ds4_gpu_tensor *save,
                                      uint32_t hlen, uint32_t ch, uint32_t accept) {
    if (!hist || !save || hlen == 0u || ch == 0u) return 0;
    const uint64_t tot = (uint64_t)hlen * ch;
    q4_conv_restore_hist_kernel<<<(unsigned)((tot + 255u) / 256u), 256u, 0, g_cur_stream>>>(
        (float *)hist->ptr, (const float *)save->ptr, hlen, ch, accept);
    return cuda_ok(cudaGetLastError(), "q4 conv restore");
}

/* Multi-token rolling indexer key commit for speculative verify / MTP Step 0 (n_tok <= 10). */
__global__ static void q4_idx_k_step_n_kernel(__nv_bfloat16 *ikc, float *ik_rem, float *ik_rem_save,
                                              const float *ik_in, const float *ikn_w,
                                              uint32_t n_tok, uint32_t pos0, const int32_t *pos_dev,
                                              uint32_t idx_dim, uint32_t ratio, uint32_t n_rot,
                                              float theta, float eps) {
    const uint32_t d = threadIdx.x, half_rot = n_rot >> 1;
    if (ik_rem_save) {
        for (uint32_t u = 0u; u < ratio; u++) {
            ik_rem_save[(uint64_t)u * idx_dim + d] = ik_rem[(uint64_t)u * idx_dim + d];
        }
    }
    __syncthreads();
    for (uint32_t t = 0u; t < n_tok; t++) {
        const uint32_t pos = pos_dev ? (uint32_t)pos_dev[t] : (pos0 + t);
        const uint32_t rem_slot = pos % ratio;
        const float vin = v41_bf16r(ik_in[(uint64_t)t * idx_dim + d]);
        if (ik_rem_save) ik_rem_save[(uint64_t)(ratio + t) * idx_dim + d] = vin;
        ik_rem[(uint64_t)rem_slot * idx_dim + d] = vin;
        __syncthreads();
        if (rem_slot == ratio - 1u) {
            const uint32_t g = pos / ratio, gpos = g * ratio;
            __shared__ float ssum[128], sx[128];
            float acc = 0.0f;
            for (uint32_t u = 0u; u < ratio; u++) acc += ik_rem[(uint64_t)u * idx_dim + d];
            const float mean = v41_bf16r(acc / (float)ratio);
            ssum[d] = mean * mean;
            __syncthreads();
            for (uint32_t off = 64u; off > 0u; off >>= 1) {
                if (d < off) ssum[d] += ssum[d + off];
                __syncthreads();
            }
            const float inv = rsqrtf(ssum[0] / (float)idx_dim + eps);
            sx[d] = v41_bf16r((mean * inv) * ikn_w[d]);
            __syncthreads();
            float rk = sx[d];
            if (d < half_rot) {
                const float ang = (float)gpos * powf(theta, -2.0f * (float)d / (float)n_rot);
                const float c = v41_bf16r(cosf(ang)), s = v41_bf16r(sinf(ang));
                rk = v41_bf16r(v41_bf16r(sx[d] * c) - v41_bf16r(sx[d + half_rot] * s));
            } else if (d < n_rot) {
                const uint32_t pair = d - half_rot;
                const float ang = (float)gpos * powf(theta, -2.0f * (float)pair / (float)n_rot);
                const float c = v41_bf16r(cosf(ang)), s = v41_bf16r(sinf(ang));
                rk = v41_bf16r(v41_bf16r(sx[d] * c) + v41_bf16r(sx[pair] * s));
            }
            ikc[(uint64_t)g * idx_dim + d] = __float2bfloat16(rk);
            __syncthreads();
        }
    }
}

__global__ static void q4_idx_k_restore_kernel(float *ik_rem, const float *ik_rem_save,
                                               uint32_t pos0, uint32_t accept,
                                               uint32_t ratio, uint32_t idx_dim) {
    const uint32_t u = blockIdx.x, d = threadIdx.x;
    const uint32_t end_pos = pos0 + accept, cur_rem = end_pos % ratio;
    if (u >= cur_rem) return;
    const uint32_t p = end_pos - cur_rem + u;
    ik_rem[(uint64_t)u * idx_dim + d] = (p < pos0)
        ? ik_rem_save[(uint64_t)(p % ratio) * idx_dim + d]
        : ik_rem_save[(uint64_t)(ratio + (p - pos0)) * idx_dim + d];
}

int ds4_gpu_qwen4_idx_rem_restore_tensor(ds4_gpu_tensor *ik_rem, const ds4_gpu_tensor *ik_rem_save,
                                         uint32_t pos0, uint32_t accept, uint32_t ratio, uint32_t idx_dim) {
    if (!ik_rem || !ik_rem_save || ratio == 0u || idx_dim == 0u) return 0;
    q4_idx_k_restore_kernel<<<ratio, idx_dim, 0, g_cur_stream>>>(
        (float *)ik_rem->ptr, (const float *)ik_rem_save->ptr, pos0, accept, ratio, idx_dim);
    return cuda_ok(cudaGetLastError(), "q4 idx rem restore");
}

/* Multi-token split-K GQA decode (1 <= n_tok <= 10): exact n=1 split-K math per token blockIdx.z. */
__global__ static void q4_qsa_dec_split_n_kernel(float *pacc, float *pmax, float *psum, const float *q,
                                                 const __nv_bfloat16 *kc, const __nv_bfloat16 *vc,
                                                 const int32_t *topk, uint32_t pos0, const int32_t *pos_dev,
                                                 uint32_t n_head, uint32_t n_kv, uint32_t ratio,
                                                 uint32_t ng_budget, uint32_t n_seg) {
    const uint32_t seg = blockIdx.x, kvh = blockIdx.y, tok = blockIdx.z;
    const uint32_t warp = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    const uint32_t h = kvh * 8u + warp;
    const uint32_t pos = pos_dev ? (uint32_t)pos_dev[tok] : (pos0 + tok);
    const uint32_t ng_comp = (pos + 1u) / ratio, tail_s = ng_comp * ratio;
    const bool sparse = ng_comp > ng_budget;
    const uint32_t nkeys = sparse ? (ng_budget * ratio + (pos + 1u - tail_s)) : (pos + 1u);
    const uint32_t k0 = seg * 64u, k1 = (k0 + 64u < nkeys) ? (k0 + 64u) : nkeys;
    const uint64_t slot = ((uint64_t)tok * n_head + h) * n_seg + seg;
    if (k0 >= k1) {
        if (lane == 0) { pmax[slot] = -INFINITY; psum[slot] = 0.0f; }
        return;
    }

    float qv[8], acc[8] = {0};
    const float *qp = q + ((uint64_t)tok * n_head + h) * 256u + lane * 8u;
    const float4 q0 = *(const float4 *)qp, q1 = *(const float4 *)(qp + 4u);
    qv[0] = q0.x; qv[1] = q0.y; qv[2] = q0.z; qv[3] = q0.w;
    qv[4] = q1.x; qv[5] = q1.y; qv[6] = q1.z; qv[7] = q1.w;
    float m = -INFINITY, l = 0.0f;
    const int32_t *topk_t = topk + (uint64_t)tok * ng_budget;

    __shared__ __nv_bfloat16 ks[8][256], vs[8][256];
    __shared__ int32_t g_kp[8];
    const float scale = 0.0625f;

    for (uint32_t base = k0; base < k1; base += 8u) {
        const uint32_t nt = (k1 - base < 8u) ? (k1 - base) : 8u;
        if (warp < nt) {
            uint32_t kp = base + warp;
            bool okk = true;
            if (sparse) {
                if (kp < ng_budget * ratio) {
                    const int32_t g = topk_t[kp / ratio];
                    okk = (g >= 0);
                    kp = okk ? ((uint32_t)g * ratio + (kp % ratio)) : 0u;
                } else {
                    kp = tail_s + (kp - ng_budget * ratio);
                }
            }
            if (lane == 0) g_kp[warp] = okk ? (int32_t)kp : -1;
            const uint64_t ko = ((uint64_t)kp * n_kv + kvh) * 256u + lane * 8u;
            *(uint4 *)&ks[warp][lane * 8u] = okk ? *(const uint4 *)(kc + ko) : make_uint4(0, 0, 0, 0);
            *(uint4 *)&vs[warp][lane * 8u] = okk ? *(const uint4 *)(vc + ko) : make_uint4(0, 0, 0, 0);
        }
        __syncthreads();

        for (uint32_t t = 0; t < nt; t++) {
            if (g_kp[t] < 0) continue;
            const uint4 kv4 = *(const uint4 *)&ks[t][lane * 8u];
            __nv_bfloat162 kb[4]; memcpy(kb, &kv4, 16);
            float dot = 0.0f;
            #pragma unroll
            for (int u = 0; u < 4; u++) {
                const float2 kf = __bfloat1622float2(kb[u]);
                dot += qv[2 * u] * kf.x + qv[2 * u + 1] * kf.y;
            }
            dot = q4_fast_warp_sum(dot);
            const float s = dot * scale;
            const float mn = fmaxf(m, s);
            const float al = (m == -INFINITY) ? 0.0f : expf(m - mn);
            const float w = (mn == -INFINITY) ? 0.0f : expf(s - mn);
            m = mn; l = l * al + w;
            const uint4 vv4 = *(const uint4 *)&vs[t][lane * 8u];
            __nv_bfloat162 vb[4]; memcpy(vb, &vv4, 16);
            #pragma unroll
            for (int u = 0; u < 4; u++) {
                const float2 vf = __bfloat1622float2(vb[u]);
                acc[2 * u]     = acc[2 * u] * al + w * vf.x;
                acc[2 * u + 1] = acc[2 * u + 1] * al + w * vf.y;
            }
        }
        __syncthreads();
    }

    float *da = pacc + slot * 256u + lane * 8u;
    *(float4 *)da = make_float4(acc[0], acc[1], acc[2], acc[3]);
    *(float4 *)(da + 4u) = make_float4(acc[4], acc[5], acc[6], acc[7]);
    if (lane == 0) { pmax[slot] = m; psum[slot] = l; }
}

__global__ static void q4_qsa_dec_merge_n_kernel(float *out, const float *pacc, const float *pmax,
                                                 const float *psum, const float *gate,
                                                 uint32_t n_head, uint32_t n_seg) {
    const uint32_t h = blockIdx.x, tok = blockIdx.y, d = threadIdx.x;
    const uint64_t base = ((uint64_t)tok * n_head + h) * n_seg;
    float m = -INFINITY, l = 0.0f, acc = 0.0f;
    for (uint32_t s = 0; s < n_seg; s++) {
        const float ms = pmax[base + s], ls = psum[base + s];
        if (ls <= 0.0f) continue;
        const float mn = fmaxf(m, ms);
        const float alg = (l == 0.0f) ? 0.0f : expf(m - mn);
        const float als = expf(ms - mn);
        acc = acc * alg + pacc[(base + s) * 256u + d] * als;
        l = l * alg + ls * als;
        m = mn;
    }
    const uint64_t oo = ((uint64_t)tok * n_head + h) * 256u + d;
    const float gv = v41_bf16r(1.0f / (1.0f + expf(-gate[oo])));
    out[oo] = v41_bf16r(v41_bf16r(l > 0.0f ? acc / l : 0.0f) * gv);
}

static int ds4_gpu_qwen4_qsa_dec_n_launch(ds4_gpu_tensor *out, const ds4_gpu_tensor *topk,
                                          const ds4_gpu_tensor *q, const ds4_gpu_tensor *kc,
                                          const ds4_gpu_tensor *vc, const ds4_gpu_tensor *gate,
                                          uint32_t n_tok, uint32_t pos0, const int32_t *pd, uint32_t pos_cap,
                                          uint32_t n_head, uint32_t n_kv, uint32_t ratio, uint32_t ng_budget) {
    const uint32_t ng_cap = (pos_cap + 1u) / ratio;
    const uint32_t mk = (ng_cap <= ng_budget) ? (pos_cap + 1u) : (ng_budget * ratio + ratio);
    const uint32_t n_seg = (mk + 63u) / 64u;
    if (n_tok == 0u || n_tok > 10u || !ds4_gpu_qwen4_attn_scratch_prepare(pos_cap)) return 0;
    q4_qsa_dec_split_n_kernel<<<dim3(n_seg, n_kv, n_tok), 256u, 0, g_cur_stream>>>(
        (float *)g_q4_attn_pacc.p, (float *)g_q4_attn_pmax.p, (float *)g_q4_attn_psum.p,
        (const float *)q->ptr, (const __nv_bfloat16 *)kc->ptr, (const __nv_bfloat16 *)vc->ptr,
        (const int32_t *)topk->ptr, pos0, pd, n_head, n_kv, ratio, ng_budget, n_seg);
    if (!cuda_ok(cudaGetLastError(), "q4 qsa dec split n")) return 0;
    q4_qsa_dec_merge_n_kernel<<<dim3(n_head, n_tok), 256u, 0, g_cur_stream>>>(
        (float *)out->ptr, (const float *)g_q4_attn_pacc.p, (const float *)g_q4_attn_pmax.p,
        (const float *)g_q4_attn_psum.p, (const float *)gate->ptr, n_head, n_seg);
    return cuda_ok(cudaGetLastError(), "q4 qsa dec merge n");
}

typedef struct { float m, l; int32_t idx; } q4_am_part;

__device__ __forceinline__ static void q4_am_combine(float &m, float &l, int32_t &i,
                                                     float m2, float l2, int32_t i2) {
    if (l2 == 0.0f) return;
    if (l == 0.0f) { m = m2; l = l2; i = i2; return; }
    if (m2 > m || (m2 == m && i2 < i)) { l = l2 + l * expf(m - m2); m = m2; i = i2; }
    else { l = l + l2 * expf(m2 - m); }
}

__global__ static void q4_argmax_prob_part_kernel(q4_am_part *parts, const float *row, uint32_t n) {
    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    float m = -INFINITY, l = 0.0f;
    int32_t bi = 0;
    for (uint32_t i = blockIdx.x * blockDim.x + tid; i < n; i += gridDim.x * blockDim.x) {
        const float v = row[i];
        if (m == -INFINITY) { m = v; l = 1.0f; bi = (int32_t)i; }
        else if (v > m) { l = l * expf(m - v) + 1.0f; m = v; bi = (int32_t)i; }
        else { l += expf(v - m); }
    }
    for (int o = 16; o > 0; o >>= 1) {
        q4_am_combine(m, l, bi, __shfl_xor_sync(0xffffffffu, m, o),
                      __shfl_xor_sync(0xffffffffu, l, o), __shfl_xor_sync(0xffffffffu, bi, o));
    }
    __shared__ float sm[8], sl[8];
    __shared__ int32_t si[8];
    if (lane == 0u) { sm[warp] = m; sl[warp] = l; si[warp] = bi; }
    __syncthreads();
    if (warp == 0u) {
        m = (lane < 8u) ? sm[lane] : -INFINITY;
        l = (lane < 8u) ? sl[lane] : 0.0f;
        bi = (lane < 8u) ? si[lane] : 0;
        for (int o = 4; o > 0; o >>= 1) {
            q4_am_combine(m, l, bi, __shfl_xor_sync(0xffffffffu, m, o),
                          __shfl_xor_sync(0xffffffffu, l, o), __shfl_xor_sync(0xffffffffu, bi, o));
        }
        if (lane == 0u) parts[blockIdx.x] = {m, l, bi};
    }
}

__global__ static void q4_argmax_prob_red_kernel(int32_t *out, const q4_am_part *parts) {
    const q4_am_part p = parts[threadIdx.x];
    float m = p.m, l = p.l;
    int32_t bi = p.idx;
    for (int o = 16; o > 0; o >>= 1) {
        q4_am_combine(m, l, bi, __shfl_xor_sync(0xffffffffu, m, o),
                      __shfl_xor_sync(0xffffffffu, l, o), __shfl_xor_sync(0xffffffffu, bi, o));
    }
    if (threadIdx.x == 0u) {
        out[0] = bi;
        ((float *)out)[1] = (l > 0.0f) ? (1.0f / l) : 0.0f;
    }
}

int ds4_gpu_qwen4_argmax_prob_tensor(ds4_gpu_tensor *out_am, const ds4_gpu_tensor *logits,
                                     uint32_t row, uint32_t n_vocab) {
    if (!out_am || !logits || out_am->bytes < 8u ||
        logits->bytes < ((uint64_t)row + 1u) * n_vocab * 4u) return 0;
    q4_am_part *parts = (q4_am_part *)v41_grow(&g_q4_am_parts, 32ull * sizeof(q4_am_part), "q4 am parts");
    if (!parts) return 0;
    q4_argmax_prob_part_kernel<<<32u, 256u, 0, g_cur_stream>>>(
        parts, (const float *)logits->ptr + (uint64_t)row * n_vocab, n_vocab);
    if (!cuda_ok(cudaGetLastError(), "q4 argmax prob part")) return 0;
    q4_argmax_prob_red_kernel<<<1u, 32u, 0, g_cur_stream>>>((int32_t *)out_am->ptr, parts);
    return cuda_ok(cudaGetLastError(), "q4 argmax prob red");
}
