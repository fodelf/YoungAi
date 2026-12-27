/* cuda_qwen4_bwd_attn.inc.cu — Qwen4 Sparse Attention (QSA) & Q/K RoPE/RMSNorm backward. */

__device__ __forceinline__ static void q4_bwd_attn_p1(uint32_t kp, uint32_t kvh, uint32_t n_kv,
                                                      uint32_t hd, uint32_t d, float qv,
                                                      float scale, const __nv_bfloat16 *kc,
                                                      const __nv_bfloat16 *vc, float *sd,
                                                      float *m, float *l, float *acc) {
    const uint64_t ko = ((uint64_t)kp * n_kv + kvh) * hd + d;
    sd[d] = qv * __bfloat162float(kc[ko]);
    __syncthreads();
    for (uint32_t off = 128u; off > 0; off >>= 1) { if (d < off) sd[d] += sd[d + off]; __syncthreads(); }
    const float s = sd[0] * scale;
    const float mn = fmaxf(*m, s), al = expf(*m - mn), w = expf(s - mn);
    *m = mn; *l = (*l) * al + w;
    *acc = (*acc) * al + w * __bfloat162float(vc[ko]);
    __syncthreads();
}

__device__ __forceinline__ static void q4_bwd_attn_p2(uint32_t kp, uint32_t pos0, uint32_t kvh,
                                                      uint32_t n_kv, uint32_t hd, uint32_t d,
                                                      float qv, float ga_d, float scale, float m,
                                                      float l, float D_val, const __nv_bfloat16 *kc,
                                                      const __nv_bfloat16 *vc, float *sd,
                                                      float *gq_acc, float *g_k, float *g_v) {
    const uint64_t ko = ((uint64_t)kp * n_kv + kvh) * hd + d;
    const float kcd = __bfloat162float(kc[ko]), vcd = __bfloat162float(vc[ko]);
    sd[d] = qv * kcd;
    __syncthreads();
    for (uint32_t off = 128u; off > 0; off >>= 1) { if (d < off) sd[d] += sd[d + off]; __syncthreads(); }
    const float s = sd[0] * scale, p = expf(s - m) / l;
    sd[d] = ga_d * vcd;
    __syncthreads();
    for (uint32_t off = 128u; off > 0; off >>= 1) { if (d < off) sd[d] += sd[d + off]; __syncthreads(); }
    const float ds = p * (sd[0] - D_val) * scale;
    *gq_acc += ds * kcd;
    if (kp >= pos0) {
        const uint64_t kpo = ((uint64_t)(kp - pos0) * n_kv + kvh) * hd + d;
        atomicAdd(g_k + kpo, ds * qv);
        atomicAdd(g_v + kpo, p * ga_d);
    }
    __syncthreads();
}

__global__ static void q4_bwd_qsa_attn_kernel(float *g_q, float *g_gate, float *g_k, float *g_v,
                                              const float *g_out, const float *q,
                                              const __nv_bfloat16 *kc, const __nv_bfloat16 *vc,
                                              const float *gate, const int32_t *topk, uint32_t pos0,
                                              uint32_t n_head, uint32_t n_kv, uint32_t hd,
                                              uint32_t ratio, uint32_t ng_budget) {
    const uint32_t h = blockIdx.x, t = blockIdx.y, d = threadIdx.x;
    const uint32_t pos = pos0 + t, kvh = h / (n_head / n_kv);
    const uint32_t ng_comp = (pos + 1u) / ratio, tail_s = ng_comp * ratio;
    const uint64_t oo = ((uint64_t)t * n_head + h) * hd + d;
    const float qv = q[oo], scale = rsqrtf((float)hd);
    __shared__ float sd[256];

    float m = -INFINITY, l = 0.0f, acc = 0.0f;
    if (ng_comp <= ng_budget) {
        for (uint32_t kp = 0u; kp <= pos; kp++)
            q4_bwd_attn_p1(kp, kvh, n_kv, hd, d, qv, scale, kc, vc, sd, &m, &l, &acc);
    } else {
        const int32_t *gt = topk + (uint64_t)t * ng_budget;
        for (uint32_t j = 0u; j < ng_budget; j++) {
            const uint32_t base = (uint32_t)gt[j] * ratio;
            for (uint32_t u = 0u; u < ratio; u++)
                q4_bwd_attn_p1(base + u, kvh, n_kv, hd, d, qv, scale, kc, vc, sd, &m, &l, &acc);
        }
        for (uint32_t kp = tail_s; kp <= pos; kp++)
            q4_bwd_attn_p1(kp, kvh, n_kv, hd, d, qv, scale, kc, vc, sd, &m, &l, &acc);
    }

    const float ad = acc / l;
    const float sig_g = 1.0f / (1.0f + expf(-gate[oo]));
    const float go = g_out[oo];
    g_gate[oo] = go * ad * sig_g * (1.0f - sig_g);
    const float ga_d = go * v41_bf16r(sig_g);
    sd[d] = ga_d * ad;
    __syncthreads();
    for (uint32_t off = 128u; off > 0; off >>= 1) { if (d < off) sd[d] += sd[d + off]; __syncthreads(); }
    const float D_val = sd[0];
    __syncthreads();

    float gq_acc = 0.0f;
    if (ng_comp <= ng_budget) {
        for (uint32_t kp = 0u; kp <= pos; kp++)
            q4_bwd_attn_p2(kp, pos0, kvh, n_kv, hd, d, qv, ga_d, scale, m, l, D_val, kc, vc, sd, &gq_acc, g_k, g_v);
    } else {
        const int32_t *gt = topk + (uint64_t)t * ng_budget;
        for (uint32_t j = 0u; j < ng_budget; j++) {
            const uint32_t base = (uint32_t)gt[j] * ratio;
            for (uint32_t u = 0u; u < ratio; u++)
                q4_bwd_attn_p2(base + u, pos0, kvh, n_kv, hd, d, qv, ga_d, scale, m, l, D_val, kc, vc, sd, &gq_acc, g_k, g_v);
        }
        for (uint32_t kp = tail_s; kp <= pos; kp++)
            q4_bwd_attn_p2(kp, pos0, kvh, n_kv, hd, d, qv, ga_d, scale, m, l, D_val, kc, vc, sd, &gq_acc, g_k, g_v);
    }
    g_q[oo] = gq_acc;
}

/* GQA-shared warp-shuffle QSA backward (8 Q heads per KV head, HD=256): 8x fewer KV reads & atomics,
 * zero cross-warp barriers during dot reductions. Generic q4_bwd_qsa_attn_kernel handles other geometries. */
__global__ static void q4_bwd_qsa_gqa8_kernel(float *g_q, float *g_gate, float *g_k, float *g_v,
                                              const float *g_out, const float *q,
                                              const __nv_bfloat16 *kc, const __nv_bfloat16 *vc,
                                              const float *gate, const int32_t *topk,
                                              const float *lse_in, const __nv_bfloat16 *ad_in,
                                              uint32_t pos0, uint32_t n_head, uint32_t n_kv,
                                              uint32_t ratio, uint32_t ng_budget) {
    const uint32_t kvh = blockIdx.x, t = blockIdx.y;
    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    const uint32_t h = kvh * 8u + warp, pos = pos0 + t;
    const uint32_t ng_comp = (pos + 1u) / ratio, tail_s = ng_comp * ratio;
    const bool sparse = ng_comp > ng_budget;
    const uint32_t nkeys = sparse ? (ng_budget * ratio + (pos + 1u - tail_s)) : (pos + 1u);
    const int32_t *gt = sparse ? (topk + (uint64_t)t * ng_budget) : NULL;

    const uint64_t oo = ((uint64_t)t * n_head + h) * 256u + lane * 8u;
    const float4 q0 = *(const float4 *)(q + oo), q1 = *(const float4 *)(q + oo + 4u);
    const float qv[8] = { q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w };
    const float scale = 0.0625f;

    __shared__ __nv_bfloat16 ks[8][256], vs[8][256];
    __shared__ float sQ[8][256], sGa[8][256];
    __shared__ float s_ds[8][8], s_p[8][8];
    __shared__ uint32_t s_kp[8];

    const bool use_c = (lse_in != NULL && ad_in != NULL);
    float m = -INFINITY, l = 0.0f, inv_l = 0.0f, lse_v = 0.0f;
    float ad_v[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    if (use_c) {
        lse_v = lse_in[(uint64_t)t * n_head + h];
        const uint4 av4 = *(const uint4 *)(ad_in + oo);
        __nv_bfloat162 ab[4];
        memcpy(ab, &av4, 16);
        #pragma unroll
        for (int i = 0; i < 4; i++) {
            const float2 af = __bfloat1622float2(ab[i]);
            ad_v[2 * i] = af.x; ad_v[2 * i + 1] = af.y;
        }
    } else {
        for (uint32_t base = 0u; base < nkeys; base += 8u) {
            const uint32_t nt = (nkeys - base < 8u) ? (nkeys - base) : 8u;
            if (warp < nt) {
                uint32_t idx = base + warp;
                uint32_t kp = sparse ? (idx < ng_budget * ratio ? ((uint32_t)gt[idx / ratio] * ratio + (idx % ratio))
                                                                : (tail_s + (idx - ng_budget * ratio)))
                                     : idx;
                const uint64_t ko = ((uint64_t)kp * n_kv + kvh) * 256u + lane * 8u;
                *(uint4 *)&ks[warp][lane * 8u] = *(const uint4 *)(kc + ko);
                *(uint4 *)&vs[warp][lane * 8u] = *(const uint4 *)(vc + ko);
            }
            __syncthreads();
            for (uint32_t u = 0u; u < nt; u++) {
                const uint4 kv4 = *(const uint4 *)&ks[u][lane * 8u];
                const uint4 vv4 = *(const uint4 *)&vs[u][lane * 8u];
                __nv_bfloat162 kb[4], vb[4];
                memcpy(kb, &kv4, 16); memcpy(vb, &vv4, 16);
                float dot = 0.0f;
                #pragma unroll
                for (int i = 0; i < 4; i++) {
                    const float2 kf = __bfloat1622float2(kb[i]);
                    dot += qv[2 * i] * kf.x + qv[2 * i + 1] * kf.y;
                }
                const float s = q4_fast_warp_sum(dot) * scale;
                const float mn = fmaxf(m, s), al = expf(m - mn), w = expf(s - mn);
                m = mn; l = l * al + w;
                #pragma unroll
                for (int i = 0; i < 4; i++) {
                    const float2 vf = __bfloat1622float2(vb[i]);
                    ad_v[2 * i] = ad_v[2 * i] * al + w * vf.x;
                    ad_v[2 * i + 1] = ad_v[2 * i + 1] * al + w * vf.y;
                }
            }
            __syncthreads();
        }
        inv_l = 1.0f / l;
        #pragma unroll
        for (int i = 0; i < 8; i++) ad_v[i] *= inv_l;
    }

    const float4 go0 = *(const float4 *)(g_out + oo), go1 = *(const float4 *)(g_out + oo + 4u);
    const float4 gt0 = *(const float4 *)(gate + oo), gt1 = *(const float4 *)(gate + oo + 4u);
    const float go[8] = { go0.x, go0.y, go0.z, go0.w, go1.x, go1.y, go1.z, go1.w };
    const float gv[8] = { gt0.x, gt0.y, gt0.z, gt0.w, gt1.x, gt1.y, gt1.z, gt1.w };
    float ga[8], gg[8], dsum = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; i++) {
        const float ad = ad_v[i];
        const float sig = 1.0f / (1.0f + expf(-gv[i]));
        gg[i] = go[i] * ad * sig * (1.0f - sig);
        ga[i] = go[i] * v41_bf16r(sig);
        dsum += ga[i] * ad;
    }
    *(float4 *)(g_gate + oo) = make_float4(gg[0], gg[1], gg[2], gg[3]);
    *(float4 *)(g_gate + oo + 4u) = make_float4(gg[4], gg[5], gg[6], gg[7]);
    const float D_val = q4_fast_warp_sum(dsum);

    *(float4 *)&sQ[warp][lane * 8u] = make_float4(qv[0], qv[1], qv[2], qv[3]);
    *(float4 *)&sQ[warp][lane * 8u + 4u] = make_float4(qv[4], qv[5], qv[6], qv[7]);
    *(float4 *)&sGa[warp][lane * 8u] = make_float4(ga[0], ga[1], ga[2], ga[3]);
    *(float4 *)&sGa[warp][lane * 8u + 4u] = make_float4(ga[4], ga[5], ga[6], ga[7]);
    __syncthreads();

    float gq[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    const uint32_t nblk = (nkeys + 7u) >> 3;
    const uint32_t rot = (nblk > 1u) ? ((t * 17u + kvh * 7u) % nblk) : 0u;
    for (uint32_t bi = 0u; bi < nblk; bi++) {
        const uint32_t base = ((bi + rot) % nblk) * 8u;
        const uint32_t nt = (nkeys - base < 8u) ? (nkeys - base) : 8u;
        if (warp < nt) {
            uint32_t idx = base + warp;
            uint32_t kp = sparse ? (idx < ng_budget * ratio ? ((uint32_t)gt[idx / ratio] * ratio + (idx % ratio))
                                                            : (tail_s + (idx - ng_budget * ratio)))
                                 : idx;
            if (lane == 0u) s_kp[warp] = kp;
            const uint64_t ko = ((uint64_t)kp * n_kv + kvh) * 256u + lane * 8u;
            *(uint4 *)&ks[warp][lane * 8u] = *(const uint4 *)(kc + ko);
            *(uint4 *)&vs[warp][lane * 8u] = *(const uint4 *)(vc + ko);
        }
        __syncthreads();
        for (uint32_t u = 0u; u < nt; u++) {
            const uint4 kv4 = *(const uint4 *)&ks[u][lane * 8u];
            const uint4 vv4 = *(const uint4 *)&vs[u][lane * 8u];
            __nv_bfloat162 kb[4], vb[4];
            memcpy(kb, &kv4, 16); memcpy(vb, &vv4, 16);
            float dot_k = 0.0f, dot_v = 0.0f;
            float kf_a[8];
            #pragma unroll
            for (int i = 0; i < 4; i++) {
                const float2 kf = __bfloat1622float2(kb[i]);
                const float2 vf = __bfloat1622float2(vb[i]);
                kf_a[2 * i] = kf.x; kf_a[2 * i + 1] = kf.y;
                dot_k += qv[2 * i] * kf.x + qv[2 * i + 1] * kf.y;
                dot_v += ga[2 * i] * vf.x + ga[2 * i + 1] * vf.y;
            }
            const float s = q4_fast_warp_sum(dot_k) * scale;
            const float p = use_c ? expf(s - lse_v) : (expf(s - m) * inv_l);
            const float ds = p * (q4_fast_warp_sum(dot_v) - D_val) * scale;
            #pragma unroll
            for (int i = 0; i < 8; i++) gq[i] += ds * kf_a[i];
            if (lane == 0u) { s_ds[u][warp] = ds; s_p[u][warp] = p; }
        }
        __syncthreads();
        if (warp < nt) {
            const uint32_t kp = s_kp[warp];
            if (kp >= pos0) {
                float wmax = 0.0f;
                #pragma unroll
                for (uint32_t w = 0u; w < 8u; w++)
                    wmax = fmaxf(wmax, fmaxf(fabsf(s_ds[warp][w]), s_p[warp][w]));
                if (wmax > 0.0f) {
                    const uint64_t kpo_row = ((uint64_t)(kp - pos0) * n_kv + kvh) * 256u;
                    #pragma unroll
                    for (uint32_t i = 0u; i < 8u; i++) {
                        const uint32_t d = lane + i * 32u;
                        float sk = 0.0f, sv = 0.0f;
                        #pragma unroll
                        for (uint32_t w = 0u; w < 8u; w++) {
                            sk += s_ds[warp][w] * sQ[w][d];
                            sv += s_p[warp][w]  * sGa[w][d];
                        }
                        if (sk != 0.0f) atomicAdd(g_k + kpo_row + d, sk);
                        if (sv != 0.0f) atomicAdd(g_v + kpo_row + d, sv);
                    }
                }
            }
        }
        __syncthreads();
    }
    *(float4 *)(g_q + oo) = make_float4(gq[0], gq[1], gq[2], gq[3]);
    *(float4 *)(g_q + oo + 4u) = make_float4(gq[4], gq[5], gq[6], gq[7]);
}

int ds4_gpu_qwen4_bwd_qsa_attn_tensor(ds4_gpu_tensor *g_q, ds4_gpu_tensor *g_gate,
                                      ds4_gpu_tensor *g_k, ds4_gpu_tensor *g_v,
                                      const ds4_gpu_tensor *g_out, const ds4_gpu_tensor *q,
                                      const ds4_gpu_tensor *kc, const ds4_gpu_tensor *vc,
                                      const ds4_gpu_tensor *gate, const ds4_gpu_tensor *topk,
                                      uint32_t n_tok, uint32_t pos0, uint32_t n_head,
                                      uint32_t n_kv, uint32_t head_dim, uint32_t ratio,
                                      uint32_t ng_budget) {
    if (!g_q || !g_gate || !g_k || !g_v || !g_out || !q || !kc || !vc || !gate || !topk || n_tok == 0) return 0;
    const uint64_t kv_bytes = (uint64_t)n_tok * n_kv * head_dim * 4u;
    if (!cuda_ok(cudaMemsetAsync(g_k->ptr, 0, kv_bytes, g_cur_stream), "q4 bwd qsa zero k") ||
        !cuda_ok(cudaMemsetAsync(g_v->ptr, 0, kv_bytes, g_cur_stream), "q4 bwd qsa zero v")) return 0;
    if (head_dim == 256u && n_kv > 0u && n_head == n_kv * 8u) {
        const int use_c = (g_q4qsa_cslot && !g_q4qsa_csave && n_tok > 10u && g_q4qsa_cslot->lse && g_q4qsa_cslot->ad16);
        q4_bwd_qsa_gqa8_kernel<<<dim3(n_kv, n_tok), 256u, 0, g_cur_stream>>>(
            (float *)g_q->ptr, (float *)g_gate->ptr, (float *)g_k->ptr, (float *)g_v->ptr,
            (const float *)g_out->ptr, (const float *)q->ptr, (const __nv_bfloat16 *)kc->ptr,
            (const __nv_bfloat16 *)vc->ptr, (const float *)gate->ptr, (const int32_t *)topk->ptr,
            use_c ? (const float *)g_q4qsa_cslot->lse->ptr : NULL,
            use_c ? (const __nv_bfloat16 *)g_q4qsa_cslot->ad16->ptr : NULL,
            pos0, n_head, n_kv, ratio, ng_budget);
    } else {
        q4_bwd_qsa_attn_kernel<<<dim3(n_head, n_tok), head_dim, 0, g_cur_stream>>>(
            (float *)g_q->ptr, (float *)g_gate->ptr, (float *)g_k->ptr, (float *)g_v->ptr,
            (const float *)g_out->ptr, (const float *)q->ptr, (const __nv_bfloat16 *)kc->ptr,
            (const __nv_bfloat16 *)vc->ptr, (const float *)gate->ptr, (const int32_t *)topk->ptr,
            pos0, n_head, n_kv, head_dim, ratio, ng_budget);
    }
    return cuda_ok(cudaGetLastError(), "q4 bwd qsa attn");
}

__global__ static void q4_bwd_qkv_prep_kernel(float *g_qg_in, float *g_k_in, const float *g_q,
                                              const float *g_gate, const float *g_k,
                                              const float *qg_in, const float *k_in,
                                              const float *qn_w, const float *kn_w,
                                              uint32_t pos0, uint32_t n_head, uint32_t n_kv,
                                              uint32_t hd, uint32_t n_rot, float theta, float eps) {
    const uint32_t t = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
    const uint32_t pos = pos0 + t, half_rot = n_rot >> 1;
    __shared__ float sg[256], s1[256], s2[256];
    const float *x_src, *nw, *gr_in;
    float *gx_dst;
    if (h < n_head) {
        const uint64_t qoff = ((uint64_t)t * n_head + h) * hd;
        const uint64_t qgoff = ((uint64_t)t * n_head + h) * (2u * hd);
        gr_in = g_q + qoff;
        x_src = qg_in + qgoff;
        nw = qn_w;
        gx_dst = g_qg_in + qgoff;
        gx_dst[hd + d] = g_gate[qoff + d];
    } else {
        const uint32_t kvh = h - n_head;
        const uint64_t koff = ((uint64_t)t * n_kv + kvh) * hd;
        gr_in = g_k + koff;
        x_src = k_in + koff;
        nw = kn_w;
        gx_dst = g_k_in + koff;
    }
    sg[d] = gr_in[d];
    __syncthreads();
    float gs = sg[d];
    if (d < half_rot) {
        const float ang = (float)pos * q4_rope_theta_pow(theta, d, n_rot);
        const float c = v41_bf16r(cosf(ang)), s = v41_bf16r(sinf(ang));
        gs = sg[d] * c + sg[d + half_rot] * s;
    } else if (d < n_rot) {
        const uint32_t pair = d - half_rot;
        const float ang = (float)pos * q4_rope_theta_pow(theta, pair, n_rot);
        const float c = v41_bf16r(cosf(ang)), s = v41_bf16r(sinf(ang));
        gs = sg[d] * c - sg[pair] * s;
    }
    const float xv = x_src[d], wv = nw[d];
    s1[d] = xv * xv;
    s2[d] = wv * gs * xv;
    __syncthreads();
    for (uint32_t off = 128u; off > 0; off >>= 1) {
        if (d < off) { s1[d] += s1[d + off]; s2[d] += s2[d + off]; }
        __syncthreads();
    }
    const float inv = rsqrtf(s1[0] / (float)hd + eps);
    const float c = inv * inv * inv * s2[0] / (float)hd;
    gx_dst[d] = inv * wv * gs - xv * c;
}

int ds4_gpu_qwen4_bwd_qkv_prep_tensor(ds4_gpu_tensor *g_qg_in, ds4_gpu_tensor *g_k_in,
                                      const ds4_gpu_tensor *g_q, const ds4_gpu_tensor *g_gate,
                                      const ds4_gpu_tensor *g_k, const ds4_gpu_tensor *qg_in,
                                      const ds4_gpu_tensor *k_in, const void *model_map,
                                      uint64_t model_size, uint64_t qn_off, uint64_t kn_off,
                                      uint32_t n_tok, uint32_t pos0, uint32_t n_head,
                                      uint32_t n_kv, uint32_t head_dim, uint32_t n_rot,
                                      float rope_theta, float eps) {
    if (!g_qg_in || !g_k_in || !g_q || !g_gate || !g_k || !qg_in || !k_in || n_tok == 0) return 0;
    const uint64_t nw_b = (uint64_t)head_dim * 4u;
    if (qn_off + nw_b > model_size || kn_off + nw_b > model_size) return 0;
    const float *qn = (const float *)cuda_model_range_ptr(model_map, qn_off, nw_b, "q4 bwd qnorm");
    const float *kn = (const float *)cuda_model_range_ptr(model_map, kn_off, nw_b, "q4 bwd knorm");
    if (!qn || !kn) return 0;
    q4_bwd_qkv_prep_kernel<<<dim3(n_tok, n_head + n_kv), head_dim, 0, g_cur_stream>>>(
        (float *)g_qg_in->ptr, (float *)g_k_in->ptr, (const float *)g_q->ptr,
        (const float *)g_gate->ptr, (const float *)g_k->ptr, (const float *)qg_in->ptr,
        (const float *)k_in->ptr, qn, kn, pos0, n_head, n_kv, head_dim, n_rot, rope_theta, eps);
    return cuda_ok(cudaGetLastError(), "q4 bwd qkv prep");
}
