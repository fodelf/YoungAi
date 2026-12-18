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
    q4_bwd_qsa_attn_kernel<<<dim3(n_head, n_tok), head_dim, 0, g_cur_stream>>>(
        (float *)g_q->ptr, (float *)g_gate->ptr, (float *)g_k->ptr, (float *)g_v->ptr,
        (const float *)g_out->ptr, (const float *)q->ptr, (const __nv_bfloat16 *)kc->ptr,
        (const __nv_bfloat16 *)vc->ptr, (const float *)gate->ptr, (const int32_t *)topk->ptr,
        pos0, n_head, n_kv, head_dim, ratio, ng_budget);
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
