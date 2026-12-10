/* cuda_qwen4_bwd_gdn.inc.cu — Qwen4 Gated DeltaNet chunk-checkpointed backward kernels. */

#define Q4_GDN_CKPT_B 32u
static v41_scratch g_q4_gdn_ckpt, g_q4_gdn_blk, g_q4_gdn_sgrad;

__device__ __forceinline__ static void q4_gdn_load_qkvab(
    uint32_t h, uint32_t j, uint32_t kh, uint32_t t, const float *qkv_c,
    const float *a_raw, const float *b_raw, float aw, float dt, float eps,
    float *q_sh, float *k_sh, float *v_sh, float *red, float *redk,
    float *qv_out, float *kv_out, float *xa_out, float *dec_out, float *beta_out,
    float *rq_out, float *rk_out) {
    const float *row = qkv_c + (uint64_t)t * 8192u;
    const float qv = row[kh * 128u + j];
    const float kv = row[2048u + kh * 128u + j];
    const float vv = row[4096u + h * 128u + j];
    red[j] = qv * qv;
    redk[j] = kv * kv;
    v_sh[j] = vv;
    __syncthreads();
    for (uint32_t off = 64u; off > 0; off >>= 1) {
        if (j < off) { red[j] += red[j + off]; redk[j] += redk[j + off]; }
        __syncthreads();
    }
    const float rq = rsqrtf(red[0] + eps), rk = rsqrtf(redk[0] + eps);
    q_sh[j] = qv * rq * 0.08838834764831845f;
    k_sh[j] = kv * rk;
    const float xa = v41_bf16r(a_raw[(uint64_t)t * 32u + h]) + dt;
    const float sp = xa > 20.0f ? xa : log1pf(expf(xa));
    const float bv = v41_bf16r(b_raw[(uint64_t)t * 32u + h]);
    *qv_out = qv; *kv_out = kv; *xa_out = xa;
    *dec_out = expf(aw * sp);
    *beta_out = v41_bf16r(1.0f / (1.0f + expf(-bv)));
    *rq_out = rq; *rk_out = rk;
    __syncthreads();
}

__global__ static void __launch_bounds__(128, 2)
q4_gdn_fwd_ckpt_kernel(float *ckpt, const float *qkv_c, const float *a_raw,
                       const float *b_raw, const float *a_w, const float *dt_bias,
                       uint32_t n_tok, float eps) {
    const uint32_t h = blockIdx.x, j = threadIdx.x, kh = h >> 1;
    float s_col[128];
    for (int i = 0; i < 128; i++) s_col[i] = 0.0f;
    __shared__ float q_sh[128], k_sh[128], v_sh[128], red[128], redk[128];
    const float aw = a_w[h], dt = dt_bias[h];
    for (uint32_t t = 0; t < n_tok; t++) {
        if (t % Q4_GDN_CKPT_B == 0u) {
            float *ck = ckpt + ((uint64_t)(t / Q4_GDN_CKPT_B) * 32u + h) * 16384u;
            for (int i = 0; i < 128; i++) ck[i * 128 + j] = s_col[i];
        }
        float qv, kv, xa, dec, beta, rq, rk;
        q4_gdn_load_qkvab(h, j, kh, t, qkv_c, a_raw, b_raw, aw, dt, eps,
                          q_sh, k_sh, v_sh, red, redk, &qv, &kv, &xa, &dec, &beta, &rq, &rk);
        float kv_mem = 0.0f;
        for (int i = 0; i < 128; i++) { s_col[i] *= dec; kv_mem += s_col[i] * k_sh[i]; }
        const float delta = (v_sh[j] - kv_mem) * beta;
        for (int i = 0; i < 128; i++) s_col[i] += k_sh[i] * delta;
        __syncthreads();
    }
}

__global__ static void __launch_bounds__(128, 2)
q4_gdn_blk_replay_kernel(float *sblk, const float *ckpt, const float *qkv_c, const float *a_raw,
                         const float *b_raw, const float *a_w, const float *dt_bias,
                         uint32_t blk, uint32_t t0, uint32_t t1, float eps) {
    const uint32_t h = blockIdx.x, j = threadIdx.x, kh = h >> 1;
    const float *ck = ckpt + ((uint64_t)blk * 32u + h) * 16384u;
    float s_col[128];
    for (int i = 0; i < 128; i++) s_col[i] = ck[i * 128 + j];
    __shared__ float q_sh[128], k_sh[128], v_sh[128], red[128], redk[128];
    const float aw = a_w[h], dt = dt_bias[h];
    for (uint32_t t = t0; t < t1; t++) {
        float *dst = sblk + ((uint64_t)h * Q4_GDN_CKPT_B + (t - t0)) * 16384u;
        for (int i = 0; i < 128; i++) dst[i * 128 + j] = s_col[i];
        float qv, kv, xa, dec, beta, rq, rk;
        q4_gdn_load_qkvab(h, j, kh, t, qkv_c, a_raw, b_raw, aw, dt, eps,
                          q_sh, k_sh, v_sh, red, redk, &qv, &kv, &xa, &dec, &beta, &rq, &rk);
        float kv_mem = 0.0f;
        for (int i = 0; i < 128; i++) { s_col[i] *= dec; kv_mem += s_col[i] * k_sh[i]; }
        const float delta = (v_sh[j] - kv_mem) * beta;
        for (int i = 0; i < 128; i++) s_col[i] += k_sh[i] * delta;
        __syncthreads();
    }
}

__global__ static void __launch_bounds__(128, 2)
q4_gdn_blk_bwd_kernel(float *g_qkv_c, float *g_a, float *g_b, float *g_z, float *sgrad,
                      const float *sblk, const float *g_out, const float *qkv_c,
                      const float *a_raw, const float *b_raw, const float *z_gate,
                      const float *a_w, const float *dt_bias, const float *norm_w,
                      uint32_t t0, uint32_t t1, float eps) {
    const uint32_t h = blockIdx.x, j = threadIdx.x, kh = h >> 1, warp = j >> 5;
    float *Sg_h = sgrad + (uint64_t)h * 16384u;
    float g_s_col[128];
    for (int i = 0; i < 128; i++) g_s_col[i] = Sg_h[i * 128 + j];

    __shared__ float q_sh[128], k_sh[128], v_sh[128], red[128], redk[128];
    __shared__ float sh_q[128][4], sh_k[128][4];
    const float nw = norm_w[j], aw = a_w[h], dt = dt_bias[h];

    for (int ti = (int)t1 - 1; ti >= (int)t0; ti--) {
        const uint32_t t = (uint32_t)ti;
        const float *Sp = sblk + ((uint64_t)h * Q4_GDN_CKPT_B + (t - t0)) * 16384u;
        float qv, kv, xa, dec, beta, rq, rk;
        q4_gdn_load_qkvab(h, j, kh, t, qkv_c, a_raw, b_raw, aw, dt, eps,
                          q_sh, k_sh, v_sh, red, redk, &qv, &kv, &xa, &dec, &beta, &rq, &rk);

        float kv_mem = 0.0f, oq_acc = 0.0f, qk_acc = 0.0f;
        for (int i = 0; i < 128; i++) {
            const float s_dec = dec * Sp[i * 128 + j];
            kv_mem += s_dec * k_sh[i];
            oq_acc += s_dec * q_sh[i];
            qk_acc += k_sh[i] * q_sh[i];
        }
        const float delta = (v_sh[j] - kv_mem) * beta;
        const float o_bf = v41_bf16r(oq_acc + delta * qk_acc);
        red[j] = o_bf * o_bf;
        __syncthreads();
        for (uint32_t off = 64u; off > 0; off >>= 1) { if (j < off) red[j] += red[j + off]; __syncthreads(); }
        const float inv_o = rsqrtf(red[0] / 128.0f + eps);
        const float onorm = v41_bf16r(v41_bf16r(o_bf * inv_o) * nw);
        const float zv = v41_bf16r(z_gate[(uint64_t)t * 4096u + h * 128u + j]);
        const float zsig = 1.0f / (1.0f + expf(-zv));
        const float gy = g_out[(uint64_t)t * 4096u + h * 128u + j];
        g_z[(uint64_t)t * 4096u + h * 128u + j] = gy * onorm * zsig * (1.0f - zsig);
        const float g_onorm = gy * zsig;
        red[j] = nw * g_onorm * o_bf;
        __syncthreads();
        for (uint32_t off = 64u; off > 0; off >>= 1) { if (j < off) red[j] += red[j + off]; __syncthreads(); }
        const float c_o = inv_o * inv_o * inv_o * red[0] / 128.0f;
        const float g_o = inv_o * nw * g_onorm - o_bf * c_o;
        __syncthreads();

        float g_delta = 0.0f;
        for (int i = 0; i < 128; i++) g_delta += (g_s_col[i] + q_sh[i] * g_o) * k_sh[i];
        const float g_v = g_delta * beta;
        const float g_m = -g_v;
        g_qkv_c[(uint64_t)t * 8192u + 4096u + h * 128u + j] = g_v;
        red[j] = g_delta * (v_sh[j] - kv_mem);
        __syncthreads();
        for (uint32_t off = 64u; off > 0; off >>= 1) { if (j < off) red[j] += red[j + off]; __syncthreads(); }
        if (j == 0) g_b[(uint64_t)t * 32u + h] = red[0] * beta * (1.0f - beta);
        __syncthreads();

        float g_dec_loc = 0.0f;
        for (int i = 0; i < 128; i++) {
            const float sp = Sp[i * 128 + j];
            const float s_dec = dec * sp;
            const float s_new = s_dec + k_sh[i] * delta;
            const float g_snew = g_s_col[i] + q_sh[i] * g_o;
            float vq = s_new * g_o;
            float vk = g_snew * delta + s_dec * g_m;
            for (int o = 16; o > 0; o >>= 1) {
                vq += __shfl_xor_sync(0xffffffffu, vq, o);
                vk += __shfl_xor_sync(0xffffffffu, vk, o);
            }
            if ((j & 31u) == 0u) { sh_q[i][warp] = vq; sh_k[i][warp] = vk; }
            const float g_sdec = g_snew + k_sh[i] * g_m;
            g_dec_loc += g_sdec * sp;
            g_s_col[i] = dec * g_sdec;
        }
        red[j] = g_dec_loc;
        __syncthreads();
        for (uint32_t off = 64u; off > 0; off >>= 1) { if (j < off) red[j] += red[j + off]; __syncthreads(); }
        if (j == 0) {
            const float dsp = xa > 20.0f ? 1.0f : (1.0f / (1.0f + expf(-xa)));
            g_a[(uint64_t)t * 32u + h] = red[0] * dec * aw * dsp;
        }
        const float gqh = (sh_q[j][0] + sh_q[j][1] + sh_q[j][2] + sh_q[j][3]) * 0.08838834764831845f;
        const float gkh = sh_k[j][0] + sh_k[j][1] + sh_k[j][2] + sh_k[j][3];
        red[j] = gqh * qv;
        redk[j] = gkh * kv;
        __syncthreads();
        for (uint32_t off = 64u; off > 0; off >>= 1) {
            if (j < off) { red[j] += red[j + off]; redk[j] += redk[j + off]; }
            __syncthreads();
        }
        atomicAdd(&g_qkv_c[(uint64_t)t * 8192u + kh * 128u + j], rq * (gqh - rq * rq * red[0] * qv));
        atomicAdd(&g_qkv_c[(uint64_t)t * 8192u + 2048u + kh * 128u + j], rk * (gkh - rk * rk * redk[0] * kv));
        __syncthreads();
    }
    for (int i = 0; i < 128; i++) Sg_h[i * 128 + j] = g_s_col[i];
}

int ds4_gpu_qwen4_bwd_gdn_step_tensor(ds4_gpu_tensor *g_qkv_c, ds4_gpu_tensor *g_a,
                                      ds4_gpu_tensor *g_b, ds4_gpu_tensor *g_z,
                                      const ds4_gpu_tensor *g_out, const ds4_gpu_tensor *qkv_c,
                                      const ds4_gpu_tensor *a_raw, const ds4_gpu_tensor *b_raw,
                                      const ds4_gpu_tensor *z_gate, const void *model_map,
                                      uint64_t model_size, uint64_t a_off, uint64_t dt_off,
                                      uint64_t norm_off, uint32_t n_tok, float eps) {
    if (!g_qkv_c || !g_a || !g_b || !g_z || !g_out || !qkv_c || !a_raw || !b_raw || !z_gate || n_tok == 0) return 0;
    if (a_off + 128u > model_size || dt_off + 128u > model_size || norm_off + 512u > model_size) return 0;
    const float *aw = (const float *)cuda_model_range_ptr(model_map, a_off, 128u, "q4 bwd gdn a");
    const float *dt = (const float *)cuda_model_range_ptr(model_map, dt_off, 128u, "q4 bwd gdn dt");
    const float *nw = (const float *)cuda_model_range_ptr(model_map, norm_off, 512u, "q4 bwd gdn norm");
    if (!aw || !dt || !nw) return 0;
    const uint32_t n_blk = (n_tok + Q4_GDN_CKPT_B - 1u) / Q4_GDN_CKPT_B;
    const uint64_t ckb = (uint64_t)n_blk * 32u * 16384u * 4u;
    const uint64_t blkb = 32ull * Q4_GDN_CKPT_B * 16384u * 4u, gb = 32ull * 16384u * 4u;
    float *ckpt = (float *)v41_grow(&g_q4_gdn_ckpt, ckb, "q4 gdn ckpt");
    float *sblk = (float *)v41_grow(&g_q4_gdn_blk, blkb, "q4 gdn sblk");
    float *sg = (float *)v41_grow(&g_q4_gdn_sgrad, gb, "q4 gdn sgrad");
    if (!ckpt || !sblk || !sg) return 0;
    if (!cuda_ok(cudaMemsetAsync(g_qkv_c->ptr, 0, (uint64_t)n_tok * 8192u * 4u, g_cur_stream), "q4 bwd gdn zero") ||
        !cuda_ok(cudaMemsetAsync(sg, 0, gb, g_cur_stream), "q4 bwd gdn sgrad zero")) return 0;
    if (n_blk > 1u) {
        q4_gdn_fwd_ckpt_kernel<<<32u, 128u, 0, g_cur_stream>>>(
            ckpt, (const float *)qkv_c->ptr, (const float *)a_raw->ptr, (const float *)b_raw->ptr,
            aw, dt, n_tok, eps);
        if (!cuda_ok(cudaGetLastError(), "q4 bwd gdn ckpt")) return 0;
    } else if (!cuda_ok(cudaMemsetAsync(ckpt, 0, gb, g_cur_stream), "q4 bwd gdn ckpt0 zero")) return 0;
    for (int blk = (int)n_blk - 1; blk >= 0; blk--) {
        const uint32_t t0 = (uint32_t)blk * Q4_GDN_CKPT_B;
        const uint32_t t1 = t0 + Q4_GDN_CKPT_B < n_tok ? t0 + Q4_GDN_CKPT_B : n_tok;
        q4_gdn_blk_replay_kernel<<<32u, 128u, 0, g_cur_stream>>>(
            sblk, ckpt, (const float *)qkv_c->ptr, (const float *)a_raw->ptr,
            (const float *)b_raw->ptr, aw, dt, (uint32_t)blk, t0, t1, eps);
        if (!cuda_ok(cudaGetLastError(), "q4 bwd gdn replay")) return 0;
        q4_gdn_blk_bwd_kernel<<<32u, 128u, 0, g_cur_stream>>>(
            (float *)g_qkv_c->ptr, (float *)g_a->ptr, (float *)g_b->ptr, (float *)g_z->ptr,
            sg, sblk, (const float *)g_out->ptr, (const float *)qkv_c->ptr,
            (const float *)a_raw->ptr, (const float *)b_raw->ptr, (const float *)z_gate->ptr,
            aw, dt, nw, t0, t1, eps);
        if (!cuda_ok(cudaGetLastError(), "q4 bwd gdn step")) return 0;
    }
    return 1;
}
