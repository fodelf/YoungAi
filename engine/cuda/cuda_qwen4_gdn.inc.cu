/* cuda_qwen4_gdn.inc.cu — Qwen4 Gated DeltaNet (linear attention) CUDA kernels. */

__global__ static void q4_gdn_conv_silu_kernel(float *out, const float *hist, const float *in_qkv,
                                               const float *w, uint32_t ch, uint32_t kernel, uint32_t n_tok) {
    const uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const uint64_t tot = (uint64_t)n_tok * ch;
    if (idx >= tot) return;
    const uint32_t t = (uint32_t)(idx / ch), c = (uint32_t)(idx % ch);
    const uint32_t hlen = kernel - 1u;
    const float *wr = w + (uint64_t)c * kernel;
    float acc = 0.0f;
    for (uint32_t k = 0; k < kernel; k++) {
        const int src_t = (int)t - (int)(kernel - 1u - k);
        const float xv = src_t < 0
            ? hist[(uint64_t)(hlen + (uint32_t)src_t) * ch + c]
            : v41_bf16r(in_qkv[(uint64_t)src_t * ch + c]);
        acc += xv * wr[k];
    }
    const float ab = v41_bf16r(acc);
    out[idx] = v41_bf16r(ab / (1.0f + expf(-ab)));
}

int ds4_gpu_qwen4_gdn_conv_silu_tensor(ds4_gpu_tensor *out, ds4_gpu_tensor *hist,
                                       const ds4_gpu_tensor *in_qkv, const void *model_map,
                                       uint64_t model_size, uint64_t conv_w_off,
                                       uint32_t ch, uint32_t kernel, uint32_t n_tok) {
    if (!out || !hist || !in_qkv || n_tok == 0 || kernel == 0) return 0;
    const uint64_t wbytes = (uint64_t)ch * kernel * 4u;
    if (conv_w_off > model_size || wbytes > model_size - conv_w_off) return 0;
    const float *w = (const float *)cuda_model_range_ptr(model_map, conv_w_off, wbytes, "q4 gdn conv");
    if (!w) return 0;
    const uint32_t hlen = kernel - 1u;
    if (hlen > 16u) return 0;
    const uint64_t tot = (uint64_t)n_tok * ch;
    q4_gdn_conv_silu_kernel<<<(unsigned)((tot + 255u) / 256u), 256u, 0, g_cur_stream>>>(
        (float *)out->ptr, (const float *)hist->ptr, (const float *)in_qkv->ptr, w, ch, kernel, n_tok);
    if (!cuda_ok(cudaGetLastError(), "q4 gdn conv")) return 0;
    if (n_tok < hlen) {
        q4_conv_hist_shift_small_kernel<<<(ch + 255u) / 256u, 256u, 0, g_cur_stream>>>(
            (float *)hist->ptr, (const float *)in_qkv->ptr, hlen, ch, n_tok);
    } else {
        const uint64_t htot = (uint64_t)hlen * ch;
        q4_conv_hist_shift_kernel<<<(unsigned)((htot + 255u) / 256u), 256u, 0, g_cur_stream>>>(
            (float *)hist->ptr, (const float *)in_qkv->ptr, hlen, ch, n_tok);
    }
    return cuda_ok(cudaGetLastError(), "q4 gdn hist");
}

/* 32 heads x 128 cols: thread j holds column S[:, j] in registers across the chunk! */
__global__ static void __launch_bounds__(128, 2)
q4_gdn_step_kernel(float *out, float *S_state, const float *qkv_c, const float *a_raw,
                   const float *b_raw, const float *z_gate, const float *a_w,
                   const float *dt_bias, const float *norm_w, uint32_t n_tok, float eps) {
    const uint32_t h = blockIdx.x;
    const uint32_t j = threadIdx.x;
    const uint32_t kh = h >> 1;
    float *S_h = S_state + (uint64_t)h * 128u * 128u;

    float s_col[128];
    #pragma unroll 4
    for (int i = 0; i < 128; i++) s_col[i] = S_h[i * 128 + j];

    __shared__ float q_sh[128], k_sh[128], v_sh[128], red[128], redk[128];
    __shared__ float s_decay, s_beta;
    const float nw = norm_w[j];
    const float aw = a_w[h];
    const float dt = dt_bias[h];

    for (uint32_t t = 0; t < n_tok; t++) {
        const float *row = qkv_c + (uint64_t)t * 8192u;
        const float qv = row[kh * 128u + j];
        const float kv = row[2048u + kh * 128u + j];
        const float vv = row[4096u + h * 128u + j];
        red[j] = qv * qv;
        redk[j] = kv * kv;
        v_sh[j] = vv;
        if (j == 0) {
            const float x = v41_bf16r(a_raw[(uint64_t)t * 32u + h]) + dt;
            const float sp = x > 20.0f ? x : log1pf(expf(x));
            s_decay = expf(aw * sp);
            const float bv = v41_bf16r(b_raw[(uint64_t)t * 32u + h]);
            s_beta = v41_bf16r(1.0f / (1.0f + expf(-bv)));
        }
        __syncthreads();
        for (uint32_t off = 64u; off > 0; off >>= 1) {
            if (j < off) { red[j] += red[j + off]; redk[j] += redk[j + off]; }
            __syncthreads();
        }
        q_sh[j] = qv * rsqrtf(red[0] + eps) * 0.08838834764831845f; /* 1 / sqrt(128) */
        k_sh[j] = kv * rsqrtf(redk[0] + eps);
        __syncthreads();

        const float dec = s_decay, beta = s_beta;
        float kv_mem = 0.0f;
        #pragma unroll 4
        for (int i = 0; i < 128; i++) {
            s_col[i] *= dec;
            kv_mem += s_col[i] * k_sh[i];
        }
        const float delta = (v_sh[j] - kv_mem) * beta;
        float o_j = 0.0f;
        #pragma unroll 4
        for (int i = 0; i < 128; i++) {
            const float sn = s_col[i] + k_sh[i] * delta;
            s_col[i] = sn;
            o_j += sn * q_sh[i];
        }
        const float o_bf = v41_bf16r(o_j);
        red[j] = o_bf * o_bf;
        __syncthreads();
        for (uint32_t off = 64u; off > 0; off >>= 1) {
            if (j < off) red[j] += red[j + off];
            __syncthreads();
        }
        const float onorm = v41_bf16r(v41_bf16r(o_bf * rsqrtf(red[0] / 128.0f + eps)) * nw);
        const float zv = v41_bf16r(z_gate[(uint64_t)t * 4096u + h * 128u + j]);
        const float zsig = 1.0f / (1.0f + expf(-zv));
        out[(uint64_t)t * 4096u + h * 128u + j] = v41_bf16r(onorm * zsig);
        __syncthreads();
    }

    #pragma unroll 4
    for (int i = 0; i < 128; i++) S_h[i * 128 + j] = s_col[i];
}

/* Decode (n_tok == 1): 4 col-blocks x 32 heads = 128 warps across 48 SMs, single pass over S. */
__global__ static void q4_gdn_dec_step_kernel(float *o_raw, float *S_state, const float *qkv_c,
                                              const float *a_raw, const float *b_raw,
                                              const float *a_w, const float *dt_bias, float eps) {
    const uint32_t cb = blockIdx.x, h = blockIdx.y, kh = h >> 1, lane = threadIdx.x;
    const uint32_t j = cb * 32u + lane;
    float *Sh = S_state + (uint64_t)h * 128u * 128u;

    const float4 q4 = *(const float4 *)(qkv_c + kh * 128u + lane * 4u);
    const float4 k4 = *(const float4 *)(qkv_c + 2048u + kh * 128u + lane * 4u);
    const float rq = q4_gdn_warp_sum(q4.x * q4.x + q4.y * q4.y + q4.z * q4.z + q4.w * q4.w);
    const float rk = q4_gdn_warp_sum(k4.x * k4.x + k4.y * k4.y + k4.z * k4.z + k4.w * k4.w);
    const float iq = rsqrtf(rq + eps) * 0.08838834764831845f;
    const float ik = rsqrtf(rk + eps);

    __shared__ float q_sh[128], k_sh[128];
    *(float4 *)(q_sh + lane * 4u) = make_float4(q4.x * iq, q4.y * iq, q4.z * iq, q4.w * iq);
    *(float4 *)(k_sh + lane * 4u) = make_float4(k4.x * ik, k4.y * ik, k4.z * ik, k4.w * ik);
    __syncwarp();

    const float x = v41_bf16r(a_raw[h]) + dt_bias[h];
    const float sp = x > 20.0f ? x : log1pf(expf(x));
    const float dec = expf(a_w[h] * sp);
    const float bv = v41_bf16r(b_raw[h]);
    const float beta = v41_bf16r(1.0f / (1.0f + expf(-bv)));
    const float vj = qkv_c[4096u + h * 128u + j];

    float s_col[128], kv_mem = 0.0f, o_j = 0.0f;
    #pragma unroll 4
    for (int i = 0; i < 128; i++) {
        const float sv = Sh[i * 128 + j] * dec;
        s_col[i] = sv;
        kv_mem += sv * k_sh[i];
    }
    const float delta = (vj - kv_mem) * beta;
    #pragma unroll 4
    for (int i = 0; i < 128; i++) {
        const float sn = s_col[i] + k_sh[i] * delta;
        Sh[i * 128 + j] = sn;
        o_j += sn * q_sh[i];
    }
    o_raw[h * 128u + j] = v41_bf16r(o_j);
}

__global__ static void q4_gdn_norm_gate_kernel(float *out, const float *o_raw, const float *z_gate,
                                               const float *norm_w, float eps) {
    v41_pdl_wait();
    const uint32_t h = blockIdx.x, j = threadIdx.x, warp = j >> 5, lane = j & 31u;
    const float ob = o_raw[h * 128u + j];
    const float ro = q4_gdn_warp_sum(ob * ob);
    __shared__ float sred[4];
    if (lane == 0) sred[warp] = ro;
    __syncthreads();
    const float inv = rsqrtf((sred[0] + sred[1] + sred[2] + sred[3]) / 128.0f + eps);
    const float onorm = v41_bf16r(v41_bf16r(ob * inv) * norm_w[j]);
    const float zv = v41_bf16r(z_gate[h * 128u + j]);
    out[h * 128u + j] = v41_bf16r(onorm * (1.0f / (1.0f + expf(-zv))));
}

__global__ static void q4_gdn_dec_step_n_kernel(float *o_raw, float *S_out, const float *S_in,
                                                float *save_qkv, float *save_a, float *save_b,
                                                const float *qkv_c, const float *a_raw, const float *b_raw,
                                                const float *a_w, const float *dt_bias, uint32_t n_tok, float eps) {
    const uint32_t cb = blockIdx.x, h = blockIdx.y, kh = h >> 1, lane = threadIdx.x;
    const uint32_t j = cb * 32u + lane;
    const float *Sin_h = S_in + (uint64_t)h * 128u * 128u;
    float *Sout_h = S_out + (uint64_t)h * 128u * 128u;
    float s_col[128];
    #pragma unroll 4
    for (int i = 0; i < 128; i++) s_col[i] = Sin_h[i * 128 + j];
    const float aw = a_w[h], dt = dt_bias[h];

    __shared__ float q_sh[128], k_sh[128];
    for (uint32_t t = 0; t < n_tok; t++) {
        const float *row = qkv_c + (uint64_t)t * 8192u;
        const float4 q4 = *(const float4 *)(row + kh * 128u + lane * 4u);
        const float4 k4 = *(const float4 *)(row + 2048u + kh * 128u + lane * 4u);
        const float rq = q4_gdn_warp_sum(q4.x * q4.x + q4.y * q4.y + q4.z * q4.z + q4.w * q4.w);
        const float rk = q4_gdn_warp_sum(k4.x * k4.x + k4.y * k4.y + k4.z * k4.z + k4.w * k4.w);
        const float iq = rsqrtf(rq + eps) * 0.08838834764831845f;
        const float ik = rsqrtf(rk + eps);
        *(float4 *)(q_sh + lane * 4u) = make_float4(q4.x * iq, q4.y * iq, q4.z * iq, q4.w * iq);
        *(float4 *)(k_sh + lane * 4u) = make_float4(k4.x * ik, k4.y * ik, k4.z * ik, k4.w * ik);
        __syncwarp();

        const float ax = a_raw[(uint64_t)t * 32u + h], bx = b_raw[(uint64_t)t * 32u + h];
        const float x = v41_bf16r(ax) + dt;
        const float sp = x > 20.0f ? x : log1pf(expf(x));
        const float dec = expf(aw * sp);
        const float bv = v41_bf16r(bx);
        const float beta = v41_bf16r(1.0f / (1.0f + expf(-bv)));
        const float vj = row[4096u + h * 128u + j];

        if (save_qkv) {
            float *srow = save_qkv + (uint64_t)t * 8192u;
            srow[4096u + h * 128u + j] = vj;
            if ((h & 1u) == 0u && cb == 0u) {
                *(float4 *)(srow + kh * 128u + lane * 4u) = q4;
                *(float4 *)(srow + 2048u + kh * 128u + lane * 4u) = k4;
            }
        }
        if (cb == 0u && lane == 0u) {
            if (save_a) save_a[(uint64_t)t * 32u + h] = ax;
            if (save_b) save_b[(uint64_t)t * 32u + h] = bx;
        }

        float kv_mem = 0.0f, o_j = 0.0f;
        #pragma unroll 4
        for (int i = 0; i < 128; i++) {
            const float sv = s_col[i] * dec;
            s_col[i] = sv;
            kv_mem += sv * k_sh[i];
        }
        const float delta = (vj - kv_mem) * beta;
        #pragma unroll 4
        for (int i = 0; i < 128; i++) {
            const float sn = s_col[i] + k_sh[i] * delta;
            s_col[i] = sn;
            o_j += sn * q_sh[i];
        }
        if (o_raw) o_raw[(uint64_t)t * 4096u + h * 128u + j] = v41_bf16r(o_j);
        __syncwarp();
    }
    #pragma unroll 4
    for (int i = 0; i < 128; i++) Sout_h[i * 128 + j] = s_col[i];
}

__global__ static void q4_gdn_norm_gate_n_kernel(float *out, const float *o_raw, const float *z_gate,
                                                 const float *norm_w, float eps) {
    v41_pdl_wait();
    const uint32_t h = blockIdx.x, t = blockIdx.y, j = threadIdx.x, warp = j >> 5, lane = j & 31u;
    const uint64_t off = (uint64_t)t * 4096u + h * 128u + j;
    const float ob = o_raw[off];
    const float ro = q4_gdn_warp_sum(ob * ob);
    __shared__ float sred[4];
    if (lane == 0) sred[warp] = ro;
    __syncthreads();
    const float inv = rsqrtf((sred[0] + sred[1] + sred[2] + sred[3]) / 128.0f + eps);
    const float onorm = v41_bf16r(v41_bf16r(ob * inv) * norm_w[j]);
    const float zv = v41_bf16r(z_gate[off]);
    out[off] = v41_bf16r(onorm * (1.0f / (1.0f + expf(-zv))));
}

int ds4_gpu_qwen4_gdn_step_verify_tensor(ds4_gpu_tensor *out, const ds4_gpu_tensor *S_in,
                                          ds4_gpu_tensor *S_out, ds4_gpu_tensor *save_qkv,
                                          ds4_gpu_tensor *save_a, ds4_gpu_tensor *save_b,
                                          const ds4_gpu_tensor *qkv_c, const ds4_gpu_tensor *a_raw,
                                          const ds4_gpu_tensor *b_raw, const ds4_gpu_tensor *z_gate,
                                          const void *model_map, uint64_t model_size,
                                          uint64_t a_off, uint64_t dt_off, uint64_t norm_off,
                                          uint32_t n_tok, float eps) {
    if (!out || !S_in || !S_out || !qkv_c || !a_raw || !b_raw || !z_gate || n_tok == 0u || n_tok > 10u) return 0;
    if (a_off + 128u > model_size || dt_off + 128u > model_size || norm_off + 512u > model_size) return 0;
    const float *aw = (const float *)cuda_model_range_ptr(model_map, a_off, 128u, "q4 gdn a");
    const float *dt = (const float *)cuda_model_range_ptr(model_map, dt_off, 128u, "q4 gdn dt");
    const float *nw = (const float *)cuda_model_range_ptr(model_map, norm_off, 512u, "q4 gdn norm");
    float *o_raw = (float *)v41_grow(&g_q4_gdn_oraw, (uint64_t)n_tok * 4096u * 4u, "q4 gdn oraw");
    if (!aw || !dt || !nw || !o_raw) return 0;
    q4_gdn_dec_step_n_kernel<<<dim3(4u, 32u), 32u, 0, g_cur_stream>>>(
        o_raw, (float *)S_out->ptr, (const float *)S_in->ptr,
        save_qkv ? (float *)save_qkv->ptr : NULL, save_a ? (float *)save_a->ptr : NULL,
        save_b ? (float *)save_b->ptr : NULL, (const float *)qkv_c->ptr,
        (const float *)a_raw->ptr, (const float *)b_raw->ptr, aw, dt, n_tok, eps);
    if (!cuda_ok(cudaGetLastError(), "q4 gdn verify step")) return 0;
    q4_gdn_norm_gate_n_kernel<<<dim3(32u, n_tok), 128u, 0, g_cur_stream>>>(
        (float *)out->ptr, o_raw, (const float *)z_gate->ptr, nw, eps);
    return cuda_ok(cudaGetLastError(), "q4 gdn verify norm");
}

int ds4_gpu_qwen4_gdn_replay_tensor(ds4_gpu_tensor *S_out, const ds4_gpu_tensor *S_in,
                                      const ds4_gpu_tensor *save_qkv, const ds4_gpu_tensor *save_a,
                                      const ds4_gpu_tensor *save_b, const void *model_map,
                                      uint64_t model_size, uint64_t a_off, uint64_t dt_off,
                                      uint32_t accept, float eps) {
    if (!S_out || !S_in || !save_qkv || !save_a || !save_b || accept == 0u || accept > 10u) return 0;
    if (a_off + 128u > model_size || dt_off + 128u > model_size) return 0;
    const float *aw = (const float *)cuda_model_range_ptr(model_map, a_off, 128u, "q4 gdn a");
    const float *dt = (const float *)cuda_model_range_ptr(model_map, dt_off, 128u, "q4 gdn dt");
    if (!aw || !dt) return 0;
    q4_gdn_dec_step_n_kernel<<<dim3(4u, 32u), 32u, 0, g_cur_stream>>>(
        NULL, (float *)S_out->ptr, (const float *)S_in->ptr, NULL, NULL, NULL,
        (const float *)save_qkv->ptr, (const float *)save_a->ptr, (const float *)save_b->ptr,
        aw, dt, accept, eps);
    return cuda_ok(cudaGetLastError(), "q4 gdn replay");
}

static const ds4_q4_gdn_cache_slot *g_q4gdn_cslot = NULL;
static int g_q4gdn_csave = 0;

void ds4_gpu_qwen4_gdn_cache_bind(const ds4_q4_gdn_cache_slot *slot, int save_mode) {
    g_q4gdn_cslot = slot;
    g_q4gdn_csave = slot ? save_mode : 0;
}

int ds4_gpu_qwen4_gdn_step_tensor(ds4_gpu_tensor *out, ds4_gpu_tensor *S_state,
                                  const ds4_gpu_tensor *qkv_c, const ds4_gpu_tensor *a_raw,
                                  const ds4_gpu_tensor *b_raw, const ds4_gpu_tensor *z_gate,
                                  const void *model_map, uint64_t model_size,
                                  uint64_t a_off, uint64_t dt_off, uint64_t norm_off,
                                  uint32_t n_tok, float eps) {
    if (!out || !S_state || !qkv_c || !a_raw || !b_raw || !z_gate || n_tok == 0) return 0;
    if (a_off + 128u > model_size || dt_off + 128u > model_size || norm_off + 512u > model_size) return 0;
    const float *aw = (const float *)cuda_model_range_ptr(model_map, a_off, 128u, "q4 gdn a");
    const float *dt = (const float *)cuda_model_range_ptr(model_map, dt_off, 128u, "q4 gdn dt");
    const float *nw = (const float *)cuda_model_range_ptr(model_map, norm_off, 512u, "q4 gdn norm");
    if (!aw || !dt || !nw) return 0;
    if (n_tok == 1u) {
        float *o_raw = (float *)v41_grow(&g_q4_gdn_oraw, 4096u * 4u, "q4 gdn oraw");
        if (!o_raw) return 0;
        q4_gdn_dec_step_kernel<<<dim3(4u, 32u), 32u, 0, g_cur_stream>>>(
            o_raw, (float *)S_state->ptr, (const float *)qkv_c->ptr,
            (const float *)a_raw->ptr, (const float *)b_raw->ptr, aw, dt, eps);
        if (!cuda_ok(cudaGetLastError(), "q4 gdn dec step")) return 0;
        q4_gdn_norm_gate_kernel<<<32u, 128u, 0, g_cur_stream>>>(
            (float *)out->ptr, o_raw, (const float *)z_gate->ptr, nw, eps);
        return cuda_ok(cudaGetLastError(), "q4 gdn norm gate");
    }
    if (n_tok <= 10u) {
        return ds4_gpu_qwen4_gdn_step_verify_tensor(out, S_state, S_state, NULL, NULL, NULL,
            qkv_c, a_raw, b_raw, z_gate, model_map, model_size, a_off, dt_off, norm_off, n_tok, eps);
    }
    if (n_tok >= Q4_GDN_BT) {
        const uint32_t nc = (n_tok + Q4_GDN_BT - 1u) / Q4_GDN_BT;
        const uint64_t hnd = 32ull * n_tok * 128u * 4u, hcg = 32ull * nc * Q4_GDN_BT * 4u;
        const int save_c = (g_q4gdn_cslot && g_q4gdn_csave && g_q4gdn_cslot->ckpt);
        float *dq = save_c ? (float *)g_q4gdn_cslot->q->ptr : (float *)v41_grow(&g_q4_gdn_q, hnd, "q4 gdn cq");
        float *dk = save_c ? (float *)g_q4gdn_cslot->kdec->ptr : (float *)v41_grow(&g_q4_gdn_k, hnd, "q4 gdn ck");
        float *dw = save_c ? (float *)g_q4gdn_cslot->w->ptr : (float *)v41_grow(&g_q4_gdn_w, hnd, "q4 gdn cw");
        float *du = save_c ? (float *)g_q4gdn_cslot->u->ptr : (float *)v41_grow(&g_q4_gdn_u, hnd, "q4 gdn cu");
        float *dv = save_c ? (float *)g_q4gdn_cslot->vnew->ptr : (float *)v41_grow(&g_q4_gdn_vnew, hnd, "q4 gdn cv");
        float *doi = save_c ? (float *)g_q4gdn_cslot->oi->ptr : (float *)v41_grow(&g_q4_gdn_oi, hnd, "q4 gdn coi");
        float *dg = save_c ? (float *)g_q4gdn_cslot->g->ptr : (float *)v41_grow(&g_q4_gdn_g, hcg, "q4 gdn cg");
        if (!dq || !dk || !dw || !du || !dv || !doi || !dg) return 0;
        q4_gdn_chunk_prep_kernel<<<dim3(nc, 32u), 128u, 0, g_cur_stream>>>(
            dq, dk, dw, du, dg, (const float *)qkv_c->ptr, (const float *)a_raw->ptr,
            (const float *)b_raw->ptr, aw, dt, n_tok, eps);
        if (!cuda_ok(cudaGetLastError(), "q4 gdn chunk prep")) return 0;
        if (save_c) {
            q4_gdn_chunk_recur_ckpt_kernel<<<dim3(8u, 32u), 128u, 0, g_cur_stream>>>(
                (float *)g_q4gdn_cslot->ckpt->ptr, dv, doi, dw, du, dq, dk, dg, n_tok, nc);
        } else {
            q4_gdn_chunk_recur_kernel<<<dim3(8u, 32u), 128u, 0, g_cur_stream>>>(
                (float *)S_state->ptr, dv, doi, dw, du, dq, dk, dg, n_tok, nc);
        }
        if (!cuda_ok(cudaGetLastError(), "q4 gdn chunk recur")) return 0;
        q4_gdn_chunk_out_kernel<<<dim3(nc, 32u), 128u, 0, g_cur_stream>>>(
            (float *)out->ptr, dq, dv, doi, dg, (const float *)qkv_c->ptr,
            (const float *)z_gate->ptr, nw, n_tok, nc, eps);
        return cuda_ok(cudaGetLastError(), "q4 gdn chunk out");
    }
    q4_gdn_step_kernel<<<32u, 128u, 0, g_cur_stream>>>(
        (float *)out->ptr, (float *)S_state->ptr, (const float *)qkv_c->ptr,
        (const float *)a_raw->ptr, (const float *)b_raw->ptr, (const float *)z_gate->ptr,
        aw, dt, nw, n_tok, eps);
    return cuda_ok(cudaGetLastError(), "q4 gdn step");
}

static int ds4_gpu_qwen4_gdn_scratch_prepare(void) {
    return v41_grow(&g_q4_gdn_oraw, 10ull * 4096u * 4u, "q4 gdn oraw") != NULL;
}
