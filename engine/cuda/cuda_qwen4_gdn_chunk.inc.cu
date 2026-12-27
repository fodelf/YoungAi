/* cuda_qwen4_gdn_chunk.inc.cu — Chunkwise parallel Gated DeltaNet (GDN) prefill kernels (BT=32, FP32). */

#define Q4_GDN_BT 32u

static v41_scratch g_q4_gdn_q, g_q4_gdn_k, g_q4_gdn_w, g_q4_gdn_u, g_q4_gdn_vnew, g_q4_gdn_oi, g_q4_gdn_g, g_q4_gdn_oraw;

__device__ __forceinline__ static float q4_gdn_warp_sum(float v) {
    for (int m = 16; m > 0; m >>= 1) v += __shfl_xor_sync(0xffffffffu, v, m);
    return v;
}

/* Kernel 1: Normalize Q/K, compute cumulative log-decay G, beta, WY matrices U, W, and decayed K (1 chunk x 1 head). */
__global__ static void q4_gdn_chunk_prep_kernel(float *dQ, float *dKdec, float *dW, float *dU, float *dG,
                                                const float *qkv_c, const float *a_raw, const float *b_raw,
                                                const float *a_w, const float *dt_bias, uint32_t n_tok,
                                                float eps) {
    const uint32_t ch = blockIdx.x, h = blockIdx.y, kh = h >> 1;
    const uint32_t t0 = ch * Q4_GDN_BT;
    const uint32_t L = (n_tok - t0 < Q4_GDN_BT) ? (n_tok - t0) : Q4_GDN_BT;
    const uint32_t tid = threadIdx.x; /* 128 threads = 1 row dim */

    __shared__ float sK[Q4_GDN_BT][129], sM[Q4_GDN_BT][Q4_GDN_BT + 1u], sA[Q4_GDN_BT][Q4_GDN_BT + 1u];
    __shared__ float sTmp[Q4_GDN_BT][129], sRed[32], sg[Q4_GDN_BT], sG[Q4_GDN_BT], sBeta[Q4_GDN_BT];

    const float aw = a_w[h], dt = dt_bias[h];
    const uint32_t warp = tid >> 5, lane = tid & 31u;

    for (uint32_t r = 0; r < L; r++) {
        const uint32_t t = t0 + r;
        const float *row = qkv_c + (uint64_t)t * 8192u;
        const float qv = row[kh * 128u + tid];
        const float kv = row[2048u + kh * 128u + tid];
        const float rq = q4_gdn_warp_sum(qv * qv);
        const float rk = q4_gdn_warp_sum(kv * kv);
        if (lane == 0) { sRed[warp] = rq; sRed[4u + warp] = rk; }
        __syncthreads();
        if (tid == 0) {
            const float sq = sRed[0] + sRed[1] + sRed[2] + sRed[3];
            const float sk = sRed[4] + sRed[5] + sRed[6] + sRed[7];
            sRed[8]  = rsqrtf(sq + eps) * 0.08838834764831845f;
            sRed[9]  = rsqrtf(sk + eps);
            const float x = v41_bf16r(a_raw[(uint64_t)t * 32u + h]) + dt;
            const float sp = x > 20.0f ? x : log1pf(expf(x));
            sg[r] = aw * sp;
            const float bv = v41_bf16r(b_raw[(uint64_t)t * 32u + h]);
            sBeta[r] = v41_bf16r(1.0f / (1.0f + expf(-bv)));
        }
        __syncthreads();
        const float qn = qv * sRed[8], kn = kv * sRed[9];
        dQ[((uint64_t)h * n_tok + t) * 128u + tid] = qn;
        sK[r][tid] = kn;
    }
    if (tid == 0) {
        float run = 0.0f;
        for (uint32_t r = 0; r < L; r++) { run += sg[r]; sG[r] = run; }
    }
    __syncthreads();
    if (tid < L) dG[((uint64_t)h * gridDim.x + ch) * Q4_GDN_BT + tid] = sG[tid];

    /* Strict lower triangle M[r, m] = beta_r * exp(G_r - G_m) * (k_r . k_m), with 4 warps handling row pairs */
    for (uint32_t r = 0; r < L; r++) {
        for (uint32_t m = warp; m < r; m += 4u) {
            float dot = 0.0f;
            for (uint32_t d = lane; d < 128u; d += 32u) dot += sK[r][d] * sK[m][d];
            dot = q4_gdn_warp_sum(dot);
            if (lane == 0) sM[r][m] = sBeta[r] * expf(sG[r] - sG[m]) * dot;
        }
        if (tid >= r && tid < L) sM[r][tid] = 0.0f;
    }
    __syncthreads();

    /* Invert unit lower triangular (I + M) -> sA */
    for (uint32_t r = 0; r < L; r++) {
        if (tid < L) sA[r][tid] = (tid == r) ? 1.0f : 0.0f;
    }
    __syncthreads();
    for (uint32_t r = 1u; r < L; r++) {
        if (tid < r) {
            float acc = 0.0f;
            for (uint32_t j = tid; j < r; j++) acc -= sM[r][j] * sA[j][tid];
            sA[r][tid] = acc;
        }
        __syncthreads();
    }

    /* W = A @ (diag(beta * exp(G)) * K) using sTmp for scaled K */
    for (uint32_t r = 0; r < L; r++) {
        sTmp[r][tid] = (sBeta[r] * expf(sG[r])) * sK[r][tid];
    }
    __syncthreads();
    for (uint32_t r = 0; r < L; r++) {
        float sum = 0.0f;
        for (uint32_t m = 0; m <= r; m++) sum += sA[r][m] * sTmp[m][tid];
        dW[((uint64_t)h * n_tok + (t0 + r)) * 128u + tid] = sum;
    }
    __syncthreads();

    /* U = A @ (diag(beta) * V) */
    for (uint32_t r = 0; r < L; r++) {
        const float vv = qkv_c[(uint64_t)(t0 + r) * 8192u + 4096u + h * 128u + tid];
        sTmp[r][tid] = sBeta[r] * vv;
    }
    __syncthreads();
    for (uint32_t r = 0; r < L; r++) {
        float sum = 0.0f;
        for (uint32_t m = 0; m <= r; m++) sum += sA[r][m] * sTmp[m][tid];
        dU[((uint64_t)h * n_tok + (t0 + r)) * 128u + tid] = sum;
        dKdec[((uint64_t)h * n_tok + (t0 + r)) * 128u + tid] = expf(sG[L - 1u] - sG[r]) * sK[r][tid];
    }
}

/* Kernel 2: Inter-chunk state recurrence (grid = (8 col_blocks x 32 heads), block = 128 threads, 16 cols/block). */
__global__ static void q4_gdn_chunk_recur_kernel(float *S_state, float *dVnew, float *dOinter,
                                                 const float *dW, const float *dU, const float *dQ,
                                                 const float *dKdec, const float *dG,
                                                 uint32_t n_tok, uint32_t n_chunks) {
    const uint32_t cb = blockIdx.x, h = blockIdx.y, col0 = cb * 16u;
    const uint32_t tid = threadIdx.x, rr = tid >> 4, cc = tid & 15u; /* 8 rows x 16 cols */
    float *Sh = S_state + (uint64_t)h * 128u * 128u;

    __shared__ __align__(16) float sS[128][20];
    __shared__ float sM[Q4_GDN_BT][129], sC[Q4_GDN_BT][17], sG[Q4_GDN_BT];
    for (uint32_t k = 0; k < 16u; k++) {
        const uint32_t i = rr + k * 8u;
        sS[i][cc] = Sh[i * 128u + col0 + cc];
    }
    __syncthreads();

    const uint32_t r_w = tid >> 2, c_w = tid & 3u; /* 32 rows x 4 groups of 4 cols */
    for (uint32_t ch = 0; ch < n_chunks; ch++) {
        const uint32_t t0 = ch * Q4_GDN_BT;
        const uint32_t L = (n_tok - t0 < Q4_GDN_BT) ? (n_tok - t0) : Q4_GDN_BT;
        if (tid < L) sG[tid] = dG[((uint64_t)h * n_chunks + ch) * Q4_GDN_BT + tid];

        /* Load W[L x 128] into sM and compute Vnew = U - W @ S */
        for (uint32_t r = 0; r < L; r++) sM[r][tid] = dW[((uint64_t)h * n_tok + (t0 + r)) * 128u + tid];
        __syncthreads();
        if (r_w < L) {
            const uint32_t cc4 = c_w * 4u;
            float ws0 = 0.0f, ws1 = 0.0f, ws2 = 0.0f, ws3 = 0.0f;
            #pragma unroll 4
            for (uint32_t i = 0u; i < 128u; i++) {
                const float mv = sM[r_w][i];
                const float4 sv = *(const float4 *)&sS[i][cc4];
                ws0 += mv * sv.x; ws1 += mv * sv.y; ws2 += mv * sv.z; ws3 += mv * sv.w;
            }
            const uint64_t off = ((uint64_t)h * n_tok + (t0 + r_w)) * 128u + col0 + cc4;
            const float4 uv = *(const float4 *)(dU + off);
            const float4 vn = make_float4(uv.x - ws0, uv.y - ws1, uv.z - ws2, uv.w - ws3);
            sC[r_w][cc4] = vn.x; sC[r_w][cc4 + 1u] = vn.y; sC[r_w][cc4 + 2u] = vn.z; sC[r_w][cc4 + 3u] = vn.w;
            *(float4 *)(dVnew + off) = vn;
        }
        __syncthreads();

        /* Load Q[L x 128] into sM and compute Ointer = (exp(G) * Q) @ S */
        for (uint32_t r = 0; r < L; r++) sM[r][tid] = dQ[((uint64_t)h * n_tok + (t0 + r)) * 128u + tid];
        __syncthreads();
        if (r_w < L) {
            const uint32_t cc4 = c_w * 4u;
            float qs0 = 0.0f, qs1 = 0.0f, qs2 = 0.0f, qs3 = 0.0f;
            #pragma unroll 4
            for (uint32_t i = 0u; i < 128u; i++) {
                const float mv = sM[r_w][i];
                const float4 sv = *(const float4 *)&sS[i][cc4];
                qs0 += mv * sv.x; qs1 += mv * sv.y; qs2 += mv * sv.z; qs3 += mv * sv.w;
            }
            const float eg = expf(sG[r_w]);
            const uint64_t off = ((uint64_t)h * n_tok + (t0 + r_w)) * 128u + col0 + cc4;
            *(float4 *)(dOinter + off) = make_float4(eg * qs0, eg * qs1, eg * qs2, eg * qs3);
        }
        __syncthreads();

        /* Load Kdec[L x 128] into sM and update S = exp(G[L-1]) * S + Kdec^T @ Vnew */
        for (uint32_t r = 0; r < L; r++) sM[r][tid] = dKdec[((uint64_t)h * n_tok + (t0 + r)) * 128u + tid];
        __syncthreads();
        const float gdec = expf(sG[L - 1u]);
        for (uint32_t k = 0u; k < 16u; k += 4u) {
            const uint32_t i0 = rr + k * 8u, i1 = i0 + 8u, i2 = i0 + 16u, i3 = i0 + 24u;
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            #pragma unroll 4
            for (uint32_t r = 0u; r < L; r++) {
                const float v = sC[r][cc];
                a0 += sM[r][i0] * v; a1 += sM[r][i1] * v; a2 += sM[r][i2] * v; a3 += sM[r][i3] * v;
            }
            sS[i0][cc] = gdec * sS[i0][cc] + a0; sS[i1][cc] = gdec * sS[i1][cc] + a1;
            sS[i2][cc] = gdec * sS[i2][cc] + a2; sS[i3][cc] = gdec * sS[i3][cc] + a3;
        }
        __syncthreads();
    }

    for (uint32_t k = 0; k < 16u; k++) {
        const uint32_t i = rr + k * 8u;
        Sh[i * 128u + col0 + cc] = sS[i][cc];
    }
}

/* Forward inter-chunk recurrence that snapshots entering state S_ckpt[ch] (8 col_blocks x 32 heads, S0=0). */
__global__ static void q4_gdn_chunk_recur_ckpt_kernel(float *S_ckpt, float *dVnew, float *dOinter,
                                                      const float *dW, const float *dU, const float *dQ,
                                                      const float *dKdec, const float *dG,
                                                      uint32_t n_tok, uint32_t n_chunks) {
    const uint32_t cb = blockIdx.x, h = blockIdx.y, col0 = cb * 16u;
    const uint32_t tid = threadIdx.x, rr = tid >> 4, cc = tid & 15u;
    __shared__ __align__(16) float sS[128][20];
    __shared__ float sM[Q4_GDN_BT][129], sC[Q4_GDN_BT][17], sG[Q4_GDN_BT];
    for (uint32_t k = 0u; k < 16u; k++) sS[rr + k * 8u][cc] = 0.0f;
    __syncthreads();

    const uint32_t r_w = tid >> 2, c_w = tid & 3u;
    for (uint32_t ch = 0u; ch < n_chunks; ch++) {
        const uint32_t t0 = ch * Q4_GDN_BT;
        const uint32_t L = (n_tok - t0 < Q4_GDN_BT) ? (n_tok - t0) : Q4_GDN_BT;
        float *Sc = S_ckpt + ((uint64_t)ch * 32u + h) * 16384u;
        for (uint32_t k = 0u; k < 16u; k++) {
            const uint32_t i = rr + k * 8u;
            Sc[i * 128u + col0 + cc] = sS[i][cc];
        }
        if (tid < L) sG[tid] = dG[((uint64_t)h * n_chunks + ch) * Q4_GDN_BT + tid];

        for (uint32_t r = 0u; r < L; r++) sM[r][tid] = dW[((uint64_t)h * n_tok + (t0 + r)) * 128u + tid];
        __syncthreads();
        if (r_w < L) {
            const uint32_t cc4 = c_w * 4u;
            float ws0 = 0.0f, ws1 = 0.0f, ws2 = 0.0f, ws3 = 0.0f;
            #pragma unroll 4
            for (uint32_t i = 0u; i < 128u; i++) {
                const float mv = sM[r_w][i];
                const float4 sv = *(const float4 *)&sS[i][cc4];
                ws0 += mv * sv.x; ws1 += mv * sv.y; ws2 += mv * sv.z; ws3 += mv * sv.w;
            }
            const uint64_t off = ((uint64_t)h * n_tok + (t0 + r_w)) * 128u + col0 + cc4;
            const float4 uv = *(const float4 *)(dU + off);
            const float4 vn = make_float4(uv.x - ws0, uv.y - ws1, uv.z - ws2, uv.w - ws3);
            sC[r_w][cc4] = vn.x; sC[r_w][cc4 + 1u] = vn.y; sC[r_w][cc4 + 2u] = vn.z; sC[r_w][cc4 + 3u] = vn.w;
            *(float4 *)(dVnew + off) = vn;
        }
        __syncthreads();

        for (uint32_t r = 0u; r < L; r++) sM[r][tid] = dQ[((uint64_t)h * n_tok + (t0 + r)) * 128u + tid];
        __syncthreads();
        if (r_w < L) {
            const uint32_t cc4 = c_w * 4u;
            float qs0 = 0.0f, qs1 = 0.0f, qs2 = 0.0f, qs3 = 0.0f;
            #pragma unroll 4
            for (uint32_t i = 0u; i < 128u; i++) {
                const float mv = sM[r_w][i];
                const float4 sv = *(const float4 *)&sS[i][cc4];
                qs0 += mv * sv.x; qs1 += mv * sv.y; qs2 += mv * sv.z; qs3 += mv * sv.w;
            }
            const float eg = expf(sG[r_w]);
            const uint64_t off = ((uint64_t)h * n_tok + (t0 + r_w)) * 128u + col0 + cc4;
            *(float4 *)(dOinter + off) = make_float4(eg * qs0, eg * qs1, eg * qs2, eg * qs3);
        }
        __syncthreads();

        for (uint32_t r = 0u; r < L; r++) sM[r][tid] = dKdec[((uint64_t)h * n_tok + (t0 + r)) * 128u + tid];
        __syncthreads();
        const float gdec = expf(sG[L - 1u]);
        for (uint32_t k = 0u; k < 16u; k += 4u) {
            const uint32_t i0 = rr + k * 8u, i1 = i0 + 8u, i2 = i0 + 16u, i3 = i0 + 24u;
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            #pragma unroll 4
            for (uint32_t r = 0u; r < L; r++) {
                const float v = sC[r][cc];
                a0 += sM[r][i0] * v; a1 += sM[r][i1] * v; a2 += sM[r][i2] * v; a3 += sM[r][i3] * v;
            }
            sS[i0][cc] = gdec * sS[i0][cc] + a0; sS[i1][cc] = gdec * sS[i1][cc] + a1;
            sS[i2][cc] = gdec * sS[i2][cc] + a2; sS[i3][cc] = gdec * sS[i3][cc] + a3;
        }
        __syncthreads();
    }
}

/* Kernel 3: Intra-chunk causal output + RMSNorm + SiLU(z) gate (1 chunk x 1 head). */
__global__ static void q4_gdn_chunk_out_kernel(float *out, const float *dQ, const float *dVnew,
                                               const float *dOinter, const float *dG, const float *qkv_c,
                                               const float *z_gate, const float *norm_w, uint32_t n_tok,
                                               uint32_t n_chunks, float eps) {
    const uint32_t ch = blockIdx.x, h = blockIdx.y, kh = h >> 1;
    const uint32_t t0 = ch * Q4_GDN_BT;
    const uint32_t L = (n_tok - t0 < Q4_GDN_BT) ? (n_tok - t0) : Q4_GDN_BT;
    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;

    __shared__ float sQ[Q4_GDN_BT][129], sKV[Q4_GDN_BT][129], sA[Q4_GDN_BT][Q4_GDN_BT + 1u];
    __shared__ float sG[Q4_GDN_BT], sRed[8];

    const float nw = norm_w[tid];
    if (tid < L) sG[tid] = dG[((uint64_t)h * n_chunks + ch) * Q4_GDN_BT + tid];
    for (uint32_t r = 0; r < L; r++) {
        const uint32_t t = t0 + r;
        sQ[r][tid] = dQ[((uint64_t)h * n_tok + t) * 128u + tid];
        const float kv = qkv_c[(uint64_t)t * 8192u + 2048u + kh * 128u + tid];
        const float rk = q4_gdn_warp_sum(kv * kv);
        if (lane == 0) sRed[warp] = rk;
        __syncthreads();
        if (tid == 0) sRed[4] = rsqrtf(sRed[0] + sRed[1] + sRed[2] + sRed[3] + eps);
        __syncthreads();
        sKV[r][tid] = kv * sRed[4];
    }
    __syncthreads();

    for (uint32_t r = 0; r < L; r++) {
        for (uint32_t m = warp; m <= r; m += 4u) {
            float dot = 0.0f;
            for (uint32_t d = lane; d < 128u; d += 32u) dot += sQ[r][d] * sKV[m][d];
            dot = q4_gdn_warp_sum(dot);
            if (lane == 0) sA[r][m] = expf(sG[r] - sG[m]) * dot;
        }
    }
    __syncthreads();
    for (uint32_t r = 0; r < L; r++) sKV[r][tid] = dVnew[((uint64_t)h * n_tok + t0 + r) * 128u + tid];
    __syncthreads();

    for (uint32_t r = 0; r < L; r++) {
        const uint32_t t = t0 + r;
        float intra = 0.0f;
        for (uint32_t m = 0; m <= r; m++) intra += sA[r][m] * sKV[m][tid];
        const float o_bf = v41_bf16r(dOinter[((uint64_t)h * n_tok + t) * 128u + tid] + intra);
        const float ro = q4_gdn_warp_sum(o_bf * o_bf);
        if (lane == 0) sRed[warp] = ro;
        __syncthreads();
        if (tid == 0) sRed[4] = rsqrtf((sRed[0] + sRed[1] + sRed[2] + sRed[3]) / 128.0f + eps);
        __syncthreads();
        const float onorm = v41_bf16r(v41_bf16r(o_bf * sRed[4]) * nw);
        const float zv = v41_bf16r(z_gate[(uint64_t)t * 4096u + h * 128u + tid]);
        const float zsig = 1.0f / (1.0f + expf(-zv));
        out[(uint64_t)t * 4096u + h * 128u + tid] = v41_bf16r(onorm * zsig);
        __syncthreads();
    }
}
