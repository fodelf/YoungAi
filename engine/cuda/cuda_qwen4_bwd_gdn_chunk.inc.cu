/* cuda_qwen4_bwd_gdn.inc.cu — Chunkwise parallel WY Gated DeltaNet (GDN) backward kernels (BT=32, FP32).
 * Exact mathematical adjoint of cuda_qwen4_gdn_chunk.inc.cu; eliminates the legacy 32-block serial scan
 * and per-thread float[128] local-memory spills across all 30 GDN layers. */

static v41_scratch g_q4_gdn_ckpt, g_q4_gdn_gs_ckpt;
static v41_scratch g_q4_gdn_goraw, g_q4_gdn_gvnew, g_q4_gdn_gq, g_q4_gdn_gk;
static v41_scratch g_q4_gdn_gw, g_q4_gdn_gkdec, g_q4_gdn_gg, g_q4_gdn_glast;

/* Forward inter-chunk recurrence that also snapshots entering state S_ckpt[ch] (8 col_blocks x 32 heads). */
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

/* Bwd Kernel 1: Norm/gate adjoint + intra-chunk C adjoint (all nc x 32 chunks in parallel). */
__global__ static void q4_gdn_bwd_out_kernel(float *g_z, float *dGoraw, float *dGvnew, float *dGq,
                                             float *dGk, float *dGG, const float *g_out,
                                             const float *dQ, const float *dVnew, const float *dOinter,
                                             const float *dG, const float *qkv_c, const float *z_gate,
                                             const float *norm_w, uint32_t n_tok, uint32_t n_chunks,
                                             float eps) {
    const uint32_t ch = blockIdx.x, h = blockIdx.y, kh = h >> 1;
    const uint32_t t0 = ch * Q4_GDN_BT;
    const uint32_t L = (n_tok - t0 < Q4_GDN_BT) ? (n_tok - t0) : Q4_GDN_BT;
    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;

    __shared__ float sA[Q4_GDN_BT][129], sB[Q4_GDN_BT][129];
    __shared__ float sC[Q4_GDN_BT][Q4_GDN_BT + 1u], sP[Q4_GDN_BT][Q4_GDN_BT + 1u];
    __shared__ float sG[Q4_GDN_BT], sGG[Q4_GDN_BT], sRed[8];

    const float nw = norm_w[tid];
    if (tid < L) { sG[tid] = dG[((uint64_t)h * n_chunks + ch) * Q4_GDN_BT + tid]; sGG[tid] = 0.0f; }
    for (uint32_t r = 0u; r < L; r++) {
        const uint32_t t = t0 + r;
        sA[r][tid] = dQ[((uint64_t)h * n_tok + t) * 128u + tid];
        const float kv = qkv_c[(uint64_t)t * 8192u + 2048u + kh * 128u + tid];
        const float rk = q4_gdn_warp_sum(kv * kv);
        if (lane == 0u) sRed[warp] = rk;
        __syncthreads();
        if (tid == 0u) sRed[4] = rsqrtf(sRed[0] + sRed[1] + sRed[2] + sRed[3] + eps);
        __syncthreads();
        sB[r][tid] = kv * sRed[4];
    }
    __syncthreads();

    for (uint32_t r = 0u; r < L; r++) {
        for (uint32_t m = warp; m <= r; m += 4u) {
            float dot = 0.0f;
            for (uint32_t d = lane; d < 128u; d += 32u) dot += sA[r][d] * sB[m][d];
            dot = q4_gdn_warp_sum(dot);
            if (lane == 0u) sC[r][m] = expf(sG[r] - sG[m]) * dot;
        }
    }
    __syncthreads();

    /* Save normalized K temporarily in dGk (overwritten below) so we can reuse sA=Vnew, sB=g_oraw. */
    for (uint32_t r = 0u; r < L; r++) {
        const uint64_t off = ((uint64_t)h * n_tok + (t0 + r)) * 128u + tid;
        dGk[off] = sB[r][tid];
        sA[r][tid] = dVnew[off];
    }
    __syncthreads();

    for (uint32_t r = 0u; r < L; r++) {
        const uint32_t t = t0 + r;
        const uint64_t hoff = ((uint64_t)h * n_tok + t) * 128u + tid;
        const uint64_t goff = (uint64_t)t * 4096u + h * 128u + tid;
        float intra = 0.0f;
        for (uint32_t m = 0u; m <= r; m++) intra += sC[r][m] * sA[m][tid];
        const float oi = dOinter[hoff];
        const float o_bf = v41_bf16r(oi + intra);
        const float ro = q4_gdn_warp_sum(o_bf * o_bf);
        if (lane == 0u) sRed[warp] = ro;
        __syncthreads();
        if (tid == 0u) sRed[4] = rsqrtf((sRed[0] + sRed[1] + sRed[2] + sRed[3]) / 128.0f + eps);
        __syncthreads();
        const float inv_o = sRed[4];
        const float onorm = v41_bf16r(v41_bf16r(o_bf * inv_o) * nw);
        const float zv = v41_bf16r(z_gate[goff]);
        const float zsig = 1.0f / (1.0f + expf(-zv));
        const float gy = g_out[goff];
        g_z[goff] = gy * onorm * zsig * (1.0f - zsig);
        const float g_onorm = gy * zsig;
        const float rg = q4_gdn_warp_sum(nw * g_onorm * o_bf);
        if (lane == 0u) sRed[warp] = rg;
        __syncthreads();
        if (tid == 0u) sRed[4] = inv_o * inv_o * inv_o * (sRed[0] + sRed[1] + sRed[2] + sRed[3]) / 128.0f;
        __syncthreads();
        const float g_o = inv_o * nw * g_onorm - o_bf * sRed[4];
        sB[r][tid] = g_o;
        dGoraw[hoff] = g_o;
        const float goi = q4_gdn_warp_sum(g_o * oi);
        if (lane == 0u) sRed[warp] = goi;
        __syncthreads();
        if (tid == 0u) sGG[r] = sRed[0] + sRed[1] + sRed[2] + sRed[3];
        __syncthreads();
    }

    for (uint32_t m = 0u; m < L; m++) {
        float acc = 0.0f;
        for (uint32_t r = m; r < L; r++) acc += sC[r][m] * sB[r][tid];
        dGvnew[((uint64_t)h * n_tok + (t0 + m)) * 128u + tid] = acc;
    }

    for (uint32_t r = 0u; r < L; r++) {
        for (uint32_t m = warp; m <= r; m += 4u) {
            float dot = 0.0f;
            for (uint32_t d = lane; d < 128u; d += 32u) dot += sB[r][d] * sA[m][d];
            dot = q4_gdn_warp_sum(dot);
            if (lane == 0u) sP[r][m] = dot;
        }
    }
    __syncthreads();

    if (tid < L) {
        float g_add = 0.0f;
        for (uint32_t m = 0u; m <= tid; m++) g_add += sP[tid][m] * sC[tid][m];
        for (uint32_t p = tid; p < L; p++) g_add -= sP[p][tid] * sC[p][tid];
        dGG[((uint64_t)h * n_chunks + ch) * Q4_GDN_BT + tid] = sGG[tid] + g_add;
    }
    for (uint32_t r = 0u; r < L; r++) {
        if (tid <= r) sP[r][tid] *= expf(sG[r] - sG[tid]);
    }
    __syncthreads();

    /* Load Q into sA and normalized K (saved in dGk) into sB -> compute intra-chunk g_q and g_k. */
    for (uint32_t r = 0u; r < L; r++) {
        const uint64_t off = ((uint64_t)h * n_tok + (t0 + r)) * 128u + tid;
        sA[r][tid] = dQ[off];
        sB[r][tid] = dGk[off];
    }
    __syncthreads();
    for (uint32_t r = 0u; r < L; r++) {
        float gq = 0.0f, gk = 0.0f;
        for (uint32_t m = 0u; m <= r; m++) gq += sP[r][m] * sB[m][tid];
        for (uint32_t p = r; p < L; p++) gk += sP[p][r] * sA[p][tid];
        const uint64_t off = ((uint64_t)h * n_tok + (t0 + r)) * 128u + tid;
        dGq[off] = gq;
        dGk[off] = gk;
    }
}

/* Bwd Kernel 2: Reverse inter-chunk state gradient recurrence (8 col_blocks x 32 heads, sGS in smem). */
__global__ static void q4_gdn_bwd_recur_kernel(float *dGS_ckpt, float *dGvnew, const float *dKdec,
                                               const float *dW, const float *dQ, const float *dGoraw,
                                               const float *dG, uint32_t n_tok, uint32_t n_chunks) {
    const uint32_t cb = blockIdx.x, h = blockIdx.y, col0 = cb * 16u;
    const uint32_t tid = threadIdx.x, rr = tid >> 4, cc = tid & 15u;
    __shared__ __align__(16) float sGS[128][20];
    __shared__ float sM[Q4_GDN_BT][129], sC[Q4_GDN_BT][17], sG[Q4_GDN_BT];
    for (uint32_t k = 0u; k < 16u; k++) sGS[rr + k * 8u][cc] = 0.0f;
    __syncthreads();

    const uint32_t r_w = tid >> 2, c_w = tid & 3u;
    for (int chi = (int)n_chunks - 1; chi >= 0; chi--) {
        const uint32_t ch = (uint32_t)chi, t0 = ch * Q4_GDN_BT;
        const uint32_t L = (n_tok - t0 < Q4_GDN_BT) ? (n_tok - t0) : Q4_GDN_BT;
        float *GSc = dGS_ckpt + ((uint64_t)ch * 32u + h) * 16384u;
        for (uint32_t k = 0u; k < 16u; k++) {
            const uint32_t i = rr + k * 8u;
            GSc[i * 128u + col0 + cc] = sGS[i][cc];
        }
        if (tid < L) sG[tid] = dG[((uint64_t)h * n_chunks + ch) * Q4_GDN_BT + tid];

        for (uint32_t r = 0u; r < L; r++) sM[r][tid] = dKdec[((uint64_t)h * n_tok + (t0 + r)) * 128u + tid];
        __syncthreads();
        if (r_w < L) {
            const uint32_t cc4 = c_w * 4u;
            float ks0 = 0.0f, ks1 = 0.0f, ks2 = 0.0f, ks3 = 0.0f;
            #pragma unroll 4
            for (uint32_t i = 0u; i < 128u; i++) {
                const float mv = sM[r_w][i];
                const float4 sv = *(const float4 *)&sGS[i][cc4];
                ks0 += mv * sv.x; ks1 += mv * sv.y; ks2 += mv * sv.z; ks3 += mv * sv.w;
            }
            const uint64_t off = ((uint64_t)h * n_tok + (t0 + r_w)) * 128u + col0 + cc4;
            const float4 iv = *(const float4 *)(dGvnew + off);
            const float4 gv = make_float4(iv.x + ks0, iv.y + ks1, iv.z + ks2, iv.w + ks3);
            sC[r_w][cc4] = gv.x; sC[r_w][cc4 + 1u] = gv.y; sC[r_w][cc4 + 2u] = gv.z; sC[r_w][cc4 + 3u] = gv.w;
            *(float4 *)(dGvnew + off) = gv;
        }
        __syncthreads();

        for (uint32_t r = 0u; r < L; r++) sM[r][tid] = dW[((uint64_t)h * n_tok + (t0 + r)) * 128u + tid];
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
            sGS[i0][cc] = gdec * sGS[i0][cc] - a0; sGS[i1][cc] = gdec * sGS[i1][cc] - a1;
            sGS[i2][cc] = gdec * sGS[i2][cc] - a2; sGS[i3][cc] = gdec * sGS[i3][cc] - a3;
        }
        __syncthreads();

        for (uint32_t r = 0u; r < L; r++) {
            sM[r][tid] = expf(sG[r]) * dQ[((uint64_t)h * n_tok + (t0 + r)) * 128u + tid];
        }
        if (r_w < L) {
            const uint32_t cc4 = c_w * 4u;
            const uint64_t off = ((uint64_t)h * n_tok + (t0 + r_w)) * 128u + col0 + cc4;
            const float4 gv = *(const float4 *)(dGoraw + off);
            sC[r_w][cc4] = gv.x; sC[r_w][cc4 + 1u] = gv.y; sC[r_w][cc4 + 2u] = gv.z; sC[r_w][cc4 + 3u] = gv.w;
        }
        __syncthreads();
        for (uint32_t k = 0u; k < 16u; k += 4u) {
            const uint32_t i0 = rr + k * 8u, i1 = i0 + 8u, i2 = i0 + 16u, i3 = i0 + 24u;
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            #pragma unroll 4
            for (uint32_t r = 0u; r < L; r++) {
                const float v = sC[r][cc];
                a0 += sM[r][i0] * v; a1 += sM[r][i1] * v; a2 += sM[r][i2] * v; a3 += sM[r][i3] * v;
            }
            sGS[i0][cc] += a0; sGS[i1][cc] += a1; sGS[i2][cc] += a2; sGS[i3][cc] += a3;
        }
        __syncthreads();
    }
}

/* Bwd Kernel 3: Inter-chunk contractions with S_ckpt and dGS_ckpt (coalesced float4 per warp). */
