/* cuda_qwen4_bwd_gdn.inc.cu — Chunkwise WY GDN backward inter-chunk & prep adjoints (include after cuda_qwen4_bwd_gdn_chunk.inc.cu). */

/* 2D register-tiled FP32 inter-chunk adjoint: grid = (nc, 32, 4), block = 256 (zero warp shuffles, coalesced float4). */
__global__ static void q4_gdn_bwd_inter_kernel(float *dGq, float *dGW, float *dGKdec, float *dGlast,
                                               const float *S_ckpt, const float *dGS_ckpt,
                                               const float *dGoraw, const float *dGvnew,
                                               const float *dVnew, const float *dG,
                                               uint32_t n_tok, uint32_t n_chunks) {
    const uint32_t ch = blockIdx.x, h = blockIdx.y, i0 = blockIdx.z * 32u;
    const uint32_t t0 = ch * Q4_GDN_BT;
    const uint32_t L = (n_tok - t0 < Q4_GDN_BT) ? (n_tok - t0) : Q4_GDN_BT;
    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    const uint32_t tr = tid >> 4, ti = tid & 15u;
    const uint32_t lr = tid >> 3, lc = (tid & 7u) * 4u;

    __shared__ float sS[32][33], sGS[32][33], sGo[32][33], sGv[32][33], sVn[32][33];
    __shared__ float sG[Q4_GDN_BT], sRed[8];

    if (tid < L) sG[tid] = dG[((uint64_t)h * n_chunks + ch) * Q4_GDN_BT + tid];
    __syncthreads();

    const float *Sc = S_ckpt + ((uint64_t)ch * 32u + h) * 16384u;
    const float *GSc = dGS_ckpt + ((uint64_t)ch * 32u + h) * 16384u;
    float glast = 0.0f;

    for (uint32_t r_base = 0u; r_base < L; r_base += 32u) {
        const uint32_t nr = (L - r_base < 32u) ? (L - r_base) : 32u;
        float dq[2][2] = {{0, 0}, {0, 0}};
        float dw[2][2] = {{0, 0}, {0, 0}};
        float dk[2][2] = {{0, 0}, {0, 0}};

        for (uint32_t j0 = 0u; j0 < 128u; j0 += 32u) {
            const float4 sv = *(const float4 *)(Sc + (uint64_t)(i0 + lr) * 128u + j0 + lc);
            const float4 gsv = *(const float4 *)(GSc + (uint64_t)(i0 + lr) * 128u + j0 + lc);
            if (r_base == 0u) glast += sv.x * gsv.x + sv.y * gsv.y + sv.z * gsv.z + sv.w * gsv.w;
            sS[lr][lc] = sv.x; sS[lr][lc + 1u] = sv.y; sS[lr][lc + 2u] = sv.z; sS[lr][lc + 3u] = sv.w;
            sGS[lr][lc] = gsv.x; sGS[lr][lc + 1u] = gsv.y; sGS[lr][lc + 2u] = gsv.z; sGS[lr][lc + 3u] = gsv.w;

            const float4 zero4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            const uint64_t off = ((uint64_t)h * n_tok + (t0 + r_base + lr)) * 128u + j0 + lc;
            const float4 go = (lr < nr) ? *(const float4 *)(dGoraw + off) : zero4;
            const float4 gv = (lr < nr) ? *(const float4 *)(dGvnew + off) : zero4;
            const float4 vn = (lr < nr) ? *(const float4 *)(dVnew + off) : zero4;
            sGo[lr][lc] = go.x; sGo[lr][lc + 1u] = go.y; sGo[lr][lc + 2u] = go.z; sGo[lr][lc + 3u] = go.w;
            sGv[lr][lc] = gv.x; sGv[lr][lc + 1u] = gv.y; sGv[lr][lc + 2u] = gv.z; sGv[lr][lc + 3u] = gv.w;
            sVn[lr][lc] = vn.x; sVn[lr][lc + 1u] = vn.y; sVn[lr][lc + 2u] = vn.z; sVn[lr][lc + 3u] = vn.w;
            __syncthreads();

            #pragma unroll 8
            for (uint32_t jj = 0u; jj < 32u; jj++) {
                const float go0 = sGo[tr][jj], go1 = sGo[tr + 16u][jj];
                const float gv0 = sGv[tr][jj], gv1 = sGv[tr + 16u][jj];
                const float vn0 = sVn[tr][jj], vn1 = sVn[tr + 16u][jj];
                const float s0 = sS[ti][jj], s1 = sS[ti + 16u][jj];
                const float gs0 = sGS[ti][jj], gs1 = sGS[ti + 16u][jj];
                dq[0][0] += go0 * s0;  dq[0][1] += go0 * s1;
                dq[1][0] += go1 * s0;  dq[1][1] += go1 * s1;
                dw[0][0] += gv0 * s0;  dw[0][1] += gv0 * s1;
                dw[1][0] += gv1 * s0;  dw[1][1] += gv1 * s1;
                dk[0][0] += vn0 * gs0; dk[0][1] += vn0 * gs1;
                dk[1][0] += vn1 * gs0; dk[1][1] += vn1 * gs1;
            }
            __syncthreads();
        }

        #pragma unroll
        for (uint32_t a = 0u; a < 2u; a++) {
            const uint32_t rl = tr + a * 16u;
            if (rl >= nr) continue;
            const uint32_t r = r_base + rl;
            const float eg = expf(sG[r]);
            #pragma unroll
            for (uint32_t b = 0u; b < 2u; b++) {
                const uint32_t i = i0 + ti + b * 16u;
                const uint64_t off = ((uint64_t)h * n_tok + (t0 + r)) * 128u + i;
                dGq[off] += eg * dq[a][b];
                dGW[off] = -dw[a][b];
                dGKdec[off] = dk[a][b];
            }
        }
    }

    glast = q4_gdn_warp_sum(glast);
    if (lane == 0u) sRed[warp] = glast;
    __syncthreads();
    if (tid == 0u) {
        float tot = 0.0f;
        #pragma unroll
        for (uint32_t w = 0u; w < 8u; w++) tot += sRed[w];
        atomicAdd(&dGlast[(uint64_t)h * n_chunks + ch], expf(sG[L - 1u]) * tot);
    }
}

/* Bwd Kernel 4: 8-warp (256 threads) WY inverse adjoint + final Q/K/V/a/b gradients (zero inner-loop barriers). */
__global__ static void q4_gdn_bwd_prep_kernel(float *g_qkv_c, float *g_a, float *g_b,
                                              float *dGW, float *dGvnew, float *dGk,
                                              const float *dGq, const float *dGKdec,
                                              const float *dW, const float *dU, const float *dGG,
                                              const float *dGlast, const float *qkv_c,
                                              const float *a_raw, const float *b_raw,
                                              const float *a_w, const float *dt_bias,
                                              uint32_t n_tok, uint32_t n_chunks, float eps) {
    const uint32_t ch = blockIdx.x, h = blockIdx.y, kh = h >> 1;
    const uint32_t t0 = ch * Q4_GDN_BT;
    const uint32_t L = (n_tok - t0 < Q4_GDN_BT) ? (n_tok - t0) : Q4_GDN_BT;
    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u, j4 = lane * 4u;
    const uint32_t r_half = tid >> 7, d128 = tid & 127u;

    __shared__ float sK[Q4_GDN_BT][128], sTmp[Q4_GDN_BT][128];
    __shared__ float sM[Q4_GDN_BT][Q4_GDN_BT + 1u], sA[Q4_GDN_BT][Q4_GDN_BT + 1u];
    __shared__ float sG[Q4_GDN_BT], sBeta[Q4_GDN_BT], sXa[Q4_GDN_BT], sGG[Q4_GDN_BT];
    __shared__ float sGbeta[Q4_GDN_BT], sRq[Q4_GDN_BT], sRk[Q4_GDN_BT], sGlastPart[Q4_GDN_BT];

    const float aw = a_w[h], dt = dt_bias[h];
    if (tid < L) {
        sGG[tid] = dGG[((uint64_t)h * n_chunks + ch) * Q4_GDN_BT + tid];
        sGbeta[tid] = 0.0f;
        const uint32_t t = t0 + tid;
        const float x = v41_bf16r(a_raw[(uint64_t)t * 32u + h]) + dt;
        sXa[tid] = x;
        sG[tid] = aw * (x > 20.0f ? x : log1pf(expf(x)));
        const float bv = v41_bf16r(b_raw[(uint64_t)t * 32u + h]);
        sBeta[tid] = v41_bf16r(1.0f / (1.0f + expf(-bv)));
    }
    for (uint32_t r = warp; r < L; r += 8u) {
        const float *row = qkv_c + (uint64_t)(t0 + r) * 8192u;
        const float4 qv = *(const float4 *)(row + kh * 128u + j4);
        const float4 kv = *(const float4 *)(row + 2048u + kh * 128u + j4);
        const float rq = rsqrtf(q4_gdn_warp_sum(qv.x * qv.x + qv.y * qv.y + qv.z * qv.z + qv.w * qv.w) + eps);
        const float rk = rsqrtf(q4_gdn_warp_sum(kv.x * kv.x + kv.y * kv.y + kv.z * kv.z + kv.w * kv.w) + eps);
        if (lane == 0u) { sRq[r] = rq; sRk[r] = rk; }
        *(float4 *)&sK[r][j4] = make_float4(kv.x * rk, kv.y * rk, kv.z * rk, kv.w * rk);
    }
    __syncthreads();
    if (tid == 0u) {
        float run = 0.0f;
        for (uint32_t r = 0u; r < L; r++) { run += sG[r]; sG[r] = run; }
    }
    __syncthreads();

    for (uint32_t r = 0u; r < L; r++) {
        for (uint32_t m = warp; m < r; m += 8u) {
            const float4 kr = *(const float4 *)&sK[r][j4];
            const float4 km = *(const float4 *)&sK[m][j4];
            const float dot = q4_gdn_warp_sum(kr.x * km.x + kr.y * km.y + kr.z * km.z + kr.w * km.w);
            if (lane == 0u) sM[r][m] = sBeta[r] * expf(sG[r] - sG[m]) * dot;
        }
        if (tid >= r && tid < L) sM[r][tid] = 0.0f;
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

    /* g_K_tilde = A^T @ dGW, g_V_tilde = A^T @ dGvnew (2 rows in parallel via r_half). */
    for (uint32_t r = r_half; r < L; r += 2u) sTmp[r][d128] = dGW[((uint64_t)h * n_tok + (t0 + r)) * 128u + d128];
    __syncthreads();
    for (uint32_t r = r_half; r < L; r += 2u) {
        float sum = 0.0f;
        for (uint32_t p = r; p < L; p++) sum += sA[p][r] * sTmp[p][d128];
        dGW[((uint64_t)h * n_tok + (t0 + r)) * 128u + d128] = sum;
    }
    __syncthreads();
    for (uint32_t r = r_half; r < L; r += 2u) sTmp[r][d128] = dGvnew[((uint64_t)h * n_tok + (t0 + r)) * 128u + d128];
    __syncthreads();
    for (uint32_t r = r_half; r < L; r += 2u) {
        float sum = 0.0f;
        for (uint32_t p = r; p < L; p++) sum += sA[p][r] * sTmp[p][d128];
        dGvnew[((uint64_t)h * n_tok + (t0 + r)) * 128u + d128] = sum;
    }
    __syncthreads();

    /* K_tilde terms + load W into sTmp and g_K_tilde into sK (8 rows in parallel, zero inner barriers). */
    for (uint32_t r = warp; r < L; r += 8u) {
        const uint64_t off = ((uint64_t)h * n_tok + (t0 + r)) * 128u + j4;
        const float4 gkt = *(const float4 *)(dGW + off);
        const float4 kv = *(const float4 *)&sK[r][j4];
        const float be = sBeta[r] * expf(sG[r]);
        float4 gk = *(const float4 *)(dGk + off);
        gk.x += be * gkt.x; gk.y += be * gkt.y; gk.z += be * gkt.z; gk.w += be * gkt.w;
        *(float4 *)(dGk + off) = gk;
        const float s = q4_gdn_warp_sum(gkt.x * kv.x + gkt.y * kv.y + gkt.z * kv.z + gkt.w * kv.w);
        if (lane == 0u) {
            sGbeta[r] += expf(sG[r]) * s;
            sGG[r] += be * s;
        }
        *(float4 *)&sTmp[r][j4] = *(const float4 *)(dW + off);
        *(float4 *)&sK[r][j4] = gkt;
    }
    __syncthreads();
    for (uint32_t r = 0u; r < L; r++) {
        for (uint32_t m = warp; m < r; m += 8u) {
            const float4 a = *(const float4 *)&sK[r][j4];
            const float4 b = *(const float4 *)&sTmp[m][j4];
            const float dot = q4_gdn_warp_sum(a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w);
            if (lane == 0u) sA[r][m] = -dot;
        }
    }
    __syncthreads();

    /* V_tilde terms: write g_v, accumulate g_beta, and g_M -= g_V_tilde . U. */
    for (uint32_t r = warp; r < L; r += 8u) {
        const uint32_t t = t0 + r;
        const uint64_t off = ((uint64_t)h * n_tok + t) * 128u + j4;
        const float4 gvt = *(const float4 *)(dGvnew + off);
        const float4 vv = *(const float4 *)(qkv_c + (uint64_t)t * 8192u + 4096u + h * 128u + j4);
        const float br = sBeta[r];
        *(float4 *)(g_qkv_c + (uint64_t)t * 8192u + 4096u + h * 128u + j4) =
            make_float4(br * gvt.x, br * gvt.y, br * gvt.z, br * gvt.w);
        const float s = q4_gdn_warp_sum(gvt.x * vv.x + gvt.y * vv.y + gvt.z * vv.z + gvt.w * vv.w);
        if (lane == 0u) sGbeta[r] += s;
        *(float4 *)&sK[r][j4] = gvt;
        *(float4 *)&sTmp[r][j4] = *(const float4 *)(dU + off);
    }
    __syncthreads();
    for (uint32_t r = 0u; r < L; r++) {
        for (uint32_t m = warp; m < r; m += 8u) {
            const float4 a = *(const float4 *)&sK[r][j4];
            const float4 b = *(const float4 *)&sTmp[m][j4];
            const float dot = q4_gdn_warp_sum(a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w);
            if (lane == 0u) sA[r][m] -= dot;
        }
    }
    __syncthreads();

    /* Restore normalized K into sK; reuse sM[r][m] / sBeta[r] == exp(G[r]-G[m]) * (K[r].K[m]) (no 4th K.K^T pass!). */
    for (uint32_t r = r_half; r < L; r += 2u) {
        const uint32_t t = t0 + r;
        sK[r][d128] = qkv_c[(uint64_t)t * 8192u + 2048u + kh * 128u + d128] * sRk[r];
    }
    __syncthreads();
    for (uint32_t idx = tid; idx < L * L; idx += 256u) {
        const uint32_t r = idx / L, m = idx - r * L;
        if (m < r) {
            const float gm = sA[r][m];
            const float br = sBeta[r];
            const float erm = expf(sG[r] - sG[m]);
            float erm_dot;
            if (br > 1e-12f) {
                erm_dot = sM[r][m] / br;
            } else {
                float dot = 0.0f;
                for (uint32_t d = 0u; d < 128u; d++) dot += sK[r][d] * sK[m][d];
                erm_dot = erm * dot;
            }
            sTmp[r][m] = gm * erm_dot;
            sM[r][m] = gm * sM[r][m];
            sA[r][m] = gm * br * erm;
        }
    }
    __syncthreads();

    if (tid < L) {
        float gb_add = 0.0f, gg_add = 0.0f;
        for (uint32_t m = 0u; m < tid; m++) { gb_add += sTmp[tid][m]; gg_add += sM[tid][m]; }
        for (uint32_t p = tid + 1u; p < L; p++) gg_add -= sM[p][tid];
        sGbeta[tid] += gb_add;
        sGG[tid] += gg_add;
    }
    __syncthreads();

    /* Kdec[r] = exp(G[L-1] - G[r]) * k[r] contribution to g_k and g_G, plus dGlast. */
    for (uint32_t r = warp; r < L; r += 8u) {
        const uint64_t off = ((uint64_t)h * n_tok + (t0 + r)) * 128u + j4;
        const float eg = expf(sG[L - 1u] - sG[r]);
        const float4 gkd_raw = *(const float4 *)(dGKdec + off);
        const float4 gkd = make_float4(gkd_raw.x * eg, gkd_raw.y * eg, gkd_raw.z * eg, gkd_raw.w * eg);
        const float4 kr = *(const float4 *)&sK[r][j4];
        const float s = q4_gdn_warp_sum(gkd.x * kr.x + gkd.y * kr.y + gkd.z * kr.z + gkd.w * kr.w);
        if (lane == 0u) {
            sGG[r] -= s;
            sGlastPart[r] = s;
        }
    }
    __syncthreads();
    for (uint32_t r = r_half; r < L; r += 2u) {
        const uint64_t off = ((uint64_t)h * n_tok + (t0 + r)) * 128u + d128;
        const float eg = expf(sG[L - 1u] - sG[r]);
        float gk = dGk[off] + dGKdec[off] * eg;
        for (uint32_t m = 0u; m < r; m++) gk += sA[r][m] * sK[m][d128];
        for (uint32_t p = r + 1u; p < L; p++) gk += sA[p][r] * sK[p][d128];
        sTmp[r][d128] = gk;
    }
    if (tid == 0u) {
        float glast_acc = dGlast[(uint64_t)h * n_chunks + ch];
        for (uint32_t r = 0u; r < L; r++) glast_acc += sGlastPart[r];
        sGG[L - 1u] += glast_acc;
        float rev = 0.0f;
        for (int r = (int)L - 1; r >= 0; r--) { rev += sGG[r]; sGG[r] = rev; }
    }
    __syncthreads();

    if (tid < L) {
        const uint32_t t = t0 + tid;
        const float x = sXa[tid];
        const float dsp = x > 20.0f ? 1.0f : (1.0f / (1.0f + expf(-x)));
        g_a[(uint64_t)t * 32u + h] = sGG[tid] * aw * dsp;
        g_b[(uint64_t)t * 32u + h] = sGbeta[tid] * sBeta[tid] * (1.0f - sBeta[tid]);
    }

    for (uint32_t r = warp; r < L; r += 8u) {
        const uint32_t t = t0 + r;
        const uint64_t hoff = ((uint64_t)h * n_tok + t) * 128u + j4;
        const float *row = qkv_c + (uint64_t)t * 8192u;
        const float4 qv = *(const float4 *)(row + kh * 128u + j4);
        const float4 kv = *(const float4 *)(row + 2048u + kh * 128u + j4);
        const float4 gq0 = *(const float4 *)(dGq + hoff);
        const float sc = 0.08838834764831845f;
        const float4 gqh = make_float4(gq0.x * sc, gq0.y * sc, gq0.z * sc, gq0.w * sc);
        const float4 gkh = *(const float4 *)&sTmp[r][j4];
        const float dq = q4_gdn_warp_sum(gqh.x * qv.x + gqh.y * qv.y + gqh.z * qv.z + gqh.w * qv.w);
        const float dk = q4_gdn_warp_sum(gkh.x * kv.x + gkh.y * kv.y + gkh.z * kv.z + gkh.w * kv.w);
        const float rq = sRq[r], rk = sRk[r], rq2 = rq * rq * dq, rk2 = rk * rk * dk;
        float *gq_dst = g_qkv_c + (uint64_t)t * 8192u + kh * 128u + j4;
        float *gk_dst = g_qkv_c + (uint64_t)t * 8192u + 2048u + kh * 128u + j4;
        atomicAdd(gq_dst + 0u, rq * (gqh.x - rq2 * qv.x));
        atomicAdd(gq_dst + 1u, rq * (gqh.y - rq2 * qv.y));
        atomicAdd(gq_dst + 2u, rq * (gqh.z - rq2 * qv.z));
        atomicAdd(gq_dst + 3u, rq * (gqh.w - rq2 * qv.w));
        atomicAdd(gk_dst + 0u, rk * (gkh.x - rk2 * kv.x));
        atomicAdd(gk_dst + 1u, rk * (gkh.y - rk2 * kv.y));
        atomicAdd(gk_dst + 2u, rk * (gkh.z - rk2 * kv.z));
        atomicAdd(gk_dst + 3u, rk * (gkh.w - rk2 * kv.w));
    }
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

    const uint32_t nc = (n_tok + Q4_GDN_BT - 1u) / Q4_GDN_BT;
    const uint64_t hnd = 32ull * n_tok * 128u * 4u;
    const uint64_t hcg = 32ull * nc * Q4_GDN_BT * 4u;
    const uint64_t ckb = (uint64_t)nc * 32u * 16384u * 4u;

    const int use_c = (g_q4gdn_cslot && !g_q4gdn_csave && n_tok >= Q4_GDN_BT && g_q4gdn_cslot->ckpt);
    float *dq = use_c ? (float *)g_q4gdn_cslot->q->ptr : (float *)v41_grow(&g_q4_gdn_q, hnd, "q4 bgdn q");
    float *dk = use_c ? (float *)g_q4gdn_cslot->kdec->ptr : (float *)v41_grow(&g_q4_gdn_k, hnd, "q4 bgdn k");
    float *dw = use_c ? (float *)g_q4gdn_cslot->w->ptr : (float *)v41_grow(&g_q4_gdn_w, hnd, "q4 bgdn w");
    float *du = use_c ? (float *)g_q4gdn_cslot->u->ptr : (float *)v41_grow(&g_q4_gdn_u, hnd, "q4 bgdn u");
    float *dv = use_c ? (float *)g_q4gdn_cslot->vnew->ptr : (float *)v41_grow(&g_q4_gdn_vnew, hnd, "q4 bgdn vnew");
    float *doi = use_c ? (float *)g_q4gdn_cslot->oi->ptr : (float *)v41_grow(&g_q4_gdn_oi, hnd, "q4 bgdn oi");
    float *dg = use_c ? (float *)g_q4gdn_cslot->g->ptr : (float *)v41_grow(&g_q4_gdn_g, hcg, "q4 bgdn g");
    float *ckpt = use_c ? (float *)g_q4gdn_cslot->ckpt->ptr : (float *)v41_grow(&g_q4_gdn_ckpt, ckb, "q4 bgdn ckpt");
    float *gs_ckpt = (float *)v41_grow(&g_q4_gdn_gs_ckpt, ckb, "q4 bgdn gsckpt");
    float *dgoraw = (float *)v41_grow(&g_q4_gdn_goraw, hnd, "q4 bgdn goraw");
    float *dgvnew = (float *)v41_grow(&g_q4_gdn_gvnew, hnd, "q4 bgdn gvnew");
    float *dgq = (float *)v41_grow(&g_q4_gdn_gq, hnd, "q4 bgdn gq");
    float *dgk = (float *)v41_grow(&g_q4_gdn_gk, hnd, "q4 bgdn gk");
    float *dgw = (float *)v41_grow(&g_q4_gdn_gw, hnd, "q4 bgdn gw");
    float *dgkdec = (float *)v41_grow(&g_q4_gdn_gkdec, hnd, "q4 bgdn gkdec");
    float *dgg = (float *)v41_grow(&g_q4_gdn_gg, hcg, "q4 bgdn gg");
    float *dglast = (float *)v41_grow(&g_q4_gdn_glast, 32ull * nc * 4u, "q4 bgdn glast");
    if (!dq || !dk || !dw || !du || !dv || !doi || !dg || !ckpt || !gs_ckpt ||
        !dgoraw || !dgvnew || !dgq || !dgk || !dgw || !dgkdec || !dgg || !dglast) return 0;

    if (!cuda_ok(cudaMemsetAsync(g_qkv_c->ptr, 0, (uint64_t)n_tok * 8192u * 4u, g_cur_stream), "q4 bgdn zero") ||
        !cuda_ok(cudaMemsetAsync(dglast, 0, 32ull * nc * 4u, g_cur_stream), "q4 bgdn zglast")) return 0;

    if (!use_c) {
        q4_gdn_chunk_prep_kernel<<<dim3(nc, 32u), 128u, 0, g_cur_stream>>>(
            dq, dk, dw, du, dg, (const float *)qkv_c->ptr, (const float *)a_raw->ptr,
            (const float *)b_raw->ptr, aw, dt, n_tok, eps);
        if (!cuda_ok(cudaGetLastError(), "q4 bgdn prep")) return 0;

        q4_gdn_chunk_recur_ckpt_kernel<<<dim3(8u, 32u), 128u, 0, g_cur_stream>>>(
            ckpt, dv, doi, dw, du, dq, dk, dg, n_tok, nc);
        if (!cuda_ok(cudaGetLastError(), "q4 bgdn fckpt")) return 0;
    }

    q4_gdn_bwd_out_kernel<<<dim3(nc, 32u), 128u, 0, g_cur_stream>>>(
        (float *)g_z->ptr, dgoraw, dgvnew, dgq, dgk, dgg, (const float *)g_out->ptr,
        dq, dv, doi, dg, (const float *)qkv_c->ptr, (const float *)z_gate->ptr, nw, n_tok, nc, eps);
    if (!cuda_ok(cudaGetLastError(), "q4 bgdn out")) return 0;

    q4_gdn_bwd_recur_kernel<<<dim3(8u, 32u), 128u, 0, g_cur_stream>>>(
        gs_ckpt, dgvnew, dk, dw, dq, dgoraw, dg, n_tok, nc);
    if (!cuda_ok(cudaGetLastError(), "q4 bgdn recur")) return 0;

    q4_gdn_bwd_inter_kernel<<<dim3(nc, 32u, 4u), 256u, 0, g_cur_stream>>>(
        dgq, dgw, dgkdec, dglast, ckpt, gs_ckpt, dgoraw, dgvnew, dv, dg, n_tok, nc);
    if (!cuda_ok(cudaGetLastError(), "q4 bgdn inter")) return 0;

    q4_gdn_bwd_prep_kernel<<<dim3(nc, 32u), 256u, 0, g_cur_stream>>>(
        (float *)g_qkv_c->ptr, (float *)g_a->ptr, (float *)g_b->ptr, dgw, dgvnew, dgk,
        dgq, dgkdec, dw, du, dgg, dglast, (const float *)qkv_c->ptr, (const float *)a_raw->ptr,
        (const float *)b_raw->ptr, aw, dt, n_tok, nc, eps);
    return cuda_ok(cudaGetLastError(), "q4 bgdn wy");
}
