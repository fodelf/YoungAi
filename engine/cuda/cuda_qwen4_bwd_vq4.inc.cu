/* cuda_qwen4_bwd_vq4.inc.cu — Qwen4 DQVL v4 (dim=4) routed MoE backward pass (must include after cuda_qwen4_vq4.inc.cu). */

static v41_scratch g_q4bv4_go, g_q4bv4_go16, g_q4bv4_ga, g_q4bv4_gx, g_q4bv4_gh16, g_q4bv4_gu16;

/* ---- Zero-sync BF16 Tensor Core MMA backward kernels (BM=64, BN=64, BK=64, 256 threads) ---- */

__device__ __forceinline__ static void q4_vq4_mma_step_t(float acc[4][4], const uint8_t *sA, const uint8_t *sB,
                                                         uint32_t wm, uint32_t wn, uint32_t lane) {
    const uint32_t mt = lane >> 3;
    #pragma unroll
    for (uint32_t kk = 0; kk < 4u; kk++) {
        uint32_t a[4];
        vqm_ldsm4t(a, sA + vqm_swz(kk * 16u + (mt >> 1) * 8u + (lane & 7u), wm * 2u + (mt & 1u)));
        #pragma unroll
        for (uint32_t np = 0; np < 2u; np++) {
            uint32_t b[4];
            vqm_ldsm4(b, sB + vqm_swz(wn * 32u + np * 16u + (lane & 7u) + (mt >> 1) * 8u, kk * 2u + (mt & 1u)));
            vqm_mma(acc[2u * np], a, b[0], b[1]);
            vqm_mma(acc[2u * np + 1u], a, b[2], b[3]);
        }
    }
}

/* Gather gy[t, r] * rw[p] * gain_W2[e, r] -> BF16 dGo16[pos, r], one block per item. */
__global__ static void q4_vq4_bwd_gather_go_prescale_kernel(__nv_bfloat16 *dGo16, const float *gy, const float *rw,
                                                            const int32_t *list, const uint8_t *blob,
                                                            const q4_vq4_item *items, const uint32_t *d_n_items,
                                                            const float *gr_all, uint32_t K, uint32_t MID, uint32_t OUT) {
    if (blockIdx.x >= *d_n_items) return;
    const q4_vq4_item it = items[blockIdx.x];
    const uint32_t tid = threadIdx.x;
    __shared__ uint32_t s_tok[64];
    __shared__ float s_rw[64];
    if (tid < it.nt) {
        const uint32_t p = (uint32_t)list[it.o0 + tid];
        s_tok[tid] = p / K;
        s_rw[tid] = rw[p];
    }
    __syncthreads();

    const q4_vq4_mat md = q4_vq4_open(blob, it.e, 2, OUT, MID, gr_all ? gr_all + (size_t)it.e * OUT : NULL);
    for (uint32_t r = tid; r < OUT; r += blockDim.x) {
        const float g = __half2float(md.gr[r]) * (md.gov ? md.gov[r] : 1.0f);
        for (uint32_t j = 0; j < it.nt; j++) {
            const float v = gy[(uint64_t)s_tok[j] * OUT + r] * s_rw[j] * g;
            dGo16[(uint64_t)(it.o0 + j) * OUT + r] = __float2bfloat16_rn(v);
        }
    }
}

/* Recompute gate+up (FP32 dHg, dHu) and SwiGLU (BF16 dAe) via MMA (grid = (max_items, MID/64), block = 256, smem = 48 KB). */
__global__ static void __launch_bounds__(256, 2)
q4_vq4_bwd_mma_gu_fwd_kernel(__nv_bfloat16 *dAe, float *dHg, float *dHu, const uint8_t *blob,
                             const q4_vq4_item *items, const uint32_t *d_n_items, const __nv_bfloat16 *dXa,
                             float clamp, uint32_t IN, uint32_t MID) {
    if (blockIdx.x >= *d_n_items) return;
    const q4_vq4_item it = items[blockIdx.x];
    const uint32_t m0 = blockIdx.y * 64u, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    const uint32_t wm = warp >> 1, wn = warp & 1u;

    const q4_vq4_mat mg = q4_vq4_open(blob, it.e, 0, MID, IN, NULL);
    const q4_vq4_mat mu = q4_vq4_open(blob, it.e, 1, MID, IN, NULL);

    extern __shared__ __align__(16) uint8_t vq4_sh[];
    uint2 *sCb = (uint2 *)vq4_sh;
    uint8_t *sA = vq4_sh + 32768u;
    uint8_t *sB = vq4_sh + 40960u;

    q4_vq4_cb_to_bf16(sCb, mg.cb, mg.nc, tid);
    __syncthreads();

    float acc_g[4][4] = {{0}}, acc_u[4][4] = {{0}};
    for (uint32_t k0 = 0; k0 < IN; k0 += 64u) {
        q4_vq4_load_b_tile(sB, dXa, it.o0, it.nt, IN, k0, tid);
        q4_vq4_load_a_tile(sA, sCb, mg, m0, k0 >> 2, tid);
        __syncthreads();
        q4_vq4_mma_step(acc_g, sA, sB, wm, wn, lane);
        __syncthreads();
        q4_vq4_load_a_tile(sA, sCb, mu, m0, k0 >> 2, tid);
        __syncthreads();
        q4_vq4_mma_step(acc_u, sA, sB, wm, wn, lane);
        __syncthreads();
    }

    #pragma unroll
    for (uint32_t r2 = 0; r2 < 2u; r2++) {
        const uint32_t m = m0 + wm * 16u + (lane >> 2) + r2 * 8u;
        const float gg = __half2float(mg.gr[m]), gu = __half2float(mu.gr[m]);
        #pragma unroll
        for (uint32_t f = 0; f < 4u; f++) {
            #pragma unroll
            for (uint32_t e = 0; e < 2u; e++) {
                const uint32_t n = wn * 32u + f * 8u + (lane & 3u) * 2u + e;
                if (n < it.nt) {
                    const float gf = acc_g[f][r2 * 2u + e] * gg;
                    const float uf = acc_u[f][r2 * 2u + e] * gu;
                    const uint64_t idx = (uint64_t)(it.o0 + n) * MID + m;
                    dHg[idx] = gf;
                    dHu[idx] = uf;
                    float gb = v41_bf16r(gf), ub = v41_bf16r(uf);
                    if (clamp > 0.0f) { gb = fminf(gb, clamp); ub = fminf(fmaxf(ub, -clamp), clamp); }
                    const float act = v41_bf16r(gb / (1.0f + expf(-gb)));
                    dAe[idx] = __float2bfloat16_rn(act * ub);
                }
            }
        }
    }
}

/* Router weight gradient gw[p] = <gy[t], dOa[pos]>, guarded by device-side *d_nv (FP32 or cached BF16). */
template <typename TO>
__global__ static void q4_vq4_bwd_rowdot_kernel(float *gw, const float *gy, const TO *O,
                                                const int32_t *pair, const uint32_t *d_nv,
                                                uint32_t K, uint32_t D) {
    __shared__ float sh[32];
    const uint32_t r = blockIdx.x;
    if (r >= *d_nv) return;
    const int32_t p = pair[r];
    const float *g = gy + (uint64_t)(p / (int32_t)K) * D;
    float s = 0.0f;
    if (sizeof(TO) == 4u) {
        const float *o = (const float *)O + (uint64_t)r * D;
        for (uint32_t d4 = threadIdx.x; d4 < (D >> 2); d4 += blockDim.x) {
            const float4 gv = ((const float4 *)g)[d4], ov = ((const float4 *)o)[d4];
            s += gv.x * ov.x + gv.y * ov.y + gv.z * ov.z + gv.w * ov.w;
        }
    } else {
        const __nv_bfloat16 *o = (const __nv_bfloat16 *)O + (uint64_t)r * D;
        for (uint32_t d4 = threadIdx.x; d4 < (D >> 2); d4 += blockDim.x) {
            const float4 gv = ((const float4 *)g)[d4];
            const uint2 ob = ((const uint2 *)o)[d4];
            __nv_bfloat162 b0, b1; memcpy(&b0, &ob.x, 4); memcpy(&b1, &ob.y, 4);
            const float2 f0 = __bfloat1622float2(b0), f1 = __bfloat1622float2(b1);
            s += gv.x * f0.x + gv.y * f0.y + gv.z * f1.x + gv.w * f1.y;
        }
    }
    s = bwd_block_sum(s, sh);
    if (threadIdx.x == 0) gw[p] = s;
}

/* Transposed W2^T @ dGo16 -> FP32 dGa (grid = (max_items, MID/64), block = 256, smem = 48 KB). */
__global__ static void __launch_bounds__(256, 2)
q4_vq4_bwd_mma_w2t_kernel(float *dGa, const uint8_t *blob, const q4_vq4_item *items,
                          const uint32_t *d_n_items, const __nv_bfloat16 *dGo16,
                          uint32_t MID, uint32_t OUT) {
    if (blockIdx.x >= *d_n_items) return;
    const q4_vq4_item it = items[blockIdx.x];
    const uint32_t m0 = blockIdx.y * 64u, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    const uint32_t wm = warp >> 1, wn = warp & 1u;

    const q4_vq4_mat md = q4_vq4_open(blob, it.e, 2, OUT, MID, NULL);

    extern __shared__ __align__(16) uint8_t vq4_sh[];
    uint2 *sCb = (uint2 *)vq4_sh;
    uint8_t *sA = vq4_sh + 32768u;
    uint8_t *sB = vq4_sh + 40960u;

    q4_vq4_cb_to_bf16(sCb, md.cb, md.nc, tid);
    __syncthreads();

    float acc[4][4] = {{0}};
    for (uint32_t k0 = 0; k0 < OUT; k0 += 64u) {
        q4_vq4_load_b_tile(sB, dGo16, it.o0, it.nt, OUT, k0, tid);
        q4_vq4_load_a_tile(sA, sCb, md, k0, m0 >> 2, tid);
        __syncthreads();
        q4_vq4_mma_step_t(acc, sA, sB, wm, wn, lane);
        __syncthreads();
    }

    #pragma unroll
    for (uint32_t r2 = 0; r2 < 2u; r2++) {
        const uint32_t m = m0 + wm * 16u + (lane >> 2) + r2 * 8u;
        #pragma unroll
        for (uint32_t f = 0; f < 4u; f++) {
            #pragma unroll
            for (uint32_t e = 0; e < 2u; e++) {
                const uint32_t n = wn * 32u + f * 8u + (lane & 3u) * 2u + e;
                if (n < it.nt) dGa[(uint64_t)(it.o0 + n) * MID + m] = acc[f][r2 * 2u + e];
            }
        }
    }
}

/* Fused SwiGLU backward + W1/W3 row-gain prescale -> BF16 dGh16, dGu16 (FP32 or cached BF16 Hg/Hu). */
template <typename TH>
__global__ static void q4_vq4_bwd_swiglu_prescale_kernel(__nv_bfloat16 *dGh16, __nv_bfloat16 *dGu16,
                                                         const float *dGa, const TH *dHg, const TH *dHu,
                                                         const uint8_t *blob, const q4_vq4_item *items,
                                                         const uint32_t *d_n_items, float clamp,
                                                         uint32_t IN, uint32_t MID) {
    if (blockIdx.x >= *d_n_items) return;
    const q4_vq4_item it = items[blockIdx.x];
    const q4_vq4_mat mg = q4_vq4_open(blob, it.e, 0, MID, IN, NULL);
    const q4_vq4_mat mu = q4_vq4_open(blob, it.e, 1, MID, IN, NULL);
    for (uint32_t r = threadIdx.x; r < MID; r += blockDim.x) {
        const float gw1 = __half2float(mg.gr[r]);
        const float gw3 = __half2float(mu.gr[r]);
        for (uint32_t j = 0; j < it.nt; j++) {
            const uint64_t idx = (uint64_t)(it.o0 + j) * MID + r;
            float gv = (sizeof(TH) == 4u) ? ((const float *)dHg)[idx] : __bfloat162float(((const __nv_bfloat16 *)dHg)[idx]);
            float uv = (sizeof(TH) == 4u) ? ((const float *)dHu)[idx] : __bfloat162float(((const __nv_bfloat16 *)dHu)[idx]);
            const float gh = dGa[idx];
            const int gpass = !(clamp > 0.0f) || gv < clamp;
            const int upass = !(clamp > 0.0f) || (uv > -clamp && uv < clamp);
            if (clamp > 0.0f) { uv = fminf(fmaxf(uv, -clamp), clamp); gv = fminf(gv, clamp); }
            const float sg = 1.0f / (1.0f + expf(-gv)), si = gv * sg;
            const float gg = gpass ? gh * uv * sg * (1.0f + gv * (1.0f - sg)) : 0.0f;
            const float gu = upass ? gh * si : 0.0f;
            dGh16[idx] = __float2bfloat16_rn(gg * gw1);
            dGu16[idx] = __float2bfloat16_rn(gu * gw3);
        }
    }
}

/* Fused transposed W1^T @ dGh16 + W3^T @ dGu16 -> FP32 dGx (grid = (max_items, IN / m_per_blk), block = 256, smem = 48 KB). */
__global__ static void __launch_bounds__(256, 2)
q4_vq4_bwd_mma_w13t_kernel(float *dGx, const uint8_t *blob, const q4_vq4_item *items,
                           const uint32_t *d_n_items, const __nv_bfloat16 *dGh16, const __nv_bfloat16 *dGu16,
                           uint32_t IN, uint32_t MID, uint32_t m_per_blk) {
    if (blockIdx.x >= *d_n_items) return;
    const q4_vq4_item it = items[blockIdx.x];
    const uint32_t m_base = blockIdx.y * m_per_blk, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    const uint32_t wm = warp >> 1, wn = warp & 1u;

    const q4_vq4_mat mg = q4_vq4_open(blob, it.e, 0, MID, IN, NULL);
    const q4_vq4_mat mu = q4_vq4_open(blob, it.e, 1, MID, IN, NULL);

    extern __shared__ __align__(16) uint8_t vq4_sh[];
    uint2 *sCb = (uint2 *)vq4_sh;
    uint8_t *sA = vq4_sh + 32768u;
    uint8_t *sB = vq4_sh + 40960u;

    q4_vq4_cb_to_bf16(sCb, mg.cb, mg.nc, tid);
    __syncthreads();

    if (m_per_blk >= 128u) {
        for (uint32_t mb = 0u; mb < m_per_blk; mb += 128u) {
            const uint32_t m0 = m_base + mb, m1 = m0 + 64u;
            float acc0[4][4] = {{0}}, acc1[4][4] = {{0}};
            for (uint32_t k0 = 0; k0 < MID; k0 += 64u) {
                q4_vq4_load_b_tile(sB, dGh16, it.o0, it.nt, MID, k0, tid);
                q4_vq4_load_a_tile(sA, sCb, mg, k0, m0 >> 2, tid);
                __syncthreads();
                q4_vq4_mma_step_t(acc0, sA, sB, wm, wn, lane);
                __syncthreads();
                q4_vq4_load_a_tile(sA, sCb, mg, k0, m1 >> 2, tid);
                __syncthreads();
                q4_vq4_mma_step_t(acc1, sA, sB, wm, wn, lane);
                __syncthreads();
                q4_vq4_load_b_tile(sB, dGu16, it.o0, it.nt, MID, k0, tid);
                q4_vq4_load_a_tile(sA, sCb, mu, k0, m0 >> 2, tid);
                __syncthreads();
                q4_vq4_mma_step_t(acc0, sA, sB, wm, wn, lane);
                __syncthreads();
                q4_vq4_load_a_tile(sA, sCb, mu, k0, m1 >> 2, tid);
                __syncthreads();
                q4_vq4_mma_step_t(acc1, sA, sB, wm, wn, lane);
                __syncthreads();
            }
            #pragma unroll
            for (uint32_t r2 = 0; r2 < 2u; r2++) {
                const uint32_t c0 = m0 + wm * 16u + (lane >> 2) + r2 * 8u;
                const uint32_t c1 = m1 + wm * 16u + (lane >> 2) + r2 * 8u;
                #pragma unroll
                for (uint32_t f = 0; f < 4u; f++) {
                    #pragma unroll
                    for (uint32_t e = 0; e < 2u; e++) {
                        const uint32_t n = wn * 32u + f * 8u + (lane & 3u) * 2u + e;
                        if (n < it.nt) {
                            dGx[(uint64_t)(it.o0 + n) * IN + c0] = acc0[f][r2 * 2u + e];
                            dGx[(uint64_t)(it.o0 + n) * IN + c1] = acc1[f][r2 * 2u + e];
                        }
                    }
                }
            }
        }
        return;
    }

    float acc[4][4] = {{0}};
    for (uint32_t k0 = 0; k0 < MID; k0 += 64u) {
        q4_vq4_load_b_tile(sB, dGh16, it.o0, it.nt, MID, k0, tid);
        q4_vq4_load_a_tile(sA, sCb, mg, k0, m_base >> 2, tid);
        __syncthreads();
        q4_vq4_mma_step_t(acc, sA, sB, wm, wn, lane);
        __syncthreads();
        q4_vq4_load_b_tile(sB, dGu16, it.o0, it.nt, MID, k0, tid);
        q4_vq4_load_a_tile(sA, sCb, mu, k0, m_base >> 2, tid);
        __syncthreads();
        q4_vq4_mma_step_t(acc, sA, sB, wm, wn, lane);
        __syncthreads();
    }
    #pragma unroll
    for (uint32_t r2 = 0; r2 < 2u; r2++) {
        const uint32_t m = m_base + wm * 16u + (lane >> 2) + r2 * 8u;
        #pragma unroll
        for (uint32_t f = 0; f < 4u; f++) {
            #pragma unroll
            for (uint32_t e = 0; e < 2u; e++) {
                const uint32_t n = wn * 32u + f * 8u + (lane & 3u) * 2u + e;
                if (n < it.nt) dGx[(uint64_t)(it.o0 + n) * IN + m] = acc[f][r2 * 2u + e];
            }
        }
    }
}

/* Deterministic accumulate gx[t, d] += sum_{k=0..K-1} dGx[inv[t*K + k], d] (preserves amp + shared-expert grads in gx). */
__global__ static void q4_vq4_bwd_reduce_gx_kernel(float *gx, const float *dGx, const int32_t *inv,
                                                   uint32_t n_tok, uint32_t K, uint32_t IN) {
    const uint32_t t = blockIdx.x;
    if (t >= n_tok) return;
    const uint32_t in4 = IN >> 2;
    float4 *dst4 = (float4 *)(gx + (uint64_t)t * IN);
    for (uint32_t d4 = threadIdx.x; d4 < in4; d4 += blockDim.x) {
        float4 tot = dst4[d4];
        for (uint32_t k = 0; k < K; k++) {
            const int32_t s = inv[(uint64_t)t * K + k];
            if (s >= 0) {
                const float4 v = ((const float4 *)(dGx + (uint64_t)s * IN))[d4];
                tot.x += v.x; tot.y += v.y; tot.z += v.z; tot.w += v.w;
            }
        }
        dst4[d4] = tot;
    }
}

int ds4_gpu_qwen4_bwd_routed_moe_vq4_tensor(ds4_gpu_tensor *gx, ds4_gpu_tensor *gw, const ds4_gpu_tensor *gy,
                                            const ds4_gpu_tensor *x, const ds4_gpu_tensor *sel, const ds4_gpu_tensor *rw,
                                            const void *model_map, uint64_t model_size, uint64_t blob_offset,
                                            uint64_t blob_bytes, uint32_t IN, uint32_t MID, uint32_t OUT,
                                            uint32_t n_total_expert, uint32_t K, float clamp,
                                            uint32_t layer, uint32_t n_tok) {
    if (!gx || !gw || !gy || !x || !sel || !rw || n_tok == 0 || IN != OUT) return 0;
    if (blob_offset > model_size || blob_bytes > model_size - blob_offset) return 0;
    const uint8_t *bh = (const uint8_t *)model_map + blob_offset;
    q4_vq4_vcache_ent vinfo;
    if (!q4_vq4_validate_cached(bh, blob_bytes, IN, MID, OUT, n_total_expert, &vinfo)) return 0;
    const uint8_t *blob = (const uint8_t *)cuda_model_range_ptr(model_map, blob_offset, blob_bytes, "q4 bwd vq4 blob");
    if (!blob) return 0;

    cudaStream_t cs = g_cur_stream ? g_cur_stream : cudaStreamPerThread;
    const float *gr_all = (layer < 64u) ? g_v41_gr[layer] : NULL;
    const uint32_t npair = n_tok * K;

    if (vinfo.mma_ok) {
        const uint32_t max_items = (npair < n_total_expert + (npair >> 6) + 1u) ? npair : (n_total_expert + (npair >> 6) + 1u);
        const int use_c = (g_q4vq4_cslot && !g_q4vq4_csave && g_q4vq4_cslot->valid_tok == n_tok);
        __nv_bfloat16 *dGo16 = (__nv_bfloat16 *)v41_grow(&g_q4bv4_go16, (uint64_t)npair * OUT * 2u, "q4 bv4 go16");
        float         *dGa   = (float *)v41_grow(&g_q4bv4_ga, (uint64_t)npair * MID * 4u, "q4 bv4 ga");
        __nv_bfloat16 *dGh16 = (__nv_bfloat16 *)v41_grow(&g_q4bv4_gh16, (uint64_t)npair * MID * 2u, "q4 bv4 gh16");
        __nv_bfloat16 *dGu16 = (__nv_bfloat16 *)v41_grow(&g_q4bv4_gu16, (uint64_t)npair * MID * 2u, "q4 bv4 gu16");
        float         *dGx   = (float *)v41_grow(&g_q4bv4_gx, (uint64_t)npair * IN * 4u, "q4 bv4 gx");
        if (!dGo16 || !dGa || !dGh16 || !dGu16 || !dGx) return 0;
        if (cudaMemsetAsync(gw->ptr, 0, (size_t)npair * 4u, cs) != cudaSuccess) return 0;
        const uint32_t in_mb = ((IN & 255u) == 0u) ? 256u : (((IN & 127u) == 0u) ? 128u : 64u);
        if (use_c) {
            const uint32_t *dnv = (const uint32_t *)g_q4vq4_cslot->nv->ptr;
            const q4_vq4_item *ditems = (const q4_vq4_item *)g_q4vq4_cslot->items->ptr;
            const int32_t *dlist = (const int32_t *)g_q4vq4_cslot->list->ptr;
            const int32_t *dinv = (const int32_t *)g_q4vq4_cslot->inv->ptr;
            q4_vq4_bwd_gather_go_prescale_kernel<<<max_items, 256u, 0, cs>>>(
                dGo16, (const float *)gy->ptr, (const float *)rw->ptr, dlist, blob, ditems, dnv + 1u, gr_all, K, MID, OUT);
            q4_vq4_bwd_rowdot_kernel<<<npair, 256u, 0, cs>>>(
                (float *)gw->ptr, (const float *)gy->ptr, (const __nv_bfloat16 *)g_q4vq4_cslot->oa16->ptr, dlist, dnv, K, OUT);
            if (layer < Q4_MAX_LAYERS && g_q4_ggr[layer])
                q4_vq4_bwd_gr_acc_kernel<<<npair, 256u, 0, cs>>>(g_q4_ggr[layer], (const float *)gy->ptr, (const float *)rw->ptr, (const __nv_bfloat16 *)g_q4vq4_cslot->oa16->ptr, (const int32_t *)sel->ptr, dlist, dnv, gr_all, K, OUT);
            q4_vq4_bwd_mma_w2t_kernel<<<dim3(max_items, MID >> 6), 256u, 49152u, cs>>>(
                dGa, blob, ditems, dnv + 1u, dGo16, MID, OUT);
            q4_vq4_bwd_swiglu_prescale_kernel<<<max_items, 256u, 0, cs>>>(
                dGh16, dGu16, dGa, (const __nv_bfloat16 *)g_q4vq4_cslot->hg16->ptr,
                (const __nv_bfloat16 *)g_q4vq4_cslot->hu16->ptr, blob, ditems, dnv + 1u, clamp, IN, MID);
            q4_vq4_bwd_mma_w13t_kernel<<<dim3(max_items, IN / in_mb), 256u, 49152u, cs>>>(
                dGx, blob, ditems, dnv + 1u, dGh16, dGu16, IN, MID, in_mb);
            q4_vq4_bwd_reduce_gx_kernel<<<n_tok, 256u, 0, cs>>>((float *)gx->ptr, dGx, dinv, n_tok, K, IN);
            return cuda_ok(cudaGetLastError(), "q4 bv4 mma cached");
        }
        uint32_t *dcnt = (uint32_t *)v41_grow(&g_q4vq4_cnt, (uint64_t)n_total_expert * 4u, "q4 bv4 cnt");
        uint32_t *doff = (uint32_t *)v41_grow(&g_q4vq4_off, (uint64_t)n_total_expert * 4u, "q4 bv4 off");
        uint32_t *dcur = (uint32_t *)v41_grow(&g_q4vq4_cur, (uint64_t)n_total_expert * 4u, "q4 bv4 cur");
        uint32_t *dnv  = (uint32_t *)v41_grow(&g_q4vq4_nv, 8u, "q4 bv4 nv");
        q4_vq4_item *ditems = (q4_vq4_item *)v41_grow(&g_q4vq4_items, (uint64_t)max_items * sizeof(q4_vq4_item), "q4 bv4 items");
        int32_t *dlist = (int32_t *)v41_grow(&g_bwd_inverse, (uint64_t)npair * 4u, "q4 bv4 list");
        int32_t *dinv  = (int32_t *)v41_grow(&g_q4vq4_inv, (uint64_t)npair * 4u, "q4 bv4 inv");
        __nv_bfloat16 *dXa   = (__nv_bfloat16 *)v41_grow(&g_q4vq4_x, (uint64_t)npair * IN * 2u, "q4 bv4 xa");
        float         *dHg   = (float *)v41_grow(&g_q4vq4_hg, (uint64_t)npair * MID * 4u, "q4 bv4 hg");
        float         *dHu   = (float *)v41_grow(&g_q4vq4_hu, (uint64_t)npair * MID * 4u, "q4 bv4 hu");
        __nv_bfloat16 *dAe   = (__nv_bfloat16 *)v41_grow(&g_q4vq4_ae, (uint64_t)npair * MID * 2u, "q4 bv4 ae");
        float         *dOa   = (float *)v41_grow(&g_q4vq4_o, (uint64_t)npair * OUT * 4u, "q4 bv4 oa");
        if (!dcnt || !doff || !dcur || !dnv || !ditems || !dlist || !dinv || !dXa || !dHg || !dHu || !dAe || !dOa) return 0;
        if (cudaMemsetAsync(dcnt, 0, (size_t)n_total_expert * 4u, cs) != cudaSuccess) return 0;
        q4_vq4_count_kernel<<<(npair + 255u) / 256u, 256u, 0, cs>>>(dcnt, (const int32_t *)sel->ptr, npair, n_total_expert);
        q4_vq4_scan_items_kernel<<<1u, 256u, 0, cs>>>(dcnt, doff, dcur, ditems, dnv, dnv + 1u, n_total_expert);
        q4_vq4_scatter_kernel<<<(npair + 255u) / 256u, 256u, 0, cs>>>(dlist, dinv, dcur, (const int32_t *)sel->ptr, npair, n_total_expert);
        q4_vq4_gather_x_bf16_kernel<<<npair, 256u, 0, cs>>>(dXa, (const float *)x->ptr, dlist, dnv, K, IN);
        q4_vq4_bwd_gather_go_prescale_kernel<<<max_items, 256u, 0, cs>>>(
            dGo16, (const float *)gy->ptr, (const float *)rw->ptr, dlist, blob, ditems, dnv + 1u, gr_all, K, MID, OUT);
        q4_vq4_bwd_mma_gu_fwd_kernel<<<dim3(max_items, MID >> 6), 256u, 49152u, cs>>>(
            dAe, dHg, dHu, blob, ditems, dnv + 1u, dXa, clamp, IN, MID);
        const uint32_t out_mb = ((OUT & 255u) == 0u) ? 256u : (((OUT & 127u) == 0u) ? 128u : 64u);
        q4_vq4_mma_dn_kernel<<<dim3(max_items, OUT / out_mb), 256u, 49152u, cs>>>(
            dOa, NULL, blob, ditems, dnv + 1u, dAe, gr_all, MID, OUT, out_mb);
        q4_vq4_bwd_rowdot_kernel<<<npair, 256u, 0, cs>>>(
            (float *)gw->ptr, (const float *)gy->ptr, dOa, dlist, dnv, K, OUT);
        if (layer < Q4_MAX_LAYERS && g_q4_ggr[layer])
            q4_vq4_bwd_gr_acc_kernel<<<npair, 256u, 0, cs>>>(g_q4_ggr[layer], (const float *)gy->ptr, (const float *)rw->ptr, dOa, (const int32_t *)sel->ptr, dlist, dnv, gr_all, K, OUT);
        q4_vq4_bwd_mma_w2t_kernel<<<dim3(max_items, MID >> 6), 256u, 49152u, cs>>>(
            dGa, blob, ditems, dnv + 1u, dGo16, MID, OUT);
        q4_vq4_bwd_swiglu_prescale_kernel<<<max_items, 256u, 0, cs>>>(
            dGh16, dGu16, dGa, dHg, dHu, blob, ditems, dnv + 1u, clamp, IN, MID);
        q4_vq4_bwd_mma_w13t_kernel<<<dim3(max_items, IN / in_mb), 256u, 49152u, cs>>>(
            dGx, blob, ditems, dnv + 1u, dGh16, dGu16, IN, MID, in_mb);
        q4_vq4_bwd_reduce_gx_kernel<<<n_tok, 256u, 0, cs>>>((float *)gx->ptr, dGx, dinv, n_tok, K, IN);
        return cuda_ok(cudaGetLastError(), "q4 bv4 mma");
    }

    if (!g_cublas_ready) return 0;
    int32_t *list_h = (int32_t *)malloc((size_t)npair * 4u), *inv_h = (int32_t *)malloc((size_t)npair * 4u);
    uint32_t *cnt_h = (uint32_t *)malloc((size_t)(n_total_expert + 1u) * 4u), *off_h = (uint32_t *)malloc((size_t)(n_total_expert + 1u) * 4u);
    uint32_t nv = 0;
    int ok = list_h && inv_h && cnt_h && off_h &&
             q4_vq4_sort_pairs((const int32_t *)sel->ptr, npair, n_total_expert, cs, list_h, inv_h, cnt_h, off_h, &nv) &&
             cudaMemsetAsync(gw->ptr, 0, (size_t)npair * 4u, cs) == cudaSuccess;
    if (!ok || nv == 0u) {
        free(list_h); free(inv_h); free(cnt_h); free(off_h);
        return ok;
    }

    int *bad = (int *)v41_grow(&g_q4vq4_bad, 4u, "q4 bv4 bad");
    int32_t *dpair = (int32_t *)v41_grow(&g_q4vq4_inv, (uint64_t)nv * 4u, "q4 bv4 pair");
    __nv_bfloat16 *dW1 = (__nv_bfloat16 *)v41_grow(&g_q4vq4_w1, (uint64_t)MID * IN * 2u, "q4 bv4 w1"),
                  *dW3 = (__nv_bfloat16 *)v41_grow(&g_q4vq4_w3, (uint64_t)MID * IN * 2u, "q4 bv4 w3"),
                  *dW2 = (__nv_bfloat16 *)v41_grow(&g_q4vq4_w2, (uint64_t)OUT * MID * 2u, "q4 bv4 w2"),
                  *dXa = (__nv_bfloat16 *)v41_grow(&g_q4vq4_x, (uint64_t)nv * IN * 2u, "q4 bv4 xa"),
                  *dAe = (__nv_bfloat16 *)v41_grow(&g_q4vq4_ae, (uint64_t)nv * MID * 2u, "q4 bv4 ae"),
                  *dGo16 = (__nv_bfloat16 *)v41_grow(&g_q4bv4_go16, (uint64_t)nv * OUT * 2u, "q4 bv4 go16"),
                  *dGh16 = (__nv_bfloat16 *)v41_grow(&g_q4bv4_gh16, (uint64_t)nv * MID * 2u, "q4 bv4 gh16"),
                  *dGu16 = (__nv_bfloat16 *)v41_grow(&g_q4bv4_gu16, (uint64_t)nv * MID * 2u, "q4 bv4 gu16");
    float *dHg = (float *)v41_grow(&g_q4vq4_hg, (uint64_t)nv * MID * 4u, "q4 bv4 hg"),
          *dHu = (float *)v41_grow(&g_q4vq4_hu, (uint64_t)nv * MID * 4u, "q4 bv4 hu"),
          *dOa = (float *)v41_grow(&g_q4vq4_o, (uint64_t)nv * OUT * 4u, "q4 bv4 oa"),
          *dGo = (float *)v41_grow(&g_q4bv4_go, (uint64_t)nv * OUT * 4u, "q4 bv4 go"),
          *dGa = (float *)v41_grow(&g_q4bv4_ga, (uint64_t)nv * MID * 4u, "q4 bv4 ga"),
          *dGx = (float *)v41_grow(&g_q4bv4_gx, (uint64_t)nv * IN * 4u, "q4 bv4 gx");

    ok = bad && dpair && dW1 && dW3 && dW2 && dXa && dHg && dHu && dAe && dOa && dGo && dGo16 && dGa && dGh16 && dGu16 && dGx &&
         cudaMemsetAsync(bad, 0, 4u, cs) == cudaSuccess &&
         cudaMemcpyAsync(dpair, list_h, (size_t)nv * 4u, cudaMemcpyHostToDevice, cs) == cudaSuccess;
    if (ok) {
        bwd_gather_bf16_kernel<<<nv, 256u, 0, cs>>>(dXa, (const float *)x->ptr, dpair, K, IN, NULL);
        bwd_gather_f32_kernel<<<nv, 256u, 0, cs>>>(dGo, (const float *)gy->ptr, dpair, K, OUT, (const float *)rw->ptr);
        const uint64_t nvo = (uint64_t)nv * OUT;
        q4_vq4_f32_to_bf16_kernel<<<(unsigned)((nvo + 255u) / 256u), 256u, 0, cs>>>(dGo16, dGo, nvo);
        ok = cuda_ok(cudaGetLastError(), "q4 bv4 gather");
    }

    (void)cublasSetStream(g_cublas, cs);
    const float one = 1.0f, zero = 0.0f;
    const uint32_t n13 = (MID * (IN >> 2) + 255u) / 256u, n2 = (OUT * (MID >> 2) + 255u) / 256u;
    for (uint32_t e = 0; e < n_total_expert && ok; e++) {
        const uint32_t c = cnt_h[e];
        if (!c) continue;
        const uint64_t o0 = off_h[e], nc_mid = (uint64_t)c * MID;
        q4_vq4_deq_bf16_kernel<<<n13, 256u, 0, cs>>>(dW1, blob, e, 0u, MID, IN, NULL, bad);
        q4_vq4_deq_bf16_kernel<<<n13, 256u, 0, cs>>>(dW3, blob, e, 1u, MID, IN, NULL, bad);
        q4_vq4_deq_bf16_kernel<<<n2, 256u, 0, cs>>>(dW2, blob, e, 2u, OUT, MID, gr_all ? gr_all + (size_t)e * OUT : NULL, bad);
        ok = cuda_ok(cudaGetLastError(), "q4 bv4 deq") &&
             cublas_ok(cublasGemmEx(g_cublas, CUBLAS_OP_T, CUBLAS_OP_N, (int)MID, (int)c, (int)IN, &one, dW1, CUDA_R_16BF, (int)IN, dXa + o0 * IN, CUDA_R_16BF, (int)IN, &zero, dHg + o0 * MID, CUDA_R_32F, (int)MID, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT), "q4 bv4 f w1") &&
             cublas_ok(cublasGemmEx(g_cublas, CUBLAS_OP_T, CUBLAS_OP_N, (int)MID, (int)c, (int)IN, &one, dW3, CUDA_R_16BF, (int)IN, dXa + o0 * IN, CUDA_R_16BF, (int)IN, &zero, dHu + o0 * MID, CUDA_R_32F, (int)MID, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT), "q4 bv4 f w3");
        if (ok) {
            q4_vq4_pf_swiglu_kernel<<<(unsigned)((nc_mid + 255u) / 256u), 256u, 0, cs>>>(dAe + o0 * MID, dHg + o0 * MID, dHu + o0 * MID, nc_mid);
            ok = cuda_ok(cudaGetLastError(), "q4 bv4 f swiglu") &&
                 cublas_ok(cublasGemmEx(g_cublas, CUBLAS_OP_T, CUBLAS_OP_N, (int)OUT, (int)c, (int)MID, &one, dW2, CUDA_R_16BF, (int)MID, dAe + o0 * MID, CUDA_R_16BF, (int)MID, &zero, dOa + o0 * OUT, CUDA_R_32F, (int)OUT, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT), "q4 bv4 f w2") &&
                 cublas_ok(cublasGemmEx(g_cublas, CUBLAS_OP_N, CUBLAS_OP_N, (int)MID, (int)c, (int)OUT, &one, dW2, CUDA_R_16BF, (int)MID, dGo16 + o0 * OUT, CUDA_R_16BF, (int)OUT, &zero, dGa + o0 * MID, CUDA_R_32F, (int)MID, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT), "q4 bv4 b w2");
        }
        if (ok) {
            bwd_swiglu_kernel<<<(unsigned)((nc_mid + 255u) / 256u), 256u, 0, cs>>>(dHg + o0 * MID, dHu + o0 * MID, dGa + o0 * MID, dHg + o0 * MID, dHu + o0 * MID, nc_mid, clamp);
            q4_vq4_f32_to_bf16_kernel<<<(unsigned)((nc_mid + 255u) / 256u), 256u, 0, cs>>>(dGh16 + o0 * MID, dHg + o0 * MID, nc_mid);
            q4_vq4_f32_to_bf16_kernel<<<(unsigned)((nc_mid + 255u) / 256u), 256u, 0, cs>>>(dGu16 + o0 * MID, dHu + o0 * MID, nc_mid);
            ok = cuda_ok(cudaGetLastError(), "q4 bv4 b swiglu") &&
                 cublas_ok(cublasGemmEx(g_cublas, CUBLAS_OP_N, CUBLAS_OP_N, (int)IN, (int)c, (int)MID, &one, dW1, CUDA_R_16BF, (int)IN, dGh16 + o0 * MID, CUDA_R_16BF, (int)MID, &zero, dGx + o0 * IN, CUDA_R_32F, (int)IN, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT), "q4 bv4 b w1") &&
                 cublas_ok(cublasGemmEx(g_cublas, CUBLAS_OP_N, CUBLAS_OP_N, (int)IN, (int)c, (int)MID, &one, dW3, CUDA_R_16BF, (int)IN, dGu16 + o0 * MID, CUDA_R_16BF, (int)MID, &one, dGx + o0 * IN, CUDA_R_32F, (int)IN, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT), "q4 bv4 b w3");
        }
    }
    if (ok) {
        bwd_rowdot_kernel<<<nv, 256u, 0, cs>>>((float *)gw->ptr, (const float *)gy->ptr, dOa, dpair, K, OUT);
        if (layer < Q4_MAX_LAYERS && g_q4_ggr[layer])
            q4_vq4_bwd_gr_acc_kernel<<<nv, 256u, 0, cs>>>(g_q4_ggr[layer], (const float *)gy->ptr, (const float *)rw->ptr, dOa, (const int32_t *)sel->ptr, dpair, NULL, gr_all, K, OUT);
        ok = cuda_ok(cudaGetLastError(), "q4 bv4 gw") &&
             bwd_scatter_dispatch((float *)gx->ptr, dGx, dpair, list_h, K, IN, n_tok, nv, layer, cs);
    }
    int bad_h = 0;
    if (ok) ok = cudaMemcpyAsync(&bad_h, bad, 4u, cudaMemcpyDeviceToHost, cs) == cudaSuccess &&
                 cudaStreamSynchronize(cs) == cudaSuccess && bad_h == 0;
    free(list_h); free(inv_h); free(cnt_h); free(off_h);
    return ok;
}
