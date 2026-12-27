/* cuda_qwen4_vq4_mma.inc.cu — DQVL v4 bitstream helpers, GPU counting sort, and BF16 MMA prefill kernels. */

typedef struct {
    const __half *cb, *gr;
    const uint8_t *ix;
    const float *gov;
    uint32_t nidx_row, nbit, imsk, nc, brow;
    int ok, aligned4;
} q4_vq4_mat;

typedef struct {
    int32_t e;
    uint32_t o0, nt;
} q4_vq4_item;

__device__ __forceinline__ static q4_vq4_mat q4_vq4_open(const uint8_t *blob, int e, int which,
                                                         uint32_t rows, uint32_t cols, const float *gov) {
    q4_vq4_mat m;
    m.ok = 0; m.aligned4 = 0; m.cb = NULL; m.gr = NULL; m.ix = NULL; m.gov = gov;
    m.nidx_row = 0; m.nbit = 0; m.imsk = 0; m.nc = 0; m.brow = 0;
    uint64_t off; memcpy(&off, blob + 16 + ((size_t)e * 3 + which) * 8, 8);
    if (!off) return m;
    const uint8_t *pay = blob + off;
    uint32_t mg; memcpy(&mg, pay, 4);
    if (mg != DS4VQ_MAT4_MAGIC) return m;
    uint16_t d16, n16; memcpy(&d16, pay + 4, 2); memcpy(&n16, pay + 6, 2);
    uint32_t r32, c32; memcpy(&r32, pay + 8, 4); memcpy(&c32, pay + 12, 4);
    uint32_t flags, nbit; memcpy(&flags, pay + 16, 4); memcpy(&nbit, pay + 20, 4);
    uint64_t cb_off; memcpy(&cb_off, pay + 24, 8);
    if (d16 != 4u || r32 != rows || c32 != cols || flags != 0u || nbit < 8u || nbit > 12u || (1u << nbit) < (uint32_t)n16)
        return m;
    m.cb = (const __half *)(blob + cb_off);
    m.gr = (const __half *)(pay + 32u);
    m.ix = pay + 32u + (size_t)rows * 2u;
    m.nidx_row = cols >> 2;
    m.nbit = nbit;
    m.imsk = (1u << nbit) - 1u;
    m.nc = n16;
    m.brow = (m.nidx_row * nbit + 7u) >> 3;
    m.aligned4 = ((((uintptr_t)m.ix & 3u) == 0u) && ((m.brow & 3u) == 0u) && ((cols & 15u) == 0u));
    m.ok = 1;
    return m;
}

__device__ __forceinline__ static uint32_t q4_vq4_code(const q4_vq4_mat &m, uint32_t r, uint32_t k) {
    const uint8_t *rp = m.ix + (size_t)r * m.brow;
    const uint64_t bit = (uint64_t)k * m.nbit;
    if (m.aligned4) {
        const uint32_t *wp = (const uint32_t *)rp + (bit >> 5);
        const uint64_t two = ((uint64_t)wp[1] << 32) | (uint64_t)wp[0];
        return (uint32_t)((two >> (bit & 31u)) & m.imsk);
    }
    const uint8_t *bp = rp + (bit >> 3);
    const uint32_t w = (uint32_t)bp[0] | ((uint32_t)bp[1] << 8) |
                       (((bit & 7u) + m.nbit > 16u) ? ((uint32_t)bp[2] << 16) : 0u);
    return (w >> (bit & 7u)) & m.imsk;
}

__device__ __forceinline__ static void q4_vq4_code2(const q4_vq4_mat &m, uint32_t r, uint32_t k0,
                                                    uint32_t &c0, uint32_t &c1) {
    if (m.aligned4) {
        const uint8_t *rp = m.ix + (size_t)r * m.brow;
        const uint64_t bit = (uint64_t)k0 * m.nbit;
        const uint32_t *wp = (const uint32_t *)rp + (bit >> 5);
        const uint64_t two = ((uint64_t)wp[1] << 32) | (uint64_t)wp[0];
        const uint32_t sh = (uint32_t)(bit & 31u);
        c0 = (uint32_t)((two >> sh) & m.imsk);
        c1 = (uint32_t)((two >> (sh + m.nbit)) & m.imsk);
    } else {
        c0 = q4_vq4_code(m, r, k0);
        c1 = q4_vq4_code(m, r, k0 + 1u);
    }
}

/* ---- Zero-sync GPU counting sort + BF16 X gather ---- */
__global__ static void q4_vq4_count_kernel(uint32_t *cnt, const int32_t *sel, uint32_t npair, uint32_t NE) {
    const uint32_t p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= npair) return;
    const int32_t e = sel[p];
    if (e >= 0 && (uint32_t)e < NE) atomicAdd(&cnt[e], 1u);
}

__global__ static void q4_vq4_scan_items_kernel(const uint32_t *cnt, uint32_t *off, uint32_t *cur,
                                                q4_vq4_item *items, uint32_t *nv_out,
                                                uint32_t *n_items_out, uint32_t NE) {
    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    __shared__ uint32_t w_c[8], w_i[8], base_c, base_i;
    if (tid == 0) { base_c = 0u; base_i = 0u; }
    __syncthreads();
    for (uint32_t base = 0u; base < NE; base += 256u) {
        const uint32_t e = base + tid;
        const uint32_t c = (e < NE) ? cnt[e] : 0u;
        const uint32_t nt = (c + 63u) >> 6;
        uint32_t vc = c, vi = nt;
        for (int o = 1; o < 32; o <<= 1) {
            const uint32_t uc = __shfl_up_sync(0xffffffffu, vc, o);
            const uint32_t ui = __shfl_up_sync(0xffffffffu, vi, o);
            if (lane >= (uint32_t)o) { vc += uc; vi += ui; }
        }
        if (lane == 31u) { w_c[warp] = vc; w_i[warp] = vi; }
        __syncthreads();
        if (warp == 0) {
            uint32_t wc = (lane < 8u) ? w_c[lane] : 0u;
            uint32_t wi = (lane < 8u) ? w_i[lane] : 0u;
            for (int o = 1; o < 8; o <<= 1) {
                const uint32_t uc = __shfl_up_sync(0xffffffffu, wc, o);
                const uint32_t ui = __shfl_up_sync(0xffffffffu, wi, o);
                if (lane >= (uint32_t)o && lane < 8u) { wc += uc; wi += ui; }
            }
            if (lane < 8u) { w_c[lane] = wc; w_i[lane] = wi; }
        }
        __syncthreads();
        const uint32_t pc = base_c + (warp ? w_c[warp - 1u] : 0u) + vc - c;
        const uint32_t pi = base_i + (warp ? w_i[warp - 1u] : 0u) + vi - nt;
        if (e < NE) {
            off[e] = pc;
            cur[e] = pc;
            for (uint32_t k = 0; k < nt; k++) {
                const uint32_t rem = c - k * 64u;
                items[pi + k] = {(int32_t)e, pc + k * 64u, rem < 64u ? rem : 64u};
            }
        }
        __syncthreads();
        if (tid == 0) { base_c += w_c[7]; base_i += w_i[7]; }
        __syncthreads();
    }
    if (tid == 0) { *nv_out = base_c; *n_items_out = base_i; }
}

__global__ static void q4_vq4_scatter_kernel(int32_t *list, int32_t *inv, uint32_t *cur,
                                             const int32_t *sel, uint32_t npair, uint32_t NE) {
    const uint32_t p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= npair) return;
    const int32_t e = sel[p];
    if (e >= 0 && (uint32_t)e < NE) {
        const uint32_t pos = atomicAdd(&cur[e], 1u);
        list[pos] = (int32_t)p;
        inv[p] = (int32_t)pos;
    } else {
        inv[p] = -1;
    }
}

__global__ static void q4_vq4_gather_x_bf16_kernel(__nv_bfloat16 *dXa, const float *x,
                                                   const int32_t *list, const uint32_t *d_nv,
                                                   uint32_t k_used, uint32_t IN) {
    const uint32_t pos = blockIdx.x;
    if (pos >= *d_nv) return;
    const uint32_t t = (uint32_t)list[pos] / k_used;
    const float *src = x + (uint64_t)t * IN;
    __nv_bfloat16 *dst = dXa + (uint64_t)pos * IN;
    for (uint32_t d = threadIdx.x * 4u; d < IN; d += blockDim.x * 4u) {
        const float4 v = *(const float4 *)(src + d);
        __nv_bfloat162 b0 = __floats2bfloat162_rn(v.x, v.y);
        __nv_bfloat162 b1 = __floats2bfloat162_rn(v.z, v.w);
        uint2 u; memcpy(&u.x, &b0, 4); memcpy(&u.y, &b1, 4);
        *(uint2 *)(dst + d) = u;
    }
}

/* ---- Tensor Core BF16 MMA helpers (BM=64, BN=64, BK=64, 256 threads) ---- */
__device__ __forceinline__ static void q4_vq4_cb_to_bf16(uint2 *sCb, const __half *cb, uint32_t nc, uint32_t tid) {
    for (uint32_t i = tid; i < nc; i += 256u) {
        const uint2 h = ((const uint2 *)cb)[i];
        __half2 h0, h1; memcpy(&h0, &h.x, 4); memcpy(&h1, &h.y, 4);
        const float2 f0 = __half22float2(h0), f1 = __half22float2(h1);
        __nv_bfloat162 b0 = __floats2bfloat162_rn(f0.x, f0.y);
        __nv_bfloat162 b1 = __floats2bfloat162_rn(f1.x, f1.y);
        uint2 b; memcpy(&b.x, &b0, 4); memcpy(&b.y, &b1, 4);
        sCb[i] = b;
    }
}

__device__ __forceinline__ static void q4_vq4_load_a_tile(uint8_t *sA, const uint2 *sCb, const q4_vq4_mat &m,
                                                          uint32_t m0, uint32_t k0_idx, uint32_t tid) {
    const uint32_t k_pair = tid & 7u;
    #pragma unroll
    for (uint32_t c = 0; c < 2u; c++) {
        const uint32_t r_loc = (tid >> 3) + c * 32u;
        uint32_t c0, c1;
        q4_vq4_code2(m, m0 + r_loc, k0_idx + 2u * k_pair, c0, c1);
        const uint2 w0 = sCb[c0], w1 = sCb[c1];
        *(uint4 *)(sA + vqm_swz(r_loc, k_pair)) = make_uint4(w0.x, w0.y, w1.x, w1.y);
    }
}

__device__ __forceinline__ static void q4_vq4_load_b_tile(uint8_t *sB, const __nv_bfloat16 *dX,
                                                          uint32_t o0, uint32_t nt, uint32_t Kdim,
                                                          uint32_t k0, uint32_t tid) {
    const uint32_t chunk = tid & 7u;
    #pragma unroll
    for (uint32_t c = 0; c < 2u; c++) {
        const uint32_t r_loc = (tid >> 3) + c * 32u;
        const uint4 v = (r_loc < nt)
            ? *(const uint4 *)(dX + (uint64_t)(o0 + r_loc) * Kdim + k0 + chunk * 8u)
            : make_uint4(0u, 0u, 0u, 0u);
        *(uint4 *)(sB + vqm_swz(r_loc, chunk)) = v;
    }
}

__device__ __forceinline__ static void q4_vq4_mma_step(float acc[4][4], const uint8_t *sA, const uint8_t *sB,
                                                       uint32_t wm, uint32_t wn, uint32_t lane) {
    const uint32_t mt = lane >> 3;
    #pragma unroll
    for (uint32_t kk = 0; kk < 4u; kk++) {
        uint32_t a[4];
        vqm_ldsm4(a, sA + vqm_swz(wm * 16u + (lane & 7u) + (mt & 1u) * 8u, kk * 2u + (mt >> 1)));
        #pragma unroll
        for (uint32_t np = 0; np < 2u; np++) {
            uint32_t b[4];
            vqm_ldsm4(b, sB + vqm_swz(wn * 32u + np * 16u + (lane & 7u) + (mt >> 1) * 8u, kk * 2u + (mt & 1u)));
            vqm_mma(acc[2u * np], a, b[0], b[1]);
            vqm_mma(acc[2u * np + 1u], a, b[2], b[3]);
        }
    }
}

/* Fused gate + up + SwiGLU -> BF16 dAe (+ optional BF16 dHg16/dHu16 cache for training). */
__global__ static void __launch_bounds__(256, 2)
q4_vq4_mma_gu_kernel(__nv_bfloat16 *dAe, __nv_bfloat16 *dHg16, __nv_bfloat16 *dHu16,
                     const uint8_t *blob, const q4_vq4_item *items,
                     const uint32_t *d_n_items, const __nv_bfloat16 *dXa,
                     uint32_t IN, uint32_t MID) {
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
                    const float gb = v41_bf16r(gf), ub = v41_bf16r(uf);
                    const uint64_t idx = (uint64_t)(it.o0 + n) * MID + m;
                    if (dHg16) dHg16[idx] = __float2bfloat16_rn(gf);
                    if (dHu16) dHu16[idx] = __float2bfloat16_rn(uf);
                    const float act = v41_bf16r(gb / (1.0f + expf(-gb)));
                    dAe[idx] = __float2bfloat16_rn(act * ub);
                }
            }
        }
    }
}

/* Down projection W2 @ dAe -> FP32 dOa (+ optional BF16 dOa16 cache for training). */
__global__ static void __launch_bounds__(256, 2)
q4_vq4_mma_dn_kernel(float *dOa, __nv_bfloat16 *dOa16, const uint8_t *blob, const q4_vq4_item *items,
                     const uint32_t *d_n_items, const __nv_bfloat16 *dAe,
                     const float *gr_all, uint32_t MID, uint32_t OUT, uint32_t m_per_blk) {
    if (blockIdx.x >= *d_n_items) return;
    const q4_vq4_item it = items[blockIdx.x];
    const uint32_t m_base = blockIdx.y * m_per_blk, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    const uint32_t wm = warp >> 1, wn = warp & 1u;

    const q4_vq4_mat md = q4_vq4_open(blob, it.e, 2, OUT, MID, gr_all ? gr_all + (size_t)it.e * OUT : NULL);

    extern __shared__ __align__(16) uint8_t vq4_sh[];
    uint2 *sCb = (uint2 *)vq4_sh;
    uint8_t *sA = vq4_sh + 32768u;
    uint8_t *sB = vq4_sh + 40960u;

    q4_vq4_cb_to_bf16(sCb, md.cb, md.nc, tid);
    __syncthreads();

    if (m_per_blk >= 128u) {
        for (uint32_t mb = 0u; mb < m_per_blk; mb += 128u) {
            const uint32_t m0 = m_base + mb, m1 = m0 + 64u;
            float acc0[4][4] = {{0}}, acc1[4][4] = {{0}};
            for (uint32_t k0 = 0; k0 < MID; k0 += 64u) {
                q4_vq4_load_b_tile(sB, dAe, it.o0, it.nt, MID, k0, tid);
                q4_vq4_load_a_tile(sA, sCb, md, m0, k0 >> 2, tid);
                __syncthreads();
                q4_vq4_mma_step(acc0, sA, sB, wm, wn, lane);
                __syncthreads();
                q4_vq4_load_a_tile(sA, sCb, md, m1, k0 >> 2, tid);
                __syncthreads();
                q4_vq4_mma_step(acc1, sA, sB, wm, wn, lane);
                __syncthreads();
            }
            #pragma unroll
            for (uint32_t r2 = 0; r2 < 2u; r2++) {
                const uint32_t row0 = m0 + wm * 16u + (lane >> 2) + r2 * 8u;
                const uint32_t row1 = m1 + wm * 16u + (lane >> 2) + r2 * 8u;
                const float g0 = __half2float(md.gr[row0]) * (md.gov ? md.gov[row0] : 1.0f);
                const float g1 = __half2float(md.gr[row1]) * (md.gov ? md.gov[row1] : 1.0f);
                #pragma unroll
                for (uint32_t f = 0; f < 4u; f++) {
                    #pragma unroll
                    for (uint32_t e = 0; e < 2u; e++) {
                        const uint32_t n = wn * 32u + f * 8u + (lane & 3u) * 2u + e;
                        if (n < it.nt) {
                            const float v0 = acc0[f][r2 * 2u + e] * g0;
                            const float v1 = acc1[f][r2 * 2u + e] * g1;
                            const uint64_t i0 = (uint64_t)(it.o0 + n) * OUT + row0;
                            const uint64_t i1 = (uint64_t)(it.o0 + n) * OUT + row1;
                            dOa[i0] = v0;
                            dOa[i1] = v1;
                            if (dOa16) {
                                dOa16[i0] = __float2bfloat16_rn(v0);
                                dOa16[i1] = __float2bfloat16_rn(v1);
                            }
                        }
                    }
                }
            }
        }
        return;
    }

    float acc[4][4] = {{0}};
    for (uint32_t k0 = 0; k0 < MID; k0 += 64u) {
        q4_vq4_load_b_tile(sB, dAe, it.o0, it.nt, MID, k0, tid);
        q4_vq4_load_a_tile(sA, sCb, md, m_base, k0 >> 2, tid);
        __syncthreads();
        q4_vq4_mma_step(acc, sA, sB, wm, wn, lane);
        __syncthreads();
    }
    #pragma unroll
    for (uint32_t r2 = 0; r2 < 2u; r2++) {
        const uint32_t m = m_base + wm * 16u + (lane >> 2) + r2 * 8u;
        const float g = __half2float(md.gr[m]) * (md.gov ? md.gov[m] : 1.0f);
        #pragma unroll
        for (uint32_t f = 0; f < 4u; f++) {
            #pragma unroll
            for (uint32_t e = 0; e < 2u; e++) {
                const uint32_t n = wn * 32u + f * 8u + (lane & 3u) * 2u + e;
                if (n < it.nt) {
                    const float v = acc[f][r2 * 2u + e] * g;
                    const uint64_t idx = (uint64_t)(it.o0 + n) * OUT + m;
                    dOa[idx] = v;
                    if (dOa16) dOa16[idx] = __float2bfloat16_rn(v);
                }
            }
        }
    }
}
