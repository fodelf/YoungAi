/* cuda_qwen4_vq4_verify.inc.cu — Grouped coalesced warp-streaming DQVL v4 kernels for n=2..8 speculative verify. */

static v41_scratch g_q4vq4_v_items, g_q4vq4_v_cnt, g_q4vq4_v_x16;

typedef struct {
    int32_t e;
    uint16_t cnt;
    uint16_t p[8];
} q4_vq4_vitem;

__global__ static void q4_vq4_verify_order_kernel(q4_vq4_vitem *items1, q4_vq4_vitem *itemsM, uint32_t *ncnt,
                                                  const int32_t *sel, uint32_t npair, uint32_t NE, uint32_t M_cap) {
    v41_pdl_wait();
    const uint32_t tid = threadIdx.x;
    __shared__ int32_t s_sel[64];
    __shared__ uint32_t s_n1, s_nM;
    if (tid < npair) s_sel[tid] = sel[tid];
    if (tid == 0u) { s_n1 = 0u; s_nM = 0u; }
    __syncthreads();
    for (uint32_t e = tid; e < NE; e += blockDim.x) {
        q4_vq4_vitem cur;
        cur.e = (int32_t)e;
        cur.cnt = 0u;
        for (uint32_t p = 0u; p < npair; p++) {
            if (s_sel[p] == (int32_t)e) {
                cur.p[cur.cnt++] = (uint16_t)p;
                if (cur.cnt == M_cap) {
                    const uint32_t idx = atomicAdd(&s_nM, 1u);
                    itemsM[idx] = cur;
                    cur.cnt = 0u;
                }
            }
        }
        if (cur.cnt == 1u) {
            const uint32_t idx = atomicAdd(&s_n1, 1u);
            items1[idx] = cur;
        } else if (cur.cnt > 1u) {
            const uint32_t idx = atomicAdd(&s_nM, 1u);
            itemsM[idx] = cur;
        }
    }
    __syncthreads();
    if (tid == 0u) { ncnt[0] = s_n1; ncnt[1] = s_nM; }
}

__global__ static void q4_vq4_verify_xpack_kernel(uint16_t *x16, const float *x, uint32_t IN) {
    v41_pdl_wait();
    const uint32_t t = blockIdx.x, tid = threadIdx.x;
    const float4 *x4 = (const float4 *)(x + (uint64_t)t * IN);
    uint2 *dst2 = (uint2 *)(x16 + (uint64_t)t * IN);
    for (uint32_t d4 = tid; d4 < (IN >> 2); d4 += blockDim.x) {
        const float4 v = x4[d4];
        const float b0 = v41_bf16r(v.x), b1 = v41_bf16r(v.y), b2 = v41_bf16r(v.z), b3 = v41_bf16r(v.w);
        dst2[d4] = make_uint2((__float_as_uint(b0) >> 16) | (__float_as_uint(b1) & 0xFFFF0000u),
                             (__float_as_uint(b2) >> 16) | (__float_as_uint(b3) & 0xFFFF0000u));
    }
}

template <int NBIT, uint32_t M>
__device__ __forceinline__ static void q4_vq4_stream_m(const q4_vq4_mat &m_mat, uint32_t r0, uint32_t n, uint32_t cnt,
                                                         const uint2 *x_bf16, uint32_t x_stride_u2, const uint2 *sh_cb,
                                                         q4_vq4_blk *carry, const uint32_t *next_p, uint32_t next_nw,
                                                         float *res_out) {
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t R = m_mat.nidx_row >> 5, G = n * R;
    const uint32_t a = (lane * (uint32_t)NBIT) >> 5, sh = (lane * (uint32_t)NBIT) & 31u;
    const uint32_t *base = (const uint32_t *)(m_mat.ix + (size_t)r0 * m_mat.brow);
    float g1 = 0.0f, g2 = 1.0f;
    if (lane < n) {
        g1 = __half2float(m_mat.gr[r0 + lane]);
        if (m_mat.gov) g2 = m_mat.gov[r0 + lane];
    }
    q4_vq4_blk cur = *carry;
    float acc[M];
    #pragma unroll
    for (uint32_t m = 0u; m < M; m++) { acc[m] = 0.0f; res_out[m] = 0.0f; }
    uint32_t kin = 0u, row = 0u;
    for (uint32_t g0 = 0u; g0 < G; g0 += 8u) {
        q4_vq4_blk nxt;
        if (g0 + 8u < G) {
            const uint32_t rem = G - g0 - 8u, nr = rem < 8u ? rem : 8u;
            nxt = q4_vq4_blk_load(base + (size_t)(g0 + 8u) * (uint32_t)NBIT, nr * (uint32_t)NBIT);
        } else if (next_p) {
            nxt = q4_vq4_blk_load(next_p, next_nw);
        } else {
            nxt.w0 = 0u; nxt.w1 = 0u; nxt.w2 = 0u;
        }
        const uint32_t rounds = (G - g0 < 8u) ? (G - g0) : 8u;
        #pragma unroll
        for (uint32_t k = 0u; k < 8u; k++) {
            if (k >= rounds) break;
            const uint32_t f = k * (uint32_t)NBIT;
            const uint32_t lo_r = ((f & 31u) > 32u - (uint32_t)NBIT) ? ((f + 31u - lane) >> 5) : (f >> 5);
            const uint32_t hi_r = (((f + 1u) & 31u) > 32u - (uint32_t)NBIT) ? ((f + 32u - lane) >> 5) : ((f + 1u) >> 5);
            const uint32_t lo = __shfl_sync(0xffffffffu, q4_vq4_sel3(lo_r, cur.w0, cur.w1, cur.w2), (int)((f + a) & 31u));
            const uint32_t hi = __shfl_sync(0xffffffffu, q4_vq4_sel3(hi_r, cur.w0, cur.w1, cur.w2), (int)((f + a + 1u) & 31u));
            const uint32_t v = __funnelshift_r(lo, hi, sh) & ((1u << NBIT) - 1u);
            const uint2 cw = sh_cb[v];
            __half2 h0, h1; memcpy(&h0, &cw.x, 4); memcpy(&h1, &cw.y, 4);
            const float2 f0 = __half22float2(h0), f1 = __half22float2(h1);
            #pragma unroll
            for (uint32_t m = 0u; m < M; m++) {
                if (m < cnt) {
                    const uint2 xw = x_bf16[m * x_stride_u2 + kin * 32u + lane];
                    acc[m] += __uint_as_float(xw.x << 16) * f0.x + __uint_as_float(xw.x & 0xffff0000u) * f0.y
                            + __uint_as_float(xw.y << 16) * f1.x + __uint_as_float(xw.y & 0xffff0000u) * f1.y;
                }
            }
            if (++kin == R) {
                const float a1 = __shfl_sync(0xffffffffu, g1, (int)row);
                const float a2 = m_mat.gov ? __shfl_sync(0xffffffffu, g2, (int)row) : 1.0f;
                const float sc = __fmul_rn(a1, a2);
                #pragma unroll
                for (uint32_t m = 0u; m < M; m++) {
                    if (m < cnt) {
                        float am = acc[m];
                        for (int o = 16; o > 0; o >>= 1) am += __shfl_xor_sync(0xffffffffu, am, o);
                        if (lane == row) res_out[m] = __fmul_rn(am, sc);
                    }
                    acc[m] = 0.0f;
                }
                kin = 0u; row++;
            }
        }
        cur = nxt;
    }
    *carry = cur;
}

template <int NBIT, uint32_t M>
__global__ static void __launch_bounds__(512, 2)
q4_vq4_verify_gu_kernel(uint16_t *mid16, const uint8_t *blob, const q4_vq4_vitem *items,
                        const uint32_t *ncnt_p, const uint16_t *x16, uint32_t K, uint32_t IN, uint32_t MID) {
    v41_pdl_wait();
    extern __shared__ __align__(16) uint8_t dec_sh[];
    const uint32_t g = blockIdx.x, r_blk = blockIdx.y;
    if (g >= *ncnt_p) return;
    const q4_vq4_vitem it = items[g];
    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    const uint32_t r0 = r_blk * 32u + warp * 2u;
    const uint32_t cnt = it.cnt;
    const q4_vq4_mat mg = q4_vq4_open(blob, it.e, 0, MID, IN, NULL);
    const q4_vq4_mat mu = q4_vq4_open(blob, it.e, 1, MID, IN, NULL);
    __half *sh_cb = (__half *)(dec_sh + (size_t)M * IN * 2u);
    q4_vq4_copy_cb(sh_cb, mg.cb, mg.nc, tid);
    const uint32_t n = (r0 + 2u <= MID) ? 2u : (r0 < MID ? MID - r0 : 0u);
    q4_vq4_blk carry = {0u, 0u, 0u};
    const uint32_t R = mg.nidx_row >> 5;
    if (n > 0u) {
        const uint32_t nr = (n * R < 8u) ? (n * R) : 8u;
        carry = q4_vq4_blk_load((const uint32_t *)(mg.ix + (size_t)r0 * mg.brow), nr * (uint32_t)NBIT);
    }
    for (uint32_t m = 0u; m < cnt; m++) {
        const uint32_t tok = (uint32_t)it.p[m] / K;
        const uint4 *s4 = (const uint4 *)(x16 + (uint64_t)tok * IN);
        uint4 *d4 = (uint4 *)dec_sh + (size_t)m * (IN >> 3);
        for (uint32_t i = tid; i < (IN >> 3); i += blockDim.x) d4[i] = s4[i];
    }
    __syncthreads();
    if (n == 0u) return;
    const uint32_t up_nw = ((n * R) < 8u ? (n * R) : 8u) * (uint32_t)NBIT;
    const uint32_t *up_p = (const uint32_t *)(mu.ix + (size_t)r0 * mu.brow);
    float gs[M], us[M];
    q4_vq4_stream_m<NBIT, M>(mg, r0, n, cnt, (const uint2 *)dec_sh, IN >> 2, (const uint2 *)sh_cb, &carry, up_p, up_nw, gs);
    q4_vq4_stream_m<NBIT, M>(mu, r0, n, cnt, (const uint2 *)dec_sh, IN >> 2, (const uint2 *)sh_cb, &carry, NULL, 0u, us);
    if (lane < n) {
        #pragma unroll
        for (uint32_t m = 0u; m < M; m++) {
            if (m < cnt) {
                const float gb = v41_bf16r(gs[m]), ub = v41_bf16r(us[m]);
                const float act = v41_bf16r(gb / (1.0f + expf(-gb)));
                const float mv = v41_bf16r(act * ub);
                mid16[(uint64_t)it.p[m] * MID + r0 + lane] = (uint16_t)(__float_as_uint(mv) >> 16);
            }
        }
    }
}

template <int NBIT, uint32_t M>
__global__ static void __launch_bounds__(512, 2)
q4_vq4_verify_dn_kernel(float *tmp, const uint8_t *blob, const q4_vq4_vitem *items,
                        const uint32_t *ncnt_p, const uint16_t *mid16, const float *gr_all,
                        uint32_t MID, uint32_t OUT) {
    v41_pdl_wait();
    extern __shared__ __align__(16) uint8_t dec_sh[];
    const uint32_t g = blockIdx.x, r_blk = blockIdx.y;
    if (g >= *ncnt_p) return;
    const q4_vq4_vitem it = items[g];
    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    const uint32_t r0 = r_blk * 128u + warp * 8u, cnt = it.cnt;
    const q4_vq4_mat md = q4_vq4_open(blob, it.e, 2, OUT, MID, gr_all ? gr_all + (size_t)it.e * OUT : NULL);
    __half *sh_cb = (__half *)(dec_sh + (size_t)M * MID * 2u);
    q4_vq4_copy_cb(sh_cb, md.cb, md.nc, tid);
    const uint32_t n = (r0 + 8u <= OUT) ? 8u : (r0 < OUT ? OUT - r0 : 0u);
    q4_vq4_blk carry = {0u, 0u, 0u};
    const uint32_t R = md.nidx_row >> 5;
    if (n > 0u) {
        const uint32_t nr = (n * R < 8u) ? (n * R) : 8u;
        carry = q4_vq4_blk_load((const uint32_t *)(md.ix + (size_t)r0 * md.brow), nr * (uint32_t)NBIT);
    }
    for (uint32_t m = 0u; m < cnt; m++) {
        const uint16_t *ms = mid16 + (uint64_t)it.p[m] * MID;
        if ((((uintptr_t)ms & 15u) == 0u) && ((MID & 7u) == 0u)) {
            uint4 *d4 = (uint4 *)dec_sh + (size_t)m * (MID >> 3); const uint4 *s4 = (const uint4 *)ms;
            for (uint32_t i = tid; i < (MID >> 3); i += blockDim.x) d4[i] = s4[i];
        } else {
            uint32_t *d2 = (uint32_t *)dec_sh + (size_t)m * (MID >> 1); const uint32_t *s2 = (const uint32_t *)ms;
            for (uint32_t i = tid; i < (MID >> 1); i += blockDim.x) d2[i] = s2[i];
        }
    }
    __syncthreads();
    if (n == 0u) return;
    float ys[M];
    q4_vq4_stream_m<NBIT, M>(md, r0, n, cnt, (const uint2 *)dec_sh, MID >> 2, (const uint2 *)sh_cb, &carry, NULL, 0u, ys);
    if (lane < n) {
        #pragma unroll
        for (uint32_t m = 0u; m < M; m++) {
            if (m < cnt) tmp[(uint64_t)it.p[m] * OUT + r0 + lane] = ys[m];
        }
    }
}

__global__ static void q4_vq4_verify_red_kernel(float *out, const float *tmp, const int32_t *sel,
                                                const float *rw, uint32_t n_tok, uint32_t K, uint32_t OUT) {
    v41_pdl_wait();
    const uint32_t t = blockIdx.y;
    if (t >= n_tok) return;
    if ((OUT & 3u) == 0u) {
        const uint32_t d4 = blockIdx.x * blockDim.x + threadIdx.x;
        if (d4 >= (OUT >> 2)) return;
        float4 tot = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (uint32_t k = 0; k < K; k++) {
            const uint64_t p = (uint64_t)t * K + k;
            if (sel[p] < 0) continue;
            const float w = rw[p];
            const float4 v = ((const float4 *)(tmp + p * OUT))[d4];
            tot.x += w * v.x; tot.y += w * v.y; tot.z += w * v.z; tot.w += w * v.w;
        }
        ((float4 *)(out + (uint64_t)t * OUT))[d4] = tot;
        return;
    }
    const uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= OUT) return;
    float tot = 0.0f;
    for (uint32_t k = 0; k < K; k++) {
        const uint64_t p = (uint64_t)t * K + k;
        if (sel[p] >= 0) tot += rw[p] * tmp[p * OUT + d];
    }
    out[(uint64_t)t * OUT + d] = tot;
}

static int ds4_gpu_qwen4_vq4_verify_prepare(void) {
    return v41_grow(&g_q4vq4_v_items, 96ull * sizeof(q4_vq4_vitem), "q4 vq4 vitems") != NULL &&
           v41_grow(&g_q4vq4_v_cnt, 8ull * sizeof(uint32_t), "q4 vq4 vcnt") != NULL &&
           v41_grow(&g_q4vq4_v_x16, 8ull * 2048u * 2u, "q4 vq4 vx16") != NULL;
}

template <int NBIT, uint32_t MCAP>
static int q4_vq4_verify_launch_m(uint16_t *mid16, float *tmp, const uint8_t *blob,
                                  const q4_vq4_vitem *it1, const q4_vq4_vitem *itM, const uint32_t *ncnt,
                                  const uint16_t *x16, const float *gr_all, uint32_t npair,
                                  uint32_t K, uint32_t IN, uint32_t MID, uint32_t OUT, uint32_t cb_b, cudaStream_t cs) {
    const uint32_t ggu = (MID + 31u) / 32u, gdn = (OUT + 127u) / 128u, gm = npair / 2u;
    q4_vq4_verify_gu_kernel<NBIT, 1u><<<dim3(npair, ggu), 512u, IN * 2u + cb_b, cs>>>(
        mid16, blob, it1, ncnt, x16, K, IN, MID);
    if (!cuda_ok(cudaGetLastError(), "q4 vq4 vgu1")) return 0;
    q4_vq4_verify_gu_kernel<NBIT, MCAP><<<dim3(gm, ggu), 512u, MCAP * IN * 2u + cb_b, cs>>>(
        mid16, blob, itM, ncnt + 1u, x16, K, IN, MID);
    if (!cuda_ok(cudaGetLastError(), "q4 vq4 vguM")) return 0;
    q4_vq4_verify_dn_kernel<NBIT, 1u><<<dim3(npair, gdn), 512u, MID * 2u + cb_b, cs>>>(
        tmp, blob, it1, ncnt, mid16, gr_all, MID, OUT);
    if (!cuda_ok(cudaGetLastError(), "q4 vq4 vdn1")) return 0;
    q4_vq4_verify_dn_kernel<NBIT, MCAP><<<dim3(gm, gdn), 512u, MCAP * MID * 2u + cb_b, cs>>>(
        tmp, blob, itM, ncnt + 1u, mid16, gr_all, MID, OUT);
    return cuda_ok(cudaGetLastError(), "q4 vq4 vdnM");
}

static int ds4_gpu_qwen4_routed_moe_vq4_verify_dispatch(float *out, uint16_t *mid16, float *tmp,
                                                        const uint8_t *blob, const int32_t *sel,
                                                        const float *rw, const float *x, const float *gr_all,
                                                        uint32_t nbit, uint32_t max_nc, uint32_t NE, uint32_t K,
                                                        uint32_t IN, uint32_t MID, uint32_t OUT, uint32_t n_tok, cudaStream_t cs) {
    const uint32_t npair = n_tok * K, cb_b = max_nc * 8u;
    if (npair > 64u || (nbit != 9u && nbit != 10u)) return 0;
    uint32_t mcap = (n_tok <= 2u) ? 2u : ((n_tok <= 4u || (8u * IN * 2u + cb_b > 49152u)) ? 4u : 8u);
    if (mcap * IN * 2u + cb_b > 49152u) return 0;
    q4_vq4_vitem *items = (q4_vq4_vitem *)v41_grow(&g_q4vq4_v_items, 96ull * sizeof(q4_vq4_vitem), "q4 vq4 vitems");
    uint32_t *ncnt = (uint32_t *)v41_grow(&g_q4vq4_v_cnt, 8ull * sizeof(uint32_t), "q4 vq4 vcnt");
    uint16_t *x16 = (uint16_t *)v41_grow(&g_q4vq4_v_x16, (uint64_t)n_tok * IN * 2u, "q4 vq4 vx16");
    if (!mid16 || !tmp || !items || !ncnt || !x16) return 0;
    q4_vq4_vitem *it1 = items, *itM = items + 64;
    q4_vq4_verify_order_kernel<<<1u, 256u, 0, cs>>>(it1, itM, ncnt, sel, npair, NE, mcap);
    if (!cuda_ok(cudaGetLastError(), "q4 vq4 vorder")) return 0;
    q4_vq4_verify_xpack_kernel<<<n_tok, 256u, 0, cs>>>(x16, x, IN);
    if (!cuda_ok(cudaGetLastError(), "q4 vq4 vxpack")) return 0;
    int ok = 0;
    if (nbit == 9u) {
        if (mcap == 2u) ok = q4_vq4_verify_launch_m<9, 2u>(mid16, tmp, blob, it1, itM, ncnt, x16, gr_all, npair, K, IN, MID, OUT, cb_b, cs);
        else if (mcap == 4u) ok = q4_vq4_verify_launch_m<9, 4u>(mid16, tmp, blob, it1, itM, ncnt, x16, gr_all, npair, K, IN, MID, OUT, cb_b, cs);
        else ok = q4_vq4_verify_launch_m<9, 8u>(mid16, tmp, blob, it1, itM, ncnt, x16, gr_all, npair, K, IN, MID, OUT, cb_b, cs);
    } else {
        if (mcap == 2u) ok = q4_vq4_verify_launch_m<10, 2u>(mid16, tmp, blob, it1, itM, ncnt, x16, gr_all, npair, K, IN, MID, OUT, cb_b, cs);
        else if (mcap == 4u) ok = q4_vq4_verify_launch_m<10, 4u>(mid16, tmp, blob, it1, itM, ncnt, x16, gr_all, npair, K, IN, MID, OUT, cb_b, cs);
        else ok = q4_vq4_verify_launch_m<10, 8u>(mid16, tmp, blob, it1, itM, ncnt, x16, gr_all, npair, K, IN, MID, OUT, cb_b, cs);
    }
    if (!ok) return 0;
    const uint32_t n_red = (OUT & 3u) ? ((OUT + 255u) / 256u) : (((OUT >> 2) + 255u) / 256u);
    q4_vq4_verify_red_kernel<<<dim3(n_red, n_tok), 256u, 0, cs>>>(out, tmp, sel, rw, n_tok, K, OUT);
    return cuda_ok(cudaGetLastError(), "q4 vq4 vred");
}
