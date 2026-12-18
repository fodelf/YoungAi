/* cuda_qwen4_vq4_dec.inc.cu — Coalesced warp-streaming DQVL v4 decode kernels. */

__device__ __forceinline__ static void q4_vq4_copy_cb(__half *dst, const __half *src, uint32_t nc, uint32_t tid) {
    if ((((uintptr_t)src & 15u) == 0u) && ((nc & 1u) == 0u)) {
        uint4 *d4 = (uint4 *)dst; const uint4 *s4 = (const uint4 *)src;
        for (uint32_t i = tid, n4 = nc >> 1; i < n4; i += blockDim.x) d4[i] = s4[i];
    } else {
        uint32_t *d2 = (uint32_t *)dst; const uint32_t *s2 = (const uint32_t *)src;
        for (uint32_t i = tid, n2 = nc * 2u; i < n2; i += blockDim.x) d2[i] = s2[i];
    }
}

typedef struct { uint32_t w0, w1, w2; } q4_vq4_blk;

__device__ __forceinline__ static uint32_t q4_vq4_sel3(uint32_t r, uint32_t w0, uint32_t w1, uint32_t w2) {
    return r == 0u ? w0 : (r == 1u ? w1 : w2);
}

__device__ __forceinline__ static q4_vq4_blk q4_vq4_blk_load(const uint32_t *p, uint32_t nw) {
    const uint32_t lane = threadIdx.x & 31u;
    q4_vq4_blk b; b.w0 = 0u; b.w1 = 0u; b.w2 = 0u;
    if (lane < nw) b.w0 = __ldcs(p + lane);
    if (lane + 32u < nw) b.w1 = __ldcs(p + lane + 32u);
    if (lane + 64u < nw) b.w2 = __ldcs(p + lane + 64u);
    return b;
}

template <int NBIT>
__device__ __forceinline__ static float q4_vq4_stream(const q4_vq4_mat &m, uint32_t r0, uint32_t n,
                                                      const uint2 *x_bf16, const uint2 *sh_cb,
                                                      q4_vq4_blk *carry, const uint32_t *next_p, uint32_t next_nw) {
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t R = m.nidx_row >> 5, G = n * R;
    const uint32_t a = (lane * (uint32_t)NBIT) >> 5, sh = (lane * (uint32_t)NBIT) & 31u;
    const uint32_t *base = (const uint32_t *)(m.ix + (size_t)r0 * m.brow);
    float g1 = 0.0f, g2 = 1.0f;
    if (lane < n) {
        g1 = __half2float(m.gr[r0 + lane]);
        if (m.gov) g2 = m.gov[r0 + lane];
    }
    q4_vq4_blk cur = *carry;
    float acc = 0.0f, res = 0.0f;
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
            const uint2 xw = x_bf16[kin * 32u + lane];
            const uint32_t f = k * (uint32_t)NBIT;
            const uint32_t lo_r = ((f & 31u) > 32u - (uint32_t)NBIT) ? ((f + 31u - lane) >> 5) : (f >> 5);
            const uint32_t hi_r = (((f + 1u) & 31u) > 32u - (uint32_t)NBIT) ? ((f + 32u - lane) >> 5) : ((f + 1u) >> 5);
            const uint32_t lo = __shfl_sync(0xffffffffu, q4_vq4_sel3(lo_r, cur.w0, cur.w1, cur.w2), (int)((f + a) & 31u));
            const uint32_t hi = __shfl_sync(0xffffffffu, q4_vq4_sel3(hi_r, cur.w0, cur.w1, cur.w2), (int)((f + a + 1u) & 31u));
            const uint32_t v = __funnelshift_r(lo, hi, sh) & ((1u << NBIT) - 1u);
            const uint2 cw = sh_cb[v];
            __half2 h0, h1; memcpy(&h0, &cw.x, 4); memcpy(&h1, &cw.y, 4);
            const float2 f0 = __half22float2(h0), f1 = __half22float2(h1);
            acc += __uint_as_float(xw.x << 16) * f0.x + __uint_as_float(xw.x & 0xffff0000u) * f0.y
                 + __uint_as_float(xw.y << 16) * f1.x + __uint_as_float(xw.y & 0xffff0000u) * f1.y;
            if (++kin == R) {
                for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
                const float a1 = __shfl_sync(0xffffffffu, g1, (int)row);
                const float a2 = m.gov ? __shfl_sync(0xffffffffu, g2, (int)row) : 1.0f;
                const float sc = __fmul_rn(a1, a2);
                if (lane == row) res = __fmul_rn(acc, sc);
                acc = 0.0f; kin = 0u; row++;
            }
        }
        cur = nxt;
    }
    *carry = cur;
    return res;
}

template <int NBIT>
__global__ static void __launch_bounds__(512, 3)
q4_vq4_dec_gu_stream_kernel(uint16_t *mid16, const uint8_t *blob, const int32_t *sel,
                            const float *x, uint32_t K, uint32_t IN, uint32_t MID) {
    v41_pdl_wait();
    extern __shared__ __align__(16) uint8_t dec_sh[];
    const uint32_t pair = blockIdx.x, r_blk = blockIdx.y;
    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    const uint32_t r0 = r_blk * 32u + warp * 2u;
    if (pair >= K) return;
    const int32_t e = sel[pair];
    if (e < 0) {
        if (lane < 2u && r0 + lane < MID) mid16[(uint64_t)pair * MID + r0 + lane] = 0u;
        return;
    }
    const q4_vq4_mat mg = q4_vq4_open(blob, e, 0, MID, IN, NULL);
    const q4_vq4_mat mu = q4_vq4_open(blob, e, 1, MID, IN, NULL);
    __half *sh_cb = (__half *)(dec_sh + IN * 2u);
    q4_vq4_copy_cb(sh_cb, mg.cb, mg.nc, tid);
    const uint32_t n = (r0 + 2u <= MID) ? 2u : (r0 < MID ? MID - r0 : 0u);
    q4_vq4_blk carry = {0u, 0u, 0u};
    const uint32_t R = mg.nidx_row >> 5;
    if (n > 0u) {
        const uint32_t nr = (n * R < 8u) ? (n * R) : 8u;
        carry = q4_vq4_blk_load((const uint32_t *)(mg.ix + (size_t)r0 * mg.brow), nr * (uint32_t)NBIT);
    }
    uint2 *sx2 = (uint2 *)dec_sh;
    const float4 *x4 = (const float4 *)x;
    for (uint32_t d4 = tid; d4 < (IN >> 2); d4 += blockDim.x) {
        const float4 v = x4[d4];
        const float b0 = v41_bf16r(v.x), b1 = v41_bf16r(v.y), b2 = v41_bf16r(v.z), b3 = v41_bf16r(v.w);
        sx2[d4] = make_uint2((__float_as_uint(b0) >> 16) | (__float_as_uint(b1) & 0xFFFF0000u),
                             (__float_as_uint(b2) >> 16) | (__float_as_uint(b3) & 0xFFFF0000u));
    }
    __syncthreads();
    if (n == 0u) return;
    const uint32_t up_nw = ((n * R) < 8u ? (n * R) : 8u) * (uint32_t)NBIT;
    const uint32_t *up_p = (const uint32_t *)(mu.ix + (size_t)r0 * mu.brow);
    const float gs = q4_vq4_stream<NBIT>(mg, r0, n, (const uint2 *)dec_sh, (const uint2 *)sh_cb, &carry, up_p, up_nw);
    const float us = q4_vq4_stream<NBIT>(mu, r0, n, (const uint2 *)dec_sh, (const uint2 *)sh_cb, &carry, NULL, 0u);
    if (lane < n) {
        const float gb = v41_bf16r(gs), ub = v41_bf16r(us);
        const float act = v41_bf16r(gb / (1.0f + expf(-gb)));
        const float mv = v41_bf16r(act * ub);
        mid16[(uint64_t)pair * MID + r0 + lane] = (uint16_t)(__float_as_uint(mv) >> 16);
    }
}

template <int NBIT>
__global__ static void __launch_bounds__(512, 3)
q4_vq4_dec_dn_stream_kernel(float *tmp, const uint8_t *blob, const int32_t *sel,
                            const uint16_t *mid16, const float *gr_all,
                            uint32_t K, uint32_t MID, uint32_t OUT) {
    v41_pdl_wait();
    extern __shared__ __align__(16) uint8_t dec_sh[];
    const uint32_t pair = blockIdx.x, r_blk = blockIdx.y;
    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    const uint32_t r0 = r_blk * 128u + warp * 8u;
    if (pair >= K) return;
    const int32_t e = sel[pair];
    if (e < 0) {
        if (lane < 8u && r0 + lane < OUT) tmp[(uint64_t)pair * OUT + r0 + lane] = 0.0f;
        return;
    }
    const q4_vq4_mat md = q4_vq4_open(blob, e, 2, OUT, MID, gr_all ? gr_all + (size_t)e * OUT : NULL);
    __half *sh_cb = (__half *)(dec_sh + MID * 2u);
    q4_vq4_copy_cb(sh_cb, md.cb, md.nc, tid);
    const uint32_t n = (r0 + 8u <= OUT) ? 8u : (r0 < OUT ? OUT - r0 : 0u);
    q4_vq4_blk carry = {0u, 0u, 0u};
    const uint32_t R = md.nidx_row >> 5;
    if (n > 0u) {
        const uint32_t nr = (n * R < 8u) ? (n * R) : 8u;
        carry = q4_vq4_blk_load((const uint32_t *)(md.ix + (size_t)r0 * md.brow), nr * (uint32_t)NBIT);
    }
    const uint16_t *ms = mid16 + (uint64_t)pair * MID;
    if ((((uintptr_t)ms & 15u) == 0u) && ((MID & 7u) == 0u)) {
        uint4 *d4 = (uint4 *)dec_sh; const uint4 *s4 = (const uint4 *)ms;
        for (uint32_t i = tid; i < (MID >> 3); i += blockDim.x) d4[i] = s4[i];
    } else {
        uint32_t *d2 = (uint32_t *)dec_sh; const uint32_t *s2 = (const uint32_t *)ms;
        for (uint32_t i = tid; i < (MID >> 1); i += blockDim.x) d2[i] = s2[i];
    }
    __syncthreads();
    if (n == 0u) return;
    const float ys = q4_vq4_stream<NBIT>(md, r0, n, (const uint2 *)dec_sh, (const uint2 *)sh_cb, &carry, NULL, 0u);
    if (lane < n) tmp[(uint64_t)pair * OUT + r0 + lane] = ys;
}
