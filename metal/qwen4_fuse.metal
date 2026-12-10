// qwen4_fuse.metal — Fast BF16 amp sidecar decode kernels + fused Hyper-Connection decode kernels (n <= 8).
// Compiled after qwen4_vq4.metal; shares struct q4_k_args and v41 helpers.

inline float q4_dot8_bf16_dev(uint4 bv, device const float *x) {
    const float4 x0 = *(device const float4 *)x, x1 = *(device const float4 *)(x + 4u);
    const float4 w0 = float4(as_type<float>((bv.x & 0xFFFFu) << 16), as_type<float>(bv.x & 0xFFFF0000u),
                             as_type<float>((bv.y & 0xFFFFu) << 16), as_type<float>(bv.y & 0xFFFF0000u));
    const float4 w1 = float4(as_type<float>((bv.z & 0xFFFFu) << 16), as_type<float>(bv.z & 0xFFFF0000u),
                             as_type<float>((bv.w & 0xFFFFu) << 16), as_type<float>(bv.w & 0xFFFF0000u));
    return dot(w0, x0) + dot(w1, x1);
}

inline float q4_dot8_bf16_tg(uint4 bv, threadgroup const float *x) {
    const float4 x0 = float4(x[0], x[1], x[2], x[3]), x1 = float4(x[4], x[5], x[6], x[7]);
    const float4 w0 = float4(as_type<float>((bv.x & 0xFFFFu) << 16), as_type<float>(bv.x & 0xFFFF0000u),
                             as_type<float>((bv.y & 0xFFFFu) << 16), as_type<float>(bv.y & 0xFFFF0000u));
    const float4 w1 = float4(as_type<float>((bv.z & 0xFFFFu) << 16), as_type<float>(bv.z & 0xFFFF0000u),
                             as_type<float>((bv.w & 0xFFFFu) << 16), as_type<float>(bv.w & 0xFFFF0000u));
    return dot(w0, x0) + dot(w1, x1);
}

// BF16 amp T[t][k] = dot(x[t], B16[k]): grid (ceil(K/8), 1, 1), TG 256 (D % 8 == 0).
kernel void kernel_q4_amp_bf16_t(constant v41_n_args &a [[buffer(0)]], device float *T [[buffer(1)]],
                                 device const float *x [[buffer(2)]], device const ushort *B16 [[buffer(3)]],
                                 uint tg [[threadgroup_position_in_grid]], uint sgitg [[simdgroup_index_in_threadgroup]],
                                 uint lane [[thread_index_in_simdgroup]]) {
    const uint n_tok = a.n0, D = a.n1, K = a.n2, k = tg * 8u + sgitg;
    if (k >= K) return;
    float acc[8];
    for (uint t = 0u; t < 8u; t++) acc[t] = 0.0f;
    device const ushort *brow = B16 + (ulong)k * D;
    for (uint c0 = lane * 8u; c0 < D; c0 += 256u) {
        const uint4 bv = *(device const uint4 *)(brow + c0);
        for (uint t = 0u; t < n_tok; t++) acc[t] += q4_dot8_bf16_dev(bv, x + (ulong)t * D + c0);
    }
    for (uint t = 0u; t < n_tok; t++) {
        const float s = simd_sum(acc[t]);
        if (lane == 0u) T[(ulong)t * K + k] = s;
    }
}

// BF16 amp y[t][d] = v41_bf16r(y[t][d] + dot(T[t], A16[d])): grid (ceil(D/8), 1, 1), TG 256.
kernel void kernel_q4_amp_bf16_y(constant v41_n_args &a [[buffer(0)]], device float *y [[buffer(1)]],
                                 device const float *T [[buffer(2)]], device const ushort *A16 [[buffer(3)]],
                                 uint tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                                 uint sgitg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float sT[8][256];
    const uint n_tok = a.n0, D = a.n1, K = a.n2, d = tg * 8u + sgitg;
    const bool use_sh = (K <= 256u);
    if (use_sh) {
        for (uint t = 0u; t < n_tok; t++) if (tid < K) sT[t][tid] = T[(ulong)t * K + tid];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (d >= D) return;
    float acc[8];
    for (uint t = 0u; t < 8u; t++) acc[t] = 0.0f;
    device const ushort *arow = A16 + (ulong)d * K;
    if ((K & 7u) == 0u) {
        for (uint k0 = lane * 8u; k0 < K; k0 += 256u) {
            const uint4 av = *(device const uint4 *)(arow + k0);
            for (uint t = 0u; t < n_tok; t++) {
                acc[t] += use_sh ? q4_dot8_bf16_tg(av, &sT[t][k0]) : q4_dot8_bf16_dev(av, T + (ulong)t * K + k0);
            }
        }
    } else {
        for (uint k = lane; k < K; k += 32u) {
            const float aw = v41_bf16_to_f32(arow[k]);
            for (uint t = 0u; t < n_tok; t++) acc[t] += (use_sh ? sT[t][k] : T[(ulong)t * K + k]) * aw;
        }
    }
    for (uint t = 0u; t < n_tok; t++) {
        const float s = simd_sum(acc[t]);
        if (lane == 0u) {
            const ulong o = (ulong)t * D + d;
            y[o] = v41_bf16r(y[o] + s);
        }
    }
}

// Fused HC down(wdown->bf16->div n_hc->SiLU) + inj(winj f32) for n_tok <= 8: grid (lowrank + (has_inj?n_hc:0), 1, 1), TG 256.
kernel void kernel_q4_hc_down_inj(constant q4_k_args &a [[buffer(0)]], device float *hc_mid [[buffer(1)]],
                                  device float *hc_inj [[buffer(2)]], device const uchar *wd_b [[buffer(3)]],
                                  device const uchar *wi_b [[buffer(4)]], device const float *hn [[buffer(5)]],
                                  uint r [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                                  uint sgitg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float ws[8][8];
    const uint in_dim = a.u0, lowrank = a.u1, n_hc = a.u2, n_tok = a.u3, has_inj = a.u4;
    const bool is_inj = (r >= lowrank);
    float acc[8];
    for (uint t = 0u; t < 8u; t++) acc[t] = 0.0f;
    if (!is_inj) {
        device const ushort *wr = (device const ushort *)(wd_b + a.off0) + (ulong)r * in_dim;
        const bool al16 = ((a.off0 & 15ul) == 0ul);
        for (uint c = tid * 8u; c < in_dim; c += 256u * 8u) {
            uint4 wv;
            if (al16) wv = *(device const uint4 *)(wr + c);
            else {
                const ushort4 p0 = *(device const ushort4 *)(wr + c), p1 = *(device const ushort4 *)(wr + c + 4u);
                wv = uint4((uint)p0.x | ((uint)p0.y << 16), (uint)p0.z | ((uint)p0.w << 16),
                           (uint)p1.x | ((uint)p1.y << 16), (uint)p1.z | ((uint)p1.w << 16));
            }
            for (uint t = 0u; t < n_tok; t++) acc[t] += q4_dot8_bf16_dev(wv, hn + (ulong)t * in_dim + c);
        }
    } else if (has_inj) {
        const uint j = r - lowrank;
        device const float *wr = (device const float *)(wi_b + a.off1) + (ulong)j * in_dim;
        for (uint c = tid * 4u; c < in_dim; c += 256u * 4u) {
            const float4 wv = *(device const float4 *)(wr + c);
            for (uint t = 0u; t < n_tok; t++) acc[t] += dot(wv, *(device const float4 *)(hn + (ulong)t * in_dim + c));
        }
    }
    for (uint t = 0u; t < n_tok; t++) {
        const float rs = simd_sum(acc[t]);
        if (lane == 0u) ws[t][sgitg] = rs;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgitg == 0u) {
        for (uint t = 0u; t < n_tok; t++) {
            const float tot = simd_sum((lane < 8u) ? ws[t][lane] : 0.0f);
            if (lane == 0u) {
                if (!is_inj) {
                    const float sx = v41_bf16r(v41_bf16r(tot) / float(n_hc));
                    hc_mid[(ulong)t * lowrank + r] = v41_bf16r(sx / (1.0f + exp(-sx)));
                } else if (has_inj) {
                    hc_inj[(ulong)t * n_hc + (r - lowrank)] = tot;
                }
            }
        }
    }
}

// Fused HC up GEMV + sigmoid mix for n_tok <= 8, lowrank=256: grid (ceil(embd/8), 1, 1), TG 256.
kernel void kernel_q4_hc_up_mix(constant q4_k_args &a [[buffer(0)]], device float *x_out [[buffer(1)]],
                                device const uchar *wu_b [[buffer(2)]], device const float *hc_mid [[buffer(3)]],
                                device const float *hn [[buffer(4)]], uint tg [[threadgroup_position_in_grid]],
                                uint tid [[thread_index_in_threadgroup]], uint sgitg [[simdgroup_index_in_threadgroup]],
                                uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float smid[8][256];
    const uint embd = a.u0, n_tok = a.u1, d = tg * 8u + sgitg;
    for (uint t = 0u; t < n_tok; t++) smid[t][tid] = hc_mid[(ulong)t * 256u + tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (d >= embd) return;
    float acc[8];
    for (uint t = 0u; t < 8u; t++) acc[t] = 0.0f;
    device const ushort *wup = (device const ushort *)(wu_b + a.off0);
    const bool al16 = ((a.off0 & 15ul) == 0ul);
    for (uint c = 0u; c < 4u; c++) {
        device const ushort *wr = wup + (ulong)(c * embd + d) * 256u + lane * 8u;
        uint4 wv;
        if (al16) wv = *(device const uint4 *)wr;
        else {
            const ushort4 p0 = *(device const ushort4 *)wr, p1 = *(device const ushort4 *)(wr + 4u);
            wv = uint4((uint)p0.x | ((uint)p0.y << 16), (uint)p0.z | ((uint)p0.w << 16),
                       (uint)p1.x | ((uint)p1.y << 16), (uint)p1.z | ((uint)p1.w << 16));
        }
        for (uint t = 0u; t < n_tok; t++) {
            const float dot = simd_sum(q4_dot8_bf16_tg(wv, &smid[t][lane * 8u]));
            if (lane == 0u) {
                const float u = v41_bf16r(dot);
                const float m = v41_bf16r(1.0f / (1.0f + exp(-u)));
                acc[t] += v41_bf16r(m * hn[((ulong)t * 4u + c) * embd + d]);
            }
        }
    }
    if (lane == 0u) {
        for (uint t = 0u; t < n_tok; t++) x_out[(ulong)t * embd + d] = v41_bf16r(acc[t] * 0.25f);
    }
}
