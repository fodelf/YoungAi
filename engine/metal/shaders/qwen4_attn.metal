// qwen4_attn.metal — Qwen4-35B-A3B QSA Attention & Indexer Metal compute kernels.
// Compiled immediately after qwen4.metal (shares struct q4_qsa_args and v41 helpers).

inline int q4_mrope_pos(uint kv_pos, uint pair, device const int *mrope_pos,
                        uint has_mrope, uint mrope_len, int rope_delta) {
    if (has_mrope && kv_pos < mrope_len) {
        const uint axis = (pair < 32u) ? (pair % 3u) : 0u;
        return mrope_pos[(ulong)kv_pos * 3u + axis];
    }
    return int(kv_pos) + rope_delta;
}

inline float q4_mrope_rot(threadgroup const float *sx, uint d, uint n_rot, uint kv_pos, float theta,
                          device const int *mrope_pos, uint has_mrope, uint mrope_len, int rope_delta) {
    const uint half_rot = n_rot >> 1;
    float r = sx[d];
    if (d < half_rot) {
        const int p = q4_mrope_pos(kv_pos, d, mrope_pos, has_mrope, mrope_len, rope_delta);
        const float ang = float(p) * pow(theta, -2.0f * float(d) / float(n_rot));
        const float c = v41_bf16r(cos(ang)), s = v41_bf16r(sin(ang));
        r = v41_bf16r(v41_bf16r(sx[d] * c) - v41_bf16r(sx[d + half_rot] * s));
    } else if (d < n_rot) {
        const uint pair = d - half_rot;
        const int p = q4_mrope_pos(kv_pos, pair, mrope_pos, has_mrope, mrope_len, rope_delta);
        const float ang = float(p) * pow(theta, -2.0f * float(pair) / float(n_rot));
        const float c = v41_bf16r(cos(ang)), s = v41_bf16r(sin(ang));
        r = v41_bf16r(v41_bf16r(sx[d] * c) + v41_bf16r(sx[pair] * s));
    }
    return r;
}

// 6. QSA QKV prep (grid (n_tok, n_head + n_kv), TG hd <= 256).
kernel void kernel_q4_qkv_prep(constant q4_qsa_args &a [[buffer(0)]], device float *q_out [[buffer(1)]],
                               device float *g_out [[buffer(2)]], device ushort *kc [[buffer(3)]],
                               device ushort *vc [[buffer(4)]], device const float *qg_in [[buffer(5)]],
                               device const float *k_in [[buffer(6)]], device const float *v_in [[buffer(7)]],
                               device const int *pos_dev [[buffer(8)]], device const uchar *qn_b [[buffer(9)]],
                               device const uchar *kn_b [[buffer(10)]], device const int *mrope_pos [[buffer(11)]],
                               uint2 tg [[threadgroup_position_in_grid]],
                               uint tid [[thread_index_in_threadgroup]], uint sgitg [[simdgroup_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float ws[8], sx[256];
    const uint t = tg.x, h = tg.y, hd = a.head_dim;
    const uint pos = a.has_pos_dev ? (uint)pos_dev[t] : (a.pos0 + t);
    const uint is_q = h < a.n_head, kvh = is_q ? 0u : (h - a.n_head);
    device const float *in_r = is_q ? (qg_in + ((ulong)t * a.n_head + h) * (2u * hd)) : (k_in + ((ulong)t * a.n_kv + kvh) * hd);
    device const float *nw = (device const float *)(is_q ? (qn_b + a.qn_off) : (kn_b + a.kn_off));
    const float x = in_r[tid];
    const float rs = simd_sum(x * x);
    if (lane == 0u) ws[sgitg] = rs;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgitg == 0u) {
        const uint nw0 = hd >> 5;
        const float tot = simd_sum((lane < nw0) ? ws[lane] : 0.0f);
        if (lane == 0u) ws[0] = rsqrt(tot / float(hd) + a.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    sx[tid] = v41_bf16r((x * ws[0]) * nw[tid]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float r = q4_mrope_rot(sx, tid, a.n_rot, pos, a.rope_theta, mrope_pos, a.has_mrope, a.mrope_len, a.rope_delta);
    if (is_q) {
        const ulong qo = ((ulong)t * a.n_head + h) * hd + tid;
        q_out[qo] = r;
        g_out[qo] = v41_bf16r(in_r[hd + tid]);
    } else {
        const ulong co = ((ulong)pos * a.n_kv + kvh) * hd + tid;
        kc[co] = v41_f32_to_bf16(r);
        vc[co] = v41_f32_to_bf16(v_in[((ulong)t * a.n_kv + kvh) * hd + tid]);
    }
}

// 7. Indexer prep (Q, K batch/step/save/restore) & top-k selection.
kernel void kernel_q4_idx_q_prep(constant q4_qsa_args &a [[buffer(0)]], device float *iq [[buffer(1)]],
                                 device const float *iq_in [[buffer(2)]], device const int *pos_dev [[buffer(3)]],
                                 device const uchar *iqn_b [[buffer(4)]], device const int *mrope_pos [[buffer(5)]],
                                 uint2 tg [[threadgroup_position_in_grid]],
                                 uint d [[thread_index_in_threadgroup]], uint sgitg [[simdgroup_index_in_threadgroup]],
                                 uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float ws[4], sx[128];
    const uint t = tg.x, h = tg.y, dim = a.idx_dim;
    const uint pos = a.has_pos_dev ? (uint)pos_dev[t] : (a.pos0 + t);
    const ulong off = ((ulong)t * a.idx_heads + h) * dim + d;
    const float xv = iq_in[off];
    const float rs = simd_sum(xv * xv);
    if (lane == 0u) ws[sgitg] = rs;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgitg == 0u) {
        const float tot = simd_sum((lane < (dim >> 5)) ? ws[lane] : 0.0f);
        if (lane == 0u) ws[0] = rsqrt(tot / float(dim) + a.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    sx[d] = v41_bf16r((xv * ws[0]) * ((device const float *)(iqn_b + a.qn_off))[d]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    iq[off] = q4_mrope_rot(sx, d, a.n_rot, pos, a.rope_theta, mrope_pos, a.has_mrope, a.mrope_len, a.rope_delta);
}

inline ushort q4_idx_norm_rope(float acc, uint g, uint d, uint dim, uint ratio, uint n_rot, float theta,
                               float eps, device const float *ikn, threadgroup float *ws, threadgroup float *sx,
                               uint sgitg, uint lane, device const int *mrope_pos, uint has_mrope, uint mrope_len,
                               int rope_delta) {
    const uint gpos = g * ratio;
    const float mean = v41_bf16r(acc / float(ratio));
    const float rs = simd_sum(mean * mean);
    if (lane == 0u) ws[sgitg] = rs;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgitg == 0u) {
        const float tot = simd_sum((lane < (dim >> 5)) ? ws[lane] : 0.0f);
        if (lane == 0u) ws[0] = rsqrt(tot / float(dim) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    sx[d] = v41_bf16r((mean * ws[0]) * ikn[d]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float rk = q4_mrope_rot(sx, d, n_rot, gpos, theta, mrope_pos, has_mrope, mrope_len, rope_delta);
    return v41_f32_to_bf16(rk);
}

kernel void kernel_q4_idx_k_group(constant q4_qsa_args &a [[buffer(0)]], device ushort *ikc [[buffer(1)]],
                                  device const float *ik_in [[buffer(2)]], device const float *ik_rem [[buffer(3)]],
                                  device const uchar *ikn_b [[buffer(4)]], device const int *mrope_pos [[buffer(5)]],
                                  uint tg [[threadgroup_position_in_grid]],
                                  uint d [[thread_index_in_threadgroup]], uint sgitg [[simdgroup_index_in_threadgroup]],
                                  uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float ws[4], sx[128];
    const uint g = a.g_first + tg, gpos = g * a.ratio, dim = a.idx_dim;
    float acc = 0.0f;
    for (uint u = 0u; u < a.ratio; u++) {
        const uint p = gpos + u;
        acc += (p >= a.pos0) ? v41_bf16r(ik_in[(ulong)(p - a.pos0) * dim + d]) : ik_rem[(ulong)u * dim + d];
    }
    device const float *ikn = (device const float *)(ikn_b + a.kn_off);
    ikc[(ulong)g * dim + d] = q4_idx_norm_rope(acc, g, d, dim, a.ratio, a.n_rot, a.rope_theta, a.eps, ikn, ws, sx,
                                               sgitg, lane, mrope_pos, a.has_mrope, a.mrope_len, a.rope_delta);
}

kernel void kernel_q4_idx_k_save_rem(constant q4_qsa_args &a [[buffer(0)]], device float *ik_rem [[buffer(1)]],
                                     device const float *ik_in [[buffer(2)]], uint u [[threadgroup_position_in_grid]],
                                     uint d [[thread_index_in_threadgroup]]) {
    const uint p = a.tail_start + u;
    if (p < a.pos1 && p >= a.pos0) ik_rem[(ulong)u * a.idx_dim + d] = v41_bf16r(ik_in[(ulong)(p - a.pos0) * a.idx_dim + d]);
}

kernel void kernel_q4_idx_k_step_n(constant q4_qsa_args &a [[buffer(0)]], device ushort *ikc [[buffer(1)]],
                                   device float *ik_rem [[buffer(2)]], device float *ik_rem_save [[buffer(3)]],
                                   device const float *ik_in [[buffer(4)]], device const int *pos_dev [[buffer(5)]],
                                   device const uchar *ikn_b [[buffer(6)]], device const int *mrope_pos [[buffer(7)]],
                                   uint d [[thread_index_in_threadgroup]],
                                   uint sgitg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float ws[4], sx[128];
    const uint dim = a.idx_dim, ratio = a.ratio;
    device const float *ikn = (device const float *)(ikn_b + a.kn_off);
    if (a.has_save) {
        for (uint u = 0u; u < ratio; u++) ik_rem_save[(ulong)u * dim + d] = ik_rem[(ulong)u * dim + d];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint t = 0u; t < a.n_tok; t++) {
        const uint pos = a.has_pos_dev ? (uint)pos_dev[t] : (a.pos0 + t), rem_slot = pos % ratio;
        const float vin = v41_bf16r(ik_in[(ulong)t * dim + d]);
        if (a.has_save) ik_rem_save[(ulong)(ratio + t) * dim + d] = vin;
        ik_rem[(ulong)rem_slot * dim + d] = vin;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (rem_slot == ratio - 1u) {
            float acc = 0.0f;
            for (uint u = 0u; u < ratio; u++) acc += ik_rem[(ulong)u * dim + d];
            ikc[(ulong)(pos / ratio) * dim + d] =
                q4_idx_norm_rope(acc, pos / ratio, d, dim, ratio, a.n_rot, a.rope_theta, a.eps, ikn, ws, sx,
                                 sgitg, lane, mrope_pos, a.has_mrope, a.mrope_len, a.rope_delta);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

kernel void kernel_q4_idx_k_restore(constant q4_qsa_args &a [[buffer(0)]], device float *ik_rem [[buffer(1)]],
                                    device const float *ik_rem_save [[buffer(2)]], uint u [[threadgroup_position_in_grid]],
                                    uint d [[thread_index_in_threadgroup]]) {
    const uint end_pos = a.pos0 + a.accept, cur_rem = end_pos % a.ratio;
    if (u >= cur_rem) return;
    const uint p = end_pos - cur_rem + u;
    ik_rem[(ulong)u * a.idx_dim + d] = (p < a.pos0)
        ? ik_rem_save[(ulong)(p % a.ratio) * a.idx_dim + d]
        : ik_rem_save[(ulong)(a.ratio + (p - a.pos0)) * a.idx_dim + d];
}

kernel void kernel_q4_idx_select(constant q4_qsa_args &a [[buffer(0)]], device int *topk [[buffer(1)]],
                                 device float *scores [[buffer(2)]], device const float *iq [[buffer(3)]],
                                 device const ushort *ikc [[buffer(4)]], device const int *pos_dev [[buffer(5)]],
                                 uint t [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                                 uint sgitg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup uint sw[8], sbits;
    const uint pos = a.has_pos_dev ? (uint)pos_dev[t] : (a.pos0 + t);
    const uint ng_comp = (pos + 1u) / a.ratio;
    if (ng_comp <= a.ng_budget) return;
    device float *sc = scores + (ulong)t * a.ng_max;
    device const float *qr = iq + (ulong)t * a.idx_heads * a.idx_dim;
    const float inv_s = rsqrt(float(a.idx_dim));
    for (uint g = tid; g < ng_comp; g += 256u) {
        device const ushort *kr = ikc + (ulong)g * a.idx_dim;
        float tot = 0.0f;
        for (uint h = 0u; h < a.idx_heads; h++) {
            float dot = 0.0f;
            device const float *qh = qr + (ulong)h * a.idx_dim;
            for (uint d = 0u; d < a.idx_dim; d++) dot += qh[d] * v41_bf16_to_f32(kr[d]);
            tot += max(0.0f, dot * inv_s);
        }
        sc[g] = tot;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint thresh = 0u;
    for (int bit = 30; bit >= 0; bit--) {
        const uint cand = thresh | (1u << bit);
        uint cnt = 0u;
        for (uint g = tid; g < ng_comp; g += 256u) if (as_type<uint>(sc[g]) >= cand) cnt++;
        cnt = simd_sum(cnt);
        if (lane == 0u) sw[sgitg] = cnt;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sgitg == 0u && lane == 0u) {
            uint tot = 0u; for (uint w = 0u; w < 8u; w++) tot += sw[w];
            sbits = (tot >= a.ng_budget) ? cand : thresh;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        thresh = sbits;
    }
    if (tid == 0u) {
        device int *dst = topk + (ulong)t * a.ng_budget;
        uint out_n = 0u;
        for (uint g = 0u; g < ng_comp && out_n < a.ng_budget; g++) if (as_type<uint>(sc[g]) > thresh) dst[out_n++] = (int)g;
        for (uint g = 0u; g < ng_comp && out_n < a.ng_budget; g++) if (as_type<uint>(sc[g]) == thresh) dst[out_n++] = (int)g;
    }
}

// Fast multi-threadgroup indexer scoring (idx_dim=128, idx_heads<=8, 1 simdgroup per group g).
kernel void kernel_q4_idx_score_fast(constant q4_qsa_args &a [[buffer(0)]], device float *scores [[buffer(1)]],
                                     device const float *iq [[buffer(2)]], device const ushort *ikc [[buffer(3)]],
                                     device const int *pos_dev [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
                                     uint tid [[thread_index_in_threadgroup]], uint sgitg [[simdgroup_index_in_threadgroup]],
                                     uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float4 sq[8][32];
    const uint t = tg.y, pos = a.has_pos_dev ? (uint)pos_dev[t] : (a.pos0 + t);
    const uint ng_comp = (pos + 1u) / a.ratio;
    if (ng_comp <= a.ng_budget) return;
    device const float *iq_t = iq + (ulong)t * a.idx_heads * 128u;
    for (uint i = tid; i < a.idx_heads * 32u; i += 256u) {
        device const float *p = iq_t + i * 4u;
        sq[i >> 5][i & 31u] = float4(p[0], p[1], p[2], p[3]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint g = tg.x * 8u + sgitg;
    if (g >= ng_comp) return;
    device const ushort *kp = ikc + (ulong)g * 128u + lane * 4u;
    const float4 kf = float4(v41_bf16_to_f32(kp[0]), v41_bf16_to_f32(kp[1]), v41_bf16_to_f32(kp[2]), v41_bf16_to_f32(kp[3]));
    const float inv_s = rsqrt(128.0f);
    float tot = 0.0f;
    for (uint h = 0u; h < a.idx_heads; h++) {
        const float4 qv = sq[h][lane];
        const float dot = simd_sum(qv.x * kf.x + qv.y * kf.y + qv.z * kf.z + qv.w * kf.w);
        tot += max(0.0f, dot * inv_s);
    }
    if (lane == 0u) scores[(ulong)t * a.ng_max + g] = tot;
}

// Fast 4-pass 8-bit histogram radix threshold + parallel simd prefix compaction top-k selector.
kernel void kernel_q4_idx_topk_fast(constant q4_qsa_args &a [[buffer(0)]], device int *topk [[buffer(1)]],
                                    device const float *scores [[buffer(2)]], device const int *pos_dev [[buffer(3)]],
                                    uint t [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                                    uint sgitg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup atomic_uint hist[256];
    threadgroup uint sw[8], sbits, srem;
    const uint pos = a.has_pos_dev ? (uint)pos_dev[t] : (a.pos0 + t);
    const uint ng_comp = (pos + 1u) / a.ratio;
    if (ng_comp <= a.ng_budget || a.ng_budget == 0u) return;
    device const float *sc = scores + (ulong)t * a.ng_max;
    uint prefix = 0u, rem = a.ng_budget;
    for (int shift = 24; shift >= 0; shift -= 8) {
        const uint mask = (shift == 24) ? 0u : (~0u << (shift + 8));
        atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint g = tid; g < ng_comp; g += 256u) {
            const uint u = as_type<uint>(sc[g]);
            if ((u & mask) == prefix) atomic_fetch_add_explicit(&hist[(u >> shift) & 0xFFu], 1u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint r = 255u - tid, h = atomic_load_explicit(&hist[r], memory_order_relaxed);
        const uint wi = simd_prefix_inclusive_sum(h);
        if (lane == 31u) sw[sgitg] = wi;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sgitg == 0u) {
            const uint v = (lane < 8u) ? sw[lane] : 0u;
            const uint ex = simd_prefix_exclusive_sum(v);
            if (lane < 8u) sw[lane] = ex;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint cum = sw[sgitg] + wi, prev = cum - h;
        if (prev < rem && cum >= rem) { sbits = r; srem = rem - prev; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        prefix |= (sbits << shift);
        rem = srem;
    }
    const uint thresh = prefix;
    device int *dst = topk + (ulong)t * a.ng_budget;
    uint out_n = 0u;
    for (uint pass = 0u; pass < 2u && out_n < a.ng_budget; pass++) {
        for (uint base = 0u; base < ng_comp && out_n < a.ng_budget; base += 256u) {
            const uint g = base + tid;
            const uint u = (g < ng_comp) ? as_type<uint>(sc[g]) : 0u;
            const uint take = ((g < ng_comp) && (pass == 0u ? (u > thresh) : (u == thresh))) ? 1u : 0u;
            const uint w_off = simd_prefix_exclusive_sum(take), w_cnt = simd_sum(take);
            if (lane == 0u) sw[sgitg] = w_cnt;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sgitg == 0u) {
                const uint v = (lane < 8u) ? sw[lane] : 0u;
                const uint ex = simd_prefix_exclusive_sum(v);
                if (lane < 8u) sw[lane] = ex;
                if (lane == 7u) sbits = ex + v;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint p = out_n + sw[sgitg] + w_off;
            if (take && p < a.ng_budget) dst[p] = (int)g;
            out_n += sbits;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// 8. QSA Attention: split-K GQA decode (1<=n<=10), shared-KV GQA prefill (n>10), and general fallback.
kernel void kernel_q4_qsa_dec_split_n(constant q4_qsa_args &a [[buffer(0)]], device float *pacc [[buffer(1)]],
                                      device float *pmax [[buffer(2)]], device float *psum [[buffer(3)]],
                                      device const float *q [[buffer(4)]], device const ushort *kc [[buffer(5)]],
                                      device const ushort *vc [[buffer(6)]], device const int *topk [[buffer(7)]],
                                      device const int *pos_dev [[buffer(8)]], uint3 tg [[threadgroup_position_in_grid]],
                                      uint warp [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup ushort ks[8][256], vs[8][256];
    threadgroup int g_kp[8];
    const uint seg = tg.x, kvh = tg.y, tok = tg.z, h = kvh * 8u + warp;
    const uint pos = a.has_pos_dev ? (uint)pos_dev[tok] : (a.pos0 + tok);
    const uint ng_comp = (pos + 1u) / a.ratio, tail_s = ng_comp * a.ratio;
    const bool sparse = ng_comp > a.ng_budget;
    const uint nkeys = sparse ? (a.ng_budget * a.ratio + (pos + 1u - tail_s)) : (pos + 1u);
    const uint k0 = seg * 64u, k1 = (k0 + 64u < nkeys) ? (k0 + 64u) : nkeys;
    const ulong slot = ((ulong)tok * a.n_head + h) * a.n_seg + seg;
    if (k0 >= k1) {
        if (lane == 0u) { pmax[slot] = -1.0e30f; psum[slot] = 0.0f; }
        return;
    }
    float qv[8], acc[8];
    device const float *qp = q + ((ulong)tok * a.n_head + h) * 256u + lane * 8u;
    for (uint u = 0u; u < 8u; u++) { qv[u] = qp[u]; acc[u] = 0.0f; }
    float m = -1.0e30f, l = 0.0f;
    device const int *topk_t = topk + (ulong)tok * a.ng_budget;
    for (uint base = k0; base < k1; base += 8u) {
        const uint nt = (k1 - base < 8u) ? (k1 - base) : 8u;
        if (warp < nt) {
            uint kp = base + warp; bool okk = true;
            if (sparse) {
                if (kp < a.ng_budget * a.ratio) { const int g = topk_t[kp / a.ratio]; okk = (g >= 0); kp = okk ? ((uint)g * a.ratio + (kp % a.ratio)) : 0u; }
                else kp = tail_s + (kp - a.ng_budget * a.ratio);
            }
            if (lane == 0u) g_kp[warp] = okk ? (int)kp : -1;
            const ulong ko = ((ulong)kp * a.n_kv + kvh) * 256u + lane * 8u;
            threadgroup ushort *kd = &ks[warp][lane * 8u], *vd = &vs[warp][lane * 8u];
            if (okk) {
                for (uint u = 0u; u < 8u; u++) { kd[u] = kc[ko + u]; vd[u] = vc[ko + u]; }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint t = 0u; t < nt; t++) {
            if (g_kp[t] < 0) continue;
            float dot = 0.0f;
            for (uint u = 0u; u < 8u; u++) dot += qv[u] * v41_bf16_to_f32(ks[t][lane * 8u + u]);
            const float s = simd_sum(dot) * 0.0625f;
            const float mn = max(m, s);
            const float al = (m <= -1.0e29f) ? 0.0f : exp(m - mn);
            const float w  = (mn <= -1.0e29f) ? 0.0f : exp(s - mn);
            m = mn; l = l * al + w;
            for (uint u = 0u; u < 8u; u++) acc[u] = acc[u] * al + w * v41_bf16_to_f32(vs[t][lane * 8u + u]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    device float *da = pacc + slot * 256u + lane * 8u;
    for (uint u = 0u; u < 8u; u++) da[u] = acc[u];
    if (lane == 0u) { pmax[slot] = m; psum[slot] = l; }
}

kernel void kernel_q4_qsa_dec_merge_n(constant q4_qsa_args &a [[buffer(0)]], device float *out [[buffer(1)]],
                                      device const float *pacc [[buffer(2)]], device const float *pmax [[buffer(3)]],
                                      device const float *psum [[buffer(4)]], device const float *gate [[buffer(5)]],
                                      uint2 tg [[threadgroup_position_in_grid]], uint d [[thread_index_in_threadgroup]]) {
    const uint h = tg.x, tok = tg.y;
    const ulong base = ((ulong)tok * a.n_head + h) * a.n_seg;
    float m = -1.0e30f, l = 0.0f, acc = 0.0f;
    for (uint s = 0u; s < a.n_seg; s++) {
        const float ms = pmax[base + s], ls = psum[base + s];
        if (ls <= 0.0f) continue;
        const float mn = max(m, ms);
        const float alg = (l == 0.0f) ? 0.0f : exp(m - mn);
        const float als = exp(ms - mn);
        acc = acc * alg + pacc[(base + s) * 256u + d] * als;
        l = l * alg + ls * als;
        m = mn;
    }
    const ulong oo = ((ulong)tok * a.n_head + h) * 256u + d;
    const float gv = v41_bf16r(1.0f / (1.0f + exp(-gate[oo])));
    out[oo] = v41_bf16r(v41_bf16r(l > 0.0f ? acc / l : 0.0f) * gv);
}

kernel void kernel_q4_qsa_prefill_gqa(constant q4_qsa_args &a [[buffer(0)]], device float *out [[buffer(1)]],
                                      device const float *q [[buffer(2)]], device const ushort *kc [[buffer(3)]],
                                      device const ushort *vc [[buffer(4)]], device const float *gate [[buffer(5)]],
                                      device const int *topk [[buffer(6)]], uint2 tg [[threadgroup_position_in_grid]],
                                      uint warp [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup ushort ks[8][256], vs[8][256];
    threadgroup int g_kp[8];
    const uint t = tg.x, kvh = tg.y, h = kvh * 8u + warp, pos = a.pos0 + t;
    const uint ng_comp = (pos + 1u) / a.ratio, tail_s = ng_comp * a.ratio;
    const bool sparse = ng_comp > a.ng_budget;
    const uint nkeys = sparse ? (a.ng_budget * a.ratio + (pos + 1u - tail_s)) : (pos + 1u);
    float qv[8], acc[8];
    device const float *qp = q + ((ulong)t * a.n_head + h) * 256u + lane * 8u;
    for (uint u = 0u; u < 8u; u++) { qv[u] = qp[u]; acc[u] = 0.0f; }
    float m = -1.0e30f, l = 0.0f;
    device const int *gt = topk + (ulong)t * a.ng_budget;
    for (uint base = 0u; base < nkeys; base += 8u) {
        const uint nt = (nkeys - base < 8u) ? (nkeys - base) : 8u;
        if (warp < nt) {
            uint kp = base + warp; bool okk = true;
            if (sparse) {
                if (kp < a.ng_budget * a.ratio) { const int g = gt[kp / a.ratio]; okk = (g >= 0); kp = okk ? ((uint)g * a.ratio + (kp % a.ratio)) : 0u; }
                else kp = tail_s + (kp - a.ng_budget * a.ratio);
            }
            if (lane == 0u) g_kp[warp] = okk ? (int)kp : -1;
            const ulong ko = ((ulong)kp * a.n_kv + kvh) * 256u + lane * 8u;
            threadgroup ushort *kd = &ks[warp][lane * 8u], *vd = &vs[warp][lane * 8u];
            if (okk) for (uint u = 0u; u < 8u; u++) { kd[u] = kc[ko + u]; vd[u] = vc[ko + u]; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint k = 0u; k < nt; k++) {
            if (g_kp[k] < 0) continue;
            float dot = 0.0f;
            for (uint u = 0u; u < 8u; u++) dot += qv[u] * v41_bf16_to_f32(ks[k][lane * 8u + u]);
            const float s = simd_sum(dot) * 0.0625f;
            const float mn = max(m, s);
            const float al = (m <= -1.0e29f) ? 0.0f : exp(m - mn);
            const float w  = (mn <= -1.0e29f) ? 0.0f : exp(s - mn);
            m = mn; l = l * al + w;
            for (uint u = 0u; u < 8u; u++) acc[u] = acc[u] * al + w * v41_bf16_to_f32(vs[k][lane * 8u + u]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const float invl = (l > 0.0f) ? (1.0f / l) : 0.0f;
    for (uint u = 0u; u < 8u; u++) {
        const ulong oo = ((ulong)t * a.n_head + h) * 256u + lane * 8u + u;
        const float gv = v41_bf16r(1.0f / (1.0f + exp(-gate[oo])));
        out[oo] = v41_bf16r(v41_bf16r(acc[u] * invl) * gv);
    }
}

kernel void kernel_q4_qsa_attn_gen(constant q4_qsa_args &a [[buffer(0)]], device float *out [[buffer(1)]],
                                   device const float *q [[buffer(2)]], device const ushort *kc [[buffer(3)]],
                                   device const ushort *vc [[buffer(4)]], device const float *gate [[buffer(5)]],
                                   device const int *topk [[buffer(6)]], device const int *pos_dev [[buffer(7)]],
                                   uint2 tg [[threadgroup_position_in_grid]], uint d [[thread_index_in_threadgroup]],
                                   uint sgitg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float ws[8];
    const uint h = tg.x, t = tg.y, hd = a.head_dim, pos = a.has_pos_dev ? (uint)pos_dev[t] : (a.pos0 + t);
    const uint kvh = h / (a.n_head / a.n_kv), ng_comp = (pos + 1u) / a.ratio, tail_s = ng_comp * a.ratio;
    const bool sparse = ng_comp > a.ng_budget;
    const uint nkeys = sparse ? (a.ng_budget * a.ratio + (pos + 1u - tail_s)) : (pos + 1u);
    const float qv = q[((ulong)t * a.n_head + h) * hd + d], scale = rsqrt(float(hd));
    float m = -1.0e30f, l = 0.0f, acc = 0.0f;
    device const int *gt = topk + (ulong)t * a.ng_budget;
    for (uint kk = 0u; kk < nkeys; kk++) {
        uint kp = kk; bool okk = true;
        if (sparse) {
            if (kk < a.ng_budget * a.ratio) { const int g = gt[kk / a.ratio]; okk = (g >= 0); kp = okk ? ((uint)g * a.ratio + (kk % a.ratio)) : 0u; }
            else kp = tail_s + (kk - a.ng_budget * a.ratio);
        }
        const ulong ko = ((ulong)kp * a.n_kv + kvh) * hd + d;
        const float pr = okk ? (qv * v41_bf16_to_f32(kc[ko])) : 0.0f;
        const float rs = simd_sum(pr);
        if (lane == 0u) ws[sgitg] = rs;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sgitg == 0u) {
            const float tot = simd_sum((lane < (hd >> 5)) ? ws[lane] : 0.0f);
            if (lane == 0u) ws[0] = tot;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (!okk) continue;
        const float s = ws[0] * scale, mn = max(m, s);
        const float al = (m <= -1.0e29f) ? 0.0f : exp(m - mn), w = exp(s - mn);
        m = mn; l = l * al + w;
        acc = acc * al + w * v41_bf16_to_f32(vc[ko]);
    }
    const ulong oo = ((ulong)t * a.n_head + h) * hd + d;
    const float gv = v41_bf16r(1.0f / (1.0f + exp(-gate[oo])));
    out[oo] = v41_bf16r(v41_bf16r(l > 0.0f ? acc / l : 0.0f) * gv);
}
