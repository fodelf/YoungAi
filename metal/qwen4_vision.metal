// qwen4_vision.metal — Shared vision primitives + Qwen4 ViT LayerNorm / bilinear pos_embed / axial 2D RoPE.
// Compiled immediately after qwen4_attn.metal (uses v41_common.metal BF16 rounding & types).

struct q4_vis_args { ulong n_elem; uint u0, u1, u2, u3, u4, u5; float f0, f1; };

kernel void kernel_vis_bias_add_dev(constant q4_vis_args &a [[buffer(0)]], device float *x [[buffer(1)]],
                                    device const float *b [[buffer(2)]], uint gid [[thread_position_in_grid]]) {
    if ((ulong)gid >= a.n_elem) return;
    x[gid] = v41_bf16r(x[gid] + b[gid % a.u0]);
}

kernel void kernel_vis_gelu_exact(constant q4_vis_args &a [[buffer(0)]], device float *x [[buffer(1)]],
                                  uint gid [[thread_position_in_grid]]) {
    if ((ulong)gid >= a.n_elem) return;
    const float v = x[gid];
    const float z = abs(v) * 0.70710678118654752f;
    float e = 1.0f;
    if (z < 6.0f) {
        const float t = 1.0f / (1.0f + 0.3275911f * z);
        const float p = ((((1.061405429f * t - 1.453152027f) * t + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f) * t;
        e = 1.0f - p * exp(-z * z);
    }
    const float erfv = (v < 0.0f) ? -e : e;
    x[gid] = v41_bf16r(0.5f * v * (1.0f + erfv));
}

kernel void kernel_vis_row_select(constant q4_vis_args &a [[buffer(0)]], device float *x [[buffer(1)]],
                                  device const float *src [[buffer(2)]], device const int *rows [[buffer(3)]],
                                  uint gid [[thread_position_in_grid]]) {
    if ((ulong)gid >= a.n_elem) return;
    const int r = rows[gid / a.u0];
    if (r >= 0) x[gid] = src[(ulong)(uint)r * a.u0 + gid % a.u0];
}

kernel void kernel_vis_rows_zero(constant q4_vis_args &a [[buffer(0)]], device float *x [[buffer(1)]],
                                 device const int *rows [[buffer(2)]], uint gid [[thread_position_in_grid]]) {
    if ((ulong)gid >= a.n_elem) return;
    if (rows[gid / a.u0] >= 0) x[gid] = 0.0f;
}

// Row softmax over [n_rows, n_tok] F32 score chunks, rounded to BF16 grid for P*V SGEMM.
kernel void kernel_vis_softmax(constant q4_vis_args &a [[buffer(0)]], device float *S [[buffer(1)]],
                               uint r [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                               uint sgitg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float ws[8];
    const uint nk = a.u0;
    device float *row = S + (ulong)r * nk;
    float mx = -1.0e30f;
    for (uint k = tid; k < nk; k += 256u) mx = max(mx, row[k]);
    mx = simd_max(mx);
    if (lane == 0u) ws[sgitg] = mx;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgitg == 0u) {
        const float gm = simd_max((lane < 8u) ? ws[lane] : -1.0e30f);
        if (lane == 0u) ws[0] = gm;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float m = ws[0];
    float sm = 0.0f;
    for (uint k = tid; k < nk; k += 256u) { const float e = exp(row[k] - m); row[k] = e; sm += e; }
    sm = simd_sum(sm);
    if (lane == 0u) ws[sgitg] = sm;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgitg == 0u) {
        const float gt = simd_sum((lane < 8u) ? ws[lane] : 0.0f);
        if (lane == 0u) ws[0] = gt > 0.0f ? (1.0f / gt) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = ws[0];
    for (uint k = tid; k < nk; k += 256u) row[k] = v41_bf16r(row[k] * inv);
}

kernel void kernel_q4_vis_layer_norm_dev(constant q4_vis_args &a [[buffer(0)]], device float *out [[buffer(1)]],
                                         device const float *x [[buffer(2)]], device const float *w [[buffer(3)]],
                                         device const float *b [[buffer(4)]], uint t [[threadgroup_position_in_grid]],
                                         uint tid [[thread_index_in_threadgroup]], uint sgitg [[simdgroup_index_in_threadgroup]],
                                         uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float sm[8], sv[8];
    const uint dim = a.u0, has_b = a.u1;
    device const float *xr = x + (ulong)t * dim;
    device float *orow = out + (ulong)t * dim;
    float ls = 0.0f;
    for (uint d = tid; d < dim; d += 256u) ls += xr[d];
    ls = simd_sum(ls);
    if (lane == 0u) sm[sgitg] = ls;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgitg == 0u) {
        const float tot = simd_sum((lane < 8u) ? sm[lane] : 0.0f);
        if (lane == 0u) sm[0] = tot / float(dim);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float mu = sm[0];
    float lv = 0.0f;
    for (uint d = tid; d < dim; d += 256u) { const float dv = xr[d] - mu; lv += dv * dv; }
    lv = simd_sum(lv);
    if (lane == 0u) sv[sgitg] = lv;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgitg == 0u) {
        const float tot = simd_sum((lane < 8u) ? sv[lane] : 0.0f);
        if (lane == 0u) sv[0] = rsqrt(tot / float(dim) + a.f0);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = sv[0];
    for (uint d = tid; d < dim; d += 256u) {
        orow[d] = v41_bf16r((xr[d] - mu) * inv * w[d] + (has_b ? b[d] : 0.0f));
    }
}

kernel void kernel_q4_vis_gelu_tanh(constant q4_vis_args &a [[buffer(0)]], device float *x [[buffer(1)]],
                                    uint gid [[thread_position_in_grid]]) {
    if ((ulong)gid >= a.n_elem) return;
    const float v = x[gid];
    const float z = clamp(0.7978845608028654f * (v + 0.044715f * v * v * v), -15.0f, 15.0f);
    x[gid] = v41_bf16r(0.5f * v * (1.0f + tanh(z)));
}

kernel void kernel_q4_vis_pos_embed_add(constant q4_vis_args &a [[buffer(0)]], device float *x [[buffer(1)]],
                                        device const ushort *pos_tbl [[buffer(2)]], uint gid [[thread_position_in_grid]]) {
    if ((ulong)gid >= a.n_elem) return;
    const uint n_h = a.u0, n_w = a.u1, dim = a.u2, bg = a.u3, merge = a.u4;
    const uint d = gid % dim, t = gid / dim;
    const uint bw = n_w / merge, m2 = merge * merge;
    const uint row = (t / (m2 * bw)) * merge + (t / merge) % merge;
    const uint col = ((t / m2) % bw) * merge + (t % merge);
    const float srch = (n_h > 1u) ? (float(row) * float(bg - 1u) / float(n_h - 1u)) : 0.0f;
    const float srcw = (n_w > 1u) ? (float(col) * float(bg - 1u) / float(n_w - 1u)) : 0.0f;
    uint h0 = uint(floor(srch)), w0 = uint(floor(srcw));
    if (h0 >= bg) h0 = bg - 1u;
    if (w0 >= bg) w0 = bg - 1u;
    const uint h1 = (h0 + 1u < bg) ? (h0 + 1u) : (bg - 1u), w1 = (w0 + 1u < bg) ? (w0 + 1u) : (bg - 1u);
    const float dh = srch - float(h0), dw = srcw - float(w0);
    const float wh1 = max(0.0f, dh), wh0 = max(0.0f, 1.0f - dh);
    const float ww1 = max(0.0f, dw), ww0 = max(0.0f, 1.0f - dw);
    const float p00 = v41_bf16_to_f32(pos_tbl[((ulong)h0 * bg + w0) * dim + d]);
    const float p01 = v41_bf16_to_f32(pos_tbl[((ulong)h0 * bg + w1) * dim + d]);
    const float p10 = v41_bf16_to_f32(pos_tbl[((ulong)h1 * bg + w0) * dim + d]);
    const float p11 = v41_bf16_to_f32(pos_tbl[((ulong)h1 * bg + w1) * dim + d]);
    const float pe = wh0 * ww0 * p00 + wh0 * ww1 * p01 + wh1 * ww0 * p10 + wh1 * ww1 * p11;
    x[gid] = v41_bf16r(x[gid] + v41_bf16r(pe));
}

kernel void kernel_q4_vis_rope(constant q4_vis_args &a [[buffer(0)]], device float *qkv [[buffer(1)]],
                               uint gid [[thread_position_in_grid]]) {
    if ((ulong)gid >= a.n_elem) return;
    const uint n_w = a.u0, n_head = a.u1, hd = a.u2, merge = a.u3;
    const uint rd = hd >> 1, nf = rd >> 1;
    const uint j = gid % rd, h = (gid / rd) % n_head, t = gid / (rd * n_head);
    const uint bw = n_w / merge, m2 = merge * merge;
    const uint row = (t / (m2 * bw)) * merge + (t / merge) % merge;
    const uint col = ((t / m2) % bw) * merge + (t % merge);
    const uint fi = (j < nf) ? j : (j - nf);
    const float pos = (j < nf) ? float(row) : float(col);
    const float ang = pos / pow(a.f0, float(2u * fi) / float(rd)), c = cos(ang), s = sin(ang);
    const ulong row_off = (ulong)t * 3u * n_head * hd;
    for (uint part = 0u; part < 2u; part++) {
        device float *b = qkv + row_off + (ulong)part * n_head * hd + (ulong)h * hd;
        const float x1 = b[j], x2 = b[j + rd];
        b[j] = v41_bf16r(x1 * c - x2 * s);
        b[j + rd] = v41_bf16r(x2 * c + x1 * s);
    }
}
