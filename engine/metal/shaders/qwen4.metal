// qwen4.metal — Qwen4-35B-A3B Metal compute kernels (Hyper-Connections, PLE, GDN, QSA, Router, MTP).
// Ported formula-for-formula from src/cuda/cuda_qwen4_*.inc.cu; compiled after v41_common.metal.

struct q4_k_args {
    ulong off0, off1, off2;
    uint  u0, u1, u2, u3, u4, u5, u6, u7;
    float f0, f1, f2, f3;
};

struct q4_qsa_args {
    ulong qn_off, kn_off;
    uint  n_tok, pos0, n_head, n_kv, head_dim, n_rot;
    uint  idx_heads, idx_dim, ratio, ng_budget, ng_max, n_seg;
    uint  g_first, tail_start, pos1, has_pos_dev, has_save, accept;
    float rope_theta, eps;
    uint  has_mrope, mrope_len;
    int   rope_delta;
    uint  mrope_pad;
};

struct q4_am_part { float m, l; int idx; };

// 1. BF16 embedding lookup: u0=n_tok, u1=dim, u2=n_vocab, off0=w_off.
kernel void kernel_q4_embed_bf16(constant q4_k_args &a [[buffer(0)]], device float *out [[buffer(1)]],
                                 device const int *tok [[buffer(2)]], device const uchar *wb [[buffer(3)]],
                                 uint gid [[thread_position_in_grid]]) {
    const uint dim = a.u1;
    const ulong idx = (ulong)gid;
    if (idx >= (ulong)a.u0 * dim) return;
    const uint t = (uint)(idx / dim), d = (uint)(idx % dim);
    const int tid = tok[t];
    if (tid < 0 || (uint)tid >= a.u2) { out[idx] = 0.0f; return; }
    device const ushort *w = (device const ushort *)(wb + a.off0);
    out[idx] = v41_bf16_to_f32(w[(ulong)(uint)tid * dim + d]);
}

// 2. Group RMSNorm: u0=n_groups, u1=group_dim, u2=round_bf16, off0=w_off, f0=eps. Grid: n_tok*n_groups, TG: 128/256.
kernel void kernel_q4_group_rmsnorm(constant q4_k_args &a [[buffer(0)]], device float *out [[buffer(1)]],
                                    device const float *x [[buffer(2)]], device const uchar *wb [[buffer(3)]],
                                    uint tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                                    uint nth [[threads_per_threadgroup]], uint sgitg [[simdgroup_index_in_threadgroup]],
                                    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float ws[8];
    const uint ng = a.u0, gdim = a.u1, g = tg % ng;
    device const float *xr = x + (ulong)tg * gdim;
    device const float *wr = (device const float *)(wb + a.off0) + (ulong)g * gdim;
    device float *orow = out + (ulong)tg * gdim;
    float ss = 0.0f;
    for (uint d = tid; d < gdim; d += nth) { const float v = xr[d]; ss += v * v; }
    ss = simd_sum(ss);
    if (lane == 0u) ws[sgitg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgitg == 0u) {
        const uint nw = nth >> 5;
        float tot = (lane < nw) ? ws[lane] : 0.0f;
        tot = simd_sum(tot);
        if (lane == 0u) ws[0] = rsqrt(tot / float(gdim) + a.f0);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = ws[0];
    for (uint d = tid; d < gdim; d += nth) {
        const float y = (xr[d] * inv) * wr[d];
        orow[d] = a.u2 ? v41_bf16r(y) : y;
    }
}

// 3. Hyper-Connection SiLU/div, mix, inject.
kernel void kernel_q4_hc_silu_div(constant q4_k_args &a [[buffer(0)]], device float *m [[buffer(1)]],
                                  uint gid [[thread_position_in_grid]]) {
    if ((ulong)gid >= a.off0) return;
    const float x = v41_bf16r(v41_bf16r(m[gid]) * a.f0);
    m[gid] = v41_bf16r(x / (1.0f + exp(-x)));
}

kernel void kernel_q4_hc_mix(constant q4_k_args &a [[buffer(0)]], device float *x_out [[buffer(1)]],
                             device const float *hn [[buffer(2)]], device const float *up [[buffer(3)]],
                             uint gid [[thread_position_in_grid]]) {
    const uint n_hc = a.u0, embd = a.u1, n_tok = a.u2;
    const ulong idx = (ulong)gid;
    if (idx >= (ulong)n_tok * embd) return;
    const uint t = (uint)(idx / embd), d = (uint)(idx % embd);
    const ulong base = (ulong)t * n_hc * embd + d;
    float acc = 0.0f;
    for (uint c = 0u; c < n_hc; c++) {
        const ulong off = base + (ulong)c * embd;
        const float u = v41_bf16r(up[off]);
        const float m = v41_bf16r(1.0f / (1.0f + exp(-u)));
        acc += v41_bf16r(m * hn[off]);
    }
    x_out[idx] = v41_bf16r(acc / float(n_hc));
}

kernel void kernel_q4_hc_inject(constant q4_k_args &a [[buffer(0)]], device float *hc [[buffer(1)]],
                                device const float *inj_raw [[buffer(2)]], device const float *sub [[buffer(3)]],
                                uint gid [[thread_position_in_grid]]) {
    const uint n_hc = a.u0, embd = a.u1, n_tok = a.u2;
    const ulong idx = (ulong)gid;
    if (idx >= (ulong)n_tok * n_hc * embd) return;
    const uint tc = (uint)(idx / embd), d = (uint)(idx % embd), t = tc / n_hc;
    const float r = v41_bf16r(v41_bf16r(inj_raw[tc]) / float(n_hc));
    const float g = v41_bf16r(2.0f / (1.0f + exp(-r)));
    const float s = v41_bf16r(sub[(ulong)t * embd + d]);
    hc[idx] = v41_bf16r(hc[idx] + v41_bf16r(g * s));
}

// 4. PLE gate + dilated causal conv1d + conv history helpers.
kernel void kernel_q4_ple_gate(constant q4_k_args &a [[buffer(0)]], device float *gv [[buffer(1)]],
                               device const float *kn [[buffer(2)]], device const float *qn [[buffer(3)]],
                               device const float *val [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
                               uint tid [[thread_index_in_threadgroup]], uint sgitg [[simdgroup_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float ws[8];
    const uint t = tg.x, c = tg.y, n_hc = a.u0, embd = a.u1;
    device const float *kr = kn + ((ulong)t * n_hc + c) * embd;
    device const float *qr = qn + ((ulong)t * n_hc + c) * embd;
    device const float *vr = val + (ulong)t * embd;
    device float *orow = gv + ((ulong)t * n_hc + c) * embd;
    float dot = 0.0f;
    for (uint d = tid; d < embd; d += 256u) dot += v41_bf16r(kr[d] * qr[d]);
    dot = simd_sum(dot);
    if (lane == 0u) ws[sgitg] = dot;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgitg == 0u) {
        const float tot = simd_sum((lane < 8u) ? ws[lane] : 0.0f);
        if (lane == 0u) {
            float g = tot * rsqrt(float(embd));
            g = copysign(sqrt(max(abs(g), 1.0e-6f)), g);
            g = v41_bf16r(g);
            ws[0] = v41_bf16r(1.0f / (1.0f + exp(-g)));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float s = ws[0];
    for (uint d = tid; d < embd; d += 256u) orow[d] = v41_bf16r(s * v41_bf16r(vr[d]));
}

kernel void kernel_q4_ple_conv_add(constant q4_k_args &a [[buffer(0)]], device float *hc [[buffer(1)]],
                                   device const float *hist [[buffer(2)]], device const float *gvn [[buffer(3)]],
                                   device const float *gv [[buffer(4)]], device const uchar *wb [[buffer(5)]],
                                   uint gid [[thread_position_in_grid]]) {
    const uint ch = a.u0, dil = a.u1, kern = a.u2, n_tok = a.u3;
    const ulong idx = (ulong)gid;
    if (idx >= (ulong)n_tok * ch) return;
    const uint t = (uint)(idx / ch), c = (uint)(idx % ch), hlen = (kern - 1u) * dil;
    device const float *wr = (device const float *)(wb + a.off0) + (ulong)c * kern;
    float acc = 0.0f;
    for (uint k = 0u; k < kern; k++) {
        const int src_t = (int)t - (int)((kern - 1u - k) * dil);
        const float xv = src_t < 0 ? hist[(ulong)(hlen + (uint)src_t) * ch + c] : gvn[(ulong)src_t * ch + c];
        acc += xv * wr[k];
    }
    const float ab = v41_bf16r(acc);
    const float act = v41_bf16r(ab / (1.0f + exp(-ab)));
    hc[idx] = v41_bf16r(hc[idx] + v41_bf16r(gv[idx] + act));
}

kernel void kernel_q4_gdn_conv_silu(constant q4_k_args &a [[buffer(0)]], device float *out [[buffer(1)]],
                                    device const float *hist [[buffer(2)]], device const float *in_qkv [[buffer(3)]],
                                    device const uchar *wb [[buffer(4)]], uint gid [[thread_position_in_grid]]) {
    const uint ch = a.u0, kern = a.u2, n_tok = a.u3;
    const ulong idx = (ulong)gid;
    if (idx >= (ulong)n_tok * ch) return;
    const uint t = (uint)(idx / ch), c = (uint)(idx % ch), hlen = kern - 1u;
    device const float *wr = (device const float *)(wb + a.off0) + (ulong)c * kern;
    float acc = 0.0f;
    for (uint k = 0u; k < kern; k++) {
        const int src_t = (int)t - (int)(kern - 1u - k);
        const float xv = src_t < 0 ? hist[(ulong)(hlen + (uint)src_t) * ch + c] : v41_bf16r(in_qkv[(ulong)src_t * ch + c]);
        acc += xv * wr[k];
    }
    const float ab = v41_bf16r(acc);
    out[idx] = v41_bf16r(ab / (1.0f + exp(-ab)));
}

kernel void kernel_q4_conv_hist_shift(constant q4_k_args &a [[buffer(0)]], device float *hist [[buffer(1)]],
                                      device const float *src [[buffer(2)]], uint gid [[thread_position_in_grid]]) {
    const uint ch = a.u0, hlen = a.u1, n_tok = a.u2;
    const ulong idx = (ulong)gid;
    if (idx >= (ulong)hlen * ch) return;
    const uint r = (uint)(idx / ch), c = (uint)(idx % ch);
    const int sidx = (int)r + (int)n_tok - (int)hlen;
    hist[idx] = src[(ulong)sidx * ch + c];
}

kernel void kernel_q4_conv_hist_shift_small(constant q4_k_args &a [[buffer(0)]], device float *hist [[buffer(1)]],
                                            device const float *src [[buffer(2)]], uint c [[thread_position_in_grid]]) {
    const uint ch = a.u0, hlen = a.u1, n_tok = a.u2;
    if (c >= ch) return;
    float prev[16];
    for (uint r = 0u; r < hlen; r++) prev[r] = hist[(ulong)r * ch + c];
    for (uint r = 0u; r < hlen; r++) {
        const uint s = r + n_tok;
        hist[(ulong)r * ch + c] = (s < hlen) ? prev[s] : src[(ulong)(s - hlen) * ch + c];
    }
}

kernel void kernel_q4_conv_save(constant q4_k_args &a [[buffer(0)]], device float *save [[buffer(1)]],
                                device const float *hist [[buffer(2)]], device const float *src [[buffer(3)]],
                                uint gid [[thread_position_in_grid]]) {
    const ulong htot = (ulong)a.u0 * a.u1, tot = htot + (ulong)a.u2 * a.u1;
    const ulong idx = (ulong)gid;
    if (idx >= tot) return;
    if (idx < htot) save[idx] = hist[idx];
    else { const float v = src[idx - htot]; save[idx] = a.u3 ? v41_bf16r(v) : v; }
}

kernel void kernel_q4_conv_restore(constant q4_k_args &a [[buffer(0)]], device float *hist [[buffer(1)]],
                                   device const float *save [[buffer(2)]], uint gid [[thread_position_in_grid]]) {
    const ulong idx = (ulong)gid;
    if (idx >= (ulong)a.u0 * a.u1) return;
    hist[idx] = save[(ulong)a.u2 * a.u1 + idx];
}

// 5. Unified zero-spill Gated DeltaNet recurrent step (grid (4, 32), TG 32).
// u0=n_tok, u1=flags (1=write o_raw, 2=save_qkv/a/b), off0=a_off, off1=dt_off, f0=eps.
kernel void kernel_q4_gdn_step_n(constant q4_k_args &a [[buffer(0)]], device float *o_raw [[buffer(1)]],
                                 device float *S_out [[buffer(2)]], device const float *S_in [[buffer(3)]],
                                 device float *save_qkv [[buffer(4)]], device float *save_a [[buffer(5)]],
                                 device float *save_b [[buffer(6)]], device const float *qkv_c [[buffer(7)]],
                                 device const float *a_raw [[buffer(8)]], device const float *b_raw [[buffer(9)]],
                                 device const uchar *aw_b [[buffer(10)]], device const uchar *dt_b [[buffer(11)]],
                                 uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float s_tg[128u * 32u], q_sh[128], k_sh[128];
    const uint cb = tg.x, h = tg.y, kh = h >> 1, j = cb * 32u + lane;
    device const float *Sin_h = S_in + (ulong)h * 128u * 128u;
    device float *Sout_h = S_out + (ulong)h * 128u * 128u;
    for (uint i = 0u; i < 128u; i++) s_tg[i * 32u + lane] = Sin_h[i * 128u + j];
    const float aw = ((device const float *)(aw_b + a.off0))[h];
    const float dt = ((device const float *)(dt_b + a.off1))[h];
    const uint n_tok = a.u0, wr_o = (a.u1 & 1u), wr_sv = (a.u1 & 2u);
    const float eps = a.f0;

    for (uint t = 0u; t < n_tok; t++) {
        device const float *row = qkv_c + (ulong)t * 8192u;
        const float4 q4 = float4(*(device const packed_float4 *)(row + kh * 128u + lane * 4u));
        const float4 k4 = float4(*(device const packed_float4 *)(row + 2048u + kh * 128u + lane * 4u));
        const float rq = simd_sum(q4.x * q4.x + q4.y * q4.y + q4.z * q4.z + q4.w * q4.w);
        const float rk = simd_sum(k4.x * k4.x + k4.y * k4.y + k4.z * k4.z + k4.w * k4.w);
        const float iq = rsqrt(rq + eps) * 0.08838834764831845f;
        const float ik = rsqrt(rk + eps);
        const uint d0 = lane * 4u;
        q_sh[d0] = q4.x * iq; q_sh[d0 + 1u] = q4.y * iq; q_sh[d0 + 2u] = q4.z * iq; q_sh[d0 + 3u] = q4.w * iq;
        k_sh[d0] = k4.x * ik; k_sh[d0 + 1u] = k4.y * ik; k_sh[d0 + 2u] = k4.z * ik; k_sh[d0 + 3u] = k4.w * ik;
        simdgroup_barrier(mem_flags::mem_threadgroup);

        const float ax = a_raw[(ulong)t * 32u + h], bx = b_raw[(ulong)t * 32u + h];
        const float x = v41_bf16r(ax) + dt;
        const float ex = exp(x);
        const float sp = x > 20.0f ? x : (ex < 1.0e-4f ? ex * (1.0f - 0.5f * ex) : log(1.0f + ex));
        const float dec = exp(aw * sp);
        const float bv = v41_bf16r(bx);
        const float beta = v41_bf16r(1.0f / (1.0f + exp(-bv)));
        const float vj = row[4096u + h * 128u + j];

        if (wr_sv) {
            device float *srow = save_qkv + (ulong)t * 8192u;
            srow[4096u + h * 128u + j] = vj;
            if ((h & 1u) == 0u && cb == 0u) {
                *(device packed_float4 *)(srow + kh * 128u + lane * 4u) = packed_float4(q4);
                *(device packed_float4 *)(srow + 2048u + kh * 128u + lane * 4u) = packed_float4(k4);
            }
            if (cb == 0u && lane == 0u) {
                save_a[(ulong)t * 32u + h] = ax;
                save_b[(ulong)t * 32u + h] = bx;
            }
        }
        float kv_mem = 0.0f, o_j = 0.0f;
        for (uint i = 0u; i < 128u; i++) {
            const float sv = s_tg[i * 32u + lane] * dec;
            s_tg[i * 32u + lane] = sv;
            kv_mem += sv * k_sh[i];
        }
        const float delta = (vj - kv_mem) * beta;
        for (uint i = 0u; i < 128u; i++) {
            const float sn = s_tg[i * 32u + lane] + k_sh[i] * delta;
            s_tg[i * 32u + lane] = sn;
            o_j += sn * q_sh[i];
        }
        if (wr_o) o_raw[(ulong)t * 4096u + h * 128u + j] = v41_bf16r(o_j);
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint i = 0u; i < 128u; i++) Sout_h[i * 128u + j] = s_tg[i * 32u + lane];
}

kernel void kernel_q4_gdn_norm_gate_n(constant q4_k_args &a [[buffer(0)]], device float *out [[buffer(1)]],
                                      device const float *o_raw [[buffer(2)]], device const float *z_gate [[buffer(3)]],
                                      device const uchar *nw_b [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
                                      uint j [[thread_index_in_threadgroup]], uint warp [[simdgroup_index_in_threadgroup]],
                                      uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float sred[4];
    const uint h = tg.x, t = tg.y;
    const ulong off = (ulong)t * 4096u + h * 128u + j;
    const float ob = o_raw[off];
    const float ro = simd_sum(ob * ob);
    if (lane == 0u) sred[warp] = ro;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = rsqrt((sred[0] + sred[1] + sred[2] + sred[3]) / 128.0f + a.f0);
    device const float *nw = (device const float *)(nw_b + a.off2);
    const float onorm = v41_bf16r(v41_bf16r(ob * inv) * nw[j]);
    const float zv = v41_bf16r(z_gate[off]);
    out[off] = v41_bf16r(onorm * (1.0f / (1.0f + exp(-zv))));
}

// 9. Router (w/ optional rb bias), fixed router, shared gate add, MTP fuse add, argmax_prob.
kernel void kernel_q4_router(constant q4_k_args &a [[buffer(0)]], device int *sel [[buffer(1)]],
                             device float *weights [[buffer(2)]], device const float *logits [[buffer(3)]],
                             device const float *rb [[buffer(4)]], uint tg [[threadgroup_position_in_grid]],
                             uint lane [[thread_index_in_simdgroup]],
                             uint sgitg [[simdgroup_index_in_threadgroup]]) {
    const uint n_tok = a.u0, ne = a.u1, ku = a.u2, has_rb = a.u3;
    const uint t = tg * 4u + sgitg;
    if (t >= n_tok) return;
    device const float *row = logits + (ulong)t * ne;
    float p[8], s[8], mx = -1.0e30f;
    for (uint i = 0u; i < 8u; i++) {
        const uint e = lane + i * 32u;
        const float v = (e < ne) ? v41_bf16r(row[e]) : -1.0e30f;
        p[i] = v;
        s[i] = (has_rb && e < ne) ? (v + rb[e]) : v;
        if (e < ne && v > mx) mx = v;
    }
    mx = simd_max(mx);
    float sm = 0.0f;
    for (uint i = 0u; i < 8u; i++) {
        const uint e = lane + i * 32u;
        p[i] = (e < ne) ? exp(p[i] - mx) : 0.0f;
        sm += p[i];
    }
    const float inv = 1.0f / simd_sum(sm);
    for (uint i = 0u; i < 8u; i++) p[i] *= inv;
    float wsum = 0.0f;
    for (uint k = 0u; k < ku; k++) {
        float bm = -1.0e30f; uint be = ne;
        for (uint i = 0u; i < 8u; i++) {
            const uint e = lane + i * 32u;
            if (e < ne && (s[i] > bm || (s[i] == bm && e < be))) { bm = s[i]; be = e; }
        }
        const float gm = simd_max(bm);
        uint cand = simd_min((bm == gm) ? be : ne);
        float pw = 0.0f;
        for (uint i = 0u; i < 8u; i++) if (lane + i * 32u == cand) { pw = p[i]; s[i] = -1.0e30f; }
        pw = simd_sum(pw);
        if (lane == 0u) { sel[(ulong)t * ku + k] = (int)cand; weights[(ulong)t * ku + k] = pw; }
        wsum += pw;
    }
    if (lane == 0u && wsum > 0.0f) {
        const float wi = 1.0f / wsum;
        for (uint k = 0u; k < ku; k++) weights[(ulong)t * ku + k] = v41_bf16r(weights[(ulong)t * ku + k] * wi);
    }
}

kernel void kernel_q4_router_fixed(constant q4_k_args &a [[buffer(0)]], device float *weights [[buffer(1)]],
                                   device const int *sel [[buffer(2)]], device const float *logits [[buffer(3)]],
                                   uint t [[thread_position_in_grid]]) {
    const uint n_tok = a.u0, ne = a.u1, ku = a.u2;
    if (t >= n_tok) return;
    float vv[16], mx = -1.0e30f;
    for (uint k = 0u; k < ku; k++) {
        const int e = sel[(ulong)t * ku + k];
        const float v = (e >= 0 && (uint)e < ne) ? v41_bf16r(logits[(ulong)t * ne + (uint)e]) : -1.0e30f;
        vv[k] = v; if (v > mx) mx = v;
    }
    float sm = 0.0f;
    for (uint k = 0u; k < ku; k++) { vv[k] = (vv[k] > -1.0e29f) ? exp(vv[k] - mx) : 0.0f; sm += vv[k]; }
    const float inv = sm > 0.0f ? (1.0f / sm) : 0.0f;
    for (uint k = 0u; k < ku; k++) weights[(ulong)t * ku + k] = v41_bf16r(vv[k] * inv);
}

kernel void kernel_q4_shexp_add(constant q4_k_args &a [[buffer(0)]], device float *moe_out [[buffer(1)]],
                                device const float *sg [[buffer(2)]], device float *sh_o [[buffer(3)]],
                                uint gid [[thread_position_in_grid]]) {
    const uint n_tok = a.u0, embd = a.u1;
    const ulong idx = (ulong)gid;
    if (idx >= (ulong)n_tok * embd) return;
    const uint t = (uint)(idx / embd);
    const float g = 1.0f / (1.0f + exp(-v41_bf16r(sg[t])));
    const float sv = v41_bf16r(g * v41_bf16r(sh_o[idx]));
    sh_o[idx] = sv;
    moe_out[idx] = v41_bf16r(moe_out[idx] + sv);
}

kernel void kernel_q4_mtp_fuse_add(constant q4_k_args &a [[buffer(0)]], device float *hc [[buffer(1)]],
                                   device const float *fe [[buffer(2)]], uint gid [[thread_position_in_grid]]) {
    const uint n_tok = a.u0, n_hc = a.u1, embd = a.u2;
    const ulong idx = (ulong)gid;
    if (idx >= (ulong)n_tok * n_hc * embd) return;
    const uint t = (uint)(idx / ((ulong)n_hc * embd)), d = (uint)(idx % embd);
    hc[idx] = v41_bf16r(v41_bf16r(hc[idx]) + v41_bf16r(fe[(ulong)t * embd + d]));
}

inline void q4_am_comb(thread float &m, thread float &l, thread int &i, float m2, float l2, int i2) {
    if (l2 == 0.0f) return;
    if (l == 0.0f) { m = m2; l = l2; i = i2; return; }
    if (m2 > m || (m2 == m && i2 < i)) { l = l2 + l * exp(m - m2); m = m2; i = i2; }
    else l = l + l2 * exp(m2 - m);
}
inline void q4_am_simd(thread float &m, thread float &l, thread int &bi) {
    for (int o = 16; o > 0; o >>= 1) {
        q4_am_comb(m, l, bi, simd_shuffle_xor(m, o), simd_shuffle_xor(l, o), simd_shuffle_xor(bi, o));
    }
}
kernel void kernel_q4_argmax_prob_part(constant q4_k_args &a [[buffer(0)]], device q4_am_part *parts [[buffer(1)]],
                                       device const float *logits [[buffer(2)]], uint tg [[threadgroup_position_in_grid]],
                                       uint tid [[thread_index_in_threadgroup]], uint warp [[simdgroup_index_in_threadgroup]],
                                       uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float sm[8], sl[8]; threadgroup int si[8];
    device const float *row = logits + a.off0;
    const uint n = a.u0;
    float m = 0.0f, l = 0.0f; int bi = 0;
    for (uint i = tg * 256u + tid; i < n; i += 32u * 256u) {
        const float v = row[i];
        if (l == 0.0f) { m = v; l = 1.0f; bi = (int)i; }
        else if (v > m) { l = l * exp(m - v) + 1.0f; m = v; bi = (int)i; }
        else l += exp(v - m);
    }
    q4_am_simd(m, l, bi);
    if (lane == 0u) { sm[warp] = m; sl[warp] = l; si[warp] = bi; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (warp == 0u) {
        m = (lane < 8u) ? sm[lane] : 0.0f; l = (lane < 8u) ? sl[lane] : 0.0f; bi = (lane < 8u) ? si[lane] : 0;
        q4_am_simd(m, l, bi);
        if (lane == 0u) parts[tg] = { m, l, bi };
    }
}
kernel void kernel_q4_argmax_prob_red(device int *out [[buffer(0)]], device const q4_am_part *parts [[buffer(1)]],
                                      uint lane [[thread_index_in_simdgroup]]) {
    const q4_am_part p = parts[lane];
    float m = p.m, l = p.l; int bi = p.idx;
    q4_am_simd(m, l, bi);
    if (lane == 0u) { out[0] = bi; ((device float *)out)[1] = (l > 0.0f) ? (1.0f / l) : 0.0f; }
}

// Q4RS v1/v2/v3 forward kernels: routed MoE amp S[NE][K], exit diag dg[D], per-expert bias be[NE][D], router bias b[D].
kernel void kernel_q4_amp_route_scale(constant q4_k_args &a [[buffer(0)]], device float *T [[buffer(1)]],
                                      device const float *S [[buffer(2)]], device const int *sel [[buffer(3)]],
                                      device const float *rw [[buffer(4)]], uint gid [[thread_position_in_grid]]) {
    const uint n_tok = a.u0, K = a.u1, NU = a.u2, NE = a.u3;
    const ulong idx = (ulong)gid;
    if (idx >= (ulong)n_tok * K) return;
    const uint t = (uint)(idx / K), k = (uint)(idx % K);
    float u = 1.0f;
    for (uint j = 0u; j < NU; j++) {
        const int e = sel[(ulong)t * NU + j];
        if (e >= 0 && (uint)e < NE) u += rw[(ulong)t * NU + j] * S[(ulong)(uint)e * K + k];
    }
    T[idx] *= u;
}

kernel void kernel_q4_exit_diag_inplace(constant q4_k_args &a [[buffer(0)]], device float *xn [[buffer(1)]],
                                        device const float *dg [[buffer(2)]], uint gid [[thread_position_in_grid]]) {
    const uint n_tok = a.u0, D = a.u1;
    const ulong idx = (ulong)gid;
    if (idx >= (ulong)n_tok * D) return;
    xn[idx] *= (1.0f + dg[idx % D]);
}

kernel void kernel_q4_be_apply(constant q4_k_args &a [[buffer(0)]], device float *y [[buffer(1)]],
                               device const int *sel [[buffer(2)]], device const float *rw [[buffer(3)]],
                               device const float *be [[buffer(4)]], uint gid [[thread_position_in_grid]]) {
    const uint n_tok = a.u0, ne = a.u1, ku = a.u2, embd = a.u3;
    const ulong idx = (ulong)gid;
    if (idx >= (ulong)n_tok * embd) return;
    const uint t = (uint)(idx / embd), d = (uint)(idx % embd);
    float acc = 0.0f;
    for (uint k = 0u; k < ku; k++) {
        const int e = sel[(ulong)t * ku + k];
        if (e >= 0 && (uint)e < ne) acc += rw[(ulong)t * ku + k] * be[(ulong)(uint)e * embd + d];
    }
    y[idx] = v41_bf16r(y[idx] + acc);
}

kernel void kernel_q4_add_bias_bf16r(constant q4_k_args &a [[buffer(0)]], device float *y [[buffer(1)]],
                                     device const float *b [[buffer(2)]], uint gid [[thread_position_in_grid]]) {
    const uint n_tok = a.u0, D = a.u1;
    const ulong idx = (ulong)gid;
    if (idx >= (ulong)n_tok * D) return;
    y[idx] = v41_bf16r(y[idx] + b[idx % D]);
}
