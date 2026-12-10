// qwen4_vq4.metal — Qwen4 DQVL v4 (dim=4 per-expert F16 codebooks, nbit 8..12) Metal kernels.
// Decode (n <= 8), grouped f32 prefill, grouped simdgroup_half8x8 prefill, and token reduce.

struct q4_vq4_args {
    ulong blob_off;
    uint  IN, MID, OUT, K, n_tok, n_act, has_gov, mode, max_nc, pad0;
};

struct q4_vq4_mat {
    device const uchar *cb_b;
    device const half  *gr;
    device const uchar *ix;
    device const float *gov;
    uint nidx_row, nbit, imsk, nc, brow;
    bool ok;
};

inline q4_vq4_mat q4_vq4_open(device const uchar *blob, uint e, uint which, uint rows, uint cols,
                                device const float *gov, uint has_gov) {
    q4_vq4_mat m;
    m.ok = false; m.cb_b = blob; m.gr = (device const half *)blob; m.ix = blob;
    m.gov = has_gov ? gov : (device const float *)blob;
    m.nidx_row = m.nbit = m.imsk = m.nc = m.brow = 0u;
    const ulong off = v41_rd_u64(blob + 16u + ((ulong)e * 3u + which) * 8u);
    if (off == 0ul) return m;
    device const uchar *pay = blob + off;
    const uint mg = *(device const uint *)pay;
    if (mg != 0x34565144u) return m;   /* 'DQV4' */
    const uint d16 = *(device const ushort *)(pay + 4), n16 = *(device const ushort *)(pay + 6);
    const uint r32 = *(device const uint *)(pay + 8), c32 = *(device const uint *)(pay + 12);
    const uint flags = *(device const uint *)(pay + 16), nbit = *(device const uint *)(pay + 20);
    const ulong cb_off = v41_rd_u64(pay + 24);
    if (d16 != 4u || r32 != rows || c32 != cols || flags != 0u || nbit < 8u || nbit > 12u || (1u << nbit) < n16) return m;
    m.cb_b = blob + cb_off;
    m.gr   = (device const half *)(pay + 32u);
    m.ix   = pay + 32u + (ulong)rows * 2u;
    m.nidx_row = cols >> 2;
    m.nbit = nbit;
    m.imsk = (1u << nbit) - 1u;
    m.nc   = n16;
    m.brow = (m.nidx_row * nbit + 7u) >> 3;
    m.ok   = true;
    return m;
}

inline uint q4_vq4_code(const thread q4_vq4_mat &m, uint r, uint k) {
    const ulong bit = (ulong)k * m.nbit;
    device const uchar *bp = m.ix + (ulong)r * m.brow + (bit >> 3);
    const uint sh = (uint)(bit & 7u);
    const uint w = (uint)bp[0] | ((uint)bp[1] << 8) | (((sh + m.nbit) > 16u) ? ((uint)bp[2] << 16) : 0u);
    return (w >> sh) & m.imsk;
}

inline float4 q4_vq4_cw(const thread q4_vq4_mat &m, uint v, threadgroup const half4 *sh_cb, bool use_sh) {
    if (use_sh) return float4(sh_cb[v]);
    device const packed_half4 *p = (device const packed_half4 *)(m.cb_b + (ulong)v * 8u);
    return float4(half4(*p));
}

inline float q4_vq4_dot4_cw(device const uchar *cb_b, uint code, device const float *xp, bool round_x) {
    const float4 xv = round_x
        ? float4(v41_bf16r(xp[0]), v41_bf16r(xp[1]), v41_bf16r(xp[2]), v41_bf16r(xp[3]))
        : float4(*(device const packed_float4 *)xp);
    return dot(xv, float4(half4(*(device const packed_half4 *)(cb_b + (ulong)code * 8u))));
}

inline float q4_vq4_row_part(const thread q4_vq4_mat &m, uint r, device const float *x, uint sub, bool round_x) {
    device const uchar *rowp = m.ix + (ulong)r * m.brow;
    float acc = 0.0f;
    if (m.nbit == 9u && (m.nidx_row & 7u) == 0u) {
        const uint ng = m.nidx_row >> 3;
        for (uint gi = sub; gi < ng; gi += 4u) {
            device const uchar *p = rowp + (ulong)gi * 9u;
            const uint b0 = p[0], b1 = p[1], b2 = p[2], b3 = p[3], b4 = p[4], b5 = p[5], b6 = p[6], b7 = p[7], b8 = p[8];
            const uint c0 = b0 | ((b1 & 1u) << 8), c1 = (b1 >> 1) | ((b2 & 3u) << 7);
            const uint c2 = (b2 >> 2) | ((b3 & 7u) << 6), c3 = (b3 >> 3) | ((b4 & 15u) << 5);
            const uint c4 = (b4 >> 4) | ((b5 & 31u) << 4), c5 = (b5 >> 5) | ((b6 & 63u) << 3);
            const uint c6 = (b6 >> 6) | ((b7 & 127u) << 2), c7 = (b7 >> 7) | (b8 << 1);
            device const float *xp = x + (ulong)gi * 32u;
            acc += q4_vq4_dot4_cw(m.cb_b, c0, xp, round_x)       + q4_vq4_dot4_cw(m.cb_b, c1, xp + 4u, round_x)
                 + q4_vq4_dot4_cw(m.cb_b, c2, xp + 8u, round_x)  + q4_vq4_dot4_cw(m.cb_b, c3, xp + 12u, round_x)
                 + q4_vq4_dot4_cw(m.cb_b, c4, xp + 16u, round_x) + q4_vq4_dot4_cw(m.cb_b, c5, xp + 20u, round_x)
                 + q4_vq4_dot4_cw(m.cb_b, c6, xp + 24u, round_x) + q4_vq4_dot4_cw(m.cb_b, c7, xp + 28u, round_x);
        }
        return acc;
    }
    if (m.nbit == 10u && (m.nidx_row & 3u) == 0u) {
        const uint ng = m.nidx_row >> 2;
        for (uint gi = sub; gi < ng; gi += 4u) {
            device const uchar *p = rowp + (ulong)gi * 5u;
            const uint b0 = p[0], b1 = p[1], b2 = p[2], b3 = p[3], b4 = p[4];
            const uint c0 = b0 | ((b1 & 3u) << 8), c1 = (b1 >> 2) | ((b2 & 15u) << 6);
            const uint c2 = (b2 >> 4) | ((b3 & 63u) << 4), c3 = (b3 >> 6) | (b4 << 2);
            device const float *xp = x + (ulong)gi * 16u;
            acc += q4_vq4_dot4_cw(m.cb_b, c0, xp, round_x)      + q4_vq4_dot4_cw(m.cb_b, c1, xp + 4u, round_x)
                 + q4_vq4_dot4_cw(m.cb_b, c2, xp + 8u, round_x) + q4_vq4_dot4_cw(m.cb_b, c3, xp + 12u, round_x);
        }
        return acc;
    }
    for (uint k = sub; k < m.nidx_row; k += 4u) acc += q4_vq4_dot4_cw(m.cb_b, q4_vq4_code(m, r, k), x + (ulong)k * 4u, round_x);
    return acc;
}

// Decode gate+up+SwiGLU (0 TG mem, 4 lanes/row): grid (ceil(MID/32), n_tok*K), 256 threads = 8 simdgroups x 4 rows.
kernel void kernel_q4_vq4_dec_gu(constant q4_vq4_args &a [[buffer(0)]], device float *mid [[buffer(1)]],
                                 device const uchar *blob_b [[buffer(2)]], device const int *sel [[buffer(3)]],
                                 device const float *x [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
                                 uint warp [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    const uint pair = tg.y, t = pair / a.K, grp = lane >> 2, sub = lane & 3u;
    const uint rbase = (tg.x * 8u + warp) * 4u, r = rbase + (grp >> 1);
    const bool up = (grp & 1u) != 0u, live = r < a.MID;
    if (pair >= a.n_tok * a.K) return;
    const int e = sel[pair];
    if (e < 0) {
        if (warp == 0u) { const uint rr = tg.x * 32u + lane; if (rr < a.MID) mid[(ulong)pair * a.MID + rr] = 0.0f; }
        return;
    }
    device const uchar *blob = blob_b + a.blob_off;
    const q4_vq4_mat mg = q4_vq4_open(blob, (uint)e, 0u, a.MID, a.IN, x, 0u);
    const q4_vq4_mat mu = q4_vq4_open(blob, (uint)e, 1u, a.MID, a.IN, x, 0u);
    if (!mg.ok || !mu.ok) return;
    device const float *xr = x + (ulong)t * a.IN;
    float p = live ? q4_vq4_row_part(up ? mu : mg, r, xr, sub, true) : 0.0f;
    p += simd_shuffle_xor(p, 2u); p += simd_shuffle_xor(p, 1u);
    const float pu = simd_shuffle_down(p, 4u);
    if (!up && sub == 0u && live) {
        const float gb = v41_bf16r(p * float(mg.gr[r]));
        const float ub = v41_bf16r(pu * float(mu.gr[r]));
        const float act = v41_bf16r(gb / (1.0f + exp(-gb)));
        mid[(ulong)pair * a.MID + r] = v41_bf16r(act * ub);
    }
}

// Decode down proj (0 TG mem, 4 lanes/row): grid (ceil(OUT/64), n_tok*K), 256 threads = 8 simdgroups x 8 rows.
kernel void kernel_q4_vq4_dec_dn(constant q4_vq4_args &a [[buffer(0)]], device float *tmp [[buffer(1)]],
                                 device const uchar *blob_b [[buffer(2)]], device const int *sel [[buffer(3)]],
                                 device const float *mid [[buffer(4)]], device const float *gov_all [[buffer(5)]],
                                 uint2 tg [[threadgroup_position_in_grid]], uint warp [[simdgroup_index_in_threadgroup]],
                                 uint lane [[thread_index_in_simdgroup]]) {
    const uint pair = tg.y, sub = lane & 3u, r = (tg.x * 8u + warp) * 8u + (lane >> 2);
    const bool live = r < a.OUT;
    if (pair >= a.n_tok * a.K) return;
    const int e = sel[pair];
    if (e < 0) { if (live && sub == 0u) tmp[(ulong)pair * a.OUT + r] = 0.0f; return; }
    const q4_vq4_mat md = q4_vq4_open(blob_b + a.blob_off, (uint)e, 2u, a.OUT, a.MID, gov_all + (ulong)(uint)e * a.OUT, a.has_gov);
    const float mr_sc = md.ok ? (float(md.gr[r]) * (a.has_gov ? md.gov[r] : 1.0f)) : 0.0f;
    float p = (live && md.ok) ? q4_vq4_row_part(md, r, mid + (ulong)pair * a.MID, sub, false) : 0.0f;
    p += simd_shuffle_xor(p, 2u); p += simd_shuffle_xor(p, 1u);
    if (live && sub == 0u) tmp[(ulong)pair * a.OUT + r] = p * mr_sc;
}

kernel void kernel_q4_vq4_dec_red(constant q4_vq4_args &a [[buffer(0)]], device float *out [[buffer(1)]],
                                  device const float *tmp [[buffer(2)]], device const float *rw [[buffer(3)]],
                                  uint2 gid [[thread_position_in_grid]]) {
    const uint d = gid.x, t = gid.y;
    if (d >= a.OUT) return;
    float tot = 0.0f;
    for (uint k = 0u; k < a.K; k++) tot += rw[(ulong)t * a.K + k] * tmp[((ulong)t * a.K + k) * a.OUT + d];
    out[(ulong)t * a.OUT + d] = tot;
}

// Grouped f32 prefill fallback: gate+up (mode 0) and down (mode 2).
#define Q4_VQP_MT 16u
kernel void kernel_q4_vq4_pf_gu_f32(constant q4_vq4_args &a [[buffer(0)]], device float *h [[buffer(1)]],
                                    device const uchar *blob_b [[buffer(2)]], device const uint *meta [[buffer(3)]],
                                    device const int *perm [[buffer(4)]], device const float *x [[buffer(5)]],
                                    uint2 tg [[threadgroup_position_in_grid]], uint sgitg [[simdgroup_index_in_threadgroup]],
                                    uint lane [[thread_index_in_simdgroup]]) {
    const uint k = tg.y, e = meta[k], p0 = meta[a.n_act + k], cnt = meta[2u * a.n_act + k], r = tg.x * 8u + sgitg;
    if (r >= a.MID) return;
    device const uchar *blob = blob_b + a.blob_off;
    const q4_vq4_mat mg = q4_vq4_open(blob, e, 0u, a.MID, a.IN, x, 0u);
    const q4_vq4_mat mu = q4_vq4_open(blob, e, 1u, a.MID, a.IN, x, 0u);
    if (!mg.ok || !mu.ok) return;
    const float gg_r = float(mg.gr[r]), gu_r = float(mu.gr[r]);
    for (uint t0 = 0u; t0 < cnt; t0 += Q4_VQP_MT) {
        const uint mt = (cnt - t0 < Q4_VQP_MT) ? (cnt - t0) : Q4_VQP_MT;
        float ag[Q4_VQP_MT], au[Q4_VQP_MT];
        for (uint t = 0u; t < Q4_VQP_MT; t++) { ag[t] = 0.0f; au[t] = 0.0f; }
        for (uint j = lane; j < mg.nidx_row; j += 32u) {
            const float4 cg = q4_vq4_cw(mg, q4_vq4_code(mg, r, j), (threadgroup const half4 *)0, false);
            const float4 cu = q4_vq4_cw(mu, q4_vq4_code(mu, r, j), (threadgroup const half4 *)0, false);
            for (uint t = 0u; t < mt; t++) {
                device const float *xr = x + (ulong)(perm[p0 + t0 + t] / (int)a.K) * a.IN + (ulong)j * 4u;
                const float4 xv = float4(v41_bf16r(xr[0]), v41_bf16r(xr[1]), v41_bf16r(xr[2]), v41_bf16r(xr[3]));
                ag[t] += dot(cg, xv); au[t] += dot(cu, xv);
            }
        }
        for (uint t = 0u; t < mt; t++) {
            const float gsum = simd_sum(ag[t]), usum = simd_sum(au[t]);
            if (lane == 0u) {
                const float gb = v41_bf16r(gsum * gg_r), ub = v41_bf16r(usum * gu_r);
                const float act = v41_bf16r(gb / (1.0f + exp(-gb)));
                h[(ulong)(p0 + t0 + t) * a.MID + r] = v41_bf16r(act * ub);
            }
        }
    }
}

kernel void kernel_q4_vq4_pf_dn_f32(constant q4_vq4_args &a [[buffer(0)]], device float *ys [[buffer(1)]],
                                    device const uchar *blob_b [[buffer(2)]], device const uint *meta [[buffer(3)]],
                                    device const float *h [[buffer(4)]], device const float *gov_all [[buffer(5)]],
                                    uint2 tg [[threadgroup_position_in_grid]], uint sgitg [[simdgroup_index_in_threadgroup]],
                                    uint lane [[thread_index_in_simdgroup]]) {
    const uint k = tg.y, e = meta[k], p0 = meta[a.n_act + k], cnt = meta[2u * a.n_act + k], r = tg.x * 8u + sgitg;
    if (r >= a.OUT) return;
    const q4_vq4_mat md = q4_vq4_open(blob_b + a.blob_off, e, 2u, a.OUT, a.MID, gov_all + (ulong)e * a.OUT, a.has_gov);
    if (!md.ok) { if (lane == 0u) for (uint t = 0u; t < cnt; t++) ys[(ulong)(p0 + t) * a.OUT + r] = 0.0f; return; }
    const float g = float(md.gr[r]) * (a.has_gov ? md.gov[r] : 1.0f);
    for (uint t0 = 0u; t0 < cnt; t0 += Q4_VQP_MT) {
        const uint mt = (cnt - t0 < Q4_VQP_MT) ? (cnt - t0) : Q4_VQP_MT;
        float ad[Q4_VQP_MT];
        for (uint t = 0u; t < Q4_VQP_MT; t++) ad[t] = 0.0f;
        for (uint j = lane; j < md.nidx_row; j += 32u) {
            const float4 cd = q4_vq4_cw(md, q4_vq4_code(md, r, j), (threadgroup const half4 *)0, false);
            for (uint t = 0u; t < mt; t++) {
                const float4 hv = float4(*(device const packed_float4 *)(h + (ulong)(p0 + t0 + t) * a.MID + (ulong)j * 4u));
                ad[t] += dot(cd, hv);
            }
        }
        for (uint t = 0u; t < mt; t++) {
            const float v = simd_sum(ad[t]);
            if (lane == 0u) ys[(ulong)(p0 + t0 + t) * a.OUT + r] = v * g;
        }
    }
}

// Grouped simdgroup_half8x8 prefill (half_prefill=1, IN%32==0 && MID%32==0). mode: 0=gate, 1=up+SwiGLU, 2=down.
kernel void kernel_q4_vq4_pf_mm(constant q4_vq4_args &a [[buffer(0)]], device float *outp [[buffer(1)]],
                                device const uchar *blob_b [[buffer(2)]], device const uint *meta [[buffer(3)]],
                                device const int *perm [[buffer(4)]], device const float *src [[buffer(5)]],
                                device const float *gov_all [[buffer(6)]], uint3 tgpig [[threadgroup_position_in_grid]],
                                ushort tiitg [[thread_index_in_threadgroup]], ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    threadgroup char shmem[8192];
    threadgroup half *sa = (threadgroup half *)shmem, *sb = (threadgroup half *)(shmem + 4096);
    constexpr int NR0 = 64, NR1 = 32, NK = 32, NL0 = 2, NL1 = 4;
    const uint mode = a.mode, k = tgpig.z, e = meta[k], p0 = meta[a.n_act + k], cnt = meta[2u * a.n_act + k];
    const int t0 = tgpig.x * NR1, r0 = tgpig.y * NR0;
    const uint ROWS = (mode == 2u) ? a.OUT : a.MID, KD = (mode == 2u) ? a.MID : a.IN;
    if ((uint)t0 >= cnt || (uint)r0 >= ROWS) return;
    const q4_vq4_mat m = q4_vq4_open(blob_b + a.blob_off, e, mode, ROWS, KD, gov_all + (ulong)e * a.OUT, mode == 2u ? a.has_gov : 0u);
    if (!m.ok) return;
    const short nr0 = (int(ROWS) - r0 < NR0) ? short(int(ROWS) - r0) : short(NR0);
    const short nr1 = (int(cnt) - t0 < NR1) ? short(int(cnt) - t0) : short(NR1);
    const short lr0 = ((short)tiitg / NL0) < nr0 ? ((short)tiitg / NL0) : nr0 - 1;
    const short lr1 = ((short)tiitg / NL1) < nr1 ? ((short)tiitg / NL1) : nr1 - 1;
    const short il0 = tiitg % NL0;
    const uint row = (uint)(r0 + lr0), pos = p0 + (uint)(t0 + lr1);
    device const float *yrow = (mode == 2u) ? (src + (ulong)pos * KD) : (src + (ulong)(perm[pos] / (int)a.K) * KD);
    const short iy = 8 * (tiitg % NL1);
    simdgroup_half8x8 ma[4], mb[2];
    simdgroup_float8x8 mc[8];
    for (short i = 0; i < 8; i++) mc[i] = make_filled_simdgroup_matrix<float, 8>(0.f);
    for (uint loop_k = 0u; loop_k < KD; loop_k += NK) {
        const uint k0 = (loop_k >> 2) + 4u * (uint)il0;
        half4x4 temp_a;
        for (uint q = 0u; q < 4u; q++) {
            const uint code = q4_vq4_code(m, row, k0 + q);
            temp_a[q] = half4(*(device const packed_half4 *)(m.cb_b + (ulong)code * 8u));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (short i = 0; i < 16; i++) {
            const short sx = 2 * il0 + i / 8, sy = (tiitg / NL0) / 8, lx = (tiitg / NL0) % 8, ly = i % 8;
            *(sa + 64 * (8 * sx + sy) + 8 * ly + lx) = temp_a[i / 4][i % 4];
        }
        {
            const short sx = (tiitg % NL1), sy = (tiitg / NL1) / 8, ly = (tiitg / NL1) % 8;
            device const float *yp = yrow + loop_k + iy;
            const float4 y0 = float4(*(device const packed_float4 *)yp), y1 = float4(*(device const packed_float4 *)(yp + 4));
            threadgroup half4 *dst4 = (threadgroup half4 *)(sb + 64 * (4 * sx + sy) + 8 * ly);
            dst4[0] = half4(y0); dst4[1] = half4(y1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup const half *lsma = (sa + 4 * 64 * (sgitg % 2));
        threadgroup const half *lsmb = (sb + 2 * 64 * (sgitg / 2));
        for (short ik = 0; ik < NK / 8; ik++) {
            simdgroup_barrier(mem_flags::mem_none);
            for (short i = 0; i < 4; i++) simdgroup_load(ma[i], lsma + 64 * i, 8, 0, false);
            simdgroup_barrier(mem_flags::mem_none);
            for (short i = 0; i < 2; i++) simdgroup_load(mb[i], lsmb + 64 * i, 8, 0, false);
            simdgroup_barrier(mem_flags::mem_none);
            for (short i = 0; i < 8; i++) simdgroup_multiply_accumulate(mc[i], mb[i / 4], ma[i % 4], mc[i]);
            lsma += 8 * 64; lsmb += 4 * 64;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float *temp_str = ((threadgroup float *)shmem) + 32 * (sgitg & 1) + (16 * (sgitg >> 1)) * NR0;
    for (short i = 0; i < 8; i++) simdgroup_store(mc[i], temp_str + 8 * (i % 4) + 8 * NR0 * (i / 4), NR0, 0, false);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup const float *tbase = (threadgroup const float *)shmem;
    for (int j = tiitg; j < nr1 * NR0; j += 128) {
        const int mm = j / NR0, nn = j % NR0;
        if (nn >= nr0) continue;
        const uint r = (uint)(r0 + nn), pp2 = p0 + (uint)(t0 + mm);
        const float gain = float(m.gr[r]) * (mode == 2u && a.has_gov ? m.gov[r] : 1.0f);
        device float *o = outp + (ulong)pp2 * ROWS + r;
        if (mode == 0u) o[0] = v41_bf16r(tbase[mm * NR0 + nn] * gain);
        else if (mode == 1u) {
            const float gb = o[0], ub = v41_bf16r(tbase[mm * NR0 + nn] * gain);
            const float act = v41_bf16r(gb / (1.0f + exp(-gb)));
            o[0] = v41_bf16r(act * ub);
        } else o[0] = tbase[mm * NR0 + nn] * gain;
    }
}

kernel void kernel_q4_vq4_pf_red(constant q4_vq4_args &a [[buffer(0)]], device float *out [[buffer(1)]],
                                 device const float *ys [[buffer(2)]], device const int *inv [[buffer(3)]],
                                 device const float *rw [[buffer(4)]], uint2 gid [[thread_position_in_grid]]) {
    const uint d = gid.x, t = gid.y;
    if (d >= a.OUT) return;
    float s = 0.0f;
    for (uint k = 0u; k < a.K; k++) {
        const ulong p = (ulong)t * a.K + k;
        const int idx = inv[p];
        if (idx >= 0) s += rw[p] * ys[(ulong)(uint)idx * a.OUT + d];
    }
    out[(ulong)t * a.OUT + d] = s;
}
