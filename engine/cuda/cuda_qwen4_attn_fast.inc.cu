/* cuda_qwen4_attn_fast.inc.cu — Fast Qwen4 QSA attention & indexer kernels (prefill MMA + decode split-K GQA). */

static v41_scratch g_q4_attn_pacc, g_q4_attn_pmax, g_q4_attn_psum, g_q4_am_parts;

static int ds4_gpu_qwen4_attn_scratch_prepare(uint32_t max_pos) {
    const uint32_t n_head = 16u, hd = 256u, ng_max = 512u * 4u + 4u;
    const uint32_t mk = (max_pos + 1u < ng_max) ? (max_pos + 1u) : ng_max;
    const uint32_t n_seg = (mk + 63u) / 64u;
    const uint64_t rows = 10ull * n_head * n_seg;
    return v41_grow(&g_q4_attn_pacc, rows * hd * 4u, "q4 attn pacc") &&
           v41_grow(&g_q4_attn_pmax, rows * 4u, "q4 attn pmax") &&
           v41_grow(&g_q4_attn_psum, rows * 4u, "q4 attn psum") &&
           v41_grow(&g_q4_am_parts, 32ull * 16u, "q4 am parts");
}

__device__ __forceinline__ static float q4_fast_warp_max(float v) {
    for (int m = 16; m > 0; m >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, m));
    return v;
}
__device__ __forceinline__ static float q4_fast_warp_sum(float v) {
    for (int m = 16; m > 0; m >>= 1) v += __shfl_xor_sync(0xffffffffu, v, m);
    return v;
}

__device__ __forceinline__ static void q4_ldsm2(uint32_t *r, const uint8_t *p) {
#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ >= 800)
    const uint32_t a = (uint32_t)__cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                 : "=r"(r[0]), "=r"(r[1]) : "r"(a));
#else
    (void)p; r[0] = r[1] = 0u;
#endif
}

__device__ __forceinline__ static uint32_t q4_p_swz(uint32_t row, uint32_t chunk) {
    return row * 64u + ((chunk ^ (row & 3u)) << 4);
}

/* Single-token indexer key rolling update + periodic group-4 commit for CUDA Graph (read pos from device). */
__global__ static void q4_idx_k_step_kernel(__nv_bfloat16 *ikc, float *ik_rem, const float *ik_in,
                                            const float *ikn_w, const int32_t *pos_dev, uint32_t idx_dim,
                                            uint32_t ratio, uint32_t n_rot, float theta, float eps,
                                            const int32_t *mrope_pos, uint32_t mrope_len, int32_t rope_delta) {
    const uint32_t d = threadIdx.x;
    const uint32_t pos = (uint32_t)pos_dev[0];
    const uint32_t rem_slot = pos % ratio;
    ik_rem[(uint64_t)rem_slot * idx_dim + d] = v41_bf16r(ik_in[d]);
    __syncthreads();
    if (rem_slot != ratio - 1u) return;

    const uint32_t g = pos / ratio, gpos = g * ratio;
    __shared__ float ssum[128], sx[128];
    float acc = 0.0f;
    for (uint32_t u = 0; u < ratio; u++) acc += ik_rem[(uint64_t)u * idx_dim + d];
    const float mean = v41_bf16r(acc / (float)ratio);
    ssum[d] = mean * mean;
    __syncthreads();
    for (uint32_t off = 64u; off > 0; off >>= 1) {
        if (d < off) ssum[d] += ssum[d + off];
        __syncthreads();
    }
    const float inv = rsqrtf(ssum[0] / (float)idx_dim + eps);
    sx[d] = v41_bf16r((mean * inv) * ikn_w[d]);
    __syncthreads();
    ikc[(uint64_t)g * idx_dim + d] = __float2bfloat16(
        q4_mrope_rot(sx, d, n_rot, gpos, theta, mrope_pos, mrope_len, rope_delta));
}

/* Fast multi-block indexer group scoring (idx_dim=128, idx_heads<=8, 1 warp per group g). */
__global__ static void q4_idx_score_fast_kernel(float *scores, const float *iq, const __nv_bfloat16 *ikc,
                                                uint32_t pos0, const int32_t *pos_dev, uint32_t idx_heads,
                                                uint32_t ratio, uint32_t ng_budget, uint32_t ng_max) {
    const uint32_t t = blockIdx.y, warp = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    const uint32_t pos = pos_dev ? (uint32_t)pos_dev[t] : (pos0 + t);
    const uint32_t ng_comp = (pos + 1u) / ratio;
    if (ng_comp <= ng_budget) return;
    __shared__ float sq[8][128];
    const float *iq_t = iq + (uint64_t)t * idx_heads * 128u;
    for (uint32_t i = threadIdx.x; i < idx_heads * 128u; i += blockDim.x) {
        sq[i >> 7][i & 127u] = iq_t[i];
    }
    __syncthreads();
    const uint32_t g = blockIdx.x * 8u + warp;
    if (g >= ng_comp) return;
    const uint2 kv = *(const uint2 *)(ikc + (uint64_t)g * 128u + lane * 4u);
    __nv_bfloat162 b0, b1; memcpy(&b0, &kv.x, 4); memcpy(&b1, &kv.y, 4);
    const float2 k0 = __bfloat1622float2(b0), k1 = __bfloat1622float2(b1);
    const float inv_s = rsqrtf(128.0f);
    float tot = 0.0f;
    for (uint32_t h = 0; h < idx_heads; h++) {
        const float4 qv = *(const float4 *)&sq[h][lane * 4u];
        float dot = qv.x * k0.x + qv.y * k0.y + qv.z * k1.x + qv.w * k1.y;
        dot = q4_fast_warp_sum(dot);
        tot += fmaxf(0.0f, dot * inv_s);
    }
    if (lane == 0) scores[(uint64_t)t * ng_max + g] = tot;
}

/* Fast radix threshold + parallel warp-ballot compaction top-k selector. */
__global__ static void q4_idx_topk_fast_kernel(int32_t *topk, const float *scores, uint32_t pos0,
                                               const int32_t *pos_dev, uint32_t ratio,
                                               uint32_t ng_budget, uint32_t ng_max) {
    const uint32_t t = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    const uint32_t pos = pos_dev ? (uint32_t)pos_dev[t] : (pos0 + t);
    const uint32_t ng_comp = (pos + 1u) / ratio;
    if (ng_comp <= ng_budget) return;
    const float *sc = scores + (uint64_t)t * ng_max;

    __shared__ uint32_t s_wred[8], s_thresh, wp[8], btot;
    uint32_t thresh = 0u;
    for (int bit = 30; bit >= 0; bit--) {
        const uint32_t cand = thresh | (1u << bit);
        uint32_t cnt = 0u;
        for (uint32_t g = tid; g < ng_comp; g += blockDim.x) {
            if (__float_as_uint(sc[g]) >= cand) cnt++;
        }
        for (int o = 16; o > 0; o >>= 1) cnt += __shfl_xor_sync(0xffffffffu, cnt, o);
        if (lane == 0) s_wred[warp] = cnt;
        __syncthreads();
        if (warp == 0 && lane == 0) {
            uint32_t tot = 0u;
            for (uint32_t w = 0; w < 8u; w++) tot += s_wred[w];
            s_thresh = (tot >= ng_budget) ? cand : thresh;
        }
        __syncthreads();
        thresh = s_thresh;
    }

    int32_t *dst = topk + (uint64_t)t * ng_budget;
    uint32_t out_n = 0u;
    for (int pass = 0; pass < 2 && out_n < ng_budget; pass++) {
        for (uint32_t base = 0; base < ng_comp && out_n < ng_budget; base += 256u) {
            const uint32_t g = base + tid;
            const uint32_t u = (g < ng_comp) ? __float_as_uint(sc[g]) : 0u;
            const bool take = (g < ng_comp) && (pass == 0 ? (u > thresh) : (u == thresh));
            const uint32_t mask = __ballot_sync(0xffffffffu, take);
            const uint32_t w_off = __popc(mask & ((1u << lane) - 1u));
            if (lane == 0) wp[warp] = __popc(mask);
            __syncthreads();
            if (warp == 0) {
                uint32_t v = (lane < 8u) ? wp[lane] : 0u;
                for (int o = 1; o < 8; o <<= 1) {
                    const uint32_t up = __shfl_up_sync(0xffffffffu, v, o);
                    if (lane >= (uint32_t)o && lane < 8u) v += up;
                }
                if (lane < 8u) wp[lane] = v;
                if (lane == 7u) btot = v;
            }
            __syncthreads();
            const uint32_t p = out_n + (warp ? wp[warp - 1u] : 0u) + w_off;
            if (take && p < ng_budget) dst[p] = (int32_t)g;
            out_n += btot;
            __syncthreads();
        }
    }
}

/* Split-K GQA decode: 1 KV head shared by 8 Q heads (1 warp per Q head), 64 keys/seg, uint4 coalesced KV loads. */
__global__ static void q4_qsa_dec_split_kernel(float *pacc, float *pmax, float *psum, const float *q,
                                               const __nv_bfloat16 *kc, const __nv_bfloat16 *vc,
                                               const int32_t *topk, uint32_t pos0, const int32_t *pos_dev,
                                               uint32_t n_kv, uint32_t ratio, uint32_t ng_budget,
                                               uint32_t n_seg) {
    const uint32_t seg = blockIdx.x, kvh = blockIdx.y;
    const uint32_t warp = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    const uint32_t h = kvh * 8u + warp;
    const uint32_t pos = pos_dev ? (uint32_t)pos_dev[0] : pos0;
    const uint32_t ng_comp = (pos + 1u) / ratio, tail_s = ng_comp * ratio;
    const bool sparse = ng_comp > ng_budget;
    const uint32_t nkeys = sparse ? (ng_budget * ratio + (pos + 1u - tail_s)) : (pos + 1u);
    const uint32_t k0 = seg * 64u, k1 = (k0 + 64u < nkeys) ? (k0 + 64u) : nkeys;
    if (k0 >= k1) {
        if (lane == 0) {
            pmax[(uint64_t)h * n_seg + seg] = -INFINITY;
            psum[(uint64_t)h * n_seg + seg] = 0.0f;
        }
        return;
    }

    float qv[8], acc[8] = {0};
    const float *qp = q + (uint64_t)h * 256u + lane * 8u;
    const float4 q0 = *(const float4 *)qp, q1 = *(const float4 *)(qp + 4u);
    qv[0] = q0.x; qv[1] = q0.y; qv[2] = q0.z; qv[3] = q0.w;
    qv[4] = q1.x; qv[5] = q1.y; qv[6] = q1.z; qv[7] = q1.w;
    float m = -INFINITY, l = 0.0f;

    __shared__ __nv_bfloat16 ks[8][256], vs[8][256];
    __shared__ int32_t g_kp[8];
    const float scale = 0.0625f;

    for (uint32_t base = k0; base < k1; base += 8u) {
        const uint32_t nt = (k1 - base < 8u) ? (k1 - base) : 8u;
        if (warp < nt) {
            uint32_t kp = base + warp;
            bool okk = true;
            if (sparse) {
                if (kp < ng_budget * ratio) {
                    const int32_t g = topk[kp / ratio];
                    okk = (g >= 0);
                    kp = okk ? ((uint32_t)g * ratio + (kp % ratio)) : 0u;
                } else {
                    kp = tail_s + (kp - ng_budget * ratio);
                }
            }
            if (lane == 0) g_kp[warp] = okk ? (int32_t)kp : -1;
            const uint64_t ko = ((uint64_t)kp * n_kv + kvh) * 256u + lane * 8u;
            *(uint4 *)&ks[warp][lane * 8u] = okk ? *(const uint4 *)(kc + ko) : make_uint4(0, 0, 0, 0);
            *(uint4 *)&vs[warp][lane * 8u] = okk ? *(const uint4 *)(vc + ko) : make_uint4(0, 0, 0, 0);
        }
        __syncthreads();

        for (uint32_t t = 0; t < nt; t++) {
            if (g_kp[t] < 0) continue;
            const uint4 kv4 = *(const uint4 *)&ks[t][lane * 8u];
            __nv_bfloat162 kb[4]; memcpy(kb, &kv4, 16);
            float dot = 0.0f;
            #pragma unroll
            for (int u = 0; u < 4; u++) {
                const float2 kf = __bfloat1622float2(kb[u]);
                dot += qv[2 * u] * kf.x + qv[2 * u + 1] * kf.y;
            }
            dot = q4_fast_warp_sum(dot);
            const float s = dot * scale;
            const float mn = fmaxf(m, s);
            const float al = (m == -INFINITY) ? 0.0f : expf(m - mn);
            const float w = (mn == -INFINITY) ? 0.0f : expf(s - mn);
            m = mn; l = l * al + w;
            const uint4 vv4 = *(const uint4 *)&vs[t][lane * 8u];
            __nv_bfloat162 vb[4]; memcpy(vb, &vv4, 16);
            #pragma unroll
            for (int u = 0; u < 4; u++) {
                const float2 vf = __bfloat1622float2(vb[u]);
                acc[2 * u]     = acc[2 * u] * al + w * vf.x;
                acc[2 * u + 1] = acc[2 * u + 1] * al + w * vf.y;
            }
        }
        __syncthreads();
    }

    float *da = pacc + ((uint64_t)h * n_seg + seg) * 256u + lane * 8u;
    *(float4 *)da = make_float4(acc[0], acc[1], acc[2], acc[3]);
    *(float4 *)(da + 4u) = make_float4(acc[4], acc[5], acc[6], acc[7]);
    if (lane == 0) {
        pmax[(uint64_t)h * n_seg + seg] = m;
        psum[(uint64_t)h * n_seg + seg] = l;
    }
}

__global__ static void q4_qsa_dec_merge_kernel(float *out, const float *pacc, const float *pmax,
                                               const float *psum, const float *gate, uint32_t n_seg) {
    const uint32_t h = blockIdx.x, d = threadIdx.x;
    float m = -INFINITY, l = 0.0f, acc = 0.0f;
    for (uint32_t s = 0; s < n_seg; s++) {
        const float ms = pmax[(uint64_t)h * n_seg + s];
        const float ls = psum[(uint64_t)h * n_seg + s];
        if (ls <= 0.0f) continue;
        const float mn = fmaxf(m, ms);
        const float alg = (l == 0.0f) ? 0.0f : expf(m - mn);
        const float als = expf(ms - mn);
        acc = acc * alg + pacc[((uint64_t)h * n_seg + s) * 256u + d] * als;
        l = l * alg + ls * als;
        m = mn;
    }
    const uint64_t oo = (uint64_t)h * 256u + d;
    const float gv = v41_bf16r(1.0f / (1.0f + expf(-gate[oo])));
    out[oo] = v41_bf16r(v41_bf16r(l > 0.0f ? acc / l : 0.0f) * gv);
}

/* FlashAttention-2 BF16 MMA prefill kernel for causal dense QSA (BQ=32, BK=32, HD=256, 8 warps). */
__global__ static void __launch_bounds__(256, 2)
q4_qsa_prefill_mma_kernel(float *out, float *lse_out, __nv_bfloat16 *ad_out,
                          const float *q, const __nv_bfloat16 *kc, const __nv_bfloat16 *vc,
                          const float *gate, uint32_t pos0, uint32_t n_head, uint32_t n_kv,
                          uint32_t dense_tok) {
    const uint32_t qb = blockIdx.x, h = blockIdx.y, kvh = h / (n_head / n_kv);
    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    const uint32_t qm = warp >> 2, wn = warp & 3u;
    const uint32_t t0 = qb * 32u, nq = (dense_tok - t0 < 32u) ? (dense_tok - t0) : 32u;
    const uint32_t max_k = pos0 + t0 + nq;

    extern __shared__ __align__(16) uint8_t fa_sh[];
    uint8_t *sQ = fa_sh;                             /* [4][32][64] bf16 = 16 KB */
    uint8_t *sKV = fa_sh + 16384u;                   /* [4][32][64] bf16 = 16 KB */
    float   *sS = (float *)(fa_sh + 32768u);         /* [32][32] f32 = 4 KB */
    uint8_t *sP = fa_sh + 36864u;                    /* [32][32] bf16 = 2 KB */
    float   *sM = (float *)(fa_sh + 38912u);         /* [32] f32 */
    float   *sL = sM + 32u;                          /* [32] f32 */
    float   *sAl = sL + 32u;                         /* [32] f32 */

    for (uint32_t c = 0; c < 4u; c++) {
        const uint32_t ch = tid + c * 256u;          /* 1024 uint4 blocks covering 32 rows x 256 cols */
        const uint32_t r = ch >> 5, col_chunk = ch & 31u, slab = col_chunk >> 3, lch = col_chunk & 7u;
        uint4 v = make_uint4(0, 0, 0, 0);
        if (r < nq) {
            const float *qp = q + (((uint64_t)(t0 + r) * n_head + h) * 256u + col_chunk * 8u);
            const float4 a0 = *(const float4 *)qp, a1 = *(const float4 *)(qp + 4u);
            __nv_bfloat162 b2[4] = {
                __floats2bfloat162_rn(a0.x, a0.y), __floats2bfloat162_rn(a0.z, a0.w),
                __floats2bfloat162_rn(a1.x, a1.y), __floats2bfloat162_rn(a1.z, a1.w)
            };
            memcpy(&v, b2, 16);
        }
        *(uint4 *)(sQ + slab * 4096u + vqm_swz(r, lch)) = v;
    }
    if (tid < 32u) { sM[tid] = -INFINITY; sL[tid] = 0.0f; sAl[tid] = 0.0f; }
    __syncthreads();

    float o_acc[8][4];
    #pragma unroll
    for (int f = 0; f < 8; f++) { o_acc[f][0] = o_acc[f][1] = o_acc[f][2] = o_acc[f][3] = 0.0f; }
    const float scale = 0.0625f;

    for (uint32_t j0 = 0; j0 < max_k; j0 += 32u) {
        const uint32_t nk = (max_k - j0 < 32u) ? (max_k - j0) : 32u;
        for (uint32_t c = 0; c < 4u; c++) {
            const uint32_t ch = tid + c * 256u, kr = ch >> 5, cc = ch & 31u, slab = cc >> 3, lch = cc & 7u;
            uint4 kv = (kr < nk)
                ? *(const uint4 *)(kc + ((uint64_t)(j0 + kr) * n_kv + kvh) * 256u + cc * 8u)
                : make_uint4(0, 0, 0, 0);
            *(uint4 *)(sKV + slab * 4096u + vqm_swz(kr, lch)) = kv;
        }
        __syncthreads();

        float s_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (uint32_t slab = 0; slab < 4u; slab++) {
            const uint8_t *qs = sQ + slab * 4096u, *ks = sKV + slab * 4096u;
            #pragma unroll
            for (uint32_t kk = 0; kk < 4u; kk++) {
                uint32_t a[4], b[2];
                {
                    const uint32_t mt = lane >> 3;
                    vqm_ldsm4(a, qs + vqm_swz(qm * 16u + (lane & 7u) + (mt & 1u) * 8u, kk * 2u + (mt >> 1)));
                }
                {
                    const uint32_t mt = (lane >> 3) & 1u;
                    q4_ldsm2(b, ks + vqm_swz(wn * 8u + (lane & 7u), kk * 2u + mt));
                }
                vqm_mma(s_acc, a, b[0], b[1]);
            }
        }
        for (uint32_t r2 = 0; r2 < 2u; r2++) {
            const uint32_t r = qm * 16u + (lane >> 2) + r2 * 8u;
            const uint32_t abs_q = pos0 + t0 + r;
            for (uint32_t e = 0; e < 2u; e++) {
                const uint32_t col = wn * 8u + (lane & 3u) * 2u + e;
                const uint32_t abs_k = j0 + col;
                sS[r * 32u + col] = (r < nq && col < nk && abs_k <= abs_q)
                    ? (s_acc[r2 * 2u + e] * scale) : -INFINITY;
            }
        }
        __syncthreads();

        for (uint32_t g = 0; g < 4u; g++) {
            const uint32_t r = g * 8u + warp;
            const float sv = sS[r * 32u + lane];
            const float rmx = q4_fast_warp_max(sv);
            const float mold = sM[r], mn = fmaxf(mold, rmx);
            const float al = (mold == -INFINITY || r >= nq) ? 0.0f : expf(mold - mn);
            const float pv = (mn == -INFINITY || r >= nq) ? 0.0f : expf(sv - mn);
            const float psum = q4_fast_warp_sum(pv);
            ((__nv_bfloat16 *)(sP + q4_p_swz(r, lane >> 3)))[lane & 7u] = __float2bfloat16_rn(pv);
            if (lane == 0) { sAl[r] = al; sM[r] = mn; sL[r] = sL[r] * al + psum; }
        }
        for (uint32_t c = 0; c < 4u; c++) {
            const uint32_t ch = tid + c * 256u, vr = ch >> 5, cc = ch & 31u, slab = cc >> 3, lch = cc & 7u;
            uint4 vv = (vr < nk)
                ? *(const uint4 *)(vc + ((uint64_t)(j0 + vr) * n_kv + kvh) * 256u + cc * 8u)
                : make_uint4(0, 0, 0, 0);
            *(uint4 *)(sKV + slab * 4096u + vqm_swz(vr, lch)) = vv;
        }
        __syncthreads();

        const float al0 = sAl[qm * 16u + (lane >> 2)], al1 = sAl[qm * 16u + (lane >> 2) + 8u];
        #pragma unroll
        for (int f = 0; f < 8; f++) {
            o_acc[f][0] *= al0; o_acc[f][1] *= al0;
            o_acc[f][2] *= al1; o_acc[f][3] *= al1;
        }
        const uint8_t *vs = sKV + wn * 4096u;
        for (uint32_t kk = 0; kk < 2u; kk++) {
            uint32_t a[4];
            {
                const uint32_t mt = lane >> 3;
                vqm_ldsm4(a, sP + q4_p_swz(qm * 16u + (lane & 7u) + (mt & 1u) * 8u, kk * 2u + (mt >> 1)));
            }
            #pragma unroll
            for (uint32_t np = 0; np < 4u; np++) {
                uint32_t b[4];
                const uint32_t mt = lane >> 3;
                vqm_ldsm4t(b, vs + vqm_swz(kk * 16u + (lane & 7u) + (mt & 1u) * 8u, 2u * np + (mt >> 1)));
                vqm_mma(o_acc[2 * np], a, b[0], b[1]);
                vqm_mma(o_acc[2 * np + 1], a, b[2], b[3]);
            }
        }
        __syncthreads();
    }

    for (uint32_t r2 = 0; r2 < 2u; r2++) {
        const uint32_t r = qm * 16u + (lane >> 2) + r2 * 8u;
        if (r >= nq) continue;
        const float invl = (sL[r] > 0.0f) ? (1.0f / sL[r]) : 0.0f;
        if (lse_out && wn == 0u && (lane & 3u) == 0u)
            lse_out[(uint64_t)(t0 + r) * n_head + h] = sM[r] + logf(sL[r]);
        for (uint32_t f = 0; f < 8u; f++) {
            for (uint32_t e = 0; e < 2u; e++) {
                const uint32_t col = wn * 64u + f * 8u + (lane & 3u) * 2u + e;
                const uint64_t oo = ((uint64_t)(t0 + r) * n_head + h) * 256u + col;
                const float ad = o_acc[f][r2 * 2u + e] * invl;
                if (ad_out) ad_out[oo] = __float2bfloat16_rn(ad);
                const float gv = v41_bf16r(1.0f / (1.0f + expf(-gate[oo])));
                out[oo] = v41_bf16r(v41_bf16r(ad) * gv);
            }
        }
    }
}

/* Warp-shuffled GQA sparse attention prefill for rows where ng_comp > ng_budget. */
__global__ static void q4_qsa_sparse_prefill_kernel(float *out, float *lse_out, __nv_bfloat16 *ad_out,
                                                    const float *q, const __nv_bfloat16 *kc,
                                                    const __nv_bfloat16 *vc, const float *gate,
                                                    const int32_t *topk, uint32_t pos0, uint32_t n_head,
                                                    uint32_t n_kv, uint32_t ratio, uint32_t ng_budget) {
    const uint32_t t = blockIdx.x, kvh = blockIdx.y;
    const uint32_t warp = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    const uint32_t h = kvh * 8u + warp, pos = pos0 + t;
    const uint32_t tail_s = ((pos + 1u) / ratio) * ratio;
    const uint32_t nkeys = ng_budget * ratio + (pos + 1u - tail_s);

    float qv[8], acc[8];
    {
        const float *qp = q + ((uint64_t)t * n_head + h) * 256u + lane * 8u;
        const float4 q0 = *(const float4 *)qp, q1 = *(const float4 *)(qp + 4u);
        qv[0] = q0.x; qv[1] = q0.y; qv[2] = q0.z; qv[3] = q0.w;
        qv[4] = q1.x; qv[5] = q1.y; qv[6] = q1.z; qv[7] = q1.w;
    }
    #pragma unroll
    for (int i = 0; i < 8; i++) acc[i] = 0.0f;
    float m = -INFINITY, l = 0.0f;

    __shared__ __nv_bfloat16 ks[8][256], vs[8][256];
    __shared__ int32_t g_kp[8];
    const int32_t *gt = topk + (uint64_t)t * ng_budget;

    for (uint32_t base = 0u; base < nkeys; base += 8u) {
        const uint32_t nt = (nkeys - base < 8u) ? (nkeys - base) : 8u;
        if (warp < nt) {
            uint32_t kp = base + warp;
            bool okk = true;
            if (kp < ng_budget * ratio) {
                const int32_t g = gt[kp / ratio];
                okk = (g >= 0);
                kp = okk ? ((uint32_t)g * ratio + (kp % ratio)) : 0u;
            } else {
                kp = tail_s + (kp - ng_budget * ratio);
            }
            if (lane == 0) g_kp[warp] = okk ? (int32_t)kp : -1;
            const uint64_t ko = ((uint64_t)kp * n_kv + kvh) * 256u + lane * 8u;
            *(uint4 *)&ks[warp][lane * 8u] = okk ? *(const uint4 *)(kc + ko) : make_uint4(0, 0, 0, 0);
            *(uint4 *)&vs[warp][lane * 8u] = okk ? *(const uint4 *)(vc + ko) : make_uint4(0, 0, 0, 0);
        }
        __syncthreads();
        for (uint32_t k = 0; k < nt; k++) {
            if (g_kp[k] < 0) continue;
            const uint4 kv4 = *(const uint4 *)&ks[k][lane * 8u];
            __nv_bfloat162 kb[4], vb[4];
            memcpy(kb, &kv4, 16);
            float dot = 0.0f;
            #pragma unroll
            for (int u = 0; u < 4; u++) {
                const float2 kf = __bfloat1622float2(kb[u]);
                dot += qv[2 * u] * kf.x + qv[2 * u + 1] * kf.y;
            }
            const float s = q4_fast_warp_sum(dot) * 0.0625f;
            const float mn = fmaxf(m, s);
            const float al = (m == -INFINITY) ? 0.0f : expf(m - mn), w = (mn == -INFINITY) ? 0.0f : expf(s - mn);
            m = mn; l = l * al + w;
            const uint4 vv4 = *(const uint4 *)&vs[k][lane * 8u];
            memcpy(vb, &vv4, 16);
            #pragma unroll
            for (int u = 0; u < 4; u++) {
                const float2 vf = __bfloat1622float2(vb[u]);
                acc[2 * u] = acc[2 * u] * al + w * vf.x; acc[2 * u + 1] = acc[2 * u + 1] * al + w * vf.y;
            }
        }
        __syncthreads();
    }
    if (lse_out && lane == 0u) lse_out[(uint64_t)t * n_head + h] = m + logf(l);
    for (uint32_t i = 0; i < 8u; i++) {
        const uint64_t oo = ((uint64_t)t * n_head + h) * 256u + lane * 8u + i;
        const float ad = (l > 0.0f) ? (acc[i] / l) : 0.0f;
        if (ad_out) ad_out[oo] = __float2bfloat16_rn(ad);
        const float gv = v41_bf16r(1.0f / (1.0f + expf(-gate[oo])));
        out[oo] = v41_bf16r(v41_bf16r(ad) * gv);
    }
}

