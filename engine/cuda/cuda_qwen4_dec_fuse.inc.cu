/* cuda_qwen4_dec_fuse.inc.cu — Fused Qwen4-35B-A3B n<=8 decode/verify kernels (hc, gdn_ab, shexp, bf16+round). */

__device__ __forceinline__ static float q4_dot8_bf16_f32(const uint4 &bv, const float *x) {
    const float4 x0 = *(const float4 *)x, x1 = *(const float4 *)(x + 4u);
    __nv_bfloat162 p0, p1, p2, p3;
    memcpy(&p0, &bv.x, 4); memcpy(&p1, &bv.y, 4); memcpy(&p2, &bv.z, 4); memcpy(&p3, &bv.w, 4);
    const float2 w0 = __bfloat1622float2(p0), w1 = __bfloat1622float2(p1);
    const float2 w2 = __bfloat1622float2(p2), w3 = __bfloat1622float2(p3);
    return w0.x * x0.x + w0.y * x0.y + w1.x * x0.z + w1.y * x0.w
         + w2.x * x1.x + w2.y * x1.y + w3.x * x1.z + w3.y * x1.w;
}

template <uint32_t NT>
__device__ __forceinline__ static void q4_block_sum8n(float *acc, float *tot_out) {
    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    __shared__ float ws[NT][8], wt[NT];
    #pragma unroll
    for (uint32_t t = 0; t < NT; t++) {
        float a = acc[t];
        for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
        if (lane == 0) ws[t][warp] = a;
    }
    __syncthreads();
    if (warp == 0) {
        #pragma unroll
        for (uint32_t t = 0; t < NT; t++) {
            float tot = (lane < 8u) ? ws[t][lane] : 0.0f;
            for (int o = 4; o > 0; o >>= 1) tot += __shfl_xor_sync(0xffffffffu, tot, o);
            if (lane == 0) wt[t] = tot;
        }
    }
    __syncthreads();
    #pragma unroll
    for (uint32_t t = 0; t < NT; t++) tot_out[t] = wt[t];
}

template <uint32_t NT>
__global__ static void q4_hc_down_inj_kernel(float *hc_mid, float *hc_inj,
                                               const __nv_bfloat16 *wdown, const float *winj,
                                               const float *hn, uint32_t in_dim,
                                               uint32_t lowrank, uint32_t n_hc) {
    const uint32_t r = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    const bool is_inj = (r >= lowrank);
    if (!is_inj) {
        const __nv_bfloat16 *wr = wdown + (uint64_t)r * in_dim;
        const uint32_t c0 = warp * 256u + lane * 8u;
        uint4 wpre[4];
        #pragma unroll
        for (uint32_t k = 0; k < 4u; k++) {
            const uint32_t c = c0 + k * 2048u;
            wpre[k] = (c < in_dim) ? __ldcs((const uint4 *)(wr + c)) : make_uint4(0u, 0u, 0u, 0u);
        }
        v41_pdl_wait();
        float acc[NT];
        #pragma unroll
        for (uint32_t t = 0; t < NT; t++) acc[t] = 0.0f;
        #pragma unroll
        for (uint32_t k = 0; k < 4u; k++) {
            const uint32_t c = c0 + k * 2048u;
            if (c < in_dim) {
                #pragma unroll
                for (uint32_t t = 0; t < NT; t++) acc[t] += q4_dot8_bf16_f32(wpre[k], hn + (uint64_t)t * in_dim + c);
            }
        }
        for (uint32_t c = c0 + 8192u; c < in_dim; c += 2048u) {
            const uint4 wv = __ldcs((const uint4 *)(wr + c));
            #pragma unroll
            for (uint32_t t = 0; t < NT; t++) acc[t] += q4_dot8_bf16_f32(wv, hn + (uint64_t)t * in_dim + c);
        }
        float tot[NT];
        q4_block_sum8n<NT>(acc, tot);
        if (tid == 0) {
            #pragma unroll
            for (uint32_t t = 0; t < NT; t++) {
                const float sx = v41_bf16r(v41_bf16r(tot[t]) / (float)n_hc);
                hc_mid[(uint64_t)t * lowrank + r] = v41_bf16r(sx / (1.0f + expf(-sx)));
            }
        }
    } else if (winj) {
        const uint32_t j = r - lowrank;
        const float *wr = winj + (uint64_t)j * in_dim;
        const uint32_t c0 = warp * 128u + lane * 4u;
        float4 fpre[4];
        #pragma unroll
        for (uint32_t k = 0; k < 4u; k++) {
            const uint32_t c = c0 + k * 1024u;
            fpre[k] = (c < in_dim) ? __ldcs((const float4 *)(wr + c)) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
        v41_pdl_wait();
        float acc[NT];
        #pragma unroll
        for (uint32_t t = 0; t < NT; t++) acc[t] = 0.0f;
        #pragma unroll
        for (uint32_t k = 0; k < 4u; k++) {
            const uint32_t c = c0 + k * 1024u;
            if (c < in_dim) {
                #pragma unroll
                for (uint32_t t = 0; t < NT; t++) {
                    const float4 xv = *(const float4 *)(hn + (uint64_t)t * in_dim + c);
                    acc[t] += fpre[k].x * xv.x + fpre[k].y * xv.y + fpre[k].z * xv.z + fpre[k].w * xv.w;
                }
            }
        }
        for (uint32_t c = c0 + 4096u; c < in_dim; c += 1024u) {
            const float4 wv = __ldcs((const float4 *)(wr + c));
            #pragma unroll
            for (uint32_t t = 0; t < NT; t++) {
                const float4 xv = *(const float4 *)(hn + (uint64_t)t * in_dim + c);
                acc[t] += wv.x * xv.x + wv.y * xv.y + wv.z * xv.z + wv.w * xv.w;
            }
        }
        float tot[NT];
        q4_block_sum8n<NT>(acc, tot);
        if (tid == 0) {
            #pragma unroll
            for (uint32_t t = 0; t < NT; t++) hc_inj[(uint64_t)t * n_hc + j] = tot[t];
        }
    }
}

template <uint32_t NT>
__global__ static void q4_hc_up_mix_kernel(float *x_out, const __nv_bfloat16 *wup,
                                           const float *hc_mid, const float *hn, uint32_t embd) {
    const uint32_t warp = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    const uint32_t d = blockIdx.x * 8u + warp;
    uint4 wc[4];
    #pragma unroll
    for (uint32_t c = 0; c < 4u; c++) {
        wc[c] = (d < embd) ? __ldcs((const uint4 *)(wup + (uint64_t)(c * embd + d) * 256u + lane * 8u))
                           : make_uint4(0u, 0u, 0u, 0u);
    }
    v41_pdl_wait();
    __shared__ __align__(16) float smid[NT][256];
    #pragma unroll
    for (uint32_t t = 0; t < NT; t++) smid[t][threadIdx.x] = hc_mid[(uint64_t)t * 256u + threadIdx.x];
    __syncthreads();
    if (d >= embd) return;
    float acc[NT];
    #pragma unroll
    for (uint32_t t = 0; t < NT; t++) acc[t] = 0.0f;
    #pragma unroll
    for (uint32_t c = 0; c < 4u; c++) {
        #pragma unroll
        for (uint32_t t = 0; t < NT; t++) {
            float dot = q4_dot8_bf16_f32(wc[c], smid[t] + lane * 8u);
            for (int o = 16; o > 0; o >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, o);
            if (lane == 0) {
                const float u = v41_bf16r(dot);
                const float mv = v41_bf16r(1.0f / (1.0f + expf(-u)));
                acc[t] += v41_bf16r(mv * hn[((uint64_t)t * 4u + c) * embd + d]);
            }
        }
    }
    if (lane == 0) {
        #pragma unroll
        for (uint32_t t = 0; t < NT; t++) x_out[(uint64_t)t * embd + d] = v41_bf16r(acc[t] * 0.25f);
    }
}

template <uint32_t NT>
__global__ static void q4_gdn_ab_bf16_kernel(float *out_a, float *out_b,
                                             const __nv_bfloat16 *wa, const __nv_bfloat16 *wb,
                                             const float *x, uint32_t in_dim, uint32_t oa, uint32_t ob) {
    const uint32_t r = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    const bool is_b = (r >= oa);
    const __nv_bfloat16 *wr = is_b ? (wb + (uint64_t)(r - oa) * in_dim) : (wa + (uint64_t)r * in_dim);
    const uint32_t c0 = warp * 256u + lane * 8u;
    uint4 wpre[4];
    #pragma unroll
    for (uint32_t k = 0; k < 4u; k++) {
        const uint32_t c = c0 + k * 2048u;
        wpre[k] = (c < in_dim) ? __ldcs((const uint4 *)(wr + c)) : make_uint4(0u, 0u, 0u, 0u);
    }
    v41_pdl_wait();
    float acc[NT];
    #pragma unroll
    for (uint32_t t = 0; t < NT; t++) acc[t] = 0.0f;
    #pragma unroll
    for (uint32_t k = 0; k < 4u; k++) {
        const uint32_t c = c0 + k * 2048u;
        if (c < in_dim) {
            #pragma unroll
            for (uint32_t t = 0; t < NT; t++) acc[t] += q4_dot8_bf16_f32(wpre[k], x + (uint64_t)t * in_dim + c);
        }
    }
    for (uint32_t c = c0 + 8192u; c < in_dim; c += 2048u) {
        const uint4 wv = __ldcs((const uint4 *)(wr + c));
        #pragma unroll
        for (uint32_t t = 0; t < NT; t++) acc[t] += q4_dot8_bf16_f32(wv, x + (uint64_t)t * in_dim + c);
    }
    float tot[NT];
    q4_block_sum8n<NT>(acc, tot);
    if (tid == 0) {
        #pragma unroll
        for (uint32_t t = 0; t < NT; t++) {
            float *dst = is_b ? (out_b + (uint64_t)t * ob + (r - oa)) : (out_a + (uint64_t)t * oa + r);
            dst[0] = v41_bf16r(tot[t]);
        }
    }
}

template <uint32_t NT>
__global__ static void q4_q4k_shexp_gu_swiglu_kernel(float *sh_h, const uint8_t *wg, const uint8_t *wu,
                                                     const float *x, uint32_t in_dim, uint32_t sff) {
    extern __shared__ uint4 q4_sh_w[];
    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    const uint32_t r0 = blockIdx.x * 4u, nblk = in_dim / V41_Q4K_BLK;
    const uint32_t nr = (sff - r0 < 4u) ? (sff - r0) : 4u;
    const uint32_t n16 = nr * nblk * (V41_Q4K_BYTES / 16u), half16 = 4u * nblk * (V41_Q4K_BYTES / 16u);
    const uint4 *sg = (const uint4 *)(wg + (uint64_t)r0 * nblk * V41_Q4K_BYTES);
    const uint4 *su = (const uint4 *)(wu + (uint64_t)r0 * nblk * V41_Q4K_BYTES);
    for (uint32_t i = tid; i < n16; i += blockDim.x) {
        q4_sh_w[i] = __ldcs(sg + i);
        q4_sh_w[half16 + i] = __ldcs(su + i);
    }
    v41_pdl_wait();
    __syncthreads();
    __shared__ float gu_red[4][2][NT];
    const uint32_t rloc = warp >> 1, is_up = warp & 1u;
    if (rloc < nr) {
        float acc[NT];
        #pragma unroll
        for (uint32_t t = 0; t < NT; t++) acc[t] = 0.0f;
        const uint8_t *wr = (const uint8_t *)(q4_sh_w + (is_up ? half16 : 0u)) + (uint64_t)rloc * nblk * V41_Q4K_BYTES;
        v41_q4k_rown_smem<NT>(wr, nblk, 1u, 0u, x, in_dim, acc);
        #pragma unroll
        for (uint32_t t = 0; t < NT; t++) {
            float a = acc[t];
            for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
            if (lane == 0) gu_red[rloc][is_up][t] = v41_bf16r(a);
        }
    }
    __syncthreads();
    if (tid < nr) {
        #pragma unroll
        for (uint32_t t = 0; t < NT; t++) {
            const float g = gu_red[tid][0][t], u = gu_red[tid][1][t];
            sh_h[(uint64_t)t * sff + r0 + tid] = v41_bf16r((g / (1.0f + expf(-g))) * u);
        }
    }
}

template <uint32_t NT>
__global__ static void q4_shexp_gate_add_bf16_kernel(float *moe_out, float *sh_o,
                                                    const __nv_bfloat16 *wg, const float *x, uint32_t embd) {
    const uint32_t tid = threadIdx.x;
    uint4 wpre[4];
    #pragma unroll
    for (uint32_t k = 0; k < 4u; k++) {
        const uint32_t c = (tid + k * 256u) * 8u;
        wpre[k] = (c < embd) ? __ldcs((const uint4 *)(wg + c)) : make_uint4(0u, 0u, 0u, 0u);
    }
    v41_pdl_wait();
    float acc[NT];
    #pragma unroll
    for (uint32_t t = 0; t < NT; t++) acc[t] = 0.0f;
    #pragma unroll
    for (uint32_t k = 0; k < 4u; k++) {
        const uint32_t c = (tid + k * 256u) * 8u;
        if (c < embd) {
            #pragma unroll
            for (uint32_t t = 0; t < NT; t++) acc[t] += q4_dot8_bf16_f32(wpre[k], x + (uint64_t)t * embd + c);
        }
    }
    for (uint32_t c = (tid + 1024u) * 8u; c < embd; c += 2048u) {
        const uint4 wv = __ldcs((const uint4 *)(wg + c));
        #pragma unroll
        for (uint32_t t = 0; t < NT; t++) acc[t] += q4_dot8_bf16_f32(wv, x + (uint64_t)t * embd + c);
    }
    float tot[NT];
    q4_block_sum8n<NT>(acc, tot);
    __shared__ float sg_sh[NT];
    if (tid == 0) {
        #pragma unroll
        for (uint32_t t = 0; t < NT; t++) sg_sh[t] = 1.0f / (1.0f + expf(-v41_bf16r(tot[t])));
    }
    __syncthreads();
    const uint32_t e4 = embd >> 2;
    for (uint32_t d4 = tid; d4 < e4; d4 += blockDim.x) {
        #pragma unroll
        for (uint32_t t = 0; t < NT; t++) {
            const float g = sg_sh[t];
            const uint64_t idx = (uint64_t)t * e4 + d4;
            const float4 sv = ((const float4 *)sh_o)[idx], mv = ((const float4 *)moe_out)[idx];
            const float4 res = make_float4(v41_bf16r(g * v41_bf16r(sv.x)), v41_bf16r(g * v41_bf16r(sv.y)),
                                           v41_bf16r(g * v41_bf16r(sv.z)), v41_bf16r(g * v41_bf16r(sv.w)));
            ((float4 *)sh_o)[idx] = res;
            ((float4 *)moe_out)[idx] = make_float4(v41_bf16r(mv.x + res.x), v41_bf16r(mv.y + res.y),
                                                    v41_bf16r(mv.z + res.z), v41_bf16r(mv.w + res.w));
        }
    }
}

template <uint32_t NT>
__global__ static void q4_bf16_gemv_round_kernel(float *out, const __nv_bfloat16 *w, const float *x,
                                                 uint32_t in_dim, uint32_t out_dim, uint32_t ksplit) {
    const uint32_t warp = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    const uint32_t rpb = 8u / ksplit, rloc = warp / ksplit, kpart = warp % ksplit;
    const uint32_t r = blockIdx.x * rpb + rloc;
    const __nv_bfloat16 *wr = w + (uint64_t)r * in_dim;
    const uint32_t c0 = kpart * 256u + lane * 8u, cst = ksplit * 256u;
    uint4 wpre[4];
    #pragma unroll
    for (uint32_t j = 0; j < 4u; j++) {
        wpre[j] = make_uint4(0u, 0u, 0u, 0u);
        if (r < out_dim && c0 + j * cst < in_dim) wpre[j] = __ldcs((const uint4 *)(wr + c0 + j * cst));
    }
    v41_pdl_wait();
    float acc[NT];
    #pragma unroll
    for (uint32_t t = 0; t < NT; t++) acc[t] = 0.0f;
    if (r < out_dim) {
        #pragma unroll
        for (uint32_t k = 0; k < 4u; k++) if (c0 + k * cst < in_dim) {
            #pragma unroll
            for (uint32_t t = 0; t < NT; t++) acc[t] += q4_dot8_bf16_f32(wpre[k], x + (uint64_t)t * in_dim + c0 + k * cst);
        }
        for (uint32_t c = c0 + 4u * cst; c < in_dim; c += cst) {
            const uint4 wv = __ldcs((const uint4 *)(wr + c));
            #pragma unroll
            for (uint32_t t = 0; t < NT; t++) acc[t] += q4_dot8_bf16_f32(wv, x + (uint64_t)t * in_dim + c);
        }
        #pragma unroll
        for (uint32_t t = 0; t < NT; t++) {
            for (int o = 16; o > 0; o >>= 1) acc[t] += __shfl_xor_sync(0xffffffffu, acc[t], o);
        }
    }
    __shared__ float red[8 * NT];
    if (ksplit > 1u) {
        if (lane == 0) {
            #pragma unroll
            for (uint32_t t = 0; t < NT; t++) red[warp * NT + t] = acc[t];
        }
        __syncthreads();
        if (kpart == 0 && lane == 0 && r < out_dim) {
            #pragma unroll
            for (uint32_t t = 0; t < NT; t++) {
                float v = 0.0f;
                for (uint32_t k = 0; k < ksplit; k++) v += red[(rloc * ksplit + k) * NT + t];
                out[(uint64_t)t * out_dim + r] = v41_bf16r(v);
            }
        }
    } else if (lane == 0 && r < out_dim) {
        #pragma unroll
        for (uint32_t t = 0; t < NT; t++) out[(uint64_t)t * out_dim + r] = v41_bf16r(acc[t]);
    }
}

#define Q4_DEC_SWITCH_NT(n_tok, CALL) \
    switch (n_tok) { \
        case 1u: CALL(1u); break; case 2u: CALL(2u); break; case 3u: CALL(3u); break; case 4u: CALL(4u); break; \
        case 5u: CALL(5u); break; case 6u: CALL(6u); break; case 7u: CALL(7u); break; case 8u: CALL(8u); break; \
        default: return 0; \
    }

int ds4_gpu_qwen4_hc_down_inj_tensor(ds4_gpu_tensor *hc_mid, ds4_gpu_tensor *hc_inj,
                                     const void *model_map, uint64_t model_size,
                                     uint64_t wdown_off, uint64_t winj_off,
                                     const ds4_gpu_tensor *hn, uint32_t in_dim,
                                     uint32_t lowrank, uint32_t n_hc, uint32_t n_tok) {
    if (!hc_mid || !hn || (in_dim % 256u) != 0u || lowrank == 0u || n_tok == 0u || n_tok > 8u) return 0;
    const uint64_t dwb = (uint64_t)lowrank * in_dim * 2u;
    if (wdown_off > model_size || dwb > model_size - wdown_off) return 0;
    const __nv_bfloat16 *wd = (const __nv_bfloat16 *)cuda_model_range_ptr(model_map, wdown_off, dwb, "q4 hcdown");
    const float *wi = NULL;
    if (!wd || ((uintptr_t)wd & 15u) != 0u) return 0;
    if (hc_inj) {
        const uint64_t iwb = (uint64_t)n_hc * in_dim * 4u;
        if (winj_off > model_size || iwb > model_size - winj_off) return 0;
        wi = (const float *)cuda_model_range_ptr(model_map, winj_off, iwb, "q4 hcinj");
        if (!wi || ((uintptr_t)wi & 15u) != 0u) return 0;
    }
    const uint32_t nb = lowrank + (wi ? n_hc : 0u);
    #define Q4_CALL_HCDOWN(NT) q4_hc_down_inj_kernel<NT><<<nb, 256u, 0, g_cur_stream>>>( \
        (float *)hc_mid->ptr, hc_inj ? (float *)hc_inj->ptr : NULL, wd, wi, (const float *)hn->ptr, in_dim, lowrank, n_hc)
    Q4_DEC_SWITCH_NT(n_tok, Q4_CALL_HCDOWN);
    #undef Q4_CALL_HCDOWN
    return cuda_ok(cudaGetLastError(), "q4 hc down inj");
}

int ds4_gpu_qwen4_hc_up_mix_tensor(ds4_gpu_tensor *x_out, const void *model_map, uint64_t model_size,
                                   uint64_t wup_off, const ds4_gpu_tensor *hc_mid,
                                   const ds4_gpu_tensor *hn, uint32_t embd, uint32_t n_tok) {
    if (!x_out || !hc_mid || !hn || (embd & 7u) != 0u || n_tok == 0u || n_tok > 8u) return 0;
    const __nv_bfloat16 *wu = (const __nv_bfloat16 *)cuda_model_range_ptr(model_map, wup_off, 4ull * embd * 256u * 2u, "q4 hcup");
    if (!wu || ((uintptr_t)wu & 15u) != 0u) return 0;
    const uint32_t nb = (embd + 7u) / 8u;
    #define Q4_CALL_HCUP(NT) q4_hc_up_mix_kernel<NT><<<nb, 256u, 0, g_cur_stream>>>( \
        (float *)x_out->ptr, wu, (const float *)hc_mid->ptr, (const float *)hn->ptr, embd)
    Q4_DEC_SWITCH_NT(n_tok, Q4_CALL_HCUP);
    #undef Q4_CALL_HCUP
    return cuda_ok(cudaGetLastError(), "q4 hc up mix");
}

int ds4_gpu_qwen4_gdn_ab_bf16_tensor(ds4_gpu_tensor *out_a, ds4_gpu_tensor *out_b,
                                     const void *model_map, uint64_t model_size,
                                     uint64_t wa_off, uint64_t wb_off,
                                     const ds4_gpu_tensor *x, uint32_t in_dim,
                                     uint32_t out_a_dim, uint32_t out_b_dim, uint32_t n_tok) {
    if (!out_a || !out_b || !x || (in_dim % 256u) != 0u || out_a_dim == 0u || out_b_dim == 0u || n_tok == 0u || n_tok > 8u) return 0;
    const __nv_bfloat16 *wa = (const __nv_bfloat16 *)cuda_model_range_ptr(model_map, wa_off, (uint64_t)out_a_dim * in_dim * 2u, "q4 gdn a");
    const __nv_bfloat16 *wb = (const __nv_bfloat16 *)cuda_model_range_ptr(model_map, wb_off, (uint64_t)out_b_dim * in_dim * 2u, "q4 gdn b");
    if (!wa || !wb || ((uintptr_t)wa & 15u) != 0u || ((uintptr_t)wb & 15u) != 0u) return 0;
    const uint32_t nb = out_a_dim + out_b_dim;
    #define Q4_CALL_GDNAB(NT) q4_gdn_ab_bf16_kernel<NT><<<nb, 256u, 0, g_cur_stream>>>( \
        (float *)out_a->ptr, (float *)out_b->ptr, wa, wb, (const float *)x->ptr, in_dim, out_a_dim, out_b_dim)
    Q4_DEC_SWITCH_NT(n_tok, Q4_CALL_GDNAB);
    #undef Q4_CALL_GDNAB
    return cuda_ok(cudaGetLastError(), "q4 gdn ab");
}

int ds4_gpu_qwen4_q4k_shexp_gu_swiglu_tensor(ds4_gpu_tensor *sh_h, const void *model_map, uint64_t model_size,
                                             uint64_t wg_off, uint64_t wu_off,
                                             const ds4_gpu_tensor *x, uint32_t in_dim, uint32_t sff, uint32_t n_tok) {
    if (!sh_h || !x || (in_dim % V41_Q4K_BLK) != 0u || sff == 0u || n_tok == 0u || n_tok > 8u) return 0;
    const uint64_t nb = in_dim / V41_Q4K_BLK, wb = (uint64_t)sff * nb * V41_Q4K_BYTES;
    if (nb == 0u || nb > 32u) return 0;
    if (wg_off > model_size || wb > model_size - wg_off || wu_off > model_size || wb > model_size - wu_off) return 0;
    const uint8_t *wg = (const uint8_t *)cuda_model_range_ptr(model_map, wg_off, wb, "q4 sh g");
    const uint8_t *wu = (const uint8_t *)cuda_model_range_ptr(model_map, wu_off, wb, "q4 sh u");
    if (!wg || !wu || ((uintptr_t)wg & 15u) != 0u || ((uintptr_t)wu & 15u) != 0u) return 0;
    const uint32_t smem = (uint32_t)(8u * nb * V41_Q4K_BYTES), gblk = (sff + 3u) / 4u;
    #define Q4_CALL_SHGU(NT) q4_q4k_shexp_gu_swiglu_kernel<NT><<<gblk, 256u, smem, g_cur_stream>>>( \
        (float *)sh_h->ptr, wg, wu, (const float *)x->ptr, in_dim, sff)
    Q4_DEC_SWITCH_NT(n_tok, Q4_CALL_SHGU);
    #undef Q4_CALL_SHGU
    return cuda_ok(cudaGetLastError(), "q4 shexp gu swiglu");
}

int ds4_gpu_qwen4_shexp_gate_add_bf16_tensor(ds4_gpu_tensor *moe_out, ds4_gpu_tensor *sh_o,
                                             const void *model_map, uint64_t model_size,
                                             uint64_t wgate_off, const ds4_gpu_tensor *x, uint32_t embd, uint32_t n_tok) {
    if (!moe_out || !sh_o || !x || (embd & 255u) != 0u || n_tok == 0u || n_tok > 8u) return 0;
    const __nv_bfloat16 *wg = (const __nv_bfloat16 *)cuda_model_range_ptr(model_map, wgate_off, (uint64_t)embd * 2u, "q4 sh gate");
    if (!wg || ((uintptr_t)wg & 15u) != 0u) return 0;
    #define Q4_CALL_SHGATE(NT) q4_shexp_gate_add_bf16_kernel<NT><<<1u, 256u, 0, g_cur_stream>>>( \
        (float *)moe_out->ptr, (float *)sh_o->ptr, wg, (const float *)x->ptr, embd)
    Q4_DEC_SWITCH_NT(n_tok, Q4_CALL_SHGATE);
    #undef Q4_CALL_SHGATE
    return cuda_ok(cudaGetLastError(), "q4 shexp gate add");
}

int ds4_gpu_qwen4_matmul_bf16_round_tensor(ds4_gpu_tensor *out, const void *model_map, uint64_t model_size,
                                           uint64_t w_off, uint64_t in_dim, uint64_t out_dim,
                                           const ds4_gpu_tensor *x, uint32_t n_tok) {
    if (!out || !x || (in_dim % 256u) != 0u || out_dim == 0u || n_tok == 0u || n_tok > 8u) return 0;
    const uint64_t wb = in_dim * out_dim * 2u;
    if (w_off > model_size || wb > model_size - w_off) return 0;
    const __nv_bfloat16 *w = (const __nv_bfloat16 *)cuda_model_range_ptr(model_map, w_off, wb, "q4 bf16r w");
    if (!w || ((uintptr_t)w & 15u) != 0u) return 0;
    uint32_t ksplit = 1u;
    while (ksplit < 8u && out_dim * ksplit < 32768u) ksplit <<= 1;
    const uint32_t nseg = (uint32_t)(in_dim / 256u);
    while (ksplit > 1u && ksplit > nseg) ksplit >>= 1;
    const uint32_t rpb = 8u / ksplit, nb = (uint32_t)((out_dim + rpb - 1u) / rpb);
    #define Q4_CALL_BF16R(NT) q4_bf16_gemv_round_kernel<NT><<<nb, 256u, 0, g_cur_stream>>>( \
        (float *)out->ptr, w, (const float *)x->ptr, (uint32_t)in_dim, (uint32_t)out_dim, ksplit)
    Q4_DEC_SWITCH_NT(n_tok, Q4_CALL_BF16R);
    #undef Q4_CALL_BF16R
    return cuda_ok(cudaGetLastError(), "q4 bf16r gemv");
}
#undef Q4_DEC_SWITCH_NT
