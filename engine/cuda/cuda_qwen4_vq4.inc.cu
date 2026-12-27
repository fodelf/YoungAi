/* cuda_qwen4_vq4.inc.cu — Qwen4 DQVL v4 (dim=4 per-expert F16 cb) CUDA forward & shared helpers. */

__global__ static void q4_vq4_deq_bf16_kernel(__nv_bfloat16 *dst, const uint8_t *blob,
                                              uint32_t e, uint32_t which, uint32_t R, uint32_t C,
                                              const float *gov, int *bad) {
    const uint32_t nidx = C >> 2, tot = R * nidx, idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= tot) return;
    const q4_vq4_mat m = q4_vq4_open(blob, (int)e, (int)which, R, C, gov);
    if (!m.ok) { if (idx == 0) atomicExch(bad, 1); return; }
    const uint32_t r = idx / nidx, k = idx % nidx;
    const uint32_t code = q4_vq4_code(m, r, k);
    const float g = __half2float(m.gr[r]) * (m.gov ? m.gov[r] : 1.0f);
    const __half *c = m.cb + (size_t)code * 4u;
    __nv_bfloat16 *o = dst + (size_t)idx * 4u;
    #pragma unroll
    for (int d = 0; d < 4; d++) o[d] = __float2bfloat16(__half2float(c[d]) * g);
}

__global__ static void q4_vq4_f32_to_bf16_kernel(__nv_bfloat16 *dst, const float *src, uint64_t n) {
    const uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2bfloat16(src[i]);
}

__global__ static void q4_vq4_pf_swiglu_kernel(__nv_bfloat16 *ae, const float *hg, const float *hu, uint64_t n) {
    const uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const float g = v41_bf16r(hg[i]), u = v41_bf16r(hu[i]);
        const float act = v41_bf16r(g / (1.0f + expf(-g)));
        ae[i] = __float2bfloat16(act * u);
    }
}

__global__ static void q4_vq4_red_tokens_kernel(float *out, const float *o_all, const int32_t *inv,
                                                const float *rw, uint32_t n_tok, uint32_t K, uint32_t OUT) {
    const uint32_t t = blockIdx.x;
    if (t >= n_tok) return;
    if ((OUT & 3u) == 0u) {
        const uint32_t out4 = OUT >> 2;
        for (uint32_t d4 = threadIdx.x; d4 < out4; d4 += blockDim.x) {
            float4 tot = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            for (uint32_t k = 0; k < K; k++) {
                const uint64_t p = (uint64_t)t * K + k;
                const int32_t s = inv[p];
                if (s >= 0) {
                    const float w = rw[p];
                    const float4 v = ((const float4 *)(o_all + (uint64_t)s * OUT))[d4];
                    tot.x += w * v.x; tot.y += w * v.y; tot.z += w * v.z; tot.w += w * v.w;
                }
            }
            ((float4 *)(out + (uint64_t)t * OUT))[d4] = tot;
        }
        return;
    }
    for (uint32_t d = threadIdx.x; d < OUT; d += blockDim.x) {
        float tot = 0.0f;
        for (uint32_t k = 0; k < K; k++) {
            const uint64_t p = (uint64_t)t * K + k;
            const int32_t s = inv[p];
            if (s >= 0) tot += rw[p] * o_all[(uint64_t)s * OUT + d];
        }
        out[(uint64_t)t * OUT + d] = tot;
    }
}

/* Decode gate+up+SwiGLU: 8 warps x 4 rows/warp = 32 rows/block; outer row loop avoids spilling. */
__global__ static void q4_vq4_dec_gu_kernel(float *mid, const uint8_t *blob, const int32_t *sel,
                                            const float *x, uint32_t K, uint32_t IN, uint32_t MID) {
    const uint32_t pair = blockIdx.x, r_blk = blockIdx.y;
    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    const uint32_t r0 = r_blk * 32u + warp * 4u;
    if (pair >= K) return;
    const int32_t e = sel[pair];
    if (e < 0) {
        if (warp == 0) {
            const uint32_t r = r_blk * 32u + lane;
            if (r < MID) mid[(uint64_t)pair * MID + r] = 0.0f;
        }
        return;
    }
    const q4_vq4_mat mg = q4_vq4_open(blob, e, 0, MID, IN, NULL);
    const q4_vq4_mat mu = q4_vq4_open(blob, e, 1, MID, IN, NULL);
    extern __shared__ __align__(16) uint8_t dec_sh[];
    float *sx = (float *)dec_sh;
    for (uint32_t d4 = tid; d4 < (IN >> 2); d4 += blockDim.x) {
        const float4 v = ((const float4 *)x)[d4];
        ((float4 *)sx)[d4] = make_float4(v41_bf16r(v.x), v41_bf16r(v.y), v41_bf16r(v.z), v41_bf16r(v.w));
    }
    __half *sh_cb = (__half *)(dec_sh + IN * 4u);
    const __half *cg_p = mg.cb, *cu_p = mu.cb;
    if ((mg.cb == mu.cb && mg.nc <= 4096u) || (mg.cb != mu.cb && (uint32_t)mg.nc + (uint32_t)mu.nc <= 4096u)) {
        q4_vq4_copy_cb(sh_cb, mg.cb, mg.nc, tid);
        cg_p = sh_cb;
        if (mg.cb == mu.cb) {
            cu_p = sh_cb;
        } else {
            q4_vq4_copy_cb(sh_cb + mg.nc * 4u, mu.cb, mu.nc, tid);
            cu_p = sh_cb + mg.nc * 4u;
        }
    }
    __syncthreads();

    const uint32_t nidx = IN >> 2;
    for (uint32_t rr = 0; rr < 4u; rr++) {
        const uint32_t r = r0 + rr;
        if (r >= MID) break;
        float sg = 0.0f, su = 0.0f;
        for (uint32_t k = lane; k < nidx; k += 32u) {
            const float4 xq = ((const float4 *)sx)[k];
            const uint32_t cg = q4_vq4_code(mg, r, k), cu = q4_vq4_code(mu, r, k);
            const uint2 hg = ((const uint2 *)cg_p)[cg], hu = ((const uint2 *)cu_p)[cu];
            __half2 g0, g1, u0, u1;
            memcpy(&g0, &hg.x, 4); memcpy(&g1, &hg.y, 4);
            memcpy(&u0, &hu.x, 4); memcpy(&u1, &hu.y, 4);
            const float2 gf0 = __half22float2(g0), gf1 = __half22float2(g1);
            const float2 uf0 = __half22float2(u0), uf1 = __half22float2(u1);
            sg += xq.x * gf0.x + xq.y * gf0.y + xq.z * gf1.x + xq.w * gf1.y;
            su += xq.x * uf0.x + xq.y * uf0.y + xq.z * uf1.x + xq.w * uf1.y;
        }
        for (int o = 16; o > 0; o >>= 1) {
            sg += __shfl_xor_sync(0xffffffffu, sg, o);
            su += __shfl_xor_sync(0xffffffffu, su, o);
        }
        if (lane == 0) {
            const float gb = v41_bf16r(sg * __half2float(mg.gr[r]));
            const float ub = v41_bf16r(su * __half2float(mu.gr[r]));
            const float act = v41_bf16r(gb / (1.0f + expf(-gb)));
            mid[(uint64_t)pair * MID + r] = v41_bf16r(act * ub);
        }
    }
}

/* Decode down proj: 8 warps x 8 rows/warp = 64 rows/block; outer row loop avoids spilling. */
__global__ static void q4_vq4_dec_dn_kernel(float *tmp, const uint8_t *blob, const int32_t *sel,
                                            const float *mid, const float *gr_all,
                                            uint32_t K, uint32_t MID, uint32_t OUT) {
    const uint32_t pair = blockIdx.x, r_blk = blockIdx.y;
    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    const uint32_t r0 = r_blk * 64u + warp * 8u;
    if (pair >= K) return;
    const int32_t e = sel[pair];
    if (e < 0) {
        if (warp == 0) {
            for (uint32_t rr = lane; rr < 64u; rr += 32u) {
                const uint32_t r = r_blk * 64u + rr;
                if (r < OUT) tmp[(uint64_t)pair * OUT + r] = 0.0f;
            }
        }
        return;
    }
    const q4_vq4_mat md = q4_vq4_open(blob, e, 2, OUT, MID, gr_all ? gr_all + (size_t)e * OUT : NULL);
    extern __shared__ __align__(16) uint8_t dec_sh[];
    float *sm = (float *)dec_sh;
    const float4 *mr4 = (const float4 *)(mid + (uint64_t)pair * MID);
    for (uint32_t d4 = tid; d4 < (MID >> 2); d4 += blockDim.x) ((float4 *)sm)[d4] = mr4[d4];
    __half *sh_cb = (__half *)(dec_sh + MID * 4u);
    const __half *cd_p = md.cb;
    if (md.nc <= 4096u) {
        q4_vq4_copy_cb(sh_cb, md.cb, md.nc, tid);
        cd_p = sh_cb;
    }
    __syncthreads();

    const uint32_t nidx = MID >> 2;
    for (uint32_t rr = 0; rr < 8u; rr++) {
        const uint32_t r = r0 + rr;
        if (r >= OUT) break;
        float sd = 0.0f;
        for (uint32_t k = lane; k < nidx; k += 32u) {
            const float4 mv = ((const float4 *)sm)[k];
            const uint32_t cd = q4_vq4_code(md, r, k);
            const uint2 hd = ((const uint2 *)cd_p)[cd];
            __half2 d0, d1; memcpy(&d0, &hd.x, 4); memcpy(&d1, &hd.y, 4);
            const float2 df0 = __half22float2(d0), df1 = __half22float2(d1);
            sd += mv.x * df0.x + mv.y * df0.y + mv.z * df1.x + mv.w * df1.y;
        }
        for (int o = 16; o > 0; o >>= 1) sd += __shfl_xor_sync(0xffffffffu, sd, o);
        if (lane == 0) {
            const float g = __half2float(md.gr[r]) * (md.gov ? md.gov[r] : 1.0f);
            tmp[(uint64_t)pair * OUT + r] = sd * g;
        }
    }
}

__global__ static void q4_vq4_dec_red_kernel(float *out, const float *tmp, const float *rw, uint32_t K, uint32_t OUT) {
    v41_pdl_wait();
    if ((OUT & 3u) == 0u) {
        const uint32_t d4 = blockIdx.x * blockDim.x + threadIdx.x;
        if (d4 >= (OUT >> 2)) return;
        float4 tot = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (uint32_t k = 0; k < K; k++) {
            const float w = rw[k];
            const float4 v = ((const float4 *)(tmp + (uint64_t)k * OUT))[d4];
            tot.x += w * v.x; tot.y += w * v.y; tot.z += w * v.z; tot.w += w * v.w;
        }
        ((float4 *)out)[d4] = tot;
        return;
    }
    const uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= OUT) return;
    float tot = 0.0f;
    for (uint32_t k = 0; k < K; k++) tot += rw[k] * tmp[(uint64_t)k * OUT + d];
    out[d] = tot;
}

static v41_scratch g_q4vq4_w1, g_q4vq4_w3, g_q4vq4_w2, g_q4vq4_x, g_q4vq4_hg, g_q4vq4_hu, g_q4vq4_ae, g_q4vq4_o, g_q4vq4_inv, g_q4vq4_bad;
static v41_scratch g_q4vq4_cnt, g_q4vq4_off, g_q4vq4_cur, g_q4vq4_items, g_q4vq4_nv;
static const ds4_q4_vq4_cache_slot *g_q4vq4_cslot = NULL;
static int g_q4vq4_csave = 0;

void ds4_gpu_qwen4_vq4_cache_bind(const ds4_q4_vq4_cache_slot *slot, int save_mode) {
    g_q4vq4_cslot = slot;
    g_q4vq4_csave = slot ? save_mode : 0;
}

typedef struct {
    const uint8_t *bh;
    uint64_t bytes;
    uint32_t in, mid, out, ne, max_nc, uniform_nbit;
    int mma_ok, dec_stream_ok, same_cb_gu;
} q4_vq4_vcache_ent;

static q4_vq4_vcache_ent g_q4vq4_vcache[128];
static uint32_t g_q4vq4_vcache_n = 0;

static int q4_vq4_validate_cached(const uint8_t *bh, uint64_t blob_bytes, uint32_t IN, uint32_t MID,
                                  uint32_t OUT, uint32_t NE, q4_vq4_vcache_ent *info) {
    for (uint32_t i = 0; i < g_q4vq4_vcache_n; i++) {
        const q4_vq4_vcache_ent *v = &g_q4vq4_vcache[i];
        if (v->bh == bh && v->bytes == blob_bytes && v->in == IN && v->mid == MID && v->out == OUT && v->ne == NE) {
            *info = *v;
            return 1;
        }
    }
    if (!ds4vq_blob_ok(bh, (size_t)blob_bytes) || ds4vq_blob_ver(bh) != 4u || ds4vq_blob_nexp(bh) != NE) return 0;
    int can_mma = ((IN & 63u) == 0u && (MID & 63u) == 0u && (OUT & 63u) == 0u);
    int same_nbit = 1, same_cb_gu = 1, aligned4_all = 1;
    uint32_t max_nc = 0u, nbit0 = 0u;
    for (uint32_t e = 0; e < NE; e++) {
        uint64_t cb0 = 0;
        for (int w = 0; w < 3; w++) {
            const uint32_t rows = (w == 2) ? OUT : MID, cols = (w == 2) ? MID : IN;
            const uint64_t off = ds4vq_slot(bh, (int)e, w);
            if (!off || off + 32u > blob_bytes) return 0;
            const uint8_t *pay = bh + off;
            uint32_t mg, r32, c32, fl, nb; uint16_t d16, n16; uint64_t cbo;
            memcpy(&mg, pay, 4); memcpy(&d16, pay + 4, 2); memcpy(&n16, pay + 6, 2);
            memcpy(&r32, pay + 8, 4); memcpy(&c32, pay + 12, 4);
            memcpy(&fl, pay + 16, 4); memcpy(&nb, pay + 20, 4); memcpy(&cbo, pay + 24, 8);
            if (mg != DS4VQ_MAT4_MAGIC || d16 != 4u || r32 != rows || c32 != cols || fl != 0u ||
                nb < 8u || nb > 12u || (1u << nb) < (uint32_t)n16) return 0;
            if (cbo + (uint64_t)n16 * 8u > blob_bytes) return 0;
            const uint64_t brow = (((cols >> 2) * nb) + 7u) >> 3;
            if (off + 32u + (uint64_t)rows * (2u + brow) + 4u > blob_bytes) return 0;
            if ((uint32_t)n16 > max_nc) max_nc = (uint32_t)n16;
            if (e == 0u && w == 0) nbit0 = nb;
            else if (nb != nbit0) same_nbit = 0;
            if ((off & 3u) != 0u || (rows & 1u) != 0u || (brow & 3u) != 0u || (cbo & 7u) != 0u) aligned4_all = 0;
            if (n16 > 4096u || (cbo & 7u) != 0u) can_mma = 0;
            if (w == 0) cb0 = cbo;
            else if (w == 1 && cbo != cb0) { can_mma = 0; same_cb_gu = 0; }
        }
    }
    const int dec_stream_ok = same_nbit && same_cb_gu && aligned4_all &&
                              (nbit0 == 9u || nbit0 == 10u) && max_nc > 0u && max_nc <= 4096u &&
                              ((IN & 127u) == 0u) && ((MID & 127u) == 0u) && ((OUT & 127u) == 0u);
    const q4_vq4_vcache_ent ent = {bh, blob_bytes, IN, MID, OUT, NE, max_nc, same_nbit ? nbit0 : 0u,
                                   can_mma, dec_stream_ok, same_cb_gu};
    const uint32_t slot = (g_q4vq4_vcache_n < 128u) ? g_q4vq4_vcache_n++ : (uint32_t)(blob_bytes & 127u);
    g_q4vq4_vcache[slot] = ent;
    *info = ent;
    return 1;
}

static int q4_vq4_sort_pairs(const int32_t *sel_d, uint32_t npair, uint32_t NE, cudaStream_t cs,
                             int32_t *list_h, int32_t *inv_h, uint32_t *cnt_h, uint32_t *off_h, uint32_t *nv_out) {
    int32_t *sel_h = (int32_t *)malloc((size_t)npair * 4u);
    if (!sel_h) return 0;
    if (cudaMemcpyAsync(sel_h, sel_d, (size_t)npair * 4u, cudaMemcpyDeviceToHost, cs) != cudaSuccess ||
        cudaStreamSynchronize(cs) != cudaSuccess) { free(sel_h); return 0; }
    memset(cnt_h, 0, (size_t)(NE + 1u) * 4u);
    for (uint32_t p = 0; p < npair; p++) {
        if (sel_h[p] >= 0 && (uint32_t)sel_h[p] < NE) cnt_h[sel_h[p]]++;
        inv_h[p] = -1;
    }
    off_h[0] = 0u;
    for (uint32_t e = 0; e < NE; e++) off_h[e + 1u] = off_h[e] + cnt_h[e];
    uint32_t *cur = (uint32_t *)malloc((size_t)NE * 4u);
    if (!cur) { free(sel_h); return 0; }
    memcpy(cur, off_h, (size_t)NE * 4u);
    for (uint32_t p = 0; p < npair; p++) {
        if (sel_h[p] >= 0 && (uint32_t)sel_h[p] < NE) {
            const uint32_t pos = cur[sel_h[p]]++;
            list_h[pos] = (int32_t)p;
            inv_h[p] = (int32_t)pos;
        }
    }
    free(cur); free(sel_h);
    *nv_out = off_h[NE];
    return 1;
}

int ds4_gpu_qwen4_routed_moe_vq4_tensor(ds4_gpu_tensor *out, const void *model_map, uint64_t model_size,
                                        uint64_t blob_offset, uint64_t blob_bytes, uint32_t IN, uint32_t MID,
                                        uint32_t OUT, const ds4_gpu_tensor *sel, const ds4_gpu_tensor *w,
                                        uint32_t n_expert, uint32_t k_used, const ds4_gpu_tensor *x,
                                        uint32_t layer, uint32_t n_tok) {
    if (!out || !sel || !w || !x || n_tok == 0 || (IN & 3u) || (MID & 3u)) return 0;
    if (blob_offset > model_size || blob_bytes > model_size - blob_offset) return 0;
    q4_vq4_vcache_ent vinfo;
    const uint8_t *bh = (const uint8_t *)model_map + blob_offset;
    if (!q4_vq4_validate_cached(bh, blob_bytes, IN, MID, OUT, n_expert, &vinfo)) return 0;
    const int mma_ok = vinfo.mma_ok;
    const uint8_t *blob = (const uint8_t *)cuda_model_range_ptr(model_map, blob_offset, blob_bytes, "q4 vq4 blob");
    if (!blob) return 0;
    const float *gr_all = (layer < 64u) ? g_v41_gr[layer] : NULL;
    cudaStream_t cs = g_cur_stream ? g_cur_stream : cudaStreamPerThread;

    if (n_tok == 1u) {
        g_vqp_last_tok = 0;
        float *mid = (float *)v41_grow(&g_q4vq4_hg, (uint64_t)k_used * MID * 4u, "q4 vq4 dec mid");
        float *tmp = (float *)v41_grow(&g_q4vq4_o, (uint64_t)k_used * OUT * 4u, "q4 vq4 dec tmp");
        if (!mid || !tmp) return 0;
        if (vinfo.dec_stream_ok && (((uintptr_t)blob & 3u) == 0u)) {
            const uint32_t cb_b = vinfo.max_nc * 8u;
            const uint32_t sh_gu = IN * 2u + cb_b, sh_dn = MID * 2u + cb_b;
            uint16_t *mid16 = (uint16_t *)mid;
            if (vinfo.uniform_nbit == 9u) {
                q4_vq4_dec_gu_stream_kernel<9><<<dim3(k_used, (MID + 31u) / 32u), 512u, sh_gu, cs>>>(
                    mid16, blob, (const int32_t *)sel->ptr, (const float *)x->ptr, k_used, IN, MID);
                if (!cuda_ok(cudaGetLastError(), "q4 vq4 dec gu9")) return 0;
                q4_vq4_dec_dn_stream_kernel<9><<<dim3(k_used, (OUT + 127u) / 128u), 512u, sh_dn, cs>>>(
                    tmp, blob, (const int32_t *)sel->ptr, mid16, gr_all, k_used, MID, OUT);
                if (!cuda_ok(cudaGetLastError(), "q4 vq4 dec dn9")) return 0;
            } else {
                q4_vq4_dec_gu_stream_kernel<10><<<dim3(k_used, (MID + 31u) / 32u), 512u, sh_gu, cs>>>(
                    mid16, blob, (const int32_t *)sel->ptr, (const float *)x->ptr, k_used, IN, MID);
                if (!cuda_ok(cudaGetLastError(), "q4 vq4 dec gu10")) return 0;
                q4_vq4_dec_dn_stream_kernel<10><<<dim3(k_used, (OUT + 127u) / 128u), 512u, sh_dn, cs>>>(
                    tmp, blob, (const int32_t *)sel->ptr, mid16, gr_all, k_used, MID, OUT);
                if (!cuda_ok(cudaGetLastError(), "q4 vq4 dec dn10")) return 0;
            }
        } else {
            const uint32_t nc_gu = vinfo.same_cb_gu ? vinfo.max_nc : (2u * vinfo.max_nc <= 4096u ? 2u * vinfo.max_nc : 4096u);
            const uint32_t nc_dn = (vinfo.max_nc <= 4096u) ? vinfo.max_nc : 4096u;
            const uint32_t sh_gu = IN * 4u + nc_gu * 8u, sh_dn = MID * 4u + nc_dn * 8u;
            q4_vq4_dec_gu_kernel<<<dim3(k_used, (MID + 31u) / 32u), 256u, sh_gu, cs>>>(
                mid, blob, (const int32_t *)sel->ptr, (const float *)x->ptr, k_used, IN, MID);
            if (!cuda_ok(cudaGetLastError(), "q4 vq4 dec gu")) return 0;
            q4_vq4_dec_dn_kernel<<<dim3(k_used, (OUT + 63u) / 64u), 256u, sh_dn, cs>>>(
                tmp, blob, (const int32_t *)sel->ptr, mid, gr_all, k_used, MID, OUT);
            if (!cuda_ok(cudaGetLastError(), "q4 vq4 dec dn")) return 0;
        }
        const uint32_t n_red = (OUT & 3u) ? ((OUT + 255u) / 256u) : (((OUT >> 2) + 255u) / 256u);
        q4_vq4_dec_red_kernel<<<n_red, 256u, 0, cs>>>((float *)out->ptr, tmp, (const float *)w->ptr, k_used, OUT);
        return cuda_ok(cudaGetLastError(), "q4 vq4 dec red");
    }

    const uint32_t npair = n_tok * k_used;
    if (n_tok >= 2u && n_tok <= DS4_V41_GEMV_MAX_TOK && vinfo.dec_stream_ok && (((uintptr_t)blob & 3u) == 0u) && npair <= 64u) {
        g_vqp_last_tok = 0;
        uint16_t *mid16 = (uint16_t *)v41_grow(&g_q4vq4_hg, (uint64_t)npair * MID * 2u, "q4 vq4 dec mid");
        float *tmp = (float *)v41_grow(&g_q4vq4_o, (uint64_t)npair * OUT * 4u, "q4 vq4 dec tmp");
        if (ds4_gpu_qwen4_routed_moe_vq4_verify_dispatch((float *)out->ptr, mid16, tmp, blob, (const int32_t *)sel->ptr,
                (const float *)w->ptr, (const float *)x->ptr, gr_all, vinfo.uniform_nbit, vinfo.max_nc,
                n_expert, k_used, IN, MID, OUT, n_tok, cs)) return 1;
    }
    if (mma_ok) {
        const uint32_t max_items = (npair < n_expert + (npair >> 6) + 1u) ? npair : (n_expert + (npair >> 6) + 1u);
        const int save_c = (g_q4vq4_cslot && g_q4vq4_csave && n_tok > DS4_V41_GEMV_MAX_TOK);
        uint32_t *dcnt = (uint32_t *)v41_grow(&g_q4vq4_cnt, (uint64_t)n_expert * 4u, "q4 vq4 cnt");
        uint32_t *doff = (uint32_t *)v41_grow(&g_q4vq4_off, (uint64_t)n_expert * 4u, "q4 vq4 off");
        uint32_t *dcur = (uint32_t *)v41_grow(&g_q4vq4_cur, (uint64_t)n_expert * 4u, "q4 vq4 cur");
        uint32_t *dnv  = save_c ? (uint32_t *)g_q4vq4_cslot->nv->ptr
                                : (uint32_t *)v41_grow(&g_q4vq4_nv, 8u, "q4 vq4 nv");
        q4_vq4_item *ditems = save_c ? (q4_vq4_item *)g_q4vq4_cslot->items->ptr
                                     : (q4_vq4_item *)v41_grow(&g_q4vq4_items, (uint64_t)max_items * sizeof(q4_vq4_item), "q4 vq4 items");
        int32_t *dlist = save_c ? (int32_t *)g_q4vq4_cslot->list->ptr
                                : (int32_t *)v41_grow(&g_bwd_inverse, (uint64_t)npair * 4u, "q4 vq4 list");
        if (!dcnt || !doff || !dcur || !dnv || !ditems || !dlist) return 0;
        if (!vqp_grow((void **)&g_vqp.ys, &g_vqp.ys_cap, (uint64_t)npair * OUT, sizeof(float), "q4 vq4 ys")) return 0;
        int32_t *dinv = save_c ? (int32_t *)g_q4vq4_cslot->inv->ptr : NULL;
        if (!dinv) {
            if (!vqp_grow((void **)&g_vqp.inv, &g_vqp.inv_cap, (uint64_t)npair, sizeof(int32_t), "q4 vq4 inv")) return 0;
            dinv = g_vqp.inv;
        }
        __nv_bfloat16 *dXa = (__nv_bfloat16 *)v41_grow(&g_q4vq4_x, (uint64_t)npair * IN * 2u, "q4 vq4 x");
        __nv_bfloat16 *dAe = (__nv_bfloat16 *)v41_grow(&g_q4vq4_ae, (uint64_t)npair * MID * 2u, "q4 vq4 ae");
        if (!dXa || !dAe) return 0;
        if (cudaMemsetAsync(dcnt, 0, (size_t)n_expert * 4u, cs) != cudaSuccess) return 0;
        q4_vq4_count_kernel<<<(npair + 255u) / 256u, 256u, 0, cs>>>(dcnt, (const int32_t *)sel->ptr, npair, n_expert);
        q4_vq4_scan_items_kernel<<<1u, 256u, 0, cs>>>(dcnt, doff, dcur, ditems, dnv, dnv + 1u, n_expert);
        q4_vq4_scatter_kernel<<<(npair + 255u) / 256u, 256u, 0, cs>>>(dlist, dinv, dcur, (const int32_t *)sel->ptr, npair, n_expert);
        q4_vq4_gather_x_bf16_kernel<<<npair, 256u, 0, cs>>>(dXa, (const float *)x->ptr, dlist, dnv, k_used, IN);
        q4_vq4_mma_gu_kernel<<<dim3(max_items, MID >> 6), 256u, 49152u, cs>>>(
            dAe, save_c ? (__nv_bfloat16 *)g_q4vq4_cslot->hg16->ptr : NULL,
            save_c ? (__nv_bfloat16 *)g_q4vq4_cslot->hu16->ptr : NULL,
            blob, ditems, dnv + 1u, dXa, IN, MID);
        const uint32_t dn_mb = ((OUT & 255u) == 0u) ? 256u : (((OUT & 127u) == 0u) ? 128u : 64u);
        q4_vq4_mma_dn_kernel<<<dim3(max_items, OUT / dn_mb), 256u, 49152u, cs>>>(
            g_vqp.ys, save_c ? (__nv_bfloat16 *)g_q4vq4_cslot->oa16->ptr : NULL,
            blob, ditems, dnv + 1u, dAe, gr_all, MID, OUT, dn_mb);
        q4_vq4_red_tokens_kernel<<<n_tok, 256u, 0, cs>>>((float *)out->ptr, g_vqp.ys, dinv, (const float *)w->ptr, n_tok, k_used, OUT);
        if (!cuda_ok(cudaGetLastError(), "q4 vq4 mma pf")) { g_vqp_last_tok = 0; return 0; }
        g_vqp_last_tok = n_tok; g_vqp_last_used = k_used; g_vqp_last_out = OUT;
        return 1;
    }

    if (!g_cublas_ready) { g_vqp_last_tok = 0; return 0; }
    int32_t *list_h = (int32_t *)malloc((size_t)npair * 4u), *inv_h = (int32_t *)malloc((size_t)npair * 4u);
    uint32_t *cnt_h = (uint32_t *)malloc((size_t)(n_expert + 1u) * 4u), *off_h = (uint32_t *)malloc((size_t)(n_expert + 1u) * 4u);
    int *bad = (int *)v41_grow(&g_q4vq4_bad, 4u, "q4 vq4 bad");
    uint32_t nv = 0;
    int ok = bad && list_h && inv_h && cnt_h && off_h && cudaMemsetAsync(bad, 0, 4u, cs) == cudaSuccess &&
             q4_vq4_sort_pairs((const int32_t *)sel->ptr, npair, n_expert, cs, list_h, inv_h, cnt_h, off_h, &nv);
    if (ok && nv == 0u) {
        g_vqp_last_tok = 0; free(list_h); free(inv_h); free(cnt_h); free(off_h);
        return cudaMemsetAsync(out->ptr, 0, (size_t)n_tok * OUT * 4u, cs) == cudaSuccess;
    }
    int32_t *dlist = ok ? (int32_t *)v41_grow(&g_bwd_inverse, (uint64_t)nv * 4u, "q4 vq4 list") : NULL;
    ok = ok && vqp_grow((void **)&g_vqp.inv, &g_vqp.inv_cap, (uint64_t)npair, sizeof(int32_t), "q4 vq4 inv") &&
               vqp_grow((void **)&g_vqp.ys, &g_vqp.ys_cap, (uint64_t)nv * OUT, sizeof(float), "q4 vq4 ys");
    __nv_bfloat16 *dW1 = ok ? (__nv_bfloat16 *)v41_grow(&g_q4vq4_w1, (uint64_t)MID * IN * 2u, "q4 vq4 w1") : NULL;
    __nv_bfloat16 *dW3 = ok ? (__nv_bfloat16 *)v41_grow(&g_q4vq4_w3, (uint64_t)MID * IN * 2u, "q4 vq4 w3") : NULL;
    __nv_bfloat16 *dW2 = ok ? (__nv_bfloat16 *)v41_grow(&g_q4vq4_w2, (uint64_t)OUT * MID * 2u, "q4 vq4 w2") : NULL;
    __nv_bfloat16 *dXa = ok ? (__nv_bfloat16 *)v41_grow(&g_q4vq4_x, (uint64_t)nv * IN * 2u, "q4 vq4 x") : NULL;
    float *dHg = ok ? (float *)v41_grow(&g_q4vq4_hg, (uint64_t)nv * MID * 4u, "q4 vq4 hg") : NULL;
    float *dHu = ok ? (float *)v41_grow(&g_q4vq4_hu, (uint64_t)nv * MID * 4u, "q4 vq4 hu") : NULL;
    __nv_bfloat16 *dAe = ok ? (__nv_bfloat16 *)v41_grow(&g_q4vq4_ae, (uint64_t)nv * MID * 2u, "q4 vq4 ae") : NULL;
    ok = ok && dlist && dW1 && dW3 && dW2 && dXa && dHg && dHu && dAe &&
         cudaMemcpyAsync(dlist, list_h, (size_t)nv * 4u, cudaMemcpyHostToDevice, cs) == cudaSuccess &&
         cudaMemcpyAsync(g_vqp.inv, inv_h, (size_t)npair * 4u, cudaMemcpyHostToDevice, cs) == cudaSuccess;
    if (ok) {
        bwd_gather_bf16_kernel<<<nv, 256u, 0, cs>>>(dXa, (const float *)x->ptr, dlist, k_used, IN, NULL);
        ok = cuda_ok(cudaGetLastError(), "q4 vq4 gather x");
    }
    (void)cublasSetStream(g_cublas, cs);
    const float one = 1.0f, zero = 0.0f;
    const uint32_t n13 = (MID * (IN >> 2) + 255u) / 256u, n2 = (OUT * (MID >> 2) + 255u) / 256u;
    for (uint32_t e = 0; e < n_expert && ok; e++) {
        const uint32_t c = cnt_h[e];
        if (!c) continue;
        const uint64_t o0 = off_h[e];
        q4_vq4_deq_bf16_kernel<<<n13, 256u, 0, cs>>>(dW1, blob, e, 0u, MID, IN, NULL, bad);
        q4_vq4_deq_bf16_kernel<<<n13, 256u, 0, cs>>>(dW3, blob, e, 1u, MID, IN, NULL, bad);
        q4_vq4_deq_bf16_kernel<<<n2, 256u, 0, cs>>>(dW2, blob, e, 2u, OUT, MID, gr_all ? gr_all + (size_t)e * OUT : NULL, bad);
        ok = cuda_ok(cudaGetLastError(), "q4 vq4 deq") &&
             cublas_ok(cublasGemmEx(g_cublas, CUBLAS_OP_T, CUBLAS_OP_N, (int)MID, (int)c, (int)IN, &one,
                                    dW1, CUDA_R_16BF, (int)IN, dXa + o0 * IN, CUDA_R_16BF, (int)IN, &zero,
                                    dHg + o0 * MID, CUDA_R_32F, (int)MID, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT), "q4 vq4 w1") &&
             cublas_ok(cublasGemmEx(g_cublas, CUBLAS_OP_T, CUBLAS_OP_N, (int)MID, (int)c, (int)IN, &one,
                                    dW3, CUDA_R_16BF, (int)IN, dXa + o0 * IN, CUDA_R_16BF, (int)IN, &zero,
                                    dHu + o0 * MID, CUDA_R_32F, (int)MID, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT), "q4 vq4 w3");
        if (ok) {
            q4_vq4_pf_swiglu_kernel<<<(unsigned)(((uint64_t)c * MID + 255u) / 256u), 256u, 0, cs>>>(
                dAe + o0 * MID, dHg + o0 * MID, dHu + o0 * MID, (uint64_t)c * MID);
            ok = cuda_ok(cudaGetLastError(), "q4 vq4 swiglu") &&
                 cublas_ok(cublasGemmEx(g_cublas, CUBLAS_OP_T, CUBLAS_OP_N, (int)OUT, (int)c, (int)MID, &one,
                                        dW2, CUDA_R_16BF, (int)MID, dAe + o0 * MID, CUDA_R_16BF, (int)MID, &zero,
                                        g_vqp.ys + o0 * OUT, CUDA_R_32F, (int)OUT, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT), "q4 vq4 w2");
        }
    }
    if (ok) {
        q4_vq4_red_tokens_kernel<<<n_tok, 256u, 0, cs>>>((float *)out->ptr, g_vqp.ys, g_vqp.inv, (const float *)w->ptr, n_tok, k_used, OUT);
        ok = cuda_ok(cudaGetLastError(), "q4 vq4 reduce");
    }
    if (ok) { g_vqp_last_tok = n_tok; g_vqp_last_used = k_used; g_vqp_last_out = OUT; }
    else g_vqp_last_tok = 0;
    free(list_h); free(inv_h); free(cnt_h); free(off_h);
    return ok;
}

static int ds4_gpu_qwen4_vq4_scratch_prepare(void) {
    return v41_grow(&g_q4vq4_hg, 64ull * 512u * 4u, "q4 vq4 dec mid") != NULL &&
           v41_grow(&g_q4vq4_o, 64ull * 2048u * 4u, "q4 vq4 dec tmp") != NULL &&
           ds4_gpu_qwen4_vq4_verify_prepare();
}

int ds4_gpu_qwen4_graph_scratch_prepare(uint32_t max_pos) {
    return ds4_gpu_qwen4_attn_scratch_prepare(max_pos) &&
           ds4_gpu_qwen4_gdn_scratch_prepare() &&
           ds4_gpu_qwen4_vq4_scratch_prepare();
}
