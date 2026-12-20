/* metal_qwen4_vq4.m — Metal launcher for Qwen4 DQVL v4 routed MoE experts. */
#import "metal_v41.h"
#include "metal_qwen4_args.h"
#include "young_gpu_qwen4.h"
#include "vq_fmt.h"

typedef struct {
    const uint8_t *bh;
    uint64_t bytes;
    uint32_t in, mid, out, ne, max_nc;
} q4_vq4_cache_ent;

static q4_vq4_cache_ent g_q4_vq4_cache[128];
static uint32_t g_q4_vq4_cache_n;
static v41_scratch g_q4_vq4_mid, g_q4_vq4_tmp, g_q4_vq4_h, g_q4_vq4_ys, g_q4_vq4_smeta;

static int q4_vq4_validate_cached(const uint8_t *bh, uint64_t blob_bytes, uint32_t IN, uint32_t MID,
                                  uint32_t OUT, uint32_t NE, q4_vq4_cache_ent *info) {
    for (uint32_t i = 0u; i < g_q4_vq4_cache_n; i++) {
        const q4_vq4_cache_ent *v = &g_q4_vq4_cache[i];
        if (v->bh == bh && v->bytes == blob_bytes && v->in == IN && v->mid == MID && v->out == OUT && v->ne == NE) {
            *info = *v;
            return 1;
        }
    }
    if (!ds4vq_blob_ok(bh, (size_t)blob_bytes) || ds4vq_blob_ver(bh) != 4u || ds4vq_blob_nexp(bh) != NE) return 0;
    uint32_t max_nc = 0u;
    for (uint32_t e = 0u; e < NE; e++) {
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
        }
    }
    const q4_vq4_cache_ent ent = { bh, blob_bytes, IN, MID, OUT, NE, max_nc };
    const uint32_t slot = (g_q4_vq4_cache_n < 128u) ? g_q4_vq4_cache_n++ : (uint32_t)(blob_bytes & 127u);
    g_q4_vq4_cache[slot] = ent;
    *info = ent;
    return 1;
}

static int q4_vq4_dispatch_pf_group(id<MTLBuffer> blob, id<MTLBuffer> h, id<MTLBuffer> ys, id<MTLBuffer> meta,
                                    id<MTLBuffer> perm, const ds4_gpu_tensor *x, id<MTLBuffer> gr,
                                    q4_vq4_args a, uint32_t IN, uint32_t MID, uint32_t OUT, uint32_t maxcnt) {
    if (g_v41_half_prefill && (IN % 32u) == 0u && (MID % 32u) == 0u && maxcnt > 0u) {
        for (uint32_t mode = 0u; mode < 3u; mode++) {
            q4_vq4_args am = a; am.mode = mode;
            const uint32_t rows = (mode == 2u) ? OUT : MID;
            v41_bind bm[] = { V41_A(am), V41_B(mode == 2u ? ys : h, 0), V41_B(blob, 0), V41_B(meta, 0), V41_B(perm, 0),
                              mode == 2u ? V41_B(h, 0) : V41_T(x), gr ? V41_B(gr, 0) : V41_T(NULL) };
            if (!v41_launch("kernel_q4_vq4_pf_mm", bm, 7, MTLSizeMake((maxcnt + 31u) / 32u, (rows + 63u) / 64u, a.n_act), MTLSizeMake(128, 1, 1))) return 0;
        }
        return 1;
    }
    v41_bind bg[] = { V41_A(a), V41_B(h, 0), V41_B(blob, 0), V41_B(meta, 0), V41_B(perm, 0), V41_T(x) };
    if (!v41_launch("kernel_q4_vq4_pf_gu_f32", bg, 6, MTLSizeMake((MID + 7u) / 8u, a.n_act, 1), MTLSizeMake(256, 1, 1))) return 0;
    v41_bind bd[] = { V41_A(a), V41_B(ys, 0), V41_B(blob, 0), V41_B(meta, 0), V41_B(h, 0), gr ? V41_B(gr, 0) : V41_T(NULL) };
    return v41_launch("kernel_q4_vq4_pf_dn_f32", bd, 6, MTLSizeMake((OUT + 7u) / 8u, a.n_act, 1), MTLSizeMake(256, 1, 1));
}

int ds4_gpu_qwen4_routed_moe_vq4_tensor(ds4_gpu_tensor *out, const void *model_map, uint64_t model_size,
                                        uint64_t blob_offset, uint64_t blob_bytes, uint32_t IN, uint32_t MID,
                                        uint32_t OUT, const ds4_gpu_tensor *sel, const ds4_gpu_tensor *w,
                                        uint32_t n_expert, uint32_t k_used, const ds4_gpu_tensor *x,
                                        uint32_t layer, uint32_t n_tok) {
    if (!out || !sel || !w || !x || !n_tok || !k_used || (IN & 3u) || (MID & 3u)) return 0;
    if (blob_offset > model_size || blob_bytes > model_size - blob_offset) return 0;
    const int tiered = ds4_metal_tier_layer_active(layer);
    uint64_t inner = 0;
    uint32_t max_nc = 0u;
    id<MTLBuffer> blob = nil;
    if (!tiered) {
        q4_vq4_cache_ent vinfo;
        const uint8_t *bh = (const uint8_t *)model_map + blob_offset;
        if (!q4_vq4_validate_cached(bh, blob_bytes, IN, MID, OUT, n_expert, &vinfo)) {
            fprintf(stderr, "ds4: [qwen4-metal] L%u DQVL v4 blob invalid\n", layer);
            return 0;
        }
        max_nc = vinfo.max_nc;
        blob = v41_model_buf(model_map, model_size, blob_offset, blob_bytes, &inner, "q4 vq4 blob");
        if (!blob) return 0;
    }
    id<MTLBuffer> gr = v41_gr_buf(layer);

    if (n_tok <= DS4_V41_GEMV_MAX_TOK && (!tiered || (uint64_t)n_tok * k_used <= ds4_metal_tier_max_batch())) {
        if (tiered && !ds4_metal_tier_prepare_decode(layer, sel, n_tok, k_used, &blob, &inner, &max_nc)) return 0;
        q4_vq4_args a = { inner, IN, MID, OUT, k_used, n_tok, 0u, gr ? 1u : 0u, 0u, max_nc, 0u };
        const uint64_t np = (uint64_t)n_tok * k_used;
        id<MTLBuffer> mid = v41_grow(&g_q4_vq4_mid, np * MID * 4u, "q4 vq4 dec mid");
        id<MTLBuffer> tmp = v41_grow(&g_q4_vq4_tmp, np * OUT * 4u, "q4 vq4 dec tmp");
        if (!mid || !tmp) return 0;
        v41_bind b1[] = { V41_A(a), V41_B(mid, 0), V41_B(blob, 0), V41_T(sel), V41_T(x) };
        if (!v41_launch("kernel_q4_vq4_dec_gu", b1, 5, MTLSizeMake((MID + 31u) / 32u, (NSUInteger)np, 1), MTLSizeMake(256, 1, 1))) return 0;
        v41_bind b2[] = { V41_A(a), V41_B(tmp, 0), V41_B(blob, 0), V41_T(sel), V41_B(mid, 0), gr ? V41_B(gr, 0) : V41_T(NULL) };
        if (!v41_launch("kernel_q4_vq4_dec_dn", b2, 6, MTLSizeMake((OUT + 63u) / 64u, (NSUInteger)np, 1), MTLSizeMake(256, 1, 1))) return 0;
        v41_bind b3[] = { V41_A(a), V41_T(out), V41_B(tmp, 0), V41_T(w) };
        return v41_launch("kernel_q4_vq4_dec_red", b3, 4, MTLSizeMake((OUT + 255u) / 256u, n_tok, 1), MTLSizeMake(256, 1, 1));
    }

    v41_vq_sort s;
    if (!v41_vq_sort_pairs(sel, n_tok, k_used, n_expert, &s)) return 0;
    if (s.nv == 0u) return v41_fill_u32(out, 0, (uint64_t)n_tok * OUT, 0u);
    id<MTLBuffer> h  = v41_grow(&g_q4_vq4_h, (uint64_t)s.nv * MID * 4u, "q4 vq4 pf h");
    id<MTLBuffer> ys = v41_grow(&g_q4_vq4_ys, (uint64_t)s.nv * OUT * 4u, "q4 vq4 pf ys");
    if (!h || !ys) return 0;

    if (!tiered) {
        q4_vq4_args a = { inner, IN, MID, OUT, k_used, n_tok, s.nact, gr ? 1u : 0u, 0u, max_nc, 0u };
        if (!q4_vq4_dispatch_pf_group(blob, h, ys, s.meta, s.perm, x, gr, a, IN, MID, OUT, s.maxcnt)) return 0;
    } else {
        const uint32_t *mh = (const uint32_t *)[s.meta contents];
        const uint32_t max_b = ds4_metal_tier_max_batch();
        if (max_b == 0u) return 0;
        if (s.nact <= max_b) {
            if (!ds4_metal_tier_prepare_prefill(layer, mh, mh + 2u * s.nact, s.nact, 0, &blob, &inner, &max_nc)) return 0;
            q4_vq4_args a = { inner, IN, MID, OUT, k_used, n_tok, s.nact, gr ? 1u : 0u, 0u, max_nc, 0u };
            if (!q4_vq4_dispatch_pf_group(blob, h, ys, s.meta, s.perm, x, gr, a, IN, MID, OUT, s.maxcnt)) return 0;
        } else {
            id<MTLBuffer> smeta = v41_grow(&g_q4_vq4_smeta, (uint64_t)max_b * 12u + 12u, "q4 vq4 sub meta");
            if (!smeta) return 0;
            uint32_t *sm = (uint32_t *)[smeta contents];
            for (uint32_t i0 = 0u; i0 < s.nact; i0 += max_b) {
                const uint32_t bn = (s.nact - i0 < max_b) ? (s.nact - i0) : max_b;
                if (!ds4_metal_tier_prepare_prefill(layer, mh + i0, mh + 2u * s.nact + i0, bn, i0 > 0u, &blob, &inner, &max_nc)) return 0;
                uint32_t bmax = 0u;
                for (uint32_t k = 0u; k < bn; k++) {
                    sm[k] = mh[i0 + k];
                    sm[bn + k] = mh[s.nact + i0 + k];
                    sm[2u * bn + k] = mh[2u * s.nact + i0 + k];
                    if (sm[2u * bn + k] > bmax) bmax = sm[2u * bn + k];
                }
                q4_vq4_args a = { inner, IN, MID, OUT, k_used, n_tok, bn, gr ? 1u : 0u, 0u, max_nc, 0u };
                if (!q4_vq4_dispatch_pf_group(blob, h, ys, smeta, s.perm, x, gr, a, IN, MID, OUT, bmax)) return 0;
            }
        }
    }

    q4_vq4_args ar = { inner, IN, MID, OUT, k_used, n_tok, s.nact, gr ? 1u : 0u, 0u, max_nc, 0u };
    v41_bind br[] = { V41_A(ar), V41_T(out), V41_B(ys, 0), V41_B(s.inv, 0), V41_T(w) };
    return v41_launch("kernel_q4_vq4_pf_red", br, 5, MTLSizeMake((OUT + 255u) / 256u, n_tok, 1), MTLSizeMake(256, 1, 1));
}
