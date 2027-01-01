/* metal_qwen4.m — Metal launchers for Qwen4-35B-A3B forward and MTP primitives. */
#import "metal_v41.h"
#include "metal_qwen4_args.h"
#include "young_gpu_qwen4.h"

#define Q4_MAX_LAYERS  64u
#define Q4_MAX_EXPERTS 512u

static __strong id<MTLBuffer> g_q4_rb_dev[Q4_MAX_LAYERS];
static uint8_t g_q4_rb_on[Q4_MAX_LAYERS];
static v41_scratch g_q4_gdn_oraw, g_q4_attn_pacc, g_q4_attn_pmax, g_q4_attn_psum, g_q4_am_parts;
static ds4_gpu_tensor *g_q4_hcmix_t, *g_q4_shg_t, *g_q4_shu_t, *g_q4_shs_t;
static uint64_t g_q4_hcmix_cap, g_q4_shg_cap, g_q4_shu_cap, g_q4_shs_cap;
static ds4_gpu_tensor *g_q4_aa_T, *g_q4_rt_T, *g_q4_ex_T;
static uint64_t g_q4_aa_T_cap, g_q4_rt_T_cap, g_q4_ex_T_cap;

static ds4_gpu_tensor *q4_grow_t(ds4_gpu_tensor **slot, uint64_t *cap, uint64_t need) {
    if (*slot && *cap >= need) return *slot;
    ds4_gpu_tensor_free(*slot);
    *slot = ds4_gpu_tensor_alloc(need);
    *cap = *slot ? need : 0u;
    return *slot;
}
uint64_t ds4_metal_qwen4_scratch_bytes(void) {
    return g_q4_hcmix_cap + g_q4_shg_cap + g_q4_shu_cap + g_q4_shs_cap +
           g_q4_aa_T_cap + g_q4_rt_T_cap + g_q4_ex_T_cap;
}
uint64_t ds4_metal_qwen4_scratch_release(void) {
    const uint64_t freed = ds4_metal_qwen4_scratch_bytes();
    ds4_gpu_tensor_free(g_q4_hcmix_t); g_q4_hcmix_t = NULL; g_q4_hcmix_cap = 0u;
    ds4_gpu_tensor_free(g_q4_shg_t);   g_q4_shg_t = NULL;   g_q4_shg_cap = 0u;
    ds4_gpu_tensor_free(g_q4_shu_t);   g_q4_shu_t = NULL;   g_q4_shu_cap = 0u;
    ds4_gpu_tensor_free(g_q4_shs_t);   g_q4_shs_t = NULL;   g_q4_shs_cap = 0u;
    ds4_gpu_tensor_free(g_q4_aa_T);    g_q4_aa_T = NULL;    g_q4_aa_T_cap = 0u;
    ds4_gpu_tensor_free(g_q4_rt_T);    g_q4_rt_T = NULL;    g_q4_rt_T_cap = 0u;
    ds4_gpu_tensor_free(g_q4_ex_T);    g_q4_ex_T = NULL;    g_q4_ex_T_cap = 0u;
    return freed;
}

static int q4_bf16_matmul_round(ds4_gpu_tensor *out, const void *model_map, uint64_t model_size,
                                uint64_t w_off, uint64_t in_dim, uint64_t out_dim,
                                const ds4_gpu_tensor *x, uint32_t n_tok) {
    if (!out || !x || !in_dim || !out_dim || !n_tok) return 0;
    if (n_tok <= DS4_V41_GEMV_MAX_TOK) {
        return v41_gemv(model_map, model_size, V41_WT_BF16, w_off, in_dim, out_dim, x, (uint32_t)in_dim,
                        out, (uint32_t)out_dim, n_tok, 1u, 0, 0, 0, 1, NULL, "q4 bf16r gemv");
    }
    return v41_wgemm(model_map, model_size, V41_WT_BF16, w_off, 0u, n_tok, (uint32_t)out_dim, (uint32_t)in_dim,
                     x, (uint32_t)in_dim, out, (uint32_t)out_dim, 1u, 0, 0, 0, 0, 1, "q4 bf16r gemm");
}

int ds4_gpu_qwen4_embed_bf16_tensor(ds4_gpu_tensor *out, const ds4_gpu_tensor *tokens, const void *model_map,
                                    uint64_t model_size, uint64_t weight_offset, uint64_t n_vocab, uint32_t n_tok, uint64_t dim) {
    if (!out || !tokens || !n_tok || !dim || !n_vocab) return 0;
    const uint64_t wbytes = n_vocab * dim * 2u;
    uint64_t inner = 0;
    id<MTLBuffer> wb = v41_model_buf(model_map, model_size, weight_offset, wbytes, &inner, "q4 embed bf16");
    if (!wb) return 0;
    q4_k_args a = {0}; a.off0 = inner; a.u0 = n_tok; a.u1 = (uint32_t)dim; a.u2 = (uint32_t)n_vocab;
    v41_bind b[] = { V41_A(a), V41_T(out), V41_T(tokens), V41_B(wb, 0) };
    return v41_launch_1d("kernel_q4_embed_bf16", b, 4, (uint64_t)n_tok * dim);
}

int ds4_gpu_qwen4_group_rmsnorm_tensor(ds4_gpu_tensor *out, const ds4_gpu_tensor *x, const void *model_map,
                                       uint64_t model_size, uint64_t weight_offset, uint32_t n_groups,
                                       uint32_t group_dim, uint32_t n_tok, float eps, int round_bf16) {
    if (!out || !x || !n_tok || !n_groups || !group_dim) return 0;
    const uint64_t wbytes = (uint64_t)n_groups * group_dim * 4u;
    uint64_t inner = 0;
    id<MTLBuffer> wb = v41_model_buf(model_map, model_size, weight_offset, wbytes, &inner, "q4 grprms");
    if (!wb) return 0;
    const uint32_t nth = group_dim < 256u ? 128u : 256u;
    q4_k_args a = {0}; a.off0 = inner; a.u0 = n_groups; a.u1 = group_dim; a.u2 = round_bf16 ? 1u : 0u; a.f0 = eps;
    v41_bind b[] = { V41_A(a), V41_T(out), V41_T(x), V41_B(wb, 0) };
    return v41_launch("kernel_q4_group_rmsnorm", b, 4, MTLSizeMake((uint64_t)n_tok * n_groups, 1, 1), MTLSizeMake(nth, 1, 1));
}

int ds4_gpu_qwen4_hc_silu_div_tensor(ds4_gpu_tensor *mid, uint64_t n, float div) {
    if (!mid || n == 0 || div == 0.0f) return 0;
    q4_k_args a = {0}; a.off0 = n; a.f0 = 1.0f / div;
    v41_bind b[] = { V41_A(a), V41_T(mid) };
    return v41_launch_1d("kernel_q4_hc_silu_div", b, 2, n);
}

int ds4_gpu_qwen4_hc_mix_tensor(ds4_gpu_tensor *x_out, const ds4_gpu_tensor *hn, const ds4_gpu_tensor *up_logits,
                                uint32_t n_hc, uint32_t embd, uint32_t n_tok) {
    if (!x_out || !hn || !up_logits || !n_tok || !n_hc || !embd) return 0;
    q4_k_args a = {0}; a.u0 = n_hc; a.u1 = embd; a.u2 = n_tok;
    v41_bind b[] = { V41_A(a), V41_T(x_out), V41_T(hn), V41_T(up_logits) };
    return v41_launch_1d("kernel_q4_hc_mix", b, 4, (uint64_t)n_tok * embd);
}

int ds4_gpu_qwen4_hc_inject_tensor(ds4_gpu_tensor *hc, const ds4_gpu_tensor *inj_raw, const ds4_gpu_tensor *sub,
                                   uint32_t n_hc, uint32_t embd, uint32_t n_tok) {
    if (!hc || !inj_raw || !sub || !n_tok || !n_hc || !embd) return 0;
    q4_k_args a = {0}; a.u0 = n_hc; a.u1 = embd; a.u2 = n_tok;
    v41_bind b[] = { V41_A(a), V41_T(hc), V41_T(inj_raw), V41_T(sub) };
    return v41_launch_1d("kernel_q4_hc_inject", b, 4, (uint64_t)n_tok * n_hc * embd);
}

int ds4_gpu_qwen4_ple_gate_tensor(ds4_gpu_tensor *gv, const ds4_gpu_tensor *kn, const ds4_gpu_tensor *qn,
                                  const ds4_gpu_tensor *val, uint32_t n_hc, uint32_t embd, uint32_t n_tok) {
    if (!gv || !kn || !qn || !val || !n_tok || !n_hc || !embd) return 0;
    q4_k_args a = {0}; a.u0 = n_hc; a.u1 = embd;
    v41_bind b[] = { V41_A(a), V41_T(gv), V41_T(kn), V41_T(qn), V41_T(val) };
    return v41_launch("kernel_q4_ple_gate", b, 5, MTLSizeMake(n_tok, n_hc, 1), MTLSizeMake(256, 1, 1));
}

static int q4_hist_shift(ds4_gpu_tensor *hist, const ds4_gpu_tensor *src, uint32_t hlen, uint32_t ch, uint32_t n_tok) {
    q4_k_args a = {0};
    a.u0 = ch; a.u1 = hlen; a.u2 = n_tok;
    v41_bind b[] = { V41_A(a), V41_T(hist), V41_T(src) };
    if (n_tok < hlen) return v41_launch_1d("kernel_q4_conv_hist_shift_small", b, 3, ch);
    return v41_launch_1d("kernel_q4_conv_hist_shift", b, 3, (uint64_t)hlen * ch);
}

int ds4_gpu_qwen4_ple_conv_add_tensor(ds4_gpu_tensor *hc, ds4_gpu_tensor *hist,
                                      const ds4_gpu_tensor *gvn, const ds4_gpu_tensor *gv,
                                      const void *model_map, uint64_t model_size,
                                      uint64_t conv_w_off, uint32_t ch, uint32_t dilation,
                                      uint32_t kernel, uint32_t n_tok) {
    if (!hc || !hist || !gvn || !gv || !n_tok || !kernel || !ch) return 0;
    const uint32_t hlen = (kernel - 1u) * dilation;
    if (hlen > 16u) return 0;
    uint64_t inner = 0;
    id<MTLBuffer> wb = v41_model_buf(model_map, model_size, conv_w_off, (uint64_t)ch * kernel * 4u, &inner, "q4 ple conv");
    if (!wb) return 0;
    q4_k_args a = {0};
    a.off0 = inner; a.u0 = ch; a.u1 = dilation; a.u2 = kernel; a.u3 = n_tok;
    v41_bind b[] = { V41_A(a), V41_T(hc), V41_T(hist), V41_T(gvn), V41_T(gv), V41_B(wb, 0) };
    if (!v41_launch_1d("kernel_q4_ple_conv_add", b, 6, (uint64_t)n_tok * ch)) return 0;
    return hlen ? q4_hist_shift(hist, gvn, hlen, ch, n_tok) : 1;
}

int ds4_gpu_qwen4_gdn_conv_silu_tensor(ds4_gpu_tensor *out, ds4_gpu_tensor *hist,
                                       const ds4_gpu_tensor *in_qkv, const void *model_map,
                                       uint64_t model_size, uint64_t conv_w_off,
                                       uint32_t ch, uint32_t kernel, uint32_t n_tok) {
    if (!out || !hist || !in_qkv || !n_tok || !kernel || !ch) return 0;
    const uint32_t hlen = kernel - 1u;
    if (hlen > 16u) return 0;
    uint64_t inner = 0;
    id<MTLBuffer> wb = v41_model_buf(model_map, model_size, conv_w_off, (uint64_t)ch * kernel * 4u, &inner, "q4 gdn conv");
    if (!wb) return 0;
    q4_k_args a = {0};
    a.off0 = inner; a.u0 = ch; a.u2 = kernel; a.u3 = n_tok;
    v41_bind b[] = { V41_A(a), V41_T(out), V41_T(hist), V41_T(in_qkv), V41_B(wb, 0) };
    if (!v41_launch_1d("kernel_q4_gdn_conv_silu", b, 5, (uint64_t)n_tok * ch)) return 0;
    return hlen ? q4_hist_shift(hist, in_qkv, hlen, ch, n_tok) : 1;
}

int ds4_gpu_qwen4_gdn_step_verify_tensor(ds4_gpu_tensor *out, const ds4_gpu_tensor *S_in,
                                          ds4_gpu_tensor *S_out, ds4_gpu_tensor *save_qkv,
                                          ds4_gpu_tensor *save_a, ds4_gpu_tensor *save_b,
                                          const ds4_gpu_tensor *qkv_c, const ds4_gpu_tensor *a_raw,
                                          const ds4_gpu_tensor *b_raw, const ds4_gpu_tensor *z_gate,
                                          const void *model_map, uint64_t model_size,
                                          uint64_t a_off, uint64_t dt_off, uint64_t norm_off,
                                          uint32_t n_tok, float eps) {
    if (!out || !S_in || !S_out || !qkv_c || !a_raw || !b_raw || !z_gate || !n_tok) return 0;
    uint64_t ia = 0, idt = 0, inw = 0;
    id<MTLBuffer> aw = v41_model_buf(model_map, model_size, a_off, 128u, &ia, "q4 gdn a");
    id<MTLBuffer> dt = v41_model_buf(model_map, model_size, dt_off, 128u, &idt, "q4 gdn dt");
    id<MTLBuffer> nw = v41_model_buf(model_map, model_size, norm_off, 512u, &inw, "q4 gdn norm");
    id<MTLBuffer> oraw = v41_grow(&g_q4_gdn_oraw, (uint64_t)n_tok * 4096u * 4u, "q4 gdn oraw");
    if (!aw || !dt || !nw || !oraw) return 0;
    q4_k_args a = {0};
    a.off0 = ia; a.off1 = idt; a.off2 = inw; a.u0 = n_tok; a.u1 = 1u | (save_qkv ? 2u : 0u); a.f0 = eps;
    v41_bind b1[] = { V41_A(a), V41_B(oraw, 0), V41_T(S_out), V41_T(S_in), V41_T(save_qkv),
                      V41_T(save_a), V41_T(save_b), V41_T(qkv_c), V41_T(a_raw), V41_T(b_raw),
                      V41_B(aw, 0), V41_B(dt, 0) };
    if (!v41_launch("kernel_q4_gdn_step_n", b1, 12, MTLSizeMake(4, 32, 1), MTLSizeMake(32, 1, 1))) return 0;
    v41_bind b2[] = { V41_A(a), V41_T(out), V41_B(oraw, 0), V41_T(z_gate), V41_B(nw, 0) };
    return v41_launch("kernel_q4_gdn_norm_gate_n", b2, 5, MTLSizeMake(32, n_tok, 1), MTLSizeMake(128, 1, 1));
}

int ds4_gpu_qwen4_gdn_step_tensor(ds4_gpu_tensor *out, ds4_gpu_tensor *S_state,
                                  const ds4_gpu_tensor *qkv_c, const ds4_gpu_tensor *a_raw,
                                  const ds4_gpu_tensor *b_raw, const ds4_gpu_tensor *z_gate,
                                  const void *model_map, uint64_t model_size,
                                  uint64_t a_off, uint64_t dt_off, uint64_t norm_off,
                                  uint32_t n_tok, float eps) {
    return ds4_gpu_qwen4_gdn_step_verify_tensor(out, S_state, S_state, NULL, NULL, NULL,
        qkv_c, a_raw, b_raw, z_gate, model_map, model_size, a_off, dt_off, norm_off, n_tok, eps);
}

int ds4_gpu_qwen4_gdn_replay_tensor(ds4_gpu_tensor *S_out, const ds4_gpu_tensor *S_in,
                                      const ds4_gpu_tensor *save_qkv, const ds4_gpu_tensor *save_a,
                                      const ds4_gpu_tensor *save_b, const void *model_map,
                                      uint64_t model_size, uint64_t a_off, uint64_t dt_off,
                                      uint32_t accept, float eps) {
    if (!S_out || !S_in || !save_qkv || !save_a || !save_b || !accept || accept > 10u) return 0;
    uint64_t ia = 0, idt = 0;
    id<MTLBuffer> aw = v41_model_buf(model_map, model_size, a_off, 128u, &ia, "q4 gdn a");
    id<MTLBuffer> dt = v41_model_buf(model_map, model_size, dt_off, 128u, &idt, "q4 gdn dt");
    if (!aw || !dt) return 0;
    q4_k_args a = {0};
    a.off0 = ia; a.off1 = idt; a.u0 = accept; a.u1 = 0u; a.f0 = eps;
    v41_bind b[] = { V41_A(a), V41_T(NULL), V41_T(S_out), V41_T(S_in), V41_T(NULL),
                     V41_T(NULL), V41_T(NULL), V41_T(save_qkv), V41_T(save_a), V41_T(save_b),
                     V41_B(aw, 0), V41_B(dt, 0) };
    return v41_launch("kernel_q4_gdn_step_n", b, 12, MTLSizeMake(4, 32, 1), MTLSizeMake(32, 1, 1));
}

int ds4_gpu_qwen4_qkv_prep_tensor(ds4_gpu_tensor *q, ds4_gpu_tensor *g,
                                  ds4_gpu_tensor *kc, ds4_gpu_tensor *vc,
                                  const ds4_gpu_tensor *qg_in, const ds4_gpu_tensor *k_in,
                                  const ds4_gpu_tensor *v_in, const void *model_map,
                                  uint64_t model_size, uint64_t qn_off, uint64_t kn_off,
                                  uint32_t n_tok, uint32_t pos0, const ds4_gpu_tensor *pos_dev,
                                  uint32_t n_head, uint32_t n_kv, uint32_t head_dim, uint32_t n_rot,
                                  float rope_theta, float eps, const ds4_q4_mrope *mrope) {
    if (!q || !g || !kc || !vc || !qg_in || !k_in || !v_in || !n_tok || !head_dim || head_dim > 256u) return 0;
    uint64_t iqn = 0, ikn = 0;
    id<MTLBuffer> qb = v41_model_buf(model_map, model_size, qn_off, (uint64_t)head_dim * 4u, &iqn, "q4 qnorm");
    id<MTLBuffer> kb = v41_model_buf(model_map, model_size, kn_off, (uint64_t)head_dim * 4u, &ikn, "q4 knorm");
    if (!qb || !kb) return 0;
    q4_qsa_args a = {0};
    a.qn_off = iqn; a.kn_off = ikn; a.n_tok = n_tok; a.pos0 = pos0; a.n_head = n_head;
    a.n_kv = n_kv; a.head_dim = head_dim; a.n_rot = n_rot; a.has_pos_dev = pos_dev ? 1u : 0u;
    a.rope_theta = rope_theta; a.eps = eps; a.mrope_len = mrope ? mrope->len : 0u;
    a.has_mrope = (mrope && mrope->pos_dev && mrope->len) ? 1u : 0u; a.rope_delta = mrope ? mrope->delta : 0;
    v41_bind b[] = { V41_A(a), V41_T(q), V41_T(g), V41_T(kc), V41_T(vc), V41_T(qg_in), V41_T(k_in),
                     V41_T(v_in), V41_T(pos_dev), V41_B(qb, 0), V41_B(kb, 0), V41_T(mrope ? mrope->pos_dev : NULL) };
    return v41_launch("kernel_q4_qkv_prep", b, 12, MTLSizeMake(n_tok, n_head + n_kv, 1), MTLSizeMake(head_dim, 1, 1));
}

int ds4_gpu_qwen4_indexer_prep_verify_tensor(ds4_gpu_tensor *iq, ds4_gpu_tensor *ikc, ds4_gpu_tensor *ik_rem,
    ds4_gpu_tensor *ik_rem_save, const ds4_gpu_tensor *iq_in, const ds4_gpu_tensor *ik_in, const void *model_map,
    uint64_t model_size, uint64_t iqn_off, uint64_t ikn_off, uint32_t n_tok, uint32_t pos0,
    const ds4_gpu_tensor *pos_dev, uint32_t idx_heads, uint32_t idx_dim, uint32_t ratio, uint32_t n_rot,
    float rope_theta, float eps, const ds4_q4_mrope *mrope) {
    if (!iq || !ikc || !ik_rem || !iq_in || !ik_in || !n_tok || !idx_dim || idx_dim > 128u) return 0;
    uint64_t iiq = 0, iik = 0;
    id<MTLBuffer> qb = v41_model_buf(model_map, model_size, iqn_off, (uint64_t)idx_dim * 4u, &iiq, "q4 iqnorm");
    id<MTLBuffer> kb = v41_model_buf(model_map, model_size, ikn_off, (uint64_t)idx_dim * 4u, &iik, "q4 iknorm");
    if (!qb || !kb) return 0;
    q4_qsa_args a = {0};
    a.qn_off = iiq; a.kn_off = iik; a.n_tok = n_tok; a.pos0 = pos0; a.idx_heads = idx_heads;
    a.idx_dim = idx_dim; a.ratio = ratio; a.n_rot = n_rot; a.has_pos_dev = pos_dev ? 1u : 0u;
    a.has_save = ik_rem_save ? 1u : 0u; a.rope_theta = rope_theta; a.eps = eps;
    a.has_mrope = (mrope && mrope->pos_dev && mrope->len) ? 1u : 0u;
    a.mrope_len = mrope ? mrope->len : 0u; a.rope_delta = mrope ? mrope->delta : 0;
    const ds4_gpu_tensor *mp = mrope ? mrope->pos_dev : NULL;
    v41_bind bq[] = { V41_A(a), V41_T(iq), V41_T(iq_in), V41_T(pos_dev), V41_B(qb, 0), V41_T(mp) };
    if (!v41_launch("kernel_q4_idx_q_prep", bq, 6, MTLSizeMake(n_tok, idx_heads, 1), MTLSizeMake(idx_dim, 1, 1))) return 0;
    if (n_tok <= 10u && (pos_dev || ik_rem_save)) {
        v41_bind bs[] = { V41_A(a), V41_T(ikc), V41_T(ik_rem), V41_T(ik_rem_save), V41_T(ik_in), V41_T(pos_dev), V41_B(kb, 0), V41_T(mp) };
        return v41_launch("kernel_q4_idx_k_step_n", bs, 8, MTLSizeMake(1, 1, 1), MTLSizeMake(idx_dim, 1, 1));
    }
    const uint32_t pos1 = pos0 + n_tok, g_first = pos0 / ratio, g_last = pos1 / ratio;
    a.g_first = g_first; a.tail_start = g_last * ratio; a.pos1 = pos1;
    if (g_last > g_first) {
        v41_bind bg[] = { V41_A(a), V41_T(ikc), V41_T(ik_in), V41_T(ik_rem), V41_B(kb, 0), V41_T(mp) };
        if (!v41_launch("kernel_q4_idx_k_group", bg, 6, MTLSizeMake(g_last - g_first, 1, 1), MTLSizeMake(idx_dim, 1, 1))) return 0;
    }
    if (a.tail_start < pos1) {
        v41_bind br[] = { V41_A(a), V41_T(ik_rem), V41_T(ik_in) };
        if (!v41_launch("kernel_q4_idx_k_save_rem", br, 3, MTLSizeMake(pos1 - a.tail_start, 1, 1), MTLSizeMake(idx_dim, 1, 1))) return 0;
    }
    return 1;
}

int ds4_gpu_qwen4_indexer_prep_tensor(ds4_gpu_tensor *iq, ds4_gpu_tensor *ikc, ds4_gpu_tensor *ik_rem,
    const ds4_gpu_tensor *iq_in, const ds4_gpu_tensor *ik_in, const void *model_map, uint64_t model_size,
    uint64_t iqn_off, uint64_t ikn_off, uint32_t n_tok, uint32_t pos0, const ds4_gpu_tensor *pos_dev,
    uint32_t idx_heads, uint32_t idx_dim, uint32_t ratio, uint32_t n_rot, float rope_theta, float eps,
    const ds4_q4_mrope *mrope) {
    return ds4_gpu_qwen4_indexer_prep_verify_tensor(iq, ikc, ik_rem, NULL, iq_in, ik_in, model_map, model_size,
        iqn_off, ikn_off, n_tok, pos0, pos_dev, idx_heads, idx_dim, ratio, n_rot, rope_theta, eps, mrope);
}

static int q4_qsa_attn_dispatch(ds4_gpu_tensor *out, const ds4_gpu_tensor *topk, const ds4_gpu_tensor *q,
                                const ds4_gpu_tensor *kc, const ds4_gpu_tensor *vc, const ds4_gpu_tensor *gate,
                                uint32_t n_tok, uint32_t pos0, const ds4_gpu_tensor *pos_dev, uint32_t pos_cap,
                                uint32_t n_head, uint32_t n_kv, uint32_t head_dim, uint32_t ratio,
                                uint32_t ng_budget) {
    q4_qsa_args a = {0};
    a.n_tok = n_tok; a.pos0 = pos0; a.n_head = n_head; a.n_kv = n_kv; a.head_dim = head_dim;
    a.ratio = ratio; a.ng_budget = ng_budget; a.has_pos_dev = pos_dev ? 1u : 0u;
    if (head_dim == 256u && n_head == 16u && n_kv == 2u) {
        if (n_tok <= 10u) {
            const uint32_t ng_cap = (pos_cap + 1u) / ratio;
            const uint32_t mk = (ng_cap <= ng_budget) ? (pos_cap + 1u) : (ng_budget * ratio + ratio);
            const uint32_t n_seg = (mk + 63u) / 64u;
            const uint64_t rows = (uint64_t)n_tok * n_head * n_seg;
            id<MTLBuffer> pa = v41_grow(&g_q4_attn_pacc, rows * 256u * 4u, "q4 attn pacc");
            id<MTLBuffer> pm = v41_grow(&g_q4_attn_pmax, rows * 4u, "q4 attn pmax");
            id<MTLBuffer> ps = v41_grow(&g_q4_attn_psum, rows * 4u, "q4 attn psum");
            if (!pa || !pm || !ps) return 0;
            a.n_seg = n_seg;
            v41_bind b1[] = { V41_A(a), V41_B(pa, 0), V41_B(pm, 0), V41_B(ps, 0), V41_T(q), V41_T(kc), V41_T(vc), V41_T(topk), V41_T(pos_dev) };
            if (!v41_launch("kernel_q4_qsa_dec_split_n", b1, 9, MTLSizeMake(n_seg, n_kv, n_tok), MTLSizeMake(256, 1, 1))) return 0;
            v41_bind b2[] = { V41_A(a), V41_T(out), V41_B(pa, 0), V41_B(pm, 0), V41_B(ps, 0), V41_T(gate) };
            return v41_launch("kernel_q4_qsa_dec_merge_n", b2, 6, MTLSizeMake(n_head, n_tok, 1), MTLSizeMake(256, 1, 1));
        }
        if (!pos_dev) {
            v41_bind bp[] = { V41_A(a), V41_T(out), V41_T(q), V41_T(kc), V41_T(vc), V41_T(gate), V41_T(topk) };
            return v41_launch("kernel_q4_qsa_prefill_gqa", bp, 7, MTLSizeMake(n_tok, n_kv, 1), MTLSizeMake(256, 1, 1));
        }
    }
    v41_bind bg[] = { V41_A(a), V41_T(out), V41_T(q), V41_T(kc), V41_T(vc), V41_T(gate), V41_T(topk), V41_T(pos_dev) };
    return v41_launch("kernel_q4_qsa_attn_gen", bg, 8, MTLSizeMake(n_head, n_tok, 1), MTLSizeMake(head_dim, 1, 1));
}

int ds4_gpu_qwen4_qsa_attn_tensor(ds4_gpu_tensor *out, ds4_gpu_tensor *scores, ds4_gpu_tensor *topk,
                                  const ds4_gpu_tensor *q, const ds4_gpu_tensor *iq, const ds4_gpu_tensor *kc,
                                  const ds4_gpu_tensor *vc, const ds4_gpu_tensor *ikc, const ds4_gpu_tensor *gate,
                                  uint32_t n_tok, uint32_t pos0, const ds4_gpu_tensor *pos_dev, uint32_t pos_cap,
                                  uint32_t n_head, uint32_t n_kv, uint32_t head_dim, uint32_t idx_heads,
                                  uint32_t idx_dim, uint32_t ratio, uint32_t ng_budget) {
    if (!out || !scores || !topk || !q || !iq || !kc || !vc || !ikc || !gate || !n_tok) return 0;
    const uint32_t ng_max = (uint32_t)(ds4_gpu_tensor_bytes(scores) / ((uint64_t)n_tok * 4u));
    const uint32_t p_lim = pos_dev ? pos_cap : (pos0 + n_tok - 1u);
    if ((p_lim + 1u) / ratio > ng_budget) {
        q4_qsa_args a = {0};
        a.n_tok = n_tok; a.pos0 = pos0; a.idx_heads = idx_heads; a.idx_dim = idx_dim;
        a.ratio = ratio; a.ng_budget = ng_budget; a.ng_max = ng_max; a.has_pos_dev = pos_dev ? 1u : 0u;
        if (idx_dim == 128u && idx_heads <= 8u) {
            const uint32_t ng_grid = (p_lim + 1u) / ratio;
            v41_bind b1[] = { V41_A(a), V41_T(scores), V41_T(iq), V41_T(ikc), V41_T(pos_dev) };
            if (!v41_launch("kernel_q4_idx_score_fast", b1, 5, MTLSizeMake((ng_grid + 7u) / 8u, n_tok, 1), MTLSizeMake(256, 1, 1))) return 0;
            v41_bind b2[] = { V41_A(a), V41_T(topk), V41_T(scores), V41_T(pos_dev) };
            if (!v41_launch("kernel_q4_idx_topk_fast", b2, 4, MTLSizeMake(n_tok, 1, 1), MTLSizeMake(256, 1, 1))) return 0;
        } else {
            v41_bind bs[] = { V41_A(a), V41_T(topk), V41_T(scores), V41_T(iq), V41_T(ikc), V41_T(pos_dev) };
            if (!v41_launch("kernel_q4_idx_select", bs, 6, MTLSizeMake(n_tok, 1, 1), MTLSizeMake(256, 1, 1))) return 0;
        }
    }
    return q4_qsa_attn_dispatch(out, topk, q, kc, vc, gate, n_tok, pos0, pos_dev, p_lim, n_head, n_kv, head_dim, ratio, ng_budget);
}

int ds4_gpu_qwen4_qsa_attn_fixed_tensor(ds4_gpu_tensor *out, const ds4_gpu_tensor *topk, const ds4_gpu_tensor *q,
                                        const ds4_gpu_tensor *kc, const ds4_gpu_tensor *vc, const ds4_gpu_tensor *gate,
                                        uint32_t n_tok, uint32_t pos0, const ds4_gpu_tensor *pos_dev, uint32_t pos_cap,
                                        uint32_t n_head, uint32_t n_kv, uint32_t head_dim, uint32_t ratio, uint32_t ng_budget) {
    if (!out || !topk || !q || !kc || !vc || !gate || !n_tok) return 0;
    const uint32_t p_lim = pos_dev ? pos_cap : (pos0 + n_tok - 1u);
    return q4_qsa_attn_dispatch(out, topk, q, kc, vc, gate, n_tok, pos0, pos_dev, p_lim, n_head, n_kv, head_dim, ratio, ng_budget);
}

int ds4_gpu_qwen4_graph_scratch_prepare(uint32_t max_pos) { (void)max_pos; return 1; }

int ds4_gpu_qwen4_set_rb_override(uint32_t layer, const float *host_delta, uint32_t n_expert) {
    if (layer == UINT32_MAX || !host_delta) {
        for (uint32_t il = 0u; il < Q4_MAX_LAYERS; il++) g_q4_rb_on[il] = 0;
        return 1;
    }
    if (layer >= Q4_MAX_LAYERS || !n_expert || n_expert > Q4_MAX_EXPERTS) return 0;
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!g_q4_rb_dev[layer]) {
        g_q4_rb_dev[layer] = [g_device newBufferWithLength:Q4_MAX_EXPERTS * 4u options:MTLResourceStorageModeShared];
        if (!g_q4_rb_dev[layer]) return 0;
    }
    memcpy([g_q4_rb_dev[layer] contents], host_delta, (size_t)n_expert * 4u);
    g_q4_rb_on[layer] = 1;
    return 1;
}

int ds4_gpu_qwen4_router_tensor(ds4_gpu_tensor *sel, ds4_gpu_tensor *weights,
                                const ds4_gpu_tensor *logits, uint32_t layer,
                                uint32_t n_tok, uint32_t n_expert, uint32_t k_used) {
    if (!sel || !weights || !logits || !n_tok || n_expert > 256u) return 0;
    const int has_rb = (layer < Q4_MAX_LAYERS && g_q4_rb_on[layer] && g_q4_rb_dev[layer]);
    q4_k_args a = {0};
    a.u0 = n_tok; a.u1 = n_expert; a.u2 = k_used; a.u3 = has_rb ? 1u : 0u;
    v41_bind b[] = { V41_A(a), V41_T(sel), V41_T(weights), V41_T(logits), has_rb ? V41_B(g_q4_rb_dev[layer], 0) : V41_T(NULL) };
    return v41_launch("kernel_q4_router", b, 5, MTLSizeMake((n_tok + 3u) / 4u, 1, 1), MTLSizeMake(128, 1, 1));
}

int ds4_gpu_qwen4_router_fixed_tensor(ds4_gpu_tensor *weights, const ds4_gpu_tensor *sel,
                                      const ds4_gpu_tensor *logits, uint32_t n_tok,
                                      uint32_t n_expert, uint32_t k_used) {
    if (!weights || !sel || !logits || k_used > 16u || !n_tok) return 0;
    q4_k_args a = {0};
    a.u0 = n_tok; a.u1 = n_expert; a.u2 = k_used;
    v41_bind b[] = { V41_A(a), V41_T(weights), V41_T(sel), V41_T(logits) };
    return v41_launch("kernel_q4_router_fixed", b, 4, MTLSizeMake((n_tok + 127u) / 128u, 1, 1), MTLSizeMake(128, 1, 1));
}

int ds4_gpu_qwen4_shexp_add_tensor(ds4_gpu_tensor *moe_out, const ds4_gpu_tensor *sg,
                                   ds4_gpu_tensor *sh_o, uint32_t n_tok, uint32_t embd) {
    if (!moe_out || !sg || !sh_o || !n_tok || !embd) return 0;
    q4_k_args a = {0};
    a.u0 = n_tok; a.u1 = embd;
    v41_bind b[] = { V41_A(a), V41_T(moe_out), V41_T(sg), V41_T(sh_o) };
    return v41_launch_1d("kernel_q4_shexp_add", b, 4, (uint64_t)n_tok * embd);
}

int ds4_gpu_qwen4_matmul_bf16_round_tensor(ds4_gpu_tensor *out, const void *model_map, uint64_t model_size,
                                           uint64_t w_off, uint64_t in_dim, uint64_t out_dim,
                                           const ds4_gpu_tensor *x, uint32_t n_tok) {
    return q4_bf16_matmul_round(out, model_map, model_size, w_off, in_dim, out_dim, x, n_tok);
}

int ds4_gpu_qwen4_hc_down_inj_tensor(ds4_gpu_tensor *hc_mid, ds4_gpu_tensor *hc_inj,
                                     const void *model_map, uint64_t model_size,
                                     uint64_t wdown_off, uint64_t winj_off,
                                     const ds4_gpu_tensor *hn, uint32_t in_dim,
                                     uint32_t lowrank, uint32_t n_hc, uint32_t n_tok) {
    if (!hc_mid || !hn || !lowrank || !n_hc || !n_tok) return 0;
    if (n_tok <= DS4_V41_GEMV_MAX_TOK && (in_dim % 8u) == 0u) {
        uint64_t idw = 0, iiw = 0;
        id<MTLBuffer> wd = v41_model_buf(model_map, model_size, wdown_off, (uint64_t)lowrank * in_dim * 2u, &idw, "q4 hc_down");
        id<MTLBuffer> wi = hc_inj ? v41_model_buf(model_map, model_size, winj_off, (uint64_t)n_hc * in_dim * 4u, &iiw, "q4 hc_inj") : nil;
        if (!wd || (hc_inj && !wi)) return 0;
        q4_k_args a = {0};
        a.off0 = idw; a.off1 = iiw; a.u0 = in_dim; a.u1 = lowrank; a.u2 = n_hc; a.u3 = n_tok; a.u4 = hc_inj ? 1u : 0u;
        v41_bind b[] = { V41_A(a), V41_T(hc_mid), V41_T(hc_inj), V41_B(wd, 0), hc_inj ? V41_B(wi, 0) : V41_T(NULL), V41_T(hn) };
        return v41_launch("kernel_q4_hc_down_inj", b, 6, MTLSizeMake(lowrank + (hc_inj ? n_hc : 0u), 1, 1), MTLSizeMake(256, 1, 1));
    }
    if (!ds4_gpu_v41_matmul_bf16_tensor(hc_mid, model_map, model_size, wdown_off, in_dim, lowrank, hn, n_tok)) return 0;
    if (!ds4_gpu_qwen4_hc_silu_div_tensor(hc_mid, (uint64_t)n_tok * lowrank, (float)n_hc)) return 0;
    return hc_inj ? ds4_gpu_v41_matmul_f32_tensor(hc_inj, model_map, model_size, winj_off, in_dim, n_hc, hn, n_tok) : 1;
}

int ds4_gpu_qwen4_hc_up_mix_tensor(ds4_gpu_tensor *x_out, const void *model_map, uint64_t model_size,
                                   uint64_t wup_off, const ds4_gpu_tensor *hc_mid,
                                   const ds4_gpu_tensor *hn, uint32_t embd, uint32_t n_tok) {
    if (!x_out || !hc_mid || !hn || !embd || !n_tok) return 0;
    if (n_tok <= DS4_V41_GEMV_MAX_TOK) {
        uint64_t iuw = 0;
        id<MTLBuffer> wu = v41_model_buf(model_map, model_size, wup_off, (uint64_t)4u * embd * 256u * 2u, &iuw, "q4 hc_up");
        if (!wu) return 0;
        q4_k_args a = {0};
        a.off0 = iuw; a.u0 = embd; a.u1 = n_tok;
        v41_bind b[] = { V41_A(a), V41_T(x_out), V41_B(wu, 0), V41_T(hc_mid), V41_T(hn) };
        return v41_launch("kernel_q4_hc_up_mix", b, 5, MTLSizeMake((embd + 7u) / 8u, 1, 1), MTLSizeMake(256, 1, 1));
    }
    ds4_gpu_tensor *mix = q4_grow_t(&g_q4_hcmix_t, &g_q4_hcmix_cap, (uint64_t)n_tok * 4u * embd * 4u);
    if (!mix) return 0;
    if (!ds4_gpu_v41_matmul_bf16_tensor(mix, model_map, model_size, wup_off, 256u, (uint64_t)4u * embd, hc_mid, n_tok)) return 0;
    return ds4_gpu_qwen4_hc_mix_tensor(x_out, hn, mix, 4u, embd, n_tok);
}

int ds4_gpu_qwen4_gdn_ab_bf16_tensor(ds4_gpu_tensor *out_a, ds4_gpu_tensor *out_b,
                                     const void *model_map, uint64_t model_size,
                                     uint64_t wa_off, uint64_t wb_off,
                                     const ds4_gpu_tensor *x, uint32_t in_dim,
                                     uint32_t out_a_dim, uint32_t out_b_dim, uint32_t n_tok) {
    return q4_bf16_matmul_round(out_a, model_map, model_size, wa_off, in_dim, out_a_dim, x, n_tok) &&
           q4_bf16_matmul_round(out_b, model_map, model_size, wb_off, in_dim, out_b_dim, x, n_tok);
}

int ds4_gpu_qwen4_q4k_shexp_gu_swiglu_tensor(ds4_gpu_tensor *sh_h, const void *model_map, uint64_t model_size,
                                             uint64_t wg_off, uint64_t wu_off,
                                             const ds4_gpu_tensor *x, uint32_t in_dim, uint32_t sff, uint32_t n_tok) {
    if (!sh_h || !x || !sff || !n_tok) return 0;
    const uint64_t nb = (uint64_t)n_tok * sff * 4u;
    ds4_gpu_tensor *sg = q4_grow_t(&g_q4_shg_t, &g_q4_shg_cap, nb);
    ds4_gpu_tensor *su = q4_grow_t(&g_q4_shu_t, &g_q4_shu_cap, nb);
    if (!sg || !su) return 0;
    return ds4_gpu_v41_matmul_q4k_tensor(sg, model_map, model_size, wg_off, in_dim, sff, x, n_tok, 1) &&
           ds4_gpu_v41_matmul_q4k_tensor(su, model_map, model_size, wu_off, in_dim, sff, x, n_tok, 1) &&
           ds4_gpu_v41_swiglu_tensor(sh_h, sg, su, n_tok, sff, 0.0f);
}

int ds4_gpu_qwen4_shexp_gate_add_bf16_tensor(ds4_gpu_tensor *moe_out, ds4_gpu_tensor *sh_o,
                                             const void *model_map, uint64_t model_size,
                                             uint64_t wgate_off, const ds4_gpu_tensor *x, uint32_t embd, uint32_t n_tok) {
    if (!moe_out || !sh_o || !x || !embd || !n_tok) return 0;
    ds4_gpu_tensor *ss = q4_grow_t(&g_q4_shs_t, &g_q4_shs_cap, (uint64_t)n_tok * 4u);
    if (!ss) return 0;
    return q4_bf16_matmul_round(ss, model_map, model_size, wgate_off, embd, 1u, x, n_tok) &&
           ds4_gpu_qwen4_shexp_add_tensor(moe_out, ss, sh_o, n_tok, embd);
}

int ds4_gpu_qwen4_mtp_fuse_add_tensor(ds4_gpu_tensor *hc, const ds4_gpu_tensor *fe, uint32_t n_tok, uint32_t n_hc, uint32_t embd) {
    if (!hc || !fe || !n_tok || !n_hc || !embd) return 0;
    q4_k_args a = {0}; a.u0 = n_tok; a.u1 = n_hc; a.u2 = embd;
    v41_bind b[] = { V41_A(a), V41_T(hc), V41_T(fe) };
    return v41_launch_1d("kernel_q4_mtp_fuse_add", b, 3, (uint64_t)n_tok * n_hc * embd);
}

int ds4_gpu_qwen4_conv_save_tensor(ds4_gpu_tensor *save, const ds4_gpu_tensor *hist, const ds4_gpu_tensor *src, uint32_t hlen, uint32_t ch, uint32_t n_tok, int round_src) {
    if (!save || !hist || !src || !hlen || !ch || !n_tok) return 0;
    q4_k_args a = {0}; a.u0 = hlen; a.u1 = ch; a.u2 = n_tok; a.u3 = round_src ? 1u : 0u;
    v41_bind b[] = { V41_A(a), V41_T(save), V41_T(hist), V41_T(src) };
    return v41_launch_1d("kernel_q4_conv_save", b, 4, (uint64_t)(hlen + n_tok) * ch);
}

int ds4_gpu_qwen4_conv_restore_tensor(ds4_gpu_tensor *hist, const ds4_gpu_tensor *save, uint32_t hlen, uint32_t ch, uint32_t accept) {
    if (!hist || !save || !hlen || !ch) return 0;
    q4_k_args a = {0}; a.u0 = hlen; a.u1 = ch; a.u2 = accept;
    v41_bind b[] = { V41_A(a), V41_T(hist), V41_T(save) };
    return v41_launch_1d("kernel_q4_conv_restore", b, 3, (uint64_t)hlen * ch);
}

int ds4_gpu_qwen4_idx_rem_restore_tensor(ds4_gpu_tensor *ik_rem, const ds4_gpu_tensor *ik_rem_save, uint32_t pos0, uint32_t accept, uint32_t ratio, uint32_t idx_dim) {
    if (!ik_rem || !ik_rem_save || !ratio || !idx_dim) return 0;
    q4_qsa_args a = {0}; a.pos0 = pos0; a.accept = accept; a.ratio = ratio; a.idx_dim = idx_dim;
    v41_bind b[] = { V41_A(a), V41_T(ik_rem), V41_T(ik_rem_save) };
    return v41_launch("kernel_q4_idx_k_restore", b, 3, MTLSizeMake(ratio, 1, 1), MTLSizeMake(idx_dim, 1, 1));
}

int ds4_gpu_qwen4_argmax_prob_tensor(ds4_gpu_tensor *out_am, const ds4_gpu_tensor *logits, uint32_t row, uint32_t n_vocab) {
    if (!out_am || !logits || ds4_gpu_tensor_bytes(out_am) < 8u || ds4_gpu_tensor_bytes(logits) < ((uint64_t)row + 1u) * n_vocab * 4u) return 0;
    id<MTLBuffer> parts = v41_grow(&g_q4_am_parts, 32ull * 12u, "q4 am parts");
    if (!parts) return 0;
    q4_k_args a = {0}; a.off0 = (uint64_t)row * n_vocab; a.u0 = n_vocab;
    v41_bind b1[] = { V41_A(a), V41_B(parts, 0), V41_T(logits) };
    if (!v41_launch("kernel_q4_argmax_prob_part", b1, 3, MTLSizeMake(32, 1, 1), MTLSizeMake(256, 1, 1))) return 0;
    v41_bind b2[] = { V41_T(out_am), V41_B(parts, 0) };
    return v41_launch("kernel_q4_argmax_prob_red", b2, 2, MTLSizeMake(1, 1, 1), MTLSizeMake(32, 1, 1));
}

/* ==================== Q4RS v1/v2/v3 Forward Inference (Metal) ==================== */

static inline uint16_t q4_mtl_f32_to_bf16(float x) {
    uint32_t u; memcpy(&u, &x, 4);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return (uint16_t)((u >> 16) | 0x0040u);
    return (uint16_t)((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

static ds4_gpu_tensor *q4_mtl_upload_f32(ds4_gpu_tensor **slot, const float *src, uint64_t nel) {
    const uint64_t nb = nel * 4u;
    if (!*slot || ds4_gpu_tensor_bytes(*slot) < nb) {
        ds4_gpu_tensor_free(*slot);
        *slot = ds4_gpu_tensor_alloc(nb);
        if (!*slot) return NULL;
    }
    return ds4_gpu_tensor_write(*slot, 0, src, nb) ? *slot : NULL;
}

static int q4_mtl_upload_bf16_pair(ds4_gpu_tensor **A16, ds4_gpu_tensor **B16,
                                   const float *host_A, const float *host_B,
                                   uint32_t in_dim, uint32_t out_dim, uint32_t K) {
    const uint64_t nA = (uint64_t)K * out_dim, nB = (uint64_t)K * in_dim;
    uint16_t *a16 = (uint16_t *)malloc((size_t)nA * 2u);
    uint16_t *b16 = (uint16_t *)malloc((size_t)nB * 2u);
    if (!a16 || !b16) { free(a16); free(b16); return 0; }
    for (uint32_t k = 0; k < K; k++)
        for (uint32_t d = 0; d < out_dim; d++)
            a16[(uint64_t)d * K + k] = q4_mtl_f32_to_bf16(host_A[(uint64_t)k * out_dim + d]);
    for (uint64_t i = 0; i < nB; i++) b16[i] = q4_mtl_f32_to_bf16(host_B[i]);
    if (!*A16 || ds4_gpu_tensor_bytes(*A16) < nA * 2u) { ds4_gpu_tensor_free(*A16); *A16 = ds4_gpu_tensor_alloc(nA * 2u); }
    if (!*B16 || ds4_gpu_tensor_bytes(*B16) < nB * 2u) { ds4_gpu_tensor_free(*B16); *B16 = ds4_gpu_tensor_alloc(nB * 2u); }
    const int ok = (*A16 && *B16 &&
                    ds4_gpu_tensor_write(*A16, 0, a16, nA * 2u) &&
                    ds4_gpu_tensor_write(*B16, 0, b16, nB * 2u)) ? 1 : 0;
    free(a16); free(b16);
    return ok;
}

/* 1. Fast BF16 routed MoE amp S[NE][K] decode (n_tok <= 8) */
int ds4_gpu_qwen4_amp_route_apply_bf16_tensor(ds4_gpu_tensor *y, const ds4_gpu_tensor *x,
                                              const ds4_gpu_tensor *A16, const ds4_gpu_tensor *B16,
                                              const ds4_gpu_tensor *S, const ds4_gpu_tensor *sel,
                                              const ds4_gpu_tensor *rw, ds4_gpu_tensor *T,
                                              uint32_t n_tok, uint32_t D, uint32_t K,
                                              uint32_t NU, uint32_t NE) {
    if (!y || !x || !A16 || !B16 || !S || !sel || !rw || !T || !n_tok || n_tok > DS4_V41_GEMV_MAX_TOK || !K || !NU || !NE || (D & 7u))
        return 0;
    if (ds4_gpu_tensor_bytes(T) < (uint64_t)n_tok * K * 4u || ds4_gpu_tensor_bytes(S) < (uint64_t)NE * K * 4u) return 0;
    v41_n_args a = { n_tok, D, K, 0, 0, 0, 0, 0 };
    v41_bind bt[] = { V41_A(a), V41_T(T), V41_T(x), V41_T(B16) };
    if (!v41_launch("kernel_q4_amp_bf16_t", bt, 4, MTLSizeMake((K + 7u) / 8u, 1, 1), MTLSizeMake(256, 1, 1))) return 0;
    q4_k_args sa = {0}; sa.u0 = n_tok; sa.u1 = K; sa.u2 = NU; sa.u3 = NE;
    v41_bind bs[] = { V41_A(sa), V41_T(T), V41_T(S), V41_T(sel), V41_T(rw) };
    if (!v41_launch_1d("kernel_q4_amp_route_scale", bs, 5, (uint64_t)n_tok * K)) return 0;
    v41_bind by[] = { V41_A(a), V41_T(y), V41_T(T), V41_T(A16) };
    return v41_launch("kernel_q4_amp_bf16_y", by, 4, MTLSizeMake((D + 7u) / 8u, 1, 1), MTLSizeMake(256, 1, 1));
}

/* 2. Per-expert output bias b[e] */
static ds4_gpu_tensor *g_q4_be[Q4_MAX_LAYERS];
static uint32_t g_q4_be_ne[Q4_MAX_LAYERS], g_q4_be_e[Q4_MAX_LAYERS];
static uint8_t  g_q4_be_on[Q4_MAX_LAYERS];

int ds4_gpu_qwen4_set_be_override(uint32_t layer, const float *host_be, uint32_t n_expert, uint32_t embd) {
    if (layer == UINT32_MAX) { for (uint32_t il = 0; il < Q4_MAX_LAYERS; il++) g_q4_be_on[il] = 0; return 1; }
    if (layer >= Q4_MAX_LAYERS) return 0;
    if (!host_be || !n_expert || !embd) { g_q4_be_on[layer] = 0; return 1; }
    if (!q4_mtl_upload_f32(&g_q4_be[layer], host_be, (uint64_t)n_expert * embd)) return 0;
    g_q4_be_ne[layer] = n_expert; g_q4_be_e[layer] = embd; g_q4_be_on[layer] = 1;
    return 1;
}

int ds4_gpu_qwen4_be_apply_tensor(ds4_gpu_tensor *y, const ds4_gpu_tensor *sel, const ds4_gpu_tensor *rw,
                                  uint32_t layer, uint32_t n_tok, uint32_t n_expert,
                                  uint32_t k_used, uint32_t embd) {
    if (layer >= Q4_MAX_LAYERS || !g_q4_be_on[layer] || !g_q4_be[layer]) return 1;
    if (!y || !sel || !rw || !n_tok || g_q4_be_ne[layer] != n_expert || g_q4_be_e[layer] != embd) return 0;
    q4_k_args a = {0}; a.u0 = n_tok; a.u1 = n_expert; a.u2 = k_used; a.u3 = embd;
    v41_bind b[] = { V41_A(a), V41_T(y), V41_T(sel), V41_T(rw), V41_T(g_q4_be[layer]) };
    return v41_launch_1d("kernel_q4_be_apply", b, 5, (uint64_t)n_tok * embd);
}

/* 3. Contextual Attn/GDN output LoRA (4096 -> K_a -> 2048) */
static ds4_gpu_tensor *g_q4_aa_A[Q4_MAX_LAYERS], *g_q4_aa_B[Q4_MAX_LAYERS];
static ds4_gpu_tensor *g_q4_aa_A16[Q4_MAX_LAYERS], *g_q4_aa_B16[Q4_MAX_LAYERS];
static uint32_t g_q4_aa_K[Q4_MAX_LAYERS], g_q4_aa_Din[Q4_MAX_LAYERS], g_q4_aa_Dout[Q4_MAX_LAYERS];
static uint8_t  g_q4_aa_has16[Q4_MAX_LAYERS];

int ds4_gpu_qwen4_set_attn_amp(uint32_t layer, const float *host_A, const float *host_B,
                               uint32_t in_dim, uint32_t out_dim, uint32_t K) {
    if (layer == UINT32_MAX) {
        for (uint32_t il = 0; il < Q4_MAX_LAYERS; il++) { g_q4_aa_K[il] = 0; g_q4_aa_has16[il] = 0; }
        return 1;
    }
    if (layer >= Q4_MAX_LAYERS) return 0;
    if (!host_A || !host_B || !K || !in_dim || !out_dim) { g_q4_aa_K[layer] = 0; g_q4_aa_has16[layer] = 0; return 1; }
    if (!q4_mtl_upload_f32(&g_q4_aa_A[layer], host_A, (uint64_t)K * out_dim) ||
        !q4_mtl_upload_f32(&g_q4_aa_B[layer], host_B, (uint64_t)K * in_dim)) return 0;
    g_q4_aa_has16[layer] = (uint8_t)q4_mtl_upload_bf16_pair(&g_q4_aa_A16[layer], &g_q4_aa_B16[layer],
                                                            host_A, host_B, in_dim, out_dim, K);
    g_q4_aa_K[layer] = K; g_q4_aa_Din[layer] = in_dim; g_q4_aa_Dout[layer] = out_dim;
    return 1;
}

int ds4_gpu_qwen4_attn_amp_apply_tensor(ds4_gpu_tensor *y, const ds4_gpu_tensor *x, uint32_t layer,
                                        uint32_t n_tok, uint32_t in_dim, uint32_t out_dim, int use_f32) {
    if (layer >= Q4_MAX_LAYERS || !g_q4_aa_K[layer]) return 1;
    if (!y || !x || !n_tok || g_q4_aa_Din[layer] != in_dim || g_q4_aa_Dout[layer] != out_dim) return 0;
    const uint32_t K = g_q4_aa_K[layer];
    ds4_gpu_tensor *T = q4_grow_t(&g_q4_aa_T, &g_q4_aa_T_cap, (uint64_t)n_tok * K * 4u);
    if (!T) return 0;
    if (!use_f32 && g_q4_aa_has16[layer] && n_tok <= DS4_V41_GEMV_MAX_TOK && !(in_dim & 7u) && !(out_dim & 7u)) {
        v41_n_args at = { n_tok, in_dim, K, 0, 0, 0, 0, 0 };
        v41_bind bt[] = { V41_A(at), V41_T(T), V41_T(x), V41_T(g_q4_aa_B16[layer]) };
        if (!v41_launch("kernel_q4_amp_bf16_t", bt, 4, MTLSizeMake((K + 7u) / 8u, 1, 1), MTLSizeMake(256, 1, 1))) return 0;
        v41_n_args ay = { n_tok, out_dim, K, 0, 0, 0, 0, 0 };
        v41_bind by[] = { V41_A(ay), V41_T(y), V41_T(T), V41_T(g_q4_aa_A16[layer]) };
        return v41_launch("kernel_q4_amp_bf16_y", by, 4, MTLSizeMake((out_dim + 7u) / 8u, 1, 1), MTLSizeMake(256, 1, 1));
    }
    if (n_tok <= DS4_V41_GEMV_MAX_TOK) {
        v41_n_args at = { in_dim, K, n_tok * K, 0, 0, 0, 0, 0 };
        v41_bind bt[] = { V41_A(at), V41_T(T), V41_T(x), V41_T(g_q4_aa_B[layer]) };
        if (!v41_launch_1d("kernel_v41_lowrank_t", bt, 4, (uint64_t)n_tok * K * 32u)) return 0;
        v41_n_args ay = { out_dim, K, n_tok * K, 0, 0, 0, 0, 0 };
        v41_bind by[] = { V41_A(ay), V41_T(y), V41_T(T), V41_T(g_q4_aa_A[layer]) };
        if (!v41_launch("kernel_v41_lowrank_y", by, 4, MTLSizeMake((out_dim + 255u) / 256u, n_tok, 1), MTLSizeMake(256, 1, 1))) return 0;
    } else {
        if (!v41_sgemm(x, in_dim, 0, g_q4_aa_B[layer], in_dim, 1, T, K, n_tok, K, in_dim, 1.0f, 0.0f, "q4 aa T")) return 0;
        if (!v41_sgemm(T, K, 0, g_q4_aa_A[layer], out_dim, 0, y, out_dim, n_tok, out_dim, K, 1.0f, 1.0f, "q4 aa y")) return 0;
    }
    return ds4_gpu_v41_round_bf16_tensor(y, (uint64_t)n_tok * out_dim);
}

/* 4. Explicit low-rank router residual + bias (2048 -> K_r -> 256) */
static ds4_gpu_tensor *g_q4_rt_A[Q4_MAX_LAYERS], *g_q4_rt_B[Q4_MAX_LAYERS], *g_q4_rt_b[Q4_MAX_LAYERS];
static uint32_t g_q4_rt_K[Q4_MAX_LAYERS], g_q4_rt_Din[Q4_MAX_LAYERS], g_q4_rt_Dout[Q4_MAX_LAYERS];

int ds4_gpu_qwen4_set_rt_amp(uint32_t layer, const float *host_A, const float *host_B,
                             const float *host_b, uint32_t in_dim, uint32_t out_dim, uint32_t K) {
    if (layer == UINT32_MAX) { for (uint32_t il = 0; il < Q4_MAX_LAYERS; il++) g_q4_rt_K[il] = 0; return 1; }
    if (layer >= Q4_MAX_LAYERS) return 0;
    if (!host_A || !host_B || !host_b || !K || !in_dim || !out_dim) { g_q4_rt_K[layer] = 0; return 1; }
    if (!q4_mtl_upload_f32(&g_q4_rt_A[layer], host_A, (uint64_t)K * out_dim) ||
        !q4_mtl_upload_f32(&g_q4_rt_B[layer], host_B, (uint64_t)K * in_dim) ||
        !q4_mtl_upload_f32(&g_q4_rt_b[layer], host_b, out_dim)) return 0;
    g_q4_rt_K[layer] = K; g_q4_rt_Din[layer] = in_dim; g_q4_rt_Dout[layer] = out_dim;
    return 1;
}

int ds4_gpu_qwen4_rt_amp_apply_tensor(ds4_gpu_tensor *glog, const ds4_gpu_tensor *xn, uint32_t layer,
                                      uint32_t n_tok, uint32_t in_dim, uint32_t out_dim, int use_f32) {
    (void)use_f32;
    if (layer >= Q4_MAX_LAYERS || !g_q4_rt_K[layer]) return 1;
    if (!glog || !xn || !n_tok || g_q4_rt_Din[layer] != in_dim || g_q4_rt_Dout[layer] != out_dim) return 0;
    const uint32_t K = g_q4_rt_K[layer];
    ds4_gpu_tensor *T = q4_grow_t(&g_q4_rt_T, &g_q4_rt_T_cap, (uint64_t)n_tok * K * 4u);
    if (!T) return 0;
    if (n_tok <= DS4_V41_GEMV_MAX_TOK) {
        v41_n_args at = { in_dim, K, n_tok * K, 0, 0, 0, 0, 0 };
        v41_bind bt[] = { V41_A(at), V41_T(T), V41_T(xn), V41_T(g_q4_rt_B[layer]) };
        if (!v41_launch_1d("kernel_v41_lowrank_t", bt, 4, (uint64_t)n_tok * K * 32u)) return 0;
        v41_n_args ay = { out_dim, K, n_tok * K, 0, 0, 0, 0, 0 };
        v41_bind by[] = { V41_A(ay), V41_T(glog), V41_T(T), V41_T(g_q4_rt_A[layer]) };
        if (!v41_launch("kernel_v41_lowrank_y", by, 4, MTLSizeMake((out_dim + 255u) / 256u, n_tok, 1), MTLSizeMake(256, 1, 1))) return 0;
    } else {
        if (!v41_sgemm(xn, in_dim, 0, g_q4_rt_B[layer], in_dim, 1, T, K, n_tok, K, in_dim, 1.0f, 0.0f, "q4 rt T")) return 0;
        if (!v41_sgemm(T, K, 0, g_q4_rt_A[layer], out_dim, 0, glog, out_dim, n_tok, out_dim, K, 1.0f, 1.0f, "q4 rt y")) return 0;
    }
    q4_k_args ba = {0}; ba.u0 = n_tok; ba.u1 = out_dim;
    v41_bind bb[] = { V41_A(ba), V41_T(glog), V41_T(g_q4_rt_b[layer]) };
    return v41_launch_1d("kernel_q4_add_bias_bf16r", bb, 3, (uint64_t)n_tok * out_dim);
}

/* 5. Final exit residual before lm_head: xn = xn * (1 + dg) + (xn * B_e^T) * A_e (exact F32) */
static ds4_gpu_tensor *g_q4_ex_dg, *g_q4_ex_A, *g_q4_ex_B;
static uint32_t g_q4_ex_on, g_q4_ex_E, g_q4_ex_K;

int ds4_gpu_qwen4_set_exit_amp(const float *host_dg, const float *host_A, const float *host_B,
                               uint32_t embd, uint32_t K) {
    if (!host_dg || !embd) { g_q4_ex_on = 0; return 1; }
    if (K > 0 && (!host_A || !host_B)) return 0;
    if (!q4_mtl_upload_f32(&g_q4_ex_dg, host_dg, embd)) return 0;
    if (K > 0) {
        const uint64_t nAB = (uint64_t)K * embd;
        if (!q4_mtl_upload_f32(&g_q4_ex_A, host_A, nAB) ||
            !q4_mtl_upload_f32(&g_q4_ex_B, host_B, nAB)) return 0;
    }
    g_q4_ex_E = embd; g_q4_ex_K = K; g_q4_ex_on = 1;
    return 1;
}

int ds4_gpu_qwen4_exit_amp_apply_tensor(ds4_gpu_tensor *xn, uint32_t n_tok, uint32_t embd, int use_f32) {
    (void)use_f32;
    if (!g_q4_ex_on || !n_tok) return 1;
    if (!xn || g_q4_ex_E != embd) return 0;
    const uint32_t K = g_q4_ex_K;
    ds4_gpu_tensor *T = NULL;
    if (K > 0) {
        T = q4_grow_t(&g_q4_ex_T, &g_q4_ex_T_cap, (uint64_t)n_tok * K * 4u);
        if (!T) return 0;
        if (n_tok <= DS4_V41_GEMV_MAX_TOK) {
            v41_n_args at = { embd, K, n_tok * K, 0, 0, 0, 0, 0 };
            v41_bind bt[] = { V41_A(at), V41_T(T), V41_T(xn), V41_T(g_q4_ex_B) };
            if (!v41_launch_1d("kernel_v41_lowrank_t", bt, 4, (uint64_t)n_tok * K * 32u)) return 0;
        } else {
            if (!v41_sgemm(xn, embd, 0, g_q4_ex_B, embd, 1, T, K, n_tok, K, embd, 1.0f, 0.0f, "q4 ex T")) return 0;
        }
    }
    q4_k_args da = {0}; da.u0 = n_tok; da.u1 = embd;
    v41_bind bd[] = { V41_A(da), V41_T(xn), V41_T(g_q4_ex_dg) };
    if (!v41_launch_1d("kernel_q4_exit_diag_inplace", bd, 3, (uint64_t)n_tok * embd)) return 0;
    if (K > 0) {
        if (n_tok <= DS4_V41_GEMV_MAX_TOK) {
            v41_n_args ay = { embd, K, n_tok * K, 0, 0, 0, 0, 0 };
            v41_bind by[] = { V41_A(ay), V41_T(xn), V41_T(T), V41_T(g_q4_ex_A) };
            return v41_launch("kernel_v41_lowrank_y", by, 4, MTLSizeMake((embd + 255u) / 256u, n_tok, 1), MTLSizeMake(256, 1, 1));
        }
        return v41_sgemm(T, K, 0, g_q4_ex_A, embd, 0, xn, embd, n_tok, embd, K, 1.0f, 1.0f, "q4 ex y");
    }
    return 1;
}
