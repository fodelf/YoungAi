/* metal_v41_vision.m — Shared vision primitives & Qwen4 ViT Metal launchers. */
#import "metal_v41.h"
#include "young_gpu_qwen4.h"

static int v41_vision_unimplemented(const char *what) {
    fprintf(stderr, "ds4: Metal 视觉塔原语 %s 还没有实现\n", what);
    return 0;
}

int ds4_gpu_v41_bias_add_dev_tensor(ds4_gpu_tensor *x, const ds4_gpu_tensor *bias, uint32_t n_tok, uint32_t dim) {
    if (!x || !bias || !n_tok || !dim || ds4_gpu_tensor_bytes(bias) < (uint64_t)dim * 4u) return 0;
    q4_vis_args a = { (uint64_t)n_tok * dim, dim, 0, 0, 0, 0, 0, 0.f, 0.f };
    v41_bind b[] = { V41_A(a), V41_T(x), V41_T(bias) };
    return v41_launch_1d("kernel_vis_bias_add_dev", b, 3, a.n_elem);
}

int ds4_gpu_v41_matmul_bf16_dev_tensor(ds4_gpu_tensor *out, const ds4_gpu_tensor *W, uint64_t in_dim,
                                       uint64_t out_dim, const ds4_gpu_tensor *x, uint32_t n_tok) {
    if (!out || !W || !x || !n_tok || !in_dim || !out_dim || (in_dim % 8u) != 0u || ds4_gpu_tensor_bytes(W) < in_dim * out_dim * 2u) return 0;
    v41_wgemm_args a = {0};
    a.M = n_tok; a.N = (uint32_t)out_dim; a.K = (uint32_t)in_dim;
    a.lda = (uint32_t)in_dim; a.ldc = (uint32_t)out_dim;
    a.wtype = V41_WT_BF16; a.wnn = 0u; a.wcols = (uint32_t)in_dim; a.round_out = 0u;
    v41_bind b[] = { V41_A(a), V41_T(W), V41_T(x), V41_T(out), V41_T(W) };
    return v41_launch("kernel_v41_wgemm", b, 5,
                      MTLSizeMake((a.N + 63u) / 64u, (a.M + 63u) / 64u, 1), MTLSizeMake(128, 1, 1));
}

int ds4_gpu_v41_rms_norm_dev_tensor(ds4_gpu_tensor *out, const ds4_gpu_tensor *x, const ds4_gpu_tensor *w,
                                    uint32_t dim, uint32_t n_tok, float eps) {
    (void)out; (void)x; (void)w; (void)dim; (void)n_tok; (void)eps;
    return v41_vision_unimplemented("rms_norm_dev");
}

int ds4_gpu_v41_vision_rope_tensor(ds4_gpu_tensor *qkv, uint32_t n_tok, uint32_t n_w, uint32_t n_head,
                                   uint32_t head_dim, float theta) {
    (void)qkv; (void)n_tok; (void)n_w; (void)n_head; (void)head_dim; (void)theta;
    return v41_vision_unimplemented("vision_rope");
}

int ds4_gpu_v41_dense_attn_tensor(ds4_gpu_tensor *o, const ds4_gpu_tensor *qkv, uint32_t n_tok,
                                  uint32_t n_head, uint32_t head_dim) {
    if (!o || !qkv || !n_tok || !n_head || !head_dim) return 0;
    static v41_scratch g_m_vis_s;
    const uint32_t HD = n_head * head_dim, W = 3u * HD;
    uint64_t qc = (64ull << 20) / ((uint64_t)n_head * n_tok * 4u);
    if (qc < 1u) qc = 1u;
    if (qc > n_tok) qc = n_tok;
    id<MTLBuffer> S = v41_grow(&g_m_vis_s, (uint64_t)n_head * qc * n_tok * 4u, "metal vis S");
    if (!S) return 0;
    const float scale = 1.0f / sqrtf((float)head_dim);
    for (uint32_t q0 = 0u; q0 < n_tok; q0 += (uint32_t)qc) {
        const uint32_t nq = (n_tok - q0 < (uint32_t)qc) ? (n_tok - q0) : (uint32_t)qc;
        const v41_sgemm_args qk = { nq, n_tok, head_dim, W, W, n_tok, 0u, 1u, scale, 0.0f, head_dim, head_dim, nq * n_tok, 0u };
        const v41_bind bqk[] = { V41_A(qk), V41_TO(qkv, (uint64_t)q0 * W * 4u), V41_TO(qkv, (uint64_t)HD * 4u), V41_B(S, 0) };
        if (!v41_launch("kernel_v41_sgemm", bqk, 4, MTLSizeMake((n_tok + 63u) / 64u, (nq + 63u) / 64u, n_head), MTLSizeMake(128, 1, 1))) return 0;
        const q4_vis_args sa = { 0, n_tok, 0, 0, 0, 0, 0, 0.f, 0.f };
        const v41_bind bs[] = { V41_A(sa), V41_B(S, 0) };
        if (!v41_launch("kernel_vis_softmax", bs, 2, MTLSizeMake(nq * n_head, 1, 1), MTLSizeMake(256, 1, 1))) return 0;
        const v41_sgemm_args pv = { nq, head_dim, n_tok, n_tok, W, HD, 0u, 0u, 1.0f, 0.0f, nq * n_tok, head_dim, head_dim, 0u };
        const v41_bind bpv[] = { V41_A(pv), V41_B(S, 0), V41_TO(qkv, (uint64_t)(2u * HD) * 4u), V41_TO(o, (uint64_t)q0 * HD * 4u) };
        if (!v41_launch("kernel_v41_sgemm", bpv, 4, MTLSizeMake((head_dim + 63u) / 64u, (nq + 63u) / 64u, n_head), MTLSizeMake(128, 1, 1))) return 0;
    }
    return ds4_gpu_v41_round_bf16_tensor(o, (uint64_t)n_tok * HD);
}

int ds4_gpu_v41_swiglu_pair_tensor(ds4_gpu_tensor *h, const ds4_gpu_tensor *gu, uint32_t n_tok, uint32_t mid) {
    (void)h; (void)gu; (void)n_tok; (void)mid;
    return v41_vision_unimplemented("swiglu_pair");
}

int ds4_gpu_v41_gelu_tensor(ds4_gpu_tensor *x, uint64_t n) {
    if (!x || !n) return 0;
    q4_vis_args a = { n, 0, 0, 0, 0, 0, 0, 0.f, 0.f };
    v41_bind b[] = { V41_A(a), V41_T(x) };
    return v41_launch_1d("kernel_vis_gelu_exact", b, 2, n);
}

int ds4_gpu_v41_vision_unfold_tensor(ds4_gpu_tensor *out, const ds4_gpu_tensor *x, uint32_t n_h,
                                     uint32_t n_w, uint32_t dim, uint32_t r) {
    (void)out; (void)x; (void)n_h; (void)n_w; (void)dim; (void)r;
    return v41_vision_unimplemented("vision_unfold");
}

int ds4_gpu_v41_row_select_tensor(ds4_gpu_tensor *x, const ds4_gpu_tensor *src, const ds4_gpu_tensor *rows,
                                  uint32_t n_tok, uint32_t dim) {
    if (!x || !src || !rows || !n_tok || !dim) return 0;
    q4_vis_args a = { (uint64_t)n_tok * dim, dim, 0, 0, 0, 0, 0, 0.f, 0.f };
    v41_bind b[] = { V41_A(a), V41_T(x), V41_T(src), V41_T(rows) };
    return v41_launch_1d("kernel_vis_row_select", b, 4, a.n_elem);
}

int ds4_gpu_v41_rows_zero_tensor(ds4_gpu_tensor *x, const ds4_gpu_tensor *rows, uint32_t n_tok, uint32_t dim) {
    if (!x || !rows || !n_tok || !dim) return 0;
    q4_vis_args a = { (uint64_t)n_tok * dim, dim, 0, 0, 0, 0, 0, 0.f, 0.f };
    v41_bind b[] = { V41_A(a), V41_T(x), V41_T(rows) };
    return v41_launch_1d("kernel_vis_rows_zero", b, 3, a.n_elem);
}

int ds4_gpu_qwen4_layer_norm_dev_tensor(ds4_gpu_tensor *out, const ds4_gpu_tensor *x,
                                        const ds4_gpu_tensor *w, const ds4_gpu_tensor *b,
                                        uint32_t dim, uint32_t n_tok, float eps) {
    if (!out || !x || !w || !dim || !n_tok || ds4_gpu_tensor_bytes(w) < (uint64_t)dim * 4u) return 0;
    if (b && ds4_gpu_tensor_bytes(b) < (uint64_t)dim * 4u) return 0;
    q4_vis_args a = { 0, dim, b ? 1u : 0u, 0, 0, 0, 0, eps, 0.f };
    v41_bind bi[] = { V41_A(a), V41_T(out), V41_T(x), V41_T(w), V41_T(b) };
    return v41_launch("kernel_q4_vis_layer_norm_dev", bi, 5, MTLSizeMake(n_tok, 1, 1), MTLSizeMake(256, 1, 1));
}

int ds4_gpu_qwen4_gelu_tanh_tensor(ds4_gpu_tensor *x, uint64_t n) {
    if (!x || !n) return 0;
    q4_vis_args a = { n, 0, 0, 0, 0, 0, 0, 0.f, 0.f };
    v41_bind b[] = { V41_A(a), V41_T(x) };
    return v41_launch_1d("kernel_q4_vis_gelu_tanh", b, 2, n);
}

int ds4_gpu_qwen4_vis_pos_embed_add_tensor(ds4_gpu_tensor *x, const ds4_gpu_tensor *pos_tbl,
                                           uint32_t n_h, uint32_t n_w, uint32_t dim,
                                           uint32_t base_grid, uint32_t merge) {
    if (!x || !pos_tbl || !n_h || !n_w || !dim || !base_grid || !merge) return 0;
    if ((n_w % merge) != 0u || ds4_gpu_tensor_bytes(pos_tbl) < (uint64_t)base_grid * base_grid * dim * 2u) return 0;
    q4_vis_args a = { (uint64_t)n_h * n_w * dim, n_h, n_w, dim, base_grid, merge, 0, 0.f, 0.f };
    v41_bind b[] = { V41_A(a), V41_T(x), V41_T(pos_tbl) };
    return v41_launch_1d("kernel_q4_vis_pos_embed_add", b, 3, a.n_elem);
}

int ds4_gpu_qwen4_vis_rope_tensor(ds4_gpu_tensor *qkv, uint32_t n_tok, uint32_t n_w,
                                  uint32_t n_head, uint32_t head_dim, uint32_t merge, float theta) {
    if (!qkv || !n_tok || !n_w || !n_head || !merge || (n_w % merge) != 0u || (head_dim % 4u) != 0u) return 0;
    q4_vis_args a = { (uint64_t)n_tok * n_head * (head_dim >> 1), n_w, n_head, head_dim, merge, 0, 0, theta, 0.f };
    v41_bind b[] = { V41_A(a), V41_T(qkv) };
    return v41_launch_1d("kernel_q4_vis_rope", b, 2, a.n_elem);
}
