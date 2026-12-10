/* core_qwen4_vision.c — Qwen4-35B-A3B dynamic block-staged ViT runner, smart_resize/patchify, & 3D M-RoPE preparation. */
#include "core_internal.h"
#include "core_qwen4.h"
#include "ds4_v41_api.h"
#include "src/common/ds4_float.h"

#define Q4_VIS_LN_EPS 1e-6f

bool qwen4_image_plan(uint32_t w0, uint32_t h0, uint32_t *n_vit_h, uint32_t *n_vit_w,
                      uint32_t *n_llm_h, uint32_t *n_llm_w, uint32_t *best_w, uint32_t *best_h) {
    const ds4_qwen4_cfg *c = &g_ds4_qwen4;
    if (!w0 || !h0 || c->vis_patch <= 0 || c->vis_merge <= 0) return false;
    const double mx = (double)(w0 > h0 ? w0 : h0), mn = (double)(w0 < h0 ? w0 : h0);
    if (mx / mn > 200.0) return false;
    const uint64_t p = (uint64_t)c->vis_patch, m = (uint64_t)c->vis_merge, factor = p * m;
    const uint64_t min_px = (c->vis_min_px > 0) ? (uint64_t)c->vis_min_px : 65536u;
    const uint64_t max_px = (c->vis_max_px > 0) ? (uint64_t)c->vis_max_px : 16777216u;
    int64_t h_bar = (int64_t)nearbyint((double)h0 / (double)factor) * (int64_t)factor;
    int64_t w_bar = (int64_t)nearbyint((double)w0 / (double)factor) * (int64_t)factor;
    if (h_bar * w_bar > (int64_t)max_px) {
        const double beta = sqrt(((double)h0 * (double)w0) / (double)max_px);
        h_bar = (int64_t)floor((double)h0 / beta / (double)factor) * (int64_t)factor;
        w_bar = (int64_t)floor((double)w0 / beta / (double)factor) * (int64_t)factor;
        if (h_bar < (int64_t)factor) h_bar = (int64_t)factor;
        if (w_bar < (int64_t)factor) w_bar = (int64_t)factor;
    } else if (h_bar * w_bar < (int64_t)min_px) {
        const double beta = sqrt((double)min_px / ((double)h0 * (double)w0));
        h_bar = (int64_t)ceil((double)h0 * beta / (double)factor) * (int64_t)factor;
        w_bar = (int64_t)ceil((double)w0 * beta / (double)factor) * (int64_t)factor;
    }
    if (h_bar <= 0) h_bar = (int64_t)factor;
    if (w_bar <= 0) w_bar = (int64_t)factor;
    *best_w = (uint32_t)w_bar; *best_h = (uint32_t)h_bar;
    *n_vit_h = (uint32_t)h_bar / (uint32_t)p;
    *n_vit_w = (uint32_t)w_bar / (uint32_t)p;
    *n_llm_h = *n_vit_h / (uint32_t)m;
    *n_llm_w = *n_vit_w / (uint32_t)m;
    return (*n_llm_h > 0u && *n_llm_w > 0u);
}

float *qwen4_image_patches(const uint8_t *bytes, size_t len, uint32_t *n_vit_h, uint32_t *n_vit_w,
                           uint32_t *n_llm_h, uint32_t *n_llm_w, char *err, size_t errn) {
    const ds4_qwen4_cfg *c = &g_ds4_qwen4;
    int w = 0, h = 0;
    uint8_t *rgb = v41_decode_rgb(bytes, len, &w, &h);
    if (!rgb) { snprintf(err, errn, "图片解不开"); return NULL; }
    uint32_t bw = 0, bh = 0;
    if (!qwen4_image_plan((uint32_t)w, (uint32_t)h, n_vit_h, n_vit_w, n_llm_h, n_llm_w, &bw, &bh)) {
        snprintf(err, errn, "图片 %dx%d 超出宽高比或像素限制", w, h);
        v41_decode_free(rgb);
        return NULL;
    }
    uint8_t *px = v41_pil_resize_rgb(rgb, (uint32_t)w, (uint32_t)h, bw, bh);
    v41_decode_free(rgb);
    const uint32_t p = (uint32_t)c->vis_patch, tp = (uint32_t)c->vis_temporal_patch;
    const uint32_t m = (uint32_t)c->vis_merge, nh = *n_vit_h, nw = *n_vit_w;
    const uint32_t pp = p * p, patch_dim = 3u * tp * pp, bh_m = nh / m, bw_m = nw / m;
    float *pt = xmalloc((size_t)nh * nw * patch_dim * sizeof(float));
    for (uint32_t br = 0; br < bh_m; br++) {
        for (uint32_t bc = 0; bc < bw_m; bc++) {
            for (uint32_t ir = 0; ir < m; ir++) {
                for (uint32_t ic = 0; ic < m; ic++) {
                    const uint32_t row = br * m + ir, col = bc * m + ic;
                    const size_t idx = (((size_t)br * bw_m + bc) * m + ir) * m + ic;
                    float *dst = pt + idx * patch_dim;
                    for (uint32_t ch = 0; ch < 3u; ch++) {
                        for (uint32_t ph = 0; ph < p; ph++) {
                            for (uint32_t pw = 0; pw < p; pw++) {
                                const size_t po = ((size_t)(row * p + ph) * bw + (col * p + pw)) * 3u + ch;
                                const float v = ds4_bf16_round_f32((float)px[po] * (2.0f / 255.0f) - 1.0f);
                                for (uint32_t t = 0; t < tp; t++) {
                                    dst[((ch * tp + t) * p + ph) * p + pw] = v;
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    free(px);
    return pt;
}

#ifndef DS4_NO_GPU
static bool q4_stage(const ds4_model *vm, const ds4_tensor *t, ds4_gpu_tensor **slot) {
    if (!t) return false;
    if (*slot && ds4_gpu_tensor_bytes(*slot) < t->bytes) { ds4_gpu_tensor_free(*slot); *slot = NULL; }
    bool ok = true;
    if (!*slot) *slot = v41_alloc(t->bytes, &ok);
    return ok && *slot && ds4_gpu_tensor_write(*slot, 0, tensor_data(vm, t), t->bytes) != 0;
}
static ds4_gpu_tensor *q4_grow(ds4_gpu_tensor **t, uint64_t bytes, bool *ok) {
    if (*t && ds4_gpu_tensor_bytes(*t) >= bytes) return *t;
    if (*t) ds4_gpu_tensor_free(*t);
    *t = v41_alloc(bytes, ok);
    return *t;
}
static void q4_free_list(ds4_gpu_tensor **l, size_t n) {
    for (size_t i = 0; i < n; i++) if (l[i]) { ds4_gpu_tensor_free(l[i]); l[i] = NULL; }
}
static bool q4_vis_proj(ds4_gpu_tensor *out, const ds4_gpu_tensor *W, const ds4_gpu_tensor *b,
                        uint64_t in_dim, uint64_t out_dim, const ds4_gpu_tensor *x, uint32_t n) {
    if (!ds4_gpu_v41_matmul_bf16_dev_tensor(out, W, in_dim, out_dim, x, n)) return false;
    if (b) return ds4_gpu_v41_bias_add_dev_tensor(out, b, n, (uint32_t)out_dim) != 0;
    return ds4_gpu_v41_round_bf16_tensor(out, (uint64_t)n * out_dim) != 0;
}
static bool q4_vis_res(ds4_gpu_tensor *x, const ds4_gpu_tensor *y, uint64_t n) {
    return ds4_gpu_v41_add_tensor(x, y, n) && ds4_gpu_v41_round_bf16_tensor(x, n);
}

typedef struct { ds4_gpu_tensor *x, *al; uint32_t n, nh, nw, n_llm; } q4_vact;

static bool q4_vis_run_images(ds4_engine *e, const v41_image *im, uint32_t n_img, q4_vact *A) {
    const ds4_qwen4_cfg *c = &g_ds4_qwen4;
    const ds4_vision_weights *V = &e->weights.vis;
    const ds4_model *vm = v41_vision_model(e);
    const uint32_t D = (uint32_t)c->vis_dim, H = (uint32_t)c->vis_heads, I = (uint32_t)c->vis_inter;
    const uint32_t M = (uint32_t)c->vis_merge, M2 = M * M;
    const uint32_t PP = 3u * (uint32_t)c->vis_temporal_patch * (uint32_t)c->vis_patch * (uint32_t)c->vis_patch;
    const uint32_t BG = (uint32_t)(sqrt((double)c->vis_pos_num) + 0.5);
    const uint64_t E = DS4_N_EMBD;
    if ((uint32_t)c->vis_pos_num != BG * BG) return false;

    uint32_t nmax = 0, lmax = 0;
    for (uint32_t i = 0; i < n_img; i++) {
        A[i].n = im[i].n_vit_h * im[i].n_vit_w; A[i].nh = im[i].n_vit_h; A[i].nw = im[i].n_vit_w;
        A[i].n_llm = im[i].n_llm_h * im[i].n_llm_w;
        if (A[i].n > nmax) nmax = A[i].n;
        if (A[i].n_llm > lmax) lmax = A[i].n_llm;
    }
    bool ok = true;
    ds4_gpu_tensor *pat = NULL, *xn = NULL, *qkv = NULL, *o = NULL, *hm = NULL, *a1 = NULL;
    ds4_gpu_tensor *w[13] = {0};
    q4_grow(&pat, (uint64_t)nmax * PP * 4u, &ok);
    q4_grow(&xn,  (uint64_t)nmax * D * 4u, &ok);
    q4_grow(&qkv, (uint64_t)nmax * 3u * D * 4u, &ok);
    q4_grow(&o,   (uint64_t)nmax * D * 4u, &ok);
    q4_grow(&hm,  (uint64_t)nmax * I * 4u, &ok);
    q4_grow(&a1,  (uint64_t)lmax * D * M2 * 4u, &ok);
    for (uint32_t i = 0; ok && i < n_img; i++) {
        A[i].x  = v41_alloc((uint64_t)A[i].n * D * 4u, &ok);
        A[i].al = v41_alloc((uint64_t)A[i].n_llm * E * 4u, &ok);
    }
    const double t0 = now_sec();
    if (ok) ok = q4_stage(vm, V->patch_w, &w[0]) && q4_stage(vm, V->patch_b, &w[1]) && q4_stage(vm, V->pos_embed, &w[2]);
    for (uint32_t i = 0; ok && i < n_img; i++) {
        ok = ds4_gpu_tensor_write(pat, 0, im[i].patches, (uint64_t)A[i].n * PP * 4u) != 0;
#ifdef __APPLE__
        const int bg0 = ok ? ds4_gpu_begin_commands() : 0;
        if (ok && !bg0) ok = false;
#endif
        if (ok) ok = q4_vis_proj(A[i].x, w[0], w[1], PP, D, pat, A[i].n) &&
                     ds4_gpu_qwen4_vis_pos_embed_add_tensor(A[i].x, w[2], A[i].nh, A[i].nw, D, BG, M) != 0;
#ifdef __APPLE__
        if (bg0 && (ds4_gpu_end_commands() == 0 || ds4_gpu_synchronize() == 0)) ok = false;
#endif
    }
    for (uint32_t il = 0; ok && il < (uint32_t)c->vis_layers; il++) {
        const ds4_vision_block_weights *b = &V->blk[il];
        ok = q4_stage(vm, b->norm1, &w[0]) && q4_stage(vm, b->norm1_b, &w[1]) &&
             q4_stage(vm, b->qkv_w, &w[2]) && q4_stage(vm, b->qkv_b, &w[3]) &&
             q4_stage(vm, b->o_w, &w[4]) && q4_stage(vm, b->o_b, &w[5]) &&
             q4_stage(vm, b->norm2, &w[6]) && q4_stage(vm, b->norm2_b, &w[7]) &&
             q4_stage(vm, b->up_w, &w[8]) && q4_stage(vm, b->up_b, &w[9]) &&
             q4_stage(vm, b->down_w, &w[10]) && q4_stage(vm, b->down_b, &w[11]);
#ifdef __APPLE__
        const int bg1 = ok ? ds4_gpu_begin_commands() : 0;
        if (ok && !bg1) ok = false;
#endif
        for (uint32_t i = 0; ok && i < n_img; i++) {
            const uint32_t n = A[i].n; ds4_gpu_tensor *x = A[i].x;
            ok = ds4_gpu_qwen4_layer_norm_dev_tensor(xn, x, w[0], w[1], D, n, Q4_VIS_LN_EPS) &&
                 q4_vis_proj(qkv, w[2], w[3], D, 3u * D, xn, n) &&
                 ds4_gpu_qwen4_vis_rope_tensor(qkv, n, A[i].nw, H, D / H, M, c->vis_theta) &&
                 ds4_gpu_v41_dense_attn_tensor(o, qkv, n, H, D / H) &&
                 q4_vis_proj(xn, w[4], w[5], D, D, o, n) && q4_vis_res(x, xn, (uint64_t)n * D) &&
                 ds4_gpu_qwen4_layer_norm_dev_tensor(xn, x, w[6], w[7], D, n, Q4_VIS_LN_EPS) &&
                 q4_vis_proj(hm, w[8], w[9], D, I, xn, n) &&
                 ds4_gpu_qwen4_gelu_tanh_tensor(hm, (uint64_t)n * I) &&
                 q4_vis_proj(xn, w[10], w[11], I, D, hm, n) && q4_vis_res(x, xn, (uint64_t)n * D);
        }
#ifdef __APPLE__
        if (bg1 && (ds4_gpu_end_commands() == 0 || ds4_gpu_synchronize() == 0)) ok = false;
#endif
    }
    if (ok) ok = q4_stage(vm, V->out_norm, &w[0]) && q4_stage(vm, V->out_norm_b, &w[1]) &&
                 q4_stage(vm, V->mm0_w, &w[2]) && q4_stage(vm, V->mm0_b, &w[3]) &&
                 q4_stage(vm, V->mm1_w, &w[4]) && q4_stage(vm, V->mm1_b, &w[5]);
#ifdef __APPLE__
    const int bg2 = ok ? ds4_gpu_begin_commands() : 0;
    if (ok && !bg2) ok = false;
#endif
    for (uint32_t i = 0; ok && i < n_img; i++) {
        ok = ds4_gpu_qwen4_layer_norm_dev_tensor(xn, A[i].x, w[0], w[1], D, A[i].n, Q4_VIS_LN_EPS) &&
             q4_vis_proj(a1, w[2], w[3], (uint64_t)D * M2, (uint64_t)D * M2, xn, A[i].n_llm) &&
             ds4_gpu_v41_gelu_tensor(a1, (uint64_t)A[i].n_llm * D * M2) &&
             q4_vis_proj(A[i].al, w[4], w[5], (uint64_t)D * M2, E, a1, A[i].n_llm);
    }
#ifdef __APPLE__
    if (bg2 && ds4_gpu_end_commands() == 0) ok = false;
#endif
    if (ok && !ds4_gpu_synchronize()) ok = false;
    ds4_gpu_tensor *scr[] = { pat, xn, qkv, o, hm, a1 };
    q4_free_list(scr, sizeof scr / sizeof scr[0]); q4_free_list(w, sizeof w / sizeof w[0]);
    for (uint32_t i = 0; i < n_img; i++) { if (A[i].x) ds4_gpu_tensor_free(A[i].x); A[i].x = NULL; }
    vis_drop_pages(vm);
    if (!ok) {
        fprintf(stderr, "ds4: [qwen4] 视觉塔前向失败(%u 张图)\n", n_img);
        for (uint32_t i = 0; i < n_img; i++) if (A[i].al) { ds4_gpu_tensor_free(A[i].al); A[i].al = NULL; }
    } else {
        fprintf(stderr, "[qwen4] 视觉塔: %u 张图 %.2fs(块按需读入, 用完释放+丢页)\n", n_img, now_sec() - t0);
    }
    return ok;
}

float *qwen4_vision_run(ds4_engine *e, const float *patches, uint32_t n_vit_h, uint32_t n_vit_w,
                        uint32_t *n_llm_h, uint32_t *n_llm_w) {
    const ds4_qwen4_cfg *c = &g_ds4_qwen4;
    if (!c->vis_layers) { fprintf(stderr, "ds4: 这份 Qwen4 GGUF 没带视觉塔\n"); return NULL; }
    v41_image im; memset(&im, 0, sizeof im);
    im.n_vit_h = n_vit_h; im.n_vit_w = n_vit_w;
    im.n_llm_h = n_vit_h / (uint32_t)c->vis_merge; im.n_llm_w = n_vit_w / (uint32_t)c->vis_merge;
    im.patches = (float *)patches;
    q4_vact A; memset(&A, 0, sizeof A);
    if (!q4_vis_run_images(e, &im, 1u, &A)) return NULL;
    const uint64_t E = DS4_N_EMBD;
    float *out = xmalloc((size_t)A.n_llm * E * 4u);
    if (!ds4_gpu_tensor_read(A.al, 0, out, (uint64_t)A.n_llm * E * 4u)) { free(out); out = NULL; }
    ds4_gpu_tensor_free(A.al);
    if (out) { *n_llm_h = im.n_llm_h; *n_llm_w = im.n_llm_w; }
    return out;
}

bool qwen4_vision_encode(ds4_engine *e, struct ds4_v41_images *imgs) {
    if (!imgs || imgs->encoded) return true;
    const ds4_qwen4_cfg *c = &g_ds4_qwen4;
    if (!c->vis_layers) { fprintf(stderr, "ds4: 这份 Qwen4 没带视觉塔\n"); return false; }
    const uint64_t rowb = (uint64_t)DS4_N_EMBD * 4u;
    bool ok = true;
    if (!imgs->embd) imgs->embd = v41_alloc((uint64_t)imgs->n_rows * rowb, &ok);
    q4_vact *A = xcalloc(imgs->n ? imgs->n : 1u, sizeof *A);
    if (ok) ok = q4_vis_run_images(e, imgs->img, imgs->n, A);
    for (uint32_t i = 0; ok && i < imgs->n; i++) {
        v41_image *im = &imgs->img[i];
        ok = ds4_gpu_tensor_copy(imgs->embd, (uint64_t)im->row0 * rowb, A[i].al, 0, (uint64_t)im->n_tok * rowb) != 0;
        if (ok) fprintf(stderr, "[qwen4] 图 %u: %ux%u patch → %ux%u token(span %u)\n",
                        i, im->n_vit_h, im->n_vit_w, im->n_llm_h, im->n_llm_w, im->n_tok);
    }
    for (uint32_t i = 0; i < imgs->n; i++) {
        if (A[i].al) ds4_gpu_tensor_free(A[i].al);
        free(imgs->img[i].patches); imgs->img[i].patches = NULL;
    }
    free(A);
    if (ok && !ds4_gpu_synchronize()) ok = false;
    imgs->encoded = ok ? 1 : 0;
    return ok;
}

static uint64_t q4_fnv1a(const uint8_t *b, size_t n) {
    uint64_t h = 1469598103934665603ULL;
    for (size_t i = 0; i < n; i++) { h ^= b[i]; h *= 1099511628211ULL; }
    return h ? h : 1u;
}

struct ds4_v41_images *qwen4_images_prepare(ds4_engine *e, const int *prompt, int n_prompt,
                                            const ds4_v41_image_src *srcs, int n_imgs,
                                            int **out_tokens, int *out_n, char *err, size_t errn) {
    if (!ds4_engine_v41_has_vision(e)) { snprintf(err, errn, "这份 Qwen4 没带视觉塔, 不能收图片"); return NULL; }
    const int32_t pid = g_ds4_qwen4.image_token_id;
    int nph = 0;
    for (int i = 0; i < n_prompt; i++) nph += prompt[i] == pid;
    if (nph != n_imgs) { snprintf(err, errn, "提示里 %d 个图片占位, 却给了 %d 张图", nph, n_imgs); return NULL; }
    struct ds4_v41_images *S = xcalloc(1, sizeof *S);
    S->img = xcalloc((size_t)(n_imgs > 0 ? n_imgs : 1), sizeof(v41_image)); S->n = (uint32_t)n_imgs;
    uint64_t total = (uint64_t)n_prompt;
    for (int i = 0; i < n_imgs; i++) {
        v41_image *im = &S->img[i];
        im->patches = qwen4_image_patches(srcs[i].data, srcs[i].len, &im->n_vit_h, &im->n_vit_w,
                                          &im->n_llm_h, &im->n_llm_w, err, errn);
        if (!im->patches) { ds4_v41_images_free(S); return NULL; }
        im->n_tok = im->n_llm_h * im->n_llm_w;
        im->sig = q4_fnv1a(srcs[i].data, srcs[i].len);
        im->row0 = S->n_rows; S->n_rows += im->n_tok;
        total += im->n_tok - 1u;
    }
    if (total > (uint64_t)g_ds4_qwen4.ctx) {
        snprintf(err, errn, "图片展开后提示 %llu token 超过上下文 %u", (unsigned long long)total, g_ds4_qwen4.ctx);
        ds4_v41_images_free(S);
        return NULL;
    }
    int32_t *tok = xmalloc((size_t)total * 4u);
    S->row_of = xmalloc((size_t)total * 4u); S->sig_of = xmalloc((size_t)total * 8u);
    S->mrope_pos = xmalloc((size_t)total * 3u * sizeof(int32_t));
    uint32_t k = 0, ii = 0;
    int32_t cur_pos = 0;
    for (int i = 0; i < n_prompt; i++) {
        if (prompt[i] != pid) {
            tok[k] = prompt[i]; S->row_of[k] = -1; S->sig_of[k] = 0;
            S->mrope_pos[(size_t)k * 3u + 0u] = cur_pos;
            S->mrope_pos[(size_t)k * 3u + 1u] = cur_pos;
            S->mrope_pos[(size_t)k * 3u + 2u] = cur_pos;
            cur_pos++; k++; continue;
        }
        v41_image *im = &S->img[ii++];
        im->start = k;
        for (uint32_t gh = 0; gh < im->n_llm_h; gh++) {
            for (uint32_t gw = 0; gw < im->n_llm_w; gw++) {
                const uint32_t j = gh * im->n_llm_w + gw;
                tok[k] = pid; S->row_of[k] = (int32_t)(im->row0 + j); S->sig_of[k] = im->sig;
                S->mrope_pos[(size_t)k * 3u + 0u] = cur_pos;
                S->mrope_pos[(size_t)k * 3u + 1u] = cur_pos + (int32_t)gh;
                S->mrope_pos[(size_t)k * 3u + 2u] = cur_pos + (int32_t)gw;
                k++;
            }
        }
        cur_pos += (int32_t)(im->n_llm_h > im->n_llm_w ? im->n_llm_h : im->n_llm_w);
    }
    S->np = k;
    S->rope_delta = cur_pos - (int32_t)k;
    *out_tokens = tok; *out_n = (int)k;
    return S;
}

uint64_t qwen4_images_bytes(const struct ds4_v41_images *S) {
    if (!S) return 0;
    const ds4_qwen4_cfg *c = &g_ds4_qwen4;
    const uint64_t D = (uint64_t)c->vis_dim, I = (uint64_t)c->vis_inter, M2 = (uint64_t)c->vis_merge * c->vis_merge;
    const uint64_t E = DS4_N_EMBD, PP = 3u * (uint64_t)c->vis_temporal_patch * c->vis_patch * c->vis_patch;
    uint64_t peak = 0, xs = 0;
    for (uint32_t i = 0; i < S->n; i++) {
        const uint64_t n = (uint64_t)S->img[i].n_vit_h * S->img[i].n_vit_w;
        const uint64_t nl = (uint64_t)S->img[i].n_llm_h * S->img[i].n_llm_w;
        const uint64_t b = n * (PP + 5u * D + I) * 4u + nl * D * M2 * 4u;
        if (b > peak) peak = b;
        xs += n * D * 4u + nl * E * 4u;
    }
    const uint64_t wstage = (D * 3u * D + D * D + D * I + I * D + D * M2 * D * M2 + D * M2 * E) * 2u;
    return peak + xs + wstage + (uint64_t)S->n_rows * E * 4u;
}
#endif /* !DS4_NO_GPU */
