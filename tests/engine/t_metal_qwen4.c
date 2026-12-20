/* t_metal_qwen4.c — Qwen4-35B-A3B Metal kernel regression tests vs CPU scalar goldens (no model file needed). */
#include "test_internal.h"
#if !defined(DS4_NO_GPU) && defined(__APPLE__)
#include "young_gpu_v41.h"
#include "young_gpu_qwen4.h"

static void put16(uint8_t *p, uint16_t v) { memcpy(p, &v, 2); }
static void put32(uint8_t *p, uint32_t v) { memcpy(p, &v, 4); }
static void put64(uint8_t *p, uint64_t v) { memcpy(p, &v, 8); }
static uint16_t f32_to_bf16_u16(float x) { float r = test_v41_bf16r(x); uint32_t u; memcpy(&u, &r, 4); return (uint16_t)(u >> 16); }
static float bf16_u16_to_f32(uint16_t h) { uint32_t u = (uint32_t)h << 16; float f; memcpy(&f, &u, 4); return f; }

static void free_ts(ds4_gpu_tensor **ts, size_t n) { for (size_t i = 0; i < n; i++) ds4_gpu_tensor_free(ts[i]); }
#define FREE_TS(...) do { ds4_gpu_tensor *_t[] = { __VA_ARGS__ }; free_ts(_t, sizeof(_t) / sizeof(_t[0])); } while (0)
static void q4_rope_vec(float *x, uint32_t d_dim, uint32_t pos, uint32_t n_rot, float theta) {
    const uint32_t half = n_rot >> 1;
    float tmp[256]; memcpy(tmp, x, d_dim * 4u);
    for (uint32_t p = 0; p < half; p++) {
        const float ang = (float)pos * powf(theta, -2.0f * (float)p / (float)n_rot);
        const float c = test_v41_bf16r(cosf(ang)), s = test_v41_bf16r(sinf(ang));
        x[p]        = test_v41_bf16r(test_v41_bf16r(tmp[p] * c) - test_v41_bf16r(tmp[p + half] * s));
        x[p + half] = test_v41_bf16r(test_v41_bf16r(tmp[p + half] * c) + test_v41_bf16r(tmp[p] * s));
    }
}

static void test_q4_hc_ple_mtp(void) {
    const uint32_t V = 32u, D = 64u, N = 3u, HC = 4u, K = 3u, DIL = 2u, HLEN = (K - 1u) * DIL;
    TEST_ASSERT(test_v41_model_begin(1u << 20));
    const uint64_t off_emb = test_v41_model_alloc((uint64_t)V * D * 2u);
    const uint64_t off_nw  = test_v41_model_alloc((uint64_t)HC * D * 4u);
    const uint64_t off_cw  = test_v41_model_alloc((uint64_t)HC * D * K * 4u);
    float w_emb[32 * 64], w_nw[4 * 64], w_cw[4 * 64 * 3];
    for (uint32_t i = 0; i < V * D; i++) { const float v = test_v41_bf16r(test_v41_randf()); w_emb[i] = v; put16(test_v41_model_ptr(off_emb) + i * 2u, f32_to_bf16_u16(v)); }
    for (uint32_t i = 0; i < HC * D; i++) { w_nw[i] = 0.5f + 0.5f * test_v41_randf(); put32(test_v41_model_ptr(off_nw) + i * 4u, 0); memcpy(test_v41_model_ptr(off_nw) + i * 4u, &w_nw[i], 4); }
    for (uint32_t i = 0; i < HC * D * K; i++) { w_cw[i] = 0.3f * test_v41_randf(); memcpy(test_v41_model_ptr(off_cw) + i * 4u, &w_cw[i], 4); }
    TEST_ASSERT(test_v41_map());

    /* embed_bf16 + out-of-range check */
    int32_t toks[3] = { 5, -1, 17 };
    float got[4 * 64 * 3], ref[4 * 64 * 3];
    ds4_gpu_tensor *tt = test_v41_tensor(toks, 12u), *to = test_v41_tensor(NULL, (uint64_t)N * HC * D * 4u);
    TEST_ASSERT(ds4_gpu_qwen4_embed_bf16_tensor(to, tt, test_v41_model_map(), test_v41_model_size(), off_emb, V, N, D) != 0);
    TEST_ASSERT(test_v41_read(to, got, (uint64_t)N * D * 4u));
    for (uint32_t t = 0; t < N; t++) for (uint32_t d = 0; d < D; d++) ref[t * D + d] = (toks[t] >= 0) ? w_emb[(uint32_t)toks[t] * D + d] : 0.f;
    test_v41_cmp("q4 embed_bf16", got, ref, (uint64_t)N * D, 1e-6f, 1e-6f);

    /* group_rmsnorm */
    float x[3 * 4 * 64]; test_v41_fill_bf16(x, (uint64_t)N * HC * D, 1.0f);
    ds4_gpu_tensor *tx = test_v41_tensor(x, sizeof x);
    TEST_ASSERT(ds4_gpu_qwen4_group_rmsnorm_tensor(to, tx, test_v41_model_map(), test_v41_model_size(), off_nw, HC, D, N, 1e-6f, 1) != 0);
    TEST_ASSERT(test_v41_read(to, got, sizeof x));
    for (uint32_t t = 0; t < N; t++) for (uint32_t g = 0; g < HC; g++) {
        float ss = 0.f; const float *xr = x + (t * HC + g) * D;
        for (uint32_t d = 0; d < D; d++) ss += xr[d] * xr[d];
        const float inv = 1.f / sqrtf(ss / (float)D + 1e-6f);
        for (uint32_t d = 0; d < D; d++) ref[(t * HC + g) * D + d] = test_v41_bf16r((xr[d] * inv) * w_nw[g * D + d]);
    }
    test_v41_cmp("q4 group_rmsnorm", got, ref, (uint64_t)N * HC * D, 1e-4f, 1e-4f);

    /* hc_silu_div, hc_mix, hc_inject, mtp_fuse_add */
    float mid[3 * 16]; test_v41_fill_bf16(mid, 48u, 1.0f);
    ds4_gpu_tensor *tmid = test_v41_tensor(mid, sizeof mid);
    TEST_ASSERT(ds4_gpu_qwen4_hc_silu_div_tensor(tmid, 48u, (float)HC) != 0);
    TEST_ASSERT(test_v41_read(tmid, got, sizeof mid));
    for (uint32_t i = 0; i < 48u; i++) { float v = test_v41_bf16r(test_v41_bf16r(mid[i]) / (float)HC); ref[i] = test_v41_bf16r(v / (1.f + expf(-v))); }
    test_v41_cmp("q4 hc_silu_div", got, ref, 48u, 1e-4f, 1e-4f);

    float up[3 * 4 * 64], inj[3 * 4], sub[3 * 64];
    test_v41_fill_bf16(up, sizeof up / 4u, 1.0f); test_v41_fill_bf16(inj, 12u, 1.0f); test_v41_fill_bf16(sub, 3u * D, 1.0f);
    ds4_gpu_tensor *tup = test_v41_tensor(up, sizeof up), *tinj = test_v41_tensor(inj, sizeof inj), *tsub = test_v41_tensor(sub, sizeof sub);
    TEST_ASSERT(ds4_gpu_qwen4_hc_mix_tensor(tsub, tx, tup, HC, D, N) != 0 && test_v41_read(tsub, got, sizeof sub));
    for (uint32_t t = 0; t < N; t++) for (uint32_t d = 0; d < D; d++) {
        float acc = 0.f; for (uint32_t c = 0; c < HC; c++) { float u = test_v41_bf16r(up[(t * HC + c) * D + d]); acc += test_v41_bf16r(test_v41_bf16r(1.f / (1.f + expf(-u))) * x[(t * HC + c) * D + d]); }
        ref[t * D + d] = test_v41_bf16r(acc / (float)HC);
    }
    test_v41_cmp("q4 hc_mix", got, ref, (uint64_t)N * D, 1e-4f, 1e-4f);

    /* PLE gate + conv_add + conv_save/restore */
    float kn[3 * 4 * 64], qn[3 * 4 * 64], val[3 * 64], hist[4 * 4 * 64] = {0}, gvn[3 * 4 * 64];
    test_v41_fill_bf16(kn, sizeof kn / 4u, 1.0f); test_v41_fill_bf16(qn, sizeof qn / 4u, 1.0f);
    test_v41_fill_bf16(val, sizeof val / 4u, 1.0f); test_v41_fill_bf16(gvn, sizeof gvn / 4u, 1.0f);
    ds4_gpu_tensor *tkn = test_v41_tensor(kn, sizeof kn), *tqn = test_v41_tensor(qn, sizeof qn), *tval = test_v41_tensor(val, sizeof val);
    ds4_gpu_tensor *thist = test_v41_tensor(hist, sizeof hist), *tgvn = test_v41_tensor(gvn, sizeof gvn), *tgv = test_v41_tensor(NULL, sizeof kn);
    TEST_ASSERT(ds4_gpu_qwen4_ple_gate_tensor(tgv, tkn, tqn, tval, HC, D, N) != 0 && test_v41_read(tgv, got, sizeof kn));
    for (uint32_t t = 0; t < N; t++) for (uint32_t c = 0; c < HC; c++) {
        float dot = 0.f; for (uint32_t d = 0; d < D; d++) dot += test_v41_bf16r(kn[(t * HC + c) * D + d] * qn[(t * HC + c) * D + d]);
        float g = dot / sqrtf((float)D); g = copysignf(sqrtf(fmaxf(fabsf(g), 1e-6f)), g);
        float s = test_v41_bf16r(1.f / (1.f + expf(-test_v41_bf16r(g))));
        for (uint32_t d = 0; d < D; d++) ref[(t * HC + c) * D + d] = test_v41_bf16r(s * test_v41_bf16r(val[t * D + d]));
    }
    test_v41_cmp("q4 ple_gate", got, ref, (uint64_t)N * HC * D, 1e-4f, 1e-4f);

    float hc_c[3 * 4 * 64]; memcpy(hc_c, x, sizeof x);
    ds4_gpu_tensor *thc = test_v41_tensor(hc_c, sizeof hc_c), *tsav = test_v41_tensor(NULL, (HLEN + N) * HC * D * 4u);
    TEST_ASSERT(ds4_gpu_qwen4_conv_save_tensor(tsav, thist, tgvn, HLEN, HC * D, N, 0) != 0);
    TEST_ASSERT(ds4_gpu_qwen4_ple_conv_add_tensor(thc, thist, tgvn, tgv, test_v41_model_map(), test_v41_model_size(), off_cw, HC * D, DIL, K, N) != 0);
    TEST_ASSERT(test_v41_read(thc, got, sizeof x));
    for (uint32_t t = 0; t < N; t++) for (uint32_t c = 0; c < HC * D; c++) {
        float acc = 0.f; for (uint32_t k = 0; k < K; k++) { int st = (int)t - (int)((K - 1u - k) * DIL); if (st >= 0) acc += gvn[st * HC * D + c] * w_cw[c * K + k]; }
        float ab = test_v41_bf16r(acc), act = test_v41_bf16r(ab / (1.f + expf(-ab)));
        ref[t * HC * D + c] = test_v41_bf16r(x[t * HC * D + c] + test_v41_bf16r(ref[t * HC * D + c] + act));
    }
    test_v41_cmp("q4 ple_conv_add", got, ref, (uint64_t)N * HC * D, 1e-4f, 1e-4f);
    TEST_ASSERT(ds4_gpu_qwen4_conv_restore_tensor(thist, tsav, HLEN, HC * D, 2u) != 0 && test_v41_read(thist, got, sizeof hist));
    test_v41_cmp("q4 conv_restore row1", got + (HLEN - 1u) * HC * D, gvn + HC * D, HC * D, 1e-6f, 1e-6f);

    /* argmax_prob */
    float lg[2 * 512]; test_v41_fill_bf16(lg, 1024u, 2.0f); lg[512 + 317] = 9.5f;
    ds4_gpu_tensor *tlg = test_v41_tensor(lg, sizeof lg), *tam = test_v41_tensor(NULL, 16u);
    TEST_ASSERT(ds4_gpu_qwen4_argmax_prob_tensor(tam, tlg, 1u, 512u) != 0);
    int32_t am[2]; float amp[2];
    TEST_ASSERT(ds4_gpu_tensor_read(tam, 0, am, 8u)); memcpy(amp, am, 8u);
    double exs = 0.0; for (uint32_t i = 0; i < 512u; i++) exs += exp((double)(lg[512 + i] - 9.5f));
    TEST_ASSERT(am[0] == 317 && fabsf(amp[1] - (float)(1.0 / exs)) < 1e-4f);
    FREE_TS(tt, to, tx, tmid, tup, tinj, tsub, tkn, tqn, tval, thist, tgvn, tgv, thc, tsav, tlg, tam);
}

static void gdn_cpu_ref(float *out, float *S, const float *qkv_c, const float *ar, const float *br,
                        const float *zg, const float *aw, const float *dt, const float *nw, uint32_t n_tok) {
    for (uint32_t t = 0; t < n_tok; t++) for (uint32_t h = 0; h < 32u; h++) {
        const uint32_t kh = h >> 1; const float *row = qkv_c + t * 8192u;
        float q[128], k[128], o[128], rq = 0.f, rk = 0.f, ro = 0.f;
        for (uint32_t d = 0; d < 128u; d++) { rq += row[kh * 128u + d] * row[kh * 128u + d]; rk += row[2048u + kh * 128u + d] * row[2048u + kh * 128u + d]; }
        const float iq = 1.f / sqrtf(rq + 1e-6f) / sqrtf(128.f), ik = 1.f / sqrtf(rk + 1e-6f);
        for (uint32_t d = 0; d < 128u; d++) { q[d] = row[kh * 128u + d] * iq; k[d] = row[2048u + kh * 128u + d] * ik; }
        const float x = test_v41_bf16r(ar[t * 32u + h]) + dt[h];
        const float sp = x > 20.f ? x : log1pf(expf(x));
        const float dec = expf(aw[h] * sp), beta = test_v41_bf16r(1.f / (1.f + expf(-test_v41_bf16r(br[t * 32u + h]))));
        float *Sh = S + h * 128u * 128u;
        for (uint32_t j = 0; j < 128u; j++) {
            float km = 0.f, oj = 0.f;
            for (uint32_t i = 0; i < 128u; i++) { Sh[i * 128u + j] *= dec; km += Sh[i * 128u + j] * k[i]; }
            const float del = (row[4096u + h * 128u + j] - km) * beta;
            for (uint32_t i = 0; i < 128u; i++) { Sh[i * 128u + j] += k[i] * del; oj += Sh[i * 128u + j] * q[i]; }
            o[j] = test_v41_bf16r(oj); ro += o[j] * o[j];
        }
        const float inv = 1.f / sqrtf(ro / 128.f + 1e-6f);
        for (uint32_t j = 0; j < 128u; j++) {
            const float on = test_v41_bf16r(test_v41_bf16r(o[j] * inv) * nw[j]);
            out[t * 4096u + h * 128u + j] = test_v41_bf16r(on / (1.f + expf(-test_v41_bf16r(zg[t * 4096u + h * 128u + j]))));
        }
    }
}

static void test_q4_gdn(void) {
    const uint32_t N = 4u;
    TEST_ASSERT(test_v41_model_begin(1u << 20));
    const uint64_t oa = test_v41_model_alloc(128u), od = test_v41_model_alloc(128u), on = test_v41_model_alloc(512u);
    float aw[32], dt[32], nw[128];
    for (uint32_t i = 0; i < 32u; i++) { aw[i] = -0.3f - 0.1f * (i & 3u); dt[i] = 0.2f * test_v41_randf(); }
    for (uint32_t i = 0; i < 128u; i++) nw[i] = 0.8f + 0.3f * test_v41_randf();
    memcpy(test_v41_model_ptr(oa), aw, 128u); memcpy(test_v41_model_ptr(od), dt, 128u); memcpy(test_v41_model_ptr(on), nw, 512u);
    TEST_ASSERT(test_v41_map());

    float *qkvc = malloc((size_t)N * 8192u * 4u), *zg = malloc((size_t)N * 4096u * 4u), *ar = malloc((size_t)N * 32u * 4u), *br = malloc((size_t)N * 32u * 4u);
    float *S_init = calloc(32u * 128u * 128u, 4u), *S_ref2 = calloc(32u * 128u * 128u, 4u), *out_ref = malloc((size_t)N * 4096u * 4u), *got = malloc((size_t)N * 4096u * 4u), *S_got = malloc(32u * 128u * 128u * 4u);
    test_v41_fill_bf16(qkvc, N * 8192u, 0.5f); test_v41_fill_bf16(zg, N * 4096u, 1.0f); test_v41_fill_bf16(ar, N * 32u, 1.0f); test_v41_fill_bf16(br, N * 32u, 1.0f);
    for (uint32_t i = 0; i < 32u * 128u * 128u; i++) S_init[i] = 0.05f * test_v41_randf();
    memcpy(S_ref2, S_init, 32u * 128u * 128u * 4u);
    gdn_cpu_ref(out_ref, S_ref2, qkvc, ar, br, zg, aw, dt, nw, 2u);
    memcpy(S_ref2, S_init, 32u * 128u * 128u * 4u);
    float *S_ref4 = calloc(32u * 128u * 128u, 4u); memcpy(S_ref4, S_init, 32u * 128u * 128u * 4u);
    gdn_cpu_ref(out_ref, S_ref4, qkvc, ar, br, zg, aw, dt, nw, N);

    ds4_gpu_tensor *tS = test_v41_tensor(S_init, 32u * 128u * 128u * 4u), *tSa = test_v41_tensor(NULL, 32u * 128u * 128u * 4u);
    ds4_gpu_tensor *tqkvc = test_v41_tensor(qkvc, (uint64_t)N * 8192u * 4u), *ta = test_v41_tensor(ar, N * 32u * 4u), *tb = test_v41_tensor(br, N * 32u * 4u), *tz = test_v41_tensor(zg, (uint64_t)N * 4096u * 4u);
    ds4_gpu_tensor *tout = test_v41_tensor(NULL, (uint64_t)N * 4096u * 4u), *tsq = test_v41_tensor(NULL, (uint64_t)N * 8192u * 4u), *tsa = test_v41_tensor(NULL, N * 32u * 4u), *tsb = test_v41_tensor(NULL, N * 32u * 4u);
    TEST_ASSERT(ds4_gpu_qwen4_gdn_step_verify_tensor(tout, tS, tSa, tsq, tsa, tsb, tqkvc, ta, tb, tz, test_v41_model_map(), test_v41_model_size(), oa, od, on, N, 1e-6f) != 0);
    TEST_ASSERT(test_v41_read(tout, got, (uint64_t)N * 4096u * 4u));
    test_v41_cmp("q4 gdn_step_verify n=4", got, out_ref, N * 4096u, 2e-3f, 5e-4f);
    TEST_ASSERT(ds4_gpu_qwen4_gdn_replay_tensor(tSa, tS, tsq, tsa, tsb, test_v41_model_map(), test_v41_model_size(), oa, od, 2u, 1e-6f) != 0);
    gdn_cpu_ref(out_ref, S_ref2, qkvc, ar, br, zg, aw, dt, nw, 2u);
    TEST_ASSERT(test_v41_read(tSa, S_got, 32u * 128u * 128u * 4u));
    test_v41_cmp("q4 gdn_replay k=2 S", S_got, S_ref2, 32u * 128u * 128u, 5e-4f, 1e-4f);

    FREE_TS(tS, tSa, tqkvc, ta, tb, tz, tout, tsq, tsa, tsb);
    free(qkvc); free(zg); free(ar); free(br); free(S_init); free(S_ref2); free(S_ref4); free(out_ref); free(got); free(S_got);
}

static void test_q4_router_qsa(void) {
    const uint32_t NH = 16u, NKV = 2u, HD = 256u, ROT = 64u, IHD = 4u, IDM = 128u, RAT = 4u, BUD = 2u, N = 12u;
    TEST_ASSERT(test_v41_model_begin(1u << 20));
    const uint64_t oqn = test_v41_model_alloc(HD * 4u), okn = test_v41_model_alloc(HD * 4u);
    const uint64_t oiqn = test_v41_model_alloc(IDM * 4u), oikn = test_v41_model_alloc(IDM * 4u);
    float nw[256]; for (uint32_t i = 0; i < 256u; i++) nw[i] = 0.7f + 0.4f * test_v41_randf();
    memcpy(test_v41_model_ptr(oqn), nw, HD * 4u); memcpy(test_v41_model_ptr(okn), nw, HD * 4u);
    memcpy(test_v41_model_ptr(oiqn), nw, IDM * 4u); memcpy(test_v41_model_ptr(oikn), nw, IDM * 4u);
    TEST_ASSERT(test_v41_map());

    /* router + rb_override */
    float rlog[4 * 32], rrb[32], rw[4 * 4], rw_ref[4 * 4]; int32_t sel[4 * 4];
    test_v41_fill_bf16(rlog, 128u, 1.5f); for (uint32_t e = 0; e < 32u; e++) rrb[e] = (e == 7u) ? 50.0f : 0.0f;
    ds4_gpu_tensor *trlog = test_v41_tensor(rlog, sizeof rlog), *tsel = test_v41_tensor(NULL, sizeof sel), *trw = test_v41_tensor(NULL, sizeof rw);
    TEST_ASSERT(ds4_gpu_qwen4_set_rb_override(0u, rrb, 32u) != 0);
    TEST_ASSERT(ds4_gpu_qwen4_router_tensor(tsel, trw, trlog, 0u, 4u, 32u, 4u) != 0);
    TEST_ASSERT(ds4_gpu_tensor_read(tsel, 0, sel, sizeof sel) && ds4_gpu_tensor_read(trw, 0, rw, sizeof rw));
    TEST_ASSERT(sel[0] == 7 && sel[4] == 7 && sel[8] == 7 && sel[12] == 7);
    TEST_ASSERT(ds4_gpu_qwen4_router_fixed_tensor(trw, tsel, trlog, 4u, 32u, 4u) != 0 && test_v41_read(trw, rw_ref, sizeof rw_ref));
    test_v41_cmp("q4 router_fixed vs rb", rw, rw_ref, 16u, 1e-5f, 1e-5f);
    TEST_ASSERT(ds4_gpu_qwen4_set_rb_override(UINT32_MAX, NULL, 0u) != 0);

    /* qkv_prep + indexer + qsa_attn prefill n=12 sparse (pos >= 8 => sparse ng_comp=3 > BUD=2) */
    const uint32_t cap = 32u;
    float *qg = malloc(N * NH * 2u * HD * 4u), *ki = malloc(N * NKV * HD * 4u), *vi = malloc(N * NKV * HD * 4u);
    float *iqi = malloc(N * IHD * IDM * 4u), *iki = malloc(N * IDM * 4u), *out = malloc(N * NH * HD * 4u), *ref = malloc(N * NH * HD * 4u);
    test_v41_fill_bf16(qg, N * NH * 2u * HD, 1.f); test_v41_fill_bf16(ki, N * NKV * HD, 1.f); test_v41_fill_bf16(vi, N * NKV * HD, 1.f);
    test_v41_fill_bf16(iqi, N * IHD * IDM, 1.f); test_v41_fill_bf16(iki, N * IDM, 1.f);
    ds4_gpu_tensor *tq = test_v41_tensor(NULL, N * NH * HD * 4u), *tg = test_v41_tensor(NULL, N * NH * HD * 4u);
    ds4_gpu_tensor *tkc = test_v41_tensor(NULL, cap * NKV * HD * 2u), *tvc = test_v41_tensor(NULL, cap * NKV * HD * 2u);
    ds4_gpu_tensor *tqg = test_v41_tensor(qg, N * NH * 2u * HD * 4u), *tki = test_v41_tensor(ki, N * NKV * HD * 4u), *tvi = test_v41_tensor(vi, N * NKV * HD * 4u);
    ds4_gpu_tensor *tiq = test_v41_tensor(NULL, N * IHD * IDM * 4u), *tikc = test_v41_tensor(NULL, (cap / RAT + 2u) * IDM * 2u);
    ds4_gpu_tensor *tikr = test_v41_tensor(NULL, RAT * IDM * 4u), *tiqi = test_v41_tensor(iqi, N * IHD * IDM * 4u), *tiki = test_v41_tensor(iki, N * IDM * 4u);
    ds4_gpu_tensor *tscr = test_v41_tensor(NULL, N * 16u * 4u), *ttop = test_v41_tensor(NULL, N * BUD * 4u), *to = test_v41_tensor(NULL, N * NH * HD * 4u);
    TEST_ASSERT(ds4_gpu_tensor_fill_f32(tikr, 0.f, RAT * IDM) != 0);
    TEST_ASSERT(ds4_gpu_qwen4_qkv_prep_tensor(tq, tg, tkc, tvc, tqg, tki, tvi, test_v41_model_map(), test_v41_model_size(), oqn, okn, N, 0u, NULL, NH, NKV, HD, ROT, 10000.f, 1e-6f, NULL) != 0);
    TEST_ASSERT(ds4_gpu_qwen4_indexer_prep_tensor(tiq, tikc, tikr, tiqi, tiki, test_v41_model_map(), test_v41_model_size(), oiqn, oikn, N, 0u, NULL, IHD, IDM, RAT, ROT, 10000.f, 1e-6f, NULL) != 0);
    TEST_ASSERT(ds4_gpu_qwen4_qsa_attn_tensor(to, tscr, ttop, tq, tiq, tkc, tvc, tikc, tg, N, 0u, NULL, N - 1u, NH, NKV, HD, IHD, IDM, RAT, BUD) != 0);
    TEST_ASSERT(test_v41_read(to, out, N * NH * HD * 4u));
    /* Verify decode path n=1 matches token 11 of prefill when re-evaluated at pos0=11 with same topk */
    float *q11 = malloc(NH * HD * 4u), *g11 = malloc(NH * HD * 4u), *iq11 = malloc(IHD * IDM * 4u);
    TEST_ASSERT(ds4_gpu_tensor_read(tq, (uint64_t)(N - 1u) * NH * HD * 4u, q11, NH * HD * 4u));
    TEST_ASSERT(ds4_gpu_tensor_read(tg, (uint64_t)(N - 1u) * NH * HD * 4u, g11, NH * HD * 4u));
    TEST_ASSERT(ds4_gpu_tensor_read(tiq, (uint64_t)(N - 1u) * IHD * IDM * 4u, iq11, IHD * IDM * 4u));
    ds4_gpu_tensor *tq1 = test_v41_tensor(q11, NH * HD * 4u), *tg1 = test_v41_tensor(g11, NH * HD * 4u), *tiq1 = test_v41_tensor(iq11, IHD * IDM * 4u);
    ds4_gpu_tensor *tscr1 = test_v41_tensor(NULL, 16u * 4u), *ttop1 = test_v41_tensor(NULL, BUD * 4u), *to1 = test_v41_tensor(NULL, NH * HD * 4u);
    TEST_ASSERT(ds4_gpu_qwen4_qsa_attn_tensor(to1, tscr1, ttop1, tq1, tiq1, tkc, tvc, tikc, tg1, 1u, N - 1u, NULL, N - 1u, NH, NKV, HD, IHD, IDM, RAT, BUD) != 0);
    TEST_ASSERT(test_v41_read(to1, ref, NH * HD * 4u));
    test_v41_cmp("q4 qsa prefill vs dec_split n=1", out + (N - 1u) * NH * HD, ref, NH * HD, 5e-4f, 1e-4f);

    /* CPU reference check for dense token 0 vs q4_rope_vec */
    float q0[256], v0[256]; float ss0 = 0.f;
    for (uint32_t d = 0; d < HD; d++) { ss0 += qg[d] * qg[d]; v0[d] = bf16_u16_to_f32(f32_to_bf16_u16(vi[d])); }
    float invq = 1.f / sqrtf(ss0 / (float)HD + 1e-6f);
    for (uint32_t d = 0; d < HD; d++) q0[d] = test_v41_bf16r((qg[d] * invq) * nw[d]);
    q4_rope_vec(q0, HD, 0u, ROT, 10000.f);
    for (uint32_t d = 0; d < HD; d++) ref[d] = test_v41_bf16r(v0[d] * test_v41_bf16r(1.f / (1.f + expf(-test_v41_bf16r(qg[HD + d])))));
    test_v41_cmp("q4 qkv_prep+qsa tok0", out, ref, HD, 1e-4f, 1e-4f);

    FREE_TS(trlog, tsel, trw, tq, tg, tkc, tvc, tqg, tki, tvi, tiq, tikc, tikr, tiqi, tiki, tscr, ttop, to, tq1, tg1, tiq1, tscr1, ttop1, to1);
    free(qg); free(ki); free(vi); free(iqi); free(iki); free(out); free(ref); free(q11); free(g11); free(iq11);
    /* Large-ctx fast indexer parity (ng_comp=1024, ng_budget=128, n_tok=2, with deliberate ties & pos_dev). */
    const uint32_t NG = 1024u, NB = 128u, NT = 2u, KP = NG * RAT;
    float *fiq = malloc(NT * IHD * IDM * 4u), *fsc = malloc(NT * NG * 4u), *ref_sc = malloc(NT * NG * 4u);
    uint16_t *fik = malloc(NG * IDM * 2u); int32_t *ftop = malloc(NT * NB * 4u), *rtop = malloc(NT * NB * 4u), pdev[2] = { (int32_t)(KP - 5u), (int32_t)(KP - 1u) };
    test_v41_fill_bf16(fiq, NT * IHD * IDM, 1.f);
    for (uint32_t g = 0; g < NG; g++) for (uint32_t d = 0; d < IDM; d++) fik[g * IDM + d] = (g > 500u && g < 540u) ? fik[500u * IDM + d] : f32_to_bf16_u16(test_v41_randf());
    ds4_gpu_tensor *tfq = test_v41_tensor(NULL, NT * NH * HD * 4u), *tfg = test_v41_tensor(NULL, NT * NH * HD * 4u), *tfk = test_v41_tensor(NULL, KP * NKV * HD * 2u), *tfv = test_v41_tensor(NULL, KP * NKV * HD * 2u);
    ds4_gpu_tensor *tfiq = test_v41_tensor(fiq, NT * IHD * IDM * 4u), *tfik = test_v41_tensor(fik, NG * IDM * 2u), *tfsc = test_v41_tensor(NULL, NT * NG * 4u), *tftp = test_v41_tensor(NULL, NT * NB * 4u), *tfo = test_v41_tensor(NULL, NT * NH * HD * 4u), *tfp = test_v41_tensor(pdev, sizeof pdev);
    TEST_ASSERT(ds4_gpu_tensor_fill_f32(tfq, 0.f, NT * NH * HD) && ds4_gpu_tensor_fill_f32(tfg, 0.f, NT * NH * HD) && ds4_gpu_tensor_fill_f32(tfk, 0.f, KP * NKV * HD / 2u) && ds4_gpu_tensor_fill_f32(tfv, 0.f, KP * NKV * HD / 2u));
    TEST_ASSERT(ds4_gpu_qwen4_qsa_attn_tensor(tfo, tfsc, tftp, tfq, tfiq, tfk, tfv, tfik, tfg, NT, 0u, tfp, KP - 1u, NH, NKV, HD, IHD, IDM, RAT, NB) != 0);
    TEST_ASSERT(test_v41_read(tfsc, fsc, NT * NG * 4u) && ds4_gpu_tensor_read(tftp, 0, ftop, NT * NB * 4u));
    for (uint32_t t = 0; t < NT; t++) {
        const uint32_t ngc = ((uint32_t)pdev[t] + 1u) / RAT;
        for (uint32_t g = 0; g < ngc; g++) {
            float tot = 0.f;
            for (uint32_t h = 0; h < IHD; h++) { float dot = 0.f; for (uint32_t d = 0; d < IDM; d++) dot += fiq[(t * IHD + h) * IDM + d] * bf16_u16_to_f32(fik[g * IDM + d]); tot += fmaxf(0.f, dot / sqrtf((float)IDM)); }
            ref_sc[t * NG + g] = tot;
        }
        test_v41_cmp("q4 idx_score_fast", fsc + t * NG, ref_sc + t * NG, ngc, 1e-4f, 1e-5f);
        uint32_t thresh = 0u, on = 0u;
        for (int b = 30; b >= 0; b--) { uint32_t cand = thresh | (1u << b), cnt = 0u; for (uint32_t g = 0; g < ngc; g++) { uint32_t u; memcpy(&u, &fsc[t * NG + g], 4); if (u >= cand) cnt++; } if (cnt >= NB) thresh = cand; }
        for (uint32_t g = 0; g < ngc && on < NB; g++) { uint32_t u; memcpy(&u, &fsc[t * NG + g], 4); if (u > thresh) rtop[t * NB + on++] = (int32_t)g; }
        for (uint32_t g = 0; g < ngc && on < NB; g++) { uint32_t u; memcpy(&u, &fsc[t * NG + g], 4); if (u == thresh) rtop[t * NB + on++] = (int32_t)g; }
        TEST_ASSERT(on == NB && memcmp(ftop + t * NB, rtop + t * NB, NB * 4u) == 0);
    }
    FREE_TS(tfq, tfg, tfk, tfv, tfiq, tfik, tfsc, tftp, tfo, tfp); free(fiq); free(fsc); free(ref_sc); free(fik); free(ftop); free(rtop);
}

#define VQ4_NE 4u
#define VQ4_D  128u
typedef struct { uint32_t nbit, nc; uint64_t off, bytes; float *w[VQ4_NE][3]; } vq4_fix;

static void vq4_build(vq4_fix *f, uint32_t nbit) {
    const uint32_t nc = 1u << nbit;
    f->nbit = nbit; f->nc = nc;
    const uint64_t cb_b = (uint64_t)nc * 4u * 2u;
    const uint64_t brow = (((VQ4_D >> 2) * nbit) + 7u) >> 3;
    const uint64_t p_sz = 32u + VQ4_D * 2u + VQ4_D * brow + 16u;
    const uint64_t total = 16u + VQ4_NE * 3u * 8u + cb_b + VQ4_NE * 3u * p_sz + 1024u;
    f->off = test_v41_model_alloc(total); f->bytes = total;
    uint8_t *b = test_v41_model_ptr(f->off); memset(b, 0, (size_t)total);
    put32(b, 0x4C565144u); put32(b + 4, 4u); put32(b + 8, 0u); put32(b + 12, VQ4_NE);
    uint64_t cur = (16u + VQ4_NE * 3u * 8u + 15u) & ~15ull;
    const uint64_t cb_off = cur;
    float *cbl = malloc((size_t)nc * 4u * 4u);
    for (uint32_t i = 0; i < nc * 4u; i++) { uint16_t h = test_float_to_f16(test_v41_randf()); put16(b + cur + i * 2u, h); cbl[i] = test_f16_to_f32(h); }
    cur += cb_b;
    for (uint32_t e = 0; e < VQ4_NE; e++) for (uint32_t w = 0; w < 3u; w++) {
        cur = (cur + 15u) & ~15ull;
        put64(b + 16u + ((uint64_t)e * 3u + w) * 8u, cur);
        uint8_t *pay = b + cur;
        put32(pay, 0x34565144u); put16(pay + 4, 4u); put16(pay + 6, (uint16_t)nc);
        put32(pay + 8, VQ4_D); put32(pay + 12, VQ4_D); put32(pay + 16, 0u); put32(pay + 20, nbit); put64(pay + 24, cb_off);
        uint8_t *gr = pay + 32u, *ix = gr + VQ4_D * 2u;
        float *wr = malloc(VQ4_D * VQ4_D * 4u);
        for (uint32_t r = 0; r < VQ4_D; r++) {
            uint16_t gh = test_float_to_f16(0.1f + 0.05f * (float)(test_v41_rand_u32() % 8u));
            put16(gr + r * 2u, gh); const float g = test_f16_to_f32(gh);
            for (uint32_t k = 0; k < VQ4_D / 4u; k++) {
                uint32_t code = test_v41_rand_u32() % nc;
                for (uint32_t bi = 0; bi < nbit; bi++) if ((code >> bi) & 1u) {
                    const uint64_t bit = (uint64_t)k * nbit + bi; ix[r * brow + (bit >> 3)] |= (uint8_t)(1u << (bit & 7u));
                }
                for (uint32_t q = 0; q < 4u; q++) wr[(uint64_t)r * VQ4_D + k * 4u + q] = cbl[code * 4u + q] * g;
            }
        }
        f->w[e][w] = wr;
        cur += p_sz;
    }
    free(cbl);
}

static void vq4_ref(const vq4_fix *f, const float *x, const int32_t *sel, const float *rw, const float *gov,
                    uint32_t n, uint32_t K, float *out) {
    float g[VQ4_D], u[VQ4_D], h[VQ4_D];
    for (uint32_t t = 0; t < n; t++) {
        for (uint32_t o = 0; o < VQ4_D; o++) out[t * VQ4_D + o] = 0.f;
        for (uint32_t k = 0; k < K; k++) {
            const int32_t e = sel[t * K + k]; if (e < 0) continue;
            for (uint32_t r = 0; r < VQ4_D; r++) {
                float sg = 0.f, su = 0.f;
                for (uint32_t i = 0; i < VQ4_D; i++) {
                    const float xv = test_v41_bf16r(x[t * VQ4_D + i]);
                    sg += xv * f->w[e][0][r * VQ4_D + i]; su += xv * f->w[e][1][r * VQ4_D + i];
                }
                g[r] = test_v41_bf16r(sg); u[r] = test_v41_bf16r(su);
                float act = test_v41_bf16r(g[r] / (1.f + expf(-g[r])));
                h[r] = test_v41_bf16r(act * u[r]);
            }
            for (uint32_t o = 0; o < VQ4_D; o++) {
                float sd = 0.f; for (uint32_t r = 0; r < VQ4_D; r++) sd += h[r] * f->w[e][2][o * VQ4_D + r];
                out[t * VQ4_D + o] += rw[t * K + k] * (sd * (gov ? gov[(uint64_t)e * VQ4_D + o] : 1.f));
            }
        }
    }
}

static void test_q4_vq4(void) {
    const uint32_t bits[2] = { 9u, 10u }, ntoks[3] = { 1u, 3u, 12u };
    for (int bi = 0; bi < 2; bi++) {
        TEST_ASSERT(test_v41_model_begin(16u << 20));
        vq4_fix f; memset(&f, 0, sizeof f); vq4_build(&f, bits[bi]);
        TEST_ASSERT(test_v41_map());
        float gov[VQ4_NE * VQ4_D]; for (uint32_t i = 0; i < VQ4_NE * VQ4_D; i++) gov[i] = 1.0f + 0.25f * test_v41_randf();
        TEST_ASSERT(ds4_gpu_v41_set_gr_override(0u, gov, VQ4_NE, VQ4_D) != 0);
        for (int tm = 0; tm < 2; tm++) {
            if (tm == 1) {
                const uint8_t lt[1] = { 2u }; const uint64_t bo[1] = { f.off }, bb[1] = { f.bytes };
                TEST_ASSERT(ds4_gpu_tier_init(test_v41_model_map(), test_v41_model_size(), 1u, VQ4_NE, 1u, 0u, 2u, f.bytes / VQ4_NE + 1024u, 0, lt, bo, bb) != 0 && ds4_gpu_tier_active() == 1);
            }
            for (int ci = 0; ci < 3; ci++) {
                const uint32_t n = ntoks[ci], K = 2u, np = n * K;
                float *x = malloc(n * VQ4_D * 4u), *rw = malloc(np * 4u), *ref = malloc(n * VQ4_D * 4u), *got = malloc(n * VQ4_D * 4u);
                int32_t *sel = malloc(np * 4u);
                test_v41_fill_bf16(x, n * VQ4_D, 1.f);
                for (uint32_t i = 0; i < np; i++) { sel[i] = (int32_t)((i * 3u + 1u) % (VQ4_NE + 1u)) - 1; rw[i] = 0.25f + 0.15f * (float)(i % 4u); }
                ds4_gpu_tensor *tx = test_v41_tensor(x, n * VQ4_D * 4u), *tsel = test_v41_tensor(sel, np * 4u), *trw = test_v41_tensor(rw, np * 4u), *to = test_v41_tensor(NULL, n * VQ4_D * 4u);
                vq4_ref(&f, x, sel, rw, gov, n, K, ref);
                for (int hp = 0; hp < (n > DS4_V41_GEMV_MAX_TOK ? 2 : 1); hp++) {
                    ds4_gpu_v41_set_half_prefill(hp);
                    TEST_ASSERT(ds4_gpu_qwen4_routed_moe_vq4_tensor(to, test_v41_model_map(), test_v41_model_size(), f.off, f.bytes, VQ4_D, VQ4_D, VQ4_D, tsel, trw, VQ4_NE, K, tx, 0u, n) != 0);
                    TEST_ASSERT(test_v41_read(to, got, n * VQ4_D * 4u));
                    char nm[64]; snprintf(nm, sizeof nm, "vq4 %ubit%s n=%u hp=%d", bits[bi], tm ? "+tier" : "+gr", n, hp);
                    test_v41_cmp(nm, got, ref, n * VQ4_D, hp ? 1.5e-2f : 5e-3f, 1e-3f);
                }
                ds4_gpu_v41_set_half_prefill(0);
                ds4_gpu_tensor_free(tx); ds4_gpu_tensor_free(tsel); ds4_gpu_tensor_free(trw); ds4_gpu_tensor_free(to);
                free(x); free(rw); free(ref); free(got); free(sel);
            }
            if (tm == 1) {
                uint64_t vh = 0, rh = 0, sh = 0; ds4_gpu_tier_stats(&vh, &rh, &sh);
                const uint8_t lt0[1] = { 0u }; const uint64_t z[1] = { 0u };
                TEST_ASSERT(vh > 0 && sh > 0 && ds4_gpu_tier_init(test_v41_model_map(), test_v41_model_size(), 1u, VQ4_NE, 0u, 0u, 1u, 1024u, 0, lt0, z, z) != 0 && ds4_gpu_tier_active() == 0);
            }
        }
        TEST_ASSERT(ds4_gpu_v41_set_gr_override(0u, NULL, 0u, 0u) != 0);
        for (uint32_t e = 0; e < VQ4_NE; e++) for (uint32_t w = 0; w < 3u; w++) free(f.w[e][w]);
    }
}

static void test_q4_fused_wrappers(void) {
    const uint32_t N = 2u, HC = 4u, D = 64u, IN = 256u, LR = 256u, K = 3u;
    TEST_ASSERT(test_v41_model_begin(2u << 20));
    const uint64_t owd = test_v41_model_alloc((uint64_t)LR * IN * 2u), owi = test_v41_model_alloc((uint64_t)HC * IN * 4u);
    const uint64_t owu = test_v41_model_alloc((uint64_t)HC * D * LR * 2u), ocw = test_v41_model_alloc((uint64_t)D * K * 4u);
    const uint64_t owa = test_v41_model_alloc((uint64_t)32u * D * 2u), owb = test_v41_model_alloc((uint64_t)32u * D * 2u);
    const uint64_t owg = test_v41_model_alloc((uint64_t)D * 2u), oikn = test_v41_model_alloc(128u * 4u);
    float *wd = malloc((size_t)LR * IN * 4u), *wi = malloc((size_t)HC * IN * 4u), *wu = malloc((size_t)HC * D * LR * 4u);
    float cw[64 * 3], wa[32 * 64], wb[32 * 64], wg[64], ikn[128];
    test_v41_fill_bf16(wd, (uint64_t)LR * IN, 0.2f); test_v41_fill_bf16(wu, (uint64_t)HC * D * LR, 0.2f);
    test_v41_fill_bf16(wa, 32u * D, 0.3f); test_v41_fill_bf16(wb, 32u * D, 0.3f); test_v41_fill_bf16(wg, D, 0.5f);
    for (uint32_t i = 0; i < HC * IN; i++) { wi[i] = 0.2f * test_v41_randf(); memcpy(test_v41_model_ptr(owi) + i * 4u, &wi[i], 4); }
    for (uint32_t i = 0; i < D * K; i++) { cw[i] = 0.3f * test_v41_randf(); memcpy(test_v41_model_ptr(ocw) + i * 4u, &cw[i], 4); }
    for (uint32_t i = 0; i < 128u; i++) { ikn[i] = 0.8f; memcpy(test_v41_model_ptr(oikn) + i * 4u, &ikn[i], 4); }
    for (uint64_t i = 0; i < (uint64_t)LR * IN; i++) put16(test_v41_model_ptr(owd) + i * 2u, f32_to_bf16_u16(wd[i]));
    for (uint64_t i = 0; i < (uint64_t)HC * D * LR; i++) put16(test_v41_model_ptr(owu) + i * 2u, f32_to_bf16_u16(wu[i]));
    for (uint32_t i = 0; i < 32u * D; i++) { put16(test_v41_model_ptr(owa) + i * 2u, f32_to_bf16_u16(wa[i])); put16(test_v41_model_ptr(owb) + i * 2u, f32_to_bf16_u16(wb[i])); }
    for (uint32_t i = 0; i < D; i++) put16(test_v41_model_ptr(owg) + i * 2u, f32_to_bf16_u16(wg[i]));
    TEST_ASSERT(test_v41_map());

    float hn[2 * 256], hc[2 * 256], sub[2 * 64], inj_r[2 * 4], xout_r[2 * 64], got[2 * 256], ref[2 * 256];
    test_v41_fill_bf16(hn, N * IN, 0.5f); test_v41_fill_bf16(hc, N * IN, 0.5f); test_v41_fill_bf16(sub, N * D, 0.5f);
    ds4_gpu_tensor *thn = test_v41_tensor(hn, sizeof hn), *thc = test_v41_tensor(hc, sizeof hc), *tsub = test_v41_tensor(sub, sizeof sub);
    ds4_gpu_tensor *tmid = test_v41_tensor(NULL, N * LR * 4u), *tinj = test_v41_tensor(NULL, N * HC * 4u), *txo = test_v41_tensor(NULL, N * D * 4u);
    TEST_ASSERT(ds4_gpu_qwen4_hc_down_inj_tensor(tmid, tinj, test_v41_model_map(), test_v41_model_size(), owd, owi, thn, IN, LR, HC, N) != 0);
    TEST_ASSERT(ds4_gpu_qwen4_hc_up_mix_tensor(txo, test_v41_model_map(), test_v41_model_size(), owu, tmid, thn, D, N) != 0);
    TEST_ASSERT(test_v41_read(tinj, got, sizeof inj_r) && test_v41_read(txo, ref, sizeof xout_r));
    float mid_c[2 * 256], up_c[2 * 256];
    for (uint32_t t = 0; t < N; t++) {
        for (uint32_t j = 0; j < HC; j++) { float s = 0.f; for (uint32_t i = 0; i < IN; i++) s += hn[t * IN + i] * wi[j * IN + i]; inj_r[t * HC + j] = s; }
        for (uint32_t r = 0; r < LR; r++) { float s = 0.f; for (uint32_t i = 0; i < IN; i++) s += hn[t * IN + i] * wd[r * IN + i]; float sx = test_v41_bf16r(test_v41_bf16r(s) / (float)HC); mid_c[t * LR + r] = test_v41_bf16r(sx / (1.f + expf(-sx))); }
        for (uint32_t c = 0; c < HC * D; c++) { float s = 0.f; for (uint32_t r = 0; r < LR; r++) s += mid_c[t * LR + r] * wu[c * LR + r]; up_c[t * HC * D + c] = s; }
        for (uint32_t d = 0; d < D; d++) { float a = 0.f; for (uint32_t c = 0; c < HC; c++) a += test_v41_bf16r(test_v41_bf16r(1.f / (1.f + expf(-test_v41_bf16r(up_c[(t * HC + c) * D + d])))) * hn[(t * HC + c) * D + d]); xout_r[t * D + d] = test_v41_bf16r(a / (float)HC); }
    }
    test_v41_cmp("q4 hc_down_inj", got, inj_r, N * HC, 5e-4f, 1e-4f);
    test_v41_cmp("q4 hc_up_mix", ref, xout_r, N * D, 1e-3f, 5e-4f);
    TEST_ASSERT(ds4_gpu_qwen4_hc_inject_tensor(thc, tinj, tsub, HC, D, N) != 0);
    TEST_ASSERT(ds4_gpu_qwen4_mtp_fuse_add_tensor(thc, tsub, N, HC, D) != 0 && test_v41_read(thc, got, sizeof hc));
    for (uint32_t i = 0; i < N * IN; i++) {
        uint32_t t = i / IN, c = (i % IN) / D, d = i % D;
        float g = test_v41_bf16r(2.f / (1.f + expf(-test_v41_bf16r(test_v41_bf16r(inj_r[t * HC + c]) / (float)HC))));
        float h1 = test_v41_bf16r(hc[i] + test_v41_bf16r(g * sub[t * D + d]));
        ref[i] = test_v41_bf16r(h1 + sub[t * D + d]);
    }
    test_v41_cmp("q4 hc_inj+mtp_fuse", got, ref, N * IN, 5e-4f, 5e-4f);

    /* gdn_conv_silu + gdn_ab_bf16 + shexp_gate_add_bf16 */
    float gh[2 * 64] = {0}, gi[2 * 64], ga[2 * 32], gb[2 * 32], sh[2 * 64], mo[2 * 64];
    test_v41_fill_bf16(gi, N * D, 0.5f); test_v41_fill_bf16(sh, N * D, 0.5f); test_v41_fill_bf16(mo, N * D, 0.5f);
    ds4_gpu_tensor *tgh = test_v41_tensor(gh, sizeof gh), *tgi = test_v41_tensor(gi, sizeof gi), *tgo = test_v41_tensor(NULL, sizeof gi);
    ds4_gpu_tensor *tga = test_v41_tensor(NULL, sizeof ga), *tgb = test_v41_tensor(NULL, sizeof gb);
    ds4_gpu_tensor *tsh = test_v41_tensor(sh, sizeof sh), *tmo = test_v41_tensor(mo, sizeof mo);
    TEST_ASSERT(ds4_gpu_qwen4_gdn_conv_silu_tensor(tgo, tgh, tgi, test_v41_model_map(), test_v41_model_size(), ocw, D, K, N) != 0);
    TEST_ASSERT(ds4_gpu_qwen4_gdn_ab_bf16_tensor(tga, tgb, test_v41_model_map(), test_v41_model_size(), owa, owb, tsub, D, 32u, 32u, N) != 0);
    TEST_ASSERT(ds4_gpu_qwen4_shexp_gate_add_bf16_tensor(tmo, tsh, test_v41_model_map(), test_v41_model_size(), owg, tsub, D, N) != 0);
    TEST_ASSERT(test_v41_read(tgo, got, sizeof gi));
    for (uint32_t t = 0; t < N; t++) for (uint32_t c = 0; c < D; c++) {
        float acc = 0.f; for (uint32_t k = 0; k < K; k++) { int st = (int)t - (int)(K - 1u - k); if (st >= 0) acc += gi[st * D + c] * cw[c * K + k]; }
        float ab = test_v41_bf16r(acc); ref[t * D + c] = test_v41_bf16r(ab / (1.f + expf(-ab)));
    }
    test_v41_cmp("q4 gdn_conv_silu", got, ref, N * D, 1e-4f, 1e-4f);
    TEST_ASSERT(test_v41_read(tga, got, sizeof ga) && test_v41_read(tmo, ref, sizeof mo));
    for (uint32_t t = 0; t < N; t++) {
        float sa = 0.f, sg = 0.f; for (uint32_t d = 0; d < D; d++) { sa += sub[t * D + d] * wa[d]; sg += sub[t * D + d] * wg[d]; }
        TEST_ASSERT(fabsf(got[t * 32u] - test_v41_bf16r(sa)) < 5e-4f);
        float sv = 1.f / (1.f + expf(-test_v41_bf16r(sg)));
        TEST_ASSERT(fabsf(ref[t * D] - test_v41_bf16r(mo[t * D] + test_v41_bf16r(sv * sh[t * D]))) < 5e-4f);
    }

    /* idx_k_step_n + idx_rem_restore + qsa dec_split_n(n=3, pos_dev) */
    int32_t p3[3] = { 9, 10, 11 };
    float *iq3 = malloc(3u * 4u * 128u * 4u), *ik3 = malloc(3u * 128u * 4u);
    float *q3 = malloc(3u * 16u * 256u * 4u), *g3 = malloc(3u * 16u * 256u * 4u);
    test_v41_fill_bf16(iq3, 3u * 512u, 0.5f); test_v41_fill_bf16(ik3, 3u * 128u, 0.5f);
    test_v41_fill_bf16(q3, 3u * 4096u, 0.5f); test_v41_fill_bf16(g3, 3u * 4096u, 0.5f);
    ds4_gpu_tensor *tp3 = test_v41_tensor(p3, sizeof p3), *tikr = test_v41_tensor(NULL, 4u * 128u * 4u), *tiks = test_v41_tensor(NULL, 7u * 128u * 4u);
    ds4_gpu_tensor *tiq = test_v41_tensor(NULL, 3u * 512u * 4u), *tikc = test_v41_tensor(NULL, 6u * 128u * 2u);
    ds4_gpu_tensor *tiqi = test_v41_tensor(iq3, 3u * 512u * 4u), *tiki = test_v41_tensor(ik3, 3u * 128u * 4u);
    ds4_gpu_tensor *tq3 = test_v41_tensor(q3, 3u * 4096u * 4u), *tg3 = test_v41_tensor(g3, 3u * 4096u * 4u);
    ds4_gpu_tensor *tkc = test_v41_tensor(NULL, 16u * 2u * 256u * 2u), *tvc = test_v41_tensor(NULL, 16u * 2u * 256u * 2u);
    ds4_gpu_tensor *tscr = test_v41_tensor(NULL, 3u * 16u * 4u), *ttop = test_v41_tensor(NULL, 3u * 2u * 4u), *to3 = test_v41_tensor(NULL, 3u * 4096u * 4u);
    TEST_ASSERT(ds4_gpu_tensor_fill_f32(tikr, 0.f, 4u * 128u) != 0 && ds4_gpu_tensor_fill_f32(tkc, 0.f, 16u * 256u) != 0 && ds4_gpu_tensor_fill_f32(tvc, 0.f, 16u * 256u) != 0);
    TEST_ASSERT(ds4_gpu_qwen4_indexer_prep_verify_tensor(tiq, tikc, tikr, tiks, tiqi, tiki, test_v41_model_map(), test_v41_model_size(), oikn, oikn, 3u, 9u, tp3, 4u, 128u, 4u, 64u, 10000.f, 1e-6f, NULL) != 0);
    TEST_ASSERT(ds4_gpu_qwen4_qsa_attn_tensor(to3, tscr, ttop, tq3, tiq, tkc, tvc, tikc, tg3, 3u, 9u, tp3, 11u, 16u, 2u, 256u, 4u, 128u, 4u, 2u) != 0);
    TEST_ASSERT(ds4_gpu_qwen4_idx_rem_restore_tensor(tikr, tiks, 9u, 1u, 4u, 128u) != 0);
    float rchk[4 * 128]; TEST_ASSERT(test_v41_read(tikr, rchk, sizeof rchk));
    test_v41_cmp("q4 idx_rem_restore", rchk + 128u, ik3, 128u, 1e-5f, 1e-5f);

    FREE_TS(thn, thc, tsub, tmid, tinj, txo, tgh, tgi, tgo, tga, tgb, tsh, tmo, tp3, tikr, tiks, tiq, tikc, tiqi, tiki, tq3, tg3, tkc, tvc, tscr, ttop, to3);
    free(wd); free(wi); free(wu); free(iq3); free(ik3); free(q3); free(g3);

    /* amp_apply_bf16 n=1, 3 (decode GEMV) and n=40 (half_prefill MM) */
    const uint32_t AD = 64u, AK = 32u, nts[3] = { 1u, 3u, 40u };
    float Af[64 * 32], Bf[32 * 64]; uint16_t a16[64 * 32], b16[32 * 64];
    test_v41_fill_bf16(Af, AD * AK, 0.3f); test_v41_fill_bf16(Bf, AK * AD, 0.3f);
    for (uint32_t k = 0; k < AK; k++) for (uint32_t d = 0; d < AD; d++) { a16[d * AK + k] = f32_to_bf16_u16(Af[k * AD + d]); b16[k * AD + d] = f32_to_bf16_u16(Bf[k * AD + d]); }
    ds4_gpu_tensor *tA16 = test_v41_tensor(a16, sizeof a16), *tB16 = test_v41_tensor(b16, sizeof b16);
    for (int ci = 0; ci < 3; ci++) {
        const uint32_t nt = nts[ci];
        float *ax = malloc(nt * AD * 4u), *ay = malloc(nt * AD * 4u), *ar = malloc(nt * AD * 4u), *ag = malloc(nt * AD * 4u);
        test_v41_fill_bf16(ax, nt * AD, 0.5f); test_v41_fill_bf16(ay, nt * AD, 0.5f);
        ds4_gpu_tensor *tax = test_v41_tensor(ax, nt * AD * 4u), *tay = test_v41_tensor(ay, nt * AD * 4u), *tT = test_v41_tensor(NULL, nt * AK * 4u);
        TEST_ASSERT(ds4_gpu_v41_amp_apply_bf16_tensor(tay, tax, tA16, tB16, tT, nt, AD, AK) != 0 && test_v41_read(tay, ag, nt * AD * 4u));
        for (uint32_t t = 0; t < nt; t++) {
            float T[32]; for (uint32_t k = 0; k < AK; k++) { float s = 0.f; for (uint32_t d = 0; d < AD; d++) s += ax[t * AD + d] * Bf[k * AD + d]; T[k] = s; }
            for (uint32_t d = 0; d < AD; d++) { float s = ay[t * AD + d]; for (uint32_t k = 0; k < AK; k++) s += T[k] * Af[k * AD + d]; ar[t * AD + d] = test_v41_bf16r(s); }
        }
        test_v41_cmp(nt > 8u ? "q4 amp_bf16 n=40" : (nt == 3u ? "q4 amp_bf16 n=3" : "q4 amp_bf16 n=1"), ag, ar, nt * AD, nt > 8u ? 2e-2f : 5e-4f, nt > 8u ? 8e-3f : 5e-4f);
        FREE_TS(tax, tay, tT); free(ax); free(ay); free(ar); free(ag);
    }
    FREE_TS(tA16, tB16);
}
void test_metal_qwen4_group(void) {
    TEST_ASSERT(ds4_gpu_init() != 0); test_v41_seed(0x41515734ull);
    test_q4_hc_ple_mtp(); test_q4_gdn(); test_q4_router_qsa(); test_q4_vq4(); test_q4_fused_wrappers();
}
#else
typedef int ds4_t_metal_qwen4_nonempty_tu;
#endif
