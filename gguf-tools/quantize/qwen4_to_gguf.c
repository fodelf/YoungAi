/* qwen4_to_gguf.c — Qwen4-35B-A3B quantized dir (or --fp-ref HF dir) -> single GGUF.
 *
 * Applies verified Qwen4 transforms:
 *   1. NORM_FOLD_SUFFIXES -> F32 with +1.0f folded (linear_attn.norm.weight NOT folded).
 *   2. linear_attn.A_log -> F32 -expf(A_log) stored as blk.L.ssm_a.
 *   3. No GDN head permutation (HF native order kept; gdn_scan maps kh = h / (Hv / Hk)).
 *   4. No HC 1/4 pre-division (CUDA hc_lo / injection divides by hc once).
 *   5. conv1d.weight [C, 1, 4] squeezed to F32 [4, C].
 *   6. Routed experts -> DQVL v3 blob (shared E4M3 codebook per layer, 12-bit indices, F16 gains)
 *      or BF16 raw tensor in --fp-ref mode.
 *   7. --fp-ref mode splits index_qk_proj [640, 2048] into q_proj [512, 2048] + k_proj [128, 2048]
 *      and extracts gate_up_proj [NE, 2*FF, E] -> gate/up BF16 [E, FF, NE] layout.
 */
#define _POSIX_C_SOURCE 200809L
#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "../../src/common/ds4_float.h"
#include "../../src/common/ds4_fp8.h"
#include "../../src/common/ds4_gguf_write.h"
#include "../../src/common/ds4_quantfmt.h"
#include "../../src/common/ds4_st41.h"
#include "../../vq_fmt.h"
#include "qwen4_cfg.h"
#include "v41_vq3_bits.c"

enum {
    QJ_F32_BF16, QJ_F32_NORM1, QJ_F32_NEGEXP, QJ_F32_CONV1D,
    QJ_I64_COPY, QJ_BF16_COPY, QJ_Q4K_COPY, QJ_VQBLOB3, QJ_VQBLOB4,
    QJ_IQK_SPLIT_BF16, QJ_EXP_GU_BF16, QJ_EXP_DN_BF16
};

typedef struct {
    int kind;
    char src[224];
    int layer, split_off, split_rows, exp_part;
    int nexp;
} job_t;

static job_t *g_jobs;
static int g_nj, g_cj, g_fp_ref;
static v41_st S;
static qwen4_cfg C;
static ds4gw W;
static const char *g_out;

static void die(const char *m) { fprintf(stderr, "★qwen4_to_gguf: %s★\n", m); exit(1); }
static const v41_st_ent *need(const char *name) {
    const v41_st_ent *e = v41_st_find(&S, name);
    if (!e) { fprintf(stderr, "★missing tensor %s★\n", name); exit(1); }
    return e;
}
static const v41_st_ent *need_in(const char *name, int dummy) { (void)dummy; return need(name); }
static const uint8_t *sdata(const v41_st_ent *e) {
    const uint8_t *p = v41_st_data(&S, e);
    if (!p) exit(1);
    return p;
}
static int add_job(int kind, const char *gname, uint32_t type, uint32_t nd,
                   const uint64_t *ne, uint64_t nbytes, const char *src, int layer) {
    if (g_nj == g_cj) { g_cj = g_cj ? g_cj * 2 : 4096; g_jobs = (job_t *)realloc(g_jobs, sizeof(job_t) * g_cj); }
    job_t *j = &g_jobs[g_nj++];
    memset(j, 0, sizeof *j);
    j->kind = kind;
    j->layer = layer;
    if (src) snprintf(j->src, sizeof j->src, "%s", src);
    return ds4gw_tensor(&W, gname, type, nd, ne, nbytes);
}

#include "qwen4_to_gguf_meta.inc.c"

typedef struct { int shared, fp8, nc, dim; uint64_t cb_bytes; } vq3_cb;
static uint8_t *buf(uint64_t n) { return wbuf(n); }
static void plan_vqblob(const char *pre, int L, int nexp, const char *gname) {
    (void)pre; (void)L; (void)nexp; (void)gname;
    die("non-shared VQ unsupported");
}
#define J_VQBLOB3 QJ_VQBLOB3
static int add_job_vq3(int kind, const char *gname, uint32_t type, uint32_t nd,
                       const uint64_t *ne, uint64_t nbytes, const char *src, int layer, const void *aux) {
    (void)aux;
    int ji = g_nj;
    int ti = add_job(kind, gname, type, nd, ne, nbytes, src, layer);
    g_jobs[ji].nexp = C.n_experts;
    return ti;
}
#define add_job add_job_vq3
#include "v41_to_gguf_vq3.inc.c"
#undef add_job
#undef J_VQBLOB3
#include "qwen4_to_gguf_vq4.inc.c"

static void plan_f32(const char *gname, const char *src, int kind) {
    const v41_st_ent *e = need(src);
    if (strcmp(e->dtype, "BF16") != 0) die("expected BF16 for f32 tensor");
    uint64_t ne[4];
    uint32_t nd = (uint32_t)e->nd;
    if (kind == QJ_F32_CONV1D) {
        if (e->nd != 3 || e->shape[1] != 1) die("conv1d shape invalid");
        nd = 2;
        ne[0] = (uint64_t)e->shape[2];
        ne[1] = (uint64_t)e->shape[0];
    } else {
        for (int i = 0; i < e->nd; i++) ne[i] = (uint64_t)e->shape[e->nd - 1 - i];
    }
    add_job(kind, gname, DS4_GGT_F32, nd, ne, (uint64_t)v41_st_numel(e) * 4u, src, -1);
}

static void plan_proj(const char *gname, const char *src) {
    const v41_st_ent *e = need(src);
    if (e->nd != 2) die("projection not 2D");
    uint64_t rows = (uint64_t)e->shape[0], cols = (uint64_t)e->shape[1];
    uint64_t ne[2] = {cols, rows};
    if (!strcmp(e->dtype, "Q4_K")) {
        if (cols % 256) die("Q4_K cols not mult of 256");
        add_job(QJ_Q4K_COPY, gname, DS4_GGT_Q4_K, 2, ne, rows * (cols / 256) * 144u, src, -1);
    } else if (!strcmp(e->dtype, "BF16")) {
        add_job(QJ_BF16_COPY, gname, DS4_GGT_BF16, 2, ne, rows * cols * 2u, src, -1);
    } else {
        die("unsupported projection dtype");
    }
}

static void plan_i64(const char *gname, const char *src) {
    const v41_st_ent *e = need(src);
    if (strcmp(e->dtype, "I64")) die("expected I64");
    uint64_t ne[4];
    for (int i = 0; i < e->nd; i++) ne[i] = (uint64_t)e->shape[e->nd - 1 - i];
    add_job(QJ_I64_COPY, gname, 27u, (uint32_t)e->nd, ne, e->nbytes, src, -1);
}

static void plan_qsa_moe(const char *gpre, const char *spre, const char *vpre, int L, int do_qsa) {
    char g[96], s[224];
#define F32(gf, sf, k) do { snprintf(g, sizeof g, "%s.%s", gpre, gf); snprintf(s, sizeof s, "%s.%s", spre, sf); plan_f32(g, s, (k)); } while (0)
#define PRJ(gf, sf)    do { snprintf(g, sizeof g, "%s.%s", gpre, gf); snprintf(s, sizeof s, "%s.%s", spre, sf); plan_proj(g, s); } while (0)
    F32("hc_attn_norm.weight", "attn_hyper_connection.hc_norm.weight", QJ_F32_NORM1);
    PRJ("hc_attn_down.weight", "attn_hyper_connection.input_mix_weight_down.weight");
    PRJ("hc_attn_up.weight",   "attn_hyper_connection.input_mix_weight_up.weight");
    F32("hc_attn_inject.weight", "attn_hyper_connection.block_inject_weight.weight", QJ_F32_BF16);

    if (!do_qsa) {
        PRJ("attn_qkv.weight", "linear_attn.in_proj_qkv.weight");
        PRJ("attn_gate.weight", "linear_attn.in_proj_z.weight");
        PRJ("ssm_alpha.weight", "linear_attn.in_proj_a.weight");
        PRJ("ssm_beta.weight",  "linear_attn.in_proj_b.weight");
        PRJ("ssm_out.weight",   "linear_attn.out_proj.weight");
        F32("ssm_conv1d.weight", "linear_attn.conv1d.weight", QJ_F32_CONV1D);
        F32("ssm_a",            "linear_attn.A_log", QJ_F32_NEGEXP);
        F32("ssm_dt.bias",      "linear_attn.dt_bias", QJ_F32_BF16);
        F32("ssm_norm.weight",  "linear_attn.norm.weight", QJ_F32_BF16); /* NOT +1 folded */
    } else {
        PRJ("attn_q.weight", "self_attn.q_proj.weight");
        PRJ("attn_k.weight", "self_attn.k_proj.weight");
        PRJ("attn_v.weight", "self_attn.v_proj.weight");
        PRJ("attn_output.weight", "self_attn.o_proj.weight");
        F32("attn_q_norm.weight", "self_attn.q_norm.weight", QJ_F32_NORM1);
        F32("attn_k_norm.weight", "self_attn.k_norm.weight", QJ_F32_NORM1);
        if (g_fp_ref) {
            snprintf(s, sizeof s, "%s.self_attn.indexer.index_qk_proj.weight", spre);
            const v41_st_ent *e = need(s);
            uint64_t nq[2] = {(uint64_t)e->shape[1], 512}, nk[2] = {(uint64_t)e->shape[1], 128};
            snprintf(g, sizeof g, "%s.indexer.q_proj.weight", gpre);
            add_job(QJ_IQK_SPLIT_BF16, g, DS4_GGT_BF16, 2, nq, 512ULL * e->shape[1] * 2u, s, L);
            g_jobs[g_nj - 1].split_off = 0; g_jobs[g_nj - 1].split_rows = 512;
            snprintf(g, sizeof g, "%s.indexer.k_proj.weight", gpre);
            add_job(QJ_IQK_SPLIT_BF16, g, DS4_GGT_BF16, 2, nk, 128ULL * e->shape[1] * 2u, s, L);
            g_jobs[g_nj - 1].split_off = 512; g_jobs[g_nj - 1].split_rows = 128;
        } else {
            PRJ("indexer.q_proj.weight", "self_attn.indexer.q_proj.weight");
            PRJ("indexer.k_proj.weight", "self_attn.indexer.k_proj.weight");
        }
        F32("indexer.q_norm.weight", "self_attn.indexer.q_layernorm.weight", QJ_F32_NORM1);
        F32("indexer.k_norm.weight", "self_attn.indexer.k_layernorm.weight", QJ_F32_NORM1);
    }

    F32("hc_ffn_norm.weight", "mlp_hyper_connection.hc_norm.weight", QJ_F32_NORM1);
    PRJ("hc_ffn_down.weight", "mlp_hyper_connection.input_mix_weight_down.weight");
    PRJ("hc_ffn_up.weight",   "mlp_hyper_connection.input_mix_weight_up.weight");
    F32("hc_ffn_inject.weight", "mlp_hyper_connection.block_inject_weight.weight", QJ_F32_BF16);

    PRJ("ffn_gate_inp.weight", "mlp.gate.weight");
    PRJ("ffn_gate_inp_shexp.weight", "mlp.shared_expert_gate.weight");
    PRJ("ffn_gate_shexp.weight", "mlp.shared_expert.gate_proj.weight");
    PRJ("ffn_up_shexp.weight",   "mlp.shared_expert.up_proj.weight");
    PRJ("ffn_down_shexp.weight", "mlp.shared_expert.down_proj.weight");

    if (g_fp_ref) {
        snprintf(s, sizeof s, "%s.mlp.experts.gate_up_proj", spre);
        const v41_st_ent *gu = need(s);
        uint64_t ne_gu[3] = {(uint64_t)gu->shape[2], (uint64_t)gu->shape[1] / 2u, (uint64_t)gu->shape[0]};
        snprintf(g, sizeof g, "%s.ffn_gate_exps.weight", gpre);
        add_job(QJ_EXP_GU_BF16, g, DS4_GGT_BF16, 3, ne_gu, gu->nbytes / 2u, s, L);
        g_jobs[g_nj - 1].exp_part = 0;
        snprintf(g, sizeof g, "%s.ffn_up_exps.weight", gpre);
        add_job(QJ_EXP_GU_BF16, g, DS4_GGT_BF16, 3, ne_gu, gu->nbytes / 2u, s, L);
        g_jobs[g_nj - 1].exp_part = 1;
        snprintf(s, sizeof s, "%s.mlp.experts.down_proj", spre);
        const v41_st_ent *dn = need(s);
        uint64_t ne_dn[3] = {(uint64_t)dn->shape[2], (uint64_t)dn->shape[1], (uint64_t)dn->shape[0]};
        snprintf(g, sizeof g, "%s.ffn_down_exps.weight", gpre);
        add_job(QJ_EXP_DN_BF16, g, DS4_GGT_BF16, 3, ne_dn, dn->nbytes, s, L);
    } else {
        snprintf(g, sizeof g, "%s.ffn_exps_vq.blob", gpre);
        if (vq4_probe_layer(vpre).ok) {
            plan_vqblob_v4(vpre, L, C.n_experts, g);
            g_jobs[g_nj - 1].kind = QJ_VQBLOB4;
        } else {
            plan_vqblob_v3(vpre, L, C.n_experts, g);
        }
    }
#undef F32
#undef PRJ
}

static void plan_layer(int L) {
    char gpre[32], spre[64], vpre[32], g[96], s[224];
    snprintf(gpre, sizeof gpre, "blk.%d", L);
    snprintf(spre, sizeof spre, "model.language_model.layers.%d", L);
    snprintf(vpre, sizeof vpre, "layers.%d", L);
    plan_qsa_moe(gpre, spre, vpre, L, ((L + 1) % C.full_attn_interval == 0));
    if (L == C.ple_layer) {
        snprintf(g, sizeof g, "blk.%d.ple.key_proj.weight", L);   snprintf(s, sizeof s, "%s.ple.key_proj.weight", spre);   plan_proj(g, s);
        snprintf(g, sizeof g, "blk.%d.ple.value_proj.weight", L); snprintf(s, sizeof s, "%s.ple.value_proj.weight", spre); plan_proj(g, s);
        snprintf(g, sizeof g, "blk.%d.ple.norm_key.weight", L);   snprintf(s, sizeof s, "%s.ple.norm_key.weight", spre);   plan_f32(g, s, QJ_F32_NORM1);
        snprintf(g, sizeof g, "blk.%d.ple.norm_query.weight", L); snprintf(s, sizeof s, "%s.ple.norm_query.weight", spre); plan_f32(g, s, QJ_F32_NORM1);
        snprintf(g, sizeof g, "blk.%d.ple.norm_conv.weight", L);  snprintf(s, sizeof s, "%s.ple.norm_conv.weight", spre);  plan_f32(g, s, QJ_F32_NORM1);
        snprintf(g, sizeof g, "blk.%d.ple.conv1d.weight", L);     snprintf(s, sizeof s, "%s.ple.conv1d.weight", spre);     plan_f32(g, s, QJ_F32_CONV1D);
    }
}

static void plan_mtp(void) {
    plan_f32("mtp.pre_fc_norm_embd.weight", "mtp.pre_fc_norm_embedding.weight", QJ_F32_NORM1);
    plan_f32("mtp.pre_fc_norm_hidden.weight", "mtp.pre_fc_norm_hidden.weight", QJ_F32_NORM1);
    plan_proj("mtp.fc_embd.weight", "mtp.fc_embedding.weight");
    plan_proj("mtp.fc_hidden.weight", "mtp.fc_hidden.weight");
    plan_f32("mtp.out_hc_norm.weight", "mtp.hyper_connection_mixer.hc_norm.weight", QJ_F32_NORM1);
    plan_proj("mtp.out_hc_down.weight", "mtp.hyper_connection_mixer.input_mix_weight_down.weight");
    plan_proj("mtp.out_hc_up.weight", "mtp.hyper_connection_mixer.input_mix_weight_up.weight");
    plan_qsa_moe("mtp.0", "mtp.layers.0", "mtp.0", C.n_layers, 1);
}

static uint64_t run_job_bytes(const job_t *j) {
    if (j->kind == QJ_VQBLOB4) return gen_vqblob_v4(j);
    if (j->kind == QJ_VQBLOB3) return gen_vqblob_v3(j);
    const v41_st_ent *e = need(j->src);
    const uint8_t *p = sdata(e);
    if (j->kind == QJ_Q4K_COPY || j->kind == QJ_BF16_COPY || j->kind == QJ_I64_COPY) {
        uint8_t *o = wbuf(e->nbytes);
        memcpy(o, p, e->nbytes);
        return e->nbytes;
    }
    if (j->kind == QJ_F32_BF16 || j->kind == QJ_F32_NORM1 || j->kind == QJ_F32_NEGEXP || j->kind == QJ_F32_CONV1D) {
        uint64_t n = (uint64_t)v41_st_numel(e);
        float *o = (float *)wbuf(n * 4u);
        const uint16_t *h = (const uint16_t *)p;
        for (uint64_t i = 0; i < n; i++) {
            float v = ds4_bf16_to_f32(h[i]);
            if (j->kind == QJ_F32_NORM1) v += 1.0f;
            else if (j->kind == QJ_F32_NEGEXP) v = -expf(v);
            o[i] = v;
        }
        return n * 4u;
    }
    if (j->kind == QJ_IQK_SPLIT_BF16) {
        uint64_t cols = (uint64_t)e->shape[1];
        uint64_t nb = (uint64_t)j->split_rows * cols * 2u;
        uint8_t *o = wbuf(nb);
        memcpy(o, p + (size_t)j->split_off * cols * 2u, nb);
        return nb;
    }
    if (j->kind == QJ_EXP_GU_BF16) {
        uint64_t ne = (uint64_t)e->shape[0], ff2 = (uint64_t)e->shape[1], ff = ff2 / 2u, embd = (uint64_t)e->shape[2];
        uint64_t each = ff * embd * 2u;
        uint8_t *o = wbuf(ne * each);
        for (uint64_t ex = 0; ex < ne; ex++) {
            const uint8_t *src = p + (ex * ff2 + (j->exp_part ? ff : 0u)) * embd * 2u;
            memcpy(o + ex * each, src, each);
        }
        return ne * each;
    }
    if (j->kind == QJ_EXP_DN_BF16) {
        uint8_t *o = wbuf(e->nbytes);
        memcpy(o, p, e->nbytes);
        return e->nbytes;
    }
    die("unknown job kind");
    return 0;
}

static uint64_t run_job_bytes(const job_t *j);
#include "qwen4_to_gguf_vision.inc.c"

int main(int argc, char **argv) {
    if (argc >= 4 && strcmp(argv[1], "vision") == 0) {
        return qwen4_convert_vision(argv[2], argv[3]);
    }
    if (argc < 6) {
        fprintf(stderr, "Usage: %s <quant_or_hf_dir> <hf_dir> <tok_consts.bin> <ple_path> <out.gguf> [--fp-ref]\n"
                        "       %s vision <hf_dir> <out.vision.gguf>\n", argv[0], argv[0]);
        return 2;
    }
    const char *qdir = argv[1], *hfdir = argv[2], *tkp = argv[3], *plep = argv[4], *out = argv[5];
    g_fp_ref = (argc > 6 && !strcmp(argv[6], "--fp-ref"));
    g_out = out;

    char ple_abs[PATH_MAX];
    if (!realpath(plep, ple_abs)) snprintf(ple_abs, sizeof ple_abs, "%s", plep);

    q4_cfg_load(&C, hfdir);
    if (v41_st_open(&S, qdir)) return 1;
    if (ds4gw_begin(&W, out)) return 1;

    const char *recipe = "fp_ref_bf16";
    if (!g_fp_ref) {
        recipe = vq4_probe_layer("layers.0").ok
            ? "routed=vq4_mix512_1024_perexp_f16_calib_ef skeleton=q4_K ple=iq4nl128"
            : "routed=vq8x4096 sharedcb cbfp8 skeleton=q4_K ple=dse4v2 nocal";
    }
    const int has_mtp = (C.n_mtp > 0 && v41_st_find(&S, "mtp.pre_fc_norm_embedding.weight") != NULL &&
                         (g_fp_ref || vq4_probe_layer_opt("mtp.0").ok));
    emit_tokenizer(tkp);
    emit_qwen4_kv(ple_abs, recipe, has_mtp);

    plan_proj("token_embd.weight", "model.language_model.embed_tokens.weight");
    plan_f32("output_hc_norm.weight", "model.language_model.hyper_connection_mixer.hc_norm.weight", QJ_F32_NORM1);
    plan_proj("output_hc_down.weight", "model.language_model.hyper_connection_mixer.input_mix_weight_down.weight");
    plan_proj("output_hc_up.weight", "model.language_model.hyper_connection_mixer.input_mix_weight_up.weight");
    plan_proj("output.weight", "lm_head.weight");
    {
        char n1[128], n2[128], n3[128];
        snprintf(n1, sizeof n1, "model.language_model.layers.%d.ple.ple_embedding.layer_multipliers", C.ple_layer);
        snprintf(n2, sizeof n2, "model.language_model.layers.%d.ple.ple_embedding.ngram_heads_offsets", C.ple_layer);
        snprintf(n3, sizeof n3, "model.language_model.layers.%d.ple.ple_embedding.ngram_heads_vocab_sizes", C.ple_layer);
        plan_i64("ple.layer_multipliers", n1);
        plan_i64("ple.ngram_heads_offsets", n2);
        plan_i64("ple.ngram_heads_vocab_sizes", n3);
    }
    for (int L = 0; L < C.n_layers; L++) plan_layer(L);
    if (has_mtp) plan_mtp();

    fprintf(stderr, "[qwen4_to_gguf] %d tensors planned, %.3f GB data (%s)\n",
            W.nt, (double)W.total / 1e9, g_fp_ref ? "FP_REF" : "QUANT");
    if (ds4gw_header(&W)) return 1;

    uint64_t written = 0;
    int last_l = -1;
    for (int i = 0; i < g_nj; i++) {
        uint64_t n = run_job_bytes(&g_jobs[i]);
        if (ds4gw_write(&W, i, g_buf, n)) return 1;
        written += n;
        if (g_jobs[i].layer >= 0 && g_jobs[i].layer != last_l) {
            last_l = g_jobs[i].layer;
            v41_st_release_idle(&S);
        }
    }
    if (ds4gw_end(&W)) return 1;
    v41_st_close(&S);
    fprintf(stderr, "[qwen4_to_gguf] done -> %s (%.3f GB)\n", out, (double)written / 1e9);
    return 0;
}
