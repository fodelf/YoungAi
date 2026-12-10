/* qwen4_cfg.h — Minimal parser for Qwen4-35B-A3B HF config.json (qwen4_to_gguf). */
#ifndef QWEN4_CFG_H
#define QWEN4_CFG_H
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>

typedef struct {
    int n_layers, hidden_size, vocab_size, n_heads, n_kv_heads, head_dim;
    int full_attn_interval, hc_count, hc_lowrank;
    int lin_k_heads, lin_v_heads, lin_k_dim, lin_v_dim, lin_conv;
    int idx_heads, idx_kv_heads, idx_dim, idx_budget, idx_ratio;
    int n_experts, n_used, moe_ff, shared_ff;
    int ple_layer, ngram_size, heads_per_ngram, ple_conv, ple_div, eos_id;
    long long max_pos;
    float rms_eps, rope_theta, partial_rotary;
    int mrope_sec[3];
    int n_mtp;
} qwen4_cfg;

static char *q4_read_file(const char *p) {
    FILE *f = fopen(p, "rb");
    if (!f) { fprintf(stderr, "★open failed %s★\n", p); exit(1); }
    fseek(f, 0, SEEK_END);
    long L = ftell(f);
    fseek(f, 0, SEEK_SET);
    char *b = (char *)malloc((size_t)L + 1);
    if (!b || fread(b, 1, (size_t)L, f) != (size_t)L) exit(1);
    b[L] = 0;
    fclose(f);
    return b;
}

static const char *q4_skip_ws(const char *p) {
    while (*p == ' ' || *p == '\n' || *p == '\t' || *p == '\r') p++;
    return p;
}

static const char *q4_skip_val(const char *p) {
    p = q4_skip_ws(p);
    if (*p == '"') {
        p++;
        while (*p && *p != '"') { if (*p == '\\' && p[1]) p++; p++; }
        return *p == '"' ? p + 1 : p;
    }
    if (*p == '{' || *p == '[') {
        int d = 0, in_s = 0;
        for (; *p; p++) {
            if (in_s) { if (*p == '\\' && p[1]) p++; else if (*p == '"') in_s = 0; continue; }
            if (*p == '"') in_s = 1;
            else if (*p == '{' || *p == '[') d++;
            else if (*p == '}' || *p == ']') { if (--d == 0) return p + 1; }
        }
        return p;
    }
    while (*p && *p != ',' && *p != '}' && *p != ']' && *p != ' ' && *p != '\n' && *p != '\r' && *p != '\t') p++;
    return p;
}

/* Search direct keys at depth 1 inside JSON object `obj` (starting at `{`). */
static const char *q4_find_in_opt(const char *obj, const char *key) {
    const char *p = q4_skip_ws(obj);
    if (*p != '{') return NULL;
    p = q4_skip_ws(p + 1);
    while (*p && *p != '}') {
        if (*p == ',') { p = q4_skip_ws(p + 1); continue; }
        if (*p != '"') break;
        const char *ks = p + 1;
        p++;
        while (*p && *p != '"') { if (*p == '\\' && p[1]) p++; p++; }
        size_t klen = (size_t)(p - ks);
        if (*p == '"') p++;
        p = q4_skip_ws(p);
        if (*p != ':') break;
        const char *vs = q4_skip_ws(p + 1);
        if (klen == strlen(key) && memcmp(ks, key, klen) == 0) return vs;
        p = q4_skip_val(vs);
        p = q4_skip_ws(p);
    }
    return NULL;
}

static const char *q4_find_in(const char *js, const char *key) {
    const char *v = q4_find_in_opt(js, key);
    if (!v) { fprintf(stderr, "★config.json missing %s★\n", key); exit(1); }
    return v;
}

static double q4_num(const char *js, const char *key) {
    const char *p = q4_find_in(js, key);
    char *q;
    double v = strtod(p, &q);
    if (q == p) { fprintf(stderr, "★bad number %s★\n", key); exit(1); }
    return v;
}

static void q4_cfg_load(qwen4_cfg *C, const char *hf_dir) {
    char path[4200];
    snprintf(path, sizeof path, "%s/config.json", hf_dir);
    char *js = q4_read_file(path);
    const char *tc = q4_find_in_opt(js, "text_config");
    if (!tc) tc = q4_skip_ws(js);
    C->n_layers = (int)q4_num(tc, "num_hidden_layers");
    C->hidden_size = (int)q4_num(tc, "hidden_size");
    C->vocab_size = (int)q4_num(tc, "vocab_size");
    C->max_pos = (long long)q4_num(tc, "max_position_embeddings");
    C->n_heads = (int)q4_num(tc, "num_attention_heads");
    C->n_kv_heads = (int)q4_num(tc, "num_key_value_heads");
    C->head_dim = (int)q4_num(tc, "head_dim");
    C->full_attn_interval = (int)q4_num(tc, "full_attention_interval");
    C->hc_count = (int)q4_num(tc, "hc_count");
    C->hc_lowrank = (int)q4_num(tc, "hc_lowrank");
    C->lin_k_heads = (int)q4_num(tc, "linear_num_key_heads");
    C->lin_v_heads = (int)q4_num(tc, "linear_num_value_heads");
    C->lin_k_dim = (int)q4_num(tc, "linear_key_head_dim");
    C->lin_v_dim = (int)q4_num(tc, "linear_value_head_dim");
    C->lin_conv = (int)q4_num(tc, "linear_conv_kernel_dim");
    C->idx_heads = (int)q4_num(tc, "indexer_n_heads");
    C->idx_kv_heads = (int)q4_num(tc, "indexer_kv_heads");
    C->idx_dim = (int)q4_num(tc, "indexer_head_dim");
    C->idx_budget = (int)q4_num(tc, "indexer_budget");
    C->idx_ratio = (int)q4_num(tc, "indexer_compress_ratio");
    C->n_experts = (int)q4_num(tc, "num_experts");
    C->n_used = (int)q4_num(tc, "num_experts_per_tok");
    C->moe_ff = (int)q4_num(tc, "moe_intermediate_size");
    C->shared_ff = (int)q4_num(tc, "shared_expert_intermediate_size");
    C->ngram_size = (int)q4_num(tc, "ngram_size");
    C->heads_per_ngram = (int)q4_num(tc, "heads_per_ngram");
    C->ple_conv = (int)q4_num(tc, "ple_conv_kernel_size");
    C->ple_div = q4_find_in_opt(tc, "make_ngram_vocab_size_divisible_by")
        ? (int)q4_num(tc, "make_ngram_vocab_size_divisible_by") : 512;
    C->eos_id = (int)q4_num(tc, "eos_token_id");
    C->rms_eps = (float)q4_num(tc, "rms_norm_eps");
    const char *rp = q4_find_in_opt(tc, "rope_parameters");
    C->rope_theta = (float)q4_num(rp && q4_find_in_opt(rp, "rope_theta") ? rp : tc, "rope_theta");
    C->partial_rotary = (float)q4_num(tc, "partial_rotary_factor");
    C->n_mtp = q4_find_in_opt(tc, "mtp_num_hidden_layers") ? (int)q4_num(tc, "mtp_num_hidden_layers") : 0;
    {
        const char *pl = q4_find_in(tc, "ple_layer_ids");
        if (*pl != '[') exit(1);
        int id1 = (int)strtol(pl + 1, NULL, 10);
        C->ple_layer = id1 - 1; /* config uses 1-indexed layer id */
    }
    {
        const char *ms = q4_find_in(rp && q4_find_in_opt(rp, "mrope_section") ? rp : tc, "mrope_section");
        if (*ms != '[') exit(1);
        char *p = (char *)ms + 1;
        for (int i = 0; i < 3; i++) {
            while (*p == ' ' || *p == '\n' || *p == '\r' || *p == '\t' || *p == ',') p++;
            C->mrope_sec[i] = (int)strtol(p, &p, 10);
        }
    }
    free(js);
}
#endif
