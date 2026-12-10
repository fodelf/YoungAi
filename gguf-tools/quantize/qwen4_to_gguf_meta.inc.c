/* qwen4_to_gguf_meta.inc.c — Tokenizer, metadata, and job helpers for qwen4_to_gguf.c. */

static uint8_t *g_buf;
static uint64_t g_cap;
static uint8_t *wbuf(uint64_t n) {
    if (n > g_cap) {
        g_cap = n + (n >> 3) + 4096;
        g_buf = (uint8_t *)realloc(g_buf, g_cap);
        if (!g_buf) die("out of memory");
    }
    return g_buf;
}

static void emit_tokenizer(const char *tkp) {
    FILE *f = fopen(tkp, "rb");
    if (!f) die("cannot open tokenizer_consts.bin");
    uint32_t h[4];
    if (fread(h, 4, 4, f) != 4 || h[0] != 0x434B4F54u || h[1] != 1) die("bad TOKC header");
    uint32_t nt = h[2], nm = h[3];
    if ((int)nt != C.vocab_size) die("tokenizer vocab_size mismatch");
    char **tok = (char **)malloc(sizeof(char *) * nt);
    char **mg = (char **)malloc(sizeof(char *) * nm);
    for (uint32_t i = 0; i < nt + nm; i++) {
        uint32_t L = 0;
        if (fread(&L, 4, 1, f) != 1 || L > 8192) die("bad TOKC entry");
        char *s = (char *)malloc(L + 1);
        if (L && fread(s, 1, L, f) != L) die("truncated TOKC entry");
        s[L] = 0;
        if (i < nt) tok[i] = s;
        else mg[i - nt] = s;
    }
    fclose(f);
    ds4gw_kv_str(&W, "tokenizer.ggml.model", "gpt2");
    ds4gw_kv_str(&W, "tokenizer.ggml.pre", "qwen4");
    ds4gw_kv_arr_str(&W, "tokenizer.ggml.tokens", (const char *const *)tok, nt);
    ds4gw_kv_arr_str(&W, "tokenizer.ggml.merges", (const char *const *)mg, nm);
    ds4gw_kv_u32(&W, "tokenizer.ggml.bos_token_id", (uint32_t)C.eos_id);
    ds4gw_kv_u32(&W, "tokenizer.ggml.eos_token_id", 248046u);
    for (uint32_t i = 0; i < nt; i++) free(tok[i]);
    for (uint32_t i = 0; i < nm; i++) free(mg[i]);
    free(tok);
    free(mg);
}

static uint64_t compute_ple_rows(void) {
    char oname[128], vname[128];
    snprintf(oname, sizeof oname, "model.language_model.layers.%d.ple.ple_embedding.ngram_heads_offsets", C.ple_layer);
    snprintf(vname, sizeof vname, "model.language_model.layers.%d.ple.ple_embedding.ngram_heads_vocab_sizes", C.ple_layer);
    const v41_st_ent *eo = need(oname), *ev = need(vname);
    const int64_t *offs = (const int64_t *)sdata(eo), *vocs = (const int64_t *)sdata(ev);
    uint64_t mx = 0;
    for (int64_t i = 0; i < eo->shape[0]; i++) {
        uint64_t end = (uint64_t)(offs[i] + vocs[i]);
        if (end > mx) mx = end;
    }
    uint64_t div = C.ple_div > 0 ? (uint64_t)C.ple_div : 1u;
    return ((mx + div - 1u) / div) * div;
}

static void emit_qwen4_kv(const char *ple_path, const char *recipe, int has_mtp) {
    const uint64_t ple_rows = compute_ple_rows();
    ds4gw_kv_str(&W, "general.architecture", "qwen4");
    ds4gw_kv_str(&W, "general.name", "Qwen4-35B-A3B");
    ds4gw_kv_u32(&W, "general.alignment", 32);
    ds4gw_kv_str(&W, "qwen4.recipe", recipe);
    ds4gw_kv_u32(&W, "qwen4.block_count", (uint32_t)C.n_layers);
    ds4gw_kv_u32(&W, "qwen4.embedding_length", (uint32_t)C.hidden_size);
    ds4gw_kv_u32(&W, "qwen4.vocab_size", (uint32_t)C.vocab_size);
    ds4gw_kv_u64(&W, "qwen4.context_length", (uint64_t)C.max_pos);
    ds4gw_kv_u32(&W, "qwen4.attention.head_count", (uint32_t)C.n_heads);
    ds4gw_kv_u32(&W, "qwen4.attention.head_count_kv", (uint32_t)C.n_kv_heads);
    ds4gw_kv_u32(&W, "qwen4.attention.key_length", (uint32_t)C.head_dim);
    ds4gw_kv_u32(&W, "qwen4.attention.value_length", (uint32_t)C.head_dim);
    ds4gw_kv_u32(&W, "qwen4.rope.dimension_count", (uint32_t)lrintf(C.partial_rotary * C.head_dim));
    ds4gw_kv_f32(&W, "qwen4.rope.freq_base", C.rope_theta);
    ds4gw_kv_arr_i32(&W, "qwen4.rope.mrope_section", C.mrope_sec, 3);
    ds4gw_kv_u32(&W, "qwen4.full_attention_interval", (uint32_t)C.full_attn_interval);
    ds4gw_kv_u32(&W, "qwen4.linear.key_head_count", (uint32_t)C.lin_k_heads);
    ds4gw_kv_u32(&W, "qwen4.linear.value_head_count", (uint32_t)C.lin_v_heads);
    ds4gw_kv_u32(&W, "qwen4.linear.head_dim", (uint32_t)C.lin_k_dim);
    ds4gw_kv_u32(&W, "qwen4.linear.conv_kernel", (uint32_t)C.lin_conv);
    ds4gw_kv_u32(&W, "qwen4.linear.output_gate_sigmoid", 1u);
    ds4gw_kv_u32(&W, "qwen4.expert_count", (uint32_t)C.n_experts);
    ds4gw_kv_u32(&W, "qwen4.expert_used_count", (uint32_t)C.n_used);
    ds4gw_kv_u32(&W, "qwen4.expert_feed_forward_length", (uint32_t)C.moe_ff);
    ds4gw_kv_u32(&W, "qwen4.shared_expert_feed_forward_length", (uint32_t)C.shared_ff);
    ds4gw_kv_u32(&W, "qwen4.hc_count", (uint32_t)C.hc_count);
    ds4gw_kv_u32(&W, "qwen4.hc_lowrank", (uint32_t)C.hc_lowrank);
    ds4gw_kv_u32(&W, "qwen4.indexer.head_count", (uint32_t)C.idx_heads);
    ds4gw_kv_u32(&W, "qwen4.indexer.kv_head_count", (uint32_t)C.idx_kv_heads);
    ds4gw_kv_u32(&W, "qwen4.indexer.head_dim", (uint32_t)C.idx_dim);
    ds4gw_kv_u32(&W, "qwen4.indexer.budget", (uint32_t)C.idx_budget);
    ds4gw_kv_u32(&W, "qwen4.indexer.compress_ratio", (uint32_t)C.idx_ratio);
    ds4gw_kv_u32(&W, "qwen4.ple.layer", (uint32_t)C.ple_layer);
    ds4gw_kv_u32(&W, "qwen4.ple.ngram_size", (uint32_t)C.ngram_size);
    ds4gw_kv_u32(&W, "qwen4.ple.heads_per_ngram", (uint32_t)C.heads_per_ngram);
    ds4gw_kv_u32(&W, "qwen4.ple.row_dim", 128u);
    ds4gw_kv_u64(&W, "qwen4.ple.rows", ple_rows);
    ds4gw_kv_u32(&W, "qwen4.ple.conv_kernel", (uint32_t)C.ple_conv);
    ds4gw_kv_u32(&W, "qwen4.ple.conv_dilation", (uint32_t)C.ngram_size);
    ds4gw_kv_u32(&W, "qwen4.ple.eos_id", (uint32_t)C.eos_id);
    ds4gw_kv_str(&W, "qwen4.ple.table_path", ple_path);
    ds4gw_kv_f32(&W, "qwen4.rms_norm_eps", C.rms_eps);
    if (has_mtp) ds4gw_kv_u32(&W, "qwen4.mtp_layers", 1u);
}
