/* core_validate_qwen4.c — Qwen4-35B-A3B GGUF metadata validation and wiring. */
#include "core_internal.h"
#include "core_qwen4.h"

static uint32_t q4_req_u32(const ds4_model *m, const char *k) {
    uint32_t v = 0;
    if (!model_get_u32(m, k, &v)) {
        fprintf(stderr, "ds4: missing uint32 metadata key: %s\n", k);
        exit(1);
    }
    return v;
}

static uint64_t q4_req_u64(const ds4_model *m, const char *k) {
    uint64_t v = 0;
    if (!model_get_u64_compat(m, k, &v)) {
        fprintf(stderr, "ds4: missing uint64 metadata key: %s\n", k);
        exit(1);
    }
    return v;
}

static float q4_req_f32(const ds4_model *m, const char *k) {
    float v = 0.0f;
    if (!model_get_f32_compat(m, k, &v)) {
        fprintf(stderr, "ds4: missing float metadata key: %s\n", k);
        exit(1);
    }
    return v;
}

static void q4_req_str(const ds4_model *m, const char *k, char *out, size_t cap) {
    ds4_str s = {0};
    if (!model_get_string(m, k, &s) || s.len >= cap) {
        fprintf(stderr, "ds4: missing or oversized string metadata key: %s\n", k);
        exit(1);
    }
    memcpy(out, s.ptr, (size_t)s.len);
    out[s.len] = '\0';
}

void qwen4_validate_and_load(const ds4_model *m) {
    memset(&g_ds4_v41, 0, sizeof g_ds4_v41);
    memset(&g_ds4_qwen4, 0, sizeof g_ds4_qwen4);
    memset(g_ds4_compress_ratios, 0, sizeof g_ds4_compress_ratios);

    const uint32_t n_layer = q4_req_u32(m, "qwen4.block_count");
    const uint32_t n_embd = q4_req_u32(m, "qwen4.embedding_length");
    const uint32_t n_vocab = q4_req_u32(m, "qwen4.vocab_size");
    const uint64_t ctx = q4_req_u64(m, "qwen4.context_length");
    const uint32_t n_head = q4_req_u32(m, "qwen4.attention.head_count");
    const uint32_t n_head_kv = q4_req_u32(m, "qwen4.attention.head_count_kv");
    const uint32_t head_dim = q4_req_u32(m, "qwen4.attention.key_length");
    const uint32_t n_rot = q4_req_u32(m, "qwen4.rope.dimension_count");
    const float rope_theta = q4_req_f32(m, "qwen4.rope.freq_base");
    const float rms_eps = q4_req_f32(m, "qwen4.rms_norm_eps");
    const uint32_t n_expert = q4_req_u32(m, "qwen4.expert_count");
    const uint32_t n_used = q4_req_u32(m, "qwen4.expert_used_count");
    const uint32_t moe_ff = q4_req_u32(m, "qwen4.expert_feed_forward_length");

    ds4_qwen4_cfg *c = &g_ds4_qwen4;
    c->ctx = ctx > UINT32_MAX ? UINT32_MAX : (uint32_t)ctx;
    c->n_hc = (int)q4_req_u32(m, "qwen4.hc_count");
    c->hc_lowrank = (int)q4_req_u32(m, "qwen4.hc_lowrank");
    c->full_interval = (int)q4_req_u32(m, "qwen4.full_attention_interval");
    c->partial_rotary_dim = (int)n_rot;
    c->lin_k_heads = (int)q4_req_u32(m, "qwen4.linear.key_head_count");
    c->lin_v_heads = (int)q4_req_u32(m, "qwen4.linear.value_head_count");
    c->lin_kd = (int)q4_req_u32(m, "qwen4.linear.head_dim");
    c->lin_vd = c->lin_kd;
    c->lin_conv = (int)q4_req_u32(m, "qwen4.linear.conv_kernel");
    c->idx_heads = (int)q4_req_u32(m, "qwen4.indexer.head_count");
    c->idx_kv_heads = (int)q4_req_u32(m, "qwen4.indexer.kv_head_count");
    c->idx_dim = (int)q4_req_u32(m, "qwen4.indexer.head_dim");
    c->idx_budget = (int)q4_req_u32(m, "qwen4.indexer.budget");
    c->idx_compress_ratio = (int)q4_req_u32(m, "qwen4.indexer.compress_ratio");
    c->n_shared_ff = (int)q4_req_u32(m, "qwen4.shared_expert_feed_forward_length");
    c->ple_layer = (int)q4_req_u32(m, "qwen4.ple.layer");
    c->ple_dim = (int)n_embd;
    c->ple_ngram_size = (int)q4_req_u32(m, "qwen4.ple.ngram_size");
    c->ple_heads_per_ngram = (int)q4_req_u32(m, "qwen4.ple.heads_per_ngram");
    c->ple_conv_kernel = (int)q4_req_u32(m, "qwen4.ple.conv_kernel");
    c->ple_conv_dilation = (int)q4_req_u32(m, "qwen4.ple.conv_dilation");
    c->ple_eos_id = (int32_t)q4_req_u32(m, "qwen4.ple.eos_id");
    c->ple_vocab_total = (int64_t)q4_req_u64(m, "qwen4.ple.rows");
    q4_req_str(m, "qwen4.ple.table_path", c->ple_table_path, sizeof c->ple_table_path);
    uint32_t mtp_l = 0;
    if (model_get_u32(m, "qwen4.mtp_layers", &mtp_l)) c->mtp_layers = (int)mtp_l;

    if (n_layer == 0 || n_layer > DS4_MAX_LAYER || c->n_hc != 4 || c->full_interval <= 0 ||
        c->lin_v_heads != 32 || c->lin_k_heads != 16 || c->lin_kd != 128 ||
        c->idx_compress_ratio <= 0 || c->ple_ngram_size != 3 ||
        c->ple_heads_per_ngram * 2 * c->idx_dim != (int)n_embd) {
        fprintf(stderr, "ds4: unsupported Qwen4 geometry\n");
        exit(1);
    }

    qwen4_select_shape(c, n_layer, n_embd, n_vocab, n_head, n_head_kv, head_dim,
                       n_rot, n_expert, n_used, moe_ff, (uint32_t)c->n_hc,
                       rms_eps, rope_theta);

    for (uint32_t il = 0; il < n_layer; il++) {
        g_ds4_compress_ratios[il] = ((il + 1u) % (uint32_t)c->full_interval == 0u)
            ? (uint32_t)c->idx_compress_ratio : 1u;
    }
}
