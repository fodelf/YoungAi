/* qwen4_to_gguf_vision.inc.c — Standalone BF16 vision sidecar exporter (`qwen4_to_gguf vision`). */

static uint64_t q4_vis_json_u64(const char *js, const char *key, uint64_t defv) {
    const char *p = q4_find_in_opt(js, key);
    if (!p) return defv;
    char *end = NULL;
    double v = strtod(p, &end);
    return (end != p && v > 0.0) ? (uint64_t)v : defv;
}

static void q4_vis_plan_bf16(const char *gname, const char *src, int L) {
    const v41_st_ent *e = need(src);
    if (strcmp(e->dtype, "BF16") != 0) die("expected BF16 vision weight");
    uint64_t ne[2];
    if (e->nd == 5) {
        ne[0] = (uint64_t)e->shape[1] * (uint64_t)e->shape[2] * (uint64_t)e->shape[3] * (uint64_t)e->shape[4];
        ne[1] = (uint64_t)e->shape[0];
    } else if (e->nd == 2) {
        ne[0] = (uint64_t)e->shape[1];
        ne[1] = (uint64_t)e->shape[0];
    } else {
        die("unexpected ndim for BF16 vision matrix");
    }
    if (ne[0] * ne[1] * 2u != e->nbytes) die("BF16 vision weight byte size mismatch");
    add_job(QJ_BF16_COPY, gname, DS4_GGT_BF16, 2, ne, e->nbytes, src, L);
}

static void q4_vis_plan_f32(const char *gname, const char *src, int L) {
    const v41_st_ent *e = need(src);
    if (strcmp(e->dtype, "BF16") != 0 || e->nd != 1) die("expected 1D BF16 vision norm/bias");
    uint64_t ne[1] = { (uint64_t)e->shape[0] };
    add_job(QJ_F32_BF16, gname, DS4_GGT_F32, 1, ne, ne[0] * 4u, src, L);
}

static int qwen4_convert_vision(const char *hf_dir, const char *out_path) {
    char pbuf[4200];
    snprintf(pbuf, sizeof pbuf, "%s/config.json", hf_dir);
    char *js = q4_read_file(pbuf);
    const char *vc = q4_find_in_opt(js, "vision_config");
    if (!vc) die("config.json missing vision_config");

    const uint32_t depth = (uint32_t)q4_num(vc, "depth");
    const uint32_t dim = (uint32_t)q4_num(vc, "hidden_size");
    const uint32_t heads = (uint32_t)q4_num(vc, "num_heads");
    const uint32_t inter = (uint32_t)q4_num(vc, "intermediate_size");
    const uint32_t patch = (uint32_t)q4_num(vc, "patch_size");
    const uint32_t tpatch = (uint32_t)q4_num(vc, "temporal_patch_size");
    const uint32_t merge = (uint32_t)q4_num(vc, "spatial_merge_size");
    const uint32_t pos_num = (uint32_t)q4_num(vc, "num_position_embeddings");
    const uint32_t out_dim = (uint32_t)q4_num(vc, "out_hidden_size");
    const char *rp = q4_find_in_opt(vc, "rope_parameters");
    const float theta = (rp && q4_find_in_opt(rp, "rope_theta"))
        ? (float)q4_num(rp, "rope_theta") : 10000.0f;
    const uint32_t image_tid = (uint32_t)q4_num(js, "image_token_id");
    const uint32_t vstart_tid = (uint32_t)q4_num(js, "vision_start_token_id");
    const uint32_t vend_tid = (uint32_t)q4_num(js, "vision_end_token_id");
    free(js);

    uint64_t min_px = 65536u, max_px = 16777216u;
    snprintf(pbuf, sizeof pbuf, "%s/preprocessor_config.json", hf_dir);
    FILE *pf = fopen(pbuf, "rb");
    if (pf) {
        fclose(pf);
        char *pp = q4_read_file(pbuf);
        const char *sz = q4_find_in_opt(pp, "size");
        if (sz) {
            min_px = q4_vis_json_u64(sz, "shortest_edge", min_px);
            max_px = q4_vis_json_u64(sz, "longest_edge", max_px);
        }
        min_px = q4_vis_json_u64(pp, "min_pixels", min_px);
        max_px = q4_vis_json_u64(pp, "max_pixels", max_px);
        free(pp);
    }

    if (v41_st_open(&S, hf_dir)) return 1;
    if (ds4gw_begin(&W, out_path)) return 1;

    ds4gw_kv_str(&W, "general.architecture", "qwen4_vision");
    ds4gw_kv_str(&W, "general.name", "Qwen4-35B-A3B vision sidecar");
    ds4gw_kv_u32(&W, "general.alignment", 32u);
    ds4gw_kv_u32(&W, "qwen4.vision.block_count", depth);
    ds4gw_kv_u32(&W, "qwen4.vision.embedding_length", dim);
    ds4gw_kv_u32(&W, "qwen4.vision.attention.head_count", heads);
    ds4gw_kv_u32(&W, "qwen4.vision.feed_forward_length", inter);
    ds4gw_kv_u32(&W, "qwen4.vision.patch_size", patch);
    ds4gw_kv_u32(&W, "qwen4.vision.temporal_patch_size", tpatch);
    ds4gw_kv_u32(&W, "qwen4.vision.spatial_merge_size", merge);
    ds4gw_kv_u32(&W, "qwen4.vision.num_position_embeddings", pos_num);
    ds4gw_kv_u32(&W, "qwen4.vision.out_hidden_size", out_dim);
    ds4gw_kv_f32(&W, "qwen4.vision.rope.freq_base", theta);
    ds4gw_kv_u64(&W, "qwen4.vision.min_pixels", min_px);
    ds4gw_kv_u64(&W, "qwen4.vision.max_pixels", max_px);
    ds4gw_kv_u32(&W, "qwen4.vision.image_token_id", image_tid);
    ds4gw_kv_u32(&W, "qwen4.vision.vision_start_token_id", vstart_tid);
    ds4gw_kv_u32(&W, "qwen4.vision.vision_end_token_id", vend_tid);

    q4_vis_plan_bf16("v.patch_embd.weight", "model.visual.patch_embed.proj.weight", -1);
    q4_vis_plan_f32 ("v.patch_embd.bias",   "model.visual.patch_embed.proj.bias", -1);
    q4_vis_plan_bf16("v.pos_embd.weight",   "model.visual.pos_embed.weight", -1);

    char g[96], s[160];
    for (int L = 0; L < (int)depth; L++) {
#define VF32(gf, sf) do { snprintf(g, sizeof g, gf, L); snprintf(s, sizeof s, sf, L); q4_vis_plan_f32(g, s, L); } while (0)
#define VBF16(gf, sf) do { snprintf(g, sizeof g, gf, L); snprintf(s, sizeof s, sf, L); q4_vis_plan_bf16(g, s, L); } while (0)
        VF32 ("v.blk.%d.attn_norm.weight",   "model.visual.blocks.%d.norm1.weight");
        VF32 ("v.blk.%d.attn_norm.bias",     "model.visual.blocks.%d.norm1.bias");
        VBF16("v.blk.%d.attn_qkv.weight",    "model.visual.blocks.%d.attn.qkv.weight");
        VF32 ("v.blk.%d.attn_qkv.bias",      "model.visual.blocks.%d.attn.qkv.bias");
        VBF16("v.blk.%d.attn_output.weight", "model.visual.blocks.%d.attn.proj.weight");
        VF32 ("v.blk.%d.attn_output.bias",   "model.visual.blocks.%d.attn.proj.bias");
        VF32 ("v.blk.%d.ffn_norm.weight",    "model.visual.blocks.%d.norm2.weight");
        VF32 ("v.blk.%d.ffn_norm.bias",      "model.visual.blocks.%d.norm2.bias");
        VBF16("v.blk.%d.ffn_up.weight",      "model.visual.blocks.%d.mlp.linear_fc1.weight");
        VF32 ("v.blk.%d.ffn_up.bias",        "model.visual.blocks.%d.mlp.linear_fc1.bias");
        VBF16("v.blk.%d.ffn_down.weight",    "model.visual.blocks.%d.mlp.linear_fc2.weight");
        VF32 ("v.blk.%d.ffn_down.bias",      "model.visual.blocks.%d.mlp.linear_fc2.bias");
#undef VF32
#undef VBF16
    }
    q4_vis_plan_f32 ("v.output_norm.weight", "model.visual.merger.norm.weight", -1);
    q4_vis_plan_f32 ("v.output_norm.bias",   "model.visual.merger.norm.bias", -1);
    q4_vis_plan_bf16("mm.0.weight",          "model.visual.merger.linear_fc1.weight", -1);
    q4_vis_plan_f32 ("mm.0.bias",            "model.visual.merger.linear_fc1.bias", -1);
    q4_vis_plan_bf16("mm.1.weight",          "model.visual.merger.linear_fc2.weight", -1);
    q4_vis_plan_f32 ("mm.1.bias",            "model.visual.merger.linear_fc2.bias", -1);

    fprintf(stderr, "[qwen4_to_gguf vision] %d tensors planned, %.3f GB -> %s\n",
            W.nt, (double)W.total / 1e9, out_path);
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
    fprintf(stderr, "[qwen4_to_gguf vision] done -> %s (%.3f GB)\n", out_path, (double)written / 1e9);
    return 0;
}
