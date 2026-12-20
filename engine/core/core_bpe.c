/* core_bpe.c — BPE 分词/词表加载/chat 模板 (机械拆分自 ds4.c, 重构阶段4)。 */
#include "core_internal.h"
#include "young_pretok.h"
typedef struct {
    char *ptr;
    uint64_t len;
} owned_str;

static owned_str owned_copy(const char *ptr, uint64_t len) {
    owned_str s;
    s.ptr = xmalloc((size_t)len);
    memcpy(s.ptr, ptr, (size_t)len);
    s.len = len;
    return s;
}

/* Look up the merge rank for two adjacent BPE symbols. */
static int bpe_rank(const ds4_vocab *vocab, const owned_str *a, const owned_str *b) {
    uint64_t len = a->len + 1 + b->len;
    char stack[512];
    char *buf = len <= sizeof(stack) ? stack : xmalloc((size_t)len);

    memcpy(buf, a->ptr, (size_t)a->len);
    buf[a->len] = ' ';
    memcpy(buf + a->len + 1, b->ptr, (size_t)b->len);

    int rank = -1;
    table_get(&vocab->merge_rank, buf, len, &rank);

    if (buf != stack) free(buf);
    return rank;
}

/* Apply byte-level BPE to one regex-like pre-tokenized piece and emit token ids. */
static void bpe_emit_piece(const ds4_vocab *vocab, ds4_str raw_piece, token_vec *out) {
    uint64_t encoded_len = 0;
    char *encoded = byte_encode(raw_piece, &encoded_len);

    int n_sym = 0;
    int cap_sym = 32;
    owned_str *sym = xcalloc((size_t)cap_sym, sizeof(sym[0]));

    for (uint64_t off = 0; off < encoded_len;) {
        int n = utf8_len_from_first_byte((uint8_t)encoded[off]);
        if (off + (uint64_t)n > encoded_len) n = 1;
        if (n_sym == cap_sym) {
            cap_sym *= 2;
            sym = xrealloc(sym, (size_t)cap_sym * sizeof(sym[0]));
        }
        sym[n_sym++] = owned_copy(encoded + off, (uint64_t)n);
        off += (uint64_t)n;
    }

    for (;;) {
        int best_i = -1;
        int best_rank = INT32_MAX;

        for (int i = 0; i + 1 < n_sym; i++) {
            int rank = bpe_rank(vocab, &sym[i], &sym[i + 1]);
            if (rank >= 0 && rank < best_rank) {
                best_rank = rank;
                best_i = i;
            }
        }

        if (best_i < 0) break;

        owned_str merged;
        merged.len = sym[best_i].len + sym[best_i + 1].len;
        merged.ptr = xmalloc((size_t)merged.len);
        memcpy(merged.ptr, sym[best_i].ptr, (size_t)sym[best_i].len);
        memcpy(merged.ptr + sym[best_i].len, sym[best_i + 1].ptr, (size_t)sym[best_i + 1].len);

        free(sym[best_i].ptr);
        free(sym[best_i + 1].ptr);
        sym[best_i] = merged;

        for (int j = best_i + 1; j + 1 < n_sym; j++) {
            sym[j] = sym[j + 1];
        }
        n_sym--;
    }

    for (int i = 0; i < n_sym; i++) {
        int token = -1;
        if (table_get(&vocab->token_to_id, sym[i].ptr, sym[i].len, &token)) {
            token_vec_push(out, token);
        } else {
            for (uint64_t j = 0; j < sym[i].len; j++) {
                if (table_get(&vocab->token_to_id, sym[i].ptr + j, 1, &token)) {
                    token_vec_push(out, token);
                }
            }
        }
        free(sym[i].ptr);
    }

    free(sym);
    free(encoded);
}

/* 预切分(tokenizer.json 的 pre_tokenizer)在 src/common/ds4_pretok.c: 切片形状决定 BPE 合并, 字节一样切法不同 token 就不同。
 * 2026-10-20 前这里只认 ASCII 标点/数字、把一切非 ASCII 当字母, 中文标点跟着的换行被切开("。\n" 官方一个 token, 这里两个),
 * 一条 11k 的真实中文系统提示有 27 处与官方不同 —— 模型看到的是训练里没见过的序列。现在按官方正则的 Unicode 类别切, 金标见 ds4_unit。 */
void bpe_tokenize_text(const ds4_vocab *vocab, const char *text, token_vec *out) {   /* 聊天角色帧(core_chat_frame.c)也用 */
    const size_t len = strlen(text);
    ds4_pretok st = {0};
    for (size_t pos = 0; pos < len;) {
        size_t end = vocab->is_qwen4
            ? ds4_pretok_next_qwen4(text, len, pos)
            : ds4_pretok_next(&st, text, len, pos);
        bpe_emit_piece(vocab, (ds4_str){ text + pos, (uint64_t)(end - pos) }, out);
        pos = end;
    }
}

static int vocab_lookup(const ds4_vocab *vocab, const char *text) {
    int token = -1;
    if (!table_get(&vocab->token_to_id, text, strlen(text), &token)) {
        fprintf(stderr, "ds4: required tokenizer token is missing: %s\n", text);
        exit(1);
    }
    return token;
}

/* 可选的特殊 token: 没有就返回 -1, 不退出。<｜System｜> 只有 V4.1 的 tokenizer 有(V4 没有), 按 tokenizer 内容分版本, 不写版本名。 */
static int vocab_lookup_opt(const ds4_vocab *vocab, const char *text) {
    int token = -1;
    return table_get(&vocab->token_to_id, text, strlen(text), &token) ? token : -1;
}

/* Load token strings, special token ids, and merge ranks from GGUF metadata. */
void vocab_load(ds4_vocab *vocab, const ds4_model *model) {
    memset(vocab, 0, sizeof(*vocab));

    ds4_array_ref tokens;
    ds4_array_ref merges;
    if (!model_get_array(model, "tokenizer.ggml.tokens", &tokens) ||
        tokens.type != GGUF_VALUE_STRING ||
        tokens.len > INT32_MAX) {
        ds4_die("GGUF tokenizer token table is missing or invalid");
    }
    if (!model_get_array(model, "tokenizer.ggml.merges", &merges) ||
        merges.type != GGUF_VALUE_STRING) {
        ds4_die("GGUF tokenizer merge table is missing or invalid");
    }

    vocab->n_vocab = (int)tokens.len;
    vocab->token = xcalloc((size_t)vocab->n_vocab, sizeof(vocab->token[0]));
    table_init(&vocab->token_to_id, tokens.len);

    ds4_cursor c = cursor_at(model, tokens.data_pos);
    for (int i = 0; i < vocab->n_vocab; i++) {
        if (!cursor_string(&c, &vocab->token[i])) ds4_die(c.error);
        table_put(&vocab->token_to_id, vocab->token[i], i);
    }

    table_init(&vocab->merge_rank, merges.len);
    c = cursor_at(model, merges.data_pos);
    for (uint64_t i = 0; i < merges.len; i++) {
        ds4_str merge;
        if (!cursor_string(&c, &merge)) ds4_die(c.error);
        table_put(&vocab->merge_rank, merge, (int)i);
    }

    ds4_str pre_tok = {0};
    vocab->is_qwen4 = model_get_string(model, "tokenizer.ggml.pre", &pre_tok) &&
                      pre_tok.len == 5 && memcmp(pre_tok.ptr, "qwen4", 5) == 0;
    g_ds4_chat_is_qwen4 = vocab->is_qwen4;
    if (vocab->is_qwen4) {
        vocab->bos_id         = -1;
        vocab->eot_id         = vocab_lookup_opt(vocab, "<|endoftext|>");
        vocab->im_start_id    = vocab_lookup(vocab, "<|im_start|>");
        vocab->im_end_id      = vocab_lookup(vocab, "<|im_end|>");
        vocab->eos_id         = vocab->im_end_id;
        vocab->user_id        = -1;
        vocab->assistant_id   = -1;
        vocab->system_id      = -1;
        g_ds4_chat_system_token = false;
        vocab->think_start_id = vocab_lookup(vocab, "<think>");
        vocab->think_end_id    = vocab_lookup(vocab, "</think>");
        vocab->dsml_id         = -1;
        vocab->image_id           = vocab_lookup_opt(vocab, "<|image_pad|>");
        vocab->vision_start_id    = vocab_lookup_opt(vocab, "<|vision_start|>");
        vocab->vision_end_id      = vocab_lookup_opt(vocab, "<|vision_end|>");
        vocab->tool_call_start_id = vocab_lookup_opt(vocab, "<tool_call>");
        vocab->tool_call_end_id   = vocab_lookup_opt(vocab, "</tool_call>");
        vocab->tool_resp_start_id = vocab_lookup_opt(vocab, "<tool_response>");
        vocab->tool_resp_end_id   = vocab_lookup_opt(vocab, "</tool_response>");
    } else {
        vocab->bos_id       = vocab_lookup(vocab, "<｜begin▁of▁sentence｜>");
        vocab->eos_id       = vocab_lookup(vocab, "<｜end▁of▁sentence｜>");
        vocab->eot_id       = vocab->eos_id;
        vocab->im_start_id  = -1;
        vocab->im_end_id    = -1;
        vocab->user_id      = vocab_lookup(vocab, "<｜User｜>");
        vocab->assistant_id = vocab_lookup(vocab, "<｜Assistant｜>");
        vocab->system_id    = vocab_lookup_opt(vocab, "<｜System｜>");
        g_ds4_chat_system_token = vocab->system_id >= 0;   /* 文本渲染路(服务端)按它决定写不写 <｜System｜> */
        vocab->think_start_id = vocab_lookup(vocab, "<think>");
        vocab->think_end_id = vocab_lookup(vocab, "</think>");
        vocab->dsml_id = vocab_lookup(vocab, "｜DSML｜");
        vocab->image_id           = vocab_lookup_opt(vocab, "<｜deepseek_image｜>");   /* 图片占位(2026-10-13); V4 词表没有 = -1 */
        vocab->vision_start_id    = -1;
        vocab->vision_end_id      = -1;
        vocab->tool_call_start_id = -1;
        vocab->tool_call_end_id   = -1;
        vocab->tool_resp_start_id = -1;
        vocab->tool_resp_end_id   = -1;
    }
}

void vocab_free(ds4_vocab *vocab) {
    free(vocab->token);
    table_free(&vocab->token_to_id);
    table_free(&vocab->merge_rank);
    memset(vocab, 0, sizeof(*vocab));
}

/* 聊天角色帧(BOS/System/User/Assistant/think 的拼法)在 core_chat_frame.c —— 这里只管 BPE 与特殊 token 的切分。 */
void ds4_tokenize_text(ds4_engine *e, const char *text, ds4_tokens *out) {
    bpe_tokenize_text(&e->vocab, text ? text : "", out);
}

static bool special_token_at(const ds4_vocab *vocab, const char *p, int *token, size_t *len) {
    struct special {
        const char *text;
        int token;
    };
    const struct special ds_specials[] = {
        {"<｜begin▁of▁sentence｜>", vocab->bos_id},
        {"<｜end▁of▁sentence｜>",   vocab->eos_id},
        {"<｜User｜>",              vocab->user_id},
        {"<｜Assistant｜>",         vocab->assistant_id},
        {"<｜System｜>",            vocab->system_id},
        {"<think>",                vocab->think_start_id},
        {"</think>",               vocab->think_end_id},
        {"｜DSML｜",                vocab->dsml_id},
        {"<｜deepseek_image｜>",    vocab->image_id},
    };
    const struct special q4_specials[] = {
        {"<|endoftext|>",           vocab->eot_id},
        {"<|im_start|>",            vocab->im_start_id},
        {"<|im_end|>",              vocab->im_end_id},
        {"<think>",                vocab->think_start_id},
        {"</think>",               vocab->think_end_id},
        {"<|image_pad|>",           vocab->image_id},
        {"<|vision_start|>",        vocab->vision_start_id},
        {"<|vision_end|>",          vocab->vision_end_id},
        {"<tool_call>",             vocab->tool_call_start_id},
        {"</tool_call>",            vocab->tool_call_end_id},
        {"<tool_response>",         vocab->tool_resp_start_id},
        {"</tool_response>",        vocab->tool_resp_end_id},
    };
    const struct special *specials = vocab->is_qwen4 ? q4_specials : ds_specials;
    const size_t n_spec = vocab->is_qwen4
        ? sizeof(q4_specials) / sizeof(q4_specials[0])
        : sizeof(ds_specials) / sizeof(ds_specials[0]);

    for (size_t i = 0; i < n_spec; i++) {
        if (specials[i].token < 0) continue;
        size_t n = strlen(specials[i].text);
        if (!strncmp(p, specials[i].text, n)) {
            *token = specials[i].token;
            *len = n;
            return true;
        }
    }
    return false;
}

static void tokenize_span(const ds4_vocab *vocab, const char *p, size_t n, token_vec *out) {
    if (!n) return;
    char *tmp = xmalloc(n + 1);
    memcpy(tmp, p, n);
    tmp[n] = '\0';
    bpe_tokenize_text(vocab, tmp, out);
    free(tmp);
}

void tokenize_rendered_chat_vocab(const ds4_vocab *vocab, const char *text,
                                         token_vec *out) {
    if (!text) text = "";

    const char *span = text;
    const char *p = text;
    while (*p) {
        int token = -1;
        size_t len = 0;
        if (special_token_at(vocab, p, &token, &len)) {
            tokenize_span(vocab, span, (size_t)(p - span), out);
            token_vec_push(out, token);
            p += len;
            span = p;
            continue;
        }
        p++;
    }
    tokenize_span(vocab, span, (size_t)(p - span), out);
}

void ds4_tokenize_rendered_chat(ds4_engine *e, const char *text, ds4_tokens *out) {
    if (!e) return;
    tokenize_rendered_chat_vocab(&e->vocab, text, out);
}

void dump_tokens_fp(FILE *fp, const ds4_vocab *vocab, const token_vec *tokens) {
    fprintf(fp, "[");
    for (int i = 0; i < tokens->len; i++) {
        if (i) fprintf(fp, ", ");
        fprintf(fp, "%d", tokens->v[i]);
    }
    fprintf(fp, "]\n");

    for (int i = 0; i < tokens->len; i++) {
        int id = tokens->v[i];
        if (id >= 0 && id < vocab->n_vocab) {
            fprintf(fp, "%6d  %.*s\n", id, (int)vocab->token[id].len, vocab->token[id].ptr);
        }
    }
}

void dump_tokens(const ds4_vocab *vocab, const token_vec *tokens) {
    dump_tokens_fp(stdout, vocab, tokens);
}

