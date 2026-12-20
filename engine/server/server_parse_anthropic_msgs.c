/* server_parse_anthropic_msgs.c — 机械拆分自 ds4_server.c (1921-2280 行): Anthropic 消息体/system 解析。 */

#include "server_internal.h"

/* Anthropic content is block-structured, while the engine consumes one compact
 * chat_msg per role.  Parsing collapses text/thinking into strings, converts
 * assistant tool_use blocks to tool_calls, and keeps tool_result blocks as
 * escaped text because DS4 sees tool results in its chat template.  Image
 * blocks -- standalone or nested in tool_result content -- resolve through the
 * engine's modality registry (`mm`) into canonical text at parse time --
 * text-level on purpose, so the rendered prompt that disk-KV prefix keys /
 * exact-DSML replay / copy-spec transcripts hash stays byte-stable and
 * identical uploads hit the cache.  tool_result is_error surfaces as an
 * explicit [tool_error] marker inside the envelope. */
static bool parse_anthropic_content_block(const char **p, const char *role, chat_msg *msg,
                                          img_sink *sk) {
    (void)role;
    if (**p != '{') return false;
    (*p)++;
    char *type = NULL;
    char *text = NULL;
    char *thinking = NULL;
    char *id = NULL;
    char *name = NULL;
    char *input = NULL;
    char *tool_result = NULL;
    bool result_is_error = false;
    char *src_type = NULL;    /* image source: {"type","media_type","data"} */
    char *src_media = NULL;
    char *src_data = NULL;

    json_ws(p);
    while (**p && **p != '}') {
        char *key = NULL;
        if (!json_string(p, &key)) goto bad;
        json_ws(p);
        if (**p != ':') {
            free(key);
            goto bad;
        }
        (*p)++;
        if (!strcmp(key, "type")) {
            free(type);
            if (!json_string(p, &type)) {
                free(key);
                goto bad;
            }
        } else if (!strcmp(key, "source")) {
            /* Image payload container.  Unknown members are skipped; the
             * decision whether this block is acceptable happens below, once
             * the block type is known. */
            if (!json_parse_image_source(p, &src_type, &src_media, &src_data)) {
                free(key);
                goto bad;
            }
        } else if (!strcmp(key, "text")) {
            free(text);
            if (!json_content(p, &text)) {
                free(key);
                goto bad;
            }
        } else if (!strcmp(key, "thinking")) {
            free(thinking);
            if (!json_content(p, &thinking)) {
                free(key);
                goto bad;
            }
        } else if (!strcmp(key, "id") || !strcmp(key, "tool_use_id")) {
            free(id);
            if (!json_string(p, &id)) {
                free(key);
                goto bad;
            }
        } else if (!strcmp(key, "name")) {
            free(name);
            if (!json_string(p, &name)) {
                free(key);
                goto bad;
            }
        } else if (!strcmp(key, "input")) {
            free(input);
            if (!json_raw_value(p, &input)) {
                free(key);
                goto bad;
            }
        } else if (!strcmp(key, "content")) {
            free(tool_result);
            tool_result = NULL;
            if (!json_tool_result_content(p, sk, &tool_result)) {
                free(key);
                goto bad;
            }
        } else if (!strcmp(key, "is_error")) {
            if (!json_bool(p, &result_is_error)) {
                free(key);
                goto bad;
            }
        } else if (!json_skip_value(p)) {
            free(key);
            goto bad;
        }
        free(key);
        json_ws(p);
        if (**p == ',') (*p)++;
        json_ws(p);
    }
    if (**p != '}') goto bad;
    (*p)++;

    /* JSON object member order is not meaningful.  Some Anthropic-compatible
     * clients serialize a message as {"content": ..., "role": ...}, so the
     * caller may not know the enclosing role yet while parsing content blocks.
     * Classify protocol blocks by their own "type" field; later rendering and
     * validation use the final message role. */
    if (type && !strcmp(type, "tool_use")) {
        tool_call tc = {0};
        tc.id = id ? xstrdup(id) : NULL;
        tc.name = name ? xstrdup(name) : xstrdup("");
        tc.arguments = input ? xstrdup(input) : xstrdup("{}");
        tool_calls_push(&msg->calls, tc);
    } else if (type && !strcmp(type, "tool_result")) {
        chat_msg_add_tool_call_id(msg, id);
        buf b = {0};
        ds4_buf_puts(&b, msg->content ? msg->content : "");
        if (ds4_chat_is_qwen4()) {
            if (b.len) ds4_buf_putc(&b, '\n');
            ds4_buf_puts(&b, "<tool_response>\n");
            if (result_is_error) ds4_buf_puts(&b, "[tool_error] ");
            append_qwen4_tool_response_text(&b, tool_result);
            ds4_buf_puts(&b, "\n</tool_response>");
        } else {
            ds4_buf_puts(&b, "<tool_result>");
            /* is_error is protocol state, not payload: clients often send terse
             * or empty error content where the flag itself is the signal.  Keep
             * it as a literal marker before the (escaped) payload; non-error
             * results render byte-identically to the pre-flag format. */
            if (result_is_error) ds4_buf_puts(&b, "[tool_error] ");
            append_tool_result_text(&b, tool_result);
            ds4_buf_puts(&b, "</tool_result>");
        }
        free(msg->content);
        msg->content = ds4_buf_take(&b);
    } else if (type && !strcmp(type, "image")) {
        /* Image block -> canonical text via the modality registry (frontend-
         * domain encoder: UI geometry / palette / verbatim text). */
        buf b = {0};
        ds4_buf_puts(&b, msg->content ? msg->content : "");
        if (!mm_image_source_to_text(sk, src_type, src_media, src_data, &b)) {
            ds4_buf_free(&b);
            goto bad;
        }
        free(msg->content);
        msg->content = ds4_buf_take(&b);
    } else {
        if (text) {
            buf b = {0};
            ds4_buf_puts(&b, msg->content ? msg->content : "");
            append_anthropic_block_content(&b, text);
            free(msg->content);
            msg->content = ds4_buf_take(&b);
        }
        if (thinking) {
            buf b = {0};
            ds4_buf_puts(&b, msg->reasoning ? msg->reasoning : "");
            append_anthropic_block_content(&b, thinking);
            free(msg->reasoning);
            msg->reasoning = ds4_buf_take(&b);
        }
    }

    free(type);
    free(text);
    free(thinking);
    free(id);
    free(name);
    free(input);
    free(tool_result);
    free(src_type);
    free(src_media);
    free(src_data);
    return true;
bad:
    free(type);
    free(text);
    free(thinking);
    free(id);
    free(name);
    free(input);
    free(tool_result);
    free(src_type);
    free(src_media);
    free(src_data);
    return false;
}

static bool parse_anthropic_content(const char **p, chat_msg *msg, img_sink *sk) {
    json_ws(p);
    if (**p == '"') return json_string(p, &msg->content);
    if (json_lit(p, "null")) {
        msg->content = xstrdup("");
        return true;
    }
    if (**p != '[') return json_skip_value(p);
    (*p)++;
    json_ws(p);
    while (**p && **p != ']') {
        if (**p == '"') {
            char *s = NULL;
            if (!json_string(p, &s)) return false;
            buf b = {0};
            ds4_buf_puts(&b, msg->content ? msg->content : "");
            ds4_buf_puts(&b, s);
            free(msg->content);
            msg->content = ds4_buf_take(&b);
            free(s);
        } else if (**p == '{') {
            if (!parse_anthropic_content_block(p, msg->role ? msg->role : "", msg, sk)) return false;
        } else if (!json_skip_value(p)) {
            return false;
        }
        json_ws(p);
        if (**p == ',') (*p)++;
        json_ws(p);
    }
    if (**p != ']') return false;
    (*p)++;
    if (!msg->content) msg->content = xstrdup("");
    return true;
}

bool parse_anthropic_messages(const char **p, chat_msgs *msgs, img_sink *sk) {
    json_ws(p);
    if (**p != '[') return false;
    (*p)++;

    json_ws(p);
    while (**p && **p != ']') {
        if (**p != '{') return false;
        (*p)++;
        chat_msg msg = {0};
        json_ws(p);
        while (**p && **p != '}') {
            char *key = NULL;
            if (!json_string(p, &key)) goto fail;
            json_ws(p);
            if (**p != ':') {
                free(key);
                goto fail;
            }
            (*p)++;
            if (!strcmp(key, "role")) {
                free(msg.role);
                if (!json_string(p, &msg.role)) {
                    free(key);
                    goto fail;
                }
            } else if (!strcmp(key, "content")) {
                free(msg.content);
                msg.content = NULL;
                if (!parse_anthropic_content(p, &msg, sk)) {
                    free(key);
                    goto fail;
                }
            } else if (!json_skip_value(p)) {
                free(key);
                goto fail;
            }
            free(key);
            json_ws(p);
            if (**p == ',') (*p)++;
            json_ws(p);
        }
        if (**p != '}') goto fail;
        (*p)++;
        if (!msg.role) msg.role = xstrdup("user");
        if (!msg.content) msg.content = xstrdup("");
        chat_msgs_push(msgs, msg);
        memset(&msg, 0, sizeof(msg));
        json_ws(p);
        if (**p == ',') (*p)++;
        json_ws(p);
        continue;
fail:
        chat_msg_free(&msg);
        return false;
    }
    if (**p != ']') return false;
    (*p)++;
    return true;
}

static bool anthropic_system_part_is_private(const char *s) {
    return s && !strncmp(s, "x-anthropic-", 12);
}

static void append_anthropic_system_part(buf *b, const char *s) {
    if (!s || !s[0] || anthropic_system_part_is_private(s)) return;
    if (b->len && b->ptr[b->len - 1] != '\n') ds4_buf_putc(b, '\n');
    ds4_buf_puts(b, s);
}

static bool parse_anthropic_system_object(const char **p, buf *out) {
    if (**p != '{') return false;
    (*p)++;
    json_ws(p);
    while (**p && **p != '}') {
        char *key = NULL;
        if (!json_string(p, &key)) return false;
        json_ws(p);
        if (**p != ':') {
            free(key);
            return false;
        }
        (*p)++;
        if (!strcmp(key, "text")) {
            char *text = NULL;
            if (!json_string(p, &text)) {
                free(key);
                return false;
            }
            append_anthropic_system_part(out, text);
            free(text);
        } else if (!json_skip_value(p)) {
            free(key);
            return false;
        }
        free(key);
        json_ws(p);
        if (**p == ',') (*p)++;
        json_ws(p);
    }
    if (**p != '}') return false;
    (*p)++;
    return true;
}

bool parse_anthropic_system(const char **p, char **out) {
    json_ws(p);
    buf b = {0};
    if (**p == '"') {
        char *text = NULL;
        if (!json_string(p, &text)) return false;
        append_anthropic_system_part(&b, text);
        free(text);
        *out = ds4_buf_take(&b);
        return true;
    }
    if (json_lit(p, "null")) {
        *out = xstrdup("");
        return true;
    }
    if (**p != '[') {
        if (!json_skip_value(p)) return false;
        *out = xstrdup("");
        return true;
    }
    (*p)++;
    json_ws(p);
    while (**p && **p != ']') {
        if (**p == '"') {
            char *text = NULL;
            if (!json_string(p, &text)) goto bad;
            append_anthropic_system_part(&b, text);
            free(text);
        } else if (**p == '{') {
            if (!parse_anthropic_system_object(p, &b)) goto bad;
        } else if (!json_skip_value(p)) {
            goto bad;
        }
        json_ws(p);
        if (**p == ',') (*p)++;
        json_ws(p);
    }
    if (**p != ']') goto bad;
    (*p)++;
    *out = ds4_buf_take(&b);
    return true;
bad:
    ds4_buf_free(&b);
    return false;
}
