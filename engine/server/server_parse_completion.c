/* server_parse_completion.c — 机械拆分自 ds4_server.c (4551-4748 行): completions 请求解析。 */

#include "server_internal.h"

static bool parse_prompt(const char **p, char **out) {
    json_ws(p);
    if (**p == '"') return json_string(p, out);
    if (**p != '[') {
        if (!json_skip_value(p)) return false;
        *out = xstrdup("");
        return true;
    }
    (*p)++;
    json_ws(p);
    if (**p == '"') {
        if (!json_string(p, out)) return false;
    } else {
        *out = xstrdup("");
        if (**p && **p != ']' && !json_skip_value(p)) return false;
    }
    while (**p && **p != ']') {
        json_ws(p);
        if (**p == ',') {
            (*p)++;
            if (!json_skip_value(p)) return false;
        } else {
            break;
        }
    }
    if (**p != ']') return false;
    (*p)++;
    return true;
}

bool parse_completion_request(ds4_engine *e, const char *body, int def_tokens,
                                     int ctx_size, request *r, char *err, size_t errlen) {
    request_init(r, REQ_COMPLETION, def_tokens);
    const char *p = body;
    char *prompt = NULL;
    bool got_thinking = false;
    bool thinking_enabled = true;    /* 默认开启思考(high); 显式 thinking=disabled / think=false / model=deepseek-chat 可关闭 */
    bool raw = false; /* "raw":true => bare continuation: prompt is the exact rendered
                         text (caller supplies BOS); no chat frame. Base-model probe path. */
    ds4_think_mode reasoning_effort = DS4_THINK_HIGH;

    json_ws(&p);
    if (*p != '{') goto bad;
    p++;
    json_ws(&p);
    while (*p && *p != '}') {
        char *key = NULL;
        if (!json_string(&p, &key)) goto bad;
        json_ws(&p);
        if (*p != ':') {
            free(key);
            goto bad;
        }
        p++;
        if (!strcmp(key, "prompt")) {
            free(prompt);
            if (!parse_prompt(&p, &prompt)) {
                free(key);
                goto bad;
            }
        } else if (!strcmp(key, "model")) {
            free(r->model);
            if (!json_string(&p, &r->model)) {
                free(key);
                goto bad;
            }
            r->model_from_request = true;
        } else if (!strcmp(key, "max_tokens")) {
            if (!json_int(&p, &r->max_tokens)) {
                free(key);
                goto bad;
            }
        } else if (!strcmp(key, "mode")) {
            /* 接口显式意图(2026-07-25 用户裁决: 写码/问答在调用处区分, 不靠服务端猜):
             * "code"=零知识注入+语言感知代码锚; "qa"=允许检索+答问锚; 缺省=问句启发式兜底 */
            char *mv = NULL;
            if (!json_string(&p, &mv)) { free(key); goto bad; }
            if (mv) {
                if (!strcmp(mv, "code")) r->ds4_mode = 1;
                else if (!strcmp(mv, "qa")) r->ds4_mode = 2;
                free(mv);
            }
        } else if (!strcmp(key, "temperature")) {
            double v = 0.0;
            if (!json_number(&p, &v)) {
                free(key);
                goto bad;
            }
            r->temperature = (float)v;
            r->sampling_set |= REQ_SET_TEMP;
        } else if (!strcmp(key, "top_p")) {
            double v = 0.0;
            if (!json_number(&p, &v)) {
                free(key);
                goto bad;
            }
            r->top_p = (float)v;
            r->sampling_set |= REQ_SET_TOP_P;
        } else if (!strcmp(key, "min_p")) {
            double v = 0.0;
            if (!json_number(&p, &v)) {
                free(key);
                goto bad;
            }
            r->min_p = (float)v;
            r->sampling_set |= REQ_SET_MIN_P;
        } else if (!strcmp(key, "frequency_penalty") || !strcmp(key, "presence_penalty")) {
            /* 与 /v1/chat/completions 同义(OpenAI completions 也有这两个)。以前这里没解析, 传了被静默丢掉 */
            double v = 0.0;
            if (!json_number(&p, &v)) {
                free(key);
                goto bad;
            }
            if (key[0] == 'f') r->frequency_penalty = (float)v;
            else { r->presence_penalty = (float)v; r->sampling_set |= REQ_SET_PRESENCE; }
        } else if (!strcmp(key, "top_k")) {
            if (!json_int(&p, &r->top_k)) {
                free(key);
                goto bad;
            }
            r->sampling_set |= REQ_SET_TOP_K;
        } else if (!strcmp(key, "seed")) {
            double v = 0.0;
            if (!json_number(&p, &v)) {
                free(key);
                goto bad;
            }
            r->seed = v > 0.0 ? (uint64_t)v : 0;
        } else if (!strcmp(key, "stream")) {
            if (!json_bool(&p, &r->stream)) {
                free(key);
                goto bad;
            }
        } else if (!strcmp(key, "stream_options")) {
            if (!parse_stream_options(&p, &r->stream_include_usage)) {
                free(key);
                goto bad;
            }
        } else if (!strcmp(key, "thinking")) {
            if (!parse_thinking_control_value(&p, &thinking_enabled)) {
                free(key);
                goto bad;
            }
            got_thinking = true;
        } else if (!strcmp(key, "reasoning_effort")) {
            if (!parse_reasoning_effort_value(&p, &reasoning_effort)) {
                free(key);
                goto bad;
            }
            got_thinking = true;
            thinking_enabled = reasoning_effort != DS4_THINK_NONE;
        } else if (!strcmp(key, "think")) {
            if (!json_bool(&p, &thinking_enabled)) {
                free(key);
                goto bad;
            }
            got_thinking = true;
        } else if (!strcmp(key, "stop")) {
            if (!parse_stop(&p, &r->stops)) {
                free(key);
                goto bad;
            }
        } else if (!strcmp(key, "raw")) {
            if (!json_bool(&p, &raw)) {
                free(key);
                goto bad;
            }
        } else if (!json_skip_value(&p)) {
            free(key);
            goto bad;
        }
        free(key);
        json_ws(&p);
        if (*p == ',') p++;
        json_ws(&p);
    }
    if (*p != '}') goto bad;
    if (!prompt) {
        snprintf(err, errlen, "missing prompt");
        request_free(r);
        return false;
    }
    if (!got_thinking && model_alias_disables_thinking(r->model)) thinking_enabled = false;
    if (!got_thinking && model_alias_enables_thinking(r->model)) thinking_enabled = true;
    r->think_mode = ds4_think_mode_for_context(
        think_mode_from_enabled(thinking_enabled, reasoning_effort), ctx_size);
    if (g_force_nothink) r->think_mode = DS4_THINK_NONE;
    if (raw) {
        /* Bare continuation: no frame, no injected BOS/think tokens. The prompt text is
         * tokenized as rendered chat so DS4 special-token literals resolve; a base-model
         * probe passes its own BOS explicitly. If caller opened <think> without think:true,
         * enable think-loop guard automatically unless --nothink forces it off. */
        r->prompt_text = prompt;
        if (!got_thinking && !g_force_nothink && r->think_mode == DS4_THINK_NONE &&
            thinking_state_from_prompt(r).inside) {
            r->think_mode = ds4_think_mode_for_context(reasoning_effort, ctx_size);
        }
        request_apply_sampling_defaults(r);
        ds4_tokenize_rendered_chat(e, r->prompt_text, &r->prompt);
        return true;
    }
    request_apply_sampling_defaults(r);
    buf rendered = {0};
    if (ds4_chat_is_qwen4()) {
        const char *eff = r->think_mode == DS4_THINK_NONE ? "off"
                        : r->think_mode == DS4_THINK_LOW  ? "low"
                        : r->think_mode == DS4_THINK_MAX  ? "xhigh" : "high";
        ds4_buf_printf(&rendered, "<|im_start|>system\nReasoning effort is set to %s.<|im_end|>\n"
                       "<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n%s",
                       eff, prompt, ds4_think_mode_enabled(r->think_mode) ? "<think>" : "<think></think>");
    } else {
        ds4_buf_puts(&rendered, "<｜begin▁of▁sentence｜>");
        ds4_buf_puts(&rendered, ds4_chat_system_token());   /* V4.1: 注入的 system 正文前先开 system 块(与 chat 路同一条规则) */
        ds4_buf_puts(&rendered, ds4_think_effort_prefix(r->think_mode));
        ds4_buf_puts(&rendered, "You are a helpful assistant<｜User｜>");
        ds4_buf_puts(&rendered, prompt);
        ds4_buf_puts(&rendered, "<｜Assistant｜>");
        ds4_buf_puts(&rendered, ds4_think_mode_enabled(r->think_mode) ? "<think>" : "</think>");
    }
    r->prompt_text = ds4_buf_take(&rendered);
    ds4_tokenize_rendered_chat(e, r->prompt_text, &r->prompt);
    free(prompt);
    return true;
bad:
    free(prompt);
    snprintf(err, errlen, "invalid JSON request");
    request_free(r);
    return false;
}
