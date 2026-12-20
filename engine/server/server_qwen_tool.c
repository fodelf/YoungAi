/* server_qwen_tool.c — Qwen4 原生 XML 工具调用策略(渲染 / 解析 / 语法位跟踪 / KV 块定位)。
 *
 * 与 DeepSeek DSML 彻底按模型家族分流(server_tool_protocol):
 *   - DeepSeek V4 / V4.1: <｜DSML｜tool_calls> / <｜DSML｜ calls> (server_dsml_*.c, 字节不动)
 *   - Qwen4-35B-A3B:      <tool_call>\n<function=NAME>\n<parameter=KEY>\nVAL\n</parameter>\n</function>\n</tool_call>
 *                         工具结果走 <|im_start|>user\n<tool_response>\n...\n</tool_response><|im_end|>\n
 *   <tool_call>(248058) / </tool_call>(248059) / <tool_response>(248066) / </tool_response>(248067)
 *   在 core_bpe.c 已注册为 Qwen4 特殊 token, 保证多轮重放与 KV 前缀复用逐 token 对齐。 */

#include "server_internal.h"

#define Q4_TC_START    "<tool_call>"
#define Q4_TC_END      "</tool_call>"
#define Q4_FN_OPEN     "<function="
#define Q4_FN_CLOSE    "</function>"
#define Q4_PARAM_OPEN  "<parameter="
#define Q4_PARAM_CLOSE "</parameter>"
#define Q4_RESP_START  "<tool_response>"
#define Q4_RESP_END    "</tool_response>"

tool_protocol server_tool_protocol(void) {
    if (ds4_chat_is_qwen4()) return TOOL_PROTO_QWEN_XML;
    if (ds4_chat_system_token()[0]) return TOOL_PROTO_DSML_SPACED;
    return TOOL_PROTO_DSML_LEGACY;
}

static bool json_has_function_wrapper(const char *s) {
    const char *p = s ? s : "";
    json_ws(&p);
    if (*p != '{') return false;
    p++;
    bool has_type_fn = false, has_fn = false;
    json_ws(&p);
    while (*p && *p != '}') {
        char *key = NULL;
        if (!json_string(&p, &key)) return false;
        json_ws(&p);
        if (*p != ':') { free(key); return false; }
        p++;
        json_ws(&p);
        if (!strcmp(key, "type") && *p == '"') {
            char *v = NULL;
            if (!json_string(&p, &v)) { free(key); return false; }
            if (!strcmp(v, "function")) has_type_fn = true;
            free(v);
        } else if (!strcmp(key, "function")) {
            if (!json_skip_value(&p)) { free(key); return false; }
            has_fn = true;
        } else if (!json_skip_value(&p)) {
            free(key);
            return false;
        }
        free(key);
        json_ws(&p);
        if (*p == ',') p++;
        json_ws(&p);
    }
    return has_type_fn && has_fn;
}

/* Qwen3.5 / Qwen4 官方 chat_template.jinja 的 # Tools 区块。 */
void append_tools_prompt_qwen4(buf *b, const char *tool_schemas) {
    if (!tool_schemas || !tool_schemas[0]) return;
    ds4_buf_puts(b, "# Tools\n\nYou have access to the following functions:\n\n<tools>");
    const char *p = tool_schemas;
    for (;;) {
        json_ws(&p);
        if (!*p) break;
        const char *s = p;
        if (!json_skip_value(&p)) {
            ds4_buf_putc(b, '\n');
            ds4_buf_puts(b, s);
            break;
        }
        char *one = xstrndup(s, (size_t)(p - s));
        char *py = json_pyfmt_raw_value(one);
        ds4_buf_putc(b, '\n');
        if (json_has_function_wrapper(one)) {
            ds4_buf_puts(b, py);
        } else {
            ds4_buf_puts(b, "{\"type\": \"function\", \"function\": ");
            ds4_buf_puts(b, py);
            ds4_buf_putc(b, '}');
        }
        free(py);
        free(one);
    }
    ds4_buf_puts(b,
        "\n</tools>\n\n"
        "If you choose to call a function ONLY reply in the following format with NO suffix:\n\n"
        "<tool_call>\n"
        "<function=example_function_name>\n"
        "<parameter=example_parameter_1>\n"
        "value_1\n"
        "</parameter>\n"
        "<parameter=example_parameter_2>\n"
        "This is the value for the second parameter\n"
        "that can span\n"
        "multiple lines\n"
        "</parameter>\n"
        "</function>\n"
        "</tool_call>\n\n"
        "<IMPORTANT>\n"
        "Reminder:\n"
        "- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n"
        "- Required parameters MUST be specified\n"
        "- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n"
        "- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n"
        "</IMPORTANT>");
    if (g_soul_text && g_soul_text[0]) {
        ds4_buf_puts(b, "\n\n");
        ds4_buf_puts(b, g_soul_text);
    }
}

void append_qwen4_tool_response_text(buf *b, const char *s) {
    const size_t endlen = strlen(Q4_RESP_END);
    for (s = s ? s : ""; *s;) {
        if (!strncmp(s, Q4_RESP_END, endlen)) {
            ds4_buf_puts(b, "&lt;");
            s++;
        } else {
            ds4_buf_putc(b, *s++);
        }
    }
}

void append_qwen4_tool_calls_text(buf *b, const tool_calls *calls, bool has_preceding_content) {
    if (!calls || calls->len == 0) return;
    if (calls->raw_dsml && calls->raw_dsml[0]) {
        ds4_buf_puts(b, calls->raw_dsml);
        return;
    }
    for (int i = 0; i < calls->len; i++) {
        const tool_call *tc = &calls->v[i];
        if ((i == 0 && has_preceding_content) || i > 0) ds4_buf_putc(b, '\n');
        ds4_buf_puts(b, Q4_TC_START "\n" Q4_FN_OPEN);
        ds4_buf_puts(b, tc->name ? tc->name : "");
        ds4_buf_puts(b, ">\n");
        json_args args = {0};
        if (json_args_parse(tc->arguments, &args)) {
            for (int k = 0; k < args.len; k++) {
                ds4_buf_puts(b, Q4_PARAM_OPEN);
                ds4_buf_puts(b, args.v[k].key ? args.v[k].key : "");
                ds4_buf_puts(b, ">\n");
                if (args.v[k].is_string) {
                    ds4_buf_puts(b, args.v[k].value ? args.v[k].value : "");
                } else {
                    char *py = json_pyfmt_raw_value(args.v[k].value ? args.v[k].value : "null");
                    ds4_buf_puts(b, py);
                    free(py);
                }
                ds4_buf_puts(b, "\n" Q4_PARAM_CLOSE "\n");
            }
            json_args_free(&args);
        } else if (tc->arguments && tc->arguments[0] && strcmp(tc->arguments, "{}") != 0) {
            ds4_buf_puts(b, Q4_PARAM_OPEN "arguments>\n");
            ds4_buf_puts(b, tc->arguments);
            ds4_buf_puts(b, "\n" Q4_PARAM_CLOSE "\n");
        }
        ds4_buf_puts(b, Q4_FN_CLOSE "\n" Q4_TC_END);
    }
}

static const char *q4_effort_str(ds4_think_mode m) {
    return m == DS4_THINK_NONE ? "off" : m == DS4_THINK_LOW ? "low" : m == DS4_THINK_MAX ? "xhigh" : "high";
}

static bool q4_role_is_tool(const char *role) {
    return role && (!strcmp(role, "tool") || !strcmp(role, "function"));
}

char *render_chat_prompt_qwen4(const chat_msgs *msgs, const char *tool_schemas, ds4_think_mode think_mode) {
    const bool think = ds4_think_mode_enabled(think_mode);
    const bool tool_context = chat_history_uses_tool_context(msgs, tool_schemas);
    buf sys = {0}, out = {0};
    int last_user_idx = -1;
    for (int i = 0; i < msgs->len; i++) {
        const chat_msg *m = &msgs->v[i];
        if (role_is_system(m->role)) {
            if (sys.len) ds4_buf_puts(&sys, "\n\n");
            ds4_buf_puts(&sys, m->content ? m->content : "");
        } else if (!strcmp(m->role, "user") || q4_role_is_tool(m->role)) {
            last_user_idx = i;
        }
    }
    if (tool_schemas && tool_schemas[0]) {
        if (sys.len) ds4_buf_puts(&sys, "\n\n");
        append_tools_prompt_qwen4(&sys, tool_schemas);
    }
    ds4_buf_printf(&out, "<|im_start|>system\nReasoning effort is set to %s.<|im_end|>\n", q4_effort_str(think_mode));
    if (sys.len) ds4_buf_printf(&out, "<|im_start|>system\n%s<|im_end|>\n", sys.ptr);
    ds4_buf_free(&sys);

    bool pending_assistant = false;
    bool in_tool_group = false;
    for (int i = 0; i < msgs->len; i++) {
        const chat_msg *m = &msgs->v[i];
        if (role_is_system(m->role)) continue;
        if (in_tool_group && !q4_role_is_tool(m->role)) {
            ds4_buf_puts(&out, "<|im_end|>\n");
            in_tool_group = false;
        }
        if (!strcmp(m->role, "assistant")) {
            ds4_buf_puts(&out, "<|im_start|>assistant\n<think>");
            if (think && (tool_context || i > last_user_idx) && m->reasoning && m->reasoning[0])
                ds4_buf_puts(&out, m->reasoning);
            ds4_buf_puts(&out, "</think>");
            const bool has_c = m->content && m->content[0];
            if (has_c) ds4_buf_puts(&out, m->content);
            append_qwen4_tool_calls_text(&out, &m->calls, has_c);
            ds4_buf_puts(&out, "<|im_end|>\n");
            pending_assistant = false;
        } else if (q4_role_is_tool(m->role)) {
            if (!in_tool_group) {
                ds4_buf_puts(&out, "<|im_start|>user");
                in_tool_group = true;
            }
            ds4_buf_puts(&out, "\n" Q4_RESP_START "\n");
            append_qwen4_tool_response_text(&out, m->content);
            ds4_buf_puts(&out, "\n" Q4_RESP_END);
            pending_assistant = true;
        } else {
            ds4_buf_printf(&out, "<|im_start|>user\n%s<|im_end|>\n", m->content ? m->content : "");
            pending_assistant = true;
        }
    }
    if (in_tool_group) ds4_buf_puts(&out, "<|im_end|>\n");
    if (pending_assistant) {
        ds4_buf_puts(&out, "<|im_start|>assistant\n");
        ds4_buf_puts(&out, think ? "<think>" : "<think></think>");
    }
    return ds4_buf_take(&out);
}

/* ---- Qwen4 XML 参数值规则(最终解析与流式投影共用, 保证逐字节一致) ---- */

void qwen4_strip_param_newlines(const char *raw, size_t start, size_t end,
                                size_t *out_start, size_t *out_end) {
    if (start < end) {
        if (raw[start] == '\n') start++;
        else if (raw[start] == '\r' && start + 1 < end && raw[start + 1] == '\n') start += 2;
    }
    if (end > start && raw[end - 1] == '\n') {
        end--;
        if (end > start && raw[end - 1] == '\r') end--;
    }
    *out_start = start;
    *out_end = end;
}

bool qwen4_value_is_valid_json(const char *raw, size_t len) {
    char *copy = xstrndup(raw ? raw : "", len);
    const char *p = copy;
    json_ws(&p);
    bool ok = *p != '\0' && json_skip_value(&p);
    if (ok) {
        json_ws(&p);
        ok = (*p == '\0');
    }
    free(copy);
    return ok;
}

static const char *qwen4_py_literal_to_json(const char *raw, size_t len) {
    size_t s = 0, e = len;
    while (s < e && isspace((unsigned char)raw[s])) s++;
    while (e > s && isspace((unsigned char)raw[e - 1])) e--;
    const size_t n = e - s;
    if (n == 4 && !strncasecmp(raw + s, "true", 4)) return "true";
    if (n == 5 && !strncasecmp(raw + s, "false", 5)) return "false";
    if (n == 4 && !strncmp(raw + s, "None", 4)) return "null";
    return NULL;
}

void qwen4_append_json_param_value(buf *out, const char *raw, size_t len, tool_prop_kind kind) {
    if (kind == TOOL_PROP_JSON) {
        const char *lit = qwen4_py_literal_to_json(raw ? raw : "", len);
        if (lit) {
            ds4_buf_puts(out, lit);
            return;
        }
        if (qwen4_value_is_valid_json(raw, len)) {
            char *copy = xstrndup(raw ? raw : "", len);
            char *min = json_minify_raw_value(copy);
            ds4_buf_puts(out, min && min[0] ? min : "null");
            free(min);
            free(copy);
            return;
        }
    }
    json_escape_n(out, raw ? raw : "", len);
}

const char *qwen4_find_tool_start(const char *s) {
    return s ? strstr(s, Q4_TC_START) : NULL;
}

const char *qwen4_find_tool_end(const char *s) {
    return s ? strstr(s, Q4_TC_END) : NULL;
}

/* 找文本里下一整组连续 <tool_call>...</tool_call>(含前面紧挨的空白分隔, 与 raw_dsml 边界一致)。 */
const char *qwen4_find_next_tool_block(const char *p, const char **end_out) {
    if (!p) return NULL;
    const char *s = strstr(p, Q4_TC_START);
    if (!s) return NULL;
    const char *raw_start = s;
    while (raw_start > p && (raw_start[-1] == '\n' || raw_start[-1] == '\r' || raw_start[-1] == ' ' || raw_start[-1] == '\t'))
        raw_start--;
    const char *cur = s;
    const char *last_end = NULL;
    for (;;) {
        const char *e = strstr(cur, Q4_TC_END);
        if (!e) return NULL;
        last_end = e + strlen(Q4_TC_END);
        const char *nxt = last_end;
        while (*nxt && isspace((unsigned char)*nxt)) nxt++;
        if (!strncmp(nxt, Q4_TC_START, strlen(Q4_TC_START))) {
            cur = nxt;
            continue;
        }
        break;
    }
    if (end_out) *end_out = last_end;
    return raw_start;
}

bool qwen4_has_unclosed_tool_call(const char *text, bool require_thinking_closed) {
    if (!text) return false;
    const char *p = text;
    if (require_thinking_closed) {
        const char *te = find_last_substr(text, "</think>");
        if (!te) return false;
        p = te + 8;
    }
    int depth = 0;
    const size_t sl = strlen(Q4_TC_START), el = strlen(Q4_TC_END);
    while (*p) {
        if (!strncmp(p, Q4_TC_START, sl)) { depth++; p += sl; }
        else if (!strncmp(p, Q4_TC_END, el)) { if (depth > 0) depth--; p += el; }
        else p++;
    }
    return depth > 0;
}

static const char *skip_ws(const char *p) {
    while (*p && isspace((unsigned char)*p)) p++;
    return p;
}

static void qwen4_split_reasoning(const char *text, size_t n, char **content_out, char **reasoning_out) {
    char *s = xstrndup(text ? text : "", n);
    char *body = s;
    if (!strncmp(body, "<think>", 7)) body += 7;
    char *think_end = strstr(body, "</think>");
    if (think_end) {
        *think_end = '\0';
        *reasoning_out = xstrdup(body);
        *content_out = xstrdup(think_end + 8);
    } else {
        *reasoning_out = NULL;
        *content_out = xstrdup(s);
    }
    free(s);
}

static char *extract_tag_ident(const char *start, const char *tag_end) {
    while (start < tag_end && isspace((unsigned char)*start)) start++;
    while (tag_end > start && isspace((unsigned char)tag_end[-1])) tag_end--;
    if (tag_end <= start) return NULL;
    return xstrndup(start, (size_t)(tag_end - start));
}

bool parse_qwen4_generated_message(const char *text, const tool_schema_orders *orders,
                                   bool require_thinking_closed,
                                   char **content_out, char **reasoning_out,
                                   tool_calls *calls) {
    text = text ? text : "";
    const char *tool_search = text;
    if (require_thinking_closed) {
        const char *think_end = find_last_substr(text, "</think>");
        if (!think_end) {
            fprintf(stderr, "ds4-server: thinking not closed, returning it as reasoning with empty content\n");
            const char *body = text;
            if (!strncmp(body, "<think>", 7)) body += 7;
            *reasoning_out = xstrdup(body);
            *content_out = xstrdup("");
            return true;
        }
        tool_search = think_end + 8;
    }

    const char *start = qwen4_find_tool_start(tool_search);
    if (!start) {
        qwen4_split_reasoning(text, strlen(text), content_out, reasoning_out);
        return true;
    }

    const size_t content_len = trim_tool_separator_ws(text, 0, (size_t)(start - text));
    const char *raw_block_start = text + content_len;
    const char *p = start;
    const char *last_block_end = NULL;
    const size_t tc_sl = strlen(Q4_TC_START), tc_el = strlen(Q4_TC_END);
    const size_t fn_ol = strlen(Q4_FN_OPEN), fn_cl = strlen(Q4_FN_CLOSE);
    const size_t pa_ol = strlen(Q4_PARAM_OPEN), pa_cl = strlen(Q4_PARAM_CLOSE);

    for (;;) {
        p = skip_ws(p);
        if (!*p) break;
        if (strncmp(p, Q4_TC_START, tc_sl) != 0) return false;
        p += tc_sl;
        int block_fns = 0;
        for (;;) {
            p = skip_ws(p);
            if (!strncmp(p, Q4_TC_END, tc_el)) {
                if (block_fns == 0) return false;
                p += tc_el;
                last_block_end = p;
                break;
            }
            if (strncmp(p, Q4_FN_OPEN, fn_ol) != 0) return false;
            const char *tag_end = strchr(p + fn_ol, '>');
            if (!tag_end) return false;
            char *fn_name = extract_tag_ident(p + fn_ol, tag_end);
            if (!fn_name) return false;
            p = tag_end + 1;

            buf args = {0};
            for (;;) {
                p = skip_ws(p);
                if (!strncmp(p, Q4_FN_CLOSE, fn_cl)) {
                    p += fn_cl;
                    break;
                }
                if (strncmp(p, Q4_PARAM_OPEN, pa_ol) != 0) {
                    free(fn_name); ds4_buf_free(&args); return false;
                }
                tag_end = strchr(p + pa_ol, '>');
                if (!tag_end) {
                    free(fn_name); ds4_buf_free(&args); return false;
                }
                char *param_name = extract_tag_ident(p + pa_ol, tag_end);
                if (!param_name) {
                    free(fn_name); ds4_buf_free(&args); return false;
                }
                const char *val_raw = tag_end + 1;
                const char *val_end = strstr(val_raw, Q4_PARAM_CLOSE);
                if (!val_end) {
                    free(fn_name); free(param_name); ds4_buf_free(&args); return false;
                }
                size_t vs = 0, ve = 0;
                qwen4_strip_param_newlines(val_raw, 0, (size_t)(val_end - val_raw), &vs, &ve);
                if (args.len) ds4_buf_puts(&args, ", ");
                json_escape(&args, param_name);
                ds4_buf_puts(&args, ": ");
                const tool_prop_kind kind = tool_schema_orders_prop_kind(orders, fn_name, param_name);
                qwen4_append_json_param_value(&args, val_raw + vs, ve - vs, kind);
                free(param_name);
                p = val_end + pa_cl;
            }

            tool_call tc = {0};
            tc.name = fn_name;
            buf wrapped = {0};
            ds4_buf_putc(&wrapped, '{');
            ds4_buf_puts(&wrapped, args.ptr ? args.ptr : "");
            ds4_buf_putc(&wrapped, '}');
            tc.arguments = ds4_buf_take(&wrapped);
            tool_calls_push(calls, tc);
            ds4_buf_free(&args);
            block_fns++;
        }
    }

    if (calls->len == 0 || !last_block_end) return false;
    free(calls->raw_dsml);
    calls->raw_dsml = xstrndup(raw_block_start, (size_t)(last_block_end - raw_block_start));
    qwen4_split_reasoning(text, content_len, content_out, reasoning_out);
    return true;
}
