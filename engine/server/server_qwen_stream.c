/* server_qwen_stream.c — Qwen4 原生 XML 工具调用的流式投影(OpenAI SSE / Anthropic SSE 共用状态机)。
 *
 * 与最终解析(server_qwen_tool.c)共享同一套边界规则:
 *   - 支持同一轮连续多个 <tool_call>...</tool_call> 并行调用;
 *   - <parameter=KEY> 后剥至多 1 个前导 \n(\r\n), </parameter> 前剥至多 1 个尾随 \n(\r\n);
 *   - string 参数实时逐块流式投影(无 XML 实体反转义, 仅扣留半截 </parameter>、1 个尾随换行和半截 UTF-8);
 *   - schema 声明为非 string(integer/number/boolean/array/object)的参数在 </parameter> 闭合时
 *     走 qwen4_append_json_param_value 一次吐出, 保证与最终解析逐字节相同。 */

#include "server_internal.h"

#define Q4_TC_START    "<tool_call>"
#define Q4_TC_END      "</tool_call>"
#define Q4_FN_OPEN     "<function="
#define Q4_FN_CLOSE    "</function>"
#define Q4_PARAM_OPEN  "<parameter="
#define Q4_PARAM_CLOSE "</parameter>"

typedef struct {
    dsml_tool_stream_state *state;
    size_t *parse_pos;
    int *index;
    bool *active;
    bool *emitted_any;
    bool *args_open;
    bool *first_param;
    bool *param_is_string;
    bool *qwen_buffer_param;
    size_t *param_val_start;
    char **cur_tool;
    char **cur_param;
    const tool_schema_orders *orders;
    void *ctx;
    bool (*open_call)(void *ctx, const char *name);
    bool (*emit_args)(void *ctx, const char *text, size_t len);
    bool (*close_call)(void *ctx);
} qwen_stream_ops;

static bool qwen_stream_fail(qwen_stream_ops *o) {
    *o->active = false;
    *o->state = DSML_TOOL_ERROR;
    return true;
}

static bool qwen_emit_string_frag(qwen_stream_ops *o, const char *text, size_t len) {
    if (len == 0) return true;
    buf frag = {0};
    json_escape_fragment_n(&frag, text, len);
    bool ok = o->emit_args(o->ctx, frag.ptr ? frag.ptr : "", frag.len);
    ds4_buf_free(&frag);
    return ok;
}

static bool qwen_emit_param_prefix(qwen_stream_ops *o, const char *name, bool is_string) {
    buf frag = {0};
    if (*o->first_param) *o->first_param = false;
    else ds4_buf_putc(&frag, ',');
    json_escape(&frag, name ? name : "");
    ds4_buf_putc(&frag, ':');
    if (is_string) ds4_buf_putc(&frag, '"');
    bool ok = o->emit_args(o->ctx, frag.ptr ? frag.ptr : "", frag.len);
    ds4_buf_free(&frag);
    return ok;
}

/* 扣住尾巴可能的半截 </parameter>、至多一个尾随 \n(\r\n / 孤立 \r)和半截 UTF-8。 */
static size_t qwen_param_safe_len(const char *raw, size_t start, size_t raw_len) {
    size_t limit = raw_len;
    const size_t end_len = strlen(Q4_PARAM_CLOSE);
    const size_t scan = raw_len > start + end_len ? raw_len - end_len : start;
    for (size_t i = raw_len; i > scan; i--) {
        if (raw[i - 1] != '<') continue;
        const size_t marker = i - 1;
        if (raw_partial_lit(raw, raw_len, marker, Q4_PARAM_CLOSE)) limit = marker;
        break;
    }
    if (limit > start && raw[limit - 1] == '\n') {
        limit--;
        if (limit > start && raw[limit - 1] == '\r') limit--;
    } else if (limit > start && raw[limit - 1] == '\r') {
        limit--;
    }
    return utf8_stream_safe_len(raw, start, limit, false);
}

static char *qwen_trim_ident(const char *start, const char *end) {
    while (start < end && isspace((unsigned char)*start)) start++;
    while (end > start && isspace((unsigned char)end[-1])) end--;
    if (end <= start) return NULL;
    return xstrndup(start, (size_t)(end - start));
}

static bool qwen_stream_run(qwen_stream_ops *o, const char *raw, size_t raw_len, bool final) {
    const size_t tc_sl = strlen(Q4_TC_START), tc_el = strlen(Q4_TC_END);
    const size_t fn_ol = strlen(Q4_FN_OPEN), fn_cl = strlen(Q4_FN_CLOSE);
    const size_t pa_ol = strlen(Q4_PARAM_OPEN), pa_cl = strlen(Q4_PARAM_CLOSE);

    while (*o->active) {
        if (*o->state == DSML_TOOL_BETWEEN_BLOCKS) {
            while (*o->parse_pos < raw_len && isspace((unsigned char)raw[*o->parse_pos])) (*o->parse_pos)++;
            if (*o->parse_pos >= raw_len) {
                if (final) {
                    *o->active = false;
                    *o->state = DSML_TOOL_DONE;
                }
                return true;
            }
            if (raw_full_lit(raw, raw_len, *o->parse_pos, Q4_TC_START)) {
                *o->parse_pos += tc_sl;
                free(*o->cur_tool); *o->cur_tool = NULL;
                *o->state = DSML_TOOL_BETWEEN_INVOKES;
                continue;
            }
            if (!final && raw_partial_lit(raw, raw_len, *o->parse_pos, Q4_TC_START)) return true;
            return qwen_stream_fail(o);
        }

        if (*o->parse_pos >= raw_len) return true;

        if (*o->state == DSML_TOOL_BETWEEN_INVOKES) {
            while (*o->parse_pos < raw_len && isspace((unsigned char)raw[*o->parse_pos])) (*o->parse_pos)++;
            if (*o->parse_pos >= raw_len) return true;
            if (raw_full_lit(raw, raw_len, *o->parse_pos, Q4_TC_END)) {
                if (!*o->cur_tool) return qwen_stream_fail(o);   /* 空 <tool_call></tool_call> 非法 */
                *o->parse_pos += tc_el;
                *o->state = DSML_TOOL_BETWEEN_BLOCKS;
                continue;
            }
            if (!final && raw_partial_any(raw, raw_len, *o->parse_pos, Q4_TC_END, Q4_FN_OPEN)) return true;
            if (raw_full_lit(raw, raw_len, *o->parse_pos, Q4_FN_OPEN)) {
                const char *name_s = raw + *o->parse_pos + fn_ol;
                const char *tag_end = memchr(name_s, '>', raw_len - (*o->parse_pos + fn_ol));
                if (!tag_end) return final ? qwen_stream_fail(o) : true;
                char *name = qwen_trim_ident(name_s, tag_end);
                if (!name) return qwen_stream_fail(o);
                if (!o->open_call(o->ctx, name)) { free(name); return false; }
                free(*o->cur_tool);
                *o->cur_tool = name;
                *o->emitted_any = true;
                *o->args_open = true;
                *o->first_param = true;
                *o->parse_pos = (size_t)(tag_end - raw) + 1;
                *o->state = DSML_TOOL_BETWEEN_PARAMS;
                continue;
            }
            return qwen_stream_fail(o);
        }

        if (*o->state == DSML_TOOL_BETWEEN_PARAMS) {
            while (*o->parse_pos < raw_len && isspace((unsigned char)raw[*o->parse_pos])) (*o->parse_pos)++;
            if (*o->parse_pos >= raw_len) return true;
            if (raw_full_lit(raw, raw_len, *o->parse_pos, Q4_FN_CLOSE)) {
                if (*o->args_open && !o->close_call(o->ctx)) return false;
                *o->args_open = false;
                *o->parse_pos += fn_cl;
                (*o->index)++;
                *o->state = DSML_TOOL_BETWEEN_INVOKES;
                continue;
            }
            if (!final && raw_partial_any(raw, raw_len, *o->parse_pos, Q4_FN_CLOSE, Q4_PARAM_OPEN)) return true;
            if (raw_full_lit(raw, raw_len, *o->parse_pos, Q4_PARAM_OPEN)) {
                const char *name_s = raw + *o->parse_pos + pa_ol;
                const char *tag_end = memchr(name_s, '>', raw_len - (*o->parse_pos + pa_ol));
                if (!tag_end) return final ? qwen_stream_fail(o) : true;
                size_t after = (size_t)(tag_end - raw) + 1;
                /* 等 1~2 字节确认有没有紧跟 '>' 的前导 \n(\r\n) */
                if (!final && after >= raw_len) return true;
                if (!final && after < raw_len && raw[after] == '\r' && after + 1 >= raw_len) return true;
                char *pname = qwen_trim_ident(name_s, tag_end);
                if (!pname) return qwen_stream_fail(o);
                if (after < raw_len) {
                    if (raw[after] == '\n') after++;
                    else if (raw[after] == '\r' && after + 1 < raw_len && raw[after + 1] == '\n') after += 2;
                }
                const tool_prop_kind kind = tool_schema_orders_prop_kind(o->orders, *o->cur_tool, pname);
                *o->param_val_start = after;
                *o->parse_pos = after;
                if (kind == TOOL_PROP_JSON) {
                    *o->param_is_string = false;
                    *o->qwen_buffer_param = true;
                    free(*o->cur_param);
                    *o->cur_param = pname;
                } else {
                    *o->param_is_string = true;
                    *o->qwen_buffer_param = false;
                    bool ok = qwen_emit_param_prefix(o, pname, true);
                    free(pname);
                    if (!ok) return false;
                }
                *o->state = DSML_TOOL_PARAM_VALUE;
                continue;
            }
            return qwen_stream_fail(o);
        }

        if (*o->state == DSML_TOOL_PARAM_VALUE) {
            const char *end = find_lit_bounded(raw + *o->parse_pos, raw_len - *o->parse_pos, Q4_PARAM_CLOSE);
            if (end) {
                size_t ve = (size_t)(end - raw);
                if (ve > *o->param_val_start && raw[ve - 1] == '\n') {
                    ve--;
                    if (ve > *o->param_val_start && raw[ve - 1] == '\r') ve--;
                }
                if (*o->qwen_buffer_param) {
                    buf frag = {0};
                    if (*o->first_param) *o->first_param = false;
                    else ds4_buf_putc(&frag, ',');
                    json_escape(&frag, *o->cur_param ? *o->cur_param : "");
                    ds4_buf_putc(&frag, ':');
                    qwen4_append_json_param_value(&frag, raw + *o->param_val_start,
                                                  ve - *o->param_val_start, TOOL_PROP_JSON);
                    bool ok = o->emit_args(o->ctx, frag.ptr ? frag.ptr : "", frag.len);
                    ds4_buf_free(&frag);
                    free(*o->cur_param); *o->cur_param = NULL;
                    *o->qwen_buffer_param = false;
                    if (!ok) return false;
                } else {
                    if (ve > *o->parse_pos && !qwen_emit_string_frag(o, raw + *o->parse_pos, ve - *o->parse_pos))
                        return false;
                    if (!o->emit_args(o->ctx, "\"", 1)) return false;
                }
                *o->parse_pos = (size_t)(end - raw) + pa_cl;
                *o->state = DSML_TOOL_BETWEEN_PARAMS;
                continue;
            }
            if (*o->qwen_buffer_param) return true;
            size_t limit = qwen_param_safe_len(raw, *o->parse_pos, raw_len);
            if (limit > *o->parse_pos) {
                if (!qwen_emit_string_frag(o, raw + *o->parse_pos, limit - *o->parse_pos)) return false;
                *o->parse_pos = limit;
            }
            return true;
        }
        return true;
    }
    return true;
}

/* ---- OpenAI SSE 绑定 ---- */
typedef struct { int fd; server *s; const request *r; const char *id; openai_tool_stream *ts; } qwen_openai_ctx;

static bool qwen_openai_open(void *v, const char *name) {
    qwen_openai_ctx *c = v;
    const char *tid = openai_tool_stream_id_pub(c->s, c->ts, c->ts->index);
    return sse_chat_tool_call_start_delta_pub(c->fd, c->r, c->id, c->ts->index, tid, name) &&
           sse_chat_tool_call_args_delta_pub(c->fd, c->r, c->id, c->ts->index, "{", 1);
}
static bool qwen_openai_emit(void *v, const char *text, size_t len) {
    qwen_openai_ctx *c = v;
    return sse_chat_tool_call_args_delta_pub(c->fd, c->r, c->id, c->ts->index, text, len);
}
static bool qwen_openai_close(void *v) {
    return qwen_openai_emit(v, "}", 1);
}

bool qwen4_openai_tool_stream_init(openai_tool_stream *ts, const char *raw, size_t raw_len, size_t pos) {
    if (!raw_full_lit(raw, raw_len, pos, Q4_TC_START)) return false;
    ts->active = true;
    ts->qwen_mode = true;
    ts->state = DSML_TOOL_BETWEEN_INVOKES;
    ts->parse_pos = pos + strlen(Q4_TC_START);
    return true;
}

bool qwen4_openai_tool_stream_update(int fd, server *s, const request *r, const char *id,
                                     openai_tool_stream *ts, const char *raw, size_t raw_len, bool final) {
    qwen_openai_ctx ctx = { fd, s, r, id, ts };
    qwen_stream_ops ops = {
        &ts->state, &ts->parse_pos, &ts->index, &ts->active, &ts->emitted_any,
        &ts->args_open, &ts->first_param, &ts->param_is_string, &ts->qwen_buffer_param,
        &ts->param_val_start, &ts->cur_tool, &ts->cur_param,
        r ? &r->tool_orders : NULL, &ctx,
        qwen_openai_open, qwen_openai_emit, qwen_openai_close,
    };
    return qwen_stream_run(&ops, raw, raw_len, final);
}

/* ---- Anthropic SSE 绑定 ---- */
typedef struct { int fd; server *s; const char *id; anthropic_stream *st; } qwen_anth_ctx;

static bool qwen_anth_open(void *v, const char *name) {
    qwen_anth_ctx *c = v;
    const char *tid = anthropic_tool_stream_id_pub(c->s, &c->st->tool, c->st->tool.index);
    return anthropic_sse_open_tool_block_pub(c->fd, c->st, tid, name) &&
           anthropic_tool_emit_args_fragment(c->fd, c->st, "{", 1);
}
static bool qwen_anth_emit(void *v, const char *text, size_t len) {
    qwen_anth_ctx *c = v;
    return anthropic_tool_emit_args_fragment(c->fd, c->st, text, len);
}
static bool qwen_anth_close(void *v) {
    qwen_anth_ctx *c = v;
    return anthropic_tool_emit_args_fragment(c->fd, c->st, "}", 1) &&
           anthropic_sse_close_block_live(c->fd, c->id, c->st);
}

bool qwen4_anthropic_tool_stream_init(anthropic_tool_stream *ts, const char *raw, size_t raw_len, size_t pos) {
    if (!raw_full_lit(raw, raw_len, pos, Q4_TC_START)) return false;
    ts->active = true;
    ts->qwen_mode = true;
    ts->state = DSML_TOOL_BETWEEN_INVOKES;
    ts->parse_pos = pos + strlen(Q4_TC_START);
    return true;
}

bool qwen4_anthropic_tool_stream_update(int fd, server *s, const request *r, const char *id,
                                        anthropic_stream *st, const char *raw, size_t raw_len, bool final) {
    anthropic_tool_stream *ts = &st->tool;
    qwen_anth_ctx ctx = { fd, s, id, st };
    qwen_stream_ops ops = {
        &ts->state, &ts->parse_pos, &ts->index, &ts->active, &ts->emitted_any,
        &ts->args_open, &ts->first_param, &ts->param_is_string, &ts->qwen_buffer_param,
        &ts->param_val_start, &ts->cur_tool, &ts->cur_param,
        r ? &r->tool_orders : NULL, &ctx,
        qwen_anth_open, qwen_anth_emit, qwen_anth_close,
    };
    return qwen_stream_run(&ops, raw, raw_len, final);
}

/* Qwen4 XML 语法位跟踪(v41_syntax_greedy): 标签/参数头与 </tool_call> 后取 argmax, 参数值体照请求采样。 */
void qwen4_decode_tracker_update(dsml_decode_tracker *dt, const char *raw, size_t raw_len) {
    if (!dt || !raw) return;
    const size_t tc_sl = strlen(Q4_TC_START), tc_el = strlen(Q4_TC_END);
    const size_t fn_ol = strlen(Q4_FN_OPEN), fn_cl = strlen(Q4_FN_CLOSE);
    const size_t pa_ol = strlen(Q4_PARAM_OPEN), pa_cl = strlen(Q4_PARAM_CLOSE);
    for (;;) {
        if (dt->mode == DSML_TRACK_DONE) { dt->decode = DSML_DECODE_OUTSIDE; return; }
        if (dt->mode == DSML_TRACK_SEARCH) {
            const char *p = find_lit_bounded(raw + dt->pos, raw_len - dt->pos, Q4_TC_START);
            if (!p) {
                dt->pos = raw_len > tc_sl ? raw_len - tc_sl : 0;
                dt->decode = DSML_DECODE_OUTSIDE;
                return;
            }
            dt->pos = (size_t)(p - raw) + tc_sl;
            dt->mode = DSML_TRACK_STRUCTURAL;
            dt->decode = DSML_DECODE_STRUCTURAL;
        }
        if (dt->mode == DSML_TRACK_BETWEEN_BLOCKS) {
            while (dt->pos < raw_len && isspace((unsigned char)raw[dt->pos])) dt->pos++;
            if (dt->pos >= raw_len) { dt->decode = DSML_DECODE_STRUCTURAL; return; }
            if (raw_full_lit(raw, raw_len, dt->pos, Q4_TC_START)) {
                dt->pos += tc_sl;
                dt->mode = DSML_TRACK_STRUCTURAL;
                dt->decode = DSML_DECODE_STRUCTURAL;
                goto structural;
            }
            if (raw_partial_lit(raw, raw_len, dt->pos, Q4_TC_START)) { dt->decode = DSML_DECODE_STRUCTURAL; return; }
            dt->mode = DSML_TRACK_DONE;
            dt->decode = DSML_DECODE_OUTSIDE;
            return;
        }
        if (dt->mode == DSML_TRACK_STRING_BODY) {
            while (dt->pos < raw_len) {
                if (raw_full_lit(raw, raw_len, dt->pos, Q4_PARAM_CLOSE)) {
                    dt->pos += pa_cl;
                    dt->mode = DSML_TRACK_STRUCTURAL;
                    dt->decode = DSML_DECODE_STRUCTURAL;
                    goto structural;
                }
                if (raw_len - dt->pos >= 2 && raw_partial_lit(raw, raw_len, dt->pos, Q4_PARAM_CLOSE)) {
                    dt->decode = DSML_DECODE_STRUCTURAL;
                    return;
                }
                dt->pos++;
            }
            dt->decode = DSML_DECODE_STRING_BODY;
            return;
        }
structural:
        while (dt->mode == DSML_TRACK_STRUCTURAL) {
            while (dt->pos < raw_len && isspace((unsigned char)raw[dt->pos])) dt->pos++;
            if (dt->pos >= raw_len) { dt->decode = DSML_DECODE_STRUCTURAL; return; }
            if (raw_full_lit(raw, raw_len, dt->pos, Q4_TC_END)) {
                dt->pos += tc_el;
                dt->mode = DSML_TRACK_BETWEEN_BLOCKS;
                dt->decode = DSML_DECODE_STRUCTURAL;
                break;
            }
            if (raw_full_lit(raw, raw_len, dt->pos, Q4_FN_CLOSE)) { dt->pos += fn_cl; continue; }
            if (raw_full_lit(raw, raw_len, dt->pos, Q4_FN_OPEN)) {
                const char *tag_end = memchr(raw + dt->pos + fn_ol, '>', raw_len - (dt->pos + fn_ol));
                if (!tag_end) { dt->decode = DSML_DECODE_STRUCTURAL; return; }
                dt->pos = (size_t)(tag_end - raw) + 1;
                continue;
            }
            if (raw_full_lit(raw, raw_len, dt->pos, Q4_PARAM_OPEN)) {
                const char *tag_end = memchr(raw + dt->pos + pa_ol, '>', raw_len - (dt->pos + pa_ol));
                if (!tag_end) { dt->decode = DSML_DECODE_STRUCTURAL; return; }
                dt->pos = (size_t)(tag_end - raw) + 1;
                dt->mode = DSML_TRACK_STRING_BODY;
                dt->decode = DSML_DECODE_STRING_BODY;
                break;
            }
            dt->decode = DSML_DECODE_STRUCTURAL;
            return;
        }
    }
}
