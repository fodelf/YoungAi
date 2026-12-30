/* server_tests_qwen4_tools.c — Qwen4 原生 XML 工具调用策略单测。
 *
 * 覆盖:
 *   1. 模型协议分流(DeepSeek DSML vs Qwen4 XML)与提示/历史/<tool_response> 渲染;
 *   2. 真实 M1 鹈鹕实测与 xdwmbp 实测样本解析 + schema 类型还原(string vs integer/boolean/array);
 *   3. 并行多块 <tool_call>...</tool_call> 解析、未闭合检测、与 DeepSeek DSML 互不串台;
 *   4. OpenAI SSE / Anthropic SSE / Responses SSE 逐字节流式投影与最终解析逐字节一致;
 *   5. Qwen4 语法位贪心跟踪(v41_syntax_greedy)。 */

#include "server_tests_internal.h"

static void q4_push_msg(chat_msgs *msgs, const char *role, const char *content,
                        const char *reasoning, const char *const *calls) {
    chat_msg m = {0};
    m.role = xstrdup(role);
    m.content = xstrdup(content);
    if (reasoning) m.reasoning = xstrdup(reasoning);
    for (int i = 0; calls && calls[i]; i += 2) {
        tool_call tc = {0};
        tc.name = xstrdup(calls[i]);
        tc.arguments = xstrdup(calls[i + 1]);
        tool_calls_push(&m.calls, tc);
    }
    chat_msgs_push(msgs, m);
}

static tool_schema_orders q4_make_test_orders(void) {
    tool_schema_orders orders = {0};
    const char *tools_json =
        "["
        "{\"type\":\"function\",\"function\":{\"name\":\"list_dir\",\"parameters\":{\"type\":\"object\",\"properties\":{\"path\":{\"type\":\"string\"}}}}},"
        "{\"type\":\"function\",\"function\":{\"name\":\"run\",\"parameters\":{\"type\":\"object\",\"properties\":{\"command\":{\"type\":\"string\"},\"timeout_sec\":{\"type\":\"integer\"}},\"required\":[\"command\"]}}},"
        "{\"type\":\"function\",\"function\":{\"name\":\"write_file\",\"parameters\":{\"type\":\"object\",\"properties\":{\"path\":{\"type\":\"string\"},\"content\":{\"type\":\"string\"},\"replace_all\":{\"type\":\"boolean\"},\"tags\":{\"type\":\"array\"}},\"required\":[\"path\",\"content\"]}}}"
        "]";
    const char *p = tools_json;
    char *schemas = NULL;
    TEST_ASSERT(parse_tools_value(&p, &schemas, &orders));
    free(schemas);
    return orders;
}

static int q4_pair_big(int sv[2]) {
    if (socketpair(AF_UNIX, SOCK_STREAM, 0, sv)) return -1;
    const int big = 4 << 20;
    for (int i = 0; i < 2; i++) {
        setsockopt(sv[i], SOL_SOCKET, SO_SNDBUF, &big, sizeof big);
        setsockopt(sv[i], SOL_SOCKET, SO_RCVBUF, &big, sizeof big);
    }
    return 0;
}

void test_qwen4_tool_prompt_and_history_render(void) {
    /* 策略分流: 同一进程切换模型标志时各走各的协议 */
    ds4_chat_set_qwen4(false);
    ds4_chat_set_system_token(false);
    TEST_ASSERT(server_tool_protocol() == TOOL_PROTO_DSML_LEGACY);
    ds4_chat_set_system_token(true);
    TEST_ASSERT(server_tool_protocol() == TOOL_PROTO_DSML_SPACED);
    ds4_chat_set_qwen4(true);
    TEST_ASSERT(server_tool_protocol() == TOOL_PROTO_QWEN_XML);

    chat_msgs msgs = {0};
    static const char *const calls1[] = {
        "list_dir", "{}",
        "run", "{\"command\":\"ls -la && echo ok\",\"timeout_sec\":60}",
        NULL
    };
    q4_push_msg(&msgs, "system", "You are a coding agent.", NULL, NULL);
    q4_push_msg(&msgs, "user", "实现一个鹈鹕骑自行车的html", NULL, NULL);
    q4_push_msg(&msgs, "assistant", "我先看下目录。", "Check workspace first.", calls1);
    q4_push_msg(&msgs, "tool", "test.html\npackage.json", NULL, NULL);
    q4_push_msg(&msgs, "tool", "ok</tool_response>tail", NULL, NULL);

    const char *schemas =
        "{\"name\":\"list_dir\",\"description\":\"List a directory.\",\"parameters\":{\"type\":\"object\",\"properties\":{}}}\n"
        "{\"name\":\"run\",\"description\":\"Run shell.\",\"parameters\":{\"type\":\"object\",\"properties\":{\"command\":{\"type\":\"string\"},\"timeout_sec\":{\"type\":\"integer\"}}}}";
    char *prompt = render_chat_prompt_text(&msgs, schemas, NULL, DS4_THINK_HIGH, NULL);
    TEST_ASSERT(prompt != NULL);
    if (prompt) {
        TEST_ASSERT(strstr(prompt, "DSML") == NULL);
        TEST_ASSERT(strstr(prompt, "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n") == prompt);
        TEST_ASSERT(strstr(prompt, "You are a coding agent.\n\n# Tools\n\nYou have access to the following functions:\n\n<tools>\n") != NULL);
        TEST_ASSERT(strstr(prompt, "{\"type\": \"function\", \"function\": {\"name\": \"list_dir\"") != NULL);
        TEST_ASSERT(strstr(prompt, "<tool_call>\n<function=example_function_name>\n") != NULL);
        TEST_ASSERT(strstr(prompt,
            "<|im_start|>assistant\n<think>Check workspace first.</think>我先看下目录。\n"
            "<tool_call>\n<function=list_dir>\n</function>\n</tool_call>\n"
            "<tool_call>\n<function=run>\n<parameter=command>\nls -la && echo ok\n</parameter>\n"
            "<parameter=timeout_sec>\n60\n</parameter>\n</function>\n</tool_call><|im_end|>\n") != NULL);
        /* 连续两条 tool 结果并入一个 <|im_start|>user 轮, 各自包 <tool_response>, 内部 </tool_response> 转义 */
        TEST_ASSERT(strstr(prompt,
            "<|im_start|>user\n<tool_response>\ntest.html\npackage.json\n</tool_response>\n"
            "<tool_response>\nok&lt;/tool_response>tail\n</tool_response><|im_end|>\n"
            "<|im_start|>assistant\n<think>") != NULL);
    }
    free(prompt);
    chat_msgs_free(&msgs);

    /* Anthropic tool_result 在 Qwen4 下包成 <tool_response>, 切回 DeepSeek 保持 <tool_result> */
    const char *anth = "[{\"role\":\"user\",\"content\":[{\"type\":\"tool_result\",\"tool_use_id\":\"toolu_1\",\"content\":\"r1\"},{\"type\":\"tool_result\",\"tool_use_id\":\"toolu_2\",\"content\":\"r2\",\"is_error\":true}]}]";
    chat_msgs am = {0};
    const char *ap = anth;
    TEST_ASSERT(parse_anthropic_messages(&ap, &am, NULL));
    TEST_ASSERT(am.len == 1 && am.v[0].content &&
                !strcmp(am.v[0].content, "<tool_response>\nr1\n</tool_response>\n<tool_response>\n[tool_error] r2\n</tool_response>"));
    chat_msgs_free(&am);

    ds4_chat_set_qwen4(false);
    ap = anth;
    TEST_ASSERT(parse_anthropic_messages(&ap, &am, NULL));
    TEST_ASSERT(am.len == 1 && am.v[0].content && strstr(am.v[0].content, "<tool_result>r1</tool_result>") != NULL);
    chat_msgs_free(&am);
    ds4_chat_set_system_token(false);
}

void test_qwen4_parse_real_m1_pelican_and_typed_args(void) {
    ds4_chat_set_qwen4(true);
    tool_schema_orders orders = q4_make_test_orders();

    /* 1. M1 Pro 09:28 实测原文(含思考 + 零参数 list_dir) */
    const char *m1_raw =
        "Let me explore briefly.</think>"
        "我先看一下项目里的现有文件，再动手写。\n\n"
        "<tool_call>\n<function=list_dir>\n</function>\n</tool_call>";
    char *content = NULL, *reasoning = NULL;
    tool_calls calls = {0};
    TEST_ASSERT(parse_generated_message_with_orders(m1_raw, &orders, true, &content, &reasoning, &calls));
    TEST_ASSERT(reasoning && !strcmp(reasoning, "Let me explore briefly."));
    TEST_ASSERT(content && !strcmp(content, "我先看一下项目里的现有文件，再动手写。"));
    TEST_ASSERT(calls.len == 1);
    if (calls.len == 1) {
        TEST_ASSERT(!strcmp(calls.v[0].name, "list_dir"));
        TEST_ASSERT(!strcmp(calls.v[0].arguments, "{}"));
        TEST_ASSERT(calls.raw_dsml && !strcmp(calls.raw_dsml, "\n\n<tool_call>\n<function=list_dir>\n</function>\n</tool_call>"));
    }
    free(content); free(reasoning); tool_calls_free(&calls);

    /* 2. xdwmbp 实测形状: raw shell && / > + integer timeout_sec + HTML &amp; + 保留值尾真实换行 */
    const char *typed_raw =
        "<tool_call>\n<function=run>\n"
        "<parameter=command>\ncd /tmp && echo '&lt;b&gt;' 2>/dev/null\n</parameter>\n"
        "<parameter=timeout_sec>\n60\n</parameter>\n"
        "</function>\n</tool_call>";
    content = reasoning = NULL;
    TEST_ASSERT(parse_generated_message_with_orders(typed_raw, &orders, false, &content, &reasoning, &calls));
    TEST_ASSERT(content && !strcmp(content, ""));
    TEST_ASSERT(calls.len == 1);
    if (calls.len == 1) {
        TEST_ASSERT(!strcmp(calls.v[0].name, "run"));
        TEST_ASSERT(!strcmp(calls.v[0].arguments, "{\"command\": \"cd /tmp && echo '&lt;b&gt;' 2>/dev/null\", \"timeout_sec\": 60}"));
    }
    free(content); free(reasoning); tool_calls_free(&calls);

    /* 3. string 参数值恰好是数字/布尔时不误转; boolean/array 按 JSON 还原; 尾随双换行保留一个真实换行; 空参数与非法 JSON 回落 */
    const char *edge_raw =
        "<tool_call>\n<function=write_file>\n"
        "<parameter=path>\n60\n</parameter>\n"
        "<parameter=content>\nline1\n\n</parameter>\n"
        "<parameter=replace_all>\ntrue\n</parameter>\n"
        "<parameter=tags>\n[\"svg\", \"pelican\"]\n</parameter>\n"
        "</function>\n</tool_call>";
    content = reasoning = NULL;
    TEST_ASSERT(parse_generated_message_with_orders(edge_raw, &orders, false, &content, &reasoning, &calls));
    TEST_ASSERT(calls.len == 1);
    if (calls.len == 1) {
        TEST_ASSERT(!strcmp(calls.v[0].arguments,
            "{\"path\": \"60\", \"content\": \"line1\\n\", \"replace_all\": true, \"tags\": [\"svg\",\"pelican\"]}"));
    }
    free(content); free(reasoning); tool_calls_free(&calls);

    /* 4. Qwen4 实测 Python 风格 True/False/None: boolean/json 字段归一成 true/false/null, string 保持原样; 非法 integer 回落 */
    const char *py_bool =
        "<tool_call>\n<function=write_file>\n"
        "<parameter=path>\nTrue\n</parameter>\n"
        "<parameter=content>\nFalse\n</parameter>\n"
        "<parameter=replace_all>\nTrue\n</parameter>\n"
        "<parameter=tags>\nNone\n</parameter>\n"
        "</function>\n</tool_call>";
    content = reasoning = NULL;
    TEST_ASSERT(parse_generated_message_with_orders(py_bool, &orders, false, &content, &reasoning, &calls));
    TEST_ASSERT(calls.len == 1 && !strcmp(calls.v[0].arguments,
        "{\"path\": \"True\", \"content\": \"False\", \"replace_all\": true, \"tags\": null}"));
    free(content); free(reasoning); tool_calls_free(&calls);

    const char *bad_int =
        "<tool_call>\n<function=run>\n<parameter=command>\n</parameter>\n<parameter=timeout_sec>\nabout 60\n</parameter>\n</function>\n</tool_call>";
    content = reasoning = NULL;
    TEST_ASSERT(parse_generated_message_with_orders(bad_int, &orders, false, &content, &reasoning, &calls));
    TEST_ASSERT(calls.len == 1 && !strcmp(calls.v[0].arguments, "{\"command\": \"\", \"timeout_sec\": \"about 60\"}"));
    free(content); free(reasoning); tool_calls_free(&calls);

    tool_schema_orders_free(&orders);
    ds4_chat_set_qwen4(false);
}

void test_qwen4_parse_parallel_tool_calls_and_isolation(void) {
    ds4_chat_set_qwen4(true);
    tool_schema_orders orders = q4_make_test_orders();

    const char *par =
        "先查两个文件。\n\n"
        "<tool_call>\n<function=list_dir>\n<parameter=path>\nsrc\n</parameter>\n</function>\n</tool_call>\n"
        "<tool_call>\n<function=run>\n<parameter=command>\nwc -l a.c\n</parameter>\n<parameter=timeout_sec>\n30\n</parameter>\n</function>\n</tool_call>";
    char *content = NULL, *reasoning = NULL;
    tool_calls calls = {0};
    TEST_ASSERT(!qwen4_has_unclosed_tool_call(par, false));
    TEST_ASSERT(parse_generated_message_with_orders(par, &orders, false, &content, &reasoning, &calls));
    TEST_ASSERT(content && !strcmp(content, "先查两个文件。"));
    TEST_ASSERT(calls.len == 2);
    if (calls.len == 2) {
        TEST_ASSERT(!strcmp(calls.v[0].name, "list_dir") && !strcmp(calls.v[0].arguments, "{\"path\": \"src\"}"));
        TEST_ASSERT(!strcmp(calls.v[1].name, "run") && !strcmp(calls.v[1].arguments, "{\"command\": \"wc -l a.c\", \"timeout_sec\": 30}"));
        const char *blk_end = NULL;
        const char *blk = qwen4_find_next_tool_block(par, &blk_end);
        TEST_ASSERT(blk && blk_end && calls.raw_dsml && (size_t)(blk_end - blk) == strlen(calls.raw_dsml) &&
                    !memcmp(blk, calls.raw_dsml, strlen(calls.raw_dsml)));
    }
    free(content); free(reasoning); tool_calls_free(&calls);

    /* 第二块被截断未闭合 -> qwen4_has_unclosed_tool_call 为 true, 解析失败 */
    const char *trunc =
        "<tool_call>\n<function=list_dir>\n</function>\n</tool_call>\n"
        "<tool_call>\n<function=run>\n<parameter=command>\nls";
    TEST_ASSERT(qwen4_has_unclosed_tool_call(trunc, false));
    content = reasoning = NULL;
    TEST_ASSERT(!parse_generated_message_with_orders(trunc, &orders, false, &content, &reasoning, &calls));
    free(content); free(reasoning); tool_calls_free(&calls);

    /* 思考段内的 <tool_call> 不可执行 */
    const char *in_think = "I could emit <tool_call>\n<function=list_dir>\n</function>\n</tool_call> later.</think>直接回答。";
    content = reasoning = NULL;
    TEST_ASSERT(parse_generated_message_with_orders(in_think, &orders, true, &content, &reasoning, &calls));
    TEST_ASSERT(calls.len == 0 && content && !strcmp(content, "直接回答。"));
    free(content); free(reasoning); tool_calls_free(&calls);

    /* 协议隔离: Qwen4 模式下不把 DeepSeek DSML 当工具调用 */
    const char *dsml_txt = "ok\n\n" DS4_TOOL_CALLS_START_SPACED "\n" DS4_INVOKE_START_SPACED " name=\"run\">\n" DS4_INVOKE_END_SPACED "\n" DS4_TOOL_CALLS_END_SPACED;
    content = reasoning = NULL;
    TEST_ASSERT(parse_generated_message_with_orders(dsml_txt, &orders, false, &content, &reasoning, &calls));
    TEST_ASSERT(calls.len == 0);
    free(content); free(reasoning); tool_calls_free(&calls);

    /* 协议隔离: DeepSeek 模式下不把 Qwen4 <tool_call> 当工具调用 */
    ds4_chat_set_qwen4(false);
    content = reasoning = NULL;
    TEST_ASSERT(parse_generated_message_with_orders(par, &orders, false, &content, &reasoning, &calls));
    TEST_ASSERT(calls.len == 0);
    free(content); free(reasoning); tool_calls_free(&calls);

    tool_schema_orders_free(&orders);
}

static char *q4_calls_args_compact(const tool_calls *calls) {
    ds4_buf b = {0};
    for (int i = 0; i < calls->len; i++) {
        char *m = json_minify_raw_value(calls->v[i].arguments ? calls->v[i].arguments : "{}");
        ds4_buf_puts(&b, m ? m : "");
        free(m);
    }
    ds4_buf_putc(&b, 0);
    return b.ptr;
}

static char *q4_concat2(const char *a, const char *b) {
    ds4_buf o = {0}; ds4_buf_puts(&o, a); ds4_buf_puts(&o, b); ds4_buf_putc(&o, 0); return o.ptr;
}

static void q4_run_stream_case(const char *name, const char *raw, int want_mode, int want_n, const char *want_args) {
    /* want_mode: 0=calls, 1=error, 2=text fallback */
    for (int api = 0; api < 2; api++) {
        int a[2], b[2];
        TEST_ASSERT(q4_pair_big(a) == 0 && q4_pair_big(b) == 0);
        request r; request_init(&r, REQ_CHAT, 128);
        r.api = api == 0 ? API_OPENAI : API_ANTHROPIC;
        r.stream = true; r.think_mode = DS4_THINK_NONE; r.has_tools = true;
        r.tool_orders = q4_make_test_orders();
        const size_t n = strlen(raw);
        char *buf = malloc(n + 1);
        bool ok = true;
        openai_stream ost = {0}; anthropic_stream ast = {0};
        if (api == 0) openai_stream_start(&r, &ost);
        else TEST_ASSERT(anthropic_sse_start_live(a[0], &r, "msg_q4", 7, &ast));
        for (size_t k = 1; k <= n && ok; k++) {
            memcpy(buf, raw, k); buf[k] = 0;
            ok = api == 0
                ? openai_sse_stream_update(a[0], NULL, &r, "c_q4", &ost, buf, k, false)
                : anthropic_sse_stream_update(a[0], NULL, &r, "msg_q4", &ast, buf, k, false);
        }
        free(buf);
        TEST_ASSERT(ok);
        shutdown(a[0], SHUT_WR);
        char *live = read_socket_text(a[1]);

        tool_calls calls = {0}; char *content = NULL, *reasoning = NULL;
        const char *fin = "stop"; char err[64] = ""; bool recovered = false;
        parse_generated_message_for_response_orders(raw, &r.tool_orders, true, true, false,
                                                    &fin, err, sizeof err, &content, &reasoning, &calls, &recovered);
        if (calls.len) fin = "tool_calls";
        const char *rec = recovered ? content : NULL;
        if (api == 0) {
            apply_openai_stream_tool_ids(&calls, &ost);
            assign_tool_call_ids(NULL, &calls, API_OPENAI);
            TEST_ASSERT(openai_sse_finish_live(b[0], NULL, &r, "c_q4", &ost, raw, n, rec, &calls, fin, 10, 5));
        } else {
            apply_anthropic_stream_tool_ids(&calls, &ast);
            assign_tool_call_ids(NULL, &calls, API_ANTHROPIC);
            TEST_ASSERT(anthropic_sse_finish_live(b[0], NULL, &r, "msg_q4", &ast, raw, n, rec, &calls, fin, 5));
        }
        shutdown(b[0], SHUT_WR);
        char *tail = read_socket_text(b[1]);
        char *all = q4_concat2(live, tail);
        const bool is_err = strstr(tail, "event: error") != NULL;
        const char *args_key = api == 0 ? "arguments" : "partial_json";
        const char *text_key = api == 0 ? "content" : "text";
        const char *done_tok = api == 0 ? "\"finish_reason\":\"tool_calls\"" : "\"stop_reason\":\"tool_use\"";
        if (want_mode == 0) {
            char *got = sse_join_field(all, args_key), *fin_args = q4_calls_args_compact(&calls);
            if (calls.len != want_n || strcmp(got, fin_args) || strcmp(got, want_args) || is_err)
                fprintf(stderr, "q4_stream %s api=%d: n=%d got=%s fin=%s want=%s err=%d\n", name, api, calls.len, got, fin_args, want_args, is_err);
            TEST_ASSERT(calls.len == want_n);
            TEST_ASSERT(!strcmp(got, fin_args));
            TEST_ASSERT(!strcmp(got, want_args));
            TEST_ASSERT(!is_err);
            TEST_ASSERT(strstr(all, done_tok) != NULL);
            TEST_ASSERT(strstr(all, "<tool_call>") == NULL);
            TEST_ASSERT(strstr(all, "<function=") == NULL);
            TEST_ASSERT(strstr(all, "<parameter=") == NULL);
            free(got); free(fin_args);
        } else if (want_mode == 1) {
            TEST_ASSERT(calls.len == 0 && is_err && strstr(tail, done_tok) == NULL);
        } else {
            char *txt = sse_join_field(all, text_key);
            TEST_ASSERT(calls.len == 0 && !is_err && strstr(txt, "<tool_call>") != NULL);
            free(txt);
        }
        free(all); free(live); free(tail); free(content); free(reasoning);
        tool_calls_free(&calls);
        if (api == 0) openai_stream_free(&ost); else anthropic_stream_free(&ast);
        request_free(&r);
        close(a[0]); close(a[1]); close(b[0]); close(b[1]);
    }
}

void test_qwen4_stream_openai_anthropic_responses_byte_by_byte(void) {
    ds4_chat_set_qwen4(true);
    q4_run_stream_case("m1 pelican 0-arg",
        "我先看一下项目里的现有文件，再动手写。\n\n<tool_call>\n<function=list_dir>\n</function>\n</tool_call>",
        0, 1, "{}");
    q4_run_stream_case("typed html + int + bool + utf8",
        "写好了。\n\n<tool_call>\n<function=write_file>\n"
        "<parameter=path>\npelican.html\n</parameter>\n"
        "<parameter=content>\n<!DOCTYPE html>\n<p>鹈鹕 &amp; 车</p>\n\n</parameter>\n"
        "<parameter=replace_all>\ntrue\n</parameter>\n"
        "</function>\n</tool_call>",
        0, 1, "{\"path\":\"pelican.html\",\"content\":\"<!DOCTYPE html>\\n<p>鹈鹕 &amp; 车</p>\\n\",\"replace_all\":true}");
    q4_run_stream_case("parallel 2 blocks",
        "<tool_call>\n<function=list_dir>\n</function>\n</tool_call>\n"
        "<tool_call>\n<function=run>\n<parameter=command>\nls -la\n</parameter>\n<parameter=timeout_sec>\n60\n</parameter>\n</function>\n</tool_call>",
        0, 2, "{}{\"command\":\"ls -la\",\"timeout_sec\":60}");
    q4_run_stream_case("unclosed param error",
        "<tool_call>\n<function=run>\n<parameter=command>\nls\n</function>\n</tool_call>",
        1, 0, NULL);
    q4_run_stream_case("empty block fallback",
        "Hmm.\n\n<tool_call>\n</tool_call>",
        2, 0, NULL);

    /* Responses SSE 也要在 <tool_call> 处收住正文、收尾发 function_call item */
    int sv[2]; TEST_ASSERT(q4_pair_big(sv) == 0);
    request r; request_init(&r, REQ_CHAT, 128);
    r.api = API_RESPONSES; r.stream = true; r.think_mode = DS4_THINK_NONE; r.has_tools = true;
    r.tool_orders = q4_make_test_orders();
    responses_stream rst; responses_stream_init(&r, &rst); rst.active = true;
    const char *raw = "看一下。\n\n<tool_call>\n<function=list_dir>\n</function>\n</tool_call>";
    const size_t n = strlen(raw); char *buf = malloc(n + 1);
    for (size_t k = 1; k <= n; k++) {
        memcpy(buf, raw, k); buf[k] = 0;
        TEST_ASSERT(responses_sse_stream_update(sv[0], &r, &rst, buf, k, false));
    }
    free(buf);
    tool_calls calls = {0}; char *content = NULL, *reasoning = NULL;
    TEST_ASSERT(parse_generated_message_with_orders(raw, &r.tool_orders, false, &content, &reasoning, &calls));
    assign_tool_call_ids(NULL, &calls, API_RESPONSES);
    TEST_ASSERT(responses_sse_finish_live(sv[0], &r, &rst, raw, n, NULL, &calls, "tool_calls", 10, 4, 1700000000));
    shutdown(sv[0], SHUT_WR);
    char *rout = read_socket_text(sv[1]);
    TEST_ASSERT(strstr(rout, "\"type\":\"response.output_text.done\"") != NULL);
    TEST_ASSERT(strstr(rout, "\"text\":\"看一下。\"") != NULL);
    TEST_ASSERT(strstr(rout, "\"type\":\"function_call\"") != NULL);
    TEST_ASSERT(strstr(rout, "\"name\":\"list_dir\"") != NULL);
    TEST_ASSERT(strstr(rout, "<tool_call>") == NULL);
    free(rout); free(content); free(reasoning); tool_calls_free(&calls);
    responses_stream_free(&rst); request_free(&r); close(sv[0]); close(sv[1]);
    ds4_chat_set_qwen4(false);
}

static int q4_syntax_greedy_after(const char *text, bool thinking_inside) {
    v41_gen g; memset(&g, 0, sizeof g);
    static job j;
    j.req.kind = REQ_CHAT; j.req.has_tools = true;
    g.j = &j;
    dsml_decode_tracker_init(&g.dsml_tracker);
    g.thinking.inside = thinking_inside;
    ds4_buf_puts(&g.text, text);
    dsml_decode_tracker_update(&g.dsml_tracker, g.text.ptr, g.text.len);
    const int r = v41_syntax_greedy(&g, NULL, 0);
    ds4_buf_free(&g.text);
    return r;
}

void test_qwen4_syntax_greedy_tracker(void) {
    ds4_chat_set_qwen4(true);
    TEST_ASSERT(q4_syntax_greedy_after("我先看一下。", false) == 0);
    TEST_ASSERT(q4_syntax_greedy_after("先看。\n\n<tool_call>\n<function=write_file>\n", false) == 1);
    TEST_ASSERT(q4_syntax_greedy_after("<tool_call>\n<function=write_file>\n", true) == 0);
    TEST_ASSERT(q4_syntax_greedy_after("<tool_call>\n<function=write_file>\n<parameter=content>\n<div>鹈鹕", false) == 0);
    TEST_ASSERT(q4_syntax_greedy_after("<tool_call>\n<function=write_file>\n<parameter=content>\n<div>鹈鹕</par", false) == 1);
    TEST_ASSERT(q4_syntax_greedy_after("<tool_call>\n<function=write_file>\n<parameter=content>\n<div>鹈鹕</parameter>\n", false) == 1);
    TEST_ASSERT(q4_syntax_greedy_after("<tool_call>\n<function=list_dir>\n</function>\n</tool_call>", false) == 1);
    TEST_ASSERT(q4_syntax_greedy_after(
        "<tool_call>\n<function=list_dir>\n</function>\n</tool_call>\n"
        "<tool_call>\n<function=run>\n<parameter=command>\nls", false) == 0);
    ds4_chat_set_qwen4(false);
}

static bool nearf(float a, float b) { return a - b < 1e-5f && b - a < 1e-5f; }

void test_model_family_sampling_defaults(void) {
    request r; char err[128] = {0};
    /* 1. DeepSeek 家族保持原默认值(思考/非思考均不变) */
    ds4_chat_set_qwen4(false);
    TEST_ASSERT(parse_chat_request(NULL, NULL, "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}", 256, 32768, &r, err, sizeof err));
    TEST_ASSERT(ds4_think_mode_enabled(r.think_mode) && nearf(r.temperature, 1.0f) && nearf(r.top_p, 1.0f) && r.top_k == 0 && nearf(r.min_p, 0.02f) && nearf(r.presence_penalty, 0.0f));
    request_free(&r);
    TEST_ASSERT(parse_chat_request(NULL, NULL, "{\"think\":false,\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}", 256, 32768, &r, err, sizeof err));
    TEST_ASSERT(r.think_mode == DS4_THINK_NONE && nearf(r.temperature, 1.0f) && nearf(r.top_p, 1.0f) && r.top_k == 0 && nearf(r.min_p, 0.02f));
    request_free(&r);

    /* 2. Qwen4 家族: 思考默认(temp=1.0, top_p=0.95, top_k=20, min_p=0, presence=0 保留 MTP 投机) */
    ds4_chat_set_qwen4(true);
    TEST_ASSERT(parse_chat_request(NULL, NULL, "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}", 256, 32768, &r, err, sizeof err));
    TEST_ASSERT(r.think_mode == DS4_THINK_HIGH && nearf(r.temperature, 1.0f) && nearf(r.top_p, 0.95f) && r.top_k == 20 && nearf(r.min_p, 0.0f) && nearf(r.presence_penalty, 0.0f));
    request_free(&r);
    TEST_ASSERT(parse_chat_request(NULL, NULL, "{\"reasoning_effort\":\"low\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}", 256, 32768, &r, err, sizeof err));
    TEST_ASSERT(r.think_mode == DS4_THINK_LOW && nearf(r.temperature, 1.0f) && nearf(r.top_p, 0.95f) && r.top_k == 20 && nearf(r.min_p, 0.0f) && nearf(r.presence_penalty, 0.0f));
    request_free(&r);

    /* 3. Qwen4 非思考默认(temp=0.7, top_p=0.80, top_k=20, min_p=0, presence=0) */
    TEST_ASSERT(parse_chat_request(NULL, NULL, "{\"think\":false,\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}", 256, 32768, &r, err, sizeof err));
    TEST_ASSERT(r.think_mode == DS4_THINK_NONE && nearf(r.temperature, 0.7f) && nearf(r.top_p, 0.80f) && r.top_k == 20 && nearf(r.min_p, 0.0f) && nearf(r.presence_penalty, 0.0f));
    request_free(&r);
    TEST_ASSERT(parse_chat_request(NULL, NULL, "{\"model\":\"deepseek-chat\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}", 256, 32768, &r, err, sizeof err));
    TEST_ASSERT(r.think_mode == DS4_THINK_NONE && nearf(r.temperature, 0.7f) && nearf(r.top_p, 0.80f) && r.top_k == 20 && nearf(r.min_p, 0.0f));
    request_free(&r);

    /* 4. 显式传入的采样参数(含 0 值贪心/关 top_k)必须原样保留, 不被默认覆盖 */
    TEST_ASSERT(parse_chat_request(NULL, NULL,
        "{\"think\":false,\"temperature\":0,\"top_p\":0.9,\"top_k\":0,\"min_p\":0.01,\"presence_penalty\":1.5,\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}",
        256, 32768, &r, err, sizeof err));
    TEST_ASSERT(nearf(r.temperature, 0.0f) && nearf(r.top_p, 0.9f) && r.top_k == 0 && nearf(r.min_p, 0.01f) && nearf(r.presence_penalty, 1.5f));
    request_free(&r);

    /* 5. Anthropic / Responses / Completions(含 raw <think>) 四套协议同源 */
    TEST_ASSERT(parse_anthropic_request(NULL, NULL, "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}", 256, 32768, &r, err, sizeof err));
    TEST_ASSERT(ds4_think_mode_enabled(r.think_mode) && nearf(r.temperature, 1.0f) && nearf(r.top_p, 0.95f) && r.top_k == 20 && nearf(r.min_p, 0.0f));
    request_free(&r);
    TEST_ASSERT(parse_anthropic_request(NULL, NULL, "{\"thinking\":{\"type\":\"disabled\"},\"temperature\":0,\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}", 256, 32768, &r, err, sizeof err));
    TEST_ASSERT(r.think_mode == DS4_THINK_NONE && nearf(r.temperature, 0.0f) && nearf(r.top_p, 0.80f) && r.top_k == 20 && nearf(r.min_p, 0.0f));
    request_free(&r);
    TEST_ASSERT(parse_responses_request(NULL, NULL, "{\"input\":\"hi\"}", 256, 32768, &r, err, sizeof err));
    TEST_ASSERT(ds4_think_mode_enabled(r.think_mode) && nearf(r.temperature, 1.0f) && nearf(r.top_p, 0.95f) && r.top_k == 20 && nearf(r.min_p, 0.0f));
    request_free(&r);
    TEST_ASSERT(parse_responses_request(NULL, NULL, "{\"reasoning\":{\"effort\":\"none\"},\"input\":\"hi\"}", 256, 32768, &r, err, sizeof err));
    TEST_ASSERT(r.think_mode == DS4_THINK_NONE && nearf(r.temperature, 0.7f) && nearf(r.top_p, 0.80f) && r.top_k == 20 && nearf(r.min_p, 0.0f));
    request_free(&r);
    TEST_ASSERT(parse_completion_request(NULL, "{\"think\":false,\"prompt\":\"hi\"}", 256, 32768, &r, err, sizeof err));
    TEST_ASSERT(r.think_mode == DS4_THINK_NONE && nearf(r.temperature, 0.7f) && nearf(r.top_p, 0.80f) && r.top_k == 20 && nearf(r.min_p, 0.0f));
    request_free(&r);
    TEST_ASSERT(parse_completion_request(NULL, "{\"model\":\"deepseek-chat\",\"raw\":true,\"prompt\":\"<|im_start|>assistant\\n<think>\"}", 256, 32768, &r, err, sizeof err));
    TEST_ASSERT(ds4_think_mode_enabled(r.think_mode) && nearf(r.temperature, 1.0f) && nearf(r.top_p, 0.95f) && r.top_k == 20 && nearf(r.min_p, 0.0f));
    request_free(&r);

    /* 6. /v1/models 暴露 Qwen4 官方采样、262K+131K 输出长度及长视频预处理默认, DeepSeek 保持不变 */
    buf mb = {0};
    append_model_json_values(&mb, "qwen4-35b-a3b", "Qwen4-35B-A3B", 1048576, SERVER_NO_OUTPUT_CAP);
    TEST_ASSERT(strstr(mb.ptr, "\"max_completion_tokens\":393216") != NULL);
    TEST_ASSERT(strstr(mb.ptr, "\"thinking\":{\"temperature\":1,\"top_p\":0.95,\"top_k\":20,\"min_p\":0,\"presence_penalty\":0,\"repetition_penalty\":1}") != NULL);
    TEST_ASSERT(strstr(mb.ptr, "\"non_thinking\":{\"temperature\":0.7,\"top_p\":0.8,\"top_k\":20,\"min_p\":0,\"presence_penalty\":0,\"repetition_penalty\":1}") != NULL);
    TEST_ASSERT(strstr(mb.ptr, "\"default_output_limits\":{\"reasoning_max_tokens\":262144,\"final_max_tokens\":131072,\"max_tokens\":393216}") != NULL);
    TEST_ASSERT(strstr(mb.ptr, "\"default_video_preprocessor\":{\"longest_edge\":469762048,\"shortest_edge\":4096,\"fps\":2,\"do_sample_frames\":true,\"num_frames\":-1}") != NULL);
    ds4_buf_free(&mb);
    append_model_json_values(&mb, "deepseek-v4-flash", "DeepSeek V4 Flash", 32768, SERVER_NO_OUTPUT_CAP);
    TEST_ASSERT(strstr(mb.ptr, "\"thinking\":{\"temperature\":1,\"top_p\":1,\"top_k\":0,\"min_p\":0.02,\"presence_penalty\":0}") != NULL);
    TEST_ASSERT(strstr(mb.ptr, "default_output_limits") == NULL);
    TEST_ASSERT(strstr(mb.ptr, "default_video_preprocessor") == NULL);
    ds4_buf_free(&mb);

    /* 7. Qwen4 reasoning_effort=xhigh 映射为 DS4_THINK_MAX, 思考/正文双预算为 262,144 + 131,072 (工具轮不硬截 8K) */
    TEST_ASSERT(parse_chat_request(NULL, NULL,
        "{\"reasoning_effort\":\"xhigh\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}",
        SERVER_NO_OUTPUT_CAP, 1048576, &r, err, sizeof err));
    TEST_ASSERT(r.think_mode == DS4_THINK_MAX);
    request_free(&r);
    job qj = {0};
    qj.req.kind = REQ_CHAT;
    qj.req.has_tools = true;
    v41_gen qg = {0};
    qg.j = &qj;
    qg.think_loop_on = true;
    qg.max_tokens = DS4_QWEN4_DEFAULT_MAX_TOKENS;
    v41_think_budget_init(&qg);
    TEST_ASSERT(qg.think_hard_cap == DS4_QWEN4_REASONING_MAX_TOKENS);
    TEST_ASSERT(qg.final_max_tokens == DS4_QWEN4_FINAL_MAX_TOKENS);
    ds4_chat_set_qwen4(false);
}
