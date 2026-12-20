/* server_tests_think_loop.c — 思考段死环检测器(server_think_loop.c)的边界: 门槛正好卡在 max(3P, 256) 或 max(8P, 64), 周期超上限不抓, 不重复的不抓;
 * 强制钩子在副本上推草稿、不动真状态, 草稿里已经出现 </think>/EOS 就不再管。周期 43 照饿了么那条(fable5 10-16 夜)。 */
#include "server_tests_internal.h"

/* 不重复的序列: 第 i 个 token = 1000 + i, 任何周期都对不上 */
static void push_fresh(think_loop *d, int n, int base) { for (int i = 0; i < n; i++) think_loop_push(d, base + i); }

/* 周期 p 的环推 total 个 token, 返回第一次命中时已推了几个(没命中 = -1) */
static int first_hit(think_loop *d, int p, int total) {
    for (int i = 0; i < total; i++) {
        think_loop_push(d, 50000 + i % p);
        if (think_loop_hit(d, NULL, NULL)) return i + 1;
    }
    return -1;
}

void test_think_loop_detector(void) {
    think_loop d;
    memset(&d, 0, sizeof d); push_fresh(&d, 5000, 1000);
    TEST_ASSERT(!think_loop_hit(&d, NULL, NULL));

    /* 周期 43: 段长 = 已推的环 token 数, 第 256 个时 run = 213 ≥ 86 且段长 256 ⇒ 正好此刻命中, 前一个不命中 */
    memset(&d, 0, sizeof d); push_fresh(&d, 1000, 1000);
    int p = 0, span = 0;
    TEST_ASSERT(first_hit(&d, 43, 2000) == 256);
    TEST_ASSERT(think_loop_hit(&d, &p, &span) && p == 43 && span == 256);

    /* 周期 1(同一个 token 一直刷, 10-11 那条 "." 2320 位): 第二条判据(8 圈且 ≥64)在第 64 个就抓 */
    memset(&d, 0, sizeof d); push_fresh(&d, 10, 1000);
    TEST_ASSERT(first_hit(&d, 1, 300) == 64);

    /* 周期 20(10-18 16:57 "身体覆盖座垫…" 一圈 20 token): 8 圈 = 160 个, 不再等 256 */
    memset(&d, 0, sizeof d); push_fresh(&d, 10, 1000);
    TEST_ASSERT(first_hit(&d, 20, 400) == 160);
    TEST_ASSERT(think_loop_hit(&d, &p, &span) && p == 20 && span == 160);

    /* 周期 22 转 7 圈(154 个)不抓 —— 历史合法段最多 5.8 圈(P=22, 段长 128); 第 176 个(8 圈)才抓 */
    memset(&d, 0, sizeof d); push_fresh(&d, 10, 1000);
    TEST_ASSERT(first_hit(&d, 22, 154) == -1);
    TEST_ASSERT(first_hit(&d, 22, 400) == 176 - 154);

    /* 周期 8 刷 63 个(历史合法段 7.9 圈那条)不抓: 第二条判据有 64 的地板 */
    memset(&d, 0, sizeof d); push_fresh(&d, 10, 1000);
    TEST_ASSERT(first_hit(&d, 8, 63) == -1);

    /* 周期 200: 3P = 600 > 256, 要满三圈才算 */
    memset(&d, 0, sizeof d); push_fresh(&d, 10, 1000);
    TEST_ASSERT(first_hit(&d, 200, 2000) == 600);

    /* 周期 300 超过上限: 刷多少圈都不抓 */
    memset(&d, 0, sizeof d); push_fresh(&d, 10, 1000);
    TEST_ASSERT(first_hit(&d, 300, 3000) == -1);

    /* 重复被打断就清零: 周期 43 刷 200 个, 插一个新 token, 再刷 200 个 —— 两段都不到 256 */
    memset(&d, 0, sizeof d); push_fresh(&d, 10, 1000);
    TEST_ASSERT(first_hit(&d, 43, 200) == -1);
    think_loop_push(&d, 7);
    TEST_ASSERT(first_hit(&d, 43, 200) == -1);
}

void test_think_loop_force_hook(void) {
    v41_gen g;
    memset(&g, 0, sizeof g);
    g.think_loop_on = true; g.thinking.inside = true; g.think_end = 128822; g.eos = 1;
    for (int i = 0; i < 250; i++) think_loop_push(&g.loop, 50000 + i % 43);   /* 环里已真吐 250 个, 差 6 个到门槛 */
    TEST_ASSERT(v41_think_loop_force(&g, NULL, 0) == -1);
    int32_t ahead[8];
    for (int i = 0; i < 8; i++) ahead[i] = 50000 + (250 + i) % 43;
    TEST_ASSERT(v41_think_loop_force(&g, ahead, 5) == -1);          /* 255 个: 还差一个 */
    TEST_ASSERT(v41_think_loop_force(&g, ahead, 6) == 128822);      /* 256 个: 强制 </think> */
    TEST_ASSERT(g.loop_period == 43 && g.loop_span == 256);
    TEST_ASSERT(g.loop.n == 250);                                   /* 草稿只在副本上推, 真状态不动 */
    ahead[2] = 128822;
    TEST_ASSERT(v41_think_loop_force(&g, ahead, 6) == -1);          /* 草稿里已经收口了 */
    g.thinking.inside = true; g.think_loop_on = false;
    TEST_ASSERT(v41_think_loop_force(&g, ahead, 8) == -1);          /* 非思考请求的思考段不开检测 */

    /* 正文(2026-10-18): 同一门槛, 命中强制 EOS 而不是 </think>; 不看 think_loop_on */
    g.thinking.inside = false; g.loop_period = 0;
    TEST_ASSERT(v41_think_loop_force(&g, NULL, 0) == -1);           /* 250 个还差 6 个 */
    ahead[2] = 50000 + (250 + 2) % 43;
    TEST_ASSERT(v41_think_loop_force(&g, ahead, 6) == 1);           /* 第 256 个: 强制 EOS */
    TEST_ASSERT(g.loop_period == 43 && g.loop_span == 256);
    ahead[4] = 1;
    TEST_ASSERT(v41_think_loop_force(&g, ahead, 6) == -1);          /* 草稿里已经 EOS */
}

static void feed_think_piece(v41_gen *g, int tok, const char *s) {
    const size_t n = strlen(s);
    ds4_buf_append(&g->text, s, n);
    v41_think_budget_observe(g, tok, s, n);
}

void test_think_budget_guard(void) {
    job j;
    v41_gen g;

    /* 1. 工具轮(模拟 M1 28073 额度): 工具轮软界 6144 / 硬界 8192, 留足 write_file 空间 */
    memset(&j, 0, sizeof j); memset(&g, 0, sizeof g);
    j.req.kind = REQ_CHAT; j.req.has_tools = true;
    g.j = &j; g.think_loop_on = true; g.thinking.inside = true; g.think_end = 248069; g.eos = 248046; g.max_tokens = 28073;
    v41_think_budget_init(&g);
    TEST_ASSERT(g.think_soft_cap == 6144 && g.think_hard_cap == 8192);

    /* 2. 窄额度工具轮(长会话剩余 12000): 至少保一半(6000)给工具调用 */
    g.max_tokens = 12000;
    v41_think_budget_init(&g);
    TEST_ASSERT(g.think_hard_cap == 6000 && g.think_soft_cap == 5488);

    /* 3. 纯问答/数学轮(无工具, 65536): 只留 4096 作答余量, 不提前截断深度推理 */
    j.req.has_tools = false; g.max_tokens = 65536;
    v41_think_budget_init(&g);
    TEST_ASSERT(g.think_hard_cap == 61440 && g.think_soft_cap == 60928);

    /* 4. 极短请求(max_tokens=512): 关闭思考预算干预 */
    j.req.has_tools = true; g.max_tokens = 512;
    v41_think_budget_init(&g);
    TEST_ASSERT(g.think_hard_cap == 0 && g.think_soft_cap == 0);

    /* 5. 软窗口围栏保护: 跨 token 切分的 ```html 打开围栏后, 围栏内 \n\n 不误截; 围栏闭合即软收口 */
    g.max_tokens = 28073;
    v41_think_budget_init(&g);
    feed_think_piece(&g, 10, "plan\n``");
    feed_think_piece(&g, 11, "`html\n<div>\n\n");
    TEST_ASSERT(g.think_in_fence);
    g.think_tokens = 6200;
    TEST_ASSERT(v41_think_loop_force(&g, NULL, 0) == -1);
    feed_think_piece(&g, 12, "```\n");
    TEST_ASSERT(!g.think_in_fence);
    TEST_ASSERT(v41_think_loop_force(&g, NULL, 0) == 248069);
    TEST_ASSERT(g.think_budget_reason == 1);
    v41_think_on_close(&g);
    TEST_ASSERT(g.think_budget_reason == 0 && !g.think_in_fence);
    ds4_buf_free(&g.text);

    /* 6. 硬上限: 即便仍在未闭合代码块内, 到硬界(含 MTP ahead 步数)无条件强制 </think>; 若草稿已含 </think> 则不干预 */
    memset(&g, 0, sizeof g);
    g.j = &j; g.think_loop_on = true; g.thinking.inside = true; g.think_end = 248069; g.eos = 248046; g.max_tokens = 28073;
    v41_think_budget_init(&g);
    feed_think_piece(&g, 20, "```html\n<svg>");
    TEST_ASSERT(g.think_in_fence);
    g.think_tokens = 8190;
    int32_t ahead[4] = { 100, 101, 102, 103 };
    TEST_ASSERT(v41_think_loop_force(&g, ahead, 1) == -1);           /* 8191 < 8192 */
    TEST_ASSERT(v41_think_loop_force(&g, ahead, 2) == 248069);       /* 8192 == hard_cap */
    TEST_ASSERT(g.think_budget_reason == 2);
    ahead[0] = 248069;
    TEST_ASSERT(v41_think_loop_force(&g, ahead, 2) == -1);           /* 草稿已自行收口 */
    g.thinking.inside = false;
    TEST_ASSERT(v41_think_loop_force(&g, NULL, 0) == -1);            /* 收口后不再触发 */
    ds4_buf_free(&g.text);
}
