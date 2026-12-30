/* server_think_loop.c — 逐 token 死环检测: 思考段触发就强制吐 </think>(2026-10-17, 用户定), 正文触发就强制 EOS(2026-10-18)。
 *
 * 判据: 一段(思考段 / 正文各自从零起算)里出现周期 P ≤ THINK_LOOP_MAXP 的逐 token 复读, 段长(含第一圈) ≥ max(3P, THINK_LOOP_MIN_RUN),
 * 或 ≥ max(THINK_LOOP_MIN_CYC·P, THINK_LOOP_MIN_RUN_SMALL)(短周期的环转够 8 圈就停, 不用等 256 个 token; 依据见 server_internal.h 那条枚举的注释)。
 * 为什么只抓"逐 token 精确周期": 饿了么那条(fable5 10-16 夜)进环后 46,571 位逐 id 周期 43, 模型给第一候选的概率中位 1.000,
 * 全精度底座在同一位置也是 1.000 —— 再想下去一个新 token 都不会有, 截断不丢任何信息; 换 seed 续写、开 DRY 都出不来(10-17 实测)。
 * 措辞会变的环(鹈鹕/r331)故意不抓: 它跟正常的反复推敲在 token 上分不开, 抓了就会误伤。
 * 门槛的依据: spark 全部 2323 个历史请求离线扫(bugmd_ids_tools.py cyclescan 256)触发 6 个, 逐个看原文全是真死环, 误报 0;
 * 不触发的请求里最长的精确复读只有 20~50 token。
 * 改了会怎样: MIN_RUN 调低 = 表格/分隔线这种合法重复开始误触发, 正常思考被腰斩; MAXP 调低 = 周期长的环(整段几百 token 一圈)抓不到。
 *
 * 状态 = 最近 MAXP 个思考 token 的环形缓冲 + 每个周期 P 的"逐 token 与 P 位前相同"连续计数; 每个 token O(MAXP), 约 2 KB, 可按值拷贝
 * (引擎问"再接上这几个草稿 token 之后呢"时在副本上往前推, 不动真状态)。 */
#include "server_internal.h"

void think_loop_push(think_loop *d, int32_t tok) {
    const uint32_t lim = d->n < THINK_LOOP_MAXP ? d->n : THINK_LOOP_MAXP;
    for (uint32_t p = 1; p <= lim; p++) {
        const int32_t prev = d->ring[(d->n - p) % THINK_LOOP_MAXP];
        d->run[p] = prev == tok ? d->run[p] + 1u : 0u;
    }
    d->ring[d->n % THINK_LOOP_MAXP] = tok;
    d->n++;
}

bool think_loop_hit(const think_loop *d, int *period, int *span) {
    const uint32_t lim = d->n < THINK_LOOP_MAXP ? d->n : THINK_LOOP_MAXP;
    for (uint32_t p = 1; p <= lim; p++) {
        const uint32_t r = d->run[p];   /* 连续 r 位与 p 位前相同 ⇒ 这一段长 r + p, 其中完整重复了 r / p 圈 */
        const uint32_t len = r + p;
        if ((r >= 2u * p && len >= THINK_LOOP_MIN_RUN) ||
            (len >= THINK_LOOP_MIN_CYC * p && len >= THINK_LOOP_MIN_RUN_SMALL)) {
            if (period) *period = (int)p;
            if (span) *span = (int)(r + p);
            return true;
        }
    }
    return false;
}

enum {
    THINK_BUDGET_MIN_MAX = 1024, /* 冒烟/单测等极短 max_tokens 不做思考预算干预 */
    THINK_RESERVE_TOOLS  = 8192, /* 工具轮(写完整 HTML/源码文件)至少预留 8K 输出额度, 防写半截截断成 unterminated tool call */
    THINK_RESERVE_PLAIN  = 4096, /* 纯问答/数学轮至少预留 4K 正文回答额度 */
    THINK_TOOL_SOFT_CAP  = 6144, /* 工具轮单步思考软界: 超过后见自然段落/代码块结束边界即收口 */
    THINK_TOOL_HARD_CAP  = 8192, /* 工具轮单步思考硬界: 防在思考里反复重写整份草稿耗尽整轮额度 */
    THINK_SOFT_WINDOW    = 512,  /* 通用软收口窗口: 距硬界最后 512 token 内遇自然边界提前收口 */
};

void v41_think_budget_init(v41_gen *g) {
    g->think_tokens = 0;
    g->think_soft_cap = 0;
    g->think_hard_cap = 0;
    g->think_budget_reason = 0;
    g->final_tokens = 0;
    g->final_max_tokens = 0;
    g->think_in_fence = false;
    g->think_line_start = true;
    g->think_fence_ticks = 0;
    if (ds4_chat_is_qwen4()) {
        /* Qwen4 官方 Adequate Output Length (1M ctx):
         * Reasoning Content 上限 262,144, Final Response 上限 131,072 (总默认 393,216), 工具轮不再硬截 8K。 */
        if (g->max_tokens >= DS4_QWEN4_FINAL_MAX_TOKENS)
            g->final_max_tokens = DS4_QWEN4_FINAL_MAX_TOKENS;
        if (!g->think_loop_on || g->max_tokens < THINK_BUDGET_MIN_MAX) return;
        const bool has_tools = (g->j && g->j->req.kind == REQ_CHAT && g->j->req.has_tools);
        int hard;
        if (g->max_tokens >= DS4_QWEN4_DEFAULT_MAX_TOKENS) {
            hard = DS4_QWEN4_REASONING_MAX_TOKENS;
        } else {
            int reserve = has_tools ? THINK_RESERVE_TOOLS : THINK_RESERVE_PLAIN;
            const int max_res = g->max_tokens / 4;
            if (reserve > max_res) reserve = max_res;
            hard = g->max_tokens - reserve;
            if (hard > DS4_QWEN4_REASONING_MAX_TOKENS) hard = DS4_QWEN4_REASONING_MAX_TOKENS;
        }
        if (hard < 1) hard = 1;
        int soft = hard > THINK_SOFT_WINDOW ? hard - THINK_SOFT_WINDOW : hard;
        if (soft > hard) soft = hard;
        g->think_soft_cap = soft;
        g->think_hard_cap = hard;
        return;
    }
    if (!g->think_loop_on || g->max_tokens < THINK_BUDGET_MIN_MAX) return;
    const bool has_tools = (g->j && g->j->req.kind == REQ_CHAT && g->j->req.has_tools);
    int reserve = has_tools ? THINK_RESERVE_TOOLS : THINK_RESERVE_PLAIN;
    const int max_res = has_tools ? (g->max_tokens / 2) : (g->max_tokens / 4);
    if (reserve > max_res) reserve = max_res;
    int hard = g->max_tokens - reserve;
    if (has_tools && hard > THINK_TOOL_HARD_CAP) hard = THINK_TOOL_HARD_CAP;
    if (hard < 1) hard = 1;
    int soft = (has_tools && hard == THINK_TOOL_HARD_CAP)
        ? THINK_TOOL_SOFT_CAP
        : (hard > THINK_SOFT_WINDOW ? hard - THINK_SOFT_WINDOW : hard);
    if (soft > hard) soft = hard;
    g->think_soft_cap = soft;
    g->think_hard_cap = hard;
}

void v41_think_budget_observe(v41_gen *g, int token, const char *piece, size_t piece_len) {
    if (!g->thinking.inside || !g->think_loop_on || token == g->think_end) return;
    g->think_tokens++;
    for (size_t i = 0; i < piece_len; i++) {
        const unsigned char c = (unsigned char)piece[i];
        if (c == '\n') {
            if (g->think_fence_ticks >= 3) g->think_in_fence = !g->think_in_fence;
            g->think_line_start = true;
            g->think_fence_ticks = 0;
        } else if (g->think_line_start) {
            if (c == ' ' || c == '\t' || c == '\r') continue;
            if (c == '`') {
                if (g->think_fence_ticks < 3) g->think_fence_ticks++;
                if (g->think_fence_ticks >= 3) {
                    g->think_in_fence = !g->think_in_fence;
                    g->think_line_start = false;
                    g->think_fence_ticks = 0;
                }
            } else {
                g->think_line_start = false;
                g->think_fence_ticks = 0;
            }
        }
    }
}

static bool think_ends_with(const v41_gen *g, const char *suf, size_t n) {
    return g->text.ptr && g->text.len >= n && memcmp(g->text.ptr + g->text.len - n, suf, n) == 0;
}

static bool think_at_clean_boundary(const v41_gen *g, int cur_think) {
    if (g->think_in_fence || !g->text.ptr || g->text.len < 2) return false;
    if (think_ends_with(g, "\n\n", 2) || think_ends_with(g, "\r\n\r\n", 4)) return true;
    if (think_ends_with(g, "```\n", 4) || think_ends_with(g, "```\r\n", 5)) return true;
    const int mid = g->think_soft_cap + (g->think_hard_cap - g->think_soft_cap) / 2;
    if (cur_think >= mid) {
        if (think_ends_with(g, ".\n", 2) || think_ends_with(g, "!\n", 2) ||
            think_ends_with(g, "?\n", 2) || think_ends_with(g, "\xe3\x80\x82\n", 4) ||
            think_ends_with(g, "\xef\xbc\x81\n", 4) || think_ends_with(g, "\xef\xbc\x9f\n", 4))
            return true;
    }
    return false;
}

void v41_think_on_close(v41_gen *g) {
    const char *kind = (g->j && g->j->req.kind == REQ_CHAT) ? "chat" : "completion";
    if (g->loop_period) {
        server_log(DS4_LOG_WARNING, "ds4-server: %s ctx=%s 思考段逐 token 复读(周期 %d, 段长 %d)已成死环, 第 %d 个生成 token 处强制收口",
                   kind, g->ctx_span, g->loop_period, g->loop_span, g->completion);
        if (g->s) trace_event(g->s, g->trace_id, "think loop: token-exact repeat period %d over %d tokens, forced </think> at generated token %d",
                              g->loop_period, g->loop_span, g->completion);
        g->loop_period = 0;
    } else if (g->think_budget_reason) {
        const char *mode = g->think_budget_reason == 1 ? "自然边界" : "硬上限";
        server_log(DS4_LOG_WARNING, "ds4-server: %s ctx=%s 思考段达预算(%s, 已思考 %d / 界 %d..%d, 本趟总额 %d), 强制收口留足作答空间",
                   kind, g->ctx_span, mode, g->think_tokens, g->think_soft_cap, g->think_hard_cap, g->max_tokens);
        if (g->s) trace_event(g->s, g->trace_id, "think budget: %s close at think_tokens=%d (soft=%d hard=%d max=%d), forced </think>",
                              g->think_budget_reason == 1 ? "soft-boundary" : "hard-cap",
                              g->think_tokens, g->think_soft_cap, g->think_hard_cap, g->max_tokens);
        g->think_budget_reason = 0;
    }
    memset(&g->loop, 0, sizeof g->loop);
    g->think_in_fence = false;
    g->think_line_start = true;
    g->think_fence_ticks = 0;
}

/* 引擎取下一个 token 之前问(ds4_force_fn):
 *   1) 思考段/正文出现逐 token 精确死环 ⇒ 思考段强制 </think>, 正文强制 EOS;
 *   2) 思考段触发预算保护(为正文/工具调用保留作答空间, 并在工具轮避免反复推翻重草稿) ⇒ 软界见自然边界收口、硬界无条件 </think>。
 * ahead 里已经出现 </think> 或 EOS 就是本段已自行结束, 不再干预。 */
int32_t v41_think_loop_force(void *ud, const int32_t *ahead, uint32_t n) {
    v41_gen *g = ud;
    const bool inside = g->thinking.inside;
    if (inside && !g->think_loop_on) return -1;
    think_loop d = g->loop;
    for (uint32_t i = 0; i < n; i++) {
        if (ahead[i] == g->think_end || ahead[i] == g->eos) return -1;
        think_loop_push(&d, ahead[i]);
    }
    int p = 0, span = 0;
    if (think_loop_hit(&d, &p, &span)) {
        g->loop_period = p; g->loop_span = span;
        return inside ? g->think_end : g->eos;
    }
    if (inside && g->think_hard_cap > 0) {
        const int cur_think = g->think_tokens + (int)n;
        if (cur_think >= g->think_hard_cap) {
            g->think_budget_reason = 2;
            return g->think_end;
        }
        if (n == 0u && cur_think >= g->think_soft_cap && think_at_clean_boundary(g, cur_think)) {
            g->think_budget_reason = 1;
            return g->think_end;
        }
    }
    return -1;
}
