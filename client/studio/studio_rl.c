/* studio_rl.c — 训练提升直播页: GET /rl = web/rl.html, GET /api/rl/status = 整页数据(JSON), GET /rl/compare.json = 1 位量化对比的静态数。
 * 11-04 用户: "参考 mimo.xiaomi.com/rl, 把我现在正在做的训练提升做成一个实时网页, 中英文, 用项目的 https 证书穿透出去, 训练指标、时间、花费都加进去"。
 * 公开只读: 登录闸放行这三条路(studio_auth.c guarded), 所以 JSON 里只放数和标签, 不放路径、口令、题目原文。
 *   外网地址就是工作台穿透的那个(设置里的证书域名 + 公网口), 后面加 /rl。
 * 为什么有缓存线程: 工作台的 HTTP 是单线程串行接请求(studio_http.c), 第一次扫 API 用量要读 600+ MB 的 jsonl;
 *   放在请求里做, 公网上有人开着页面每 5 秒拉一次, 工作台的其他页面就要跟着卡。所以请求只拿现成的 JSON, 扫盘在后台线程,
 *   有人看(最近 RL_IDLE_S 秒内有请求)才每 RL_REFRESH_S 秒重扫一次, 没人看就停。
 * 数从哪来、缺了怎样: 见 studio_rl_scan.c 文件头。 */
#include "studio_internal.h"
#include <pthread.h>
#include <time.h>
#include <unistd.h>

#define RL_REFRESH_S 5    /* 训练器 10 步打一行、一步 ~25 s, 5 秒刷新足够"实时", 再快只是多扫盘 */
#define RL_IDLE_S 120     /* 两分钟没人拉就不扫了 */

static pthread_mutex_t g_mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t g_cv = PTHREAD_COND_INITIALIZER;
static char *g_json; static long g_built, g_asked; static bool g_thread;

static void num(ds4_buf *b, const char *k, double v) {
    if (v <= RL_NONE / 2) ds4_buf_printf(b, "\"%s\":null,", k); else ds4_buf_printf(b, "\"%s\":%.6g,", k, v);
}
static void str(ds4_buf *b, const char *k, const char *v) { ds4_buf_printf(b, "\"%s\":", k); ds4_json_escape(b, v); ds4_buf_putc(b, ','); }
static void end_obj(ds4_buf *b) { if (b->len && b->ptr[b->len - 1] == ',') b->len--; ds4_buf_putc(b, '}'); }

static void round_json(ds4_buf *b, const rl_round *r) {
    ds4_buf_printf(b, "{\"n\":%d,", r->n);
    str(b, "tag", r->tag); str(b, "kind", r->kind); str(b, "verdict", r->verdict); str(b, "from", r->from);
    num(b, "kld", r->kld); num(b, "same", r->same); num(b, "smin", r->smin); num(b, "wkld", r->wkld); num(b, "wsame", r->wsame);
    num(b, "think", r->think); num(b, "dec", r->dec);
    ds4_buf_printf(b, "\"start\":%ld,\"end\":%ld,\"train_end\":%ld,\"steps\":%d,\"nq\":%d,\"q\":%d,\"ok\":%d,\"docs\":%d,\"calls\":%d,",
                   r->start, r->end, r->train_end, r->steps, r->nq, r->q, r->ok, r->docs, r->calls);
    num(b, "secs", r->secs); num(b, "eval0", r->eval0); num(b, "eval1", r->eval1); num(b, "gain", r->gain); num(b, "se", r->se);
    num(b, "gen0", r->gen0); num(b, "gen1", r->gen1); num(b, "dec0", r->dec0); num(b, "dec1", r->dec1); num(b, "rows", r->rows);
    num(b, "hit", r->hit); num(b, "miss", r->miss); num(b, "out", r->out); num(b, "cny", r->cny);
    end_obj(b);
}

/* 公告: gguf/go-onebit/evo/vloop/notices.tsv, 一行 "时间<TAB>中文<TAB>English", 新的写在前面(人写的, 页面原样显示) */
static void notices_json(ds4_buf *b) {
    char p[TR_PATH + 64]; snprintf(p, sizeof p, "%s/gguf/go-onebit/evo/vloop/notices.tsv", tr_root);
    size_t n = 0; char *t = tr_slurp(p, &n); int k = 0;
    ds4_buf_puts(b, "\"notices\":[");
    for (char *ln = t, *nl; ln && *ln; ln = nl ? nl + 1 : NULL) {
        nl = strchr(ln, '\n'); if (nl) *nl = 0;
        if (*ln == '#' || !*ln) continue;
        char *zh = strchr(ln, '\t'); if (!zh) continue; *zh++ = 0;
        char *en = strchr(zh, '\t'); if (en) *en++ = 0;
        ds4_buf_puts(b, k++ ? ",{" : "{"); str(b, "t", ln); str(b, "zh", zh); str(b, "en", en ? en : zh); end_obj(b);
    }
    ds4_buf_puts(b, "],"); free(t);
}

static char *build(void) {
    rl_state *s = calloc(1, sizeof *s);
    if (!s) return NULL;
    rl_scan(s);
    ds4_buf b = { 0 };
    ds4_buf_printf(&b, "{\"now\":%ld,\"running\":%s,\"camp_start\":%ld,", (long)time(NULL), s->running ? "true" : "false", s->camp_start);
    ds4_buf_puts(&b, "\"base\":"); if (s->has_base) round_json(&b, &s->base); else ds4_buf_puts(&b, "null"); ds4_buf_putc(&b, ',');
    ds4_buf_puts(&b, "\"rounds\":[");
    for (int i = 0; i < s->nr; i++) { if (i) ds4_buf_putc(&b, ','); round_json(&b, &s->r[i]); }
    ds4_buf_puts(&b, "],\"steps\":[");   /* [轮, 步, 损失, 梯度范数, 墙上秒]: 数组省字节(两千来行) */
    for (int i = 0; i < s->ns; i++) ds4_buf_printf(&b, "%s[%d,%d,%.5g,%.4g,%ld]", i ? "," : "", s->st[i].n, s->st[i].step, s->st[i].loss, s->st[i].gnorm, s->st[i].t);
    ds4_buf_puts(&b, "],");
    notices_json(&b);
    ds4_buf_puts(&b, "\"live\":");
    if (s->running && s->live_n) {
        ds4_buf_printf(&b, "{\"n\":%d,\"step\":%d,\"chunks\":%d,\"since\":%ld,", s->live_n, s->live_step, s->live_chunks, s->live_since);
        str(&b, "tag", s->live_tag); str(&b, "phase", s->live_phase); str(&b, "mode", s->live_mode);
        num(&b, "t", s->live_t); num(&b, "loss", s->live_step ? s->live_loss : RL_NONE); num(&b, "eval0", s->live_eval0);
        end_obj(&b);
    } else ds4_buf_puts(&b, "null");
    ds4_buf_putc(&b, '}');
    free(s->st); free(s);
    return ds4_buf_take(&b);
}

static void *refresh_loop(void *arg) {
    (void)arg;
    for (;;) {
        pthread_mutex_lock(&g_mu);
        while (time(NULL) - g_asked > RL_IDLE_S) pthread_cond_wait(&g_cv, &g_mu);   /* 没人看: 睡到下一次请求 */
        pthread_mutex_unlock(&g_mu);
        char *j = build();
        pthread_mutex_lock(&g_mu);
        if (j) { free(g_json); g_json = j; g_built = (long)time(NULL); }
        pthread_cond_broadcast(&g_cv);
        pthread_mutex_unlock(&g_mu);
        sleep(RL_REFRESH_S);
    }
    return NULL;
}

void rl_status_json(ds4_buf *out) {
    pthread_mutex_lock(&g_mu);
    g_asked = (long)time(NULL);
    if (!g_thread) { pthread_t th; g_thread = !pthread_create(&th, NULL, refresh_loop, NULL); if (g_thread) pthread_detach(th); }
    pthread_cond_broadcast(&g_cv);
    /* 第一次(或睡醒后): 等后台扫完第一趟, 最多 20 秒(冷盘第一次读 600 MB); 超时就答"还在准备", 页面下一拍再来 */
    struct timespec dl; clock_gettime(CLOCK_REALTIME, &dl); dl.tv_sec += 20;
    while (!g_json && g_thread && pthread_cond_timedwait(&g_cv, &g_mu, &dl) == 0) {}
    if (g_json) ds4_buf_puts(out, g_json); else ds4_buf_puts(out, "{\"warming\":true}");
    pthread_mutex_unlock(&g_mu);
}

bool rl_path(const char *path) { return !strcmp(path, "/rl") || !strcmp(path, "/rl/") || !strcmp(path, "/rl/compare.json") || !strcmp(path, "/api/rl/status"); }

static int serve_file(const char *leaf, const char *ct, ds4_buf *out, const char **ctype) {
    char p[TR_PATH + 64]; snprintf(p, sizeof p, "%.900s/%s", tr_web_dir, leaf);
    size_t n = 0; char *t = tr_slurp(p, &n);
    if (!t) { ds4_buf_printf(out, "{\"error\":\"没有 %s/%s\"}", tr_web_dir, leaf); return 404; }
    ds4_buf_append(out, t, n); free(t); *ctype = ct;
    return 200;
}

int rl_api(const tr_req *rq, ds4_buf *out, const char **ctype) {
    if (!rl_path(rq->path)) return -1;
    if (strcmp(rq->method, "GET")) { ds4_buf_puts(out, "{\"error\":\"只读, 用 GET\"}"); return 405; }
    if (!strcmp(rq->path, "/api/rl/status")) {   /* 缓存的整页数据 + 这一刻的访问统计(每条请求都不一样, 不进缓存) */
        char v[64] = "", first[8] = ""; tr_query_get(rq->query, "v", v, sizeof v); tr_query_get(rq->query, "first", first, sizeof first);
        rl_status_json(out);
        if (out->len && out->ptr[out->len - 1] == '}') { out->len--; ds4_buf_puts(out, out->len > 1 ? "," : ""); rl_visit(v, first[0] == '1', out); ds4_buf_putc(out, '}'); }
        *ctype = "application/json; charset=utf-8"; return 200;
    }
    if (!strcmp(rq->path, "/rl/compare.json")) return serve_file("rl_compare.json", "application/json; charset=utf-8", out, ctype);
    return serve_file("rl.html", "text/html; charset=utf-8", out, ctype);
}
