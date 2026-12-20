/* studio_rl_scan.c — 直播页(/rl)的数据: 只读盘, 不碰模型、不起子进程。总述见 studio_rl.c。
 * 读哪些(都是自学习循环 gguf-tools/scripts/vstep_loop_spark.sh 自己写的, 这里不另存一份):
 *   gguf/go-onebit/evo/vloop/ledger.tsv     一轮一行: 判(接力/起点/丢/留出升/无ckpt/料失败)+ 四把尺 + 时间; 第 0 行 = 循环起点(基线)
 *   gguf/go-onebit/evo/vloop/loop.log       脚本的 M() 行; 只取 "== 轮 N" 的时间当停模型窗口的起点(账本只有结束时间)
 *   gguf/go-onebit/evo/vloop/rNNN/          本轮的料: rows.log / raw.log 的题数, 各子目录 raw.jsonl 里官方 API 返回的 usage, *.log 里的 API_USAGE 行(出题)
 *   gguf/v41/posttrain/pt-<标签>/train.log  训练器逐步落的: step(损失/梯度范数/秒)、step 0 与 epoch 行的留出、decision 行的决策位
 * 花费 = 官方 API 用量 × 官方价(下面 PRICE_*), 高峰/空闲按文件最后写入的北京时间分(一轮的调用在一两分钟里打完); 法定节假日不认(按工作日算, 只会多算)。
 *   出题调用(api_round.py)11-04 之前没记用量, 那部分不在账里; 本机算力(训练、FP 锚、判决尺)不是钱, 页面报的是机时。
 * 出错会怎样: 哪个文件没有就少那几个数(JSON 里是 null), 不报错 —— 页面是给人看的, 一轮料失败不该让整页打不开。 */
#include "studio_internal.h"
#include <dirent.h>
#include <pthread.h>
#include <signal.h>
#include <sys/stat.h>
#include <time.h>

/* 官方价(元 / 百万 token, api-docs.deepseek.com/zh-cn/quick_start/pricing, 2026-11-04 抄): deepseek-flash 高峰 命中 0.04 / 未命中 2 / 输出 8, 空闲减半。
 * 高峰 = 北京时间周一至周五 9:00-12:00、14:00-18:00。官方调价就改这里。 */
#define PRICE_HIT 0.04
#define PRICE_MISS 2.0
#define PRICE_OUT 8.0
#define BJ_OFFSET (8 * 3600)

static bool peak_bj(long t) {
    const time_t b = (time_t)(t + BJ_OFFSET); struct tm tm; gmtime_r(&b, &tm);
    return tm.tm_wday >= 1 && tm.tm_wday <= 5 && ((tm.tm_hour >= 9 && tm.tm_hour < 12) || (tm.tm_hour >= 14 && tm.tm_hour < 18));
}

/* "11-04 15:53" / "11-04 15:53:13"(北京时间, 不带年)→ 秒。年取现在的; 算出来比现在晚一天以上就是去年(跨年那几天) */
static long bj_time(const char *s) {
    int mo, d, h, mi, se = 0;
    if (sscanf(s, "%d-%d %d:%d:%d", &mo, &d, &h, &mi, &se) < 4) return 0;
    const time_t now = time(NULL) + BJ_OFFSET; struct tm tm; gmtime_r(&now, &tm);
    for (int back = 0; back < 2; back++) {
        struct tm t = { 0 }; t.tm_year = tm.tm_year - back; t.tm_mon = mo - 1; t.tm_mday = d; t.tm_hour = h; t.tm_min = mi; t.tm_sec = se;
        const long v = (long)timegm(&t) - BJ_OFFSET;
        if (v <= (long)time(NULL) + 86400) return v;
    }
    return 0;
}

/* "2026-11-23T16:55:41+08:00"(北京时间 ISO-8601)→ 秒 */
static long iso_time(const char *s) {
    int y, mo, d, h, mi, se;
    if (sscanf(s, "%d-%d-%dT%d:%d:%d", &y, &mo, &d, &h, &mi, &se) != 6) return 0;
    struct tm t = { 0 }; t.tm_year = y - 1900; t.tm_mon = mo - 1; t.tm_mday = d; t.tm_hour = h; t.tm_min = mi; t.tm_sec = se;
    return (long)timegm(&t) - BJ_OFFSET;
}

static long mtime_of(const char *p) { struct stat st; return stat(p, &st) ? 0 : (long)st.st_mtime; }
static long size_of(const char *p) { struct stat st; return stat(p, &st) ? 0 : (long)st.st_size; }

/* ---- 官方 API 用量: 每个文件扫一遍记下来, 大小与修改时间不变就不再扫(rows/raw.jsonl 带 top-20 logprob, 32 轮合计 600+ MB) ---- */
typedef struct { char path[TR_PATH]; long size, mt; double hit, miss, out; int calls; } use_ent;
#define USE_MAX 4096
static use_ent *g_use; static int g_nuse;
static pthread_mutex_t g_use_mu = PTHREAD_MUTEX_INITIALIZER;

static double num_after(const char *p, const char *end, const char *key) {
    const char *k = strstr(p, key);
    if (!k || k > end) return -1;
    return atof(k + strlen(key));
}
/* 一行里的 usage 对象(json.dumps 的 "usage": {...}; 前面是反斜杠 = 字符串里的字面文本, 不算) */
static bool line_usage(const char *ln, double *hit, double *miss, double *out) {
    for (const char *p = ln; (p = strstr(p, "\"usage\": {")); p++) {
        if (p > ln && p[-1] == '\\') continue;
        const char *end = p + 600, *z = strchr(p, '}'); if (z && z < end) end = z;
        const double h = num_after(p, end, "\"prompt_cache_hit_tokens\": "), m = num_after(p, end, "\"prompt_cache_miss_tokens\": ");
        const double o = num_after(p, end, "\"completion_tokens\": "), pt = num_after(p, end, "\"prompt_tokens\": ");
        if (o < 0) return false;
        *hit += h > 0 ? h : 0; *miss += m >= 0 ? m : (pt > 0 ? pt : 0); *out += o;
        return true;
    }
    return false;
}
static void file_usage(const char *path, double *hit, double *miss, double *out, int *calls, double *cny) {
    struct stat st; if (stat(path, &st)) return;
    use_ent *e = NULL;
    pthread_mutex_lock(&g_use_mu);
    if (!g_use) g_use = calloc(USE_MAX, sizeof *g_use);
    for (int i = 0; g_use && i < g_nuse; i++) if (!strcmp(g_use[i].path, path)) { e = &g_use[i]; break; }
    if (g_use && (!e || e->size != (long)st.st_size || e->mt != (long)st.st_mtime)) {
        if (!e && g_nuse < USE_MAX) { e = &g_use[g_nuse++]; snprintf(e->path, sizeof e->path, "%s", path); }
        if (e) {
            e->hit = e->miss = e->out = 0; e->calls = 0; e->size = (long)st.st_size; e->mt = (long)st.st_mtime;
            FILE *f = fopen(path, "rb"); char *ln = NULL; size_t cap = 0;
            /* .log 里只认 API_USAGE 行(api_round.py 每次调用打一行); jsonl 每行是一次调用 */
            const bool log = strlen(path) > 4 && !strcmp(path + strlen(path) - 4, ".log");
            while (f && getline(&ln, &cap, f) > 0) {
                if (log && strncmp(ln, "API_USAGE ", 10)) continue;
                if (line_usage(ln, &e->hit, &e->miss, &e->out)) e->calls++;
            }
            free(ln); if (f) fclose(f);
        }
    }
    if (e) {
        const double k = peak_bj(e->mt) ? 1.0 : 0.5;
        *hit += e->hit; *miss += e->miss; *out += e->out; *calls += e->calls;
        *cny += k * (e->hit * PRICE_HIT + e->miss * PRICE_MISS + e->out * PRICE_OUT) / 1e6;
    }
    pthread_mutex_unlock(&g_use_mu);
}
/* 一轮目录: 各子目录的 raw.jsonl / api_raw.jsonl(作答、裸续写、思考轨迹、agent 头两步) + 本目录 *.log 的 API_USAGE 行 */
static void round_cost(const char *rdir, rl_round *r) {
    DIR *d = opendir(rdir); struct dirent *de;
    while (d && (de = readdir(d))) {
        if (de->d_name[0] == '.') continue;
        char p[TR_PATH * 2]; snprintf(p, sizeof p, "%s/%s", rdir, de->d_name);
        struct stat st; if (stat(p, &st)) continue;
        if (S_ISDIR(st.st_mode)) {
            static const char *const F[] = { "raw.jsonl", "api_raw.jsonl" };
            for (int i = 0; i < 2; i++) { char q[TR_PATH * 2 + 32]; snprintf(q, sizeof q, "%s/%s", p, F[i]); file_usage(q, &r->hit, &r->miss, &r->out, &r->calls, &r->cny); }
        } else if (strlen(de->d_name) > 4 && !strcmp(de->d_name + strlen(de->d_name) - 4, ".log")) file_usage(p, &r->hit, &r->miss, &r->out, &r->calls, &r->cny);
    }
    if (d) closedir(d);
}

/* ---- 账本 ---- */
static void clear_round(rl_round *r) {
    memset(r, 0, sizeof *r);
    r->kld = r->same = r->smin = r->wkld = r->wsame = r->think = r->dec = RL_NONE;
    r->secs = r->eval0 = r->eval1 = r->gain = r->se = r->gen0 = r->gen1 = r->dec0 = r->dec1 = r->rows = RL_NONE;
}
static double cell_num(const char *c) { return (c && *c && *c != '-' && *c != '?') ? atof(c) : RL_NONE; }
/* ckpt / 起点路径 → 标签: .../pt-vl029/ckpt_e01 → vl029; .../vstep-v17/ckpt_v04 → v17; .../vloop/r196a-... → r196a */
static void path_tag(const char *p, char *out, size_t n) {
    out[0] = 0;
    const char *s = strstr(p, "posttrain/");
    if (s) {
        s += 10; if (!strncmp(s, "pt-", 3)) s += 3; else if (!strncmp(s, "vstep-", 6)) s += 6;
        snprintf(out, n, "%.*s", (int)strcspn(s, "/"), s);
        return;
    }
    if ((s = strstr(p, "vloop/"))) {
        s += 6;
        snprintf(out, n, "%.*s", (int)strcspn(s, "/"), s);
    }
}
static const char *verdict_key(const char *v) {
    static const char *const M[][2] = { { "接力", "relay" }, { "起点", "chain" }, { "丢", "drop" }, { "留出升", "holdout" }, { "无ckpt", "nockpt" },
                                        { "料失败", "datafail" }, { "prep失败", "prepfail" }, { "当前最好", "base" } };
    for (size_t i = 0; i < sizeof M / sizeof M[0]; i++) if (!strcmp(v, M[i][0])) return M[i][1];
    if (!strncmp(v, "丢/", strlen("丢/"))) return "drop";
    return "other";
}
static rl_round *round_slot(rl_state *s, int n) {
    for (int i = 0; i < s->nr; i++) if (s->r[i].n == n) return &s->r[i];
    if (s->nr >= RL_MAX_ROUNDS) return NULL;
    rl_round *r = &s->r[s->nr++]; clear_round(r); r->n = n; snprintf(r->tag, sizeof r->tag, "vl%03d", n);
    return r;
}
static void read_ledger(rl_state *s, const char *vl) {
    char p[TR_PATH + 64]; snprintf(p, sizeof p, "%.960s/ledger.tsv", vl);
    FILE *f = fopen(p, "rb"); char *ln = NULL; size_t cap = 0;
    while (f && getline(&ln, &cap, f) > 0) {
        ln[strcspn(ln, "\r\n")] = 0;
        char *c[20] = { 0 }; int nc = 0;
        for (char *q = ln; nc < 20; ) { c[nc++] = q; char *t = strchr(q, '\t'); if (!t) break; *t = 0; q = t + 1; }
        if (nc < 6 || c[0][0] < '0' || c[0][0] > '9') continue;   /* 表头 */
        const int n = atoi(c[0]);
        rl_round *r = n == 0 ? &s->base : round_slot(s, n);
        if (!r) continue;
        if (n == 0) { clear_round(r); s->has_base = true; }
        else { const int keep = r->n; clear_round(r); r->n = keep; }   /* 同一轮重跑过: 后一行为准 */
        snprintf(r->tag, sizeof r->tag, "%s", c[1]); snprintf(r->kind, sizeof r->kind, "%s", c[3]);
        snprintf(r->verdict, sizeof r->verdict, "%s", verdict_key(c[5]));
        const char *ck = nc > 4 ? c[4] : "", *e = strstr(ck, "ckpt_e"); if (e) r->ep = atoi(e + 6);
        if (n == 0) path_tag(ck, r->tag, sizeof r->tag);   /* 第 0 行的标签是写时的 vl000/v17, 按 ckpt 认 */
        if (nc > 6) path_tag(c[6], r->from, sizeof r->from);
        if (nc > 8) { r->kld = cell_num(c[7]); r->same = cell_num(c[8]); }
        if (nc > 11) { r->smin = cell_num(c[9]); r->wkld = cell_num(c[10]); r->wsame = cell_num(c[11]); }
        if (nc > 13) r->end = bj_time(c[13]);
        if (nc > 15) { r->think = cell_num(c[14]); r->dec = cell_num(c[15]); }
    }
    free(ln); if (f) fclose(f);
}

/* loop.log: "[vloop 11-04 16:01:43] == 轮 32(vl032, …" → 这一轮停模型窗口的起点。同一轮起过几次(重跑)取最后一次 */
static void read_loop_log(rl_state *s, const char *vl) {
    char p[TR_PATH + 64]; snprintf(p, sizeof p, "%.960s/loop.log", vl);
    FILE *f = fopen(p, "rb"); char *ln = NULL; size_t cap = 0;
    while (f && getline(&ln, &cap, f) > 0) {
        if (strncmp(ln, "[vloop ", 7)) continue;
        const long t = bj_time(ln + 7);
        if (t && (!s->camp_start || t < s->camp_start)) s->camp_start = t;
        const char *m = strstr(ln, "] == 轮 ");
        if (!m) continue;
        rl_round *r = round_slot(s, atoi(m + strlen("] == 轮 ")));
        if (r && t > r->start) r->start = t;
    }
    free(ln); if (f) fclose(f);
}

static bool step_push(rl_step **st, int *ns, int *cap, rl_step v) {
    if (*ns >= *cap) {
        int nc = *cap ? *cap * 2 : 4096;
        rl_step *nst = realloc(*st, (size_t)nc * sizeof **st);
        if (!nst) return false;
        *st = nst; *cap = nc;
    }
    (*st)[(*ns)++] = v;
    return true;
}

/* train.log(core_ptrain.c 的 lf): 同一标签重跑会追加, 遇到新的 "step 0 " 就从头记; 也兜底读 rNNN-* 目录的 out/train.log */
static void read_train_log(rl_state *s, rl_round *r, const char *rdir, rl_step **st, int *ns, int *cap) {
    char p[TR_PATH + 64]; snprintf(p, sizeof p, "%s/pt-%s/train.log", tr_ftd, r->tag);
    long mt = mtime_of(p);
    if (!mt) { snprintf(p, sizeof p, "%s/vstep-%s/train.log", tr_ftd, r->tag); mt = mtime_of(p); }
    if (!mt && rdir && rdir[0]) { snprintf(p, sizeof p, "%.980s/out/train.log", rdir); mt = mtime_of(p); }
    if (!mt && rdir && rdir[0]) { snprintf(p, sizeof p, "%.980s/train.log", rdir); mt = mtime_of(p); }
    FILE *f = mt ? fopen(p, "rb") : NULL;
    if (!f) return;
    const int first = *ns; char ln[512]; double tlast = 0; int ep_seen = 0;
    while (fgets(ln, sizeof ln, f)) {
        unsigned step, ep, moved; float loss, gn, t; double a, b, c, g, se, rows, gk; unsigned nq; int k;
        if ((k = sscanf(ln, "step 0 eval_kl %lf train_kl %lf hold_kl %lf gen_kl %lf", &a, &b, &c, &gk)) >= 3) {
            *ns = first; r->steps = 0; ep_seen = 0; tlast = 0;
            r->eval0 = a; r->gen0 = k == 4 ? gk : RL_NONE; r->eval1 = r->gen1 = r->gain = r->se = r->rows = r->dec1 = RL_NONE; r->nq = 0;
        } else if (sscanf(ln, "step %u ep %u loss %f gnorm %f t %f", &step, &ep, &loss, &gn, &t) == 5) {
            if (!step_push(st, ns, cap, (rl_step){ r->n, (int)step, loss, gn, (long)t })) break;   /* t 先存相对秒, 读完再换墙上时间 */
            r->steps = (int)step; tlast = t;
        } else if (sscanf(ln, "vround %u eval_kl %lf moved %u pred %lf batch_loss %lf after %lf frac %lf", &step, &a, &moved, &b, &c, &g, &se) == 7) {
            r->eval1 = a;
        } else if ((k = sscanf(ln, "epoch %u eval_kl %lf train_kl %lf hold_kl %lf gain %lf se %lf nq %u rows %lf gen_kl %lf", &ep, &a, &b, &c, &g, &se, &nq, &rows, &gk)) >= 8) {
            ep_seen = (int)ep;
            if (!r->ep || (int)ep <= r->ep) { r->eval1 = a; r->gain = g; r->se = se; if (k == 9) r->gen1 = gk; }   /* 选中的那轮(ckpt_eNN)的读数; 没选中信息就取最后一轮 */
            r->nq += (int)nq; r->rows = (r->rows > RL_NONE / 2 ? r->rows : 0) + rows;
        } else if (sscanf(ln, "decision e%u kl %lf", &ep, &a) == 2) {
            if (ep == 0) r->dec0 = a; else if (!r->ep || (int)ep <= r->ep) r->dec1 = a;
        }
    }
    fclose(f);
    (void)ep_seen;
    r->train_end = mt;
    if (tlast > 0) {
        r->secs = tlast;
        if (!r->start && mt > (long)tlast) r->start = mt - (long)tlast;
        for (int i = first; i < *ns; i++) (*st)[i].t = mt - (long)(tlast - (double)(*st)[i].t);   /* 最后一步 ≈ 文件最后写入; 往前按相对秒推 */
    } else if (*ns > first) {
        const int cnt = *ns - first; const long t0 = r->start && mt > r->start ? r->start : 0; const long dur = t0 ? mt - t0 : 0;
        if (dur > 0) r->secs = (double)dur;
        for (int i = 0; i < cnt; i++) (*st)[first + i].t = dur > 0 ? (t0 + (long)((double)(i + 1) / (double)cnt * (double)dur)) : mt;
    } else r->secs = RL_NONE;
    (void)s;
}

/* ---- 独立复验目录(verify-vlNNN-*): diag=* / V 步补齐 timing.env / phases.log / train.log / verdict.txt ---- */
typedef struct {
    int n, score, chunks; long mt, train_start;
    char path[TR_PATH], phase[48];
    bool alive, active, vstep;
} vdir_ent;

static bool kv_num(const char *s, const char *key, double *out) {
    const size_t kl = strlen(key);
    for (const char *k = s; (k = strstr(k, key)); k += kl) {
        if (k > s && ((k[-1] >= 'a' && k[-1] <= 'z') || (k[-1] >= 'A' && k[-1] <= 'Z') || (k[-1] >= '0' && k[-1] <= '9') || k[-1] == '_')) continue;
        char *end = NULL; double v = strtod(k + kl, &end);
        if (end != k + kl) { *out = v; return true; }
    }
    return false;
}

static vdir_ent *vdir_find(vdir_ent *vd, int nv, int n) {
    for (int i = 0; i < nv; i++) if (vd[i].n == n) return &vd[i];
    return NULL;
}

static int vdir_score(const char *dir, long *mt_out) {
    char p[TR_PATH + 32]; int sc = 0; long mt = 0, t;
    snprintf(p, sizeof p, "%.990s/train.log", dir); if (size_of(p) > 0) { sc += 4; if ((t = mtime_of(p)) > mt) mt = t; }
    snprintf(p, sizeof p, "%.990s/verdict.txt", dir); if ((t = mtime_of(p))) { sc += 2; if (t > mt) mt = t; }
    snprintf(p, sizeof p, "%.990s/result.json", dir); if ((t = mtime_of(p))) { sc += 2; if (t > mt) mt = t; }
    snprintf(p, sizeof p, "%.990s/phases.log", dir); if ((t = mtime_of(p))) { sc += 1; if (t > mt) mt = t; }
    snprintf(p, sizeof p, "%.990s/timing.env", dir); if (mtime_of(p)) sc += 1;
    *mt_out = mt ? mt : mtime_of(dir);
    return sc;
}

static void read_verify_meta(rl_round *r, vdir_ent *vd) {
    char p[TR_PATH + 32]; size_t n = 0; char *t;
    snprintf(p, sizeof p, "%.990s/timing.env", vd->path);
    if ((t = tr_slurp(p, &n))) {
        double v = 0;
        if (!r->start && (kv_num(t, "START_TS=", &v) || kv_num(t, "START=", &v)) && v > 1e9) r->start = (long)v;
        free(t);
    }
    snprintf(p, sizeof p, "%.990s/train.cfg", vd->path);
    const bool has_cfg = mtime_of(p) > 0;
    if (!r->from[0] && (t = tr_slurp(p, &n))) {
        for (char *ln = t, *nl; ln && *ln; ln = nl ? nl + 1 : NULL) {
            nl = strchr(ln, '\n'); if (nl) *nl = 0;
            if (!strncmp(ln, "init=", 5)) { path_tag(ln + 5, r->from, sizeof r->from); break; }
        }
        free(t);
    }
    snprintf(p, sizeof p, "%.990s/phases.log", vd->path);
    if ((t = tr_slurp(p, &n))) {
        for (char *ln = t, *nl; ln && *ln; ln = nl ? nl + 1 : NULL) {
            nl = strchr(ln, '\n'); if (nl) *nl = 0;
            const long ts = iso_time(ln);
            if (ts && !r->start) r->start = ts;
            const char *ph = strstr(ln, "phase=");
            if (ph) {
                ph += 6;
                snprintf(vd->phase, sizeof vd->phase, "%.*s", (int)strcspn(ph, " \t\r\n"), ph);
                if (!strncmp(vd->phase, "train", 5) && ts > vd->train_start) vd->train_start = ts;
            }
        }
        free(t);
    }
    snprintf(p, sizeof p, "%.990s/result.json", vd->path);
    const long res_mt = mtime_of(p);
    snprintf(p, sizeof p, "%.990s/verdict.txt", vd->path);
    const long vd_mt = mtime_of(p);
    if (vd_mt && (t = tr_slurp(p, &n))) {
        char *nl = strchr(t, '\n'); if (nl) *nl = 0;
        double cand = 0, tot = 0, kl = 0, d0 = 0, d1 = 0;
        if (r->same <= RL_NONE / 2 && (kv_num(t, "candidate=", &cand) || kv_num(t, "cand_fp4=", &cand) || kv_num(t, "cand_full=", &cand))
            && kv_num(t, "total=", &tot) && tot > 0 && cand >= 1 && cand <= tot) r->same = 100.0 * cand / tot;
        if (r->kld <= RL_NONE / 2 && (kv_num(t, "main_kl=", &kl) || kv_num(t, "fp4_kl=", &kl) || kv_num(t, "full_kl=", &kl)) && kl > 0) r->kld = kl;
        if (r->eval0 <= RL_NONE / 2 && kv_num(t, "dev_base=", &d0) && d0 > 0) r->eval0 = d0;
        if (r->eval1 <= RL_NONE / 2 && kv_num(t, "dev_candidate=", &d1) && d1 > 0) r->eval1 = d1;
        if (!r->verdict[0]) {
            if (!strncmp(t, "REJECT", 6)) snprintf(r->verdict, sizeof r->verdict, "drop");
            else if (!strncmp(t, "DIAGNOSTIC", 10) || strstr(t, "diagnostic=")) snprintf(r->verdict, sizeof r->verdict, "other");
            else if (!strncmp(t, "REVIEW_READY", 12) && res_mt) snprintf(r->verdict, sizeof r->verdict, "drop");
        }
        free(t);
    }
    if (!r->verdict[0] && res_mt) {
        const char *vk = "other"; snprintf(p, sizeof p, "%.990s/result.json", vd->path);
        if ((t = tr_slurp(p, &n))) {
            if (strstr(t, "TRUST_REGION_REVERT")) vk = "holdout";
            else if (strstr(t, "TIMEOUT") || strstr(t, "MEM_WATCHDOG")) vk = "nockpt";
            else if (strstr(t, "\"REJECT")) vk = "drop";
            free(t);
        }
        snprintf(r->verdict, sizeof r->verdict, "%s", vk);
    }
    if (r->smin <= RL_NONE / 2) {
        static const char *const MF[] = { "main_fp4.metrics", "main_candidate.metrics" };
        for (int mi = 0; mi < 2 && r->smin <= RL_NONE / 2; mi++) {
            snprintf(p, sizeof p, "%.990s/%s", vd->path, MF[mi]);
            if ((t = tr_slurp(p, &n))) {
                const char *q = strstr(t, "Σmin = ");
                if (q) { const double v = atof(q + strlen("Σmin = ")); if (v > 0 && v <= 1.0) r->smin = v; }
                free(t);
            }
        }
    }
    if (r->verdict[0] && !r->end) r->end = res_mt ? res_mt : vd_mt;
    if (!r->kind[0]) snprintf(r->kind, sizeof r->kind, "%s", has_cfg ? "pt" : "diag");
    if (!r->verdict[0] && !res_mt) {
        snprintf(p, sizeof p, "%.990s/entry.pid", vd->path);
#ifdef _WIN32
        if ((t = tr_slurp(p, &n))) { const int pid = atoi(t); free(t); if (pid > 1 && ds4_win_pid_alive((long)pid)) vd->alive = true; }
#else
        if ((t = tr_slurp(p, &n))) { const int pid = atoi(t); free(t); if (pid > 1 && kill((pid_t)pid, 0) == 0) vd->alive = true; }
#endif
    }
}

/* diag=* / V 步的实时输出在 verify-vlNNN-<desc>/train.log: 识别 [tail] / [keep] / [optcheck] / [V步] 与实时前向块数 */
static void read_verify_train_log(rl_round *r, vdir_ent *vd, rl_step **st, int *ns, int *cap, bool want_steps, bool want_live) {
    char p[TR_PATH + 32]; snprintf(p, sizeof p, "%.990s/train.log", vd->path);
    const long mt = mtime_of(p);
    if (!mt || size_of(p) <= 0) return;
    FILE *f = fopen(p, "rb");
    if (!f) return;
    const int first = *ns; char *ln = NULL; size_t lcap = 0;
    int kstep = 0; double total_tok = 0;
    while (getline(&ln, &lcap, f) > 0) {
        const char *q;
        if (!vd->active && (strstr(ln, "[keep]") || strstr(ln, "[tail]") || strstr(ln, "[optcheck]") || strstr(ln, "[v41] pos "))) vd->active = true;
        if (!vd->vstep && strstr(ln, "[V步]")) vd->vstep = true;
        if (want_live) for (q = ln; (q = strstr(q, "L39 ok ")); q += 7) vd->chunks++;
        if (!r->nq && (q = strstr(ln, "ds4: [ptrain] 料:"))) { const char *tr = strstr(q, "训练 "); if (tr) r->nq = atoi(tr + strlen("训练 ")); }
        if (!want_steps) continue;
        if ((q = strstr(ln, "[keep] frozen_base ")) || (q = strstr(ln, "[tail] baseline="))) kv_num(q, "total=", &total_tok);
        if ((q = strstr(ln, "[tail] step="))) {
            double snum = 0, loss = 0, gn = 0;
            if (kv_num(q, "step=", &snum) && kv_num(q, "after=", &loss) && kv_num(q, "gnorm=", &gn) && snum > 0) {
                if (!step_push(st, ns, cap, (rl_step){ r->n, (int)snum, (float)loss, (float)gn, 0 })) break;
                r->steps = (int)snum;
            }
        } else if ((q = strstr(ln, "[keep] candidate objective_before="))) {
            double loss = 0, gn = 0;
            if (kv_num(q, "after=", &loss) && kv_num(q, "gnorm=", &gn)) {
                if (!step_push(st, ns, cap, (rl_step){ r->n, ++kstep, (float)loss, (float)gn, 0 })) break;
                r->steps = kstep;
            }
        } else if ((q = strstr(ln, "[optcheck] arm=1 step="))) {
            double snum = 0, loss = 0, gn = 0;
            if (kv_num(q, "step=", &snum) && kv_num(q, "loss=", &loss) && kv_num(q, "gnorm=", &gn) && snum > 0) {
                if (!step_push(st, ns, cap, (rl_step){ r->n, (int)snum, (float)loss, (float)gn, 0 })) break;
                r->steps = (int)snum;
            }
        }
    }
    free(ln); fclose(f);
    const long t0 = vd->train_start ? vd->train_start : r->start;
    const long dur = (t0 && mt > t0) ? (mt - t0) : 0;
    if (mt > r->train_end) r->train_end = mt;
    if (dur > 0 && (r->secs <= RL_NONE / 2 || want_live)) r->secs = (double)dur;
    if (want_steps) {
        if (r->rows <= RL_NONE / 2 && total_tok > 0 && r->steps > 0) r->rows = total_tok * (double)r->steps;
        const int cnt = *ns - first;
        for (int i = 0; i < cnt; i++) (*st)[first + i].t = (t0 && dur > 0) ? (t0 + (long)((double)(i + 1) / (double)cnt * (double)dur)) : mt;
    }
}

/* 料的题数: rows.log "短行: 题 60 / ok 47" ; raw.log "→ 11 篇" */
static void read_data_counts(rl_round *r, const char *rdir) {
    char p[TR_PATH * 2], *t; size_t n;
    snprintf(p, sizeof p, "%s/rows.log", rdir);
    if ((t = tr_slurp(p, &n))) { const char *m = strstr(t, "短行: 题 "); if (m) sscanf(m + strlen("短行: 题 "), "%d / ok %d", &r->q, &r->ok); free(t); }
    snprintf(p, sizeof p, "%s/raw.log", rdir);
    if ((t = tr_slurp(p, &n))) { const char *m = strstr(t, "裸续写流: "); m = m ? strstr(m, "→ ") : NULL; if (m) r->docs = atoi(m + strlen("→ ")); free(t); }
}

/* ---- 实验目录(rNNN / rNNN-*): 兜底补齐 train.log、eval am.txt、data cfg ---- */
typedef struct { int n, score; long mt; char path[TR_PATH]; } rdir_ent;

static rdir_ent *rdir_find(rdir_ent *rd, int nr, int n) {
    for (int i = 0; i < nr; i++) if (rd[i].n == n) return &rd[i];
    return NULL;
}

static int rdir_score(const char *dir, long *mt_out) {
    char p[TR_PATH + 32]; int sc = 0; long mt = 0, t;
    snprintf(p, sizeof p, "%.980s/out/train.log", dir); if (size_of(p) > 0) { sc += 4; if ((t = mtime_of(p)) > mt) mt = t; }
    snprintf(p, sizeof p, "%.980s/train.log", dir); if (size_of(p) > 0) { sc += 3; if ((t = mtime_of(p)) > mt) mt = t; }
    snprintf(p, sizeof p, "%.980s/eval", dir); if ((t = mtime_of(p))) { sc += 2; if (t > mt) mt = t; }
    snprintf(p, sizeof p, "%.980s/GEN_DONE", dir); if ((t = mtime_of(p))) { sc += 1; if (t > mt) mt = t; }
    snprintf(p, sizeof p, "%.980s/rows.log", dir); if ((t = mtime_of(p))) { sc += 1; if (t > mt) mt = t; }
    *mt_out = mt ? mt : mtime_of(dir);
    return sc;
}

static void parse_am_txt(const char *path, double *kld, double *same, double *smin) {
    size_t n = 0; char *t = tr_slurp(path, &n);
    if (!t) return;
    const char *q;
    if (kld && *kld <= RL_NONE / 2 && (q = strstr(t, "Mean KLD"))) {
        const char *eq = strchr(q, '=');
        if (eq) { const double v = atof(eq + 1); if (v > 0 && v < 10.0) *kld = v; }
    }
    if (same && *same <= RL_NONE / 2 && (q = strstr(t, "Same top token"))) {
        const char *eq = strchr(q, '=');
        if (eq) { const double v = atof(eq + 1); if (v > 0 && v <= 100.0) *same = v; }
    }
    if (smin && *smin <= RL_NONE / 2 && (q = strstr(t, "Σmin = "))) {
        const double v = atof(q + strlen("Σmin = "));
        if (v > 0 && v <= 1.0) *smin = v;
    }
    free(t);
}

static void read_rdir_meta(rl_round *r, const rdir_ent *rd) {
    char p[TR_PATH + 64], pat[32];
    snprintf(pat, sizeof pat, "r%d", r->n);
    if (!r->from[0]) {
        snprintf(p, sizeof p, "%.980s/data", rd->path);
        DIR *d = opendir(p); struct dirent *de;
        while (d && (de = readdir(d))) {
            const size_t L = strlen(de->d_name);
            if (L <= 4 || strcmp(de->d_name + L - 4, ".cfg")) continue;
            char cp[TR_PATH + 128]; snprintf(cp, sizeof cp, "%.960s/%.120s", p, de->d_name);
            size_t n = 0; char *t = tr_slurp(cp, &n);
            if (t) {
                for (char *ln = t, *nl; ln && *ln; ln = nl ? nl + 1 : NULL) {
                    nl = strchr(ln, '\n'); if (nl) *nl = 0;
                    if (!strncmp(ln, "init=", 5)) { path_tag(ln + 5, r->from, sizeof r->from); break; }
                }
                free(t);
            }
            if (r->from[0]) break;
        }
        if (d) closedir(d);
    }
    if (r->kld <= RL_NONE / 2 || r->same <= RL_NONE / 2 || r->smin <= RL_NONE / 2
        || r->wkld <= RL_NONE / 2 || r->wsame <= RL_NONE / 2) {
        char ev[TR_PATH + 32]; snprintf(ev, sizeof ev, "%.980s/eval", rd->path);
        DIR *d = opendir(ev); struct dirent *de;
        char best_cj[TR_PATH + 128] = "", best_wt[TR_PATH + 128] = "";
        long cj_mt = 0, wt_mt = 0; int cj_pri = -1, wt_pri = -1;
        while (d && (de = readdir(d))) {
            const size_t L = strlen(de->d_name);
            if (L <= 7 || strcmp(de->d_name + L - 7, ".am.txt")) continue;
            if (strstr(de->d_name, "_init") || strstr(de->d_name, "grclamp")) continue;
            char fp[TR_PATH + 128]; snprintf(fp, sizeof fp, "%.960s/%.120s", ev, de->d_name);
            const long mt = mtime_of(fp);
            const int pri = strstr(de->d_name, pat) ? 1 : 0;
            if (strstr(de->d_name, "code_judge")) {
                if (pri > cj_pri || (pri == cj_pri && mt > cj_mt)) { cj_pri = pri; cj_mt = mt; snprintf(best_cj, sizeof best_cj, "%s", fp); }
            } else if (strstr(de->d_name, "wt2")) {
                if (pri > wt_pri || (pri == wt_pri && mt > wt_mt)) { wt_pri = pri; wt_mt = mt; snprintf(best_wt, sizeof best_wt, "%s", fp); }
            }
        }
        if (d) closedir(d);
        if (best_cj[0]) parse_am_txt(best_cj, &r->kld, &r->same, &r->smin);
        if (best_wt[0]) parse_am_txt(best_wt, &r->wkld, &r->wsame, NULL);
    }
    if (!r->kind[0] && (r->steps > 0 || r->kld > RL_NONE / 2)) snprintf(r->kind, sizeof r->kind, "pt");
}

static int cmp_round(const void *a, const void *b) { return ((const rl_round *)a)->n - ((const rl_round *)b)->n; }

/* 正在跑的那一轮在哪一步: 料 → (FP 锚) → 装载与第 0 步评估 → 训练 → 判决(轮末评估 + 四把尺)。只看文件, 不看进程内部 */
static void live_phase(rl_state *s, const char *vl, vdir_ent *vd, int nv, rdir_ent *rd_arr, int nrd) {
    rl_round *r = NULL; vdir_ent *rvd = NULL;
    for (int i = 0; i < s->nr; i++) {
        if (s->r[i].verdict[0]) continue;
        vdir_ent *v = vdir_find(vd, nv, s->r[i].n);
        if (v && v->alive) { r = &s->r[i]; rvd = v; break; }
        if (!r || s->r[i].train_end > r->train_end || (s->r[i].train_end == r->train_end && s->r[i].n > r->n)) { r = &s->r[i]; rvd = v; }
    }
    if (!r) return;
    rdir_ent *rde = rdir_find(rd_arr, nrd, r->n);
    char rd[TR_PATH + 64], p[TR_PATH * 2];
    if (rde) snprintf(rd, sizeof rd, "%s", rde->path); else snprintf(rd, sizeof rd, "%.960s/r%03d", vl, r->n);
    s->live_n = r->n; snprintf(s->live_tag, sizeof s->live_tag, "%s", r->tag);
    s->live_eval0 = r->eval0;
    const char *ph = "data";
    if (rvd) {
        ph = "load";
        if (!strncmp(rvd->phase, "margin", 6) || !strncmp(rvd->phase, "eval", 4) || !strncmp(rvd->phase, "main", 4) || !strncmp(rvd->phase, "promote", 7)) ph = "judge";
        else if (r->steps > 0 || rvd->active) ph = "train";
        else if (rvd->phase[0] && strncmp(rvd->phase, "train", 5)) ph = "eval0";
        for (int i = s->ns - 1; i >= 0; i--) if (s->st[i].n == r->n) { s->live_step = s->st[i].step; s->live_loss = s->st[i].loss; break; }
        s->live_t = r->secs > RL_NONE / 2 ? r->secs : (rvd->train_start && time(NULL) > rvd->train_start ? (double)(time(NULL) - rvd->train_start) : 0);
        s->live_chunks = rvd->chunks;
        if (rvd->vstep) snprintf(s->live_mode, sizeof s->live_mode, "vstep");
    } else {
        snprintf(p, sizeof p, "%s/GEN_DONE", rd);
        const bool has_gen = mtime_of(p) > 0;
        snprintf(p, sizeof p, "%s/onpolicy/fp.log", rd);
        const bool has_fp = size_of(p) > 0;
        if (has_gen || has_fp || (r->train_end && r->train_end >= r->start)) {   /* 复验复用旧料, 没有本轮 GEN_DONE, 但已有训练日志或 FP 锚日志。 */
            ph = has_fp && !r->train_end ? "anchor" : "load";
            snprintf(p, sizeof p, "%s/fp/anchor.log", rd); const long an = mtime_of(p);
            snprintf(p, sizeof p, "%s/fp/teacher.ptf", rd);
            if (an && !mtime_of(p) && !r->train_end) ph = "anchor";
            if (r->train_end && (!r->start || r->train_end >= r->start)) {
                ph = r->steps ? (r->eval1 > RL_NONE / 2 ? "judge" : "train") : "eval0";
                for (int i = s->ns - 1; i >= 0; i--) if (s->st[i].n == r->n) { s->live_step = s->st[i].step; s->live_loss = s->st[i].loss; break; }
                s->live_t = r->secs > RL_NONE / 2 ? r->secs : 0;
            }
        }
    }
    snprintf(s->live_phase, sizeof s->live_phase, "%s", ph);
    s->live_since = r->start;
}

void rl_scan(rl_state *s) {
    rl_step *keep = s->st; memset(s, 0, sizeof *s); s->st = keep; s->live_eval0 = RL_NONE;
    clear_round(&s->base);
    char vl[TR_PATH + 64]; snprintf(vl, sizeof vl, "%.900s/gguf/go-onebit/evo/vloop", tr_root);
    read_ledger(s, vl);
    vdir_ent *vd = calloc(RL_MAX_ROUNDS, sizeof *vd); int nv = 0;
    rdir_ent *rd_arr = calloc(RL_MAX_ROUNDS, sizeof *rd_arr); int nrd = 0;
    /* 盘上已有料/实验目录(rNNN / rNNN-*)或复验目录(verify-vlNNN-*)但账本还没这一轮的也列出来 */
    DIR *d = opendir(vl); struct dirent *de;
    while (d && (de = readdir(d))) {
        if (de->d_name[0] == 'r' && de->d_name[1] >= '0' && de->d_name[1] <= '9') {
            char fp[TR_PATH]; snprintf(fp, sizeof fp, "%.700s/%.250s", vl, de->d_name);
            struct stat st; if (stat(fp, &st) || !S_ISDIR(st.st_mode)) continue;
            const int n = atoi(de->d_name + 1);
            if (n <= 0) continue;
            round_slot(s, n);
            if (rd_arr) {
                long mt = 0; const int sc = rdir_score(fp, &mt);
                rdir_ent *e = rdir_find(rd_arr, nrd, n);
                if (!e && nrd < RL_MAX_ROUNDS) { e = &rd_arr[nrd++]; e->n = n; e->score = -1; }
                if (e && (sc > e->score || (sc == e->score && mt > e->mt))) {
                    e->score = sc; e->mt = mt; snprintf(e->path, sizeof e->path, "%s", fp);
                }
            }
        } else if (vd && !strncmp(de->d_name, "verify-vl", 9) && de->d_name[9] >= '0' && de->d_name[9] <= '9') {
            char fp[TR_PATH]; snprintf(fp, sizeof fp, "%.700s/%.250s", vl, de->d_name);
            struct stat st; if (stat(fp, &st) || !S_ISDIR(st.st_mode)) continue;
            long mt = 0; const int sc = vdir_score(fp, &mt);
            if (sc <= 0) continue;
            const int n = atoi(de->d_name + 9);
            if (n <= 0) continue;
            round_slot(s, n);
            vdir_ent *e = vdir_find(vd, nv, n);
            if (!e && nv < RL_MAX_ROUNDS) { e = &vd[nv++]; e->n = n; }
            if (e && (sc > e->score || (sc == e->score && mt > e->mt))) {
                e->score = sc; e->mt = mt; snprintf(e->path, sizeof e->path, "%s", fp);
            }
        }
    }
    if (d) closedir(d);
    read_loop_log(s, vl);
    qsort(s->r, (size_t)s->nr, sizeof s->r[0], cmp_round);
    int cap = 0; s->ns = 0; free(s->st); s->st = NULL;
    bool v_alive = false;
    for (int i = 0; i < s->nr; i++) {
        rl_round *r = &s->r[i];
        rdir_ent *rde = rd_arr ? rdir_find(rd_arr, nrd, r->n) : NULL;
        char rd[TR_PATH + 64];
        if (rde) snprintf(rd, sizeof rd, "%s", rde->path); else snprintf(rd, sizeof rd, "%.960s/r%03d", vl, r->n);
        vdir_ent *v = vd ? vdir_find(vd, nv, r->n) : NULL;
        if (v) { read_verify_meta(r, v); if (v->alive) v_alive = true; }
        read_train_log(s, r, rde ? rde->path : NULL, &s->st, &s->ns, &cap);
        if (v && (r->steps == 0 || !r->verdict[0] || r->secs <= RL_NONE / 2)) read_verify_train_log(r, v, &s->st, &s->ns, &cap, r->steps == 0, !r->verdict[0]);
        if (rde) read_rdir_meta(r, rde);
        read_data_counts(r, rd); round_cost(rd, r);
        if (r->n == 1) { char p[TR_PATH * 2]; snprintf(p, sizeof p, "%s/q.log", rd); const long t = mtime_of(p); if (t && (!s->camp_start || t < s->camp_start)) s->camp_start = t; }
    }
    tr_procs p; tr_proc_scan(&p);   /* 单轮复验直接起训练器或包在 with_model_stopped_spark.sh 里, 判决时才进入 vstep_spark.sh。 */
    s->running = p.training || v_alive || tr_proc_kill("vstep_loop_spark.sh", 0) > 0
                 || tr_proc_kill("vstep_spark.sh", 0) > 0 || tr_proc_kill("with_model_stopped_spark.sh", 0) > 0;
    if (s->running) live_phase(s, vl, vd, nv, rd_arr, nrd);
    free(rd_arr); free(vd);
}
