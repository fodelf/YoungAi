/* studio_rl_visit.c — 直播页(/rl)顶栏的访问统计: 累计访客 / 累计浏览 / 此刻在看。总述见 studio_rl.c。
 * 怎么认人: 页面第一次打开在浏览器里生成一个随机 id(localStorage), 拉数据时带 ?v=<id>; 打开页面那一下另带 &first=1 算一次浏览。
 *   不用 IP: 穿透进来的请求在 ds4-train 看来全是 127.0.0.1(studio_net.c 文件头), IP 分不出人。
 *   盘上只存 id 的 FNV-1a 64 位哈希, 不存原文、不存 IP。清了浏览器数据 / 换浏览器 = 新访客, 这是这种计数的本分, 不是 bug。
 * 盘上(~/.ds4/studio/, 与登录文件同目录): rl_visitors 一行一个 16 位十六进制哈希(只追加); rl_views 一个整数(先写临时文件再改名, 写一半断电不坏)。
 * 此刻在看 = 最近 RL_ONLINE_S 秒里拉过数据的不同 id(页面每 5 秒拉一次), 只在内存。
 * 出错会怎样: 写不了盘就只在内存里计, 重启归零, 页面照常; id 不合规(不是 16~32 位十六进制)不计数, 照常给数据。 */
#include "studio_internal.h"
#include <pthread.h>
#include <stdint.h>
#include <time.h>

#define RL_ONLINE_S 20        /* 页面 5 秒一拉, 20 秒 = 连丢三拍才算走了 */
#define RL_ONLINE_MAX 4096    /* 同时在看超过这个数就按最旧的挤掉(只影响"在看"的数, 累计不受影响) */
#define RL_VISITORS_MAX (1u << 22)   /* 四百万个访客封顶: 防有人刷随机 id 把文件和内存撑爆 */

static pthread_mutex_t g_mu = PTHREAD_MUTEX_INITIALIZER;
static bool g_loaded;
static uint64_t *g_set; static size_t g_cap, g_n;   /* 开放寻址哈希集, 0 = 空槽 */
static long g_pv;
static struct { uint64_t h; long t; } g_on[RL_ONLINE_MAX];

static uint64_t fnv(const char *s) { uint64_t h = 1469598103934665603ull; for (; *s; s++) { h ^= (uint8_t)*s; h *= 1099511628211ull; } return h ? h : 1; }

static bool set_add(uint64_t h) {   /* 新加进去 = true */
    if ((g_n + 1) * 2 > g_cap) {
        const size_t nc = g_cap ? g_cap * 2 : 1024; uint64_t *ns = calloc(nc, sizeof *ns);
        if (!ns) return false;
        for (size_t i = 0; i < g_cap; i++) if (g_set[i]) { size_t j = g_set[i] & (nc - 1); while (ns[j]) j = (j + 1) & (nc - 1); ns[j] = g_set[i]; }
        free(g_set); g_set = ns; g_cap = nc;
    }
    size_t j = h & (g_cap - 1);
    while (g_set[j]) { if (g_set[j] == h) return false; j = (j + 1) & (g_cap - 1); }
    g_set[j] = h; g_n++;
    return true;
}

static void path(char *out, size_t n, const char *leaf) { snprintf(out, n, "%.1000s/%s", tr_net_dir(), leaf); }

static void load(void) {
    char p[TR_PATH + 32]; size_t n = 0; char *t;
    path(p, sizeof p, "rl_visitors");
    if ((t = tr_slurp(p, &n))) { for (char *s = t; *s; ) { set_add(strtoull(s, NULL, 16)); s = strchr(s, '\n'); if (!s) break; s++; } free(t); }
    path(p, sizeof p, "rl_views");
    if ((t = tr_slurp(p, &n))) { g_pv = atol(t); free(t); }
    g_loaded = true;
}

static bool id_ok(const char *id) {
    const size_t L = strlen(id);
    if (L < 16 || L > 32) return false;
    for (size_t i = 0; i < L; i++) if (!((id[i] >= '0' && id[i] <= '9') || (id[i] >= 'a' && id[i] <= 'f'))) return false;
    return true;
}

void rl_visit(const char *id, bool first, ds4_buf *out) {
    const long now = (long)time(NULL);
    pthread_mutex_lock(&g_mu);
    if (!g_loaded) load();
    if (id_ok(id)) {
        const uint64_t h = fnv(id);
        char p[TR_PATH + 32];
        if (g_n < RL_VISITORS_MAX && set_add(h)) {
            path(p, sizeof p, "rl_visitors"); FILE *f = fopen(p, "a");
            if (f) { fprintf(f, "%016llx\n", (unsigned long long)h); fclose(f); }
        }
        if (first) {
            g_pv++;
            char tmp[TR_PATH + 48]; path(p, sizeof p, "rl_views"); snprintf(tmp, sizeof tmp, "%s.tmp", p);
            FILE *f = fopen(tmp, "w");
            if (f) { fprintf(f, "%ld\n", g_pv); if (fclose(f) == 0) rename(tmp, p); }
        }
        int slot = -1, old = 0;
        for (int i = 0; i < RL_ONLINE_MAX; i++) {
            if (g_on[i].h == h) { slot = i; break; }
            if (g_on[i].t < g_on[old].t) old = i;
        }
        if (slot < 0) slot = old;
        g_on[slot].h = h; g_on[slot].t = now;
    }
    int online = 0;
    for (int i = 0; i < RL_ONLINE_MAX; i++) if (g_on[i].h && now - g_on[i].t <= RL_ONLINE_S) online++;
    ds4_buf_printf(out, "\"visits\":{\"uv\":%zu,\"pv\":%ld,\"online\":%d}", g_n, g_pv, online);
    pthread_mutex_unlock(&g_mu);
}
