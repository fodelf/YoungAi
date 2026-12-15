/* sbx_phone.c — 危险模式开关(~/.ds4/studio/danger) + 真手机(11-30, 方案稿 docs/assistant_phone.md §3/§4)。
 * 开关文件: ~/.ds4/studio/danger(0600, "ds4-studio-danger 1" + 一行 "phone 0|1"); 不存在 = 关。和 cloud/auth 同目录同写法。
 * 手机本体不再由 root 的 ds4-phone 管: 一台已连接的真 Pixel 6a(Android 16, 1080x2400), 经外部 adb 无线调试驱动(sbx_realadb.c)。
 *   ★不写 ds4-phone, 不做 sudo, 不做虚拟手机的内存门★: 真机不在本机内存里; 开关只决定"模型能不能在它上面动手"。
 * 状态: off(开关关) / disconnected(没设备) / sleeping(屏幕没醒) / locked(secure keyguard 锁着) / ready(醒着且没锁) / error(外部 adb 缺失或 dumpsys 读不动)。
 *   on = ready: 工具表与录屏都只在 ready 时进; 锁着或睡着时页面/模型看到状态, 不给动手也不给画面。
 * 唤醒: 真机实撞必须带 svc power stayon true, 但无线调试没插电 → stayon 不持久; 每次要画面/录屏之前再唤醒一次(asst_realadb_wake)。
 * 出错会怎样: 外部二进制/libs 缺 → supported=false, err 指向 gguf/phone/adbtools; 没设备 → 提示 pair/connect; dumpsys 读不动 → error。 */
#include "../assistant/asst_internal.h"
#include <errno.h>
#include <pwd.h>
#include <sys/stat.h>
#include <unistd.h>

static char g_switch[ASST_PATH + 32];
static pthread_mutex_t g_mu = PTHREAD_MUTEX_INITIALIZER;
static asst_phone_st g_cache; static time_t g_cache_t;
static char g_apps[4096];

static void paths(void) {
    if (g_switch[0]) return;
    const struct passwd *pw = getpwuid(getuid());
    snprintf(g_switch, sizeof g_switch, "%.1000s/.ds4/studio/danger", pw && pw->pw_dir ? pw->pw_dir : ".");
}

static bool switch_on(void) {
    FILE *f = fopen(g_switch, "r"); if (!f) return false;
    char line[128]; bool on = false; int v;
    while (fgets(line, sizeof line, f)) if (sscanf(line, "phone %d", &v) == 1) on = v != 0;
    fclose(f); return on;
}

static bool switch_write(bool on, char *err, size_t errn) {
    char dir[ASST_PATH + 32]; snprintf(dir, sizeof dir, "%s", g_switch); char *sl = strrchr(dir, '/'); if (sl) *sl = 0;
    mkdir(dir, 0700);
    char body[64]; snprintf(body, sizeof body, "ds4-studio-danger 1\nphone %d\n", on ? 1 : 0);
    if (!asst_write_file(g_switch, body, strlen(body), 0600)) { snprintf(err, errn, "cannot write %s", g_switch); return false; }
    return true;
}

/* 状态: realadb 探针给设备/宽高/唤醒/keyguard; 开关与本进程的"开"决定 off 与 on */
static void probe(asst_phone_st *st) {
    memset(st, 0, sizeof *st);
    asst_realadb_probe(st);   /* 探针自己会 memset: 开关值必须写在它之后, 否则被清成 false */
    st->enabled = switch_on();
    st->viewers = asst_phone_video_viewers();
#ifdef __APPLE__
    snprintf(st->err, sizeof st->err, "real phone adb is only wired on Linux hosts (gguf/phone/adbtools)"); st->supported = false; return;
#endif
    if (!st->supported) { snprintf(st->state, sizeof st->state, "%s", st->enabled ? "error" : "off"); return; }
    if (!st->enabled) snprintf(st->state, sizeof st->state, "off");
    else if (!st->connected) snprintf(st->state, sizeof st->state, "disconnected");
    else if (!st->awake) snprintf(st->state, sizeof st->state, "sleeping");
    else if (st->keyguard) snprintf(st->state, sizeof st->state, "locked");
    else snprintf(st->state, sizeof st->state, "ready");
}

void asst_phone_status(asst_phone_st *st) {
    paths(); pthread_mutex_lock(&g_mu);
    const time_t now = time(NULL);
    if (now != g_cache_t) { probe(&g_cache); g_cache_t = now; }
    *st = g_cache; pthread_mutex_unlock(&g_mu);
}

bool asst_phone_on(void) { asst_phone_st st; asst_phone_status(&st); return st.enabled && !strcmp(st.state, "ready"); }

/* 配对/连接/唤醒之后让 1 s 缓存失效: 下一次 status 立刻是真相 */
void asst_phone_refresh(void) { pthread_mutex_lock(&g_mu); g_cache_t = 0; pthread_mutex_unlock(&g_mu); }

/* 开关开 = 只写 danger + 连着的手机唤醒一次; 没设备照样写开关(状态 disconnected, 页面可用 session 连), 不做 sudo/内存门 */
bool asst_phone_enable(char *err, size_t errn) {
    paths(); asst_phone_st st; asst_phone_status(&st);
    pthread_mutex_lock(&g_mu);
    if (!st.supported) { snprintf(err, errn, "%s", st.err); pthread_mutex_unlock(&g_mu); return false; }
    if (!switch_write(true, err, errn)) { pthread_mutex_unlock(&g_mu); return false; }
    if (st.connected) { char e[256]; if (!asst_realadb_wake(st.serial, e, sizeof e)) { snprintf(err, errn, "%s", e); } }
    g_cache_t = 0; pthread_mutex_unlock(&g_mu);
    asst_phone_apps_refresh();
    return true;
}

bool asst_phone_disable(char *err, size_t errn) { paths(); return switch_write(false, err, errn); }

/* ds4-train 起时: 开关开着且手机连着 → 唤醒 + 刷新 app 表; 没连/关着都不动 */
void asst_phone_init(void) {
    paths(); asst_phone_st st; asst_phone_status(&st);
    if (!st.supported || !st.enabled || !st.connected) return;
    char e[256]; asst_realadb_wake(st.serial, e, sizeof e);
    g_cache_t = 0; asst_phone_apps_refresh();
}

/* 文本命令: 真手机 exec-out(不回 stdin, 文本/UI 命令都够) */
char *asst_phone_shell(const char *cmd, int timeout_ms, char *err, size_t errn) {
    asst_phone_st st; asst_phone_status(&st);
    if (!st.connected || !st.serial[0]) { snprintf(err, errn, "no real phone connected"); return NULL; }
    return asst_realadb_shell(st.serial, cmd, timeout_ms, err, errn);
}

bool asst_phone_screencap(ds4_buf *png, char *err, size_t errn) {
    asst_phone_st st; asst_phone_status(&st);
    if (!st.connected || !st.serial[0]) { snprintf(err, errn, "no real phone connected"); return false; }
    /* 内存紧时 screencap 偶发 0 字节(surfaceflinger 抓帧缓冲分配失败): 隔 300 ms 再试一次, 两次都空才报错 */
    return asst_realadb_screencap(st.serial, png, err, errn);
}

bool asst_phone_install(const void *apk, size_t n, char *pkg, size_t pn, char *err, size_t errn) {
    asst_phone_st st; asst_phone_status(&st);
    if (!st.connected || !st.serial[0]) { snprintf(err, errn, "no real phone connected"); return false; }
    const bool ok = asst_realadb_install(st.serial, apk, n, pkg, pn, err, errn);
    if (ok) asst_phone_apps_refresh();
    return ok;
}

/* 模型能 phone_open 的 app: 第三方全部 + 这几个系统 app(设置/文件/图库/联系人/浏览器壳) */
void asst_phone_apps_refresh(void) {
    asst_phone_st st; asst_phone_status(&st);
    if (!st.connected || !st.serial[0]) return;
    char err[256]; char *r = asst_realadb_shell(st.serial, "pm list packages -3 -e | sed s/package://", 15000, err, sizeof err);
    ds4_buf b = {0};
    ds4_buf_puts(&b, "com.android.settings,com.android.documentsui,com.android.gallery3d,com.android.contacts,org.chromium.webview_shell");
    if (r) { for (char *p = strtok(r, "\n"); p; p = strtok(NULL, "\n")) if (p[0] && strlen(p) < 120 && strspn(p, "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._") == strlen(p)) { ds4_buf_putc(&b, ','); ds4_buf_puts(&b, p); } free(r); }
    pthread_mutex_lock(&g_mu); snprintf(g_apps, sizeof g_apps, "%s", b.ptr ? b.ptr : ""); pthread_mutex_unlock(&g_mu);
    ds4_buf_free(&b);
}

const char *asst_phone_apps(void) { pthread_mutex_lock(&g_mu); const char *a = g_apps; pthread_mutex_unlock(&g_mu); return a; }

/* 一次只开一个 app(10-15 用户定: "内存精细控制, 一次只能打开一个 app"): 第三方包里除了要留的那个, 凡有进程的一律 am force-stop。
 * 为什么是 force-stop 不是 kill: 置成 stopped 态, 后台广播/推送拉不起; kill 了它自己又回来。keep = 包名: 开 app 前先清场; keep = NULL: 留前台(dumpsys window displays 的 mFocusedApp)。
 * 刚起的 app 放过 ASST_PHONE_APP_GRACE_S 秒(keep=NULL 时): 页面点桌面图标 → input tap 12 ms 就回来, 新 app 还没拿到焦点, 不放过就把"刚开"当后台停掉。
 *   显式 open 没有这条: 目标明确, 别的不论年龄一律停。年龄 = /proc/uptime − /proc/<主进程 pid>/stat 第 22 字段(jiffies 100 Hz); 没了只剩 :子进程 = 残骸直接停。
 * 系统 app 不算: pm list -3 只列第三方。回到桌面再动一下 = 第三方全停, 这正是"桌面 = 全关"。 */
#define ASST_PHONE_APP_GRACE_S 5
void asst_phone_one_app_sh(ds4_buf *b, const char *keep) {
    ds4_buf_puts(b, "fg=");
    if (keep) ds4_buf_puts(b, keep);
    /* 只读 displays 段(当前状态): 整个 dumpsys window 开头的 LAST ANR 段里有上次卡死时的 mFocusedApp, head -1 会取到它(10-16 实撞) */
    else ds4_buf_puts(b, "$(dumpsys window displays 2>/dev/null | sed -nE 's/.*mFocusedApp=.* u0 ([A-Za-z0-9._]+)\\/.*/\\1/p' | head -1)");
    ds4_buf_printf(b, "; up=$(cut -d. -f1 /proc/uptime); for p in $(pm list packages -3 2>/dev/null | sed s/package://); do [ \"$p\" = \"$fg\" ] && continue; "
                      "m=$(pidof \"$p\" 2>/dev/null | cut -d' ' -f1); if [ -n \"$m\" ]; then st=$(cut -d' ' -f22 /proc/$m/stat 2>/dev/null); [ -n \"$st\" ] && [ $((up - st/100)) -lt %d ] && continue; "
                      "elif ! ps -A -o NAME 2>/dev/null | grep -q \"^$p:\"; then continue; fi; am force-stop \"$p\" >/dev/null 2>&1 && echo \"stopped $p\"; done; true", keep ? 0 : ASST_PHONE_APP_GRACE_S);
}

/* 开 app 的那条命令(工具 phone_open 与 REST /api/phone/open 同一份): 先清场, 再按 LAUNCHER 的 Activity 起(resolve 不到就 monkey)。 */
void asst_phone_open_cmd(ds4_buf *b, const char *pkg) {
    asst_phone_one_app_sh(b, pkg);
    ds4_buf_printf(b, "; a=$(cmd package resolve-activity --brief %s 2>/dev/null | tail -1); [ -n \"$a\" ] && am start -W -n \"$a\" >/dev/null 2>&1 || monkey -p %s -c android.intent.category.LAUNCHER 1 >/dev/null 2>&1", pkg, pkg);
}
