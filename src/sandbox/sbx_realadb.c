/* sbx_realadb.c — 真手机的 adb 通道(11-30, 方案稿 docs/assistant_phone.md §3): 走外部 <仓库根>/gguf/phone/adbtools/adb,
 * 不再走手机里的 adbd 线协议(sbx_adb.c 只认 redroid 的 ro.adb.secure=0; Pixel 6a 真机是 ro.adb.secure=1, 握手收到 AUTH 就拒)。
 * 为什么用外部二进制: 无线配对(pair)与真机 RSA 认证只有它实现; 子进程只设内部 LD_LIBRARY_PATH 指向 gguf/phone/adbtools/lib, 不读任何 DS4_* 变量。
 * 外部 server 在 5037 端口常驻; 每次命令 fork 一个 adb 子进程, 新会话, 超时整组 SIGKILL, stdout/stderr 分开收:
 *   exec-out 不回 stdin —— 文本/截图/录屏走它; shell 喂 stdin 字节 —— 装 apk 走它(真机实撞: exec-out 的 stdin 不喂, shell 的喂)。
 * 手机是 Pixel 6a / Android 16 / 1080x2400。屏幕状态: wm size 的 Physical 给宽高; dumpsys window displays 给 mAwake/mScreenOnFully/isKeyguardShowing;
 *   dumpsys power 的 mWakefulness 是次要证据。真机实撞: 唤醒命令里必须带 svc power stayon true, 不带时秒级回 Dozing; 但无线调试的手机没插电,
 *   stayon 不持久 —— 所以每要画面/录屏之前先唤醒一次, 不指望一次唤醒永远有效。 */
#include "../assistant/asst_internal.h"
#include <errno.h>
#include <fcntl.h>
#include <poll.h>
#include <signal.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

#define RA_OUT_MAX (64u << 20)   /* 一条 exec-out 的输出上限: 截图 PNG ~1 MB, 录屏流按 callback 走 */
#define RA_ERR_MAX (16u << 10)   /* stderr 只收前 16 KB: 报错看头几句, 后面的堆栈帮不上 */
#define RA_TIMEOUT (-3)
#define RA_SPAWN (-1)
#define RA_STOP (-4)

typedef bool (*ra_sink)(const void *data, size_t n, void *ud);   /* false = 不要了(录屏看客走光) → 子进程杀 */

static char g_bin[ASST_PATH + 64], g_lib[ASST_PATH + 64];

static bool paths(void) {
    if (g_bin[0]) return true;
    snprintf(g_bin, sizeof g_bin, "%s/%s", asst_repo[0] ? asst_repo : ".", ASST_REALADB_BIN_REL);
    snprintf(g_lib, sizeof g_lib, "%s/%s", asst_repo[0] ? asst_repo : ".", ASST_REALADB_LIB_REL);
    return access(g_bin, X_OK) == 0 && access(g_lib, F_OK) == 0;
}

static bool sink_buf(const void *p, size_t n, void *ud) { ds4_buf *b = ud; if (b->len + n > RA_OUT_MAX) return false; ds4_buf_append(b, p, n); return true; }
static bool sink_nul(const void *p, size_t n, void *ud) { (void)p; (void)n; (void)ud; return true; }   /* 唤醒只认退出码, stdout 丢掉 */

/* 子进程环境: 只有一行 LD_LIBRARY_PATH(指向随包的 lib), 外加 PATH/HOME 的固定内部值 —— 不是配置, 是 adb 找 server 自己与 /dev/null 的底线 */
static void child(int in_fd, int out_fd, int err_fd, const char *argv[]) {
    setsid();
    const int nul = open("/dev/null", O_RDWR);
    dup2(in_fd >= 0 ? in_fd : nul, 0); dup2(out_fd, 1); dup2(err_fd, 2);
    long mx = sysconf(_SC_OPEN_MAX); if (mx < 0 || mx > 4096) mx = 4096;
    for (int fd = 3; fd < mx; fd++) close(fd);
    char e0[ASST_PATH + 64]; snprintf(e0, sizeof e0, "LD_LIBRARY_PATH=%s", g_lib);
    char *envp[] = { e0, "PATH=/usr/bin:/bin:/usr/sbin:/sbin", "HOME=/tmp", NULL };
    execve(g_bin, (char *const *)argv, envp);
    dprintf(2, "exec %s failed: %s\n", g_bin, strerror(errno));
    _exit(127);
}

/* 一条命令: fork → 收 stdout(给 sink) / stderr(err) / 喂 stdin(in) → 超时或 sink 不要了整组杀 */
static int run(const char *argv[], const void *in, size_t in_len, ra_sink sink, void *ud, ds4_buf *errbuf, int timeout_ms) {
    int po[2], pe[2], pi[2] = { -1, -1 };
    if (pipe(po) || pipe(pe)) return RA_SPAWN;
    if (in && pipe(pi)) { close(po[0]); close(po[1]); close(pe[0]); close(pe[1]); return RA_SPAWN; }
    const pid_t pid = fork();
    if (pid < 0) { close(po[0]); close(po[1]); close(pe[0]); close(pe[1]); if (in) { close(pi[0]); close(pi[1]); } return RA_SPAWN; }
    if (pid == 0) { child(in ? pi[0] : -1, po[1], pe[1], argv); }
    close(po[1]); close(pe[1]);
    if (in) close(pi[0]);
    bool in_open = in != NULL, early = false, timed = false; size_t sent = 0;
    if (in_open && !in_len) { close(pi[1]); in_open = false; }
    fcntl(pi[1], F_SETFL, O_NONBLOCK);
    const time_t deadline = time(NULL) + timeout_ms / 1000;
    char tmp[65536];
    for (;;) {
        struct pollfd pf[3] = { { po[0], POLLIN, 0 }, { pe[0], POLLIN, 0 }, { in_open ? pi[1] : -1, POLLOUT, 0 } };
        const int pr = poll(pf, in_open ? 3 : 2, 200);
        if (pr < 0 && errno != EINTR) break;
        if (in_open && (pf[2].revents & (POLLOUT | POLLERR | POLLHUP))) {
            const ssize_t w = write(pi[1], (const char *)in + sent, in_len - sent);
            if (w > 0) sent += (size_t)w;
            if ((w < 0 && errno != EAGAIN && errno != EINTR) || sent == in_len) { close(pi[1]); in_open = false; }
        }
        if (pf[0].revents & (POLLIN | POLLHUP | POLLERR)) {
            const ssize_t n = read(po[0], tmp, sizeof tmp);
            if (n == 0 || (n < 0 && errno != EINTR && errno != EAGAIN)) break;
            if (n > 0 && !sink(tmp, (size_t)n, ud)) { early = true; kill(-pid, SIGKILL); kill(pid, SIGKILL); break; }
        }
        if (pf[1].revents & (POLLIN | POLLHUP | POLLERR)) {
            const ssize_t n = read(pe[0], tmp, sizeof tmp);
            if (n > 0 && errbuf && errbuf->len < RA_ERR_MAX) ds4_buf_append(errbuf, tmp, (size_t)n);
        }
        if (time(NULL) >= deadline) { timed = true; kill(-pid, SIGKILL); kill(pid, SIGKILL); break; }
    }
    if (in_open) close(pi[1]);
    close(po[0]); close(pe[0]);
    int st = 0; while (waitpid(pid, &st, 0) < 0 && errno == EINTR) {}
    if (timed) return RA_TIMEOUT;
    if (early) return RA_STOP;
    return WIFEXITED(st) ? WEXITSTATUS(st) : 128 + (WIFSIGNALED(st) ? WTERMSIG(st) : 0);
}

/* 输出只有 stdout、没有 stdin: 文本/截图/录屏 */
static int exec_out(const char *serial, const char *cmd, ra_sink sink, void *ud, ds4_buf *err, int timeout_ms) {
    const char *argv[6] = { g_bin, "-s", serial, "exec-out", cmd, NULL };
    return run(argv, NULL, 0, sink, ud, err, timeout_ms);
}

/* 输出 stdout、stdin 喂字节: 装 apk 走这条 */
static int shell_in(const char *serial, const char *cmd, const void *in, size_t in_len, ra_sink sink, void *ud, ds4_buf *err, int timeout_ms) {
    const char *argv[6] = { g_bin, "-s", serial, "shell", cmd, NULL };
    return run(argv, in, in_len, sink, ud, err, timeout_ms);
}

/* 无 serial 的命令: devices / pair / connect(adb 自己选设备或只开 server 通道) */
static int no_serial(const char *argv[], ra_sink sink, void *ud, ds4_buf *err, int timeout_ms) {
    return run(argv, NULL, 0, sink, ud, err, timeout_ms);
}

/* 文本结果去尾换行; 退出码非 0 或超时 → NULL + err(给 stderr 的原文或"timeout") */
static char *text(const char *serial, const char *cmd, int timeout_ms, char *err, size_t errn) {
    ds4_buf out = {0}, se = {0};
    const int rc = exec_out(serial, cmd, sink_buf, &out, &se, timeout_ms);
    if (rc != 0) { snprintf(err, errn, "%s%s: %.600s", rc == RA_TIMEOUT ? "timeout " : "", cmd, se.ptr && se.len ? se.ptr : "(no stderr)"); ds4_buf_free(&out); ds4_buf_free(&se); return NULL; }
    ds4_buf_free(&se);
    while (out.len && (out.ptr[out.len - 1] == '\n' || out.ptr[out.len - 1] == '\r')) out.len--;
    return ds4_buf_take(&out);
}

static char *text_argv(const char *argv[], int timeout_ms, char *err, size_t errn) {
    ds4_buf out = {0}, se = {0};
    const int rc = no_serial(argv, sink_buf, &out, &se, timeout_ms);
    if (rc != 0) { snprintf(err, errn, "%s%s failed(%d): %.600s", rc == RA_TIMEOUT ? "timeout " : "", argv[0], rc, se.ptr && se.len ? se.ptr : "(no stderr)"); ds4_buf_free(&out); ds4_buf_free(&se); return NULL; }
    ds4_buf_free(&se);
    return ds4_buf_take(&out);
}

static const char *lastline(char *s) { size_t n = strlen(s); while (n && (s[n - 1] == '\n' || s[n - 1] == '\r')) s[--n] = 0; const char *l = strrchr(s, '\n'); return l ? l + 1 : s; }

/* ---- 设备表: serial / host / port ---- */
static void addr(const char *line, asst_phone_st *st) {
    const char *a = line; const char *e = strchr(a, ' '); if (!e) return;
    const size_t n = (size_t)(e - a); if (n >= sizeof st->serial) return;
    char tmp[64]; memcpy(tmp, a, n); tmp[n] = 0;
    const char *c = strrchr(tmp, ':');
    snprintf(st->serial, sizeof st->serial, "%s", tmp);
    st->port = 0; snprintf(st->host, sizeof st->host, "%s", tmp);
    if (c && c != tmp && c[1]) { const size_t hl = (size_t)(c - tmp); snprintf(st->host, sizeof st->host, "%.*s", (int)hl, tmp); st->port = atoi(c + 1); }
}

static bool devices(const char *out, asst_phone_st *st) {
    for (const char *line = out; line && *line; line = strchr(line, '\n') ? strchr(line, '\n') + 1 : NULL) {
        if (!strncmp(line, "List of devices", 15)) continue;
        const char *d = strstr(line, "device");   /* "device product" 是连接; "device:bluejay" 只是长表里的字段, 也只在连接行里 */
        const char *eol = strchr(line, '\n');
        if (!d || (eol && d >= eol)) continue;
        const char *s = strstr(line, " unauthorized"), *o = strstr(line, " offline");
        if (s || o || strstr(line, " unavailable")) { snprintf(st->err, sizeof st->err, "device is %s (not connected): %.300s", s ? "unauthorized" : o ? "offline" : "unavailable", line); return false; }
        addr(line, st); st->connected = true; return true;   /* 第一台 device: 这台机器只认一台真手机 */
    }
    return false;
}

/* ---- 屏幕: wm size + window 状态 ---- */
static void screen_state(const char *out, asst_phone_st *st) {
    const char *p = strstr(out, "Physical size:");
    int w, h; if (p && sscanf(p + 14, "%dx%d", &w, &h) == 2 && w > 0 && h > 0) { st->width = w; st->height = h; }
    st->awake = strstr(out, "mScreenOnFully=true") != NULL && strstr(out, "mAwake=true") != NULL;
    st->keyguard = strstr(out, "isKeyguardShowing=true") != NULL;
}

#define RA_SCREEN_CMD "wm size; dumpsys window displays | grep -m1 -E 'mAwake|mScreenOnFully|isKeyguardShowing'; dumpsys power | grep -m1 -E 'mWakefulness'"

/* ---- 探针: 外部二进制/libs 在不在、server 在不在、哪台设备、宽高/唤醒/keyguard ---- */
void asst_realadb_probe(asst_phone_st *st) {
    memset(st, 0, sizeof *st); st->width = ASST_PHONE_W_DEFAULT; st->height = ASST_PHONE_H_DEFAULT;
    st->supported = paths(); st->prepared = st->supported;
    if (!st->supported) { snprintf(st->err, sizeof st->err, "external adb missing: %s/" ASST_REALADB_BIN_REL " or lib " ASST_REALADB_LIB_REL " (needs gguf/phone/adbtools)", asst_repo[0] ? asst_repo : "."); return; }
    char e[256]; const char *argv[] = { g_bin, "devices", "-l", NULL };
    char *d = text_argv(argv, 8000, e, sizeof e);
    st->server = d != NULL;   /* adb client 没 server 时自己拉一个; 拉不起来这里就没有设备表 */
    if (!d) { snprintf(st->err, sizeof st->err, "%.300s", e); return; }
    st->connected = devices(d, st);
    if (!st->connected) { snprintf(st->err, sizeof st->err, "%s", st->err[0] ? st->err : "no real phone connected: run adb pair <host>:<pairport> <code>, then connect"); free(d); return; }
    char es[256]; char *s = text(st->serial, RA_SCREEN_CMD, 8000, es, sizeof es);
    screen_state(s, st);
    if (!s) { snprintf(st->err, sizeof st->err, "%.300s", es); free(d); return; }   /* 设备连着但 dumpsys 读不动: 状态报 error, 不是 sleeping */
    free(d); free(s);
}

/* ---- 唤醒: 真机实撞的完整序列(不带 stayon 秒级回 Dozing; 无线调试没插电, 所以画面/录屏前再唤) ---- */
#define RA_WAKE_CMD "input keyevent 224; wm dismiss-keyguard; settings put system screen_off_timeout 3600000; svc power stayon true; sleep 1" /* 224 = KEYCODE_WAKEUP; 82 = KEYCODE_MENU 会按功能键并在 Pixel 上开 app 的 overflow 侧窗(12-15 实撞: 每次要画面时 WhatsApp 菜单被按开) */
bool asst_realadb_wake(const char *serial, char *err, size_t errn) {
    ds4_buf se = {0};
    const int rc = exec_out(serial, RA_WAKE_CMD, sink_nul, NULL, &se, 12000);   /* 唤醒只关心退出码, stdout 丢掉 */
    if (rc != 0) { snprintf(err, errn, "%s wake failed(%d): %.400s", rc == RA_TIMEOUT ? "timeout" : "adb", rc, se.ptr && se.len ? se.ptr : "(no stderr)"); ds4_buf_free(&se); return false; }
    ds4_buf_free(&se); return true;
}

/* ---- 无线配对/连接 ---- */
bool asst_realadb_pair(const char *host, int pairport, const char *code, char *err, size_t errn) {
    char hp[128]; snprintf(hp, sizeof hp, "%s:%d", host, pairport);
    const char *argv[] = { g_bin, "pair", hp, code, NULL };
    char *out = text_argv(argv, 30000, err, errn);
    if (!out) return false;
    const bool ok = strstr(out, "paired") || strstr(out, "Successfully");   /* 只认成功字, 不认"failed" */
    if (!ok) { snprintf(err, errn, "%.400s", lastline(out)); free(out); return false; }
    free(out); return true;
}

bool asst_realadb_connect(const char *host, int port, char *err, size_t errn) {
    char hp[128]; snprintf(hp, sizeof hp, "%s:%d", host, port);
    const char *argv[] = { g_bin, "connect", hp, NULL };
    char *out = text_argv(argv, 30000, err, errn);
    if (!out) return false;
    const bool ok = strstr(out, "connected") || strstr(out, "already");
    if (!ok) { snprintf(err, errn, "%.400s", lastline(out)); free(out); return false; }
    free(out); return true;
}

/* ---- 文本: 一条 exec-out, 输出 malloc; 失败 NULL + err ---- */
char *asst_realadb_shell(const char *serial, const char *cmd, int timeout_ms, char *err, size_t errn) {
    return text(serial, cmd, timeout_ms, err, errn);
}

/* ---- 截图: PNG 原样; 真机实撞屏幕锁着时 screencap 也出 1080x2400 PNG, 像素全黑(是屏幕状态, 不是抓图失败) ---- */
bool asst_realadb_screencap(const char *serial, ds4_buf *png, char *err, size_t errn) {
    for (int attempt = 0; attempt < 2; attempt++) {   /* 内存紧时 screencap 偶发 0 字节: 隔 300 ms 再试一次 */
        png->len = 0; ds4_buf se = {0};
        const int rc = exec_out(serial, RA_WAKE_CMD "; screencap -p", sink_buf, png, &se, 15000);   /* 真机不插电: 不先唤的 screencap 拿到的是几秒内已 Dozing 的黑 PNG(10-13/11-30 实撞) */
        if (rc != 0 || png->len < 8 || memcmp(png->ptr, "\x89PNG", 4)) {
            if (rc != 0) snprintf(err, errn, "screencap failed(%d): %.300s", rc, se.ptr && se.len ? se.ptr : lastline(""));
            ds4_buf_free(&se); usleep(300000); continue;
        }
        ds4_buf_free(&se); return true;
    }
    snprintf(err, errn, "screencap returned no PNG (%zu bytes): screen forbids capture or phone is short of memory", png->len);
    return false;
}

/* ---- 录屏: screenrecord 的 H.264 Annex-B 裸流, callback 逐包; 唤醒与录屏同一个 exec-out ——
 * 真机实撞: 分开跑时唤醒后秒级回 Dozing, screenrecord 回 UNASSIGNED_LAYER_STACK(64 字节 stderr); 合在一起就出 713 字节流 */
bool asst_realadb_record(const char *serial, int w, int h, int bitrate, int time_limit_s, ra_sink sink, void *ud, char *err, size_t errn) {
    char cmd[256]; snprintf(cmd, sizeof cmd, "%s; screenrecord --output-format=h264 --size %dx%d --bit-rate %d --time-limit %d -", RA_WAKE_CMD, w, h, bitrate, time_limit_s);
    ds4_buf se = {0}; const int rc = exec_out(serial, cmd, sink, ud, &se, (time_limit_s + 10) * 1000);
    if (rc != 0) { snprintf(err, errn, "%s screenrecord failed(%d): %.300s", rc == RA_STOP ? "stopped" : rc == RA_TIMEOUT ? "timeout" : "adb", rc, se.ptr && se.len ? se.ptr : lastline("")); ds4_buf_free(&se); return false; }
    ds4_buf_free(&se); return true;
}

/* ---- 装 apk: shell 喂 stdin 字节(cmd package install -S n), 成功后按 dumpsys 每个包 lastUpdateTime 挑最新包名 ---- */
bool asst_realadb_install(const char *serial, const void *apk, size_t n, char *pkg, size_t pn, char *err, size_t errn) {
    pkg[0] = 0; char cmd[64]; snprintf(cmd, sizeof cmd, "cmd package install -S %zu", n);
    ds4_buf out = {0}, se = {0};
    const int rc = shell_in(serial, cmd, apk, n, sink_buf, &out, &se, 300000);
    if (rc != 0) { snprintf(err, errn, "install failed(%s): %.300s", rc == RA_TIMEOUT ? "timeout" : "adb", se.ptr && se.len ? se.ptr : "(no stderr)"); ds4_buf_free(&out); ds4_buf_free(&se); return false; }
    if (!out.ptr || !strstr(out.ptr, "Success")) { snprintf(err, errn, "install: %.200s", out.ptr && out.len ? out.ptr : "(no output)"); ds4_buf_free(&out); ds4_buf_free(&se); return false; }
    ds4_buf_free(&out); ds4_buf_free(&se);
    /* 刚装的包名: pm 不回包名。dumpsys 每个包 lastUpdateTime 挑最新的; 覆盖安装同样命中(看 /data/app 在 shell 用户 Permission denied, 旧写法空包名实撞) */
    char e2[256]; char *d = asst_realadb_shell(serial, "dumpsys package packages | grep -E '^  Package \\[|lastUpdateTime=' | sed -n 'N;s/^  Package \\[\\(.*\\)\\].*\\n *lastUpdateTime=\\(.*\\)$/\\2 \\1/p' | sort | tail -1 | sed 's/.* //'", 15000, e2, sizeof e2);
    if (d) { d[strcspn(d, "\r\n")] = 0; snprintf(pkg, pn, "%s", d); free(d); }
    return true;
}
