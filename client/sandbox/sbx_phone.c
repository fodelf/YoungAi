/* sbx_phone.c — 危险模式开关 + 云手机的生命周期(10-13, 方案稿 docs/assistant_phone.md §3/§4)。
 * 开关: ~/.ds4/studio/danger(0600, "ds4-studio-danger 1" + 一行 "phone 0|1"); 文件不存在 = 关。和 cloud/auth 同目录同写法。
 * 手机本体由 root 的小二进制 <仓库根>/ds4-phone 管(src/sandbox/phone/), 这里只会三句话: sudo -n ds4-phone start|stop|status。
 *   主进程不提权; sudoers 里那一行只放行这个二进制(scripts/phone_prepare_linux.sh 装)。start 要等 adbd(最多 90 s), 放在线程里, 状态先报 starting。
 * 内存门(和火狐同一条尺): MemAvailable − 手机硬顶 ≥ 3 GB 才起, 不够就不起、把差多少写进 err —— 模型子进程占着 100+ GB, 手机不许把机器推过红线。
 * 出错会怎样: macOS → supported=false(内核没有 binder); sudoers 没装 → prepared=false, err 指向准备脚本; 手机起不来 → state=error + ds4-phone 的最后一行输出。 */
#include "../assistant/asst_internal.h"
#include "young_paths.h"
#include <errno.h>
#include <fcntl.h>
#include <pwd.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

static char g_bin[ASST_PATH + 16], g_root[ASST_PATH], g_switch[ASST_PATH + 32];
static pthread_mutex_t g_mu = PTHREAD_MUTEX_INITIALIZER;
static char g_state[16] = "off", g_err[256];
static bool g_busy;                    /* 下载/准备/起/停线程在跑 */
static asst_phone_st g_cache; static time_t g_cache_t;
static char g_apps[4096];

static const char *home_dir(void) {
    const struct passwd *pw = getpwuid(getuid());
    return pw && pw->pw_dir ? pw->pw_dir : ".";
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

static const char *last_line(char *s) { size_t n = strlen(s); while (n && (s[n - 1] == '\n' || s[n - 1] == '\r')) s[--n] = 0; const char *l = strrchr(s, '\n'); return l ? l + 1 : s; }

#if !defined(__APPLE__) && !defined(_WIN32)
static int run_argv(char *const argv[], char *out, size_t n, void (*on_chunk)(const char *)) {
    if (out && n) out[0] = 0;
    int pfd[2]; if (pipe(pfd)) return -1;
    const pid_t pid = fork();
    if (pid < 0) { close(pfd[0]); close(pfd[1]); return -1; }
    if (pid == 0) {
        close(pfd[0]); dup2(pfd[1], 1); dup2(pfd[1], 2); close(pfd[1]);
        const int nul = open("/dev/null", 0); if (nul >= 0) { dup2(nul, 0); close(nul); }
        execvp(argv[0], argv); _exit(127);
    }
    close(pfd[1]);
    size_t L = 0; ssize_t k; char tmp[1024];
    while ((k = read(pfd[0], tmp, sizeof tmp - 1)) > 0) {
        tmp[k] = 0;
        if (on_chunk) on_chunk(tmp);
        if (out && n && L + (size_t)k < n - 1) { memcpy(out + L, tmp, (size_t)k); L += (size_t)k; }
    }
    if (out && n) out[L] = 0;
    close(pfd[0]);
    int st = 0; while (waitpid(pid, &st, 0) < 0 && errno == EINTR) {}
    return WIFEXITED(st) ? WEXITSTATUS(st) : -1;
}

static int run_bin_path(const char *bin, const char *cmd, char *out, size_t n) {
    char *const argv[] = { "sudo", "-n", (char *)bin, (char *)cmd, NULL };
    return run_argv(argv, out, n, NULL);
}

static int run_bin(const char *cmd, char *out, size_t n) { return run_bin_path(g_bin, cmd, out, n); }

static bool root_is_prepared(const char *root, const char *bin) {
    if (access(bin, X_OK) != 0) return false;
    char rootfs[ASST_PATH + 64]; snprintf(rootfs, sizeof rootfs, "%s/gguf/phone/rootfs/system/bin/init", root);
    if (access(rootfs, F_OK) != 0) return false;
    char out[2048];
    return run_bin_path(bin, "status", out, sizeof out) == 0 && out[0] == '{';
}

static void paths(void) {
    if (g_bin[0]) return;
    young_user_subpath("studio/danger", g_switch, sizeof g_switch);
    char cands[4][ASST_PATH]; int nc = 0;
    if (asst_repo[0]) snprintf(cands[nc++], ASST_PATH, "%s", asst_repo);
    char exe[ASST_PATH]; const ssize_t en = readlink("/proc/self/exe", exe, sizeof exe - 1);
    if (en > 0) {
        exe[en] = 0; char *sl = strrchr(exe, '/'); if (sl) *sl = 0;
        if (!asst_repo[0] || strcmp(exe, asst_repo)) snprintf(cands[nc++], ASST_PATH, "%s", exe);
    }
    snprintf(cands[nc++], ASST_PATH, "%.1000s/ds4-main", home_dir());
    snprintf(cands[nc++], ASST_PATH, "/opt/young");
    char bin[ASST_PATH + 16];
    for (int pass = 0; pass < 2; pass++) {
        for (int i = 0; i < nc; i++) {
            snprintf(bin, sizeof bin, "%s/young-phone", cands[i]);
            if (!(pass == 0 ? root_is_prepared(cands[i], bin) : access(bin, X_OK) == 0))
                snprintf(bin, sizeof bin, "%s/build/bin/young-phone", cands[i]);
            if (pass == 0 ? root_is_prepared(cands[i], bin) : access(bin, X_OK) == 0) {
                snprintf(g_root, sizeof g_root, "%s", cands[i]);
                snprintf(g_bin, sizeof g_bin, "%s", bin);
                return;
            }
        }
    }
    snprintf(g_root, sizeof g_root, "%s", asst_repo[0] ? asst_repo : ".");
    snprintf(g_bin, sizeof g_bin, "%s/young-phone", g_root);
}

static bool find_script(const char *name, char *out, size_t n) {
    const char *dirs[4] = { g_root, asst_repo, "/opt/young", NULL };
    char exe[ASST_PATH] = "";
    const ssize_t en = readlink("/proc/self/exe", exe, sizeof exe - 1);
    if (en > 0) { exe[en] = 0; char *sl = strrchr(exe, '/'); if (sl) *sl = 0; dirs[3] = exe; }
    for (int i = 0; i < 4; i++) {
        if (!dirs[i] || !dirs[i][0]) continue;
        if (snprintf(out, n, "%s/scripts/%s", dirs[i], name) < (int)n && access(out, R_OK) == 0) return true;
        if (snprintf(out, n, "%s/client/sandbox/scripts/%s", dirs[i], name) < (int)n && access(out, R_OK) == 0) return true;
    }
    return false;
}

static void pick_dl_dir(char *out, size_t n) {
    if (access(g_root, W_OK) == 0) snprintf(out, n, "%s/gguf/phone", g_root);
    else {
        char base[ASST_PATH + 16]; young_user_root(base, sizeof base); mkdir(base, 0700);
        snprintf(out, n, "%s/phone", base);
    }
}

static void dl_progress(const char *chunk) {
    char buf[1024]; snprintf(buf, sizeof buf, "%s", chunk);
    const char *line = NULL;
    for (char *p = buf; *p; p++) if (*p == '\r' || *p == '\n') *p = '\n';
    for (char *p = buf; *p; p++) if (*p != '\n' && (p == buf || p[-1] == '\n')) line = p;
    if (!line || !*line) return;
    char clean[220]; snprintf(clean, sizeof clean, "%s", line);
    clean[strcspn(clean, "\r\n")] = 0;
    if (!clean[0]) return;
    pthread_mutex_lock(&g_mu);
    snprintf(g_err, sizeof g_err, "%s", clean);
    g_cache_t = 0;
    pthread_mutex_unlock(&g_mu);
}

static long mem_avail_mb(void) {
    FILE *f = fopen("/proc/meminfo", "r"); if (!f) return -1;
    char line[256]; long kb = -1;
    while (fgets(line, sizeof line, f)) if (!strncmp(line, "MemAvailable:", 13)) { kb = strtol(line + 13, NULL, 10); break; }
    fclose(f); return kb < 0 ? -1 : kb / 1024;
}
#else
static void paths(void) {
    if (g_bin[0]) return;
    snprintf(g_root, sizeof g_root, "%s", asst_repo[0] ? asst_repo : ".");
    snprintf(g_bin, sizeof g_bin, "%s/young-phone", g_root);
    young_user_subpath("studio/danger", g_switch, sizeof g_switch);
}
static int run_bin(const char *cmd, char *out, size_t n) { (void)cmd; if (out && n) out[0] = 0; return -1; }
static long mem_avail_mb(void) { return -1; }
#endif

/* status 探针(ds4-phone status 的 JSON → 结构体); 1 s 缓存: 页面与守门都在问, 别每次都 fork sudo */
static void probe(asst_phone_st *st) {
    memset(st, 0, sizeof *st);
    snprintf(st->state, sizeof st->state, "%s", g_state); snprintf(st->err, sizeof st->err, "%s", g_err);
    st->enabled = switch_on();
    st->mem_avail_mb = mem_avail_mb();
    st->viewers = asst_phone_video_viewers();
#if defined(__APPLE__) || defined(_WIN32)
    snprintf(st->err, sizeof st->err, "only on Linux hosts (the kernel needs binder)");
    if (st->enabled) snprintf(st->state, sizeof st->state, "error");
    return;
#endif
    st->supported = access(g_bin, X_OK) == 0;
    st->can_enable = st->supported;
    if (!st->supported) {
        snprintf(st->err, sizeof st->err, "%s not built (make ds4-phone)", g_bin);
        if (st->enabled && !g_busy) snprintf(st->state, sizeof st->state, "error");
        return;
    }
    if (g_busy) {
        char out[2048]; long v = 0;
        if (run_bin("status", out, sizeof out) == 0 && out[0] == '{') {
            asst_jbool(out, "running", &st->running); asst_jbool(out, "adb", &st->adb);
            if (asst_jint(out, "pids", &v)) st->pids = (int)v;
            asst_jint(out, "mem_mb", &st->mem_mb); asst_jint(out, "cap_mb", &st->cap_mb);
        }
        return;
    }
    char out[4096]; const int rc = run_bin("status", out, sizeof out);
    char rootfs[ASST_PATH + 64]; snprintf(rootfs, sizeof rootfs, "%s/gguf/phone/rootfs/system/bin/init", g_root);
    const bool has_rootfs = access(rootfs, F_OK) == 0;
    if (rc != 0 || out[0] != '{') {
        snprintf(st->err, sizeof st->err, "%s", !has_rootfs ? "cloud phone image not downloaded yet" : "sudo -n ds4-phone status failed — run: sudo scripts/phone_prepare_linux.sh");
        if (st->enabled) snprintf(st->state, sizeof st->state, "error");
        return;
    }
    if (!has_rootfs) {
        snprintf(st->err, sizeof st->err, "cloud phone image not downloaded yet");
        if (st->enabled) snprintf(st->state, sizeof st->state, "error");
        return;
    }
    st->prepared = true;
    asst_jbool(out, "running", &st->running); asst_jbool(out, "adb", &st->adb);
    long v = 0;
    if (asst_jint(out, "pids", &v)) st->pids = (int)v;
    asst_jint(out, "mem_mb", &st->mem_mb); asst_jint(out, "peak_mb", &st->peak_mb); asst_jint(out, "cap_mb", &st->cap_mb); asst_jint(out, "uptime_s", &st->uptime_s);
    if (asst_jint(out, "width", &v)) st->width = (int)v;
    if (asst_jint(out, "height", &v)) st->height = (int)v;
    if (st->running && st->adb) { snprintf(g_state, sizeof g_state, "ready"); g_err[0] = 0; }
    else if (st->running) {
        if (st->uptime_s > 120) { snprintf(g_state, sizeof g_state, "error"); snprintf(g_err, sizeof g_err, "phone container started %ld s ago without adb (stuck); restart danger mode", st->uptime_s); }
        else snprintf(g_state, sizeof g_state, "starting");
    } else if (!strcmp(g_state, "ready")) { snprintf(g_state, sizeof g_state, "error"); snprintf(g_err, sizeof g_err, "the phone stopped by itself (see gguf/phone/phone.log)"); }
    else if (st->enabled && !strcmp(g_state, "off")) { snprintf(g_state, sizeof g_state, "error"); if (!g_err[0]) snprintf(g_err, sizeof g_err, "phone is not running; toggle danger mode to start"); }
    snprintf(st->state, sizeof st->state, "%s", g_state); snprintf(st->err, sizeof st->err, "%s", g_err);
}

void asst_phone_status(asst_phone_st *st) {
    paths();
    pthread_mutex_lock(&g_mu);
    const time_t now = time(NULL);
    if (now != g_cache_t) { probe(&g_cache); g_cache_t = now; }
    *st = g_cache;
    pthread_mutex_unlock(&g_mu);
}

bool asst_phone_on(void) { asst_phone_st st; asst_phone_status(&st); return st.enabled && !strcmp(st.state, "ready"); }

static void *stop_thread(void *arg) {
    (void)arg;
    char out[4096]; run_bin("stop", out, sizeof out);
    pthread_mutex_lock(&g_mu);
    snprintf(g_state, sizeof g_state, "off"); g_err[0] = 0; g_busy = false; g_cache_t = 0;
    pthread_mutex_unlock(&g_mu);
    return NULL;
}

static void spawn(void *(*fn)(void *)) { pthread_t th; pthread_create(&th, NULL, fn, NULL); pthread_detach(th); }

#if !defined(__APPLE__) && !defined(_WIN32)
static void finish_err(const char *msg) {
    pthread_mutex_lock(&g_mu);
    snprintf(g_state, sizeof g_state, "error"); snprintf(g_err, sizeof g_err, "%.250s", msg);
    g_busy = false; g_cache_t = 0;
    pthread_mutex_unlock(&g_mu);
}
#endif

static void *start_thread(void *arg) {
    (void)arg;
#if !defined(__APPLE__) && !defined(_WIN32)
    char rootfs[ASST_PATH + 64]; snprintf(rootfs, sizeof rootfs, "%s/gguf/phone/rootfs/system/bin/init", g_root);
    char dl[ASST_PATH + 64]; pick_dl_dir(dl, sizeof dl);
    char out[4096];
    if (access(rootfs, F_OK) != 0) {
        char fetch[ASST_PATH + 64];
        if (!find_script("phone_fetch_rootfs.sh", fetch, sizeof fetch)) { finish_err("scripts/phone_fetch_rootfs.sh missing"); return NULL; }
        pthread_mutex_lock(&g_mu);
        snprintf(g_state, sizeof g_state, "downloading");
        snprintf(g_err, sizeof g_err, "正在下载云手机镜像 (Android 13, ~640 MB) …");
        g_cache_t = 0;
        pthread_mutex_unlock(&g_mu);
        char *const fargv[] = { "bash", fetch, dl, NULL };
        if (run_argv(fargv, out, sizeof out, dl_progress) != 0) { finish_err(last_line(out)[0] ? last_line(out) : "download cloud phone failed"); return NULL; }
    }
    if (!switch_on()) { pthread_mutex_lock(&g_mu); snprintf(g_state, sizeof g_state, "off"); g_err[0] = 0; g_busy = false; g_cache_t = 0; pthread_mutex_unlock(&g_mu); return NULL; }
    if (!root_is_prepared(g_root, g_bin)) {
        char prep[ASST_PATH + 64];
        if (!find_script("phone_prepare_linux.sh", prep, sizeof prep)) { finish_err("scripts/phone_prepare_linux.sh missing"); return NULL; }
        pthread_mutex_lock(&g_mu);
        snprintf(g_state, sizeof g_state, "preparing");
        snprintf(g_err, sizeof g_err, "正在初始化云手机环境 (需要 root 权限) …");
        g_cache_t = 0;
        pthread_mutex_unlock(&g_mu);
        char *const sargv[] = { "sudo", "-n", "bash", prep, g_root, dl, NULL };
        int prc = run_argv(sargv, out, sizeof out, dl_progress);
        if (prc != 0 && (getenv("DISPLAY") || getenv("WAYLAND_DISPLAY")) && access("/usr/bin/pkexec", X_OK) == 0) {
            char *const pargv[] = { "pkexec", "bash", prep, g_root, dl, NULL };
            prc = run_argv(pargv, out, sizeof out, dl_progress);
        }
        if (prc != 0 || !root_is_prepared(g_root, g_bin)) {
            char msg[256]; snprintf(msg, sizeof msg, "镜像已就绪，请运行一次性初始化: sudo bash %.90s %.70s %.60s", prep, g_root, dl);
            finish_err(msg); return NULL;
        }
    }
    if (!switch_on()) { pthread_mutex_lock(&g_mu); snprintf(g_state, sizeof g_state, "off"); g_err[0] = 0; g_busy = false; g_cache_t = 0; pthread_mutex_unlock(&g_mu); return NULL; }
    const long avail = mem_avail_mb();
    if (avail >= 0 && avail - ASST_PHONE_MIN_CAP_MB < ASST_PHONE_MIN_AVAIL_MB) {
        char msg[256]; snprintf(msg, sizeof msg, "not enough free memory: %ld MB available, need %d MB", avail, ASST_PHONE_MIN_CAP_MB + ASST_PHONE_MIN_AVAIL_MB);
        finish_err(msg); return NULL;
    }
    pthread_mutex_lock(&g_mu); snprintf(g_state, sizeof g_state, "starting"); g_err[0] = 0; g_cache_t = 0; pthread_mutex_unlock(&g_mu);
    if (run_bin("status", out, sizeof out) == 0 && out[0] == '{') {
        bool running = false, adb = false; asst_jbool(out, "running", &running); asst_jbool(out, "adb", &adb);
        if (running && adb) {
            pthread_mutex_lock(&g_mu); snprintf(g_state, sizeof g_state, "ready"); g_err[0] = 0; g_busy = false; g_cache_t = 0; pthread_mutex_unlock(&g_mu);
            asst_phone_apps_refresh(); return NULL;
        }
        if (running && !adb) run_bin("stop", out, sizeof out);
    }
    const int rc = run_bin("start", out, sizeof out);
    if (!switch_on()) { run_bin("stop", out, sizeof out); pthread_mutex_lock(&g_mu); snprintf(g_state, sizeof g_state, "off"); g_err[0] = 0; g_busy = false; g_cache_t = 0; pthread_mutex_unlock(&g_mu); return NULL; }
    pthread_mutex_lock(&g_mu);
    if (rc == 0) { snprintf(g_state, sizeof g_state, "ready"); g_err[0] = 0; }
    else { snprintf(g_state, sizeof g_state, "error"); snprintf(g_err, sizeof g_err, "ds4-phone start failed(%d): %.200s", rc, last_line(out)); }
    g_busy = false; g_cache_t = 0;
    pthread_mutex_unlock(&g_mu);
    if (rc == 0) asst_phone_apps_refresh();
#endif
    return NULL;
}

bool asst_phone_enable(char *err, size_t errn) {
    asst_phone_st st; asst_phone_status(&st);
    if (!st.supported) { snprintf(err, errn, "%s", st.err); return false; }
    pthread_mutex_lock(&g_mu);
    if (g_busy) { pthread_mutex_unlock(&g_mu); snprintf(err, errn, "busy: %s", g_state); return false; }
    if (!switch_write(true, err, errn)) { pthread_mutex_unlock(&g_mu); return false; }
    if (st.prepared && st.running && st.adb) { snprintf(g_state, sizeof g_state, "ready"); g_err[0] = 0; g_cache_t = 0; pthread_mutex_unlock(&g_mu); asst_phone_apps_refresh(); return true; }
    if (st.prepared && st.mem_avail_mb >= 0 && st.mem_avail_mb - ASST_PHONE_MIN_CAP_MB < ASST_PHONE_MIN_AVAIL_MB) {
        snprintf(g_state, sizeof g_state, "error"); snprintf(g_err, sizeof g_err, "not enough free memory: %ld MB available, need %d MB (phone minimum cap %d + %d headroom)", st.mem_avail_mb, ASST_PHONE_MIN_CAP_MB + ASST_PHONE_MIN_AVAIL_MB, ASST_PHONE_MIN_CAP_MB, ASST_PHONE_MIN_AVAIL_MB);
        snprintf(err, errn, "%s", g_err); g_cache_t = 0; pthread_mutex_unlock(&g_mu); return false;
    }
    snprintf(g_state, sizeof g_state, "%s", st.prepared ? "starting" : "downloading");
    g_err[0] = 0; g_busy = true; g_cache_t = 0;
    pthread_mutex_unlock(&g_mu);
    spawn(start_thread);
    return true;
}

bool asst_phone_disable(char *err, size_t errn) {
    paths();
    asst_phone_st st; asst_phone_status(&st);
    pthread_mutex_lock(&g_mu);
    if (!switch_write(false, err, errn)) { pthread_mutex_unlock(&g_mu); return false; }
    if (g_busy) { pthread_mutex_unlock(&g_mu); return true; }
    if (!st.prepared || !st.running) { snprintf(g_state, sizeof g_state, "off"); g_err[0] = 0; g_cache_t = 0; pthread_mutex_unlock(&g_mu); return true; }
    snprintf(g_state, sizeof g_state, "stopping"); g_busy = true; g_cache_t = 0;
    pthread_mutex_unlock(&g_mu);
    spawn(stop_thread);
    return true;
}

void asst_phone_init(void) {
    paths();
    asst_phone_st st; asst_phone_status(&st);
    if (!st.supported) return;
    if (st.enabled) {
        if (st.prepared && st.running && st.adb) { pthread_mutex_lock(&g_mu); snprintf(g_state, sizeof g_state, "ready"); g_err[0] = 0; g_cache_t = 0; pthread_mutex_unlock(&g_mu); asst_phone_apps_refresh(); }
        else { char err[256]; asst_phone_enable(err, sizeof err); }
    } else if (st.prepared && st.running) { pthread_mutex_lock(&g_mu); g_busy = true; pthread_mutex_unlock(&g_mu); spawn(stop_thread); }
}

char *asst_phone_shell(const char *cmd, int timeout_ms, char *err, size_t errn) { return adb_shell(ASST_PHONE_IP, ASST_PHONE_PORT, cmd, timeout_ms, err, errn); }

bool asst_phone_screencap(ds4_buf *png, char *err, size_t errn) {
    /* 内存吃紧时 screencap 偶发回 0 字节(surfaceflinger 抓帧缓冲分配失败, 10-13 淘宝闪购 1.4 GB 时实撞): 隔 300 ms 再试一次, 两次都空才报错 */
    for (int attempt = 0; attempt < 2; attempt++) {
        png->len = 0;
        adb_conn c; if (!adb_connect(&c, ASST_PHONE_IP, ASST_PHONE_PORT, 15000, err, errn)) return false;
        const bool ok = adb_exec(&c, "screencap -p", NULL, 0, png, err, errn);
        adb_close(&c);
        if (!ok) return false;
        if (png->len >= 8 && !memcmp(png->ptr, "\x89PNG", 4)) return true;
        usleep(300000);
    }
    /* 两种原因都会这样, 分不出来就都说: 10-16 门 0 实撞微信密码页(FLAG_SECURE)回 0 字节, 旧文案只说"内存不够"把人往错的方向引。
     * 只写事实不写"去哪看": 这句也原样进模型的工具结果, 以前带着 "check Settings → danger mode memory", 模型去手机自己的设置里搜 danger/memory 搜了半小时(10-16 真模型门实撞) */
    snprintf(err, errn, "screencap returned no PNG (%zu bytes): the screen forbids capture (login/payment pages do) or the phone is short of memory; neither can be changed from inside the phone", png->len);
    return false;
}

bool asst_phone_install(const void *apk, size_t n, char *pkg, size_t pn, char *err, size_t errn) {
    pkg[0] = 0;
    char cmd[64]; snprintf(cmd, sizeof cmd, "cmd package install -S %zu", n);
    adb_conn c; ds4_buf out = {0};
    if (!adb_connect(&c, ASST_PHONE_IP, ASST_PHONE_PORT, 300000, err, errn)) return false;
    const bool ok = adb_exec(&c, cmd, apk, n, &out, err, errn);
    adb_close(&c);
    if (!ok) { ds4_buf_free(&out); return false; }
    if (!out.ptr || !strstr(out.ptr, "Success")) { snprintf(err, errn, "install: %.200s", out.ptr && out.len ? out.ptr : "(no output)"); ds4_buf_free(&out); return false; }
    ds4_buf_free(&out);
    /* 刚装的包名: pm 不回包名。用 dumpsys 里每个包的 lastUpdateTime 挑最新的那个(覆盖安装同样命中)。
     * ★不能看 /data/app★: adbd 跑在 shell 用户, 那个目录 Permission denied → 旧写法回空包名(10-17 装 12306 实撞;
     * 10-14 之前能用只因为手动 `adbprobe root` 过, 手机一重起就没了)。grep 只留两种行后它们严格交替, sed N 两行配对。 */
    char e2[256];
    asst_phone_apps_refresh();
    char *d = asst_phone_shell("dumpsys package packages | grep -E '^  Package \\[|lastUpdateTime=' | "
                               "sed -n 'N;s/^  Package \\[\\(.*\\)\\].*\\n *lastUpdateTime=\\(.*\\)$/\\2 \\1/p' | sort | tail -1 | sed 's/.* //'",
                               15000, e2, sizeof e2);
    if (d) { d[strcspn(d, "\r\n")] = 0; snprintf(pkg, pn, "%s", d); free(d); }
    return true;
}

/* 模型能 phone_open 的 app: 第三方全部 + 这几个系统 app(设置/文件/图库/联系人/浏览器壳) */
void asst_phone_apps_refresh(void) {
    char err[256]; char *r = asst_phone_shell("pm list packages -3 -e | sed s/package://", 15000, err, sizeof err);
    ds4_buf b = {0};
    ds4_buf_puts(&b, "com.android.settings,com.android.documentsui,com.android.gallery3d,com.android.contacts,org.chromium.webview_shell");
    if (r) { for (char *p = strtok(r, "\n"); p; p = strtok(NULL, "\n")) if (p[0] && strlen(p) < 120 && strspn(p, "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._") == strlen(p)) { ds4_buf_putc(&b, ','); ds4_buf_puts(&b, p); } free(r); }
    pthread_mutex_lock(&g_mu); snprintf(g_apps, sizeof g_apps, "%s", b.ptr ? b.ptr : ""); pthread_mutex_unlock(&g_mu);
    ds4_buf_free(&b);
}

const char *asst_phone_apps(void) { return g_apps; }

/* 一次只开一个 app(10-15 用户定: "内存精细控制, 一次只能打开一个 app"): 第三方包里除了要留的那个, 凡有进程的一律 am force-stop。
 * 为什么是 force-stop 不是 kill: force-stop 把包置成 stopped 态, 后台广播/推送拉不起它, 只有再被打开才活; kill 了它自己又回来。
 * keep = 包名: 开 app 之前先清场(内存先腾出来再起新的); keep = NULL: 留前台那个(dumpsys window displays 的 mFocusedApp), 接在点/滑/按键/打字的同一条 shell 后面跑, 一个来回。
 * 刚起的 app 放过 ASST_PHONE_APP_GRACE_S 秒(只在 keep = NULL 时): 页面点桌面图标 → input tap 12 ms 就回来, 新 app 还没拿到焦点, 不放过就把它当"后台"停掉(焦点还在桌面)。
 *   显式 open 没有这条: 目标明确, 别的不论年龄一律停(10-15 探针实撞: 刚开 A 又 open B, A 因"年轻"没被停, 两个一起活着)。
 *   年龄 = /proc/uptime − /proc/<主进程 pid>/stat 第 22 字段(启动时的 jiffies, 100 Hz); 主进程没了只剩 :子进程 = 残骸, 直接停。
 * 系统 app(设置/文件/图库…)不算: pm list -3 只列第三方, 内存都在第三方。回到桌面再动一下 = 第三方全停, 这正是"桌面 = 全关"。
 * 出错会怎样: dumpsys/pm 失败 → fg 为空或表为空 → 什么都不停, 不会误杀; 每条停掉的回一行 "stopped <包>", 调用方拿去告诉模型/页面。 */
#define ASST_PHONE_APP_GRACE_S 5
void asst_phone_one_app_sh(ds4_buf *b, const char *keep) {
    ds4_buf_puts(b, "fg=");
    if (keep) ds4_buf_puts(b, keep);
    /* 只读 displays 段(当前状态): 整个 dumpsys window 开头的 "LAST ANR" 段里有上次卡死时的 mFocusedApp, head -1 会取到它 ——
     * 10-16 实撞: 饿了么风控页 ANR 过一次之后, 每点一下微信, 前台都被认成饿了么, 微信自己被 force-stop, 模型 25 分钟在桌面和应用抽屉里打转 */
    else ds4_buf_puts(b, "$(dumpsys window displays 2>/dev/null | sed -nE 's/.*mFocusedApp=.* u0 ([A-Za-z0-9._]+)\\/.*/\\1/p' | head -1)");
    ds4_buf_printf(b, "; up=$(cut -d. -f1 /proc/uptime); for p in $(pm list packages -3 2>/dev/null | sed s/package://); do [ \"$p\" = \"$fg\" ] && continue; "
                      "m=$(pidof \"$p\" 2>/dev/null | cut -d' ' -f1); if [ -n \"$m\" ]; then st=$(cut -d' ' -f22 /proc/$m/stat 2>/dev/null); [ -n \"$st\" ] && [ $((up - st/100)) -lt %d ] && continue; "
                      "elif ! ps -A -o NAME 2>/dev/null | grep -q \"^$p:\"; then continue; fi; am force-stop \"$p\" >/dev/null 2>&1 && echo \"stopped $p\"; done; true", keep ? 0 : ASST_PHONE_APP_GRACE_S);
}

/* 开 app 的那条命令(工具 phone_open 与 REST /api/phone/open 同一份): 先清场, 再按 LAUNCHER 的 Activity 起(resolve 不到就 monkey)。
 * 为什么 am start -W: 等到窗口出来再回, 接着截图看到的就是它; 10-15 实撞: monkey -p 对抖音拉不起(焦点仍在桌面), resolve + am start 972 ms 到主界面。 */
void asst_phone_open_cmd(ds4_buf *b, const char *pkg) {
    asst_phone_one_app_sh(b, pkg);
    ds4_buf_printf(b, "; a=$(cmd package resolve-activity --brief %s 2>/dev/null | tail -1); [ -n \"$a\" ] && am start -W -n \"$a\" >/dev/null 2>&1 || monkey -p %s -c android.intent.category.LAUNCHER 1 >/dev/null 2>&1", pkg, pkg);
}
