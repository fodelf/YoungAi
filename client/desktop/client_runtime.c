/* client_runtime.c — 桌面客户端运行时目录同步与托管引擎进程生命周期(对齐主流桌面 AI 应用惯例):
 *   1. 启动/升级时校验版本指纹(.engine_ver = version|bundle|size|ino|mtime)与运行中进程路径,
 *      自动优雅终止旧版/残留的 ds4-server 与 ds4-train (SIGTERM → 4s → SIGKILL)。
 *   2. 强制将运行时目录下的应用资产(可执行文件、metal、web、skills、scripts)软链到当前安装包,
 *      覆盖历史残留实体文件/目录; 绝不触碰 gguf 等用户数据目录。
 *   3. 退出托管模式(owned=true)时一并清理本机 ds4-server, 避免后台长期占满显存/内存;
 *      远程连接(owned=false)与服务器 CLI 独立运行的 ds4-train 不受影响。 */
#include "client_internal.h"
#include "client_update.h"
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
bool ds4_os_prepare_runtime_root(const char *app_root, const char *data_dir,
                                 char *out, size_t n, char *err, size_t en) {
    (void)data_dir;
    if (err && en) err[0] = '\0';
    if (!app_root || !app_root[0] || !out || n == 0) {
        if (err && en) snprintf(err, en, "无效的工作台路径");
        return false;
    }
    return snprintf(out, n, "%s", app_root) < (int)n;
}
void ds4_runtime_stop_model_server(const char *app_root, const char *run_root) {
    (void)app_root; (void)run_root; /* Windows 由 Job Object 管理子进程树, NSIS 升级/卸载时清理 */
}
#else
#ifdef __APPLE__
#include <libproc.h>
#endif
#include <dirent.h>
#include <errno.h>
#include <signal.h>
#include <sys/stat.h>
#include <unistd.h>

static bool dir_create_one(const char *path) {
    return mkdir(path, 0755) == 0 || errno == EEXIST;
}

static bool remove_entry_tree(const char *path) {
    struct stat st;
    if (lstat(path, &st) != 0) return true;
    if (!S_ISDIR(st.st_mode)) return unlink(path) == 0;
    DIR *d = opendir(path);
    if (!d) return false;
    struct dirent *de;
    bool ok = true;
    while ((de = readdir(d)) != NULL) {
        if (!strcmp(de->d_name, ".") || !strcmp(de->d_name, "..")) continue;
        char child[DS4_CLIENT_PATH + 260];
        if (snprintf(child, sizeof child, "%s/%s", path, de->d_name) >= (int)sizeof child ||
            !remove_entry_tree(child)) ok = false;
    }
    closedir(d);
    return ok && rmdir(path) == 0;
}

static bool link_runtime_entry(const char *src, const char *dst) {
    struct stat st, lst;
    if (stat(src, &st) != 0) return true;
    if (lstat(dst, &lst) == 0) {
        if (S_ISDIR(lst.st_mode)) {
            if (!remove_entry_tree(dst)) return false;
        } else if (unlink(dst) != 0) {
            return false;
        }
    }
    return symlink(src, dst) == 0;
}

static bool is_managed_bundle(const char *canon) {
    return strstr(canon, ".app/Contents/") != NULL || !strcmp(canon, "/opt/young");
}

static bool exe_base_is(const char *path, const char *name) {
    const char *sl = strrchr(path, '/');
    return strcmp(sl ? sl + 1 : path, name) == 0;
}

static void stop_pids_graceful(const pid_t *pids, int n) {
    for (int i = 0; i < n; i++) kill(pids[i], SIGTERM);
    for (int t = 0; t < 80 && n > 0; t++) {
        int alive = 0;
        for (int i = 0; i < n; i++) if (kill(pids[i], 0) == 0) alive++;
        if (!alive) return;
        ds4_os_sleep_ms(50);
    }
    for (int i = 0; i < n; i++) if (kill(pids[i], 0) == 0) kill(pids[i], SIGKILL);
    for (int t = 0; t < 20 && n > 0; t++) {
        int alive = 0;
        for (int i = 0; i < n; i++) if (kill(pids[i], 0) == 0) alive++;
        if (!alive) break;
        ds4_os_sleep_ms(50);
    }
}

static bool path_starts_with(const char *path, const char *prefix) {
    if (!prefix || !prefix[0]) return false;
    size_t len = strlen(prefix);
    if (strncmp(path, prefix, len) != 0) return false;
    return prefix[len - 1] == '/' || path[len] == '/' || path[len] == '\0';
}

static int collect_matching_pids(const char *const *names, int n_names,
                                 bool (*pred)(const char *path, const char *name, void *ud),
                                 void *ud, pid_t *out, int max_out) {
    pid_t me = getpid();
    int n_out = 0;
#ifdef __APPLE__
    int n_all = proc_listpids(PROC_ALL_PIDS, 0, NULL, 0);
    if (n_all <= 0) return 0;
    int cap = n_all + 64;
    pid_t *pids = malloc((size_t)cap * sizeof(pid_t));
    if (!pids) return 0;
    int bytes = proc_listpids(PROC_ALL_PIDS, 0, pids, cap * (int)sizeof(pid_t));
    int count = bytes > 0 ? bytes / (int)sizeof(pid_t) : 0;
    for (int i = 0; i < count && n_out < max_out; i++) {
        pid_t p = pids[i];
        if (p <= 0 || p == me) continue;
        char path[PROC_PIDPATHINFO_MAXSIZE];
        if (proc_pidpath(p, path, sizeof path) <= 0) continue;
        for (int k = 0; k < n_names; k++) {
            if (exe_base_is(path, names[k]) && pred(path, names[k], ud)) {
                out[n_out++] = p;
                break;
            }
        }
    }
    free(pids);
#elif defined(__linux__)
    DIR *d = opendir("/proc");
    if (!d) return 0;
    struct dirent *de;
    while ((de = readdir(d)) != NULL && n_out < max_out) {
        if (de->d_name[0] < '0' || de->d_name[0] > '9') continue;
        pid_t p = (pid_t)atoi(de->d_name);
        if (p <= 0 || p == me) continue;
        char lk[64], path[DS4_CLIENT_PATH + 64];
        snprintf(lk, sizeof lk, "/proc/%d/exe", (int)p);
        ssize_t r = readlink(lk, path, sizeof path - 1);
        if (r <= 0) continue;
        path[r] = '\0';
        char *del = strstr(path, " (deleted)");
        if (del) *del = '\0';
        for (int k = 0; k < n_names; k++) {
            if (exe_base_is(path, names[k]) && pred(path, names[k], ud)) {
                out[n_out++] = p;
                break;
            }
        }
    }
    closedir(d);
#else
    (void)names; (void)n_names; (void)pred; (void)ud; (void)out; (void)max_out; (void)me;
#endif
    return n_out;
}

typedef struct {
    const char *canon;
    const char *old_canon;
    const char *rt;
    bool force_kill;
} reap_ctx;

static bool pred_stale_engine(const char *path, const char *name, void *ud) {
    const reap_ctx *c = (const reap_ctx *)ud;
    char exp[DS4_CLIENT_PATH + 32];
    snprintf(exp, sizeof exp, "%s/%s", c->canon, name);
    bool match_old = path_starts_with(path, c->old_canon);
    bool match_rt = path_starts_with(path, c->rt);
    bool is_other_app = strstr(path, ".app/Contents/") != NULL || strstr(path, ".YoungAi.app.old.") != NULL;
    if (c->force_kill && (!strcmp(path, exp) || match_old || match_rt || is_other_app)) return true;
    return is_managed_bundle(c->canon) && strcmp(path, exp) != 0 && (match_old || match_rt || is_other_app);
}

typedef struct { const char *app_root; const char *run_root; } own_ctx;
static bool pred_owned_server(const char *path, const char *name, void *ud) {
    const own_ctx *c = (const own_ctx *)ud;
    (void)name;
    return path_starts_with(path, c->app_root) || path_starts_with(path, c->run_root);
}

static void resolve_canon(const char *src, char *out, size_t n) {
    if (!src || !src[0]) { if (out && n) out[0] = '\0'; return; }
    char *rp = realpath(src, NULL);
    snprintf(out, n, "%s", rp ? rp : src);
    free(rp);
}

void ds4_runtime_stop_model_server(const char *app_root, const char *run_root) {
    if ((!app_root || !app_root[0]) && (!run_root || !run_root[0])) return;
    char app_c[DS4_CLIENT_PATH], run_c[DS4_CLIENT_PATH];
    resolve_canon(app_root, app_c, sizeof app_c);
    resolve_canon(run_root, run_c, sizeof run_c);
    const char *names[2] = { "young-server", "ds4-server" };
    own_ctx ctx = { app_c, run_c };
    pid_t pids[16];
    int n = collect_matching_pids(names, 2, pred_owned_server, &ctx, pids, 16);
    if (n > 0) stop_pids_graceful(pids, n);
}

static void build_runtime_stamp(const char *canon, char *out, size_t n) {
    char srv[DS4_CLIENT_PATH + 32];
    snprintf(srv, sizeof srv, "%s/young-server", canon);
    struct stat st;
    if (stat(srv, &st) != 0) snprintf(srv, sizeof srv, "%s/ds4-server", canon);
    if (stat(srv, &st) == 0) {
        snprintf(out, n, "%s|%s|%lld|%llu|%llu\n", DS4_CLIENT_VERSION, canon,
                 (long long)st.st_size, (unsigned long long)st.st_ino, (unsigned long long)st.st_mtime);
    } else {
        snprintf(out, n, "%s|%s|0|0|0\n", DS4_CLIENT_VERSION, canon);
    }
}

bool ds4_os_prepare_runtime_root(const char *app_root, const char *data_dir,
                                 char *out, size_t n, char *err, size_t en) {
    if (err && en) err[0] = '\0';
    if (!app_root || !app_root[0] || !out || n == 0) {
        if (err && en) snprintf(err, en, "无效的工作台路径");
        return false;
    }
    char canon[DS4_CLIENT_PATH];
    resolve_canon(app_root, canon, sizeof canon);
    if (strstr(canon, ".app/Contents/") == NULL && access(canon, W_OK) == 0) {
        return snprintf(out, n, "%s", canon) < (int)n;
    }
    if (!data_dir || !data_dir[0]) {
        if (err && en) snprintf(err, en, "无法定位用户可写运行目录");
        return false;
    }
    char rt[DS4_CLIENT_PATH], gg[DS4_CLIENT_PATH], qt[DS4_CLIENT_PATH];
    if (snprintf(rt, sizeof rt, "%s/runtime", data_dir) >= (int)sizeof rt || !dir_create_one(rt) ||
        snprintf(gg, sizeof gg, "%s/gguf", rt) >= (int)sizeof gg || !dir_create_one(gg)) {
        if (err && en) snprintf(err, en, "创建运行目录失败: %s", data_dir);
        return false;
    }
    char stamp_path[DS4_CLIENT_PATH + 32], new_stamp[DS4_CLIENT_PATH + 160];
    char old_stamp[DS4_CLIENT_PATH + 160] = "", old_canon[DS4_CLIENT_PATH] = "";
    snprintf(stamp_path, sizeof stamp_path, "%s/.engine_ver", rt);
    build_runtime_stamp(canon, new_stamp, sizeof new_stamp);
    FILE *sf = fopen(stamp_path, "rb");
    if (sf) {
        size_t nr = fread(old_stamp, 1, sizeof old_stamp - 1, sf);
        old_stamp[nr] = '\0';
        fclose(sf);
        const char *p1 = strchr(old_stamp, '|');
        const char *p2 = p1 ? strchr(p1 + 1, '|') : NULL;
        if (p1 && p2 && (size_t)(p2 - (p1 + 1)) < sizeof old_canon) {
            memcpy(old_canon, p1 + 1, (size_t)(p2 - (p1 + 1)));
            old_canon[p2 - (p1 + 1)] = '\0';
        }
    }
    bool stamp_changed = strcmp(old_stamp, new_stamp) != 0;
    if (is_managed_bundle(canon) || old_canon[0]) {
        char rt_c[DS4_CLIENT_PATH], old_c[DS4_CLIENT_PATH];
        resolve_canon(rt, rt_c, sizeof rt_c);
        resolve_canon(old_canon, old_c, sizeof old_c);
        const char *names[4] = { "young-server", "young-studio", "ds4-server", "ds4-train" };
        reap_ctx ctx = { canon, old_c, rt_c, stamp_changed && is_managed_bundle(canon) };
        pid_t pids[64];
        int np = collect_matching_pids(names, 4, pred_stale_engine, &ctx, pids, 64);
        if (np > 0) stop_pids_graceful(pids, np);
    }
    static const char *const top_items[] = {
        "web", "skills", "metal", "scripts", "young-server", "young-cli", "young-seg", "young-phone", "young-skydive-hud",
        "ds4-server", "ds4", "ds4-seg", "ds4-phone", "LICENSE", "LICENSE-DeepSeek"
    };
    for (size_t i = 0; i < sizeof top_items / sizeof top_items[0]; i++) {
        char s[DS4_CLIENT_PATH + 32], d[DS4_CLIENT_PATH + 32];
        snprintf(s, sizeof s, "%s/%s", canon, top_items[i]);
        snprintf(d, sizeof d, "%s/%s", rt, top_items[i]);
        if (!link_runtime_entry(s, d)) {
            if (err && en) snprintf(err, en, "链接资源 %s 失败: %s", top_items[i], strerror(errno));
            return false;
        }
    }
    static const char *const q_bases[] = { "quant", "gguf-tools" };
    static const char *const gt_items[] = { "scripts", "bench", "data" };
    for (size_t b = 0; b < 2; b++) {
        char bsrc[DS4_CLIENT_PATH + 32];
        struct stat bst;
        snprintf(bsrc, sizeof bsrc, "%s/%s", canon, q_bases[b]);
        if (stat(bsrc, &bst) != 0 || !S_ISDIR(bst.st_mode)) continue;
        if (snprintf(qt, sizeof qt, "%s/%s", rt, q_bases[b]) >= (int)sizeof qt || !dir_create_one(qt)) {
            if (err && en) snprintf(err, en, "创建运行目录 %s 失败", q_bases[b]);
            return false;
        }
        for (size_t i = 0; i < sizeof gt_items / sizeof gt_items[0]; i++) {
            char s[DS4_CLIENT_PATH + 48], d[DS4_CLIENT_PATH + 48];
            snprintf(s, sizeof s, "%s/%s/%s", canon, q_bases[b], gt_items[i]);
            snprintf(d, sizeof d, "%s/%s", qt, gt_items[i]);
            if (!link_runtime_entry(s, d)) {
                if (err && en) snprintf(err, en, "链接 %s/%s 失败: %s", q_bases[b], gt_items[i], strerror(errno));
                return false;
            }
        }
    }
    if (stamp_changed) {
        FILE *wf = fopen(stamp_path, "wb");
        if (wf) { fwrite(new_stamp, 1, strlen(new_stamp), wf); fclose(wf); }
    }
    return snprintf(out, n, "%s", rt) < (int)n;
}
#endif
