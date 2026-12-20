/* model_proc.c — /proc 扫进程 + 仅剩的脚本调用(模型页下载 = hf_install.sh)。总述见 model_internal.h。
 * 进程一律按程序名认(程序本身叫 name, 或 bash/sh 正在跑名叫 name 的脚本)。★不许在整条命令行里找子串★(10-10 实撞): 别的进程命令行里带着这个词 ——
 * tail -f ds4-server-1m.log、ssh 远程命令、编辑器开着脚本 —— 就被当成"服务在跑", 模型页点加载一直报"服务已经在跑", 而其实什么都没跑。
 * 训练/起服的流程编排已不在脚本里(model_train_job.c / model_serve.c), 这里不再认 z_nightly / v41_judge / train_cycle / serve_1m_spark。 */
#include "model_internal.h"
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <sys/wait.h>
#include <signal.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>
#ifdef _WIN32
#include <tlhelp32.h>
static long g_win_dl_pid = 0;
static int g_win_dl_kind = 0; /* 1=ds4, 2=qwen4 */
static void win_dl_state_path(char *out, size_t n) { snprintf(out, n, "%.900s/gguf/.dl_state", tr_root); }
static void win_dl_state_save(long pid, int kind) {
    char p[TR_PATH + 32]; win_dl_state_path(p, sizeof p);
    FILE *f = fopen(p, "w"); if (!f) return;
    fprintf(f, "%ld %d\n", pid, kind);
    fclose(f);
}
static void win_dl_state_clear(void) { char p[TR_PATH + 32]; win_dl_state_path(p, sizeof p); remove(p); }
static void win_dl_state_sync(void) {
    if (g_win_dl_pid <= 0) {
        char p[TR_PATH + 32]; win_dl_state_path(p, sizeof p);
        FILE *f = fopen(p, "r");
        if (f) { long pid = 0; int kind = 0; if (fscanf(f, "%ld %d", &pid, &kind) == 2) { g_win_dl_pid = pid; g_win_dl_kind = kind; } fclose(f); }
    }
}
#endif

char tr_root[TR_PATH], tr_web_dir[TR_PATH], tr_ftd[TR_PATH], tr_cald[TR_PATH], tr_datad[TR_PATH];

bool tr_script_path(const char *name, char *out, size_t n) {
    static const char *const dirs[] = { "scripts", "client/packaging", "quant/scripts", "gguf-tools/scripts", NULL };
    struct stat st;
    for (int i = 0; dirs[i]; i++) {
        if (snprintf(out, n, "%.900s/%s/%s", tr_root, dirs[i], name) < (int)n && stat(out, &st) == 0) return true;
    }
    return snprintf(out, n, "%.900s/client/packaging/%s", tr_root, name) < (int)n;
}

void tr_init(const char *root) {
    struct stat st;
    snprintf(tr_root, sizeof tr_root, "%s", root);
    snprintf(tr_web_dir, sizeof tr_web_dir, "%.900s/web", root);
    char chk[TR_PATH + 32];
    snprintf(chk, sizeof chk, "%s/studio.html", tr_web_dir);
    if (stat(chk, &st) != 0) snprintf(tr_web_dir, sizeof tr_web_dir, "%.900s/client/web", root);
    snprintf(tr_ftd, sizeof tr_ftd, "%.900s/gguf/v41/posttrain", root);
    snprintf(tr_cald, sizeof tr_cald, "%.900s/gguf/v41/posttrain_cal", root);
    snprintf(tr_datad, sizeof tr_datad, "%.900s/quant/data/posttrain", root);
    if (stat(tr_datad, &st) != 0) {
        char oldd[TR_PATH + 48];
        snprintf(oldd, sizeof oldd, "%.900s/gguf-tools/data/posttrain", root);
        if (stat(oldd, &st) == 0) snprintf(tr_datad, sizeof tr_datad, "%s", oldd);
    }
}

/* 逐个 /proc/<pid>/cmdline 回调(NUL 换成空格); 非 Linux 返回 false */
static bool proc_each(void (*fn)(pid_t, const char *, void *), void *ud) {
#ifdef __linux__
    DIR *d = opendir("/proc"); struct dirent *de;
    if (!d) return false;
    const pid_t me = getpid();
    while ((de = readdir(d))) {
        if (de->d_name[0] < '0' || de->d_name[0] > '9') continue;
        const pid_t pid = (pid_t)atoi(de->d_name);
        if (pid == me) continue;
        char p[64]; snprintf(p, sizeof p, "/proc/%s/cmdline", de->d_name);
        FILE *f = fopen(p, "rb");
        if (!f) continue;
        char cmd[4096]; size_t n = fread(cmd, 1, sizeof cmd - 1, f); fclose(f);
        if (!n) continue;
        for (size_t i = 0; i < n; i++) if (!cmd[i]) cmd[i] = ' ';
        cmd[n] = 0;
        fn(pid, cmd, ud);
    }
    closedir(d);
    return true;
#elif defined(__APPLE__)
    FILE *f = popen("ps -axww -o pid=,args=", "r");
    if (!f) return false;
    const pid_t me = getpid();
    char ln[4096];
    while (fgets(ln, sizeof ln, f)) {
        char *end = NULL;
        long pid_l = strtol(ln, &end, 10);
        if (end == ln || pid_l <= 0) continue;
        pid_t pid = (pid_t)pid_l;
        if (pid == me) continue;
        while (*end == ' ' || *end == '\t') end++;
        end[strcspn(end, "\r\n")] = 0;
        if (*end) fn(pid, end, ud);
    }
    pclose(f);
    return true;
#elif defined(_WIN32)
    HANDLE snap = CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0);
    if (snap == INVALID_HANDLE_VALUE) return false;
    DWORD me = GetCurrentProcessId();
    PROCESSENTRY32W pe;
    pe.dwSize = sizeof pe;
    if (Process32FirstW(snap, &pe)) {
        do {
            if (pe.th32ProcessID == 0 || pe.th32ProcessID == me) continue;
            char name[512];
            int n = WideCharToMultiByte(CP_UTF8, 0, pe.szExeFile, -1, name, (int)sizeof name, NULL, NULL);
            if (n > 0) fn((pid_t)pe.th32ProcessID, name, ud);
        } while (Process32NextW(snap, &pe));
    }
    CloseHandle(snap);
    return true;
#else
    (void)fn; (void)ud;
    return false;
#endif
}
/* 命令行(NUL 已换空格)第 i 个词的文件名部分 */
static void word_base(const char *cmd, int i, char *out, size_t n) {
    const char *p = cmd;
    for (int k = 0; k < i && p; k++) { p = strchr(p, ' '); if (p) p++; }
    out[0] = 0;
    if (!p) return;
    char w[512]; const size_t L = strcspn(p, " ");
    snprintf(w, sizeof w, "%.*s", (int)(L < sizeof w - 1 ? L : sizeof w - 1), p);
    const char *b = strrchr(w, '/');
#ifdef _WIN32
    const char *b2 = strrchr(w, '\\');
    if (b2 && (!b || b2 > b)) b = b2;
#endif
    snprintf(out, n, "%s", b ? b + 1 : w);
#ifdef _WIN32
    { size_t on = strlen(out); if (on > 4 && !strcasecmp(out + on - 4, ".exe")) out[on - 4] = 0; }
#endif
}
static bool prog_is(const char *cmd, const char *name) {
    char w0[256], w1[256];
    word_base(cmd, 0, w0, sizeof w0);
    if (!strcmp(w0, name)) return true;
    if (strcmp(w0, "bash") && strcmp(w0, "sh")) return false;
    word_base(cmd, 1, w1, sizeof w1);
    return !strcmp(w1, name);
}
static bool is_dl_script(const char *cmd, const char *script) {
    char w0[256];
    word_base(cmd, 0, w0, sizeof w0);
    if (strcmp(w0, "bash") && strcmp(w0, "sh") && strcmp(w0, script)) return false;
    const char *dl = strstr(cmd, " download");
    if (!dl || (dl[9] && dl[9] != ' ')) return false;
    const size_t slen = strlen(script);
    const char *p = cmd;
    while ((p = strstr(p, script)) != NULL && p < dl) {
        const char prev = (p == cmd) ? '\0' : p[-1];
        const char next = p[slen];
        if ((p == cmd || prev == '/' || prev == ' ' || prev == '\'' || prev == '"') &&
            (next == ' ' || next == '\'' || next == '"')) return true;
        p += slen;
    }
    return false;
}
void tr_proc_match_dl_cmd(const char *cmd, bool *ds4, bool *qwen4) {
    if (!cmd) return;
    if (is_dl_script(cmd, "hf_install.sh")) { if (ds4) *ds4 = true; }
    if (is_dl_script(cmd, "qwen4_install.sh")) { if (qwen4) *qwen4 = true; }
}
static bool is_server_prog(const char *cmd) { return prog_is(cmd, "young-server") || prog_is(cmd, "ds4-server"); }
static bool is_cli_prog(const char *cmd) { return prog_is(cmd, "young-cli") || prog_is(cmd, "ds4"); }
static void scan_fn(pid_t pid, const char *cmd, void *ud) {
    tr_procs *p = ud; (void)pid;
    if (is_cli_prog(cmd) && (strstr(cmd, " --cuda") || strstr(cmd, " --metal"))) p->ds4 = true;
    if (is_cli_prog(cmd) && strstr(cmd, " --ptrain ")) p->training = true;
    if (is_server_prog(cmd)) p->server = true;
    tr_proc_match_dl_cmd(cmd, &p->dl_ds4, &p->dl_qwen4);
    if (p->dl_ds4 || p->dl_qwen4) p->dl = true;
}
void tr_proc_scan(tr_procs *p) {
    memset(p, 0, sizeof *p);
    p->scanned = proc_each(scan_fn, p);
#ifdef _WIN32
    win_dl_state_sync();
    if (g_win_dl_pid > 0) {
        if (ds4_win_pid_alive(g_win_dl_pid)) { p->dl = true; if (g_win_dl_kind == 2) p->dl_qwen4 = true; else p->dl_ds4 = true; }
        else { g_win_dl_pid = 0; g_win_dl_kind = 0; win_dl_state_clear(); }
    }
#endif
}

typedef struct { const char *prog; int sig, n; } kill_arg;
static void kill_fn(pid_t pid, const char *cmd, void *ud) {
    kill_arg *k = ud;
    if (prog_is(cmd, k->prog)) {
#ifdef _WIN32
        if (k->sig) ds4_win_kill_pid((long)pid);
#else
        if (k->sig) kill(pid, k->sig);
#endif
        k->n++;
    }
}
int tr_proc_kill(const char *prog, int sig) { kill_arg k = { prog, sig, 0 }; proc_each(kill_fn, &k); return k.n; }

/* 正在跑的 ds4-server 用的模型与侧车(cmdline 里 -m / --zchain / --posttrain / --posttrain-cal 后的那一项; 起服传的都是不含空格的路径) */
typedef struct { char *gguf, *zch, *pt, *cal; size_t gn, zn, pn, cn; bool hit; } srv_arg;
static void copy_arg(const char *cmd, const char *flag, char *out, size_t n) {
    const char *p = strstr(cmd, flag);
    if (!p || !n) return;
    p += strlen(flag);
    size_t k = 0; while (p[k] && p[k] != ' ' && k + 1 < n) { out[k] = p[k]; k++; }
    out[k] = 0;
}
static void srv_fn(pid_t pid, const char *cmd, void *ud) {
    srv_arg *a = ud; (void)pid;
    if (!is_server_prog(cmd)) return;
    a->hit = true;
    copy_arg(cmd, " -m ", a->gguf, a->gn); copy_arg(cmd, " --zchain ", a->zch, a->zn);
    copy_arg(cmd, " --posttrain ", a->pt, a->pn); copy_arg(cmd, " --posttrain-cal ", a->cal, a->cn);
}
bool tr_server_model(char *gguf, size_t gn, char *zch, size_t zn, char *pt, size_t pn, char *cal, size_t cn) {
    if (gguf && gn) gguf[0] = 0; if (zch && zn) zch[0] = 0; if (pt && pn) pt[0] = 0; if (cal && cn) cal[0] = 0;
    srv_arg a = { gguf, zch, pt, cal, gn, zn, pn, cn, false };
    proc_each(srv_fn, &a);
    return a.hit;
}

int tr_server_port_from_cmd(const char *cmd) {
    if (!cmd || !is_server_prog(cmd)) return 0;
    char pstr[16] = "";
    copy_arg(cmd, " --port ", pstr, sizeof pstr);
    if (!pstr[0]) copy_arg(cmd, " -p ", pstr, sizeof pstr);
    if (!pstr[0]) return 0;
    char *end = NULL;
    const long v = strtol(pstr, &end, 10);
    if (!end || *end != '\0' || v < 1 || v > 65535) return 0;
    return (int)v;
}

static void srv_port_fn(pid_t pid, const char *cmd, void *ud) {
    int *out = ud; (void)pid;
    if (*out > 0) return;
    const int p = tr_server_port_from_cmd(cmd);
    if (p > 0) *out = p;
}

int tr_server_port(void) {
    int p = 0;
    proc_each(srv_port_fn, &p);
    return p;
}

/* ui_logs/<tag>_<时间>.log: 逐层建目录(mkdir -p) —— 刚解压的发布包里没有 gguf/v41/posttrain, 只建最后一层会失败, 下载/加载的日志就没处写,
 * 模型页的日志栏一直空着, 加载失败也看不到原因(10-10 发布包实测撞到) */
bool tr_ui_log_path(const char *tag, char *out, size_t n) {
    char ld[TR_PATH + 16]; snprintf(ld, sizeof ld, "%s/ui_logs", tr_ftd);
    for (char *s = ld + strlen(tr_root) + 1; *s; s++) if (*s == '/') { *s = 0; mkdir(ld, 0755); *s = '/'; }
    mkdir(ld, 0755);
    time_t now = time(NULL); struct tm tm; localtime_r(&now, &tm);
    snprintf(out, n, "%s/%s_%04d%02d%02d_%02d%02d%02d.log", ld, tag, tm.tm_year + 1900, tm.tm_mon + 1, tm.tm_mday, tm.tm_hour, tm.tm_min, tm.tm_sec);
    return true;
}

/* 模型页下载: bash hf_install.sh download --dir <hub> …(断点续传、逐片 sha256、拼装都在脚本里 —— 下载本身就是 python 的 hf CLI, 脚本只是它的包装) */
bool tr_spawn_download_for(const char *model_id, const char *const args[], char *err, size_t errn) {
    tr_procs p; tr_proc_scan(&p);
    if (p.dl) { snprintf(err, errn, "已经在下载"); return false; }
    const bool q4 = model_id && !strcmp(model_id, "qwen4-35b");
    char script[TR_PATH + 64], logp[TR_PATH + 96];
    tr_ui_log_path(q4 ? "hub_qwen4" : "hub_ds4", logp, sizeof logp);
#ifdef _WIN32
    tr_script_path(q4 ? "qwen4_install.ps1" : "hf_install.ps1", script, sizeof script);
    const char *argv[28] = { "powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", script, "download" };
    int na = 7;
    for (int i = 0; args[i] && na < 27; i++) argv[na++] = args[i];
    argv[na] = NULL;
    long pid = ds4_win_spawn_log(argv, tr_root, logp, false, true, NULL);
    if (pid <= 0) { snprintf(err, errn, "启动下载失败"); return false; }
    g_win_dl_pid = pid; g_win_dl_kind = q4 ? 2 : 1;
    win_dl_state_save(g_win_dl_pid, g_win_dl_kind);
    return true;
#else
    tr_script_path(q4 ? "qwen4_install.sh" : "hf_install.sh", script, sizeof script);
    const char *argv[24] = { "bash", script, "download" };
    int na = 3;
    for (int i = 0; args[i] && na < 23; i++) argv[na++] = args[i];
    argv[na] = NULL;
    if (!tr_child_spawn_detached(argv, logp)) { snprintf(err, errn, "fork 失败"); return false; }
    return true;   /* 归 init, 不等它: 在不在由 /proc 扫判断 */
#endif
}
bool tr_spawn_download(const char *const args[], char *err, size_t errn) {
    return tr_spawn_download_for("deepseek-v41", args, err, errn);
}
/* 取消下载: 杀 hf_install.sh 和它拉起的 hf download(只认 --local-dir 在 hub 目录下的, 别人手敲的 hf download 不碰)。半截文件留着, 下次从断点接着下。 */
#ifndef _WIN32
typedef struct { const char *hub; int sig, n; } dl_kill;
static void dl_kill_fn(pid_t pid, const char *cmd, void *ud) {
    dl_kill *k = ud;
    char w0[64], w1[64];
    word_base(cmd, 0, w0, sizeof w0);
    word_base(cmd, 1, w1, sizeof w1);   /* hf/modelscope 命令行是 python3 …/bin/hf download …: 第 2 个词是 hf/modelscope */
    if (is_dl_script(cmd, "hf_install.sh") || is_dl_script(cmd, "qwen4_install.sh")) {
        pid_t pg = getpgid(pid);
        if (pg > 1 && pg != getpgrp()) kill(-pg, k->sig);
        kill(pid, k->sig);
        k->n++;
        return;
    }
    if ((!strcmp(w0, "curl") && strstr(cmd, k->hub)) ||
        ((!strcmp(w0, "python3") || !strcmp(w0, "python")) && strstr(cmd, k->hub)) ||
        ((!strcmp(w1, "hf") || !strcmp(w1, "modelscope")) && strstr(cmd, " download ") && strstr(cmd, k->hub))) { kill(pid, k->sig); k->n++; }
}
#endif
bool tr_cancel_download(const char *hub, char *err, size_t errn) {
#ifdef _WIN32
    (void)hub;
    win_dl_state_sync();
    if (g_win_dl_pid <= 0 || !ds4_win_pid_alive(g_win_dl_pid)) { g_win_dl_pid = 0; g_win_dl_kind = 0; win_dl_state_clear(); snprintf(err, errn, "没有在下载"); return false; }
    char pstr[32]; snprintf(pstr, sizeof pstr, "%ld", g_win_dl_pid);
    const char *argv[] = { "taskkill.exe", "/PID", pstr, "/T", "/F", NULL };
    ds4_win_exec_capture(argv, NULL, NULL, 0, NULL, NULL, 0, 10, NULL);
    g_win_dl_pid = 0; g_win_dl_kind = 0; win_dl_state_clear();
    return true;
#else
    dl_kill k = { hub, SIGTERM, 0 };
    proc_each(dl_kill_fn, &k);
    if (!k.n) { snprintf(err, errn, "没有在下载"); return false; }
    sleep(2);
    k.sig = SIGKILL; proc_each(dl_kill_fn, &k);
    return true;
#endif
}
