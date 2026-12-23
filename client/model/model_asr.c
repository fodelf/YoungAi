/* model_asr.c — 本地语音识别模型(Moonshine Tiny 中文 / 英文, ~110 MB)按需下载、断点续传、语言热切与清理。
 *
 * 目录布局: <tr_root>/gguf/asr/<id>/{config.json,preprocessor_config.json,tokenizer.json,model.safetensors[,LICENSE.txt]}
 * 跨进程可见: GET /api/models/list 运行期会被转给 young-server, 下载线程在 young-studio 里;
 *   用 gguf/asr/.dl_active("<pid> <id>")、.dl_err_<id>、.active("<id>") 共享状态, 进度直接 stat 盘上文件(.partdownload 也算)。 */
#include "model_internal.h"
#include <dirent.h>
#include <errno.h>
#include <pthread.h>
#include <signal.h>
#include <sys/stat.h>
#include <unistd.h>
#ifdef __APPLE__
#include <arpa/inet.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <poll.h>
#include <sys/socket.h>
#endif

typedef struct { const char *name; long long bytes; bool required; } asr_file_spec;
typedef struct {
    const char *id, *lang, *repo;
    const asr_file_spec *files;
    int n_files;
    long long total_bytes;
} asr_model_spec;

static const asr_file_spec ASR_ZH_FILES[] = {
    { "config.json",              892LL,       true  },
    { "preprocessor_config.json", 215LL,       true  },
    { "tokenizer.json",           3761751LL,   true  },
    { "model.safetensors",        108389160LL, true  },
    { "LICENSE.txt",              11577LL,     false },
};
static const asr_file_spec ASR_EN_FILES[] = {
    { "config.json",              897LL,       true  },
    { "preprocessor_config.json", 215LL,       true  },
    { "tokenizer.json",           1985530LL,   true  },
    { "model.safetensors",        108389192LL, true  },
};
static const asr_model_spec ASR_SPECS[] = {
    { "moonshine-tiny-zh", "zh", "moonshine-ai/moonshine-tiny-zh", ASR_ZH_FILES, 5, 112163595LL },
    { "moonshine-tiny",    "en", "moonshine-ai/moonshine-tiny",    ASR_EN_FILES, 4, 110375834LL },
};
#define ASR_N_SPECS ((int)(sizeof ASR_SPECS / sizeof ASR_SPECS[0]))

static struct {
    pthread_mutex_t mu;
    bool active, cancel;
    int spec_idx;
    char endpoint[256];
} g_asr = { PTHREAD_MUTEX_INITIALIZER, false, false, 0, "" };

static const asr_model_spec *find_spec(const char *id) {
    if (!id || !id[0] || !strcmp(id, "asr")) return &ASR_SPECS[0];
    if (!strcmp(id, "moonshine-tiny-en")) return &ASR_SPECS[1];
    for (int i = 0; i < ASR_N_SPECS; i++) if (!strcmp(ASR_SPECS[i].id, id)) return &ASR_SPECS[i];
    return NULL;
}
bool tr_asr_is_model_id(const char *id) { return id && id[0] && find_spec(id) != NULL; }

static void ensure_dir(const char *path) {
    char tmp[TR_PATH + 128]; snprintf(tmp, sizeof tmp, "%s", path);
    const size_t rlen = strlen(tr_root);
    char *s = (rlen > 0 && !strncmp(tmp, tr_root, rlen) && tmp[rlen] == '/') ? tmp + rlen + 1 : tmp + 1;
    for (; *s; s++) if (*s == '/') { *s = 0; mkdir(tmp, 0755); *s = '/'; }
    mkdir(tmp, 0755);
}
static long long file_size(const char *path) {
    struct stat st; return (stat(path, &st) == 0 && S_ISREG(st.st_mode)) ? (long long)st.st_size : -1;
}
static bool pid_is_alive(long pid) {
    if (pid <= 0) return false;
#ifdef _WIN32
    return ds4_win_pid_alive(pid);
#else
    return kill((pid_t)pid, 0) == 0 || errno == EPERM;
#endif
}
static void state_path(const char *name, char *out, size_t n) { snprintf(out, n, "%s/gguf/asr/%s", tr_root, name); }
static void err_path_of(const char *id, char *out, size_t n) { snprintf(out, n, "%s/gguf/asr/.dl_err_%s", tr_root, id); }
static void write_text(const char *path, const char *txt) {
    char base[TR_PATH + 32]; snprintf(base, sizeof base, "%s/gguf/asr", tr_root);
    ensure_dir(base);
    FILE *f = fopen(path, "wb"); if (!f) return;
    if (txt && txt[0]) fwrite(txt, 1, strlen(txt), f);
    fclose(f);
}
static void read_line_trim(const char *path, char *out, size_t n) {
    out[0] = 0; FILE *f = fopen(path, "rb"); if (!f) return;
    size_t got = fread(out, 1, n - 1, f); fclose(f); out[got] = 0;
    while (got > 0 && (out[got - 1] == '\n' || out[got - 1] == '\r' || out[got - 1] == ' ')) out[--got] = 0;
}
static bool dir_has_required_asr(const char *dir) {
    static const char *const req[] = { "config.json", "preprocessor_config.json", "tokenizer.json", "model.safetensors" };
    for (int i = 0; i < 4; i++) {
        char p[TR_PATH + 360]; snprintf(p, sizeof p, "%s/%s", dir, req[i]);
        if (file_size(p) <= 0) return false;
    }
    return true;
}
static bool spec_installed(const asr_model_spec *sp) {
    char dir[TR_PATH + 96]; snprintf(dir, sizeof dir, "%s/gguf/asr/%s", tr_root, sp->id);
    return dir_has_required_asr(dir);
}

static bool active_dl_id(char *out, size_t n) {
    if (out && n) out[0] = 0;
    pthread_mutex_lock(&g_asr.mu);
    const bool loc = g_asr.active;
    const int idx = g_asr.spec_idx;
    pthread_mutex_unlock(&g_asr.mu);
    if (loc) { if (out && n) snprintf(out, n, "%s", ASR_SPECS[idx].id); return true; }
    if (!tr_root[0]) return false;
    char p[TR_PATH + 64]; state_path(".dl_active", p, sizeof p);
    FILE *f = fopen(p, "rb"); if (!f) return false;
    long pid = 0; char id[64] = "";
    const int got = fscanf(f, "%ld %63s", &pid, id);
    fclose(f);
    if (got >= 1 && pid_is_alive(pid)) {
        if (out && n) snprintf(out, n, "%s", (got >= 2 && id[0]) ? id : ASR_SPECS[0].id);
        return true;
    }
    unlink(p);
    return false;
}
bool tr_asr_downloading(void) { return active_dl_id(NULL, 0); }

/* 当前选用的语音目录: 优先 .active 指定的就绪目录 → 内置顺序(zh/en) → gguf/asr/ 下按名最小的就绪目录 */
bool tr_asr_ready_dir(char *out, size_t n) {
    if (!tr_root[0]) return false;
    char ap[TR_PATH + 64], pick[64] = "", sub[TR_PATH + 300], dlid[64] = "";
    active_dl_id(dlid, sizeof dlid);
    state_path(".active", ap, sizeof ap);
    read_line_trim(ap, pick, sizeof pick);
    if (pick[0] && tr_clean(pick, "._-") && strcmp(pick, dlid) != 0) {
        snprintf(sub, sizeof sub, "%s/gguf/asr/%s", tr_root, pick);
        if (dir_has_required_asr(sub)) { if (out && n) snprintf(out, n, "%s", sub); return true; }
    }
    for (int i = 0; i < ASR_N_SPECS; i++) {
        if (!strcmp(ASR_SPECS[i].id, dlid)) continue;
        snprintf(sub, sizeof sub, "%s/gguf/asr/%s", tr_root, ASR_SPECS[i].id);
        if (dir_has_required_asr(sub)) { if (out && n) snprintf(out, n, "%s", sub); return true; }
    }
    char base[TR_PATH + 16], best[256] = "";
    snprintf(base, sizeof base, "%s/gguf/asr", tr_root);
    DIR *d = opendir(base); if (!d) return false;
    struct dirent *e;
    while ((e = readdir(d))) {
        if (e->d_name[0] == '.' || !strcmp(e->d_name, dlid)) continue;
        snprintf(sub, sizeof sub, "%s/%s", base, e->d_name);
        if (dir_has_required_asr(sub) && (!best[0] || strcmp(e->d_name, best) < 0)) snprintf(best, sizeof best, "%s", e->d_name);
    }
    closedir(d);
    if (!best[0]) return false;
    if (out && n) snprintf(out, n, "%s/%s", base, best);
    return true;
}

static long long spec_have_bytes(const asr_model_spec *sp, bool installed) {
    char dir[TR_PATH + 96]; snprintf(dir, sizeof dir, "%s/gguf/asr/%s", tr_root, sp->id);
    long long have = 0;
    for (int i = 0; i < sp->n_files; i++) {
        char dst[TR_PATH + 360], part[TR_PATH + 380];
        snprintf(dst, sizeof dst, "%s/%s", dir, sp->files[i].name);
        long long sz = file_size(dst);
        if (sz >= 0) { have += sz > sp->files[i].bytes ? sp->files[i].bytes : sz; continue; }
        snprintf(part, sizeof part, "%s.partdownload", dst);
        sz = file_size(part);
        if (sz > 0) have += sz > sp->files[i].bytes ? sp->files[i].bytes : sz;
    }
    return (installed && have < sp->total_bytes) ? sp->total_bytes : have;
}

void tr_asr_emit_json(ds4_buf *b) {
    char dlid[64] = "", ready[TR_PATH + 300] = "", loaded_id[64] = "", err[256] = "";
    const bool any_dl = active_dl_id(dlid, sizeof dlid);
    const bool any_inst = tr_asr_ready_dir(ready, sizeof ready);
    const char *act_id = "";
    if (any_inst) { const char *sl = strrchr(ready, '/'); act_id = sl ? sl + 1 : ready; }
    const bool loaded = tr_live.asr_loaded ? tr_live.asr_loaded() : false;
    if (loaded && tr_live.asr_loaded_id) tr_live.asr_loaded_id(loaded_id, sizeof loaded_id);
    const asr_model_spec *top = any_dl ? find_spec(dlid) : (act_id[0] ? find_spec(act_id) : &ASR_SPECS[0]);
    if (!top) top = &ASR_SPECS[0];
    const bool top_dl = any_dl && !strcmp(dlid, top->id);
    const bool top_inst = !top_dl && spec_installed(top);
    const long long top_have = spec_have_bytes(top, top_inst);
    if (!any_dl && !any_inst) { char ep[TR_PATH + 96]; err_path_of(top->id, ep, sizeof ep); read_line_trim(ep, err, sizeof err); }

    ds4_buf_puts(b, ",\"asr\":{\"id\":"); ds4_json_escape(b, top->id);
    ds4_buf_puts(b, ",\"active\":"); ds4_json_escape(b, act_id);
    ds4_buf_puts(b, ",\"loaded_id\":"); ds4_json_escape(b, loaded_id);
    ds4_buf_puts(b, ",\"dl_id\":"); ds4_json_escape(b, any_dl ? dlid : "");
    ds4_buf_printf(b, ",\"installed\":%s,\"loaded\":%s,\"downloading\":%s,\"bytes\":%lld,\"have\":%lld,\"error\":",
                   any_inst ? "true" : "false", loaded ? "true" : "false", any_dl ? "true" : "false",
                   top->total_bytes, top_have);
    ds4_json_escape(b, err);
    ds4_buf_puts(b, ",\"items\":[");
    for (int i = 0; i < ASR_N_SPECS; i++) {
        const asr_model_spec *sp = &ASR_SPECS[i];
        const bool idl = any_dl && !strcmp(dlid, sp->id);
        const bool iinst = !idl && spec_installed(sp);
        const bool iact = iinst && !strcmp(act_id, sp->id);
        const bool iload = loaded && (!strcmp(loaded_id, sp->id) || (!loaded_id[0] && iact));
        const long long ihave = spec_have_bytes(sp, iinst);
        char ierr[256] = "", iep[TR_PATH + 96];
        if (!idl && !iinst) { err_path_of(sp->id, iep, sizeof iep); read_line_trim(iep, ierr, sizeof ierr); }
        ds4_buf_printf(b, "%s{\"id\":\"%s\",\"lang\":\"%s\",\"repo\":\"%s\",\"dir\":\"gguf/asr/%s\",\"installed\":%s,\"active\":%s,\"loaded\":%s,\"downloading\":%s,\"bytes\":%lld,\"have\":%lld,\"error\":",
                       i ? "," : "", sp->id, sp->lang, sp->repo, sp->id,
                       iinst ? "true" : "false", iact ? "true" : "false", iload ? "true" : "false",
                       idl ? "true" : "false", sp->total_bytes, ihave);
        ds4_json_escape(b, ierr);
        ds4_buf_putc(b, '}');
    }
    ds4_buf_puts(b, "]}");
}

#ifdef __APPLE__
static bool tcp_reachable(const char *host, int port) {
    if (!host || !host[0] || port <= 0 || port > 65535) return false;
    int fd = socket(AF_INET, SOCK_STREAM, 0); if (fd < 0) return false;
    int fl = fcntl(fd, F_GETFL, 0); if (fl >= 0) fcntl(fd, F_SETFL, fl | O_NONBLOCK);
    struct sockaddr_in sa; memset(&sa, 0, sizeof sa);
    sa.sin_family = AF_INET; sa.sin_port = htons((uint16_t)port);
    if (inet_pton(AF_INET, host, &sa.sin_addr) != 1) { close(fd); return false; }
    int r = connect(fd, (struct sockaddr *)&sa, sizeof sa);
    bool ok = (r == 0);
    if (r < 0 && errno == EINPROGRESS) {
        struct pollfd pf = { fd, POLLOUT, 0 };
        if (poll(&pf, 1, 250) > 0 && (pf.revents & POLLOUT)) {
            int soerr = 0; socklen_t sl = sizeof soerr;
            if (getsockopt(fd, SOL_SOCKET, SO_ERROR, &soerr, &sl) == 0 && soerr == 0) ok = true;
        }
    }
    close(fd);
    return ok;
}
static void detect_mac_proxy(char *out, size_t n) {
    out[0] = 0;
    FILE *f = popen("/usr/sbin/scutil --proxy 2>/dev/null", "r"); if (!f) return;
    int he = 0, se = 0, ske = 0, hp = 0, sp = 0, skp = 0;
    char hh[128] = "", sh[128] = "", skh[128] = "", ln[256];
    while (fgets(ln, sizeof ln, f)) {
        char k[64], v[128];
        if (sscanf(ln, " %63s : %127s", k, v) != 2) continue;
        if (!strcmp(k, "HTTPEnable")) he = atoi(v); else if (!strcmp(k, "HTTPProxy")) snprintf(hh, sizeof hh, "%s", v);
        else if (!strcmp(k, "HTTPPort")) hp = atoi(v); else if (!strcmp(k, "HTTPSEnable")) se = atoi(v);
        else if (!strcmp(k, "HTTPSProxy")) snprintf(sh, sizeof sh, "%s", v); else if (!strcmp(k, "HTTPSPort")) sp = atoi(v);
        else if (!strcmp(k, "SOCKSEnable")) ske = atoi(v); else if (!strcmp(k, "SOCKSProxy")) snprintf(skh, sizeof skh, "%s", v);
        else if (!strcmp(k, "SOCKSPort")) skp = atoi(v);
    }
    pclose(f);
    if (se == 1 && sh[0] && sp > 0 && tcp_reachable(sh, sp)) snprintf(out, n, "http://%s:%d", sh, sp);
    else if (he == 1 && hh[0] && hp > 0 && tcp_reachable(hh, hp)) snprintf(out, n, "http://%s:%d", hh, hp);
    else if (ske == 1 && skh[0] && skp > 0 && tcp_reachable(skh, skp)) snprintf(out, n, "socks5h://%s:%d", skh, skp);
}
#endif

static int asr_cancel_cb(void *ud) {
    (void)ud;
    pthread_mutex_lock(&g_asr.mu);
    const int c = g_asr.cancel ? 1 : 0;
    pthread_mutex_unlock(&g_asr.mu);
    return c;
}

static bool fetch_one_file(const asr_model_spec *sp, const char *base_url, const char *proxy,
                           const asr_file_spec *fs, const char *dir, const char *logp, FILE *log,
                           char *err, size_t errn) {
    char dst[TR_PATH + 360], tmp[TR_PATH + 380], url[512];
    snprintf(dst, sizeof dst, "%s/%s", dir, fs->name);
    if (file_size(dst) == fs->bytes) return true;
    snprintf(tmp, sizeof tmp, "%s.partdownload", dst);
    long long cur = file_size(tmp);
    if (cur > fs->bytes) { unlink(tmp); cur = 0; }
    else if (cur == fs->bytes) { unlink(dst); if (rename(tmp, dst) == 0) return true; }
    size_t bl = strlen(base_url);
    while (bl > 0 && base_url[bl - 1] == '/') bl--;
    snprintf(url, sizeof url, "%.*s/%s/resolve/main/%s", (int)bl, base_url, sp->repo, fs->name);
    for (int attempt = 0; attempt < 2; attempt++) {
        if (asr_cancel_cb(NULL)) { snprintf(err, errn, "已取消下载"); return false; }
        const char *argv[24]; int na = 0;
#ifdef _WIN32
        argv[na++] = "curl.exe";
#else
        argv[na++] = "curl";
#endif
        argv[na++] = "-fL"; argv[na++] = "-sS";
        argv[na++] = "--connect-timeout"; argv[na++] = "15";
        argv[na++] = "--speed-limit"; argv[na++] = "10240";
        argv[na++] = "--speed-time"; argv[na++] = "30";
        if (proxy && proxy[0]) { argv[na++] = "--proxy"; argv[na++] = proxy; }
        if (attempt == 0 && file_size(tmp) > 0) { argv[na++] = "-C"; argv[na++] = "-"; }
        argv[na++] = "-o"; argv[na++] = tmp;
        argv[na++] = url;
        argv[na] = NULL;
        tr_logf(log, "asr(%s): fetching %s from %.*s", sp->id, fs->name, (int)bl, base_url);
        pid_t pid = tr_child_spawn(argv, logp, true);
        if (pid <= 0) { snprintf(err, errn, "无法启动 curl 下载 %s", fs->name); return false; }
        int rc = tr_child_wait(pid, asr_cancel_cb, NULL, log);
        if (asr_cancel_cb(NULL)) { snprintf(err, errn, "已取消下载"); return false; }
        if (rc == 33) { unlink(tmp); continue; }
        long long got = file_size(tmp);
        if (rc == 0 && got == fs->bytes) {
            unlink(dst);
            if (rename(tmp, dst) != 0) { snprintf(err, errn, "写入 %s 失败: %s", fs->name, strerror(errno)); return false; }
            return true;
        }
        if (rc == 0 && got != fs->bytes) { unlink(tmp); snprintf(err, errn, "%s 大小不符(%lld / %lld)", fs->name, got, fs->bytes); }
        else snprintf(err, errn, "下载 %s 失败 (curl=%d)", fs->name, rc);
    }
    return false;
}

static void *asr_dl_thread(void *arg) {
    (void)arg;
    char dir[TR_PATH + 96], actp[TR_PATH + 64], errp[TR_PATH + 96], logp[TR_PATH + 96];
    char ep[256], proxy[192] = "", last_err[256] = "";
    int idx = 0;
    pthread_mutex_lock(&g_asr.mu);
    idx = g_asr.spec_idx;
    snprintf(ep, sizeof ep, "%s", g_asr.endpoint);
    pthread_mutex_unlock(&g_asr.mu);
    const asr_model_spec *sp = &ASR_SPECS[idx];
    snprintf(dir, sizeof dir, "%s/gguf/asr/%s", tr_root, sp->id);
    ensure_dir(dir);
    state_path(".dl_active", actp, sizeof actp);
    err_path_of(sp->id, errp, sizeof errp);
    tr_ui_log_path("asr", logp, sizeof logp);
    FILE *log = fopen(logp, "a");
#ifdef __APPLE__
    detect_mac_proxy(proxy, sizeof proxy);
    if (proxy[0]) tr_logf(log, "asr(%s): using macOS system proxy %s", sp->id, proxy);
#endif
    const char *eps[2]; int nep = 0;
    if (ep[0]) eps[nep++] = ep;
    else { eps[nep++] = "https://hf-mirror.com"; eps[nep++] = "https://huggingface.co"; }
    bool all_ok = false;
    for (int e = 0; e < nep && !all_ok; e++) {
        if (asr_cancel_cb(NULL)) break;
        const char *tries[2] = { proxy[0] ? proxy : "", "" };
        const int ntry = proxy[0] ? 2 : 1;
        for (int t = 0; t < ntry && !all_ok; t++) {
            if (asr_cancel_cb(NULL)) break;
            if (t == 1) tr_logf(log, "asr(%s): retry %s without proxy (%s)", sp->id, eps[e], last_err);
            bool pass_ok = true;
            for (int i = 0; i < sp->n_files; i++) {
                if (!fetch_one_file(sp, eps[e], tries[t], &sp->files[i], dir, logp, log, last_err, sizeof last_err)) { pass_ok = false; break; }
            }
            if (pass_ok) all_ok = true;
        }
    }
    if (all_ok) {
        unlink(errp);
        /* 若尚未选中任何就绪语音模型, 自动设为当前启用语言 */
        char ap[TR_PATH + 64], cur[64] = "", cdir[TR_PATH + 96];
        state_path(".active", ap, sizeof ap);
        read_line_trim(ap, cur, sizeof cur);
        snprintf(cdir, sizeof cdir, "%s/gguf/asr/%s", tr_root, cur);
        if (!cur[0] || !dir_has_required_asr(cdir)) write_text(ap, sp->id);
        tr_logf(log, "asr(%s): ready", sp->id);
    } else if (asr_cancel_cb(NULL)) {
        unlink(errp); tr_logf(log, "asr(%s): cancelled", sp->id);
    } else {
        write_text(errp, last_err[0] ? last_err : "语音识别模型下载失败，请检查网络或切换镜像源");
        tr_logf(log, "asr(%s): failed: %s", sp->id, last_err);
    }
    if (log) fclose(log);
    unlink(actp);
    pthread_mutex_lock(&g_asr.mu);
    g_asr.active = false; g_asr.cancel = false;
    pthread_mutex_unlock(&g_asr.mu);
    return NULL;
}

bool tr_asr_download_start(const char *id, const char *endpoint, char *err, size_t errn) {
    const asr_model_spec *sp = find_spec(id);
    if (!sp) { snprintf(err, errn, "不支持的语音模型: %s", id ? id : ""); return false; }
    if (endpoint && endpoint[0] && (strncmp(endpoint, "https://", 8) || !tr_clean(endpoint, ":/._-"))) {
        snprintf(err, errn, "镜像地址要是 https://… 且只含字母数字与 : / . _ -"); return false;
    }
    if (tr_asr_downloading()) { snprintf(err, errn, "语音识别模型正在下载"); return false; }
    if (spec_installed(sp)) { snprintf(err, errn, "该语音识别模型已下载"); return false; }
    char actp[TR_PATH + 64], errp[TR_PATH + 96], meta[96];
    state_path(".dl_active", actp, sizeof actp);
    err_path_of(sp->id, errp, sizeof errp);
    unlink(errp);
    snprintf(meta, sizeof meta, "%ld %s\n", (long)getpid(), sp->id);
    write_text(actp, meta);
    pthread_mutex_lock(&g_asr.mu);
    g_asr.active = true; g_asr.cancel = false;
    g_asr.spec_idx = (int)(sp - ASR_SPECS);
    snprintf(g_asr.endpoint, sizeof g_asr.endpoint, "%s", endpoint ? endpoint : "");
    pthread_mutex_unlock(&g_asr.mu);
    pthread_t th; pthread_attr_t at; pthread_attr_init(&at); pthread_attr_setdetachstate(&at, PTHREAD_CREATE_DETACHED);
    const int rc = pthread_create(&th, &at, asr_dl_thread, NULL);
    pthread_attr_destroy(&at);
    if (rc != 0) {
        unlink(actp);
        pthread_mutex_lock(&g_asr.mu); g_asr.active = false; pthread_mutex_unlock(&g_asr.mu);
        snprintf(err, errn, "无法创建下载线程"); return false;
    }
    return true;
}

bool tr_asr_download_cancel(char *err, size_t errn) {
    pthread_mutex_lock(&g_asr.mu);
    const bool act = g_asr.active;
    if (act) g_asr.cancel = true;
    pthread_mutex_unlock(&g_asr.mu);
    if (!act) { snprintf(err, errn, "没有正在进行的语音模型下载"); return false; }
    return true;
}

bool tr_asr_use(const char *id, int model_port, char *err, size_t errn) {
    const asr_model_spec *sp = find_spec(id);
    if (!sp) { snprintf(err, errn, "不支持的语音模型: %s", id ? id : ""); return false; }
    if (!spec_installed(sp)) { snprintf(err, errn, "该语音模型尚未下载"); return false; }
    char ap[TR_PATH + 64]; state_path(".active", ap, sizeof ap);
    write_text(ap, sp->id);
    if (tr_model_live()) {
        const int mp = tr_model_active_port(model_port);
        tr_http_local(mp, "POST", "/api/models/asr/unload", "{}", NULL, 5);
        tr_http_local(mp, "GET", "/v1/audio/transcriptions", NULL, NULL, 5);
    }
    return true;
}

bool tr_asr_delete(const char *id, int model_port, char *err, size_t errn) {
    const asr_model_spec *sp = find_spec(id);
    if (!sp) { snprintf(err, errn, "不支持的语音模型: %s", id ? id : ""); return false; }
    char dlid[64] = "";
    if (active_dl_id(dlid, sizeof dlid) && !strcmp(dlid, sp->id)) { snprintf(err, errn, "该语音模型正在下载，请先取消"); return false; }
    char ap[TR_PATH + 64], cur[64] = "", dir[TR_PATH + 96], errp[TR_PATH + 96];
    state_path(".active", ap, sizeof ap);
    read_line_trim(ap, cur, sizeof cur);
    const bool was_active = !cur[0] || !strcmp(cur, sp->id);
    if (was_active && tr_model_live()) {
        const int mp = tr_model_active_port(model_port);
        tr_http_local(mp, "POST", "/api/models/asr/unload", "{}", NULL, 5);
    }
    snprintf(dir, sizeof dir, "%s/gguf/asr/%s", tr_root, sp->id);
    err_path_of(sp->id, errp, sizeof errp);
    unlink(errp);
    DIR *d = opendir(dir);
    if (!d) { snprintf(err, errn, "语音模型未安装"); return false; }
    struct dirent *de;
    while ((de = readdir(d))) {
        if (!strcmp(de->d_name, ".") || !strcmp(de->d_name, "..")) continue;
        char sub[TR_PATH + 360]; snprintf(sub, sizeof sub, "%s/%s", dir, de->d_name);
        unlink(sub);
    }
    closedir(d);
    rmdir(dir);
    if (was_active) {
        unlink(ap);
        char next[TR_PATH + 300] = "";
        if (tr_asr_ready_dir(next, sizeof next)) {
            const char *sl = strrchr(next, '/');
            write_text(ap, sl ? sl + 1 : next);
            if (tr_model_live()) tr_http_local(tr_model_active_port(model_port), "GET", "/v1/audio/transcriptions", NULL, NULL, 5);
        }
    }
    return true;
}
