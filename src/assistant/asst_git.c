/* asst_git.c — 实时 Git 引擎(零 getenv/setenv, 直接 execve git, 永不与用户的 git 抢锁: GIT_OPTIONAL_LOCKS=0)。
 * 热路径(每 3 s 轮询): 先直读 .git/HEAD 与 stat(HEAD, index)(<0.1 ms, 零 fork); 仅当 mtime 变化或超缓存窗口时 fork git status。 */
#include "asst_project.h"
#include <ctype.h>
#include <errno.h>
#include <fcntl.h>
#include <poll.h>
#include <signal.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

#define GIT_CACHE_MAX 32
#define GIT_FILES_MAX 200
#define GIT_OUT_MAX (128u << 10)
#define GIT_TMO_MS 2000

static char git_bin[ASST_PATH];
static pthread_once_t git_once = PTHREAD_ONCE_INIT;

static void find_git_bin(void) {
    char dirs[] = ASST_SBX_PATH; char p[ASST_PATH]; struct stat st;
    for (char *s = dirs, *d; (d = strsep(&s, ":")); ) {
        if (!d[0]) continue;
        snprintf(p, sizeof p, "%.900s/git", d);
        if (!stat(p, &st) && S_ISREG(st.st_mode) && !access(p, X_OK)) { snprintf(git_bin, sizeof git_bin, "%s", p); return; }
    }
}
static const char *get_git_bin(void) { pthread_once(&git_once, find_git_bin); return git_bin[0] ? git_bin : "/usr/bin/git"; }

static double now_ms(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return (double)t.tv_sec * 1000.0 + t.tv_nsec / 1e6; }

static long mtime_ms(const char *path) {
    struct stat st;
    if (!path || !path[0] || stat(path, &st)) return 0;
#ifdef _WIN32
    return (long)st.st_mtime * 1000L;
#elif defined(__APPLE__)
    return (long)st.st_mtimespec.tv_sec * 1000L + st.st_mtimespec.tv_nsec / 1000000L;
#else
    return (long)st.st_mtim.tv_sec * 1000L + st.st_mtim.tv_nsec / 1000000L;
#endif
}

static int git_exec(const char *dir, const char *const argv[], ds4_buf *out, int tmo_ms) {
#ifdef _WIN32
    const char *av[64]; int n = 0;
    av[n++] = "git";
    for (int i = 1; argv[i] && n < 63; i++) av[n++] = argv[i];
    av[n] = NULL;
    char *buf = NULL; size_t len = 0;
    const int rc = ds4_win_exec_capture(av, dir, NULL, 0, &buf, &len, GIT_OUT_MAX, tmo_ms > 0 ? (tmo_ms + 999) / 1000 : 10, NULL);
    if (buf) { if (out && len > 0) ds4_buf_append(out, buf, len); free(buf); }
    return rc;
#else
    const char *bin = get_git_bin();
    char e_home[ASST_PATH + 16]; snprintf(e_home, sizeof e_home, "HOME=%.1000s", asst_home[0] ? asst_home : "/tmp");
    char *const envp[] = { "PATH=" ASST_SBX_PATH, e_home, "GIT_OPTIONAL_LOCKS=0", "GIT_TERMINAL_PROMPT=0", "LC_ALL=C", NULL };
    int pf[2];
    if (pipe(pf) < 0) return -1;
    const pid_t pid = fork();
    if (pid < 0) { close(pf[0]); close(pf[1]); return -1; }
    if (pid == 0) {
        setpgid(0, 0);
        if (chdir(dir)) _exit(126);
        const int nul = open("/dev/null", O_RDONLY);
        if (nul >= 0) { dup2(nul, 0); if (nul > 2) close(nul); }
        dup2(pf[1], 1); dup2(pf[1], 2);
        close(pf[0]); close(pf[1]);
        execve(bin, (char *const *)argv, envp);
        _exit(127);
    }
    close(pf[1]);
    const double deadline = now_ms() + (tmo_ms > 0 ? tmo_ms : GIT_TMO_MS);
    bool exited = false; int st = 0; char buf[8192];
    for (;;) {
        const double left = deadline - now_ms();
        if (left <= 0) break;
        struct pollfd p = { pf[0], POLLIN, 0 };
        const int pr = poll(&p, 1, left < 100 ? (int)left + 1 : 100);
        if (pr < 0) { if (errno == EINTR) continue; break; }
        if (!exited && waitpid(pid, &st, WNOHANG) == pid) exited = true;
        if (pr == 0) { if (exited) break; continue; }
        const ssize_t n = read(pf[0], buf, sizeof buf);
        if (n < 0) { if (errno == EINTR) continue; break; }
        if (n == 0) break;
        if (out && out->len < GIT_OUT_MAX) {
            const size_t room = GIT_OUT_MAX - out->len;
            ds4_buf_append(out, buf, (size_t)n < room ? (size_t)n : room);
        }
    }
    close(pf[0]);
    kill(-pid, SIGKILL);
    if (!exited) { while (waitpid(pid, &st, 0) < 0 && errno == EINTR) {} }
    return WIFEXITED(st) ? WEXITSTATUS(st) : -1;
#endif
}

static bool resolve_gitdir(const char *dir, char *out, size_t n) {
    char gp[ASST_PATH + 16]; snprintf(gp, sizeof gp, "%.1000s/.git", dir);
    struct stat st;
    if (lstat(gp, &st)) return false;
    if (S_ISDIR(st.st_mode)) { size_t gl = strlen(gp); if (gl >= n) return false; memcpy(out, gp, gl + 1); return true; }
    if (S_ISREG(st.st_mode)) {
        size_t len = 0; char *s = asst_slurp(gp, &len);
        if (!s) return false;
        const char *p = s;
        if (!strncmp(p, "gitdir:", 7)) {
            p += 7; while (*p == ' ' || *p == '\t') p++;
            char raw[ASST_PATH * 2]; snprintf(raw, sizeof raw, "%s", p);
            raw[strcspn(raw, "\r\n")] = 0;
            char joined[ASST_PATH * 2], real[4096];
            if (raw[0] == '/') snprintf(joined, sizeof joined, "%s", raw);
            else snprintf(joined, sizeof joined, "%.900s/%.900s", dir, raw);
            if (realpath(joined, real) && strlen(real) < n) { snprintf(out, n, "%s", real); free(s); return true; }
        }
        free(s);
    }
    return false;
}

static void read_head_fast(const char *gitdir, asst_git_state *st) {
    char hp[ASST_PATH + 32]; snprintf(hp, sizeof hp, "%.980s/HEAD", gitdir);
    size_t n = 0; char *s = asst_slurp(hp, &n);
    if (!s) return;
    s[strcspn(s, "\r\n")] = 0;
    if (!strncmp(s, "ref: refs/heads/", 16)) {
        st->detached = false;
        snprintf(st->branch, sizeof st->branch, "%s", s + 16);
    } else if (!strncmp(s, "ref: ", 5)) {
        st->detached = true;
        snprintf(st->branch, sizeof st->branch, "%s", s + 5);
    } else if (strlen(s) >= 7) {
        st->detached = true;
        snprintf(st->head_sha, sizeof st->head_sha, "%.7s", s);
        snprintf(st->branch, sizeof st->branch, "@%.7s", s);
    }
    free(s);
}

typedef struct {
    char dir[ASST_PATH];
    long head_mt, idx_mt;
    double at_ms;
    asst_git_state st;
    asst_git_file files[GIT_FILES_MAX];
    int nfiles;
} git_cache_ent;

static git_cache_ent g_cache[GIT_CACHE_MAX];
static pthread_mutex_t gmu = PTHREAD_MUTEX_INITIALIZER;

static void cache_invalidate(const char *dir) {
    pthread_mutex_lock(&gmu);
    for (int i = 0; i < GIT_CACHE_MAX; i++) if (!strcmp(g_cache[i].dir, dir)) g_cache[i].dir[0] = 0;
    pthread_mutex_unlock(&gmu);
}

static void fmt_xy(char x, char y, char out[4]) {
    out[0] = x == ' ' ? '.' : x; out[1] = y == ' ' ? '.' : y; out[2] = 0;
}

static void parse_v2(const char *raw, size_t len, asst_git_state *st, asst_git_file *files, int *nf) {
    *nf = 0;
    const char *p = raw, *end = raw + len;
    while (p < end) {
        const char *nul = memchr(p, '\0', (size_t)(end - p));
        const size_t rlen = nul ? (size_t)(nul - p) : (size_t)(end - p);
        const char *next = nul ? nul + 1 : end;
        if (!rlen) { p = next; continue; }
        if (!strncmp(p, "# branch.oid ", 13)) {
            if (strncmp(p + 13, "(initial)", 9)) snprintf(st->head_sha, sizeof st->head_sha, "%.7s", p + 13);
        } else if (!strncmp(p, "# branch.head ", 14)) {
            if (!strcmp(p + 14, "(detached)")) {
                st->detached = true;
                if (st->head_sha[0]) snprintf(st->branch, sizeof st->branch, "@%s", st->head_sha);
            } else {
                st->detached = false;
                snprintf(st->branch, sizeof st->branch, "%.*s", (int)(rlen - 14), p + 14);
            }
        } else if (!strncmp(p, "# branch.ab ", 12)) {
            int a = 0, b = 0;
            if (sscanf(p + 12, "+%d -%d", &a, &b) == 2) { st->ahead = a; st->behind = b < 0 ? -b : b; }
        } else if (rlen > 3 && (p[0] == '1' || p[0] == '2' || p[0] == 'u') && p[1] == ' ') {
            const char x = p[2], y = p[3];
            if (p[0] == 'u') { st->modified++; }
            else { if (x != '.') st->staged++; if (y != '.') st->modified++; }
            st->changed++;
            /* porcelain v2: 字段按空格分, path 是第 8(type 1) 或第 9(type 2) 个空格后的全部内容 */
            const int need_sp = p[0] == '1' ? 8 : p[0] == '2' ? 9 : 10;
            int sp = 0; const char *q = p;
            while (q < p + rlen && sp < need_sp) { if (*q == ' ') sp++; q++; }
            if (sp == need_sp && q < p + rlen && *nf < GIT_FILES_MAX) {
                fmt_xy(x, y, files[*nf].xy);
                snprintf(files[*nf].path, sizeof files[0].path, "%.*s", (int)(p + rlen - q), q);
                (*nf)++;
            }
            if (p[0] == '2' && next < end) {   /* rename 在 -z 里紧跟原路径记录, 跳过 */
                const char *nul2 = memchr(next, '\0', (size_t)(end - next));
                next = nul2 ? nul2 + 1 : end;
            }
        } else if (rlen > 2 && p[0] == '?' && p[1] == ' ') {
            st->untracked++; st->changed++;
            if (*nf < GIT_FILES_MAX) {
                snprintf(files[*nf].xy, sizeof files[0].xy, "??");
                snprintf(files[*nf].path, sizeof files[0].path, "%.*s", (int)(rlen - 2), p + 2);
                (*nf)++;
            }
        }
        p = next;
    }
    st->dirty = st->changed > 0;
}

void asst_git_probe(const char *dir, bool force, asst_git_state *st, asst_git_file *files, int max_files, int *nfiles) {
    memset(st, 0, sizeof *st);
    if (nfiles) *nfiles = 0;
    struct stat dst;
    if (!dir || !dir[0] || stat(dir, &dst) || !S_ISDIR(dst.st_mode)) return;
    st->exists = true;
    char gitdir[ASST_PATH];
    if (!resolve_gitdir(dir, gitdir, sizeof gitdir)) return;
    st->is_git = true;
    char hp[ASST_PATH + 32], ip[ASST_PATH + 32];
    snprintf(hp, sizeof hp, "%.980s/HEAD", gitdir); snprintf(ip, sizeof ip, "%.980s/index", gitdir);
    const long hmt = mtime_ms(hp), imt = mtime_ms(ip);
    const double now = now_ms();

    pthread_mutex_lock(&gmu);
    for (int i = 0; !force && i < GIT_CACHE_MAX; i++) {
        const git_cache_ent *c = &g_cache[i];
        if (!strcmp(c->dir, dir) && c->head_mt == hmt && c->idx_mt == imt && now - c->at_ms < 2000.0) {
            *st = c->st;
            const int take = c->nfiles < max_files ? c->nfiles : max_files;
            if (files && take > 0) memcpy(files, c->files, (size_t)take * sizeof files[0]);
            if (nfiles) *nfiles = take;
            pthread_mutex_unlock(&gmu);
            read_head_fast(gitdir, st);
            return;
        }
    }
    pthread_mutex_unlock(&gmu);

    read_head_fast(gitdir, st);
    ds4_buf out = {0};
    const char *const argv[] = { "git", "status", "--porcelain=v2", "--branch", "-uall", "-z", NULL };
    const int rc = git_exec(dir, argv, &out, GIT_TMO_MS);
    asst_git_file *tmp = calloc(GIT_FILES_MAX, sizeof *tmp); int nf = 0;
    if (rc == 0 && tmp) parse_v2(out.ptr ? out.ptr : "", out.len, st, tmp, &nf);
    ds4_buf_free(&out);

    pthread_mutex_lock(&gmu);
    int slot = -1; double old_t = 1e30;
    for (int i = 0; i < GIT_CACHE_MAX; i++) {
        if (!strcmp(g_cache[i].dir, dir)) { slot = i; break; }
        if (!g_cache[i].dir[0] && slot < 0) slot = i;
        if (g_cache[i].dir[0] && g_cache[i].at_ms < old_t) { old_t = g_cache[i].at_ms; if (slot < 0) slot = i; }
    }
    if (slot < 0) slot = 0;
    if (tmp) {
        snprintf(g_cache[slot].dir, sizeof g_cache[slot].dir, "%s", dir);
        g_cache[slot].head_mt = hmt; g_cache[slot].idx_mt = imt; g_cache[slot].at_ms = now_ms();
        g_cache[slot].st = *st; g_cache[slot].nfiles = nf;
        if (nf > 0) memcpy(g_cache[slot].files, tmp, (size_t)nf * sizeof tmp[0]);
    }
    pthread_mutex_unlock(&gmu);

    const int take = nf < max_files ? nf : max_files;
    if (files && tmp && take > 0) memcpy(files, tmp, (size_t)take * sizeof files[0]);
    if (nfiles) *nfiles = take;
    free(tmp);
}

void asst_git_state_json(const char *pid, const char *dir, bool force, bool with_branches, ds4_buf *out) {
    asst_git_state st;
    asst_git_file *files = calloc(GIT_FILES_MAX, sizeof *files);
    int nf = 0;
    asst_git_probe(dir, force, &st, files, files ? GIT_FILES_MAX : 0, &nf);

    ds4_buf_puts(out, "{\"id\":"); ds4_json_escape(out, pid ? pid : "");
    ds4_buf_printf(out, ",\"exists\":%s,\"is_git\":%s,\"detached\":%s,\"dirty\":%s,\"branch\":",
                   st.exists ? "true" : "false", st.is_git ? "true" : "false", st.detached ? "true" : "false", st.dirty ? "true" : "false");
    ds4_json_escape(out, st.branch);
    ds4_buf_puts(out, ",\"head_sha\":"); ds4_json_escape(out, st.head_sha);
    ds4_buf_printf(out, ",\"ahead\":%d,\"behind\":%d,\"staged\":%d,\"modified\":%d,\"untracked\":%d,\"changed\":%d,\"files\":[",
                   st.ahead, st.behind, st.staged, st.modified, st.untracked, st.changed);
    for (int i = 0; i < nf; i++) {
        if (i) ds4_buf_putc(out, ',');
        ds4_buf_puts(out, "{\"xy\":"); ds4_json_escape(out, files[i].xy);
        ds4_buf_puts(out, ",\"path\":"); ds4_json_escape(out, files[i].path); ds4_buf_putc(out, '}');
    }
    free(files);
    ds4_buf_putc(out, ']');
    if (with_branches && st.is_git) {
        ds4_buf br = {0};
        const char *const argv[] = { "git", "for-each-ref", "--sort=-committerdate", "--format=%(refname:short)", "refs/heads", NULL };
        ds4_buf_puts(out, ",\"branches\":[");
        if (git_exec(dir, argv, &br, GIT_TMO_MS) == 0 && br.ptr) {
            int k = 0;
            for (char *ln = br.ptr, *nl; ln && *ln && k < 100; ln = nl ? nl + 1 : NULL) {
                nl = strchr(ln, '\n'); if (nl) *nl = 0;
                if (*ln) { if (k++) ds4_buf_putc(out, ','); ds4_json_escape(out, ln); }
            }
        }
        ds4_buf_free(&br);
        ds4_buf_putc(out, ']');
    }
    ds4_buf_putc(out, '}');
}

static bool rel_safe(const char *rel) {
    if (!rel || !rel[0] || rel[0] == '/' || rel[0] == '-' || strstr(rel, "..")) return false;
    return !strchr(rel, '\n') && !strchr(rel, '\r');
}

bool asst_git_diff_json(const char *dir, const char *rel_path, ds4_buf *out, char *err, size_t errn) {
    if (rel_path && rel_path[0] && !rel_safe(rel_path)) { snprintf(err, errn, "invalid relative path"); return false; }
    asst_git_state st; asst_git_probe(dir, false, &st, NULL, 0, NULL);
    if (!st.is_git) { snprintf(err, errn, "not a git repository"); return false; }
    ds4_buf d = {0};
    const char *path = rel_path && rel_path[0] ? rel_path : NULL;
    const char *argv_head[] = { "git", "diff", "--no-color", "HEAD", "--", path, NULL };
    const char *argv_unstaged[] = { "git", "diff", "--no-color", "--", path, NULL };
    int rc = git_exec(dir, argv_head, &d, 4000);
    if (rc != 0) {
        d.len = 0; if (d.ptr) d.ptr[0] = 0;
        rc = git_exec(dir, argv_unstaged, &d, 4000);
        ds4_buf cached = {0};
        const char *argv_c[] = { "git", "diff", "--no-color", "--cached", "--", path, NULL };
        if (git_exec(dir, argv_c, &cached, 4000) == 0 && cached.len) {
            if (d.len) ds4_buf_putc(&cached, '\n');
            ds4_buf_append(&cached, d.ptr, d.len);
            ds4_buf_free(&d); d = cached;
        } else ds4_buf_free(&cached);
    }
    /* 未跟踪新文件: git diff 为空, 读入前 32 KB 拼成新增行方便在 Diff 抽屉直接查看 */
    if (path && !d.len) {
        char fp[ASST_PATH * 2]; snprintf(fp, sizeof fp, "%.1000s/%.1000s", dir, path);
        struct stat fst;
        if (!lstat(fp, &fst) && S_ISREG(fst.st_mode)) {
            size_t fn = 0; char *body = asst_slurp(fp, &fn);
            if (body) {
                ds4_buf_printf(&d, "new file (%zu bytes)\n--- /dev/null\n+++ b/%s\n", fn, path);
                if (memchr(body, 0, fn < 4096 ? fn : 4096)) ds4_buf_puts(&d, "(binary file)\n");
                else {
                    const size_t cap = fn < 32768 ? fn : 32768;
                    for (size_t i = 0; i < cap; ) {
                        const char *nl = memchr(body + i, '\n', cap - i);
                        const size_t ln = nl ? (size_t)(nl - (body + i)) : (cap - i);
                        ds4_buf_putc(&d, '+'); ds4_buf_append(&d, body + i, ln); ds4_buf_putc(&d, '\n');
                        i += ln + (nl ? 1 : 0);
                    }
                    if (fn > cap) ds4_buf_puts(&d, "... (truncated)\n");
                }
                free(body);
            }
        }
    }
    const bool trunc = d.len >= GIT_OUT_MAX;
    ds4_buf_putc(&d, 0); d.len--;
    ds4_buf_puts(out, "{\"path\":"); ds4_json_escape(out, path ? path : "");
    ds4_buf_puts(out, ",\"diff\":"); ds4_json_escape(out, d.ptr ? d.ptr : "");
    ds4_buf_printf(out, ",\"truncated\":%s}", trunc ? "true" : "false");
    ds4_buf_free(&d);
    return true;
}

static bool branch_name_ok(const char *b) {
    if (!b || !b[0] || strlen(b) > 120 || b[0] == '-' || b[0] == '.' || strstr(b, "..") || strstr(b, "@{")) return false;
    for (const unsigned char *p = (const unsigned char *)b; *p; p++) {
        if (*p <= 0x20 || *p == 0x7f || strchr("~^:?*[\\", *p)) return false;
    }
    return true;
}

bool asst_git_checkout(const char *dir, const char *branch, bool create, char *err, size_t errn) {
    if (!branch_name_ok(branch)) { snprintf(err, errn, "invalid branch name"); return false; }
    ds4_buf out = {0};
    const char *argv_sw[] = { "git", "checkout", branch, NULL };
    const char *argv_cr[] = { "git", "checkout", "-b", branch, NULL };
    const int rc = git_exec(dir, create ? argv_cr : argv_sw, &out, 5000);
    ds4_buf_putc(&out, 0);
    cache_invalidate(dir);
    if (rc != 0) { snprintf(err, errn, "%s", out.ptr && out.ptr[0] ? out.ptr : "git checkout failed"); ds4_buf_free(&out); return false; }
    ds4_buf_free(&out);
    return true;
}

void asst_git_emit_event(const char *sid, const asst_project *p) {
    if (!sid || !asst_id_ok(sid) || !p || !p->id[0]) return;
    asst_git_state st; asst_git_probe(p->path, true, &st, NULL, 0, NULL);
    ds4_buf b = {0};
    ds4_buf_puts(&b, "{\"ev\":\"project_state\",\"project\":"); ds4_json_escape(&b, p->id);
    ds4_buf_printf(&b, ",\"exists\":%s,\"is_git\":%s,\"detached\":%s,\"dirty\":%s,\"branch\":",
                   st.exists ? "true" : "false", st.is_git ? "true" : "false", st.detached ? "true" : "false", st.dirty ? "true" : "false");
    ds4_json_escape(&b, st.branch);
    ds4_buf_printf(&b, ",\"ahead\":%d,\"behind\":%d,\"changed\":%d}", st.ahead, st.behind, st.changed);
    asst_ev(sid, b.ptr);
    ds4_buf_free(&b);
}
