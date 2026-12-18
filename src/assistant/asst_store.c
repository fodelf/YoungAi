/* asst_store.c — 助理的盘上数据: ~/.ds4/assistant/ 下全是纯文本(方案稿 §2)。你能打开、改、删、拷走; 助理不另存任何一份。
 *   sessions/<id>/ messages.jsonl(OpenAI messages 一行一条) · events.jsonl(页面事件流, 唯一真相) · meta.json · system.txt(会话创建时冻结的 system)
 *   audit.jsonl(每次工具调用一行) · policy.json · approvals.jsonl · memory/ · workspace/ · token
 * 为什么 system 冻结成文件: 中途记忆变了也不重渲染, 会话内 KV 前缀永远命中(变一次 = 整段重预填, 12k 上下文 ~15 s)。
 * 锁: 文件追加用 fmu; 追加完在 asst_mu 下广播 asst_cv(SSE 线程与等审批的工人线程都睡在它上面)。调用方不许拿着 asst_mu 调这里。 */
#include "asst_project.h"
#include <ctype.h>
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <pwd.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

char asst_root[ASST_PATH], asst_ws[ASST_PATH], asst_home[ASST_PATH], asst_token[65], asst_repo[ASST_PATH];
void asst_set_repo(const char *root) { char real[4096]; if (root && realpath(root, real) && strlen(real) < ASST_PATH) snprintf(asst_repo, sizeof asst_repo, "%s", real); }
pthread_mutex_t asst_mu = PTHREAD_MUTEX_INITIALIZER;
pthread_cond_t asst_cv = PTHREAD_COND_INITIALIZER;
static pthread_mutex_t fmu = PTHREAD_MUTEX_INITIALIZER;

char *asst_slurp(const char *path, size_t *len) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    ds4_buf b = {0}; char tmp[65536]; size_t n;
    while ((n = fread(tmp, 1, sizeof tmp, f)) > 0) ds4_buf_append(&b, tmp, n);
    if (ferror(f)) { fclose(f); ds4_buf_free(&b); return NULL; }   /* 读错(路径是目录 = EISDIR)与打不开同口径回 NULL, 调用方本来就处理; 不查就把半截内容当整份交出去 */
    fclose(f);
    if (len) *len = b.len;
    ds4_buf_putc(&b, 0);
    return b.ptr;
}

bool asst_write_file(const char *path, const char *data, size_t n, int mode) {
    char tmp[ASST_PATH + 32]; snprintf(tmp, sizeof tmp, "%s.tmp%ld", path, (long)getpid());
    const int fd = open(tmp, O_WRONLY | O_CREAT | O_TRUNC, mode);
    if (fd < 0) return false;
    size_t off = 0;
    while (off < n) { ssize_t w = write(fd, data + off, n - off); if (w < 0) { if (errno == EINTR) continue; close(fd); unlink(tmp); return false; } off += (size_t)w; }
    if (close(fd) || rename(tmp, path)) { unlink(tmp); return false; }
    return true;
}

static void append_line(const char *path, const char *line) {
    pthread_mutex_lock(&fmu);
    FILE *f = fopen(path, "a");
    if (f) { fputs(line, f); fputc('\n', f); fclose(f); }
    pthread_mutex_unlock(&fmu);
}

static void mkd(const char *base, const char *sub) { char p[ASST_PATH + 64]; snprintf(p, sizeof p, "%s%s", base, sub); mkdir(p, 0700); }

bool asst_init(const char *root, char *err, size_t errn) {
    struct passwd *pw = getpwuid(getuid());
    if (!pw || !pw->pw_dir) { snprintf(err, errn, "no home directory for uid %d", (int)getuid()); return false; }
    snprintf(asst_home, sizeof asst_home, "%s", pw->pw_dir);
    if (!asst_repo[0]) asst_set_repo(".");   /* 单测与源码树里直接起: 当前目录就是仓库根 */
    if (root) snprintf(asst_root, sizeof asst_root, "%s", root);
    else { char d[ASST_PATH + 8]; snprintf(d, sizeof d, "%s/.ds4", asst_home); mkdir(d, 0755); snprintf(asst_root, sizeof asst_root, "%.1000s/.ds4/assistant", asst_home); }
    mkdir(asst_root, 0700);
    char real[4096];
    if (!realpath(asst_root, real) || strlen(real) >= ASST_PATH) { snprintf(err, errn, "cannot create %s: %s", asst_root, strerror(errno)); return false; }
    snprintf(asst_root, sizeof asst_root, "%s", real);
    chmod(asst_root, 0700);   /* 会话、记忆、口令都在里面: 本机别的用户不许看 */
    mkd(asst_root, "/memory"); mkd(asst_root, "/sessions"); mkd(asst_root, "/workspace"); mkd(asst_root, "/workspace/.trash"); mkd(asst_root, "/skills"); mkd(asst_root, "/connectors");
    snprintf(asst_ws, sizeof asst_ws, "%.1000s/workspace", asst_root);
    snprintf(asst_skills, sizeof asst_skills, "%.1000s/skills", asst_root);   /* 沙盒每次都挂它作只读根(Landlock 只给存在的路径立规则), 所以这里必须先建 */
    char tp[ASST_PATH + 16]; snprintf(tp, sizeof tp, "%s/token", asst_root);
    size_t n = 0; char *t = asst_slurp(tp, &n);
    if (t && n >= 32) { snprintf(asst_token, sizeof asst_token, "%.64s", t); asst_token[strcspn(asst_token, "\r\n ")] = 0; }
    else {
        unsigned char rnd[16]; const int fd = open("/dev/urandom", O_RDONLY);
        if (fd < 0 || read(fd, rnd, sizeof rnd) != (ssize_t)sizeof rnd) { if (fd >= 0) close(fd); free(t); snprintf(err, errn, "cannot read /dev/urandom"); return false; }
        close(fd);
        for (int i = 0; i < 16; i++) snprintf(asst_token + 2 * i, 3, "%02x", rnd[i]);
        if (!asst_write_file(tp, asst_token, 32, 0600)) { free(t); snprintf(err, errn, "cannot write %s", tp); return false; }
    }
    free(t);
    return true;
}

bool asst_id_ok(const char *id) {
    if (!id || strlen(id) != ASST_ID_LEN) return false;
    for (int i = 0; i < ASST_ID_LEN; i++) if (!((id[i] >= '0' && id[i] <= '9') || (id[i] >= 'a' && id[i] <= 'f'))) return false;
    return true;   /* id 拼进路径: 只认 12 位小写十六进制, ../ 之类进不来 */
}

void asst_spath(const char *id, const char *file, char *out, size_t n) { snprintf(out, n, "%s/sessions/%s/%s", asst_root, id, file); }

static void meta_write(const char *id, const char *body) { char p[ASST_PATH + 64]; asst_spath(id, "meta.json", p, sizeof p); asst_write_file(p, body, strlen(body), 0600); }

bool asst_session_new_ex(char id[ASST_ID_LEN + 1], const char *title, const char *first_msg, int sys_flags, const asst_project *proj) {
    unsigned char rnd[6]; const int fd = open("/dev/urandom", O_RDONLY);
    if (fd < 0 || read(fd, rnd, sizeof rnd) != (ssize_t)sizeof rnd) { if (fd >= 0) close(fd); return false; }
    close(fd);
    for (int i = 0; i < 6; i++) snprintf(id + 2 * i, 3, "%02x", rnd[i]);
    char d[ASST_PATH + 64]; snprintf(d, sizeof d, "%s/sessions/%s", asst_root, id);
    if (mkdir(d, 0700)) return false;
    ds4_buf m = {0};
    const long now = (long)time(NULL);
    ds4_buf_puts(&m, "{\"title\":"); ds4_json_escape(&m, title ? title : "");
    if (proj && proj->id[0]) {
        ds4_buf_puts(&m, ",\"project\":"); ds4_json_escape(&m, proj->id);
        ds4_buf_puts(&m, ",\"mode\":\"code\"");
    }
    ds4_buf_printf(&m, ",\"created\":%ld,\"updated\":%ld,\"taint_web\":false,\"taint_priv\":false}", now, now);
    meta_write(id, m.ptr); ds4_buf_free(&m);
    char *sys = (proj && proj->id[0]) ? asst_code_system_prompt(first_msg, proj, sys_flags) : asst_system_prompt(first_msg, sys_flags);
    char p[ASST_PATH + 64]; asst_spath(id, "system.txt", p, sizeof p);
    const bool ok = asst_write_file(p, sys, strlen(sys), 0600);
    free(sys);
    return ok;
}

bool asst_session_new(char id[ASST_ID_LEN + 1], const char *title, const char *first_msg, int sys_flags) {
    return asst_session_new_ex(id, title, first_msg, sys_flags, NULL);
}

long asst_ev(const char *id, const char *json) {
    char p[ASST_PATH + 64]; asst_spath(id, "events.jsonl", p, sizeof p);
    append_line(p, json);
    pthread_mutex_lock(&asst_mu); pthread_cond_broadcast(&asst_cv); pthread_mutex_unlock(&asst_mu);
    return 0;
}

void asst_msg(const char *id, const char *json) { char p[ASST_PATH + 64]; asst_spath(id, "messages.jsonl", p, sizeof p); append_line(p, json); }

static size_t find_turn_cut(char *buf, size_t len, bool is_events, long turn, char **rec_text) {
    static const char vpfx[] = "[verify before answering \xe2\x80\x94 check ";
    long seen = 0;
    size_t pos = 0;
    while (pos < len) {
        const size_t line_start = pos;
        char *nl = memchr(buf + pos, '\n', len - pos);
        const size_t line_end = nl ? (size_t)(nl - buf) : len;
        pos = nl ? line_end + 1 : len;
        if (line_end == line_start) continue;
        const char saved = buf[line_end];
        buf[line_end] = 0;
        const char *ln = buf + line_start;
        if (is_events) {
            char *ev = NULL;
            if (asst_jstr(ln, "ev", &ev) && !strcmp(ev, "user")) {
                if (seen == turn) {
                    if (rec_text) asst_jstr(ln, "text", rec_text);
                    free(ev);
                    buf[line_end] = saved;
                    return line_start;
                }
                seen++;
            }
            free(ev);
        } else {
            char *role = NULL;
            if (asst_jstr(ln, "role", &role) && !strcmp(role, "user")) {
                char *content = NULL;
                const bool has_str = asst_jstr(ln, "content", &content);
                const bool is_verify = has_str && content && !strncmp(content, vpfx, sizeof(vpfx) - 1);
                free(content);
                if (!is_verify) {
                    if (seen == turn) {
                        free(role);
                        buf[line_end] = saved;
                        return line_start;
                    }
                    seen++;
                }
            }
            free(role);
        }
        buf[line_end] = saved;
    }
    return (size_t)-1;
}

bool asst_session_recall(const char *id, long turn, char **recalled_text, int *http_code, char *err, size_t errn) {
    if (recalled_text) *recalled_text = NULL;
    if (http_code) *http_code = 400;
    if (!asst_id_ok(id)) { snprintf(err, errn, "bad session id"); return false; }
    if (turn < 0) { snprintf(err, errn, "bad turn index"); return false; }
    char mp[ASST_PATH + 64], ev_path[ASST_PATH + 64], msg_path[ASST_PATH + 64];
    asst_spath(id, "meta.json", mp, sizeof mp);
    struct stat st;
    if (stat(mp, &st) != 0) {
        if (http_code) *http_code = 404;
        snprintf(err, errn, "no such session");
        return false;
    }
    pthread_mutex_lock(&asst_mu);
    const bool idle = !strcmp(asst_run_state(id), "idle");
    pthread_mutex_unlock(&asst_mu);
    if (!idle) {
        if (http_code) *http_code = 409;
        snprintf(err, errn, "session is busy");
        return false;
    }
    asst_spath(id, "events.jsonl", ev_path, sizeof ev_path);
    asst_spath(id, "messages.jsonl", msg_path, sizeof msg_path);

    pthread_mutex_lock(&fmu);
    size_t ev_len = 0, msg_len = 0;
    char *ev_all = asst_slurp(ev_path, &ev_len);
    if (!ev_all || !ev_len) {
        free(ev_all);
        pthread_mutex_unlock(&fmu);
        snprintf(err, errn, "no messages to recall");
        return false;
    }
    char *rec_text = NULL;
    const size_t ev_cut = find_turn_cut(ev_all, ev_len, true, turn, &rec_text);
    if (ev_cut == (size_t)-1) {
        free(rec_text); free(ev_all);
        pthread_mutex_unlock(&fmu);
        snprintf(err, errn, "turn out of range");
        return false;
    }
    char *msg_all = asst_slurp(msg_path, &msg_len);
    const size_t msg_cut = (msg_all && msg_len) ? find_turn_cut(msg_all, msg_len, false, turn, NULL) : (size_t)-1;
    bool ok = asst_write_file(ev_path, ev_all, ev_cut, 0600);
    if (ok && msg_all && msg_cut != (size_t)-1) ok = asst_write_file(msg_path, msg_all, msg_cut, 0600);
    free(ev_all); free(msg_all);
    pthread_mutex_unlock(&fmu);

    if (!ok) {
        free(rec_text);
        if (http_code) *http_code = 500;
        snprintf(err, errn, "cannot write session files");
        return false;
    }
    char upd[32]; snprintf(upd, sizeof upd, "%ld", (long)time(NULL));
    asst_meta_set(id, "updated", upd);
    pthread_mutex_lock(&asst_mu);
    pthread_cond_broadcast(&asst_cv);
    pthread_mutex_unlock(&asst_mu);
    if (recalled_text) *recalled_text = rec_text ? rec_text : strdup("");
    else free(rec_text);
    if (http_code) *http_code = 200;
    return true;
}

char *asst_messages(const char *id) {
    char p[ASST_PATH + 64]; asst_spath(id, "system.txt", p, sizeof p);
    char *sys = asst_slurp(p, NULL);
    ds4_buf b = {0};
    ds4_buf_puts(&b, "[{\"role\":\"system\",\"content\":"); ds4_json_escape(&b, sys ? sys : ""); ds4_buf_putc(&b, '}');
    free(sys);
    asst_spath(id, "messages.jsonl", p, sizeof p);
    char *all = asst_slurp(p, NULL);
    for (char *line = all, *nl; line && *line; line = nl ? nl + 1 : line + strlen(line)) {
        nl = strchr(line, '\n'); if (nl) *nl = 0;
        if (*line) { ds4_buf_putc(&b, ','); ds4_buf_puts(&b, line); }
        if (!nl) break;
    }
    free(all);
    ds4_buf_putc(&b, ']');
    return ds4_buf_take(&b);
}

void asst_audit(const char *json) {
    ds4_buf b = {0}; ds4_buf_printf(&b, "{\"t\":%ld,", (long)time(NULL));
    ds4_buf_puts(&b, json[0] == '{' ? json + 1 : json);
    char p[ASST_PATH + 32]; snprintf(p, sizeof p, "%s/audit.jsonl", asst_root);
    append_line(p, b.ptr); ds4_buf_free(&b);
}

bool asst_meta_get(const char *id, const char *key, char **val) {
    char p[ASST_PATH + 64]; asst_spath(id, "meta.json", p, sizeof p);
    char *m = asst_slurp(p, NULL);
    const bool ok = asst_jraw(m, key, val);
    free(m);
    return ok;
}

/* 改一个顶层字段: 逐 key 抄原文, 碰到目标 key 换值; 没有就补在末尾 */
void asst_meta_set(const char *id, const char *key, const char *raw) {
    pthread_mutex_lock(&fmu);
    char p[ASST_PATH + 64]; asst_spath(id, "meta.json", p, sizeof p);
    char *m = asst_slurp(p, NULL);
    ds4_buf o = {0}; ds4_buf_putc(&o, '{');
    bool done = false, first = true;
    const char *q = m;
    if (q) { json_ws(&q); if (*q == '{') q++; }
    while (q && *q) {
        json_ws(&q); if (*q == '}' || !*q) break;
        char *k = NULL, *v = NULL;
        if (!json_string(&q, &k)) break;
        json_ws(&q); if (*q == ':') q++; json_ws(&q);
        if (!json_raw_value(&q, &v)) { free(k); break; }
        if (!first) ds4_buf_putc(&o, ',');
        first = false;
        ds4_json_escape(&o, k); ds4_buf_putc(&o, ':');
        if (!strcmp(k, key)) { ds4_buf_puts(&o, raw); done = true; } else ds4_buf_puts(&o, v);
        free(k); free(v);
        json_ws(&q); if (*q == ',') q++;
    }
    if (!done) { if (!first) ds4_buf_putc(&o, ','); ds4_json_escape(&o, key); ds4_buf_putc(&o, ':'); ds4_buf_puts(&o, raw); }
    ds4_buf_putc(&o, '}');
    asst_write_file(p, o.ptr, o.len, 0600);
    ds4_buf_free(&o); free(m);
    pthread_mutex_unlock(&fmu);
}

typedef struct { char id[ASST_ID_LEN + 1]; long updated; char *title, *project, *mode; } sess_row;
static int cmp_upd(const void *a, const void *b) { const long x = ((const sess_row *)a)->updated, y = ((const sess_row *)b)->updated; return x < y ? 1 : x > y ? -1 : 0; }

static int collect_sessions(sess_row *rows, int cap) {
    char d[ASST_PATH + 16]; snprintf(d, sizeof d, "%s/sessions", asst_root);
    DIR *dir = opendir(d);
    int n = 0; struct dirent *e;
    while (dir && (e = readdir(dir)) && n < cap) {
        if (!asst_id_ok(e->d_name)) continue;
        sess_row *r = &rows[n]; snprintf(r->id, sizeof r->id, "%s", e->d_name);
        char p[ASST_PATH + 64]; asst_spath(r->id, "meta.json", p, sizeof p);
        char *m = asst_slurp(p, NULL);
        if (!m) continue;
        r->updated = 0; asst_jint(m, "updated", &r->updated);
        r->title = NULL; asst_jstr(m, "title", &r->title);
        r->project = NULL; asst_jstr(m, "project", &r->project);
        r->mode = NULL; asst_jstr(m, "mode", &r->mode);
        free(m); n++;
    }
    if (dir) closedir(dir);
    if (n > 1) qsort(rows, (size_t)n, sizeof *rows, cmp_upd);
    return n;
}

static void free_sess_rows(sess_row *rows, int from, int to) {
    for (int i = from; i < to; i++) { free(rows[i].title); free(rows[i].project); free(rows[i].mode); }
}

void asst_sessions_json(ds4_buf *b) {
    sess_row rows[1000];
    const int n = collect_sessions(rows, 1000);
    ds4_buf_putc(b, '[');
    pthread_mutex_lock(&asst_mu);
    for (int i = 0; i < n; i++) {
        ds4_buf_printf(b, "%s{\"id\":\"%s\",\"updated\":%ld,\"state\":\"%s\",\"title\":", i ? "," : "", rows[i].id, rows[i].updated, asst_run_state(rows[i].id));
        ds4_json_escape(b, rows[i].title ? rows[i].title : "");
        ds4_buf_puts(b, ",\"project\":"); ds4_json_escape(b, rows[i].project ? rows[i].project : "");
        ds4_buf_puts(b, ",\"mode\":"); ds4_json_escape(b, rows[i].mode ? rows[i].mode : (rows[i].project && rows[i].project[0] ? "code" : "chat"));
        ds4_buf_putc(b, '}');
    }
    pthread_mutex_unlock(&asst_mu);
    free_sess_rows(rows, 0, n);
    ds4_buf_putc(b, ']');
}

static const char *ci_find(const char *hay, const char *needle) {
    if (!hay || !needle || !needle[0]) return NULL;
    const size_t nlen = strlen(needle);
    for (const char *p = hay; *p; p++) {
        size_t i = 0;
        while (i < nlen && p[i] && tolower((unsigned char)p[i]) == tolower((unsigned char)needle[i])) i++;
        if (i == nlen) return p;
    }
    return NULL;
}

static void make_snippet(const char *src, const char *hit, char *out, size_t cap) {
    if (!src || !hit || cap < 8) { if (cap) out[0] = 0; return; }
    const size_t slen = strlen(src);
    const size_t off = (size_t)(hit - src);
    size_t st = off > 36 ? off - 36 : 0;
    while (st > 0 && st < slen && ((unsigned char)src[st] & 0xC0) == 0x80) st--;
    size_t en = st + 120;
    if (en > slen) en = slen;
    while (en > st && ((unsigned char)src[en] & 0xC0) == 0x80) en--;
    size_t k = 0;
    if (st > 0 && k + 4 < cap) { memcpy(out + k, "…", 3); k += 3; }
    for (size_t i = st; i < en && k + 5 < cap; i++) {
        const char c = src[i];
        out[k++] = (c == '\n' || c == '\r' || c == '\t') ? ' ' : c;
    }
    if (en < slen && k + 4 < cap) { memcpy(out + k, "…", 3); k += 3; }
    out[k] = 0;
}

void asst_search_json(const char *q, ds4_buf *b) {
    char term[256] = "";
    if (q) {
        while (*q && isspace((unsigned char)*q)) q++;
        snprintf(term, sizeof term, "%s", q);
        size_t tl = strlen(term);
        while (tl > 0 && isspace((unsigned char)term[tl - 1])) term[--tl] = 0;
    }
    if (!term[0]) { ds4_buf_puts(b, "[]"); return; }
    sess_row rows[1000];
    const int n = collect_sessions(rows, 1000);
    ds4_buf_putc(b, '[');
    int hits = 0;
    for (int i = 0; i < n && hits < 20; i++) {
        const bool title_hit = ci_find(rows[i].title, term) != NULL;
        char snip[160] = "";
        char p[ASST_PATH + 64]; asst_spath(rows[i].id, "messages.jsonl", p, sizeof p);
        char *all = asst_slurp(p, NULL);
        for (char *ln = all, *nl; ln && *ln; ln = nl ? nl + 1 : ln + strlen(ln)) {
            nl = strchr(ln, '\n'); if (nl) *nl = 0;
            if (*ln) {
                char *role = NULL, *content = NULL;
                asst_jstr(ln, "role", &role);
                if (role && (!strcmp(role, "user") || !strcmp(role, "assistant"))) {
                    asst_jstr(ln, "content", &content);
                    const char *m = ci_find(content, term);
                    if (m) make_snippet(content, m, snip, sizeof snip);
                }
                free(role); free(content);
                if (snip[0]) break;
            }
            if (!nl) break;
        }
        free(all);
        if (!title_hit && !snip[0]) continue;
        ds4_buf_printf(b, "%s{\"id\":\"%s\",\"updated\":%ld,\"title\":", hits ? "," : "", rows[i].id, rows[i].updated);
        ds4_json_escape(b, rows[i].title ? rows[i].title : "");
        ds4_buf_puts(b, ",\"project\":"); ds4_json_escape(b, rows[i].project ? rows[i].project : "");
        ds4_buf_puts(b, ",\"snippet\":"); ds4_json_escape(b, snip);
        ds4_buf_putc(b, '}');
        hits++;
    }
    free_sess_rows(rows, 0, n);
    ds4_buf_putc(b, ']');
}
