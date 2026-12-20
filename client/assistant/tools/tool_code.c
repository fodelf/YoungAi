/* tool_code.c — 编程 Agent 的代码工具实现(沙盒子进程里跑):
 *   1. asst_fs_find: glob 递归列文件(跳过 .git / node_modules / build / dist / target / __pycache__ / .venv)
 *   2. asst_fs_search_code: 支持字面量或 POSIX ERE 正则、大小写、glob、上下文行
 *   3. asst_fs_edit_code: 支持精准匹配与 [upto] 锚点替换 + 编辑后行号上下文 + 精简 unified diff
 *   4. asst_fs_delete: 先备进 scratch trash 再 unlink */
#include "../asst_project.h"
#include <ctype.h>
#include <dirent.h>
#include <errno.h>
#include <fnmatch.h>
#include <regex.h>
#include <sys/stat.h>
#include <unistd.h>

#define CODE_FIND_MAX 500
#define CODE_EDIT_MAX (16u << 20)
#define CODE_SEARCH_BYTES (ASST_READ_BYTES * 2)

bool asst_code_tool_offered(const char *name) {
    static const char *const ALLOW[] = {
        "read_file", "edit_file", "write_file", "delete_file", "list_dir",
        "find_files", "search_files", "run", "view_file",
        "web_search", "visit_page", "use_skill", "use_tool", "plan_propose", "plan_step", NULL
    };
    for (int i = 0; ALLOW[i]; i++) if (!strcmp(name, ALLOW[i])) return true;
    return false;
}

static bool skip_dir_name(const char *nm) {
    if (!nm || nm[0] == '.') return true;
    static const char *const SK[] = { "node_modules", "target", "dist", "build", "__pycache__", "venv", NULL };
    for (int i = 0; SK[i]; i++) if (!strcmp(nm, SK[i])) return true;
    return false;
}

static int cmp_cstr(const void *a, const void *b) { return strcmp(*(char *const *)a, *(char *const *)b); }

typedef struct { char *items[CODE_FIND_MAX]; int n; bool capped; const char *glob; } find_ctx;

static void find_walk(const char *dir, const char *relbase, find_ctx *fx, int depth) {
    if (fx->n >= CODE_FIND_MAX || depth > 24) { if (fx->n >= CODE_FIND_MAX) fx->capped = true; return; }
    DIR *d = opendir(dir);
    if (!d) return;
    struct dirent *e;
    while ((e = readdir(d))) {
        if (!strcmp(e->d_name, ".") || !strcmp(e->d_name, "..")) continue;
        char full[ASST_PATH * 2], rel[ASST_PATH * 2];
        snprintf(full, sizeof full, "%s/%s", dir, e->d_name);
        snprintf(rel, sizeof rel, "%s%s%s", relbase, relbase[0] ? "/" : "", e->d_name);
        struct stat st; if (lstat(full, &st)) continue;
        if (S_ISDIR(st.st_mode)) {
            if (!skip_dir_name(e->d_name)) find_walk(full, rel, fx, depth + 1);
            continue;
        }
        if (!S_ISREG(st.st_mode)) continue;
        if (fx->glob && fx->glob[0] && fnmatch(fx->glob, e->d_name, 0) != 0 && fnmatch(fx->glob, rel, 0) != 0) continue;
        if (fx->n >= CODE_FIND_MAX) { fx->capped = true; break; }
        fx->items[fx->n++] = strdup(rel);
    }
    closedir(d);
}

char *asst_fs_find(void *ap) {
    const asst_find_args *a = ap;
    struct stat st;
    if (!a->root || stat(a->root, &st) || !S_ISDIR(st.st_mode)) {
        ds4_buf e = {0}; ds4_buf_printf(&e, "error: find_files %s: %s\n", a->root ? a->root : "", strerror(errno)); return ds4_buf_take(&e);
    }
    find_ctx fx; memset(&fx, 0, sizeof fx); fx.glob = a->glob;
    find_walk(a->root, "", &fx, 0);
    if (fx.n) qsort(fx.items, (size_t)fx.n, sizeof fx.items[0], cmp_cstr);
    ds4_buf b = {0};
    ds4_buf_printf(&b, "%d file%s under %s%s\n", fx.n, fx.n == 1 ? "" : "s", a->root, fx.capped ? " (capped at 500; narrow glob or path)" : "");
    for (int i = 0; i < fx.n; i++) { ds4_buf_puts(&b, fx.items[i]); ds4_buf_putc(&b, '\n'); free(fx.items[i]); }
    return ds4_buf_take(&b);
}

char *asst_fs_delete(void *ap) {
    const asst_del_args *a = ap;
    struct stat st;
    if (lstat(a->path, &st)) { ds4_buf b = {0}; ds4_buf_printf(&b, "error: delete %s: %s\n", a->path, strerror(errno)); return ds4_buf_take(&b); }
    if (S_ISDIR(st.st_mode)) return strdup("error: delete_file only removes regular files, not directories\n");
    asst_fs_trash(a->trash, a->path);
    if (unlink(a->path)) { ds4_buf b = {0}; ds4_buf_printf(&b, "error: delete %s: %s\n", a->path, strerror(errno)); return ds4_buf_take(&b); }
    ds4_buf b = {0}; ds4_buf_printf(&b, "deleted %s (backup copied to .trash)\n", a->path);
    return ds4_buf_take(&b);
}

/* ---------------- search_files (regex + icase + context) ---------------- */
typedef struct {
    const asst_csearch_args *a;
    regex_t re;
    bool use_re;
    int hits, max_hits;
    ds4_buf out;
    bool capped;
} cs_ctx;

static bool ci_strstr(const char *s, size_t n, const char *q, bool cs) {
    const size_t qn = strlen(q);
    if (!qn) return true;
    if (qn > n) return false;
    for (size_t i = 0; i + qn <= n; i++) {
        bool ok = true;
        for (size_t j = 0; j < qn; j++) {
            unsigned char x = (unsigned char)s[i + j], y = (unsigned char)q[j];
            if (!cs) { x = (unsigned char)tolower(x); y = (unsigned char)tolower(y); }
            if (x != y) { ok = false; break; }
        }
        if (ok) return true;
    }
    return false;
}

static bool line_hits(cs_ctx *cx, const char *s, size_t n) {
    if (cx->use_re) {
        char *ln = malloc(n + 1); if (!ln) return false;
        memcpy(ln, s, n); ln[n] = 0;
        const int rc = regexec(&cx->re, ln, 0, NULL, 0);
        free(ln);
        return rc == 0;
    }
    return ci_strstr(s, n, cx->a->pattern, !cx->a->icase);
}

static void search_one(cs_ctx *cx, const char *abs, const char *rel) {
    if (cx->hits >= cx->max_hits || cx->capped) return;
    struct stat st; if (stat(abs, &st) || st.st_size > (8 << 20)) return;
    size_t n = 0; char *d = asst_slurp(abs, &n);
    if (!d || memchr(d, 0, n < 8192 ? n : 8192)) { free(d); return; }
    typedef struct { size_t s, e; } sp;
    int cap = 256, nln = 0; sp *lns = malloc((size_t)cap * sizeof *lns);
    if (!lns) { free(d); return; }
    for (size_t p = 0; p < n; ) {
        const char *nl = memchr(d + p, '\n', n - p);
        const size_t end = nl ? (size_t)(nl - d) : n;
        if (nln == cap) { cap *= 2; sp *nv = realloc(lns, (size_t)cap * sizeof *nv); if (!nv) break; lns = nv; }
        lns[nln++] = (sp){ p, end };
        p = nl ? end + 1 : n;
    }
    const int ctx = cx->a->context < 0 ? 0 : cx->a->context > 5 ? 5 : cx->a->context;
    int last_emitted = -1;
    for (int i = 0; i < nln && cx->hits < cx->max_hits && !cx->capped; i++) {
        const size_t ll = lns[i].e - lns[i].s;
        if (!line_hits(cx, d + lns[i].s, ll)) continue;
        cx->hits++;
        int from = i - ctx; if (from < 0) from = 0;
        int to = i + ctx; if (to >= nln) to = nln - 1;
        if (from <= last_emitted) from = last_emitted + 1;
        for (int j = from; j <= to; j++) {
            const size_t len = lns[j].e - lns[j].s;
            if (cx->out.len + len + 128 > CODE_SEARCH_BYTES) { cx->capped = true; break; }
            ds4_buf_printf(&cx->out, "%s%s%d: %.*s\n", rel, j == i ? ":" : "-", j + 1, (int)(len < 300 ? len : 300), d + lns[j].s);
            last_emitted = j;
        }
    }
    free(lns); free(d);
}

static void search_walk(cs_ctx *cx, const char *dir, const char *relbase, int depth) {
    if (cx->hits >= cx->max_hits || cx->capped || depth > 24) return;
    DIR *d = opendir(dir); if (!d) return;
    struct dirent *e;
    while ((e = readdir(d)) && cx->hits < cx->max_hits && !cx->capped) {
        if (!strcmp(e->d_name, ".") || !strcmp(e->d_name, "..")) continue;
        char full[ASST_PATH * 2], rel[ASST_PATH * 2];
        snprintf(full, sizeof full, "%s/%s", dir, e->d_name);
        snprintf(rel, sizeof rel, "%s%s%s", relbase, relbase[0] ? "/" : "", e->d_name);
        struct stat st; if (lstat(full, &st)) continue;
        if (S_ISDIR(st.st_mode)) { if (!skip_dir_name(e->d_name)) search_walk(cx, full, rel, depth + 1); }
        else if (S_ISREG(st.st_mode) && (!cx->a->glob || !cx->a->glob[0] || !fnmatch(cx->a->glob, e->d_name, 0) || !fnmatch(cx->a->glob, rel, 0)))
            search_one(cx, full, rel);
    }
    closedir(d);
}

char *asst_fs_search_code(void *ap) {
    const asst_csearch_args *a = ap;
    if (!a->pattern || !a->pattern[0]) return strdup("error: pattern is empty\n");
    struct stat st;
    if (stat(a->root, &st)) { ds4_buf b = {0}; ds4_buf_printf(&b, "error: search %s: %s\n", a->root, strerror(errno)); return ds4_buf_take(&b); }
    cs_ctx cx; memset(&cx, 0, sizeof cx);
    cx.a = a; cx.use_re = a->regex;
    cx.max_hits = a->max_hits > 0 && a->max_hits <= ASST_SEARCH_HITS ? a->max_hits : ASST_SEARCH_HITS;
    if (cx.use_re) {
        const int fl = REG_EXTENDED | REG_NOSUB | (a->icase ? REG_ICASE : 0);
        const int rc = regcomp(&cx.re, a->pattern, fl);
        if (rc != 0) {
            char msg[256]; regerror(rc, &cx.re, msg, sizeof msg);
            ds4_buf b = {0}; ds4_buf_printf(&b, "error: invalid regex: %s\n", msg); return ds4_buf_take(&b);
        }
    }
    if (S_ISDIR(st.st_mode)) search_walk(&cx, a->root, "", 0);
    else { const char *sl = strrchr(a->root, '/'); search_one(&cx, a->root, sl ? sl + 1 : a->root); }
    if (cx.use_re) regfree(&cx.re);
    ds4_buf h = {0};
    ds4_buf_printf(&h, "%d match%s for \"%s\" under %s%s\n", cx.hits, cx.hits == 1 ? "" : "es", a->pattern, a->root,
                   (cx.hits >= cx.max_hits || cx.capped) ? " (stopped at limit; narrow the search)" : "");
    ds4_buf_append(&h, cx.out.ptr ? cx.out.ptr : "", cx.out.len);
    ds4_buf_free(&cx.out);
    return ds4_buf_take(&h);
}

/* ---------------- edit_file ([upto] 锚点 + 上下文 + diff) ---------------- */
static const char *mem_find(const char *hay, size_t hlen, const char *ndl, size_t nlen) {
    if (!nlen) return hay;
    if (nlen > hlen) return NULL;
    for (size_t i = 0; i + nlen <= hlen; i++) if (hay[i] == ndl[0] && !memcmp(hay + i, ndl, nlen)) return hay + i;
    return NULL;
}

static bool has_nonspace(const char *s, size_t n) { for (size_t i = 0; i < n; i++) if (!isspace((unsigned char)s[i])) return true; return false; }

static bool find_unique_span(const char *data, size_t len, const char *ndl, size_t nlen, size_t from, const char **out_pos, int *out_cnt) {
    *out_cnt = 0; *out_pos = NULL;
    if (!nlen || from > len) return false;
    const char *p = mem_find(data + from, len - from, ndl, nlen);
    if (!p) return false;
    *out_pos = p; *out_cnt = 1;
    const size_t next = (size_t)(p - data) + 1;
    if (next <= len && mem_find(data + next, len - next, ndl, nlen)) *out_cnt = 2;
    return *out_cnt == 1;
}

static long line_at_off(const char *data, size_t off) {
    long ln = 1;
    for (size_t i = 0; i < off; i++) if (data[i] == '\n') ln++;
    return ln;
}

static void emit_context(ds4_buf *b, const char *path, const char *data, size_t len, size_t edit_off, size_t new_len) {
    long total = 1;
    for (size_t i = 0; i < len; i++) if (data[i] == '\n' && i + 1 < len) total++;
    const long a0 = line_at_off(data, edit_off);
    const long a1 = new_len ? line_at_off(data, edit_off + new_len - 1) : a0;
    const long c0 = a0 > 5 ? a0 - 5 : 1;
    const long c1 = a1 + 8 <= total ? a1 + 8 : total;
    ds4_buf_printf(b, "Current file around edit: %s lines %ld-%ld of %ld\n", path, c0, c1, total);
    long ln = 1;
    for (size_t p = 0; p < len && ln <= c1; ln++) {
        const char *nl = memchr(data + p, '\n', len - p);
        const size_t end = nl ? (size_t)(nl - data) : len;
        if (ln >= c0) {
            const bool omit = (a1 - a0 > 36) && (ln > a0 + 14) && (ln < a1 - 14);
            if (omit) { if (ln == a0 + 15) ds4_buf_puts(b, "... (middle omitted) ...\n"); }
            else ds4_buf_printf(b, "%6ld\t%.*s\n", ln, (int)((end - p) < 400 ? (end - p) : 400), data + p);
        }
        p = nl ? end + 1 : len;
    }
}

static void emit_diff_hunk(ds4_buf *b, long start_ln, const char *old_s, size_t olen, const char *new_s, size_t nlen) {
    ds4_buf_printf(b, "--- diff ---\n@@ line %ld @@\n", start_ln);
    int lines = 0;
    for (size_t p = 0; p < olen && lines < 30; lines++) {
        const char *nl = memchr(old_s + p, '\n', olen - p);
        const size_t ll = nl ? (size_t)(nl - (old_s + p)) : (olen - p);
        ds4_buf_printf(b, "-%.*s\n", (int)(ll < 300 ? ll : 300), old_s + p);
        p += ll + (nl ? 1 : 0);
        if (!nl) break;
    }
    if (lines >= 30) ds4_buf_puts(b, "-... (more removed lines)\n");
    lines = 0;
    for (size_t p = 0; p < nlen && lines < 30; lines++) {
        const char *nl = memchr(new_s + p, '\n', nlen - p);
        const size_t ll = nl ? (size_t)(nl - (new_s + p)) : (nlen - p);
        ds4_buf_printf(b, "+%.*s\n", (int)(ll < 300 ? ll : 300), new_s + p);
        p += ll + (nl ? 1 : 0);
        if (!nl) break;
    }
    if (lines >= 30) ds4_buf_puts(b, "+... (more added lines)\n");
}

char *asst_fs_edit_code(void *ap) {
    const asst_edit_args *a = ap;
    if (!a->old_s || !a->old_s[0]) return strdup("error: old_string is empty; use write_file to create or replace a whole file\n");
    struct stat st;
    if (stat(a->path, &st) || !S_ISREG(st.st_mode)) { ds4_buf b = {0}; ds4_buf_printf(&b, "error: edit %s: %s\n", a->path, strerror(errno ? errno : ENOENT)); return ds4_buf_take(&b); }
    if ((size_t)st.st_size > CODE_EDIT_MAX) { ds4_buf b = {0}; ds4_buf_printf(&b, "error: edit %s: file too large\n", a->path); return ds4_buf_take(&b); }
    size_t n = 0; char *data = asst_slurp(a->path, &n);
    if (!data) { ds4_buf b = {0}; ds4_buf_printf(&b, "error: edit %s: %s\n", a->path, strerror(errno)); return ds4_buf_take(&b); }
    if (memchr(data, 0, n < 8192 ? n : 8192)) { free(data); return strdup("error: cannot edit binary file\n"); }

    const char *upto = !a->all ? strstr(a->old_s, "[upto]") : NULL;
    const size_t nl = a->new_s ? strlen(a->new_s) : 0;
    const char *new_s = a->new_s ? a->new_s : "";
    if (upto) {
        if (strstr(upto + 6, "[upto]")) { free(data); return strdup("error: old_string may contain at most one [upto] marker\n"); }
        const size_t hlen = (size_t)(upto - a->old_s);
        const char *tail = upto + 6;
        size_t tlen = strlen(tail);
        if (!has_nonspace(a->old_s, hlen) || !has_nonspace(tail, tlen)) {
            free(data); return strdup("error: [upto] requires unique non-empty head before and tail after [upto]\n");
        }
        const char *hp = NULL, *tp = NULL; int hc = 0, tc = 0;
        if (!find_unique_span(data, n, a->old_s, hlen, 0, &hp, &hc)) {
            free(data); ds4_buf e = {0};
            ds4_buf_printf(&e, "error: [upto] head anchor %s in %s\n", hc ? "appears multiple times (make it unique)" : "not found", a->path);
            return ds4_buf_take(&e);
        }
        size_t after = (size_t)(hp - data) + hlen;
        if (!find_unique_span(data, n, tail, tlen, after, &tp, &tc) && tc == 0 && tail[0] == '\n' && tlen > 1) {
            tail++; tlen--;
            find_unique_span(data, n, tail, tlen, after, &tp, &tc);
        }
        if (tc != 1 || !tp) {
            free(data); ds4_buf e = {0};
            ds4_buf_printf(&e, "error: [upto] tail anchor %s after head in %s\n", tc ? "appears multiple times after head" : "not found after head", a->path);
            return ds4_buf_take(&e);
        }
        const size_t off = (size_t)(hp - data), old_span = (size_t)(tp - hp) + tlen;
        const long ln0 = line_at_off(data, off);
        ds4_buf o = {0};
        ds4_buf_append(&o, data, off); ds4_buf_append(&o, new_s, nl); ds4_buf_append(&o, data + off + old_span, n - off - old_span);
        char *werr = asst_fs_put_bytes(a->path, o.ptr ? o.ptr : "", o.len, a->trash);
        if (werr) { ds4_buf_free(&o); free(data); return werr; }
        ds4_buf res = {0};
        ds4_buf_printf(&res, "edited %s: replaced lines starting at %ld via [upto] (old version copied to .trash)\n", a->path, ln0);
        emit_context(&res, a->path, o.ptr ? o.ptr : "", o.len, off, nl);
        emit_diff_hunk(&res, ln0, data + off, old_span, new_s, nl);
        ds4_buf_free(&o); free(data);
        return ds4_buf_take(&res);
    }

    const size_t ol = strlen(a->old_s);
    int hits = 0; const char *first = NULL;
    for (const char *p = data; (p = mem_find(p, (size_t)(data + n - p), a->old_s, ol)); p += ol) { if (!first) first = p; hits++; }
    if (hits == 0 || (hits > 1 && !a->all)) {
        ds4_buf b = {0};
        if (!hits) ds4_buf_printf(&b, "error: old_string not found in %s (must match file exactly; read_file first)\n", a->path);
        else ds4_buf_printf(&b, "error: old_string appears %d times in %s; add surrounding lines or set replace_all=true\n", hits, a->path);
        free(data); return ds4_buf_take(&b);
    }
    const size_t off = (size_t)(first - data);
    const long ln0 = line_at_off(data, off);
    ds4_buf o = {0}; const char *p = data;
    for (const char *h; (h = mem_find(p, (size_t)(data + n - p), a->old_s, ol)); p = h + ol) {
        ds4_buf_append(&o, p, (size_t)(h - p)); ds4_buf_append(&o, new_s, nl);
        if (!a->all) { p = h + ol; break; }
    }
    ds4_buf_append(&o, p, (size_t)(data + n - p));
    char *werr = asst_fs_put_bytes(a->path, o.ptr ? o.ptr : "", o.len, a->trash);
    if (werr) { ds4_buf_free(&o); free(data); return werr; }
    ds4_buf res = {0};
    const int rep = a->all ? hits : 1;
    ds4_buf_printf(&res, "edited %s: replaced %d occurrence%s, first at line %ld (old version copied to .trash)\n", a->path, rep, rep > 1 ? "s" : "", ln0);
    if (rep == 1) emit_context(&res, a->path, o.ptr ? o.ptr : "", o.len, off, nl);
    emit_diff_hunk(&res, ln0, a->old_s, ol, new_s, nl);
    ds4_buf_free(&o); free(data);
    return ds4_buf_take(&res);
}
