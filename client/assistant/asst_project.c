/* asst_project.c — 工作台项目管理: ~/.ds4/assistant/projects.json (纯文本, 0600, 原子写) + 本地目录浏览 + 项目指令加载。
 * 隔离设计: 项目源码在用户的 project.path, 而沙盒运行时的 tmp/home/trash/.web/.view 全放在 ~/.ds4/assistant/workspace/.proj/<pid>/,
 * 既不往用户代码仓里掉垃圾文件, 又不让模型碰到 ~/.ds4/assistant 自己的控制目录。 */
#include "asst_project.h"
#include <ctype.h>
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

static pthread_mutex_t pmu = PTHREAD_MUTEX_INITIALIZER;

static void proj_file(char *out, size_t n) { snprintf(out, n, "%s/projects.json", asst_root); }

static bool perm_ok(const char *s) {
    return s && (!strcmp(s, "workspace") || !strcmp(s, "ask") || !strcmp(s, "readonly"));
}

static bool proj_dir_forbidden(const char *real) {
    if (!real || !real[0] || !strcmp(real, "/") || (asst_home[0] && !strcmp(real, asst_home))) return true;
    if (asst_root[0] && (asst_under(asst_root, real) || asst_under(real, asst_root))) return true;
    static const char *const sys[] = { "/bin", "/sbin", "/usr", "/etc", "/var", "/dev", "/proc", "/sys", "/System", "/Library", NULL };
    for (int i = 0; sys[i]; i++) if (!strcmp(real, sys[i])) return true;
    static const char *const sens[] = {
        "/.ssh", "/.gnupg", "/.aws", "/.azure", "/.kube", "/.docker", "/.netrc", "/.git-credentials",
        "/.config/gh", "/.config/gcloud", "/.mozilla", "/snap/firefox", "/.config/google-chrome",
        "/Library/Application Support/Google/Chrome", "/Library/Keychains", "/.password-store", NULL
    };
    char p[ASST_PATH * 2];
    for (int i = 0; sens[i]; i++) { snprintf(p, sizeof p, "%s%s", asst_home, sens[i]); if (asst_under(real, p)) return true; }
    return false;
}

static void clean_name(const char *in, char *out, size_t n) {
    size_t k = 0;
    for (const char *p = in ? in : ""; *p && k + 1 < n; p++) {
        if (*p == '\n' || *p == '\r' || *p == '\t') out[k++] = ' ';
        else out[k++] = *p;
    }
    while (k && out[k - 1] == ' ') k--;
    out[k] = 0;
}

static const char *base_of(const char *path) {
    const char *sl = path ? strrchr(path, '/') : NULL;
    return sl && sl[1] ? sl + 1 : (path && path[0] ? path : "project");
}

static int load_all_locked(asst_project *arr, int max) {
    char p[ASST_PATH + 32]; proj_file(p, sizeof p);
    char *raw = asst_slurp(p, NULL);
    if (!raw) return 0;
    char *list = NULL;
    if (!asst_jraw(raw, "projects", &list)) { free(raw); return 0; }
    free(raw);
    int n = 0;
    for (int i = 0; n < max; i++) {
        char *el = NULL; if (!asst_jarr_at(list, i, &el)) break;
        char *id = NULL, *name = NULL, *path = NULL, *perm = NULL;
        asst_jstr(el, "id", &id); asst_jstr(el, "name", &name); asst_jstr(el, "path", &path); asst_jstr(el, "perm", &perm);
        if (id && asst_id_ok(id) && path && path[0]) {
            asst_project *x = &arr[n]; memset(x, 0, sizeof *x);
            snprintf(x->id, sizeof x->id, "%s", id);
            clean_name(name && name[0] ? name : base_of(path), x->name, sizeof x->name);
            snprintf(x->path, sizeof x->path, "%s", path);
            snprintf(x->perm, sizeof x->perm, "%s", perm_ok(perm) ? perm : "workspace");
            asst_jint(el, "created", &x->created);
            asst_jint(el, "updated", &x->updated);
            n++;
        }
        free(id); free(name); free(path); free(perm); free(el);
    }
    free(list);
    return n;
}

static void proj_write_obj(ds4_buf *b, const asst_project *p) {
    ds4_buf_puts(b, "{\"id\":"); ds4_json_escape(b, p->id);
    ds4_buf_puts(b, ",\"name\":"); ds4_json_escape(b, p->name);
    ds4_buf_puts(b, ",\"path\":"); ds4_json_escape(b, p->path);
    ds4_buf_puts(b, ",\"perm\":"); ds4_json_escape(b, perm_ok(p->perm) ? p->perm : "workspace");
    ds4_buf_printf(b, ",\"created\":%ld,\"updated\":%ld}", p->created, p->updated);
}

static bool save_all_locked(const asst_project *arr, int n) {
    ds4_buf b = {0};
    ds4_buf_puts(&b, "{\"projects\":[");
    for (int i = 0; i < n; i++) { if (i) ds4_buf_putc(&b, ','); proj_write_obj(&b, &arr[i]); }
    ds4_buf_puts(&b, "]}\n");
    char p[ASST_PATH + 32]; proj_file(p, sizeof p);
    const bool ok = asst_write_file(p, b.ptr, b.len, 0600);
    ds4_buf_free(&b);
    return ok;
}

static bool gen_id(char id[ASST_ID_LEN + 1]) {
    unsigned char rnd[6];
    const int fd = open("/dev/urandom", O_RDONLY);
    if (fd < 0 || read(fd, rnd, sizeof rnd) != (ssize_t)sizeof rnd) { if (fd >= 0) close(fd); return false; }
    close(fd);
    for (int i = 0; i < 6; i++) snprintf(id + 2 * i, 3, "%02x", rnd[i]);
    return true;
}

static int cmp_proj_upd(const void *a, const void *b) {
    const long x = ((const asst_project *)a)->updated, y = ((const asst_project *)b)->updated;
    return x < y ? 1 : x > y ? -1 : 0;
}

bool asst_project_get(const char *pid, asst_project *out) {
    if (!pid || !asst_id_ok(pid) || !asst_root[0]) return false;
    asst_project arr[ASST_PROJ_MAX];
    pthread_mutex_lock(&pmu);
    const int n = load_all_locked(arr, ASST_PROJ_MAX);
    pthread_mutex_unlock(&pmu);
    for (int i = 0; i < n; i++) {
        if (!strcmp(arr[i].id, pid)) { if (out) *out = arr[i]; return true; }
    }
    return false;
}

bool asst_project_scratch(const char *pid, char *out, size_t n) {
    if (!asst_id_ok(pid) || !asst_ws[0]) return false;
    char root[ASST_PATH + 32]; snprintf(root, sizeof root, "%s/.proj", asst_ws); mkdir(root, 0700);
    char dir[ASST_PATH + 64]; snprintf(dir, sizeof dir, "%s/%s", root, pid); mkdir(dir, 0700);
    static const char *const subs[] = { "tmp", "home", "trash", ".web", ".view", NULL };
    char sub[ASST_PATH + 96];
    for (int i = 0; subs[i]; i++) { snprintf(sub, sizeof sub, "%s/%s", dir, subs[i]); mkdir(sub, 0700); }
    struct stat st;
    if (stat(dir, &st) || !S_ISDIR(st.st_mode)) return false;
    snprintf(out, n, "%s", dir);
    return true;
}

bool asst_session_project(const char *sid, asst_project *out) {
    if (out) memset(out, 0, sizeof *out);
    if (!sid || !asst_id_ok(sid)) return false;
    char *v = NULL;
    if (!asst_meta_get(sid, "project", &v) || !v) return false;
    const char *p = v; char *pid = NULL;
    const bool got = *p == '"' && json_string(&p, &pid) && pid && asst_id_ok(pid);
    free(v);
    if (!got) { free(pid); return false; }
    const bool ok = asst_project_get(pid, out);
    free(pid);
    return ok;
}

void asst_session_roots(const char *sid, char *work, size_t wn, char *scratch, size_t sn, asst_project *proj_out) {
    if (proj_out) memset(proj_out, 0, sizeof *proj_out);
    asst_project p;
    if (asst_session_project(sid, &p)) {
        snprintf(work, wn, "%s", p.path);
        if (!asst_project_scratch(p.id, scratch, sn)) snprintf(scratch, sn, "%s", asst_ws);
        if (proj_out) *proj_out = p;
        return;
    }
    snprintf(work, wn, "%s", asst_ws);
    snprintf(scratch, sn, "%s", asst_ws);
}

void asst_projects_json(ds4_buf *b) {
    asst_project arr[ASST_PROJ_MAX];
    pthread_mutex_lock(&pmu);
    const int n = load_all_locked(arr, ASST_PROJ_MAX);
    pthread_mutex_unlock(&pmu);
    qsort(arr, (size_t)n, sizeof arr[0], cmp_proj_upd);
    ds4_buf_puts(b, "{\"projects\":[");
    for (int i = 0; i < n; i++) {
        asst_git_state gs; asst_git_probe(arr[i].path, false, &gs, NULL, 0, NULL);
        if (i) ds4_buf_putc(b, ',');
        ds4_buf_puts(b, "{\"id\":"); ds4_json_escape(b, arr[i].id);
        ds4_buf_puts(b, ",\"name\":"); ds4_json_escape(b, arr[i].name);
        ds4_buf_puts(b, ",\"path\":"); ds4_json_escape(b, arr[i].path);
        ds4_buf_puts(b, ",\"perm\":"); ds4_json_escape(b, arr[i].perm);
        ds4_buf_printf(b, ",\"created\":%ld,\"updated\":%ld,\"exists\":%s,\"is_git\":%s,\"detached\":%s,\"dirty\":%s,\"branch\":",
                       arr[i].created, arr[i].updated, gs.exists ? "true" : "false", gs.is_git ? "true" : "false",
                       gs.detached ? "true" : "false", gs.dirty ? "true" : "false");
        ds4_json_escape(b, gs.branch);
        ds4_buf_printf(b, ",\"ahead\":%d,\"behind\":%d,\"changed\":%d}", gs.ahead, gs.behind, gs.changed);
    }
    ds4_buf_puts(b, "]}");
}

bool asst_project_op(const char *body, ds4_buf *out, char *err, size_t errn) {
    char *op = NULL;
    if (!asst_jstr(body, "op", &op) || !op || !op[0]) { free(op); snprintf(err, errn, "missing op"); return false; }
    asst_project arr[ASST_PROJ_MAX];
    const long now = (long)time(NULL);
    bool ok = false;
    char sel_id[ASST_ID_LEN + 1] = "";

    pthread_mutex_lock(&pmu);
    int n = load_all_locked(arr, ASST_PROJ_MAX);
    if (!strcmp(op, "add")) {
        char *in_path = NULL, *in_name = NULL, real[ASST_PATH];
        asst_jstr(body, "path", &in_path); asst_jstr(body, "name", &in_name);
        struct stat st;
        if (!in_path || !in_path[0] || !asst_path_resolve_at(asst_home, in_path, real, sizeof real)) snprintf(err, errn, "invalid project path");
        else if (stat(real, &st) || !S_ISDIR(st.st_mode)) snprintf(err, errn, "directory does not exist: %s", real);
        else if (proj_dir_forbidden(real)) snprintf(err, errn, "this directory cannot be opened as a project: %s", real);
        else {
            int hit = -1;
            for (int i = 0; i < n; i++) if (!strcmp(arr[i].path, real)) { hit = i; break; }
            if (hit >= 0) {
                arr[hit].updated = now;
                if (in_name && in_name[0]) clean_name(in_name, arr[hit].name, sizeof arr[hit].name);
                snprintf(sel_id, sizeof sel_id, "%s", arr[hit].id);
                ok = save_all_locked(arr, n);
            } else if (n >= ASST_PROJ_MAX) {
                snprintf(err, errn, "too many projects (max %d)", ASST_PROJ_MAX);
            } else {
                asst_project np; memset(&np, 0, sizeof np);
                if (!gen_id(np.id)) snprintf(err, errn, "cannot generate project id");
                else {
                    clean_name(in_name && in_name[0] ? in_name : base_of(real), np.name, sizeof np.name);
                    if (!np.name[0]) snprintf(np.name, sizeof np.name, "%.127s", base_of(real));
                    snprintf(np.path, sizeof np.path, "%s", real);
                    snprintf(np.perm, sizeof np.perm, "workspace");
                    np.created = np.updated = now;
                    arr[n++] = np;
                    snprintf(sel_id, sizeof sel_id, "%s", np.id);
                    ok = save_all_locked(arr, n);
                }
            }
            if (ok && sel_id[0]) { char sc[ASST_PATH + 64]; asst_project_scratch(sel_id, sc, sizeof sc); }
        }
        free(in_path); free(in_name);
    } else if (!strcmp(op, "rename") || !strcmp(op, "perm") || !strcmp(op, "remove")) {
        char *id = NULL; asst_jstr(body, "id", &id);
        int idx = -1;
        for (int i = 0; id && i < n; i++) if (!strcmp(arr[i].id, id)) { idx = i; break; }
        if (idx < 0) snprintf(err, errn, "project not found");
        else if (!strcmp(op, "rename")) {
            char *nm = NULL, buf[128] = ""; asst_jstr(body, "name", &nm);
            clean_name(nm, buf, sizeof buf); free(nm);
            if (!buf[0]) snprintf(err, errn, "name cannot be empty");
            else { snprintf(arr[idx].name, sizeof arr[idx].name, "%s", buf); arr[idx].updated = now; snprintf(sel_id, sizeof sel_id, "%s", arr[idx].id); ok = save_all_locked(arr, n); }
        } else if (!strcmp(op, "perm")) {
            char *pm = NULL; asst_jstr(body, "perm", &pm);
            if (!perm_ok(pm)) snprintf(err, errn, "perm must be workspace, ask or readonly");
            else { snprintf(arr[idx].perm, sizeof arr[idx].perm, "%s", pm); arr[idx].updated = now; snprintf(sel_id, sizeof sel_id, "%s", arr[idx].id); ok = save_all_locked(arr, n); }
            free(pm);
        } else {
            for (int j = idx; j + 1 < n; j++) arr[j] = arr[j + 1];
            n--;
            ok = save_all_locked(arr, n);
        }
        free(id);
    } else snprintf(err, errn, "unknown op %s", op);
    pthread_mutex_unlock(&pmu);
    free(op);
    if (!ok) { if (!err[0]) snprintf(err, errn, "failed to save projects"); return false; }
    if (out) {
        if (sel_id[0]) {
            asst_project sel; asst_git_state gs;
            if (asst_project_get(sel_id, &sel)) {
                asst_git_probe(sel.path, false, &gs, NULL, 0, NULL);
                ds4_buf_puts(out, "{\"project\":"); proj_write_obj(out, &sel);
                ds4_buf_printf(out, ",\"exists\":%s,\"is_git\":%s,\"branch\":", gs.exists ? "true" : "false", gs.is_git ? "true" : "false");
                ds4_json_escape(out, gs.branch); ds4_buf_puts(out, ",\"all\":");
                asst_projects_json(out); ds4_buf_putc(out, '}');
                return true;
            }
        }
        asst_projects_json(out);
    }
    return true;
}

typedef struct { char name[256]; char path[ASST_PATH]; bool is_git; } bdir;
static int cmp_bdir(const void *a, const void *b) { return strcmp(((const bdir *)a)->name, ((const bdir *)b)->name); }

int asst_fs_browse(const char *in_path, ds4_buf *out) {
    char raw[ASST_PATH], real[4096];
    if (!in_path || !in_path[0]) snprintf(raw, sizeof raw, "%s", asst_home);
    else if (in_path[0] == '~' && (!in_path[1] || in_path[1] == '/')) snprintf(raw, sizeof raw, "%s%s", asst_home, in_path + 1);
    else snprintf(raw, sizeof raw, "%s", in_path);
    struct stat st;
    if (!realpath(raw, real) || strlen(real) >= ASST_PATH || stat(real, &st) || !S_ISDIR(st.st_mode)) {
        ds4_buf_puts(out, "{\"error\":\"directory does not exist\"}"); return 400;
    }
    DIR *d = opendir(real);
    if (!d) { ds4_buf_puts(out, "{\"error\":\"cannot read directory (permission denied)\"}"); return 403; }
    char parent[ASST_PATH]; snprintf(parent, sizeof parent, "%.1023s", real);
    char *sl = strrchr(parent, '/'); if (sl && sl != parent) *sl = 0; else snprintf(parent, sizeof parent, "/");

    bdir items[500]; int n = 0; struct dirent *e;
    while ((e = readdir(d)) && n < 500) {
        if (e->d_name[0] == '.' || strlen(e->d_name) >= sizeof items[0].name) continue;
        char full[ASST_PATH * 2]; snprintf(full, sizeof full, "%s/%s", strcmp(real, "/") ? real : "", e->d_name);
        if (strlen(full) >= ASST_PATH || stat(full, &st) || !S_ISDIR(st.st_mode)) continue;
        if (asst_root[0] && (asst_under(full, asst_root) && strcmp(full, asst_root) == 0)) continue;
        bdir *x = &items[n++];
        snprintf(x->name, sizeof x->name, "%s", e->d_name);
        snprintf(x->path, sizeof x->path, "%s", full);
        char gp[ASST_PATH + 16]; snprintf(gp, sizeof gp, "%.1000s/.git", full);
        struct stat gst; x->is_git = !lstat(gp, &gst);
    }
    closedir(d);
    qsort(items, (size_t)n, sizeof items[0], cmp_bdir);

    ds4_buf_puts(out, "{\"path\":"); ds4_json_escape(out, real);
    ds4_buf_puts(out, ",\"parent\":"); ds4_json_escape(out, parent);
    ds4_buf_puts(out, ",\"home\":"); ds4_json_escape(out, asst_home);
    ds4_buf_puts(out, ",\"roots\":[");
    static const char *const qrel[] = { "", "/git", "/projects", "/Projects", "/workspace", "/code", "/Desktop", "/Documents", NULL };
    int qr = 0;
    for (int i = 0; qrel[i] && asst_home[0]; i++) {
        char qp[ASST_PATH * 2], qreal[4096]; snprintf(qp, sizeof qp, "%s%s", asst_home, qrel[i]);
        if (realpath(qp, qreal) && strlen(qreal) < ASST_PATH && !stat(qreal, &st) && S_ISDIR(st.st_mode)) {
            if (qr++) ds4_buf_putc(out, ',');
            ds4_buf_puts(out, "{\"label\":"); ds4_json_escape(out, qrel[i][0] ? qrel[i] + 1 : "~");
            ds4_buf_puts(out, ",\"path\":"); ds4_json_escape(out, qreal); ds4_buf_putc(out, '}');
        }
    }
    ds4_buf_puts(out, "],\"dirs\":[");
    for (int i = 0; i < n; i++) {
        if (i) ds4_buf_putc(out, ',');
        ds4_buf_puts(out, "{\"name\":"); ds4_json_escape(out, items[i].name);
        ds4_buf_puts(out, ",\"path\":"); ds4_json_escape(out, items[i].path);
        ds4_buf_printf(out, ",\"is_git\":%s}", items[i].is_git ? "true" : "false");
    }
    ds4_buf_puts(out, "]}");
    return 200;
}

static int cmp_cstr(const void *a, const void *b) { return strcmp(*(char *const *)a, *(char *const *)b); }

char *asst_project_instructions(const asst_project *p) {
    if (!p || !p->path[0]) return strdup("");
    ds4_buf b = {0};
    static const char *const files[] = { "AGENTS.md", "CLAUDE.md", ".youngai.md", NULL };
    size_t budget = 16384;
    for (int i = 0; files[i] && budget > 256; i++) {
        char fp[ASST_PATH + 32]; snprintf(fp, sizeof fp, "%.980s/%s", p->path, files[i]);
        size_t len = 0; char *txt = asst_slurp(fp, &len);
        if (!txt || !len) { free(txt); continue; }
        ds4_buf_printf(&b, "\n### %s\n", files[i]);
        size_t take = len < budget ? len : budget;
        while (take > 0 && take < len && ((unsigned char)txt[take] & 0xC0) == 0x80) take--;
        ds4_buf_append(&b, txt, take);
        if (take < len) ds4_buf_puts(&b, "\n... [truncated]");
        ds4_buf_putc(&b, '\n');
        budget -= take;
        free(txt);
    }
    DIR *d = opendir(p->path);
    if (d) {
        char *names[40]; int k = 0, more = 0; struct dirent *e;
        while ((e = readdir(d))) {
            if (!strcmp(e->d_name, ".") || !strcmp(e->d_name, "..") || !strcmp(e->d_name, ".git")) continue;
            if (k < 40) names[k++] = strdup(e->d_name); else more++;
        }
        closedir(d);
        if (k) {
            qsort(names, (size_t)k, sizeof names[0], cmp_cstr);
            ds4_buf_puts(&b, "\n### Top-level entries\n");
            for (int i = 0; i < k; i++) {
                char fp[ASST_PATH * 2]; struct stat st; snprintf(fp, sizeof fp, "%.980s/%s", p->path, names[i]);
                ds4_buf_printf(&b, "- %s%s\n", names[i], !lstat(fp, &st) && S_ISDIR(st.st_mode) ? "/" : "");
                free(names[i]);
            }
            if (more) ds4_buf_printf(&b, "- ... (+%d more)\n", more);
        }
    }
    return ds4_buf_take(&b);
}

char *asst_project_fact_line(const asst_project *p, bool zh) {
    if (!p || !p->id[0]) return strdup("");
    asst_git_state gs; asst_git_file files[8]; int nf = 0;
    asst_git_probe(p->path, false, &gs, files, 8, &nf);
    ds4_buf b = {0};
    ds4_buf_printf(&b, zh ? "[项目: %s · 路径: %s · " : "[project: %s · path: %s · ", p->name, p->path);
    if (!gs.exists) ds4_buf_puts(&b, zh ? "目录不存在" : "directory missing");
    else if (!gs.is_git) ds4_buf_puts(&b, zh ? "非 Git 目录" : "not a git repo");
    else {
        ds4_buf_printf(&b, zh ? "分支: %s" : "branch: %s", gs.branch[0] ? gs.branch : "HEAD");
        if (gs.ahead || gs.behind) ds4_buf_printf(&b, " (↑%d ↓%d)", gs.ahead, gs.behind);
        if (gs.changed) {
            ds4_buf_printf(&b, zh ? " · %d 处未提交" : " · %d uncommitted", gs.changed);
            for (int i = 0; i < nf && i < 5; i++) ds4_buf_printf(&b, "%s%s %s", i ? ", " : ": ", files[i].xy, files[i].path);
            if (gs.changed > nf || gs.changed > 5) ds4_buf_puts(&b, ", ...");
        } else ds4_buf_puts(&b, zh ? " · 工作树干净" : " · clean");
    }
    ds4_buf_printf(&b, zh ? " · 权限: %s]" : " · perm: %s]", p->perm);
    return ds4_buf_take(&b);
}
