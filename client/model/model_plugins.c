/* model_plugins.c — ②侧车与 ③ 后训练件的目录扫描、serve_pick.txt 读写与热切校验(从 model_catalog.c 拆出以守 500 行线)。 */
#include "model_internal.h"
#include "young_gr_fnv.h"
#include <dirent.h>
#include <pthread.h>
#include <sys/stat.h>
#include <time.h>

static pthread_mutex_t g_active_mu = PTHREAD_MUTEX_INITIALIZER;

#define MAX_POSTTRAINS 16   /* 聊天页下拉/开关关联列最近几份 ③ */
/* 指纹扫层上限: 引擎按模型元数据的层数扫, ds4-train 不链引擎拿不到那个数。扫到 64(比 V4.x 的层数都大)结果一样 ——
 * 侧车里没有超出真实层数的文件, 不存在的层号本来就跳过。真对不上时引擎热切前的试探装载还会再拒一次。 */
#define FNV_SCAN_LAYERS 64

const char *tr_rel(const char *p) {
    const size_t n = strlen(tr_root);
    return (!strncmp(p, tr_root, n) && p[n] == '/') ? p + n + 1 : p;
}

static bool is_dir(const char *p) { struct stat st; return stat(p, &st) == 0 && S_ISDIR(st.st_mode); }

static bool is_q4rs_file(const char *p) {
    struct stat st;
    if (stat(p, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < 32) return false;
    FILE *f = fopen(p, "rb");
    if (!f) return false;
    unsigned char m[4] = {0};
    const bool ok = fread(m, 1, 4, f) == 4 && m[0] == 'Q' && m[1] == '4' && m[2] == 'R' && m[3] == 'S';
    fclose(f);
    return ok;
}

bool tr_is_sidecar_dir(const char *p) {
    if (is_q4rs_file(p)) return true;
    DIR *d = opendir(p); if (!d) return false;
    struct dirent *de; bool ok = false;
    while (!ok && (de = readdir(d))) ok = !strncmp(de->d_name, "gr_L", 4) || !strcmp(de->d_name, "manifest.txt");
    closedir(d);
    return ok;
}
static int cmp_str(const void *a, const void *b) { return strcmp(*(char *const *)a, *(char *const *)b); }

/* GGUF 的配套侧车: 同目录、"<GGUF 去 .gguf>-" 前缀、里面有 gr_L*.bin / manifest.txt 的目录，或单文件 Q4RS (.q4rs.bin)。回填 strdup 的绝对路径(按名排序), 调用方 free */
int tr_list_sidecars(const char *gguf_abs, char *out[], int max) {
    char dir[TR_PATH * 2 + 8], stem[512]; snprintf(dir, sizeof dir, "%s", gguf_abs);
    char *sl = strrchr(dir, '/'); if (!sl) return 0;
    *sl = 0;
    const char *name = sl + 1; const size_t nl = strlen(name);
    if (nl <= 5) return 0;
    snprintf(stem, sizeof stem, "%.*s-", (int)(nl - 5), name);
    int ns = 0;
    DIR *d = opendir(dir); struct dirent *de;
    while (d && ns < max && (de = readdir(d))) {
        if (strncmp(de->d_name, stem, strlen(stem))) continue;
        char p[TR_PATH * 2 + 600]; snprintf(p, sizeof p, "%s/%s", dir, de->d_name);
        if ((is_dir(p) && tr_is_sidecar_dir(p)) || is_q4rs_file(p)) out[ns++] = strdup(p);
    }
    if (d) closedir(d);
    qsort(out, (size_t)ns, sizeof *out, cmp_str);
    return ns;
}

/* 侧车目录的指纹("十六进制 文件数", 与 ③/④ 的 base.fnv 同写法)。单文件 Q4RS 直接对文件内容做 FNV-1a。按修改时间缓存 */
void tr_sidecar_fnv(const char *dir_abs, char *out, size_t n) {
    static struct { char path[TR_PATH * 2 + 8]; time_t mt; char fnv[40]; } cache[TR_MAX_SIDECARS];
    static int nc;
    struct stat st; const bool have_st = stat(dir_abs, &st) == 0;
    const time_t mt = have_st ? st.st_mtime : 0;
    for (int i = 0; i < nc; i++) if (!strcmp(cache[i].path, dir_abs) && cache[i].mt == mt) { snprintf(out, n, "%s", cache[i].fnv); return; }
    unsigned cnt = 0;
    uint64_t h = DS4_GR_FNV_SEED;
    if (have_st && S_ISREG(st.st_mode)) {
        FILE *f = fopen(dir_abs, "rb");
        if (f) {
            unsigned char buf[16384];
            size_t nr;
            while ((nr = fread(buf, 1, sizeof buf, f)) > 0) {
                for (size_t j = 0; j < nr; j++) { h ^= buf[j]; h *= 1099511628211ull; }
            }
            fclose(f);
            cnt = 1;
        }
    } else {
        h = ds4_gr_dir_fnv(dir_abs, FNV_SCAN_LAYERS, &cnt);
    }
    snprintf(out, n, "%016llx %u", (unsigned long long)h, cnt);
    const int k = nc < TR_MAX_SIDECARS ? nc++ : (int)(mt % TR_MAX_SIDECARS);
    snprintf(cache[k].path, sizeof cache[k].path, "%s", dir_abs); cache[k].mt = mt; snprintf(cache[k].fnv, sizeof cache[k].fnv, "%s", out);
}

void tr_bare_fnv(char *out, size_t n) { snprintf(out, n, "%016llx 0", (unsigned long long)DS4_GR_FNV_SEED); }

/* 正在用的 ①②③④: 本进程就是服务(钩子在)就问引擎 —— 热切过之后命令行上的 --zchain 已经不是真相; 否则扫 ds4-server 的命令行 */
void tr_current_quad(char *g, size_t gn, char *z, size_t zn, char *pt, size_t pn, char *cal, size_t cn, int *pending, char *err, size_t en) {
    if (pending) *pending = 0;
    if (err && en) err[0] = 0;
    if (!tr_live.status) { tr_server_model(g, gn, z, zn, pt, pn, cal, cn); return; }
    if (tr_live.gguf[0] == '/') snprintf(g, gn, "%s", tr_live.gguf);
    else snprintf(g, gn, "%s/%s", tr_root, tr_live.gguf);
    int pend_tmp = 0; char err_tmp[256] = "";
    tr_live.status(z, zn, pt, pn, cal, cn, pending ? pending : &pend_tmp, err ? err : err_tmp, err ? en : sizeof err_tmp);
}

/* GGUF 的 n-gram 目录: <GGUF 所在目录>/../deepseek-engram 存在就是它, 否则空串(Qwen4 用同目录 .engram4 PLE, 不挂 deepseek-engram) */
void tr_engram_of(const char *gguf_abs, char *out, size_t n) {
    out[0] = 0;
    const char *bn = strrchr(gguf_abs, '/');
    bn = bn ? bn + 1 : gguf_abs;
    if (strstr(bn, "Qwen4") || strstr(bn, "qwen4")) return;
    char d[TR_PATH * 2 + 8]; snprintf(d, sizeof d, "%s", gguf_abs);
    char *s = strrchr(d, '/'); if (s) *s = 0;
    s = strrchr(d, '/'); if (s) *s = 0;
    snprintf(out, n, "%s/deepseek-engram", d);
    if (!is_dir(out)) out[0] = 0;
}

void tr_read_fnv_file(const char *dir_abs, char *out, size_t n) {
    char p[TR_PATH * 2 + 32]; snprintf(p, sizeof p, "%s/base.fnv", dir_abs);
    unsigned long long h = 0; unsigned c = 0; out[0] = 0;
    FILE *f = fopen(p, "r"); if (!f) return;
    if (fscanf(f, "%llx %u", &h, &c) == 2) snprintf(out, n, "%016llx %u", h, c);
    fclose(f);
}

static bool has_pt_weights(const char *dir_abs) {
    DIR *d = opendir(dir_abs); if (!d) return false;
    struct dirent *de; bool ok = false;
    while (!ok && (de = readdir(d))) {
        const size_t n = strlen(de->d_name);
        ok = n > 4 && !strcmp(de->d_name + n - 4, ".bin") &&
             (!strncmp(de->d_name, "amp_L", 5) || !strncmp(de->d_name, "gr_L", 4));
    }
    closedir(d);
    return ok;
}

typedef struct { char path[TR_PATH + 600], run[256], fnv[40]; time_t t; } pt_ent;

static int scan_pt_dir(const char *root_dir, bool allow_direct, const char *filter_fnv, pt_ent *c, int cap) {
    int nc = 0;
    DIR *d = opendir(root_dir); struct dirent *de;
    while (d && (de = readdir(d))) {
        if (de->d_name[0] == '.') continue;
        char dirp[TR_PATH + 300], pickp[TR_PATH + 320], tgt[TR_PATH + 600], pk[64] = "", fnv[40] = "";
        struct stat st; time_t mt = 0;
        snprintf(dirp, sizeof dirp, "%s/%s", root_dir, de->d_name);
        if (!is_dir(dirp)) continue;
        snprintf(pickp, sizeof pickp, "%s/pick.txt", dirp);
        FILE *f = stat(pickp, &st) == 0 ? fopen(pickp, "r") : NULL;
        if (f) {
            if (!fgets(pk, sizeof pk, f)) pk[0] = 0;
            fclose(f); pk[strcspn(pk, "\n")] = 0;
            if (!pk[0] || !tr_clean(pk, "_")) continue;
            snprintf(tgt, sizeof tgt, "%s/%s", dirp, pk);
            mt = st.st_mtime;
        } else if (allow_direct && stat(dirp, &st) == 0) {
            snprintf(tgt, sizeof tgt, "%s", dirp);
            mt = st.st_mtime;
        } else continue;
        if (!is_dir(tgt)) continue;
        tr_read_fnv_file(tgt, fnv, sizeof fnv);
        if (!fnv[0] || (filter_fnv && filter_fnv[0] && strcmp(fnv, filter_fnv) != 0)) continue;
        if (allow_direct && !has_pt_weights(tgt)) continue;
        int k = nc;
        if (nc == cap) { k = 0; for (int i = 1; i < nc; i++) if (c[i].t < c[k].t) k = i; if (c[k].t >= mt) continue; }
        else nc++;
        snprintf(c[k].path, sizeof c[k].path, "%s", tgt);
        snprintf(c[k].run, sizeof c[k].run, "%s", de->d_name);
        snprintf(c[k].fnv, sizeof c[k].fnv, "%s", fnv);
        c[k].t = mt;
    }
    if (d) closedir(d);
    return nc;
}

static void emit_pt_list(ds4_buf *b, const char *key, const char *root_dir, bool allow_direct) {
    pt_ent c[MAX_POSTTRAINS];
    const int nc = scan_pt_dir(root_dir, allow_direct, NULL, c, MAX_POSTTRAINS);
    ds4_buf_printf(b, ",\"%s\":[", key);
    for (int done = 0; done < nc; done++) {
        int k = -1; for (int i = 0; i < nc; i++) if (c[i].t >= 0 && (k < 0 || c[i].t > c[k].t)) k = i;
        char rdir[TR_PATH + 300]; snprintf(rdir, sizeof rdir, "%s/%s", root_dir, c[k].run);
        tr_run_meta meta; tr_meta_read(rdir, &meta);
        ds4_buf_puts(b, done ? ",{\"path\":" : "{\"path\":"); ds4_json_escape(b, tr_rel(c[k].path));
        ds4_buf_puts(b, ",\"run\":"); ds4_json_escape(b, c[k].run);
        ds4_buf_puts(b, ",\"title\":"); ds4_json_escape(b, meta.title[0] ? meta.title : c[k].run);
        ds4_buf_puts(b, ",\"gguf\":"); ds4_json_escape(b, meta.gguf);
        ds4_buf_puts(b, ",\"fnv\":"); ds4_json_escape(b, c[k].fnv);
        ds4_buf_printf(b, ",\"time\":%ld}", (long)c[k].t);
        c[k].t = -1;
    }
    ds4_buf_putc(b, ']');
}

bool tr_best_bundled_pt(const char *gguf_abs, const char *prefix, const char *want_fnv,
                        char *out_abs, size_t out_n) {
    if (out_abs && out_n) out_abs[0] = 0;
    if (!gguf_abs || !gguf_abs[0] || !prefix || !prefix[0] || !want_fnv || !want_fnv[0] || !out_abs || !out_n) return false;
    char dir[TR_PATH * 2 + 8];
    snprintf(dir, sizeof dir, "%s", gguf_abs);
    char *sl = strrchr(dir, '/');
    if (!sl) return false;
    *sl = 0;
    DIR *d = opendir(dir);
    if (!d) return false;
    struct dirent *de;
    char best[TR_PATH * 2 + 300] = "", best_name[256] = "";
    time_t best_t = -1;
    const size_t pl = strlen(prefix);
    while ((de = readdir(d))) {
        if (de->d_name[0] == '.' || strncmp(de->d_name, prefix, pl) != 0) continue;
        char sub[TR_PATH * 2 + 300], fnv[40] = "";
        struct stat st;
        snprintf(sub, sizeof sub, "%s/%s", dir, de->d_name);
        if (stat(sub, &st) != 0 || !S_ISDIR(st.st_mode)) continue;
        tr_read_fnv_file(sub, fnv, sizeof fnv);
        if (strcmp(fnv, want_fnv) != 0 || !has_pt_weights(sub)) continue;
        if (st.st_mtime > best_t || (st.st_mtime == best_t && strcmp(de->d_name, best_name) > 0)) {
            best_t = st.st_mtime;
            snprintf(best_name, sizeof best_name, "%s", de->d_name);
            snprintf(best, sizeof best, "%s", sub);
        }
    }
    closedir(d);
    if (!best[0]) return false;
    snprintf(out_abs, out_n, "%s", best);
    return true;
}

bool tr_best_cal_for(const char *want_fnv, char *out_abs, size_t out_n) {
    if (out_abs && out_n) out_abs[0] = 0;
    if (!want_fnv || !want_fnv[0] || !out_abs || !out_n) return false;
    pt_ent c[MAX_POSTTRAINS];
    const int nc = scan_pt_dir(tr_cald, true, want_fnv, c, MAX_POSTTRAINS);
    if (nc <= 0) return false;
    int best = 0;
    for (int i = 1; i < nc; i++) if (c[i].t > c[best].t) best = i;
    snprintf(out_abs, out_n, "%s", c[best].path);
    return true;
}

void tr_emit_posttrains(ds4_buf *b) {
    emit_pt_list(b, "posttrains", tr_ftd, false);
    emit_pt_list(b, "cal_posttrains", tr_cald, true);
}

/* gguf/serve_pick.txt(格式见 serve_1m_spark.sh pick): 第 1 行 GGUF, 第 2 行侧车或 none, 之后逐行额外参数 */
void tr_pick_read_all(char *g, size_t gn, char *z, size_t zn, char *pt, size_t pn, char *cal, size_t cn) {
    char p[TR_PATH + 32], ln[TR_PATH + 64]; snprintf(p, sizeof p, "%s/gguf/serve_pick.txt", tr_root);
    if (g && gn) g[0] = 0; if (z && zn) z[0] = 0; if (pt && pn) pt[0] = 0; if (cal && cn) cal[0] = 0;
    FILE *f = fopen(p, "r"); if (!f) return;
    if (g && gn && fgets(g, (int)gn, f)) g[strcspn(g, "\n")] = 0; else { char tmp[256]; (void)fgets(tmp, sizeof tmp, f); }
    if (z && zn && fgets(z, (int)zn, f)) z[strcspn(z, "\n")] = 0; else { char tmp[256]; (void)fgets(tmp, sizeof tmp, f); }
    int want = 0;
    while (fgets(ln, sizeof ln, f)) {
        ln[strcspn(ln, "\n")] = 0;
        if (want == 1) { if (pt && pn) snprintf(pt, pn, "%s", ln); want = 0; }
        else if (want == 2) { if (cal && cn) snprintf(cal, cn, "%s", ln); want = 0; }
        else if (!strcmp(ln, "--posttrain")) want = 1;
        else if (!strcmp(ln, "--posttrain-cal")) want = 2;
    }
    fclose(f);
}

/* 先写临时再改名: 读的一方(起服 / 训练线程 / serve_1m_spark.sh)不会读到半个文件 */
bool tr_pick_write(const char *gguf_abs, const char *zch_abs, const char *pt_abs, const char *cal_abs, char *err, size_t errn) {
    char eg[TR_PATH * 2 + 32], p[TR_PATH + 32], tmp[TR_PATH + 40];
    tr_engram_of(gguf_abs, eg, sizeof eg);
    snprintf(p, sizeof p, "%s/gguf/serve_pick.txt", tr_root); snprintf(tmp, sizeof tmp, "%s.tmp", p);
    FILE *f = fopen(tmp, "w");
    if (!f) { snprintf(err, errn, "写不了 %s", tmp); return false; }
    fprintf(f, "%s\n%s\n", gguf_abs, (zch_abs && zch_abs[0]) ? zch_abs : "none");
    if (eg[0]) fprintf(f, "--engram-dir\n%s\n", eg);
    if (pt_abs && pt_abs[0]) fprintf(f, "--posttrain\n%s\n", pt_abs);
    if (cal_abs && cal_abs[0]) fprintf(f, "--posttrain-cal\n%s\n", cal_abs);
    fclose(f);
    if (rename(tmp, p) != 0) { snprintf(err, errn, "改名 %s 失败", p); return false; }
    return true;
}

bool tr_validate_pt_dir(const char *rel_pt, const char *label, const char *want_fnv, bool need_weights,
                        char *out_abs, size_t out_n, char *err, size_t errn) {
    struct stat st;
    if (!tr_clean(rel_pt, "._/-") || strstr(rel_pt, "..") || strncmp(rel_pt, "gguf/", 5)) {
        snprintf(err, errn, "%s路径不合法", label); return false;
    }
    snprintf(out_abs, out_n, "%s/%s", tr_root, rel_pt);
    if (stat(out_abs, &st) || !S_ISDIR(st.st_mode)) { snprintf(err, errn, "%s目录不存在", label); return false; }
    char want[40]; tr_read_fnv_file(out_abs, want, sizeof want);
    if (!want[0]) { snprintf(err, errn, "%s没有 base.fnv, 核不了它配哪份侧车", label); return false; }
    if (strcmp(want, want_fnv)) { snprintf(err, errn, "这份%s是对着另一份侧车训的(base.fnv 对不上), 挂上去引擎会拒", label); return false; }
    if (need_weights && !has_pt_weights(out_abs)) { snprintf(err, errn, "%s目录缺少 amp_L*.bin / gr_L*.bin", label); return false; }
    return true;
}

/* ---------------- 训练元信息(meta.json)与每基座模型单启用结果(active_results.json) ---------------- */
static void ensure_dir_p(const char *dir) {
    char tmp[TR_PATH + 320]; snprintf(tmp, sizeof tmp, "%s", dir);
    const size_t rlen = strlen(tr_root);
    char *s = (!strncmp(tmp, tr_root, rlen) && tmp[rlen] == '/') ? tmp + rlen + 1 : tmp + 1;
    for (; *s; s++) if (*s == '/') { *s = 0; mkdir(tmp, 0755); *s = '/'; }
    mkdir(tmp, 0755);
}

static bool atomic_write(const char *path, const char *data, size_t len, char *err, size_t errn) {
    char tmp[TR_PATH + 384]; snprintf(tmp, sizeof tmp, "%s.tmp", path);
    FILE *f = fopen(tmp, "wb");
    if (!f) { if (err && errn) snprintf(err, errn, "写不了 %s", tmp); return false; }
    const bool ok = !len || fwrite(data, 1, len, f) == len;
    fclose(f);
    if (!ok) { remove(tmp); if (err && errn) snprintf(err, errn, "写入失败 %s", tmp); return false; }
#ifdef _WIN32
    remove(path);
#endif
    if (rename(tmp, path) != 0) { remove(tmp); if (err && errn) snprintf(err, errn, "改名失败 %s", path); return false; }
    return true;
}

bool tr_valid_title(const char *s) {
    if (!s) return false;
    for (size_t n = 0; s[n]; n++) if ((unsigned char)s[n] < 0x20 || n >= 160) return false;
    return true;
}

bool tr_meta_write(const char *run_dir_abs, const char *title, const char *gguf_rel, const char *zch_rel, long created) {
    char p[TR_PATH + 340]; snprintf(p, sizeof p, "%s/meta.json", run_dir_abs);
    ds4_buf b = {0};
    ds4_buf_puts(&b, "{\"title\":"); ds4_json_escape(&b, title ? title : "");
    ds4_buf_puts(&b, ",\"gguf\":"); ds4_json_escape(&b, gguf_rel ? gguf_rel : "");
    ds4_buf_puts(&b, ",\"zchain\":"); ds4_json_escape(&b, zch_rel ? zch_rel : "");
    ds4_buf_printf(&b, ",\"created\":%ld}\n", created);
    const bool ok = atomic_write(p, b.ptr, b.len, NULL, 0);
    ds4_buf_free(&b);
    return ok;
}

void tr_meta_read(const char *run_dir_abs, tr_run_meta *out) {
    memset(out, 0, sizeof *out);
    char p[TR_PATH + 340]; snprintf(p, sizeof p, "%s/meta.json", run_dir_abs);
    char *t = tr_slurp(p, NULL);
    if (!t) return;
    const char *q = t; json_ws(&q);
    if (*q == '{') {
        q++;
        for (;;) {
            json_ws(&q); if (*q == '}' || !*q) break;
            char *k = NULL; if (!json_string(&q, &k)) break;
            json_ws(&q); if (*q != ':') { free(k); break; }
            q++; json_ws(&q);
            if (!strcmp(k, "title") || !strcmp(k, "gguf") || !strcmp(k, "zchain")) {
                char *v = NULL;
                if (json_string(&q, &v)) {
                    if (!strcmp(k, "title")) snprintf(out->title, sizeof out->title, "%s", v);
                    else if (!strcmp(k, "gguf")) snprintf(out->gguf, sizeof out->gguf, "%s", v);
                    else snprintf(out->zchain, sizeof out->zchain, "%s", v);
                    free(v);
                } else { free(k); break; }
            } else if (!strcmp(k, "created")) {
                double num = 0; if (json_number(&q, &num)) out->created = (long)num; else { free(k); break; }
            } else if (!json_skip_value(&q)) { free(k); break; }
            free(k); json_ws(&q); if (*q == ',') q++;
        }
    }
    free(t);
}

typedef struct { char *k, *v; } kv_ent;
static void kv_free(kv_ent *v, size_t n) { for (size_t i = 0; i < n; i++) { free(v[i].k); free(v[i].v); } free(v); }
static void active_path(char *out, size_t n) { snprintf(out, n, "%s/active_results.json", tr_ftd); }

static void active_load_locked(kv_ent **out, size_t *n) {
    *out = NULL; *n = 0;
    char p[TR_PATH + 48]; active_path(p, sizeof p);
    char *t = tr_slurp(p, NULL); if (!t) return;
    const char *q = t; json_ws(&q);
    if (*q == '{') {
        q++;
        for (;;) {
            json_ws(&q); if (*q == '}' || !*q) break;
            char *k = NULL, *v = NULL; if (!json_string(&q, &k)) break;
            json_ws(&q); if (*q != ':') { free(k); break; }
            q++; json_ws(&q);
            if (*q == '"') {
                if (!json_string(&q, &v)) { free(k); break; }
                if (k[0] && v[0]) {
                    kv_ent *nv = realloc(*out, (*n + 1) * sizeof *nv);
                    if (nv) { *out = nv; (*out)[*n].k = k; (*out)[*n].v = v; (*n)++; } else { free(k); free(v); }
                } else { free(k); free(v); }
            } else { free(k); if (!json_skip_value(&q)) break; }
            json_ws(&q); if (*q == ',') q++;
        }
    }
    free(t);
}

bool tr_active_result_get(const char *gguf_rel, char *pt_rel, size_t n) {
    if (pt_rel && n) pt_rel[0] = 0;
    if (!gguf_rel || !gguf_rel[0] || !pt_rel || !n) return false;
    pthread_mutex_lock(&g_active_mu);
    kv_ent *v = NULL; size_t cnt = 0; active_load_locked(&v, &cnt);
    bool hit = false;
    for (size_t i = 0; i < cnt; i++) if (!strcmp(v[i].k, gguf_rel)) { snprintf(pt_rel, n, "%s", v[i].v); hit = true; break; }
    kv_free(v, cnt); pthread_mutex_unlock(&g_active_mu);
    return hit;
}

bool tr_active_result_set(const char *gguf_rel, const char *pt_rel, char *prev_pt, size_t pn, char *err, size_t errn) {
    if (prev_pt && pn) prev_pt[0] = 0;
    if (!gguf_rel || !gguf_rel[0]) { if (err && errn) snprintf(err, errn, "缺少关联模型"); return false; }
    pthread_mutex_lock(&g_active_mu);
    kv_ent *v = NULL; size_t cnt = 0; active_load_locked(&v, &cnt);
    size_t idx = cnt;
    for (size_t i = 0; i < cnt; i++) if (!strcmp(v[i].k, gguf_rel)) { idx = i; if (prev_pt && pn) snprintf(prev_pt, pn, "%s", v[i].v); break; }
    if (pt_rel && pt_rel[0]) {
        if (idx < cnt) { free(v[idx].v); v[idx].v = strdup(pt_rel); }
        else {
            kv_ent *nv = realloc(v, (cnt + 1) * sizeof *nv);
            if (!nv) { kv_free(v, cnt); pthread_mutex_unlock(&g_active_mu); if (err && errn) snprintf(err, errn, "内存不够"); return false; }
            v = nv; v[cnt].k = strdup(gguf_rel); v[cnt].v = strdup(pt_rel); cnt++;
        }
    } else if (idx < cnt) {
        free(v[idx].k); free(v[idx].v);
        if (idx + 1 < cnt) memmove(&v[idx], &v[idx + 1], (cnt - idx - 1) * sizeof *v);
        cnt--;
    }
    ensure_dir_p(tr_ftd);
    ds4_buf b = {0}; ds4_buf_putc(&b, '{');
    for (size_t i = 0; i < cnt; i++) { if (i) ds4_buf_putc(&b, ','); ds4_json_escape(&b, v[i].k); ds4_buf_putc(&b, ':'); ds4_json_escape(&b, v[i].v); }
    ds4_buf_puts(&b, "}\n");
    char p[TR_PATH + 48]; active_path(p, sizeof p);
    const bool ok = atomic_write(p, b.ptr, b.len, err, errn);
    ds4_buf_free(&b); kv_free(v, cnt); pthread_mutex_unlock(&g_active_mu);
    return ok;
}
