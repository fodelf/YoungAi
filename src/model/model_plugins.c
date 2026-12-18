/* model_plugins.c — ②侧车与 ③ 后训练件的目录扫描、serve_pick.txt 读写与热切校验(从 model_catalog.c 拆出以守 500 行线)。 */
#include "model_internal.h"
#include "../common/ds4_gr_fnv.h"
#include <dirent.h>
#include <sys/stat.h>
#include <time.h>

#define MAX_POSTTRAINS 8   /* 聊天页下拉/开关关联列最近几份 ③ */

const char *tr_rel(const char *p) {
    const size_t n = strlen(tr_root);
    return (!strncmp(p, tr_root, n) && p[n] == '/') ? p + n + 1 : p;
}

static bool is_dir(const char *p) { struct stat st; return stat(p, &st) == 0 && S_ISDIR(st.st_mode); }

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
        ds4_buf_puts(b, done ? ",{\"path\":" : "{\"path\":"); ds4_json_escape(b, tr_rel(c[k].path));
        ds4_buf_puts(b, ",\"run\":"); ds4_json_escape(b, c[k].run);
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
