/* model_catalog.c — 工作台"模型"页的接口(2026-10-10, 用户 "少一个模型 tab, 可以下载模型, 跟 unsloth 的客户端页面一样")。总述见 model_internal.h。
 *
 * 本机模型 = gguf/ 下三层以内、≥8 GiB 的 .gguf。小于这个的是 MTP/草稿器之类的部件, 单独装不起来, 列出来只会让人点错。
 *   再只留当前底座的、同名只留一份(规则见 current_base / add_model)。
 * 配套侧车 = 与 GGUF 同目录、名字以 "<GGUF 去掉 .gguf>-" 开头、里面有 gr_L*.bin 或 manifest.txt 的目录。
 *   反修产物和 HF 发布包都是这个命名, 所以按前缀配对, 不需要任何清单。
 * n-gram 表: GGUF 上一级目录里有 deepseek-engram/(下载包的布局)就给起服加 --engram-dir;
 *   没有就用 GGUF 元数据里记的路径(本机自己量化的模型, 那条路径在本机是真的)。
 * 下载 = hf_install.sh download --dir gguf/hub(含改图用的分割权重 seg/mobile_sam.pt, 不进发布包); 进度 = hf_install.sh probe(只看盘不联网)。包里有什么、每件多大只写在那个脚本里,
 *   这里一个数也不抄 —— 抄了迟早和发布包对不上。速度/剩余时间由页面拿两次读数的差自己算。
 * 加载 = 把选择写进 gguf/serve_pick.txt, 再让主进程停了模型子进程重起(serve_1m_spark.sh 不带参数时读它)。
 *   训练中点加载只写文件不打断训练: 训完 train_cycle.sh 装回来的就是新选的这套。 */
#include "model_internal.h"
#include "../common/ds4_gr_fnv.h"   /* ③ 配 ② 的指纹: 与引擎核对、解算器落盘同一份算法 */
#include <dirent.h>
#include <errno.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#define MODEL_MIN_BYTES (8ull << 30)
#define MAX_SIDECARS 64
/* 指纹扫层上限: 引擎按模型元数据的层数扫, ds4-train 不链引擎拿不到那个数。扫到 64(比 V4.x 的层数都大)结果一样 ——
 * 侧车里没有超出真实层数的文件, 不存在的层号本来就跳过。真对不上时引擎热切前的试探装载还会再拒一次。 */
#define FNV_SCAN_LAYERS 64

tr_live_t tr_live;

static bool ends_with(const char *s, const char *suf) { const size_t a = strlen(s), b = strlen(suf); return a >= b && !strcmp(s + a - b, suf); }
static bool is_dir(const char *p) { struct stat st; return stat(p, &st) == 0 && S_ISDIR(st.st_mode); }

static bool is_sidecar_dir(const char *p) {
    DIR *d = opendir(p); if (!d) return false;
    struct dirent *de; bool ok = false;
    while (!ok && (de = readdir(d))) ok = !strncmp(de->d_name, "gr_L", 4) || !strcmp(de->d_name, "manifest.txt");
    closedir(d);
    return ok;
}
static int cmp_str(const void *a, const void *b) { return strcmp(*(char *const *)a, *(char *const *)b); }

/* GGUF 的配套侧车: 同目录、"<GGUF 去 .gguf>-" 前缀、里面有 gr_L*.bin / manifest.txt。回填 strdup 的绝对路径(按名排序), 调用方 free */
static int list_sidecars(const char *gguf_abs, char *out[], int max) {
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
        if (is_dir(p) && is_sidecar_dir(p)) out[ns++] = strdup(p);
    }
    if (d) closedir(d);
    qsort(out, (size_t)ns, sizeof *out, cmp_str);
    return ns;
}

static void emit_model(ds4_buf *b, int n, const char *abs, const struct stat *st) {
    char eg[TR_PATH + 640], hub[TR_PATH + 24], hub_q4[TR_PATH + 32];
    snprintf(hub, sizeof hub, "%s/gguf/hub/", tr_root);
    snprintf(hub_q4, sizeof hub_q4, "%s/gguf/hub-qwen4/", tr_root);
    tr_engram_of(abs, eg, sizeof eg);
    const bool in_hub = !strncmp(abs, hub, strlen(hub)) || !strncmp(abs, hub_q4, strlen(hub_q4));
    ds4_buf_puts(b, n ? "," : "");
    ds4_buf_puts(b, "{\"path\":"); ds4_json_escape(b, tr_rel(abs));
    ds4_buf_printf(b, ",\"bytes\":%lld,\"mtime\":%ld,\"hub\":%s,\"engram\":", (long long)st->st_size, (long)st->st_mtime, in_hub ? "true" : "false");
    ds4_json_escape(b, eg[0] ? tr_rel(eg) : "");
    ds4_buf_puts(b, ",\"sidecars\":[");
    char *sc[MAX_SIDECARS]; const int ns = list_sidecars(abs, sc, MAX_SIDECARS);
    for (int i = 0; i < ns; i++) { if (i) ds4_buf_putc(b, ','); ds4_json_escape(b, tr_rel(sc[i])); free(sc[i]); }
    ds4_buf_puts(b, "]}");
}

/* 侧车目录的指纹("十六进制 文件数", 与 ③/④ 的 base.fnv 同写法)。整目录 40 MB 量级, 每 2.5 s 一轮重算不划算: 按目录修改时间缓存 */
static void sidecar_fnv(const char *dir_abs, char *out, size_t n) {
    static struct { char path[TR_PATH * 2 + 8]; time_t mt; char fnv[40]; } cache[MAX_SIDECARS];
    static int nc;
    struct stat st; const time_t mt = stat(dir_abs, &st) == 0 ? st.st_mtime : 0;
    for (int i = 0; i < nc; i++) if (!strcmp(cache[i].path, dir_abs) && cache[i].mt == mt) { snprintf(out, n, "%s", cache[i].fnv); return; }
    unsigned cnt = 0; const uint64_t h = ds4_gr_dir_fnv(dir_abs, FNV_SCAN_LAYERS, &cnt);
    snprintf(out, n, "%016llx %u", (unsigned long long)h, cnt);
    const int k = nc < MAX_SIDECARS ? nc++ : (int)(mt % MAX_SIDECARS);
    snprintf(cache[k].path, sizeof cache[k].path, "%s", dir_abs); cache[k].mt = mt; snprintf(cache[k].fnv, sizeof cache[k].fnv, "%s", out);
}

/* 本机模型只列当前底座的(10-18 用户: "模型列表只保留 DeepSeek-V4.1-Flash-1017, 旧模型不要显示")。
 * 当前底座 = hf_install.sh 的 BASE_REPO 斜杠后半截, 文件名以它加 '-' 或 '.' 开头才列: 新旧底座量出来的 GGUF 元数据 general.name
 * 一样, 只有文件名分得开; 底座名只写在那个脚本里, 换底座改那一处这里跟着变。读不到(脚本不在)= 不筛。
 * 装着的 / 下次要装的不管哪个底座都列: 聊天页的侧车下拉按装着的模型去这张表里找侧车, 不列它下拉就空了。 */
static void read_base_repo(const char *script, char out[256]) {
    char p[TR_PATH + 80], ln[512]; out[0] = 0;
    snprintf(p, sizeof p, "%s/gguf-tools/scripts/%s", tr_root, script);
    FILE *f = fopen(p, "r");
    while (f && fgets(ln, sizeof ln, f)) if (sscanf(ln, "BASE_REPO=\"%*[^/]/%255[^\"]\"", out) == 1) break;
    if (f) fclose(f);
}
static void current_bases(char out[2][256]) {
    read_base_repo("hf_install.sh", out[0]);
    read_base_repo("qwen4_install.sh", out[1]);
}
typedef struct { char abs[TR_PATH + 600]; struct stat st; int rank; } mcand;
typedef struct { mcand *v; int n, cap; const char *bases[2], *keep[2]; } mscan;

static bool matches_any_base(const char *const bases[2], const char *name) {
    bool any = false;
    for (int i = 0; i < 2; i++) {
        const char *base = bases[i];
        if (!base || !base[0]) continue;
        any = true;
        const size_t bl = strlen(base);
        if (!strncmp(name, base, bl) && (name[bl] == '-' || name[bl] == '.')) return true;
    }
    return !any;
}

static void add_model(mscan *s, const char *abs, const char *name, const struct stat *st) {
    const bool keep = !strcmp(abs, s->keep[0]) || !strcmp(abs, s->keep[1]);
    if (!keep && (strstr(name, "-fp-ref.") || !matches_any_base(s->bases, name))) return;
    char *sc[MAX_SIDECARS]; const int ns = list_sidecars(abs, sc, MAX_SIDECARS);
    for (int i = 0; i < ns; i++) free(sc[i]);
    const int rank = (keep ? 2 : 0) + (ns > 0);
    /* 同名只列一份: 备份拷贝(spark 上 gguf/v41/backup-20260925 里就有一份)和正本同名, 页面上两行一模一样, 分不清点的是哪个。
     * 留 装着/要装的 > 有侧车的 > 路径短的 */
    for (int i = 0; i < s->n; i++) {
        if (strcmp(strrchr(s->v[i].abs, '/') + 1, name)) continue;
        if (rank > s->v[i].rank || (rank == s->v[i].rank && strlen(abs) < strlen(s->v[i].abs))) {
            snprintf(s->v[i].abs, sizeof s->v[i].abs, "%s", abs); s->v[i].st = *st; s->v[i].rank = rank;
        }
        return;
    }
    if (s->n == s->cap) { mcand *v = realloc(s->v, (size_t)(s->cap = s->cap ? s->cap * 2 : 8) * sizeof *v); if (!v) return; s->v = v; }
    snprintf(s->v[s->n].abs, sizeof s->v[s->n].abs, "%s", abs); s->v[s->n].st = *st; s->v[s->n++].rank = rank;
}

/* gguf/ 往下三层(gguf/hub/model/X.gguf 正好三层)。用 lstat: ./ds4flash.gguf 这类别名软链不重复列, 目录软链也不会绕圈 */
static void scan_models(mscan *s, const char *dir, int depth) {
    DIR *d = opendir(dir); if (!d) return;
    struct dirent *de;
    while ((de = readdir(d))) {
        if (de->d_name[0] == '.') continue;
        const bool gg = ends_with(de->d_name, ".gguf");
#ifndef _WIN32
        if (!gg && (de->d_type != DT_DIR && de->d_type != DT_UNKNOWN)) continue;   /* 产物目录里成千上万的 .bin 不逐个 stat */
#endif
        char p[TR_PATH + 600]; snprintf(p, sizeof p, "%s/%s", dir, de->d_name);
        struct stat st; if (lstat(p, &st)) continue;
        if (S_ISDIR(st.st_mode)) { if (depth > 0 && !ends_with(de->d_name, "-engine")) scan_models(s, p, depth - 1); }
        else if (gg && S_ISREG(st.st_mode) && (unsigned long long)st.st_size >= MODEL_MIN_BYTES) add_model(s, p, de->d_name, &st);
    }
    closedir(d);
}

/* ui_logs/ 下名字以 prefix 开头的最新一份的尾巴(下载日志带进度条, 跑一整天能到几十 MB, 只读最后 4 KB) */
static time_t log_tail(ds4_buf *b, const char *const prefixes[]) {
    char ld[TR_PATH + 16], best[TR_PATH + 300] = ""; time_t bt = 0;
    snprintf(ld, sizeof ld, "%s/ui_logs", tr_ftd);
    DIR *d = opendir(ld); struct dirent *de;
    while (d && (de = readdir(d))) {
        bool hit = false;
        for (int i = 0; prefixes[i]; i++) hit |= !strncmp(de->d_name, prefixes[i], strlen(prefixes[i]));
        if (!hit) continue;
        char p[TR_PATH + 300]; snprintf(p, sizeof p, "%s/%s", ld, de->d_name);
        struct stat st; if (!stat(p, &st) && st.st_mtime >= bt) { bt = st.st_mtime; snprintf(best, sizeof best, "%s", p); }
    }
    if (d) closedir(d);
    FILE *f = best[0] ? fopen(best, "rb") : NULL;
    if (!f) { ds4_buf_puts(b, "\"\""); return 0; }
    fseek(f, 0, SEEK_END); const long sz = ftell(f); fseek(f, sz > 4096 ? sz - 4096 : 0, SEEK_SET);
    char t[4097]; const size_t got = fread(t, 1, 4096, f); fclose(f); t[got] = 0;
    for (size_t i = 0; i < got; i++) if (!t[i]) t[i] = ' ';
    ds4_json_escape(b, t);
    return bt;
}

static void emit_hub_one(ds4_buf *b, const char *id, const char *sh_name, const char *ps_name, const char *hub_rel, const char *log_pfx, bool dl_on) {
    char ln[1024], shard0[256] = "", base[256] = "";
    ds4_buf_puts(b, "{\"id\":"); ds4_json_escape(b, id);
    ds4_buf_puts(b, ",\"dir\":"); ds4_json_escape(b, hub_rel);
    ds4_buf_printf(b, ",\"downloading\":%s,\"sidecars\":[", dl_on ? "true" : "false");
    ds4_buf tail = {0};
    int nsc = 0;
#ifdef _WIN32
    (void)sh_name;
    char script[TR_PATH + 80], hubdir[TR_PATH + 48];
    snprintf(script, sizeof script, "%s/gguf-tools/scripts/%s", tr_root, ps_name);
    snprintf(hubdir, sizeof hubdir, "%s/%s", tr_root, hub_rel);
    const char *argv[] = {"powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", script, "probe", "--dir", hubdir, NULL};
    char *out = NULL; size_t out_len = 0;
    ds4_win_exec_capture(argv, tr_root, NULL, 0, &out, &out_len, 128 * 1024, 15, NULL);
    const char *p = out ? out : "";
    while (*p) {
        const char *nl = strchr(p, '\n');
        size_t len = nl ? (size_t)(nl - p) : strlen(p);
        if (len >= sizeof(ln)) len = sizeof(ln) - 1;
        memcpy(ln, p, len); ln[len] = 0;
        if (len > 0 && ln[len - 1] == '\r') ln[len - 1] = 0;
        p = nl ? nl + 1 : p + len;
#else
    (void)ps_name;
    char cmd[TR_PATH * 2 + 160];
    snprintf(cmd, sizeof cmd, "bash '%s/gguf-tools/scripts/%s' probe --dir '%s/%s' 2>/dev/null", tr_root, sh_name, tr_root, hub_rel);
    FILE *f = popen(cmd, "r");
    while (f && fgets(ln, sizeof ln, f)) {
#endif
        char a[512] = "", c[512] = ""; long long x = 0, y = 0;
        if (sscanf(ln, "repo %511s", a) == 1) { ds4_buf_puts(&tail, ",\"repo\":"); ds4_json_escape(&tail, a); }
        else if (sscanf(ln, "shards %255s", shard0) == 1) {}
        else if (sscanf(ln, "base %255s", base) == 1) {}
        else if (sscanf(ln, "gguf %511s %lld %lld", a, &x, &y) == 3) { ds4_buf_puts(&tail, ",\"gguf\":{\"name\":"); ds4_json_escape(&tail, a); ds4_buf_printf(&tail, ",\"bytes\":%lld,\"have\":%lld}", x, y); }
        else if (sscanf(ln, "engram %lld %lld", &x, &y) == 2) ds4_buf_printf(&tail, ",\"engram\":{\"bytes\":%lld,\"have\":%lld}", x, y);
        else if (sscanf(ln, "vision %511s %lld %lld", a, &x, &y) == 3) { ds4_buf_puts(&tail, ",\"vision\":{\"name\":"); ds4_json_escape(&tail, a); ds4_buf_printf(&tail, ",\"bytes\":%lld,\"have\":%lld}", x, y); }
        else if (sscanf(ln, "seg %511s %lld %lld", a, &x, &y) == 3) { ds4_buf_puts(&tail, ",\"seg\":{\"name\":"); ds4_json_escape(&tail, a); ds4_buf_printf(&tail, ",\"bytes\":%lld,\"have\":%lld}", x, y); }
        else if (sscanf(ln, "support %lld %lld", &x, &y) == 2) ds4_buf_printf(&tail, ",\"support\":{\"bytes\":%lld,\"have\":%lld}", x, y);
        else if (sscanf(ln, "sidecar %511s %511s %lld", a, c, &x) == 3) {
            ds4_buf_puts(b, nsc++ ? ",{\"domain\":" : "{\"domain\":"); ds4_json_escape(b, a);
            ds4_buf_puts(b, ",\"dir\":"); ds4_json_escape(b, c); ds4_buf_printf(b, ",\"have\":%s}", x ? "true" : "false");
        }
    }
#ifdef _WIN32
    free(out);
#else
    if (f) pclose(f);
#endif
    ds4_buf_putc(b, ']');
    if (tail.len) ds4_buf_append(b, tail.ptr, tail.len);
    ds4_buf_free(&tail);
    char hint[TR_PATH + 300] = "";
    const char *bn = strrchr(base, '/'); bn = bn ? bn + 1 : base;
    if (shard0[0] && bn[0]) {
        char p[TR_PATH + 600]; struct stat st;
        snprintf(p, sizeof p, "%s/hf/%s/%s", tr_root, bn, shard0);
        if (!stat(p, &st) && S_ISREG(st.st_mode)) snprintf(hint, sizeof hint, "hf/%s", bn);
    }
    ds4_buf_puts(b, ",\"engram_hint\":"); ds4_json_escape(b, hint);
    const char *lpfx[2] = { log_pfx, NULL };
    ds4_buf_puts(b, ",\"log\":"); log_tail(b, lpfx);
    ds4_buf_puts(b, "}");
}

static void emit_quad(ds4_buf *b, const char *key, const char *g, const char *z, const char *pt, const char *cal) {
    ds4_buf_printf(b, ",\"%s\":", key);
    if (!g[0]) { ds4_buf_puts(b, "null"); return; }
    ds4_buf_puts(b, "{\"gguf\":"); ds4_json_escape(b, tr_rel(g));
    ds4_buf_puts(b, ",\"zchain\":"); ds4_json_escape(b, (!z[0] || !strcmp(z, "none")) ? "" : tr_rel(z));
    ds4_buf_puts(b, ",\"posttrain\":"); ds4_json_escape(b, pt[0] ? tr_rel(pt) : "");
    ds4_buf_puts(b, ",\"posttrain_cal\":"); ds4_json_escape(b, cal[0] ? tr_rel(cal) : ""); ds4_buf_putc(b, '}');
}
/* 正在用的 ①②③④: 本进程就是服务(钩子在)就问引擎 —— 热切过之后命令行上的 --zchain 已经不是真相; 否则扫 ds4-server 的命令行 */
static void current_quad(char *g, size_t gn, char *z, size_t zn, char *pt, size_t pn, char *cal, size_t cn, int *pending, char *err, size_t en) {
    *pending = 0; err[0] = 0;
    if (!tr_live.status) { tr_server_model(g, gn, z, zn, pt, pn, cal, cn); return; }
    if (tr_live.gguf[0] == '/') snprintf(g, gn, "%s", tr_live.gguf);
    else snprintf(g, gn, "%s/%s", tr_root, tr_live.gguf);
    tr_live.status(z, zn, pt, pn, cal, cn, pending, err, en);
}

/* with_hub = 0(?hub=0): 聊天页每 2.5 s 拉一次只为看侧车与切换状态, 不跑 hf_install.sh probe(每次起一个 bash)、不读日志尾 */
static int api_list(ds4_buf *b, bool with_hub) {
    char g[TR_PATH * 2 + 8], z[TR_PATH * 2 + 8], pt[TR_PATH * 2 + 8], cal[TR_PATH * 2 + 8], gg[TR_PATH + 16], serr[256], lg[TR_PATH * 2 + 8], bases[2][256];
    int pending = 0;
    tr_procs p; tr_proc_scan(&p);
    const long mt = tr_mem_total_mb();
    long dfree = -1, dtot = -1, vram = 0; bool unif = false; char gname[128] = "";
    snprintf(gg, sizeof gg, "%s/gguf", tr_root);
    tr_disk_info(gg, &dfree, &dtot);
    tr_gpu_info(mt, gname, sizeof gname, &vram, &unif);
    ds4_buf_printf(b, "{\"mem_total_mb\":%ld,\"mem_avail_mb\":%ld,\"disk_free_mb\":%ld,\"disk_total_mb\":%ld,\"gpu_vram_mb\":%ld,\"gpu_unified\":%s,\"gpu_name\":",
                   mt, tr_mem_avail_mb(), dfree, dtot, vram, unif ? "true" : "false");
    ds4_json_escape(b, gname);
    ds4_buf_puts(b, ",\"model_dir\":"); ds4_json_escape(b, gg);
    ds4_buf_printf(b, ",\"downloading\":%s,\"live\":%s", p.dl ? "true" : "false", tr_live.request ? "true" : "false");
    current_quad(g, sizeof g, z, sizeof z, pt, sizeof pt, cal, sizeof cal, &pending, serr, sizeof serr); emit_quad(b, "loaded", g, z, pt, cal);
    snprintf(lg, sizeof lg, "%s", g);
    ds4_buf_printf(b, ",\"switch\":{\"pending\":%s,\"error\":", pending ? "true" : "false"); ds4_json_escape(b, serr); ds4_buf_putc(b, '}');
    /* 装着的模型的侧车指纹: 聊天页按它把 ③/④ 配到对的 ②(base.fnv = 训练时挂的 ② 的指纹) */
    ds4_buf_printf(b, ",\"fnv\":{\"\":\"%016llx 0\"", (unsigned long long)DS4_GR_FNV_SEED);   /* 键 "" = 不挂侧车(对着裸 ① 训的配它) */
    if (g[0]) {
        char *sc[MAX_SIDECARS], fv[40]; const int ns = list_sidecars(g, sc, MAX_SIDECARS);
        for (int i = 0; i < ns; i++) { sidecar_fnv(sc[i], fv, sizeof fv); ds4_buf_putc(b, ','); ds4_json_escape(b, tr_rel(sc[i])); ds4_buf_putc(b, ':'); ds4_json_escape(b, fv); free(sc[i]); }
    }
    ds4_buf_putc(b, '}');
    tr_emit_posttrains(b);
    tr_pick_read_all(g, sizeof g, z, sizeof z, pt, sizeof pt, cal, sizeof cal); emit_quad(b, "pick", g, z, pt, cal);
    ds4_buf_puts(b, ",\"local\":[");
    current_bases(bases); mscan s = { .bases = { bases[0], bases[1] }, .keep = { lg, g } };
    snprintf(gg, sizeof gg, "%s/gguf", tr_root); scan_models(&s, gg, 3);
    for (int i = 0; i < s.n; i++) emit_model(b, i, s.v[i].abs, &s.v[i].st);
    free(s.v);
    ds4_buf_putc(b, ']');
    if (!with_hub) { ds4_buf_putc(b, '}'); return 200; }
    ds4_buf ds4_hub = {0};
    emit_hub_one(&ds4_hub, "deepseek-v41", "hf_install.sh", "hf_install.ps1", "gguf/hub", "hub_ds4_", p.dl_ds4);
    ds4_buf_puts(b, ",\"hub\":"); if (ds4_hub.len) ds4_buf_append(b, ds4_hub.ptr, ds4_hub.len);
    ds4_buf_puts(b, ",\"hubs\":[");
    if (ds4_hub.len) ds4_buf_append(b, ds4_hub.ptr, ds4_hub.len);
    ds4_buf_free(&ds4_hub);
    ds4_buf_putc(b, ',');
    emit_hub_one(b, "qwen4-35b", "qwen4_install.sh", "qwen4_install.ps1", "gguf/hub-qwen4", "hub_qwen4_", p.dl_qwen4);
    ds4_buf_putc(b, ']');
    static const char *const hubp[] = { "hub_ds4_", "hub_qwen4_", "hub_", NULL }, *const loadp[] = { "cycle_", "serve_", NULL };
    ds4_buf_puts(b, ",\"hub_log\":"); log_tail(b, hubp);
    ds4_buf_puts(b, ",\"load_log\":"); log_tail(b, loadp);
    ds4_buf_putc(b, '}');
    return 200;
}

static int reply(ds4_buf *out, bool ok, bool deferred, const char *err, int code_fail) {
    ds4_buf_printf(out, "{\"ok\":%s,\"deferred\":%s,\"error\":", ok ? "true" : "false", deferred ? "true" : "false");
    ds4_json_escape(out, err ? err : ""); ds4_buf_putc(out, '}');
    return ok ? 200 : code_fail;
}

static int api_download(const tr_req *rq, ds4_buf *out) {
    char mdl[64], ep[256], eg[TR_PATH], nx[16], hub[TR_PATH + 32], egabs[TR_PATH * 2 + 8];
    tr_body_get(rq, "model", mdl, sizeof mdl);
    tr_body_get(rq, "endpoint", ep, sizeof ep); tr_body_get(rq, "engram_dir", eg, sizeof eg); tr_body_get(rq, "no_xet", nx, sizeof nx);
    const bool q4 = !strcmp(mdl, "qwen4-35b");
    snprintf(hub, sizeof hub, "%s/gguf/%s", tr_root, q4 ? "hub-qwen4" : "hub");
    if (ep[0] && (strncmp(ep, "https://", 8) || !tr_clean(ep, ":/._-"))) return reply(out, false, false, "镜像地址要是 https://… 且只含字母数字与 : / . _ -", 400);
    if (eg[0] && (!tr_clean(eg, "._/-") || strstr(eg, ".."))) return reply(out, false, false, "n-gram 目录只许字母数字与 . _ / -", 400);
    if (eg[0] == '/') snprintf(egabs, sizeof egabs, "%s", eg);
    else if (eg[0]) snprintf(egabs, sizeof egabs, "%s/%s", tr_root, eg);   /* 相对路径按仓库根算(脚本在仓库根跑, 但给它绝对的最稳) */
    const char *args[10]; int na = 0;
    args[na++] = "--dir"; args[na++] = hub;
    if (ep[0]) { args[na++] = "--endpoint"; args[na++] = ep; }
    if (!q4 && eg[0]) { args[na++] = "--engram-dir"; args[na++] = egabs; }
    if (!strcmp(nx, "true") || !strcmp(nx, "1")) args[na++] = "--no-xet";
    args[na] = NULL;
    char err[256] = "";
    const bool ok = tr_spawn_download_for(q4 ? "qwen4-35b" : "deepseek-v41", args, err, sizeof err);
    return reply(out, ok, false, err, 409);
}

/* 加载(只在主进程): 校验 → 写 serve_pick.txt → 按当前状态决定怎么生效 */
static int api_load(const tr_req *rq, ds4_buf *out, int serving, int port) {
    char g[TR_PATH], z[TR_PATH], ga[TR_PATH * 2 + 8], za[TR_PATH * 2 + 8] = "none", err[256] = "";   /* 根 + 相对路径, 两段都可能满 TR_PATH */
    if (serving) return reply(out, false, false, "这是模型子进程; 换模型要从主进程 ds4-train 的页面操作", 409);
    tr_body_get(rq, "gguf", g, sizeof g); tr_body_get(rq, "sidecar", z, sizeof z);
    struct stat st;
    snprintf(ga, sizeof ga, "%s/%s", tr_root, g);
    if (!tr_clean(g, "._/-") || strstr(g, "..") || strncmp(g, "gguf/", 5) || !ends_with(g, ".gguf") || stat(ga, &st) || !S_ISREG(st.st_mode))
        return reply(out, false, false, "模型路径不合法或不存在", 400);
    if (!z[0] || !strcmp(z, "auto")) {
        char *sc[MAX_SIDECARS];
        const int ns = list_sidecars(ga, sc, MAX_SIDECARS);
        int pick = -1;
        for (int i = 0; i < ns; i++) if (pick < 0 && strstr(sc[i], "restore")) pick = i;
        if (pick < 0 && ns > 0) pick = 0;
        if (pick >= 0) {
            snprintf(za, sizeof za, "%s", sc[pick]);
            snprintf(z, sizeof z, "%s", tr_rel(za));
        }
        for (int i = 0; i < ns; i++) free(sc[i]);
    } else if (strcmp(z, "none") != 0) {
        const char *gs = strrchr(g, '/'), *zs = strrchr(z, '/');
        snprintf(za, sizeof za, "%s/%s", tr_root, z);
        const bool same_dir = zs && gs && zs - z == gs - g && !strncmp(z, g, (size_t)(gs - g));
        const bool prefix = same_dir && !strncmp(zs + 1, gs + 1, strlen(gs + 1) - 5) && zs[1 + strlen(gs + 1) - 5] == '-';
        if (!tr_clean(z, "._/-") || strstr(z, "..") || !prefix || !is_sidecar_dir(za))
            return reply(out, false, false, "插件目录与该模型不匹配", 400);
    }
    const tr_model_phase mp = tr_model_state();
    if (mp == TR_MODEL_STARTING || mp == TR_MODEL_STOPPING) return reply(out, false, false, "正在启动模型, 请稍候", 409);
    char lg[TR_PATH * 2 + 8], lz[TR_PATH * 2 + 8], lp[TR_PATH * 2 + 8], lc[TR_PATH * 2 + 8], serr[256]; int pending = 0;
    const bool live = tr_model_live();
    current_quad(lg, sizeof lg, lz, sizeof lz, lp, sizeof lp, lc, sizeof lc, &pending, serr, sizeof serr);
    if (live && !strcmp(tr_rel(lg), g) && !strcmp(lz[0] ? tr_rel(lz) : "none", strcmp(za, "none") ? z : "none"))
        return reply(out, false, false, "该模型已经在运行", 409);
    /* ③④ 只在 ①② 没变时留着: 它们是对着那份 ② 训的; 未指定时自动挂载随 1214 包附带的增强组件 */
    char pg[TR_PATH * 2 + 8], pz[TR_PATH * 2 + 8], ppt[TR_PATH * 2 + 8], pcal[TR_PATH * 2 + 8], have[40];
    char def_pt[TR_PATH * 2 + 8] = "", def_cal[TR_PATH * 2 + 8] = "";
    tr_pick_read_all(pg, sizeof pg, pz, sizeof pz, ppt, sizeof ppt, pcal, sizeof pcal);
    const bool keep_pt = !strcmp(pg, ga) && !strcmp(pz, za);
    if (!keep_pt) {
        if (strcmp(za, "none")) sidecar_fnv(za, have, sizeof have);
        else snprintf(have, sizeof have, "%016llx 0", (unsigned long long)DS4_GR_FNV_SEED);
        tr_best_bundled_pt(ga, "posttrain-restore", have, def_pt, sizeof def_pt);
        if (!tr_best_bundled_pt(ga, "posttrain-cal", have, def_cal, sizeof def_cal))
            tr_best_cal_for(have, def_cal, sizeof def_cal);
    }
    const char *pt_use = keep_pt ? ppt : (def_pt[0] ? def_pt : NULL);
    const char *cal_use = keep_pt ? pcal : (def_cal[0] ? def_cal : NULL);
    if (!tr_pick_write(ga, za, pt_use, cal_use, err, sizeof err)) return reply(out, false, false, err, 500);
    tr_job_info j; tr_job_status(&j);
    if (j.active) return reply(out, true, true, "", 200);   /* 训练中: 只记下, 训完按它装回来 */
    /* 模型子进程在: 先停它再起新的(只能装一份); 不在: 直接起 */
    const bool ok = tr_model_start(TR_MODEL_PORT(port), live, err, sizeof err);
    return reply(out, ok, false, err, 409);
}

/* 聊天页热切 ②③④: 校验(侧车是装着的模型的、③/④ 的 base.fnv 对得上这份 ②)→ 交给服务排一个切换任务。
 * 真正换在服务端两条请求之间做, 换成了才写 serve_pick.txt(server_plugins.c), 页面轮询 list 的 switch 看结果。 */
static int api_plugins(const tr_req *rq, ds4_buf *out, int serving) {
    if (!serving || !tr_live.request) return reply(out, false, false, "没有装着的模型(只换侧车要服务在跑; 没在跑就去模型页加载)", 409);
    char z[TR_PATH], pt[TR_PATH], cal[TR_PATH], za[TR_PATH * 2 + 8] = "", pa[TR_PATH * 2 + 8] = "", ca[TR_PATH * 2 + 8] = "", err[256] = "";
    tr_body_get(rq, "zchain", z, sizeof z); tr_body_get(rq, "posttrain", pt, sizeof pt);
    const bool has_cal = tr_body_get(rq, "posttrain_cal", cal, sizeof cal);
    if (has_cal && !strcmp(cal, "null")) cal[0] = 0;
    if (!strcmp(pt, "null")) pt[0] = 0;
    char g[TR_PATH * 2 + 8], cz[TR_PATH * 2 + 8], cp[TR_PATH * 2 + 8], ccal[TR_PATH * 2 + 8]; int pending = 0;
    current_quad(g, sizeof g, cz, sizeof cz, cp, sizeof cp, ccal, sizeof ccal, &pending, err, sizeof err);
    if (pending) return reply(out, false, false, "上一次切换还在排队(等当前回答结束)", 409);
    if (z[0] && strcmp(z, "none")) {
        if (!tr_clean(z, "._/-") || strstr(z, "..")) return reply(out, false, false, "侧车路径不合法", 400);
        snprintf(za, sizeof za, "%s/%s", tr_root, z);
        char *sc[MAX_SIDECARS]; const int ns = list_sidecars(g, sc, MAX_SIDECARS); bool mine = false;
        for (int i = 0; i < ns; i++) { mine |= !strcmp(sc[i], za); free(sc[i]); }
        if (!mine) return reply(out, false, false, "这个侧车不是当前模型的(要与 GGUF 同目录、同名前缀)", 400);
    }
    char have[40];
    if (za[0]) sidecar_fnv(za, have, sizeof have); else snprintf(have, sizeof have, "%016llx 0", (unsigned long long)DS4_GR_FNV_SEED);
    if (pt[0] && !tr_validate_pt_dir(pt, "后训练件", have, false, pa, sizeof pa, err, sizeof err))
        return reply(out, false, false, err, 400);
    if (has_cal) {
        if (cal[0] && !tr_validate_pt_dir(cal, "校准件", have, true, ca, sizeof ca, err, sizeof err))
            return reply(out, false, false, err, 400);
    } else if (!strcmp(cz, za) && ccal[0]) {
        snprintf(ca, sizeof ca, "%s", ccal);
    }
    if (!strcmp(cz, za) && !strcmp(cp, pa) && !strcmp(ccal, ca)) return reply(out, false, false, "已经是这一套", 409);
    if (tr_live.request(za, pa, ca, err, sizeof err) != 0) return reply(out, false, false, err, 409);
    return reply(out, true, false, "", 200);
}

static int api_stop(ds4_buf *out, int serving) {
    if (serving) return reply(out, false, false, "这是模型子进程; 停止模型要从主进程 ds4-train 的页面操作", 409);
    const tr_model_phase mp = tr_model_state();
    if (mp == TR_MODEL_STARTING || mp == TR_MODEL_STOPPING) return reply(out, false, false, "模型正在启动或停止中, 请稍候", 409);
    tr_job_info j; tr_job_status(&j);
    if (j.active) return reply(out, false, false, "正在训练, 请先停止训练", 409);
    tr_model_stop_sync(stderr);
    return reply(out, true, false, "", 200);
}

/* 删本机模型(只在主进程): 只删 GGUF 本体(force 时先停运行并清 serve_pick.txt; clean_hub 时同步清理 hub 权重目录)。
 * 正在训练或加载中 / 下载包下载中, 一律拒 */
static int api_delete(const tr_req *rq, ds4_buf *out, int serving) {
    char g[TR_PATH], fstr[16] = "", chstr[16] = "", ga[TR_PATH * 2 + 8], err[256] = "";
    if (serving) return reply(out, false, false, "这是模型子进程; 删模型要从主进程 ds4-train 的页面操作", 409);
    tr_body_get(rq, "gguf", g, sizeof g);
    tr_body_get(rq, "force", fstr, sizeof fstr);
    tr_body_get(rq, "clean_hub", chstr, sizeof chstr);
    const bool force = !strcmp(fstr, "true") || !strcmp(fstr, "1");
    const bool clean_hub = !strcmp(chstr, "true") || !strcmp(chstr, "1");
    snprintf(ga, sizeof ga, "%s/%s", tr_root, g);
    struct stat st;   /* lstat: 软链(ds4flash.gguf 这类别名)不删, 只认真文件 */
    if (!tr_clean(g, "._/-") || strstr(g, "..") || strncmp(g, "gguf/", 5) || !ends_with(g, ".gguf") || lstat(ga, &st) || !S_ISREG(st.st_mode))
        return reply(out, false, false, "模型路径不合法或不存在", 400);
    const tr_model_phase mp = tr_model_state();
    tr_job_info j; tr_job_status(&j);
    if (j.active) return reply(out, false, false, "正在训练, 训完再删", 409);
    if (mp == TR_MODEL_STARTING || mp == TR_MODEL_STOPPING) return reply(out, false, false, "正在加载模型, 等它装完再删", 409);
    char lg[TR_PATH * 2 + 8], lz[TR_PATH * 2 + 8], lp[TR_PATH * 2 + 8], lc[TR_PATH * 2 + 8], serr[256]; int pending = 0;
    current_quad(lg, sizeof lg, lz, sizeof lz, lp, sizeof lp, lc, sizeof lc, &pending, serr, sizeof serr);
    if (tr_model_live() && lg[0] && !strcmp(tr_rel(lg), g)) {
        if (!force) return reply(out, false, false, "这个模型正在用, 先换成别的再删", 409);
        tr_model_stop_sync(stderr);
    }
    tr_pick_read_all(lg, sizeof lg, lz, sizeof lz, lp, sizeof lp, lc, sizeof lc);
    const bool is_picked = lg[0] && !strcmp(tr_rel(lg), g);
    if (is_picked && !force) return reply(out, false, false, "这是下次要装的模型(serve_pick.txt), 先换成别的再删", 409);
    tr_procs p; tr_proc_scan(&p);
    if ((p.dl_ds4 && !strncmp(g, "gguf/hub/", 9)) || (p.dl_qwen4 && !strncmp(g, "gguf/hub-qwen4/", 15)))
        return reply(out, false, false, "下载包正在下载, 先取消或等它下完", 409);
    if (unlink(ga)) { snprintf(err, sizeof err, "删不掉 %s: %s", g, strerror(errno)); return reply(out, false, false, err, 500); }
    if (is_picked) { char pk[TR_PATH + 32]; snprintf(pk, sizeof pk, "%s/gguf/serve_pick.txt", tr_root); unlink(pk); }
    if (clean_hub) tr_clean_hub_bundle(ga);
    tr_logf(stderr, "ds4-train: 删了模型 %s (%lld 字节)", g, (long long)st.st_size);
    return reply(out, true, false, "", 200);
}

int tr_models_api(const tr_req *rq, ds4_buf *out, int serving, int port) {
    if (strncmp(rq->path, "/api/models/", 12)) return -1;
    const char *op = rq->path + 12;
    const bool post = !strcmp(rq->method, "POST");
    char err[256] = "", hub[TR_PATH + 32], mdl[64] = "";
    if (!strcmp(op, "list")) { char h[8]; tr_query_get(rq->query, "hub", h, sizeof h); return api_list(out, strcmp(h, "0") != 0); }
    if (!post) { ds4_buf_puts(out, "{\"error\":\"要 POST\"}"); return 405; }
    if (!strcmp(op, "download")) return api_download(rq, out);
    if (!strcmp(op, "cancel")) {
        tr_body_get(rq, "model", mdl, sizeof mdl);
        snprintf(hub, sizeof hub, "%s/gguf/%s", tr_root, !strcmp(mdl, "qwen4-35b") ? "hub-qwen4" : "hub");
        const bool ok = tr_cancel_download(hub, err, sizeof err);
        return reply(out, ok, false, err, 409);
    }
    if (!strcmp(op, "load")) return api_load(rq, out, serving, port);
    if (!strcmp(op, "stop")) return api_stop(out, serving);
    if (!strcmp(op, "plugins")) return api_plugins(rq, out, serving);
    if (!strcmp(op, "delete")) return api_delete(rq, out, serving);
    ds4_buf_puts(out, "{\"error\":\"没有这个路径\"}");
    return 404;
}
