/* model_hw.c — 本机磁盘空间、GPU 显存检查与模型包目录清理(从 model_catalog.c 拆出以守 500 行线)。 */
#include "model_internal.h"
#include <ctype.h>
#include <dirent.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>
#ifdef __APPLE__
#include <sys/sysctl.h>
#endif
#ifdef _WIN32
#include <windows.h>
#else
#include <sys/statvfs.h>
#endif

long tr_mem_total_mb(void) {
#ifdef _WIN32
    return ds4_win_mem_total_mb();
#elif defined(__APPLE__)
    uint64_t b = 0; size_t l = sizeof b;
    return sysctlbyname("hw.memsize", &b, &l, NULL, 0) == 0 ? (long)(b >> 20) : -1;
#else
    FILE *f = fopen("/proc/meminfo", "r");
    if (!f) return -1;
    char ln[256]; long kb = -1;
    while (fgets(ln, sizeof ln, f)) if (sscanf(ln, "MemTotal: %ld kB", &kb) == 1) break;
    fclose(f);
    return kb >= 0 ? kb / 1024 : -1;
#endif
}

void tr_disk_info(const char *dir, long *free_mb, long *total_mb) {
    if (free_mb) *free_mb = -1;
    if (total_mb) *total_mb = -1;
    const char *p = (dir && dir[0]) ? dir : tr_root;
#ifdef _WIN32
    for (int pass = 0; pass < 2; pass++) {
        const char *cur = (pass == 0) ? p : tr_root;
        wchar_t wp[1024];
        if (!cur || !cur[0]) continue;
        if (MultiByteToWideChar(CP_UTF8, 0, cur, -1, wp, 1024) > 0) {
            ULARGE_INTEGER avail, tot, fr;
            if (GetDiskFreeSpaceExW(wp, &avail, &tot, &fr)) {
                if (free_mb) *free_mb = (long)(avail.QuadPart / (1024ULL * 1024ULL));
                if (total_mb) *total_mb = (long)(tot.QuadPart / (1024ULL * 1024ULL));
                return;
            }
        }
    }
#else
    struct statvfs v;
    if (statvfs(p, &v) != 0 && tr_root[0]) {
        if (statvfs(tr_root, &v) != 0) return;
    } else if (!v.f_frsize && !v.f_bsize) {
        return;
    }
    const unsigned long long bs = v.f_frsize ? (unsigned long long)v.f_frsize : (unsigned long long)v.f_bsize;
    if (free_mb) *free_mb = (long)(((unsigned long long)v.f_bavail * bs) / (1024ULL * 1024ULL));
    if (total_mb) *total_mb = (long)(((unsigned long long)v.f_blocks * bs) / (1024ULL * 1024ULL));
#endif
}

#ifndef __APPLE__
static void trim_ws(char *s) {
    size_t n = strlen(s);
    while (n && (s[n - 1] == '\n' || s[n - 1] == '\r' || isspace((unsigned char)s[n - 1]))) s[--n] = 0;
    size_t i = 0;
    while (s[i] && isspace((unsigned char)s[i])) i++;
    if (i) memmove(s, s + i, n - i + 1);
}
#endif

void tr_gpu_info(long mem_total_mb, char *name, size_t n, long *vram_mb, bool *unified) {
    static bool inited = false;
    static char g_name[128] = "";
    static long g_vram = 0;
    static bool g_unif = false;
    if (!inited) {
        inited = true;
#ifdef __APPLE__
        size_t sz = sizeof g_name - 1;
        if (sysctlbyname("machdep.cpu.brand_string", g_name, &sz, NULL, 0) == 0) g_name[sizeof g_name - 1] = 0;
#if defined(__arm64__) || defined(__aarch64__)
        g_unif = true;
        g_vram = mem_total_mb > 0 ? mem_total_mb : 0;
#endif
#else
#ifdef _WIN32
        FILE *f = _popen("nvidia-smi --query-gpu=name,memory.total --format=csv,noheader,nounits 2>NUL", "r");
#else
        FILE *f = popen("nvidia-smi --query-gpu=name,memory.total --format=csv,noheader,nounits 2>/dev/null", "r");
#endif
        if (f) {
            char ln[256];
            int ngpu = 0;
            long vsum = 0;
            while (fgets(ln, sizeof ln, f)) {
                char *cm = strchr(ln, ',');
                if (!cm) continue;
                *cm = 0;
                trim_ws(ln);
                if (!ln[0]) continue;
                if (!g_name[0]) snprintf(g_name, sizeof g_name, "%s", ln);
                ngpu++;
                char *vp = cm + 1;
                trim_ws(vp);
                char *end = NULL;
                const long mb = strtol(vp, &end, 10);
                if (end && end != vp && mb > 0) vsum += mb;
            }
#ifdef _WIN32
            _pclose(f);
#else
            pclose(f);
#endif
            if (ngpu > 1 && strlen(g_name) + 8 < sizeof g_name) {
                char tmp[128]; snprintf(tmp, sizeof tmp, "%s x%d", g_name, ngpu);
                snprintf(g_name, sizeof g_name, "%s", tmp);
            }
            if (vsum > 0) g_vram = vsum;
            if (g_name[0] && (g_vram <= 0 || strstr(g_name, "GB10")) && mem_total_mb >= 64000) {
                g_unif = true;
                g_vram = mem_total_mb;
            }
        }
#endif
    }
    if (name && n) snprintf(name, n, "%s", g_name);
    if (vram_mb) *vram_mb = (g_unif && mem_total_mb > 0) ? mem_total_mb : g_vram;
    if (unified) *unified = g_unif;
}

static void rm_tree(const char *path) {
    struct stat st;
    if (lstat(path, &st) != 0) return;
    if (S_ISLNK(st.st_mode) || !S_ISDIR(st.st_mode)) { unlink(path); return; }
    DIR *d = opendir(path);
    struct dirent *de;
    while (d && (de = readdir(d))) {
        if (!strcmp(de->d_name, ".") || !strcmp(de->d_name, "..")) continue;
        char sub[TR_PATH * 2 + 256];
        snprintf(sub, sizeof sub, "%s/%s", path, de->d_name);
        rm_tree(sub);
    }
    if (d) closedir(d);
    rmdir(path);
}

void tr_clean_hub_bundle(const char *gguf_abs) {
    if (!gguf_abs || !tr_root[0]) return;
    char hub_ds4[TR_PATH + 32], hub_q4[TR_PATH + 32];
    snprintf(hub_ds4, sizeof hub_ds4, "%s/gguf/hub/", tr_root);
    snprintf(hub_q4, sizeof hub_q4, "%s/gguf/hub-qwen4/", tr_root);
    const bool is_ds4 = !strncmp(gguf_abs, hub_ds4, strlen(hub_ds4));
    const bool is_q4 = !strncmp(gguf_abs, hub_q4, strlen(hub_q4));
    if (!is_ds4 && !is_q4) return;

    char mdir[TR_PATH + 64];
    snprintf(mdir, sizeof mdir, "%s/gguf/%s/model", tr_root, is_q4 ? "hub-qwen4" : "hub");
    DIR *d = opendir(mdir);
    struct dirent *de;
    while (d && (de = readdir(d))) {
        const char *nm = de->d_name;
        if (!strcmp(nm, ".") || !strcmp(nm, "..")) continue;
        const size_t nl = strlen(nm);
        const bool is_wt = (nl > 5 && !strcmp(nm + nl - 5, ".gguf")) ||
                           (nl > 8 && !strcmp(nm + nl - 8, ".engram4")) ||
                           (strstr(nm, ".partdownload") != NULL) ||
                           (nl > 7 && !strcmp(nm + nl - 7, "-engine")) ||
                           !strcmp(nm, ".support_bytes");
        if (!is_wt) continue;
        char sub[TR_PATH * 2 + 256];
        snprintf(sub, sizeof sub, "%s/%s", mdir, nm);
        rm_tree(sub);
    }
    if (d) closedir(d);
    if (is_ds4) {
        char eg[TR_PATH + 64];
        snprintf(eg, sizeof eg, "%s/gguf/hub/deepseek-engram", tr_root);
        rm_tree(eg);
    }
}
