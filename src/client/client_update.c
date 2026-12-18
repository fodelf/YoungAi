/* client_update.c — 自升级核心逻辑: 版本/架构判定、SemVer 2.0 比较、GitHub Release 解析、
 * SHA-256 校验、安全检查与浮层更新提示脚本生成。 */
#ifdef _WIN32
#include <windows.h>
#else
#include <unistd.h>
#endif
#include "client_update.h"
#include "../common/ds4_sha256.h"
#include <ctype.h>
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static unsigned long cur_pid(void) {
#ifdef _WIN32
    return (unsigned long)GetCurrentProcessId();
#else
    return (unsigned long)getpid();
#endif
}

static FILE *fopen_u8(const char *path, const char *mode) {
#ifdef _WIN32
    wchar_t wp[DS4_CLIENT_PATH + 48], wm[16];
    if (MultiByteToWideChar(CP_UTF8, 0, path, -1, wp, (int)(sizeof wp / sizeof wp[0])) <= 0 ||
        MultiByteToWideChar(CP_UTF8, 0, mode, -1, wm, (int)(sizeof wm / sizeof wm[0])) <= 0) return NULL;
    return _wfopen(wp, wm);
#else
    return fopen(path, mode);
#endif
}

static void remove_u8(const char *path) {
    if (!path || !*path) return;
#ifdef _WIN32
    wchar_t wp[DS4_CLIENT_PATH + 48];
    if (MultiByteToWideChar(CP_UTF8, 0, path, -1, wp, (int)(sizeof wp / sizeof wp[0])) > 0) _wremove(wp);
#else
    remove(path);
#endif
}

const char *ds4_client_version(void) { return DS4_CLIENT_VERSION; }
const char *ds4_client_arch(void) {
#if defined(__aarch64__) || defined(_M_ARM64)
    return "arm64";
#elif defined(__x86_64__) || defined(_M_X64) || defined(__amd64__)
    return "amd64";
#else
    return "unknown";
#endif
}
const char *ds4_client_asset_name(void) {
#ifdef _WIN32
    return "young-windows-amd64.exe";
#elif defined(__APPLE__)
#if defined(__aarch64__) || defined(_M_ARM64)
    return "young-darwin-arm64";
#else
    return "young-darwin-amd64";
#endif
#else
#if defined(__aarch64__) || defined(_M_ARM64)
    return "young-linux-arm64";
#else
    return "young-linux-amd64";
#endif
#endif
}

static bool str_ends_with(const char *s, const char *suf) {
    size_t a = s ? strlen(s) : 0, b = suf ? strlen(suf) : 0;
    return s && suf && a >= b && strcmp(s + a - b, suf) == 0;
}

static const char *native_installer_suffix(void) {
#ifdef _WIN32
    return "-windows-x64-setup.exe";
#elif defined(__APPLE__)
#if defined(__aarch64__) || defined(_M_ARM64)
    return "-macos-arm64.dmg";
#else
    return "-macos-x64.dmg";
#endif
#else
#if defined(__aarch64__) || defined(_M_ARM64)
    return "-linux-arm64.deb";
#else
    return "-linux-amd64.deb";
#endif
#endif
}

bool ds4_update_is_installer(const char *name) {
    return str_ends_with(name, ".dmg") || str_ends_with(name, ".deb") || str_ends_with(name, "-setup.exe");
}

static bool asset_matches(const char *name, const char *target) {
    if (!name || !target) return false;
    if (strcmp(name, target) == 0) return true;
    if (strcmp(target, ds4_client_asset_name()) != 0) return false;
    return (strncmp(name, "YoungAi-", 8) == 0 || strncmp(name, "Young-", 6) == 0 || strncmp(name, "young-", 6) == 0) &&
           str_ends_with(name, native_installer_suffix());
}

bool ds4_update_repo_ok(const char *repo) {
    if (!repo || !*repo || strstr(repo, "..")) return false;
    const char *sl = strchr(repo, '/');
    if (!sl || sl == repo || strchr(sl + 1, '/')) return false;
    size_t n1 = (size_t)(sl - repo), n2 = strlen(sl + 1);
    if (n1 < 1 || n1 > 60 || n2 < 1 || n2 > 60) return false;
    for (const char *p = repo; *p; p++) {
        if (*p == '/') continue;
        unsigned char c = (unsigned char)*p;
        if (!isalnum(c) && c != '.' && c != '_' && c != '-') return false;
    }
    return true;
}

static bool is_loopback_http(const char *url) {
    if (ds4_client_strncasecmp(url, "http://127.0.0.1", 16) == 0 && (url[16] == ':' || url[16] == '/')) return true;
    if (ds4_client_strncasecmp(url, "http://localhost", 16) == 0 && (url[16] == ':' || url[16] == '/')) return true;
    return false;
}

bool ds4_update_url_allowed(const char *url, bool allow_loopback_http) {
    if (!url || !*url) return false;
    for (const unsigned char *p = (const unsigned char *)url; *p; p++) {
        if (*p < 0x20 || *p == 0x7f || isspace(*p)) return false;
    }
    if (ds4_client_strncasecmp(url, "https://", 8) == 0) return url[8] != '\0' && url[8] != '/';
    return allow_loopback_http && is_loopback_http(url);
}

typedef struct {
    uint64_t num[3];
    char pre[64];
} sv_t;

static bool parse_u64_part(const char **pp, uint64_t *out) {
    const char *p = *pp;
    if (!isdigit((unsigned char)*p)) return false;
    uint64_t v = 0;
    while (isdigit((unsigned char)*p)) {
        uint64_t d = (uint64_t)(*p - '0');
        if (v > (UINT64_MAX - d) / 10) return false;
        v = v * 10 + d;
        p++;
    }
    *out = v;
    *pp = p;
    return true;
}

static bool parse_semver(const char *s, sv_t *out) {
    memset(out, 0, sizeof *out);
    if (!s || !*s) return false;
    const char *p = (*s == 'v' || *s == 'V') ? s + 1 : s;
    if (!parse_u64_part(&p, &out->num[0]) || *p != '.') return false;
    p++;
    if (!parse_u64_part(&p, &out->num[1])) return false;
    if (*p == '.') {
        p++;
        if (!parse_u64_part(&p, &out->num[2])) return false;
    }
    if (*p == '-') {
        p++;
        const char *end = strchr(p, '+');
        size_t len = end ? (size_t)(end - p) : strlen(p);
        if (len == 0 || len >= sizeof out->pre) return false;
        bool seg_empty = true;
        for (size_t i = 0; i < len; i++) {
            unsigned char c = (unsigned char)p[i];
            if (c == '.') { if (seg_empty) return false; seg_empty = true; }
            else if (isalnum(c) || c == '-') seg_empty = false;
            else return false;
        }
        if (seg_empty) return false;
        memcpy(out->pre, p, len);
        p += len;
    }
    if (*p == '+') return p[1] != '\0';
    return *p == '\0';
}

static bool seg_is_num(const char *s, size_t n) {
    for (size_t i = 0; i < n; i++) if (!isdigit((unsigned char)s[i])) return false;
    return n > 0;
}

static int cmp_pre_seg(const char *a, size_t la, const char *b, size_t lb) {
    bool na = seg_is_num(a, la), nb = seg_is_num(b, lb);
    if (na != nb) return na ? -1 : 1;
    if (na) {
        while (la > 1 && *a == '0') { a++; la--; }
        while (lb > 1 && *b == '0') { b++; lb--; }
        if (la != lb) return la < lb ? -1 : 1;
        int d = memcmp(a, b, la);
        return d < 0 ? -1 : (d > 0 ? 1 : 0);
    }
    size_t ml = la < lb ? la : lb;
    int d = memcmp(a, b, ml);
    if (d != 0) return d < 0 ? -1 : 1;
    return la == lb ? 0 : (la < lb ? -1 : 1);
}

int ds4_ver_cmp(const char *a, const char *b) {
    sv_t va, vb;
    bool pa = parse_semver(a, &va), pb = parse_semver(b, &vb);
    if (!pa || !pb) return (!pa && !pb) ? strcmp(a ? a : "", b ? b : "") : (pa ? 1 : -1);
    for (int i = 0; i < 3; i++) {
        if (va.num[i] != vb.num[i]) return va.num[i] < vb.num[i] ? -1 : 1;
    }
    if (!va.pre[0] && !vb.pre[0]) return 0;
    if (!va.pre[0] || !vb.pre[0]) return va.pre[0] ? -1 : 1;
    const char *pa_p = va.pre, *pb_p = vb.pre;
    while (*pa_p && *pb_p) {
        const char *da = strchr(pa_p, '.'), *db = strchr(pb_p, '.');
        size_t la = da ? (size_t)(da - pa_p) : strlen(pa_p);
        size_t lb = db ? (size_t)(db - pb_p) : strlen(pb_p);
        int c = cmp_pre_seg(pa_p, la, pb_p, lb);
        if (c != 0) return c;
        pa_p += la + (da ? 1 : 0);
        pb_p += lb + (db ? 1 : 0);
    }
    if (*pa_p == *pb_p) return 0;
    return *pa_p ? 1 : -1;
}

bool ds4_ver_is_newer(const char *cur, const char *cand) {
    sv_t vc, vn;
    return parse_semver(cur, &vc) && parse_semver(cand, &vn) && ds4_ver_cmp(cur, cand) < 0;
}

static bool json_opt_str(const char **p, char *out, size_t n) {
    json_ws(p);
    if (**p != '"') return json_skip_value(p);
    char *s = NULL;
    if (!json_string(p, &s)) return false;
    snprintf(out, n, "%s", s);
    free(s);
    return true;
}

static bool parse_asset_obj(const char **p, const char *target_name, ds4_update_info *out) {
    json_ws(p);
    if (**p != '{') return false;
    (*p)++;
    char name[96] = "", url[512] = "";
    uint64_t sz = 0;
    for (;;) {
        json_ws(p);
        if (**p == '}') { (*p)++; break; }
        if (**p == ',') { (*p)++; continue; }
        char *k = NULL;
        if (!json_string(p, &k)) return false;
        json_ws(p);
        if (**p != ':') { free(k); return false; }
        (*p)++;
        json_ws(p);
        bool ok = true;
        if (!strcmp(k, "name")) ok = json_opt_str(p, name, sizeof name);
        else if (!strcmp(k, "browser_download_url")) ok = json_opt_str(p, url, sizeof url);
        else if (!strcmp(k, "size") && **p != 'n') {
            double dv = 0; ok = json_number(p, &dv); if (ok && dv > 0) sz = (uint64_t)dv;
        } else ok = json_skip_value(p);
        free(k);
        if (!ok) return false;
    }
    if (name[0] && url[0]) {
        if (asset_matches(name, target_name)) {
            snprintf(out->asset_name, sizeof out->asset_name, "%s", name);
            snprintf(out->asset_url, sizeof out->asset_url, "%s", url);
            out->asset_size = sz;
        } else if (!strcmp(name, "YoungAi-sha256sums.txt")) {
            snprintf(out->sha256_url, sizeof out->sha256_url, "%s", url);
        }
    }
    return true;
}

static bool parse_one_release(const char **p, const char *asset_name,
                              ds4_update_info *out, bool *is_draft) {
    memset(out, 0, sizeof *out);
    *is_draft = false;
    json_ws(p);
    if (**p != '{') return false;
    (*p)++;
    for (;;) {
        json_ws(p);
        if (**p == '}') { (*p)++; break; }
        if (**p == ',') { (*p)++; continue; }
        char *k = NULL;
        if (!json_string(p, &k)) return false;
        json_ws(p);
        if (**p != ':') { free(k); return false; }
        (*p)++;
        json_ws(p);
        bool ok = true;
        if (!strcmp(k, "tag_name")) ok = json_opt_str(p, out->tag, sizeof out->tag);
        else if (!strcmp(k, "html_url")) ok = json_opt_str(p, out->html_url, sizeof out->html_url);
        else if (!strcmp(k, "body")) ok = json_opt_str(p, out->notes, sizeof out->notes);
        else if (!strcmp(k, "draft") && (**p == 't' || **p == 'f')) ok = json_bool(p, is_draft);
        else if (!strcmp(k, "prerelease") && (**p == 't' || **p == 'f')) ok = json_bool(p, &out->prerelease);
        else if (!strcmp(k, "assets") && **p == '[') {
            (*p)++;
            for (;;) {
                json_ws(p);
                if (**p == ']') { (*p)++; break; }
                if (**p == ',') { (*p)++; continue; }
                if (!parse_asset_obj(p, asset_name, out)) { ok = false; break; }
            }
        } else ok = json_skip_value(p);
        free(k);
        if (!ok) return false;
    }
    return out->tag[0] != '\0';
}

bool ds4_update_parse_release(const char *json, const char *asset_name,
                              bool allow_prerelease, bool allow_loopback_http,
                              ds4_update_info *out, char *err, size_t err_len) {
    memset(out, 0, sizeof *out);
    if (!json || !*json) { snprintf(err, err_len, "Release 响应为空"); return false; }
    const char *p = json;
    json_ws(&p);
    ds4_update_info cand, first_elig;
    memset(&first_elig, 0, sizeof first_elig);
    bool found = false, has_elig = false;

    if (*p == '{') {
        bool draft = false;
        if (!parse_one_release(&p, asset_name, &cand, &draft)) {
            snprintf(err, err_len, "Release JSON 解析失败");
            return false;
        }
        if (!draft && (!cand.prerelease || allow_prerelease)) {
            has_elig = true; first_elig = cand;
            if (cand.asset_url[0]) { *out = cand; found = true; }
        }
    } else if (*p == '[') {
        p++;
        while (*p) {
            json_ws(&p);
            if (*p == ']') break;
            if (*p == ',') { p++; continue; }
            bool draft = false;
            if (!parse_one_release(&p, asset_name, &cand, &draft)) {
                snprintf(err, err_len, "Release 列表 JSON 解析失败");
                return false;
            }
            if (!draft && (!cand.prerelease || allow_prerelease)) {
                if (!has_elig) { has_elig = true; first_elig = cand; }
                if (!found && cand.asset_url[0]) { *out = cand; found = true; break; }
            }
        }
    } else {
        snprintf(err, err_len, "非预期的 Release JSON 格式");
        return false;
    }

    if (!found) {
        if (has_elig) snprintf(err, err_len, "Release %s 未包含平台资产 %s", first_elig.tag, asset_name ? asset_name : "");
        else snprintf(err, err_len, "未找到可用的 GitHub Release");
        return false;
    }
    if (!ds4_update_url_allowed(out->asset_url, allow_loopback_http) ||
        (out->sha256_url[0] && !ds4_update_url_allowed(out->sha256_url, allow_loopback_http))) {
        snprintf(err, err_len, "下载地址协议不安全或无效");
        return false;
    }
    return true;
}

bool ds4_update_find_sha256(const char *manifest, const char *filename, char hex_out[65]) {
    if (!manifest || !filename || !*filename) return false;
    const char *p = manifest;
    while (*p) {
        const char *eol = strchr(p, '\n');
        size_t len = eol ? (size_t)(eol - p) : strlen(p);
        const char *line = p;
        p = eol ? eol + 1 : p + len;
        while (len > 0 && (*line == ' ' || *line == '\t')) { line++; len--; }
        while (len > 0 && (line[len - 1] == '\r' || line[len - 1] == ' ' || line[len - 1] == '\t')) len--;
        if (len == 0 || line[0] == '#' || len < 66) continue;
        bool hex_ok = true;
        for (int i = 0; i < 64; i++) if (!isxdigit((unsigned char)line[i])) { hex_ok = false; break; }
        if (!hex_ok || (line[64] != ' ' && line[64] != '\t')) continue;
        size_t pos = 64;
        while (pos < len && (line[pos] == ' ' || line[pos] == '\t')) pos++;
        if (pos < len && line[pos] == '*') pos++;
        if (pos + 2 <= len && line[pos] == '.' && line[pos + 1] == '/') pos += 2;
        size_t fl = strlen(filename);
        if (len - pos == fl && memcmp(line + pos, filename, fl) == 0) {
            for (int i = 0; i < 64; i++) hex_out[i] = (char)tolower((unsigned char)line[i]);
            hex_out[64] = '\0';
            return true;
        }
    }
    return false;
}

bool ds4_update_sha256_file(const char *path, char hex_out[65]) {
    FILE *f = fopen_u8(path, "rb");
    if (!f) return false;
    ds4_sha256_ctx ctx;
    ds4_sha256_init(&ctx);
    uint8_t buf[16384];
    size_t n;
    while ((n = fread(buf, 1, sizeof buf, f)) > 0) ds4_sha256_update(&ctx, buf, n);
    bool rerr = ferror(f) != 0;
    fclose(f);
    if (rerr) return false;
    uint8_t dig[32];
    ds4_sha256_final(&ctx, dig);
    static const char hx[] = "0123456789abcdef";
    for (int i = 0; i < 32; i++) {
        hex_out[i * 2] = hx[(dig[i] >> 4) & 0xf];
        hex_out[i * 2 + 1] = hx[dig[i] & 0xf];
    }
    hex_out[64] = '\0';
    return true;
}

bool ds4_update_check(const ds4_client_opts *opts, const char *cur_ver,
                      ds4_update_info *out, char *err, size_t err_len) {
    char api[640];
    bool allow_lo = false;
    if (opts && opts->update_url[0]) {
        allow_lo = is_loopback_http(opts->update_url);
        if (!ds4_update_url_allowed(opts->update_url, allow_lo)) { snprintf(err, err_len, "更新地址格式或协议无效"); return false; }
        snprintf(api, sizeof api, "%s", opts->update_url);
    } else {
        const char *repo = (opts && opts->update_repo[0]) ? opts->update_repo : DS4_UPDATE_DEFAULT_REPO;
        if (!ds4_update_repo_ok(repo)) { snprintf(err, err_len, "仓库名格式应为 owner/repo"); return false; }
        snprintf(api, sizeof api, (opts && opts->prerelease)
                 ? "https://api.github.com/repos/%s/releases?per_page=10"
                 : "https://api.github.com/repos/%s/releases/latest", repo);
    }
    ds4_buf body = {0};
    if (!ds4_http_get_buf(api, &body, 1024 * 1024, 20, err, err_len)) { ds4_buf_free(&body); return false; }
    bool pre = opts && opts->prerelease;
    bool ok = ds4_update_parse_release(body.ptr, ds4_client_asset_name(), pre, allow_lo, out, err, err_len);
    ds4_buf_free(&body);
    if (!ok) return false;
    const char *cv = (cur_ver && cur_ver[0]) ? cur_ver : ds4_client_version();
    snprintf(out->current_version, sizeof out->current_version, "%s", cv);
    out->has_update = ds4_ver_is_newer(out->current_version, out->tag);
    return true;
}

bool ds4_update_install(const char *target_exe, const ds4_update_info *info,
                        bool allow_loopback_http, const volatile int *cancel,
                        void (*on_step)(const char *msg, void *ud), void *ud,
                        char *err, size_t err_len) {
    if (!info || !info->asset_url[0]) { snprintf(err, err_len, "缺少新版本下载地址"); return false; }
    const char *aname = info->asset_name[0] ? info->asset_name : ds4_client_asset_name();
    const bool is_inst = ds4_update_is_installer(aname);
    if (!info->sha256_url[0]) { snprintf(err, err_len, "Release 缺少 sha256sums 校验文件，已中止升级"); return false; }
    if (!ds4_update_url_allowed(info->asset_url, allow_loopback_http) ||
        !ds4_update_url_allowed(info->sha256_url, allow_loopback_http)) {
        snprintf(err, err_len, "下载地址未通过安全校验"); return false;
    }
    char exe[DS4_CLIENT_PATH];
    if (target_exe && target_exe[0]) snprintf(exe, sizeof exe, "%s", target_exe);
    else if (!ds4_os_exe_path(exe, sizeof exe)) { snprintf(err, err_len, "无法定位当前程序路径"); return false; }
    if (on_step) on_step("正在获取校验清单…", ud);
    ds4_buf sums = {0};
    if (!ds4_http_get_buf(info->sha256_url, &sums, 64 * 1024, 20, err, err_len)) { ds4_buf_free(&sums); return false; }
    char exp[65], act[65];
    bool has_h = ds4_update_find_sha256(sums.ptr, aname, exp);
    ds4_buf_free(&sums);
    if (!has_h) { snprintf(err, err_len, "校验清单中未找到 %s 的哈希", aname); return false; }
    char staged[DS4_CLIENT_PATH + 160], dd[DS4_CLIENT_PATH] = "";
    const char *bn = strrchr(aname, '/');
    bn = bn ? bn + 1 : aname;
    if (is_inst && ds4_client_data_dir(dd, sizeof dd)) snprintf(staged, sizeof staged, "%s/update-%lu-%s", dd, cur_pid(), bn);
    else if (is_inst) snprintf(staged, sizeof staged, "/tmp/young-upd-%lu-%s", cur_pid(), bn);
    else snprintf(staged, sizeof staged, "%s.new.%lu", exe, cur_pid());
    FILE *chk = fopen_u8(staged, "wb");
    if (!chk) { snprintf(err, err_len, "无权写入目标目录(%s): %s", staged, strerror(errno)); return false; }
    fclose(chk);
    if (on_step) on_step("正在下载新版本…", ud);
    if (!ds4_http_download_file(info->asset_url, staged, cancel, 180, err, err_len)) { remove_u8(staged); return false; }
    if (cancel && *cancel) { remove_u8(staged); snprintf(err, err_len, "升级已取消"); return false; }
    if (on_step) on_step("正在校验 SHA-256…", ud);
    if (!ds4_update_sha256_file(staged, act)) { remove_u8(staged); snprintf(err, err_len, "读取下载文件计算哈希失败"); return false; }
    if (strcmp(exp, act) != 0) { remove_u8(staged); snprintf(err, err_len, "SHA-256 校验失败，已取消替换"); return false; }
    if (is_inst) {
        bool ok_i = ds4_update_apply_installer(exe, staged, aname, on_step, ud, err, err_len);
        if (!ok_i) remove_u8(staged);
        return ok_i;
    }
    if (on_step) on_step("正在替换程序文件…", ud);
    if (!ds4_update_replace_exe(exe, staged, err, err_len)) { remove_u8(staged); return false; }
    return true;
}
