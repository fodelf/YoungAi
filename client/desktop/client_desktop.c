/* client_desktop.c — Linux 桌面快捷方式与应用菜单安装 (.desktop 生成与 GNOME DING 信任标记)。
 * 跨平台纯 C99 实现，零第三方依赖与零 getenv。 */
#if defined(__linux__) && !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 200809L
#endif

#include "client_internal.h"
#include <ctype.h>
#include <stdlib.h>
#include <string.h>

#ifdef __linux__
#include <errno.h>
#include <fcntl.h>
#include <pwd.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

static bool has_ctrl_char(const char *s) {
    if (!s) return false;
    for (const unsigned char *p = (const unsigned char *)s; *p; p++) {
        if (*p < 0x20 || *p == 0x7f) return true;
    }
    return false;
}

static bool has_dotdot_segment(const char *s) {
    const char *p = s;
    while (*p) {
        while (*p == '/') p++;
        if (!*p) break;
        const char *seg = p;
        while (*p && *p != '/') p++;
        if ((size_t)(p - seg) == 2 && seg[0] == '.' && seg[1] == '.') return true;
    }
    return false;
}

static bool append_str(char *dst, size_t cap, size_t *pos, const char *s) {
    size_t sl = strlen(s);
    if (*pos + sl >= cap) return false;
    memcpy(dst + *pos, s, sl + 1);
    *pos += sl;
    return true;
}

static bool append_ch(char *dst, size_t cap, size_t *pos, char c) {
    if (*pos + 1 >= cap) return false;
    dst[(*pos)++] = c;
    dst[*pos] = '\0';
    return true;
}

bool ds4_client_parse_xdg_desktop(const char *content, const char *home, char *out, size_t n) {
    if (!out || n == 0) return false;
    out[0] = '\0';
    if (!content || !home || !home[0] || has_ctrl_char(home)) return false;

    char home_clean[DS4_CLIENT_PATH];
    if (snprintf(home_clean, sizeof home_clean, "%s", home) >= (int)sizeof home_clean) return false;
    size_t hlen = strlen(home_clean);
    while (hlen > 1 && home_clean[hlen - 1] == '/') home_clean[--hlen] = '\0';

    bool found = false;
    char best[DS4_CLIENT_PATH] = "";
    const char *p = content;
    while (*p) {
        const char *eol = strchr(p, '\n');
        size_t llen = eol ? (size_t)(eol - p) : strlen(p);
        const char *next = eol ? eol + 1 : p + llen;

        while (llen > 0 && (*p == ' ' || *p == '\t' || *p == '\r')) { p++; llen--; }
        while (llen > 0 && (p[llen - 1] == ' ' || p[llen - 1] == '\t' || p[llen - 1] == '\r')) llen--;

        if (llen > 16 && *p != '#' && strncmp(p, "XDG_DESKTOP_DIR=", 16) == 0) {
            const char *v = p + 16;
            size_t vlen = llen - 16;
            while (vlen > 0 && (*v == ' ' || *v == '\t')) { v++; vlen--; }
            if (vlen >= 2 && v[0] == '"' && v[vlen - 1] == '"') { v++; vlen -= 2; }
            if (vlen == 0 || vlen >= DS4_CLIENT_PATH) return false;

            char val[DS4_CLIENT_PATH];
            memcpy(val, v, vlen);
            val[vlen] = '\0';
            if (has_ctrl_char(val) || has_dotdot_segment(val)) return false;

            char cand[DS4_CLIENT_PATH];
            int rc = -1;
            if (strcmp(val, "$HOME") == 0 || strcmp(val, "$HOME/") == 0) {
                rc = snprintf(cand, sizeof cand, "%s", home_clean);
            } else if (strncmp(val, "$HOME/", 6) == 0) {
                const char *sub = val + 6;
                while (*sub == '/') sub++;
                if (!*sub) rc = snprintf(cand, sizeof cand, "%s", home_clean);
                else if (strcmp(home_clean, "/") == 0) rc = snprintf(cand, sizeof cand, "/%s", sub);
                else rc = snprintf(cand, sizeof cand, "%s/%s", home_clean, sub);
            } else if (val[0] == '/') {
                rc = snprintf(cand, sizeof cand, "%s", val);
            } else {
                return false;
            }
            if (rc <= 0 || (size_t)rc >= sizeof cand) return false;
            size_t clen = strlen(cand);
            while (clen > 1 && cand[clen - 1] == '/') cand[--clen] = '\0';
            snprintf(best, sizeof best, "%s", cand);
            found = true;
        }
        p = next;
    }

    if (!found) return false;
    return snprintf(out, n, "%s", best) < (int)n;
}

static bool escape_exec_arg(const char *exe, char *out, size_t cap) {
    static const char reserved[] = " \t\n\"'\\><~|&;$*?#()`";
    bool quote = false;
    for (const char *p = exe; *p; p++) {
        if (strchr(reserved, *p)) { quote = true; break; }
    }
    size_t pos = 0;
    out[0] = '\0';
    if (quote && !append_ch(out, cap, &pos, '"')) return false;
    for (const char *p = exe; *p; p++) {
        char c = *p;
        if (c == '%') {
            if (!append_str(out, cap, &pos, "%%")) return false;
        } else if (quote && (c == '\\' || c == '"' || c == '$' || c == '`')) {
            if (!append_ch(out, cap, &pos, '\\') || !append_ch(out, cap, &pos, c)) return false;
        } else {
            if (!append_ch(out, cap, &pos, c)) return false;
        }
    }
    if (quote && !append_ch(out, cap, &pos, '"')) return false;
    return true;
}

bool ds4_client_format_desktop_entry(const char *exe, const char *root, const char *icon,
                                     char *out, size_t n) {
    if (!out || n < 128) return false;
    out[0] = '\0';
    if (!exe || !exe[0] || has_ctrl_char(exe) || has_ctrl_char(root) || has_ctrl_char(icon)) {
        return false;
    }
    char exec_esc[DS4_CLIENT_PATH * 2];
    if (!escape_exec_arg(exe, exec_esc, sizeof exec_esc)) return false;

    size_t pos = 0;
    if (!append_str(out, n, &pos,
            "[Desktop Entry]\n"
            "Version=1.0\n"
            "Type=Application\n"
            "Name=YoungAi\n"
            "GenericName=Local AI Workbench\n"
            "Comment=YoungAi 本地工作台 (DeepSeek-V4.1-Flash)\n"
            "Exec=")) return false;
    if (!append_str(out, n, &pos, exec_esc) || !append_ch(out, n, &pos, '\n')) return false;
    if (root && root[0]) {
        if (!append_str(out, n, &pos, "Path=") ||
            !append_str(out, n, &pos, root) ||
            !append_ch(out, n, &pos, '\n')) return false;
    }
    if (icon && icon[0]) {
        if (!append_str(out, n, &pos, "Icon=") ||
            !append_str(out, n, &pos, icon) ||
            !append_ch(out, n, &pos, '\n')) return false;
    }
    if (!append_str(out, n, &pos,
            "Terminal=false\n"
            "Categories=Utility;\n"
            "StartupNotify=true\n"
            "StartupWMClass=youngai\n")) return false;
    return true;
}

#ifdef __linux__

static void set_err(char *err, size_t en, const char *msg) {
    if (err && en) snprintf(err, en, "%s", msg ? msg : "");
}

static bool ensure_dir(const char *path) {
    if (mkdir(path, 0755) == 0) return true;
    if (errno == EEXIST) {
        struct stat st;
        return stat(path, &st) == 0 && S_ISDIR(st.st_mode);
    }
    return false;
}

static bool is_dir(const char *path) {
    struct stat st;
    return stat(path, &st) == 0 && S_ISDIR(st.st_mode);
}

static bool atomic_write_file(const char *path, const char *data, size_t len, unsigned mode) {
    char tmp[DS4_CLIENT_PATH + 32];
    if (snprintf(tmp, sizeof tmp, "%s.tmp.%ld", path, (long)getpid()) >= (int)sizeof tmp) return false;
    int fd = open(tmp, O_WRONLY | O_CREAT | O_TRUNC, mode);
    if (fd < 0) return false;
    size_t off = 0;
    while (off < len) {
        ssize_t w = write(fd, data + off, len - off);
        if (w < 0) {
            if (errno == EINTR) continue;
            close(fd); unlink(tmp); return false;
        }
        off += (size_t)w;
    }
    if (close(fd) != 0) { unlink(tmp); return false; }
    if (chmod(tmp, mode) != 0 || rename(tmp, path) != 0) {
        unlink(tmp);
        return false;
    }
    return true;
}

static void run_tool_quiet(const char *file, char *const argv[]) {
    pid_t pid = fork();
    if (pid < 0) return;
    if (pid == 0) {
        int nul = open("/dev/null", O_RDWR);
        if (nul >= 0) {
            dup2(nul, STDIN_FILENO);
            dup2(nul, STDOUT_FILENO);
            dup2(nul, STDERR_FILENO);
            if (nul > 2) close(nul);
        }
        execvp(file, argv);
        _exit(127);
    }
    int st = 0;
    while (waitpid(pid, &st, 0) < 0 && errno == EINTR) {}
}

static bool resolve_desktop_dir(const char *home, char *out, size_t n) {
    char ud_path[DS4_CLIENT_PATH];
    if (snprintf(ud_path, sizeof ud_path, "%s/.config/user-dirs.dirs", home) < (int)sizeof ud_path) {
        FILE *f = fopen(ud_path, "rb");
        if (f) {
            char buf[8193];
            size_t rd = fread(buf, 1, sizeof buf - 1, f);
            fclose(f);
            buf[rd] = '\0';
            if (ds4_client_parse_xdg_desktop(buf, home, out, n)) return true;
        }
    }
    return snprintf(out, n, "%s/Desktop", home) < (int)n;
}

static void resolve_root_and_icon(const ds4_client_opts *o, char *root, size_t rn,
                                  char *icon, size_t in) {
    char srv[DS4_CLIENT_PATH] = "", perr[256] = "";
    ds4_client_resolve_paths(o, root, rn, srv, sizeof srv, icon, in, perr, sizeof perr);
    if (!root[0]) ds4_os_exe_dir(root, rn);
    if (!icon[0] && root[0]) {
        char p[DS4_CLIENT_PATH];
        static const char *const icands[] = { "web/icon-512.png", "client/web/icon-512.png", "web/logo.jpg", "client/web/logo.jpg" };
        for (size_t i = 0; i < 4; i++) {
            if (snprintf(p, sizeof p, "%s/%s", root, icands[i]) < (int)sizeof p && ds4_os_file_exists(p)) {
                snprintf(icon, in, "%s", p);
                break;
            }
        }
    }
}

bool ds4_client_install_desktop(const ds4_client_opts *o, char *desktop_out, size_t dn,
                                char *app_out, size_t an, char *err, size_t en) {
    if (desktop_out && dn) desktop_out[0] = '\0';
    if (app_out && an) app_out[0] = '\0';
    set_err(err, en, "");

    const struct passwd *pw = getpwuid(getuid());
    if (!pw || !pw->pw_dir || !pw->pw_dir[0]) {
        set_err(err, en, "无法解析当前用户主目录 (getpwuid)");
        return false;
    }
    const char *home = pw->pw_dir;

    char exe[DS4_CLIENT_PATH] = "";
    if (!ds4_os_exe_path(exe, sizeof exe)) {
        set_err(err, en, "无法解析 young 可执行文件路径");
        return false;
    }

    char root[DS4_CLIENT_PATH] = "", icon[DS4_CLIENT_PATH] = "";
    resolve_root_and_icon(o, root, sizeof root, icon, sizeof icon);

    char entry[DS4_CLIENT_PATH * 4];
    if (!ds4_client_format_desktop_entry(exe, root, icon, entry, sizeof entry)) {
        set_err(err, en, "生成 .desktop 启动器内容失败");
        return false;
    }

    char d_loc[DS4_CLIENT_PATH], d_share[DS4_CLIENT_PATH], d_apps[DS4_CLIENT_PATH], app_file[DS4_CLIENT_PATH];
    if (snprintf(d_loc, sizeof d_loc, "%s/.local", home) >= (int)sizeof d_loc ||
        snprintf(d_share, sizeof d_share, "%s/share", d_loc) >= (int)sizeof d_share ||
        snprintf(d_apps, sizeof d_apps, "%s/applications", d_share) >= (int)sizeof d_apps ||
        snprintf(app_file, sizeof app_file, "%s/youngai.desktop", d_apps) >= (int)sizeof app_file ||
        !ensure_dir(d_loc) || !ensure_dir(d_share) || !ensure_dir(d_apps)) {
        set_err(err, en, "无法创建 ~/.local/share/applications 目录");
        return false;
    }

    size_t elen = strlen(entry);
    if (!atomic_write_file(app_file, entry, elen, 0644)) {
        set_err(err, en, "写入应用菜单快捷方式失败");
        return false;
    }
    char *upd_argv[] = { "update-desktop-database", d_apps, NULL };
    run_tool_quiet("update-desktop-database", upd_argv);
    if (app_out && an) snprintf(app_out, an, "%s", app_file);

    char d_desk[DS4_CLIENT_PATH], desk_file[DS4_CLIENT_PATH];
    if (resolve_desktop_dir(home, d_desk, sizeof d_desk) && is_dir(d_desk) &&
        snprintf(desk_file, sizeof desk_file, "%s/YoungAi.desktop", d_desk) < (int)sizeof desk_file) {
        if (!atomic_write_file(desk_file, entry, elen, 0755)) {
            set_err(err, en, "写入桌面快捷方式失败");
            return false;
        }
        char *gio_argv[] = { "gio", "set", "-t", "string", desk_file, "metadata::trusted", "true", NULL };
        run_tool_quiet("gio", gio_argv);
        if (desktop_out && dn) snprintf(desktop_out, dn, "%s", desk_file);
    }
    return true;
}

void ds4_client_maybe_install_desktop(const ds4_client_opts *o) {
    char exe[DS4_CLIENT_PATH] = "";
    if (ds4_os_exe_path(exe, sizeof exe) && strncmp(exe, "/opt/young/", 11) == 0 &&
        ds4_os_file_exists("/usr/share/applications/young.desktop")) return;
    const struct passwd *pw = getpwuid(getuid());
    if (!pw || !pw->pw_dir || !pw->pw_dir[0]) return;
    char app_file[DS4_CLIENT_PATH];
    if (snprintf(app_file, sizeof app_file, "%s/.local/share/applications/youngai.desktop", pw->pw_dir) >=
        (int)sizeof app_file) return;
    if (ds4_os_file_exists(app_file)) return;
    ds4_client_install_desktop(o, NULL, 0, NULL, 0, NULL, 0);
}

#else

bool ds4_client_install_desktop(const ds4_client_opts *o, char *desktop_out, size_t dn,
                                char *app_out, size_t an, char *err, size_t en) {
    (void)o;
    if (desktop_out && dn) desktop_out[0] = '\0';
    if (app_out && an) app_out[0] = '\0';
    if (err && en) snprintf(err, en, "桌面快捷方式安装仅支持 Linux 桌面环境");
    return false;
}

void ds4_client_maybe_install_desktop(const ds4_client_opts *o) {
    (void)o;
}

#endif

int ds4_client_run_install_desktop(const ds4_client_opts *o) {
    char dpath[DS4_CLIENT_PATH] = "", apath[DS4_CLIENT_PATH] = "", err[512] = "";
    if (!ds4_client_install_desktop(o, dpath, sizeof dpath, apath, sizeof apath, err, sizeof err)) {
        fprintf(stderr, "young: %s\n", err[0] ? err : "安装桌面快捷方式失败");
        return 1;
    }
    if (dpath[0]) printf("桌面图标: %s\n", dpath);
    if (apath[0]) printf("应用菜单: %s\n", apath);
    return 0;
}
