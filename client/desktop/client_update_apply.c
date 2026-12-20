/* client_update_apply.c — 跨平台安装包就地自升级：macOS .dmg 原地替换 .app、Windows NSIS 静默覆盖、Linux pkexec dpkg -i。 */
#ifdef _WIN32
#include <windows.h>
#else
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>
#endif
#include "client_update.h"
#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int g_staged_mode = 0; /* 0=none, 1=mac .app, 2=win setup */
static char g_staged_path[DS4_CLIENT_PATH + 160];
static char g_staged_target[DS4_CLIENT_PATH + 160];

bool ds4_update_find_app_bundle(const char *exe_path, char *out, size_t n) {
    if (!exe_path || !out || n < 8) return false;
    const char *hit = strstr(exe_path, ".app/Contents/MacOS");
    if (!hit) return false;
    const size_t len = (size_t)(hit - exe_path) + 4u;
    if (len <= 4u || len >= n) return false;
    memcpy(out, exe_path, len);
    out[len] = '\0';
    return true;
}

#ifndef _WIN32
static int run_wait_argv(const char *const argv[]) {
    pid_t pid = fork();
    if (pid < 0) return -1;
    if (pid == 0) {
        int nul = open("/dev/null", O_RDWR);
        if (nul >= 0) {
            dup2(nul, STDIN_FILENO);
            dup2(nul, STDOUT_FILENO);
            dup2(nul, STDERR_FILENO);
            if (nul > 2) close(nul);
        }
        execvp(argv[0], (char *const *)argv);
        _exit(127);
    }
    int st = 0;
    while (waitpid(pid, &st, 0) < 0 && errno == EINTR) {}
    return WIFEXITED(st) ? WEXITSTATUS(st) : -1;
}
#endif

#if defined(__APPLE__)
static bool parent_dir_of(const char *path, char *out, size_t n) {
    if (!path || !out || n < 2) return false;
    snprintf(out, n, "%s", path);
    char *sl = strrchr(out, '/');
    if (!sl) return false;
    if (sl == out) out[1] = '\0';
    else *sl = '\0';
    return true;
}

static bool rm_rf_path(const char *path) {
    if (!path || !path[0]) return false;
    const char *av[] = { "/bin/rm", "-rf", path, NULL };
    return run_wait_argv(av) == 0;
}

static bool is_shell_safe_path(const char *s) {
    if (!s || !s[0]) return false;
    for (const char *p = s; *p; p++) {
        unsigned char c = (unsigned char)*p;
        if (c < 0x20 || strchr("'\"$`\\;|&<>()", *p)) return false;
    }
    return true;
}

static bool mac_apply_dmg(const char *exe_path, const char *dmg_file,
                          void (*on_step)(const char *, void *), void *ud,
                          char *err, size_t err_len) {
    char mnt_tmpl[] = "/tmp/young_upd_mnt_XXXXXX";
    char *mnt = mkdtemp(mnt_tmpl);
    if (!mnt) {
        snprintf(err, err_len, "创建临时挂载目录失败: %s", strerror(errno));
        return false;
    }
    if (on_step) on_step("正在挂载更新镜像…", ud);
    const char *attach_av[] = {
        "/usr/bin/hdiutil", "attach", "-nobrowse", "-readonly", "-mountpoint", mnt, dmg_file, NULL
    };
    if (run_wait_argv(attach_av) != 0) {
        rmdir(mnt);
        snprintf(err, err_len, "挂载安装包镜像失败");
        return false;
    }
    char src_app[DS4_CLIENT_PATH + 64], src_bin[DS4_CLIENT_PATH + 96];
    snprintf(src_app, sizeof src_app, "%s/YoungAi.app", mnt);
    snprintf(src_bin, sizeof src_bin, "%s/Contents/MacOS/young", src_app);
    if (!ds4_os_exe_exists(src_bin)) {
        snprintf(src_app, sizeof src_app, "%s/Young.app", mnt);
        snprintf(src_bin, sizeof src_bin, "%s/Contents/MacOS/young", src_app);
    }
    if (!ds4_os_exe_exists(src_bin)) {
        const char *det_av[] = { "/usr/bin/hdiutil", "detach", mnt, "-force", NULL };
        run_wait_argv(det_av); rmdir(mnt);
        snprintf(err, err_len, "安装包中缺少 YoungAi.app");
        return false;
    }
    char app_path[DS4_CLIENT_PATH];
    if (ds4_update_find_app_bundle(exe_path, app_path, sizeof app_path)) {
        char parent[DS4_CLIENT_PATH], staged_app[DS4_CLIENT_PATH + 64];
        if (parent_dir_of(app_path, parent, sizeof parent) && access(parent, W_OK) == 0) {
            snprintf(staged_app, sizeof staged_app, "%s/.YoungAi.app.new.%lu", parent, (unsigned long)getpid());
        } else {
            snprintf(staged_app, sizeof staged_app, "/tmp/young_upd_app_%lu.app", (unsigned long)getpid());
        }
        rm_rf_path(staged_app);
        if (on_step) on_step("正在解压新版本…", ud);
        const char *ditto_av[] = { "/usr/bin/ditto", src_app, staged_app, NULL };
        int drc = run_wait_argv(ditto_av);
        const char *xattr_av[] = { "/usr/bin/xattr", "-dr", "com.apple.quarantine", staged_app, NULL };
        if (drc == 0) run_wait_argv(xattr_av);
        const char *det_av[] = { "/usr/bin/hdiutil", "detach", mnt, "-force", NULL };
        run_wait_argv(det_av); rmdir(mnt);
        unlink(dmg_file);
        char chk_bin[DS4_CLIENT_PATH + 96];
        snprintf(chk_bin, sizeof chk_bin, "%s/Contents/MacOS/young", staged_app);
        if (drc != 0 || !ds4_os_exe_exists(chk_bin)) {
            rm_rf_path(staged_app);
            snprintf(err, err_len, "解压 YoungAi.app 失败");
            return false;
        }
        g_staged_mode = 1;
        snprintf(g_staged_path, sizeof g_staged_path, "%s", staged_app);
        snprintf(g_staged_target, sizeof g_staged_target, "%s", app_path);
        return true;
    }
    char staged_bin[DS4_CLIENT_PATH + 48];
    snprintf(staged_bin, sizeof staged_bin, "%s.new.%lu", exe_path, (unsigned long)getpid());
    if (on_step) on_step("正在解压新版本…", ud);
    const char *ditto_av[] = { "/usr/bin/ditto", src_bin, staged_bin, NULL };
    int drc = run_wait_argv(ditto_av);
    const char *det_av[] = { "/usr/bin/hdiutil", "detach", mnt, "-force", NULL };
    run_wait_argv(det_av); rmdir(mnt);
    unlink(dmg_file);
    if (drc != 0) {
        unlink(staged_bin);
        snprintf(err, err_len, "解压新版可执行文件失败");
        return false;
    }
    return ds4_update_replace_exe(exe_path, staged_bin, err, err_len);
}
#endif

bool ds4_update_apply_installer(const char *exe_path, const char *staged_file,
                                const char *asset_name,
                                void (*on_step)(const char *msg, void *ud), void *ud,
                                char *err, size_t err_len) {
    (void)asset_name;
    if (!exe_path || !exe_path[0] || !staged_file || !staged_file[0]) {
        snprintf(err, err_len, "升级参数无效");
        return false;
    }
#if defined(__APPLE__)
    return mac_apply_dmg(exe_path, staged_file, on_step, ud, err, err_len);
#elif defined(_WIN32)
    (void)on_step; (void)ud;
    snprintf(g_staged_path, sizeof g_staged_path, "%s", staged_file);
    snprintf(g_staged_target, sizeof g_staged_target, "%s", exe_path);
    for (char *p = g_staged_path; *p; p++) if (*p == '/') *p = '\\';
    for (char *p = g_staged_target; *p; p++) if (*p == '/') *p = '\\';
    char *sl = strrchr(g_staged_target, '\\');
    if (sl) *sl = '\0';
    else { snprintf(err, err_len, "无法定位安装目录"); return false; }
    g_staged_mode = 2;
    return true;
#else
    if (on_step) on_step("正在安装新版本…", ud);
    const char *av_root[] = { "dpkg", "-i", staged_file, NULL };
    const char *av_pkexec[] = { "pkexec", "dpkg", "-i", staged_file, NULL };
    int rc = run_wait_argv(geteuid() == 0 ? av_root : av_pkexec);
    unlink(staged_file);
    if (rc != 0) {
        snprintf(err, err_len, "安装更新包失败（需要管理员权限或已取消）");
        return false;
    }
    return true;
#endif
}

bool ds4_update_finish_staged(char *const *argv, bool relaunch) {
    (void)argv;
    if (g_staged_mode == 0) return false;
#if defined(__APPLE__)
    if (g_staged_mode == 1) {
        g_staged_mode = 0;
        char backup[DS4_CLIENT_PATH + 180];
        snprintf(backup, sizeof backup, "%s.old.%lu", g_staged_target, (unsigned long)getpid());
        rm_rf_path(backup);
        bool swapped = false;
        if (rename(g_staged_target, backup) == 0) {
            if (rename(g_staged_path, g_staged_target) == 0) {
                rm_rf_path(backup);
                swapped = true;
            } else {
                rename(backup, g_staged_target);
            }
        }
        if (!swapped && is_shell_safe_path(g_staged_target) && is_shell_safe_path(g_staged_path) && is_shell_safe_path(backup)) {
            char cmd[DS4_CLIENT_PATH * 4 + 256];
            snprintf(cmd, sizeof cmd,
                     "do shell script \"rm -rf '%s' && mv '%s' '%s' && mv '%s' '%s' && rm -rf '%s'\" with administrator privileges",
                     backup, g_staged_target, backup, g_staged_path, g_staged_target, backup);
            const char *osa_av[] = { "/usr/bin/osascript", "-e", cmd, NULL };
            swapped = (run_wait_argv(osa_av) == 0);
        }
        if (!swapped) {
            rm_rf_path(g_staged_path);
            return false;
        }
        const char *pk_new[] = { "/usr/bin/pkill", "-x", "young-server", NULL };
        const char *pk_old[] = { "/usr/bin/pkill", "-x", "ds4-server", NULL };
        run_wait_argv(pk_new);
        run_wait_argv(pk_old);
        if (relaunch) {
            const char *open_av[] = { "/usr/bin/open", "-n", g_staged_target, NULL };
            run_wait_argv(open_av);
        }
        return true;
    }
#elif defined(_WIN32)
    if (g_staged_mode == 2) {
        g_staged_mode = 0;
        char cmd[DS4_CLIENT_PATH * 4 + 256];
        if (relaunch) {
            snprintf(cmd, sizeof cmd,
                     "cmd.exe /c ping 127.0.0.1 -n 2 >nul & \"%s\" /S /D=%s & del /f /q \"%s\" & start \"\" \"%s\\young.exe\"",
                     g_staged_path, g_staged_target, g_staged_path, g_staged_target);
        } else {
            snprintf(cmd, sizeof cmd,
                     "cmd.exe /c ping 127.0.0.1 -n 2 >nul & \"%s\" /S /D=%s & del /f /q \"%s\"",
                     g_staged_path, g_staged_target, g_staged_path);
        }
        wchar_t wcmd[DS4_CLIENT_PATH * 4 + 256];
        if (MultiByteToWideChar(CP_UTF8, 0, cmd, -1, wcmd, (int)(sizeof wcmd / sizeof wcmd[0])) > 0) {
            STARTUPINFOW si; PROCESS_INFORMATION pi;
            memset(&si, 0, sizeof si); memset(&pi, 0, sizeof pi);
            si.cb = sizeof si;
            if (CreateProcessW(NULL, wcmd, NULL, NULL, FALSE, CREATE_NO_WINDOW | DETACHED_PROCESS, NULL, NULL, &si, &pi)) {
                CloseHandle(pi.hThread);
                CloseHandle(pi.hProcess);
                return true;
            }
        }
        return false;
    }
#else
    (void)relaunch;
#endif
    return false;
}
