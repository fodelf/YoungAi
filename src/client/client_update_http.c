/* client_update_http.c — 跨平台 HTTPS 请求/下载、可执行文件原子替换、Win32 .old 清理与进程重启。 */
#ifdef _WIN32
#include <windows.h>
#include <winhttp.h>
#else
#include <errno.h>
#include <fcntl.h>
#include <poll.h>
#include <signal.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

#include "client_update.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32

#ifndef WINHTTP_ACCESS_TYPE_AUTOMATIC_PROXY
#define WINHTTP_ACCESS_TYPE_AUTOMATIC_PROXY WINHTTP_ACCESS_TYPE_DEFAULT_PROXY
#endif

static bool u8_to_w(const char *s, wchar_t *w, int wn) {
    return s && MultiByteToWideChar(CP_UTF8, 0, s, -1, w, wn) > 0;
}

static bool winhttp_fetch(const char *url, ds4_buf *out, FILE *fp, size_t max_bytes,
                          const volatile int *cancel, int timeout_sec,
                          char *err, size_t err_len) {
    wchar_t wurl[1024], whost[256], wpath[1024], wua[128];
    if (!u8_to_w(url, wurl, (int)(sizeof wurl / sizeof wurl[0]))) {
        snprintf(err, err_len, "URL 编码转换失败");
        return false;
    }
    URL_COMPONENTS uc;
    memset(&uc, 0, sizeof uc);
    uc.dwStructSize = sizeof uc;
    uc.lpszHostName = whost;
    uc.dwHostNameLength = (DWORD)(sizeof whost / sizeof whost[0]);
    uc.lpszUrlPath = wpath;
    uc.dwUrlPathLength = (DWORD)(sizeof wpath / sizeof wpath[0]);
    if (!WinHttpCrackUrl(wurl, 0, 0, &uc) || whost[0] == L'\0') {
        snprintf(err, err_len, "解析下载地址失败");
        return false;
    }
    if (wpath[0] == L'\0') { wpath[0] = L'/'; wpath[1] = L'\0'; }

    char ua_utf8[96];
    snprintf(ua_utf8, sizeof ua_utf8, "ds4-client/%s", ds4_client_version());
    if (!u8_to_w(ua_utf8, wua, (int)(sizeof wua / sizeof wua[0]))) wcscpy(wua, L"ds4-client");

    HINTERNET hs = WinHttpOpen(wua, WINHTTP_ACCESS_TYPE_AUTOMATIC_PROXY,
                               WINHTTP_NO_PROXY_NAME, WINHTTP_NO_PROXY_BYPASS, 0);
    if (!hs) {
        snprintf(err, err_len, "WinHttpOpen 失败 (%lu)", (unsigned long)GetLastError());
        return false;
    }
    int ms = (timeout_sec > 0 ? timeout_sec : 20) * 1000;
    WinHttpSetTimeouts(hs, 15000, 15000, ms, ms);
    DWORD redir = WINHTTP_OPTION_REDIRECT_POLICY_ALWAYS;
#ifdef WINHTTP_OPTION_REDIRECT_POLICY_DISALLOW_HTTPS_TO_HTTP
    if (uc.nScheme == INTERNET_SCHEME_HTTPS) redir = WINHTTP_OPTION_REDIRECT_POLICY_DISALLOW_HTTPS_TO_HTTP;
#endif
    WinHttpSetOption(hs, WINHTTP_OPTION_REDIRECT_POLICY, &redir, sizeof redir);

    HINTERNET hc = WinHttpConnect(hs, whost, uc.nPort, 0);
    HINTERNET hr = NULL;
    bool ok = false;
    if (!hc) {
        snprintf(err, err_len, "连接服务器失败 (%lu)", (unsigned long)GetLastError());
        goto done;
    }
    DWORD flags = (uc.nScheme == INTERNET_SCHEME_HTTPS) ? WINHTTP_FLAG_SECURE : 0;
    hr = WinHttpOpenRequest(hc, L"GET", wpath, NULL, WINHTTP_NO_REFERER,
                            WINHTTP_DEFAULT_ACCEPT_TYPES, flags);
    if (!hr) {
        snprintf(err, err_len, "创建 HTTP 请求失败 (%lu)", (unsigned long)GetLastError());
        goto done;
    }
    WinHttpAddRequestHeaders(hr, L"Accept: application/vnd.github+json\r\n",
                             (DWORD)-1L, WINHTTP_ADDREQ_FLAG_ADD);
    if (!WinHttpSendRequest(hr, WINHTTP_NO_ADDITIONAL_HEADERS, 0, WINHTTP_NO_REQUEST_DATA, 0, 0, 0) ||
        !WinHttpReceiveResponse(hr, NULL)) {
        snprintf(err, err_len, "网络请求失败 (%lu)", (unsigned long)GetLastError());
        goto done;
    }
    DWORD code = 0, clen = sizeof code;
    if (!WinHttpQueryHeaders(hr, WINHTTP_QUERY_STATUS_CODE | WINHTTP_QUERY_FLAG_NUMBER,
                             WINHTTP_HEADER_NAME_BY_INDEX, &code, &clen, WINHTTP_NO_HEADER_INDEX) ||
        code < 200 || code >= 300) {
        snprintf(err, err_len, "服务器返回 HTTP %lu", (unsigned long)code);
        goto done;
    }

    size_t total = 0;
    char tmp[16384];
    for (;;) {
        if (cancel && *cancel) { snprintf(err, err_len, "下载已取消"); goto done; }
        DWORD avail = 0;
        if (!WinHttpQueryDataAvailable(hr, &avail)) {
            snprintf(err, err_len, "读取响应失败 (%lu)", (unsigned long)GetLastError());
            goto done;
        }
        if (avail == 0) break;
        DWORD want = avail > sizeof tmp ? (DWORD)sizeof tmp : avail;
        DWORD got = 0;
        if (!WinHttpReadData(hr, tmp, want, &got)) {
            snprintf(err, err_len, "读取数据失败 (%lu)", (unsigned long)GetLastError());
            goto done;
        }
        if (got == 0) break;
        if (max_bytes > 0 && total + (size_t)got > max_bytes) {
            snprintf(err, err_len, "响应体超过大小上限");
            goto done;
        }
        if (out) ds4_buf_append(out, tmp, got);
        if (fp && fwrite(tmp, 1, got, fp) != got) {
            snprintf(err, err_len, "写入临时文件失败");
            goto done;
        }
        total += got;
    }
    ok = true;
done:
    if (hr) WinHttpCloseHandle(hr);
    if (hc) WinHttpCloseHandle(hc);
    WinHttpCloseHandle(hs);
    return ok;
}

bool ds4_http_get_buf(const char *url, ds4_buf *out, size_t max_bytes,
                      int timeout_sec, char *err, size_t err_len) {
    ds4_buf_append(out, "", 0);
    return winhttp_fetch(url, out, NULL, max_bytes, NULL, timeout_sec, err, err_len);
}

bool ds4_http_download_file(const char *url, const char *dest_path,
                            const volatile int *cancel, int timeout_sec,
                            char *err, size_t err_len) {
    wchar_t wd[DS4_CLIENT_PATH + 48];
    if (!u8_to_w(dest_path, wd, (int)(sizeof wd / sizeof wd[0]))) {
        snprintf(err, err_len, "目标路径编码转换失败");
        return false;
    }
    FILE *fp = _wfopen(wd, L"wb");
    if (!fp) { snprintf(err, err_len, "无法创建临时文件"); return false; }
    bool ok = winhttp_fetch(url, NULL, fp, 256U * 1024U * 1024U, cancel, timeout_sec, err, err_len);
    if (fflush(fp) != 0 && ok) { snprintf(err, err_len, "刷新临时文件失败"); ok = false; }
    fclose(fp);
    if (!ok) DeleteFileW(wd);
    return ok;
}

bool ds4_update_replace_exe(const char *target_exe, const char *staged_file,
                            char *err, size_t err_len) {
    char old_path[DS4_CLIENT_PATH + 16];
    if (snprintf(old_path, sizeof old_path, "%s.old", target_exe) >= (int)sizeof old_path) {
        snprintf(err, err_len, "可执行文件路径过长");
        return false;
    }
    wchar_t wt[DS4_CLIENT_PATH + 48], ws[DS4_CLIENT_PATH + 48], wo[DS4_CLIENT_PATH + 48];
    if (!u8_to_w(target_exe, wt, (int)(sizeof wt / sizeof wt[0])) ||
        !u8_to_w(staged_file, ws, (int)(sizeof ws / sizeof ws[0])) ||
        !u8_to_w(old_path, wo, (int)(sizeof wo / sizeof wo[0]))) {
        snprintf(err, err_len, "路径编码转换失败");
        return false;
    }
    DeleteFileW(wo);
    if (!MoveFileExW(wt, wo, MOVEFILE_REPLACE_EXISTING)) {
        snprintf(err, err_len, "备份旧版本失败 (err=%lu)", (unsigned long)GetLastError());
        return false;
    }
    if (!MoveFileExW(ws, wt, MOVEFILE_REPLACE_EXISTING)) {
        DWORD e = GetLastError();
        MoveFileExW(wo, wt, MOVEFILE_REPLACE_EXISTING);
        DeleteFileW(ws);
        snprintf(err, err_len, "写入新版本失败 (err=%lu)", (unsigned long)e);
        return false;
    }
    return true;
}

void ds4_update_cleanup_old_exe(void) {
    char exe[DS4_CLIENT_PATH], old_path[DS4_CLIENT_PATH + 16];
    if (!ds4_os_exe_path(exe, sizeof exe)) return;
    if (snprintf(old_path, sizeof old_path, "%s.old", exe) >= (int)sizeof old_path) return;
    wchar_t wo[DS4_CLIENT_PATH + 48];
    if (u8_to_w(old_path, wo, (int)(sizeof wo / sizeof wo[0]))) DeleteFileW(wo);
}

bool ds4_update_relaunch(const char *exe_path, char *const *argv) {
    (void)argv;
    wchar_t we[DS4_CLIENT_PATH + 48];
    if (!u8_to_w(exe_path, we, (int)(sizeof we / sizeof we[0]))) return false;
    STARTUPINFOW si;
    PROCESS_INFORMATION pi;
    memset(&si, 0, sizeof si);
    memset(&pi, 0, sizeof pi);
    si.cb = sizeof si;
    if (!CreateProcessW(we, GetCommandLineW(), NULL, NULL, FALSE, 0, NULL, NULL, &si, &pi)) return false;
    CloseHandle(pi.hThread);
    CloseHandle(pi.hProcess);
    return true;
}

#else

static void append_err_msg(char *dst, size_t cap, const char *src, size_t n) {
    size_t cur = strlen(dst);
    for (size_t i = 0; i < n && cur + 1 < cap; i++) {
        char c = src[i];
        dst[cur++] = (c == '\n' || c == '\r') ? ' ' : c;
    }
    dst[cur] = '\0';
}

static void format_curl_fail(const char *ebuf, int st, char *err, size_t err_len) {
    if (ebuf[0]) snprintf(err, err_len, "网络请求失败: %s", ebuf);
    else if (WIFEXITED(st)) snprintf(err, err_len, "curl 失败 (code=%d)", WEXITSTATUS(st));
    else snprintf(err, err_len, "curl 异常中断");
}

static pid_t spawn_curl(const char *url, const char *dest_path, int timeout_sec,
                        int *out_fd, int *err_fd, char *err, size_t err_len) {
    int op[2] = { -1, -1 }, ep[2] = { -1, -1 };
    if ((out_fd && pipe(op) != 0) || pipe(ep) != 0) {
        if (op[0] >= 0) { close(op[0]); close(op[1]); }
        snprintf(err, err_len, "创建管道失败: %s", strerror(errno));
        return -1;
    }
    char tmo[16], ua[112];
    snprintf(tmo, sizeof tmo, "%d", timeout_sec > 0 ? timeout_sec : 20);
    snprintf(ua, sizeof ua, "User-Agent: ds4-client/%s", ds4_client_version());
    const char *proto = ds4_client_strncasecmp(url, "https://", 8) == 0 ? "=https" : "=http,https";

    pid_t pid = fork();
    if (pid < 0) {
        if (op[0] >= 0) { close(op[0]); close(op[1]); }
        close(ep[0]); close(ep[1]);
        snprintf(err, err_len, "fork curl 失败: %s", strerror(errno));
        return -1;
    }
    if (pid == 0) {
        int nul = open("/dev/null", O_RDWR);
        if (nul >= 0) dup2(nul, STDIN_FILENO);
        if (op[1] >= 0) dup2(op[1], STDOUT_FILENO);
        else if (nul >= 0) dup2(nul, STDOUT_FILENO);
        dup2(ep[1], STDERR_FILENO);
        long maxfd = sysconf(_SC_OPEN_MAX);
        if (maxfd <= 0 || maxfd > 4096) maxfd = 4096;
        for (int fd = 3; fd < (int)maxfd; fd++) close(fd);

        const char *av[20];
        int n = 0;
        av[n++] = "curl";
        av[n++] = "-fsSL";
        av[n++] = "--proto"; av[n++] = proto;
        av[n++] = "--max-redirs"; av[n++] = "5";
        av[n++] = "--connect-timeout"; av[n++] = "15";
        av[n++] = "--max-time"; av[n++] = tmo;
        av[n++] = "-H"; av[n++] = "Accept: application/vnd.github+json";
        av[n++] = "-H"; av[n++] = ua;
        if (dest_path) { av[n++] = "-o"; av[n++] = dest_path; }
        av[n++] = "--";
        av[n++] = url;
        av[n] = NULL;
        execvp("curl", (char *const *)av);
        _exit(127);
    }
    if (op[1] >= 0) close(op[1]);
    close(ep[1]);
    if (out_fd) *out_fd = op[0];
    *err_fd = ep[0];
    return pid;
}

bool ds4_http_get_buf(const char *url, ds4_buf *out, size_t max_bytes,
                      int timeout_sec, char *err, size_t err_len) {
    ds4_buf_append(out, "", 0);
    int ofd = -1, efd = -1;
    pid_t pid = spawn_curl(url, NULL, timeout_sec, &ofd, &efd, err, err_len);
    if (pid < 0) return false;

    char ebuf[256] = "";
    bool over = false;
    char tmp[8192];
    while (ofd >= 0 || efd >= 0) {
        struct pollfd pf[2];
        int nf = 0, oi = -1, ei = -1;
        if (ofd >= 0) { oi = nf; pf[nf].fd = ofd; pf[nf].events = POLLIN; pf[nf++].revents = 0; }
        if (efd >= 0) { ei = nf; pf[nf].fd = efd; pf[nf].events = POLLIN; pf[nf++].revents = 0; }
        if (poll(pf, (nfds_t)nf, -1) < 0) { if (errno == EINTR) continue; break; }
        if (oi >= 0 && (pf[oi].revents & (POLLIN | POLLHUP | POLLERR))) {
            ssize_t r = read(ofd, tmp, sizeof tmp);
            if (r > 0) {
                if (max_bytes > 0 && out->len + (size_t)r > max_bytes) {
                    over = true; kill(pid, SIGTERM); close(ofd); ofd = -1;
                } else ds4_buf_append(out, tmp, (size_t)r);
            } else if (r == 0 || errno != EINTR) { close(ofd); ofd = -1; }
        }
        if (ei >= 0 && (pf[ei].revents & (POLLIN | POLLHUP | POLLERR))) {
            ssize_t r = read(efd, tmp, sizeof tmp);
            if (r > 0) append_err_msg(ebuf, sizeof ebuf, tmp, (size_t)r);
            else if (r == 0 || errno != EINTR) { close(efd); efd = -1; }
        }
    }
    if (ofd >= 0) close(ofd);
    if (efd >= 0) close(efd);
    int st = 0;
    while (waitpid(pid, &st, 0) < 0 && errno == EINTR) {}
    if (over) { snprintf(err, err_len, "响应体超过大小上限"); return false; }
    if (!WIFEXITED(st) || WEXITSTATUS(st) != 0) { format_curl_fail(ebuf, st, err, err_len); return false; }
    return true;
}

bool ds4_http_download_file(const char *url, const char *dest_path,
                            const volatile int *cancel, int timeout_sec,
                            char *err, size_t err_len) {
    int efd = -1;
    pid_t pid = spawn_curl(url, dest_path, timeout_sec, NULL, &efd, err, err_len);
    if (pid < 0) return false;
    int fl = fcntl(efd, F_GETFL, 0);
    if (fl >= 0) fcntl(efd, F_SETFL, fl | O_NONBLOCK);

    char ebuf[256] = "", tmp[512];
    int st = 0;
    bool canceled = false;
    for (;;) {
        ssize_t r;
        while ((r = read(efd, tmp, sizeof tmp)) > 0) append_err_msg(ebuf, sizeof ebuf, tmp, (size_t)r);
        if (cancel && *cancel) {
            canceled = true; kill(pid, SIGTERM);
            while (waitpid(pid, &st, 0) < 0 && errno == EINTR) {}
            break;
        }
        pid_t w = waitpid(pid, &st, WNOHANG);
        if (w == pid || (w < 0 && errno == ECHILD)) break;
        ds4_os_sleep_ms(50);
    }
    ssize_t r;
    while ((r = read(efd, tmp, sizeof tmp)) > 0) append_err_msg(ebuf, sizeof ebuf, tmp, (size_t)r);
    close(efd);
    if (canceled) { unlink(dest_path); snprintf(err, err_len, "下载已取消"); return false; }
    if (!WIFEXITED(st) || WEXITSTATUS(st) != 0) {
        unlink(dest_path);
        format_curl_fail(ebuf, st, err, err_len);
        return false;
    }
    return true;
}

bool ds4_update_replace_exe(const char *target_exe, const char *staged_file,
                            char *err, size_t err_len) {
    if (chmod(staged_file, 0755) != 0) {
        snprintf(err, err_len, "设置可执行权限失败: %s", strerror(errno));
        return false;
    }
    int fd = open(staged_file, O_RDONLY);
    if (fd >= 0) { fsync(fd); close(fd); }
    if (rename(staged_file, target_exe) != 0) {
        snprintf(err, err_len, "替换程序失败: %s", strerror(errno));
        unlink(staged_file);
        return false;
    }
    return true;
}

void ds4_update_cleanup_old_exe(void) {}

bool ds4_update_relaunch(const char *exe_path, char *const *argv) {
    execv(exe_path, argv);
    return false;
}

#endif
