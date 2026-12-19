/* client_backend_os.c — 跨平台 OS 底层原语 (POSIX / Win32):
 * 数据目录定位、可执行/文件检查、回环 HTTP 探测与端口检查、子进程拉起与清理。 */
#ifdef _WIN32
#include <winsock2.h>
#include <ws2tcpip.h>
#include <windows.h>
#include <shlobj.h>
#else
#ifdef __APPLE__
#include <mach-o/dyld.h>
#endif
#include <arpa/inet.h>
#include <errno.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <poll.h>
#include <pwd.h>
#include <signal.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>
#endif

#include "client_internal.h"
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
static void net_init_once(void) {
    static bool done = false;
    if (!done) { WSADATA wd; WSAStartup(MAKEWORD(2, 2), &wd); done = true; }
}
void ds4_os_sleep_ms(int ms) { Sleep((DWORD)ms); }
long long ds4_os_now_ms(void) { return (long long)GetTickCount64(); }
static bool utf8_to_wide(const char *s, wchar_t *w, int wn) {
    return MultiByteToWideChar(CP_UTF8, 0, s, -1, w, wn) > 0;
}
static bool wide_to_utf8(const wchar_t *w, char *s, int sn) {
    return WideCharToMultiByte(CP_UTF8, 0, w, -1, s, sn, NULL, NULL) > 0;
}
bool ds4_os_file_exists(const char *path) {
    wchar_t w[DS4_CLIENT_PATH];
    if (!utf8_to_wide(path, w, DS4_CLIENT_PATH)) return false;
    DWORD a = GetFileAttributesW(w);
    return a != INVALID_FILE_ATTRIBUTES && !(a & FILE_ATTRIBUTE_DIRECTORY);
}
bool ds4_os_exe_exists(const char *path) { return ds4_os_file_exists(path); }
static bool dir_create_one(const char *path) {
    wchar_t w[DS4_CLIENT_PATH];
    return utf8_to_wide(path, w, DS4_CLIENT_PATH) && (CreateDirectoryW(w, NULL) || GetLastError() == ERROR_ALREADY_EXISTS);
}
bool ds4_os_exe_path(char *out, size_t n) {
    if (!out || n == 0) return false;
    wchar_t w[DS4_CLIENT_PATH];
    DWORD len = GetModuleFileNameW(NULL, w, DS4_CLIENT_PATH);
    return len > 0 && len < DS4_CLIENT_PATH && wide_to_utf8(w, out, (int)n);
}
bool ds4_os_exe_dir(char *out, size_t n) {
    if (!ds4_os_exe_path(out, n)) return false;
    char *sl = strrchr(out, '\\'), *fs = strrchr(out, '/');
    if (fs && (!sl || fs > sl)) sl = fs;
    if (!sl) return false;
    *sl = '\0';
    return true;
}
bool ds4_os_cwd(char *out, size_t n) {
    wchar_t w[DS4_CLIENT_PATH];
    DWORD len = GetCurrentDirectoryW(DS4_CLIENT_PATH, w);
    return len > 0 && len < DS4_CLIENT_PATH && wide_to_utf8(w, out, (int)n);
}
#else
static void net_init_once(void) {}
void ds4_os_sleep_ms(int ms) {
    struct timespec ts = { ms / 1000, (long)(ms % 1000) * 1000000L };
    while (nanosleep(&ts, &ts) < 0 && errno == EINTR) {}
}
long long ds4_os_now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (long long)ts.tv_sec * 1000LL + (long long)(ts.tv_nsec / 1000000L);
}
bool ds4_os_file_exists(const char *path) {
    struct stat st;
    return stat(path, &st) == 0 && S_ISREG(st.st_mode);
}
bool ds4_os_exe_exists(const char *path) {
    return ds4_os_file_exists(path) && access(path, X_OK) == 0;
}
static bool dir_create_one(const char *path) {
    return mkdir(path, 0700) == 0 || errno == EEXIST;
}
bool ds4_os_exe_path(char *out, size_t n) {
    if (!out || n == 0) return false;
    char exe[DS4_CLIENT_PATH];
#ifdef __APPLE__
    char raw[DS4_CLIENT_PATH];
    uint32_t sz = (uint32_t)sizeof raw;
    if (_NSGetExecutablePath(raw, &sz) != 0 || !realpath(raw, exe)) return false;
#else
    ssize_t r = readlink("/proc/self/exe", exe, sizeof exe - 1);
    if (r <= 0 || (size_t)r >= sizeof exe) return false;
    exe[r] = '\0';
#endif
    return snprintf(out, n, "%s", exe) < (int)n;
}
bool ds4_os_exe_dir(char *out, size_t n) {
    if (!ds4_os_exe_path(out, n)) return false;
    char *sl = strrchr(out, '/');
    if (!sl) return false;
    if (sl == out) out[1] = '\0';
    else *sl = '\0';
    return true;
}
bool ds4_os_cwd(char *out, size_t n) { return getcwd(out, n) != NULL; }
#endif

bool ds4_client_data_dir(char *out, size_t n) {
    if (!out || n < 32) return false;
#ifdef _WIN32
    wchar_t wapp[DS4_CLIENT_PATH];
    if (SHGetFolderPathW(NULL, CSIDL_LOCAL_APPDATA, NULL, 0, wapp) != S_OK) return false;
    char base[DS4_CLIENT_PATH], d1[DS4_CLIENT_PATH];
    if (!wide_to_utf8(wapp, base, sizeof base)) return false;
    if (snprintf(d1, sizeof d1, "%s\\DwarfStar", base) >= (int)sizeof d1 || !dir_create_one(d1)) return false;
    if (snprintf(out, n, "%s\\client", d1) >= (int)n) return false;
    return dir_create_one(out);
#else
    const struct passwd *pw = getpwuid(getuid());
    const char *home = (pw && pw->pw_dir && pw->pw_dir[0]) ? pw->pw_dir : ".";
    char d1[DS4_CLIENT_PATH];
    if (snprintf(d1, sizeof d1, "%s/.ds4", home) >= (int)sizeof d1 || !dir_create_one(d1)) return false;
    if (snprintf(out, n, "%s/client", d1) >= (int)n) return false;
    return dir_create_one(out);
#endif
}

static int loopback_http(const char *method, int port, const char *path, const char *bearer,
                         int timeout_ms, char *buf, size_t bufn, int *code_out) {
    if (port <= 0 || port > 65535 || !buf || bufn < 64) return -1;
    net_init_once();
#ifdef _WIN32
    SOCKET fd = socket(AF_INET, SOCK_STREAM, 0);
    if (fd == INVALID_SOCKET) return -1;
    u_long nb = 1; ioctlsocket(fd, FIONBIO, &nb);
#else
    int fd = socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return -1;
    int fl = fcntl(fd, F_GETFL, 0);
    if (fl >= 0) fcntl(fd, F_SETFL, fl | O_NONBLOCK);
#endif
    struct sockaddr_in a;
    memset(&a, 0, sizeof a);
    a.sin_family = AF_INET; a.sin_port = htons((uint16_t)port); a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    int rc = connect(fd, (struct sockaddr *)&a, sizeof a);
#ifdef _WIN32
    if (rc == SOCKET_ERROR) {
        int we = WSAGetLastError();
        if (we != WSAEWOULDBLOCK && we != WSAEINPROGRESS) { closesocket(fd); return -1; }
        fd_set ws; FD_ZERO(&ws); FD_SET(fd, &ws);
        struct timeval tv = { timeout_ms / 1000, (timeout_ms % 1000) * 1000 };
        int soerr = 0, slen = (int)sizeof soerr;
        if (select(0, NULL, &ws, NULL, &tv) <= 0 ||
            getsockopt(fd, SOL_SOCKET, SO_ERROR, (char *)&soerr, &slen) != 0 || soerr != 0) {
            closesocket(fd); return -1;
        }
    }
    nb = 0; ioctlsocket(fd, FIONBIO, &nb);
    DWORD rto = (DWORD)(timeout_ms > 0 ? timeout_ms : 500);
    setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, (const char *)&rto, sizeof rto);
#else
    if (rc < 0) {
        if (errno != EINPROGRESS) { close(fd); return -1; }
        struct pollfd pf = { fd, POLLOUT, 0 };
        int soerr = 0; socklen_t slen = sizeof soerr;
        if (poll(&pf, 1, timeout_ms) <= 0 ||
            getsockopt(fd, SOL_SOCKET, SO_ERROR, &soerr, &slen) != 0 || soerr != 0) {
            close(fd); return -1;
        }
    }
    if (fl >= 0) fcntl(fd, F_SETFL, fl);
#endif
    char req[512];
    const bool is_post = method && strcmp(method, "POST") == 0;
    int rlen = 0;
    if (bearer && bearer[0]) {
        rlen = snprintf(req, sizeof req,
            "%s %s HTTP/1.1\r\nHost: 127.0.0.1:%d\r\nAuthorization: Bearer %s\r\n%sConnection: close\r\n\r\n",
            method ? method : "GET", path, port, bearer, is_post ? "Content-Length: 0\r\n" : "");
    } else {
        rlen = snprintf(req, sizeof req,
            "%s %s HTTP/1.1\r\nHost: 127.0.0.1:%d\r\n%sConnection: close\r\n\r\n",
            method ? method : "GET", path, port, is_post ? "Content-Length: 0\r\n" : "");
    }
    if (rlen <= 0 || rlen >= (int)sizeof req) {
#ifdef _WIN32
        closesocket(fd);
#else
        close(fd);
#endif
        return -1;
    }
    size_t sent = 0;
    while (sent < (size_t)rlen) {
        int w = (int)send(fd, req + sent, (int)((size_t)rlen - sent), 0);
        if (w <= 0) {
#ifdef _WIN32
            closesocket(fd);
#else
            close(fd);
#endif
            return 0;
        }
        sent += (size_t)w;
    }
    size_t got = 0;
    long long deadline = ds4_os_now_ms() + (timeout_ms > 0 ? timeout_ms : 500);
    while (got + 1 < bufn) {
#ifndef _WIN32
        int left = (int)(deadline - ds4_os_now_ms());
        if (left <= 0) break;
        struct pollfd pf = { fd, POLLIN, 0 };
        if (poll(&pf, 1, left) <= 0) break;
#else
        if (ds4_os_now_ms() >= deadline) break;
#endif
        int r = (int)recv(fd, buf + got, (int)(bufn - 1 - got), 0);
        if (r <= 0) break;
        got += (size_t)r;
    }
#ifdef _WIN32
    closesocket(fd);
#else
    close(fd);
#endif
    buf[got] = '\0';
    if (strncmp(buf, "HTTP/1.", 7) != 0 || !strstr(buf, "\r\n\r\n")) return 0;
    *code_out = atoi(buf + 9);
    return 1;
}

static int probe_http_get(int port, const char *path, int timeout_ms, char *buf, size_t bufn, int *code_out) {
    return loopback_http("GET", port, path, NULL, timeout_ms, buf, bufn, code_out);
}

static bool read_machine_token(char *out, size_t n) {
    if (!out || n < 64) return false;
    out[0] = '\0';
    char p[DS4_CLIENT_PATH];
#ifdef _WIN32
    const char *home = getenv("USERPROFILE");
    if (!home || !home[0]) return false;
    if (snprintf(p, sizeof p, "%s\\.ds4\\assistant\\token", home) >= (int)sizeof p) return false;
#else
    const struct passwd *pw = getpwuid(getuid());
    const char *home = (pw && pw->pw_dir && pw->pw_dir[0]) ? pw->pw_dir : getenv("HOME");
    if (!home || !home[0]) return false;
    if (snprintf(p, sizeof p, "%s/.ds4/assistant/token", home) >= (int)sizeof p) return false;
#endif
    FILE *f = fopen(p, "rb");
    if (!f) return false;
    size_t rd = fread(out, 1, n - 1, f);
    fclose(f);
    out[rd] = '\0';
    while (rd > 0 && (out[rd - 1] == '\r' || out[rd - 1] == '\n' || out[rd - 1] == ' ')) out[--rd] = '\0';
    return rd >= 32;
}

bool ds4_client_backend_downloading(int port, int timeout_ms) {
    char tok[128] = "", buf[8192];
    int code = 0;
    read_machine_token(tok, sizeof tok);
    if (loopback_http("GET", port, "/api/train/status", tok, timeout_ms, buf, sizeof buf, &code) != 1 || code != 200)
        return false;
    const char *body = strstr(buf, "\r\n\r\n");
    return body && strstr(body + 4, "\"downloading\":true") != NULL;
}

bool ds4_client_backend_cancel_download(int port, int timeout_ms) {
    char tok[128] = "", buf[4096];
    int code = 0;
    read_machine_token(tok, sizeof tok);
    return loopback_http("POST", port, "/api/models/cancel", tok, timeout_ms, buf, sizeof buf, &code) == 1 && code == 200;
}

ds4_probe_res ds4_client_probe_studio(int port, int timeout_ms) {
    char buf[16384], root_buf[512];
    int code = 0, rcode = 0;
    int r = probe_http_get(port, "/api/auth/status", timeout_ms, buf, sizeof buf, &code);
    if (r < 0) return DS4_PROBE_DOWN;
    if (r == 0) return DS4_PROBE_OTHER;
    const char *body = strstr(buf, "\r\n\r\n") + 4;
    if (code == 500 && strstr(body, "\"auth_broken\"")) return DS4_PROBE_STUDIO;
    if (!(code == 200 && strstr(body, "\"state\"") && strstr(body, "\"file\"") && strstr(body, "\"rev\":2"))) return DS4_PROBE_OTHER;
    if (probe_http_get(port, "/", timeout_ms, root_buf, sizeof root_buf, &rcode) == 1 && rcode == 404)
        return DS4_PROBE_OTHER;
    return DS4_PROBE_STUDIO;
}

bool ds4_client_probe_model_server(int port, int timeout_ms) {
    char buf[8192];
    int code = 0;
    if (probe_http_get(port, "/v1/models", timeout_ms, buf, sizeof buf, &code) != 1 || code != 200)
        return false;
    const char *body = strstr(buf, "\r\n\r\n");
    return body && strstr(body + 4, "\"owned_by\":\"ds4.c\"") != NULL;
}

bool ds4_client_port_free(int port) {
    if (port <= 0 || port > 65535) return false;
    net_init_once();
#ifdef _WIN32
    SOCKET fd = socket(AF_INET, SOCK_STREAM, 0);
    if (fd == INVALID_SOCKET) return false;
    BOOL excl = TRUE; setsockopt(fd, SOL_SOCKET, SO_EXCLUSIVEADDRUSE, (const char *)&excl, sizeof excl);
#else
    int fd = socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return false;
    int one = 1; setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
#endif
    struct sockaddr_in a; memset(&a, 0, sizeof a);
    a.sin_family = AF_INET; a.sin_port = htons((uint16_t)port); a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    bool ok = bind(fd, (struct sockaddr *)&a, sizeof a) == 0;
#ifdef _WIN32
    closesocket(fd);
#else
    close(fd);
#endif
    return ok;
}

bool ds4_os_spawn_backend(ds4_backend *b, const char *srv, const char *root,
                          const char *host, int port, char *err, size_t en) {
    char pstr[16];
    snprintf(pstr, sizeof pstr, "%d", port);
#ifdef _WIN32
    wchar_t wsrv[DS4_CLIENT_PATH], wroot[DS4_CLIENT_PATH], wlog[DS4_CLIENT_PATH];
    wchar_t whost[64], wpstr[16], wcmd[DS4_CLIENT_PATH * 2];
    if (!utf8_to_wide(srv, wsrv, DS4_CLIENT_PATH) || !utf8_to_wide(root, wroot, DS4_CLIENT_PATH) ||
        !utf8_to_wide(b->log_path, wlog, DS4_CLIENT_PATH) || !utf8_to_wide(host, whost, 64) ||
        !utf8_to_wide(pstr, wpstr, 16)) {
        snprintf(err, en, "路径编码转换失败");
        return false;
    }
    SECURITY_ATTRIBUTES sa = { sizeof sa, NULL, TRUE };
    HANDLE hlog = CreateFileW(wlog, GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE,
                              &sa, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, NULL);
    HANDLE hnul = CreateFileW(L"NUL", GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE,
                              &sa, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
    if (hlog == INVALID_HANDLE_VALUE || hnul == INVALID_HANDLE_VALUE) {
        if (hlog != INVALID_HANDLE_VALUE) CloseHandle(hlog);
        if (hnul != INVALID_HANDLE_VALUE) CloseHandle(hnul);
        snprintf(err, en, "无法创建后端日志文件: %s", b->log_path);
        return false;
    }
    HANDLE hjob = CreateJobObjectW(NULL, NULL);
    if (hjob) {
        JOBOBJECT_EXTENDED_LIMIT_INFORMATION info;
        memset(&info, 0, sizeof info);
        info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
        SetInformationJobObject(hjob, JobObjectExtendedLimitInformation, &info, sizeof info);
    }
    _snwprintf(wcmd, sizeof wcmd / sizeof wcmd[0], L"\"%ls\" --host %ls --port %ls --root \"%ls\"",
               wsrv, whost, wpstr, wroot);
    STARTUPINFOW si; PROCESS_INFORMATION pi;
    memset(&si, 0, sizeof si); memset(&pi, 0, sizeof pi);
    si.cb = sizeof si; si.dwFlags = STARTF_USESTDHANDLES;
    si.hStdInput = hnul; si.hStdOutput = hlog; si.hStdError = hlog;
    BOOL ok = CreateProcessW(wsrv, wcmd, NULL, NULL, TRUE,
                             CREATE_NO_WINDOW | CREATE_SUSPENDED, NULL, wroot, &si, &pi);
    CloseHandle(hlog); CloseHandle(hnul);
    if (!ok) {
        if (hjob) CloseHandle(hjob);
        snprintf(err, en, "启动 %s 失败 (Win32 err=%lu)", srv, (unsigned long)GetLastError());
        return false;
    }
    if (hjob) AssignProcessToJobObject(hjob, pi.hProcess);
    ResumeThread(pi.hThread);
    CloseHandle(pi.hThread);
    b->proc = pi.hProcess; b->job = hjob; b->owned = true;
    return true;
#else
    const char *argv[] = { srv, "--host", host, "--port", pstr, "--root", root, NULL };
    pid_t pid = fork();
    if (pid < 0) { snprintf(err, en, "fork 失败: %s", strerror(errno)); return false; }
    if (pid == 0) {
        setpgid(0, 0);
        int nul = open("/dev/null", O_RDWR);
        int lfd = open(b->log_path, O_WRONLY | O_CREAT | O_TRUNC, 0600);
        if (nul >= 0) dup2(nul, STDIN_FILENO);
        if (lfd >= 0) { dup2(lfd, STDOUT_FILENO); dup2(lfd, STDERR_FILENO); }
        long maxfd = sysconf(_SC_OPEN_MAX);
        if (maxfd <= 0 || maxfd > 4096) maxfd = 4096;
        for (int fd = 3; fd < (int)maxfd; fd++) close(fd);
        if (chdir(root) != 0) _exit(126);
        execv(srv, (char *const *)argv);
        _exit(127);
    }
    b->pid = (long)pid; b->owned = true;
    return true;
#endif
}

bool ds4_os_child_exited(ds4_backend *b, int *exit_code) {
#ifdef _WIN32
    if (!b->proc) return false;
    if (WaitForSingleObject((HANDLE)b->proc, 0) == WAIT_OBJECT_0) {
        DWORD ec = 1; GetExitCodeProcess((HANDLE)b->proc, &ec);
        *exit_code = (int)ec;
        CloseHandle((HANDLE)b->proc);
        if (b->job) CloseHandle((HANDLE)b->job);
        b->proc = NULL; b->job = NULL; b->owned = false;
        return true;
    }
    return false;
#else
    if (b->pid <= 0) return false;
    int st = 0;
    pid_t r = waitpid((pid_t)b->pid, &st, WNOHANG);
    if (r == (pid_t)b->pid) {
        *exit_code = WIFEXITED(st) ? WEXITSTATUS(st) : (WIFSIGNALED(st) ? 128 + WTERMSIG(st) : 1);
        b->pid = -1; b->owned = false;
        return true;
    }
    return false;
#endif
}

void ds4_backend_stop(ds4_backend *b) {
    if (!b || !b->owned) return;
#ifdef _WIN32
    if (b->proc) {
        TerminateProcess((HANDLE)b->proc, 0);
        WaitForSingleObject((HANDLE)b->proc, 3000);
        CloseHandle((HANDLE)b->proc);
    }
    if (b->job) CloseHandle((HANDLE)b->job);
    b->proc = NULL; b->job = NULL; b->owned = false;
#else
    if (b->pid > 0) {
        pid_t pid = (pid_t)b->pid;
        kill(pid, SIGTERM);
        int st = 0;
        for (int i = 0; i < 60 && waitpid(pid, &st, WNOHANG) == 0; i++) ds4_os_sleep_ms(50);
        if (waitpid(pid, &st, WNOHANG) == 0) {
            kill(pid, SIGKILL);
            while (waitpid(pid, &st, 0) < 0 && errno == EINTR) {}
        }
        b->pid = -1;
    }
    b->owned = false;
#endif
}

#ifndef _WIN32
static bool link_runtime_entry(const char *src, const char *dst) {
    struct stat st;
    if (stat(src, &st) != 0) return true; /* optional asset missing is fine */
    struct stat lst;
    if (lstat(dst, &lst) == 0) {
        if (!S_ISLNK(lst.st_mode)) return true; /* keep real dir/file if user created */
        unlink(dst);
    }
    return symlink(src, dst) == 0;
}
#endif

bool ds4_os_prepare_runtime_root(const char *app_root, const char *data_dir,
                                 char *out, size_t n, char *err, size_t en) {
    if (err && en) err[0] = '\0';
    if (!app_root || !app_root[0] || !out || n == 0) {
        if (err && en) snprintf(err, en, "无效的工作台路径");
        return false;
    }
#ifdef _WIN32
    (void)data_dir;
    return snprintf(out, n, "%s", app_root) < (int)n;
#else
    char canon[DS4_CLIENT_PATH];
    char *rp = realpath(app_root, NULL);
    snprintf(canon, sizeof canon, "%s", rp ? rp : app_root);
    free(rp);
    if (strstr(canon, ".app/Contents/") == NULL && access(canon, W_OK) == 0) {
        return snprintf(out, n, "%s", canon) < (int)n;
    }
    if (!data_dir || !data_dir[0]) {
        if (err && en) snprintf(err, en, "无法定位用户可写运行目录");
        return false;
    }
    char rt[DS4_CLIENT_PATH], gg[DS4_CLIENT_PATH], gt[DS4_CLIENT_PATH];
    if (snprintf(rt, sizeof rt, "%s/runtime", data_dir) >= (int)sizeof rt || !dir_create_one(rt) ||
        snprintf(gg, sizeof gg, "%s/gguf", rt) >= (int)sizeof gg || !dir_create_one(gg) ||
        snprintf(gt, sizeof gt, "%s/gguf-tools", rt) >= (int)sizeof gt || !dir_create_one(gt)) {
        if (err && en) snprintf(err, en, "创建运行目录失败: %s", data_dir);
        return false;
    }
    static const char *const top_items[] = {
        "web", "skills", "metal", "scripts", "ds4-server", "ds4", "ds4-seg", "ds4-phone", "LICENSE", "LICENSE-DeepSeek"
    };
    for (size_t i = 0; i < sizeof top_items / sizeof top_items[0]; i++) {
        char s[DS4_CLIENT_PATH + 32], d[DS4_CLIENT_PATH + 32];
        snprintf(s, sizeof s, "%s/%s", canon, top_items[i]);
        snprintf(d, sizeof d, "%s/%s", rt, top_items[i]);
        if (!link_runtime_entry(s, d)) {
            if (err && en) snprintf(err, en, "链接资源 %s 失败: %s", top_items[i], strerror(errno));
            return false;
        }
    }
    static const char *const gt_items[] = { "scripts", "bench", "data" };
    for (size_t i = 0; i < sizeof gt_items / sizeof gt_items[0]; i++) {
        char s[DS4_CLIENT_PATH + 48], d[DS4_CLIENT_PATH + 48];
        snprintf(s, sizeof s, "%s/gguf-tools/%s", canon, gt_items[i]);
        snprintf(d, sizeof d, "%s/%s", gt, gt_items[i]);
        if (!link_runtime_entry(s, d)) {
            if (err && en) snprintf(err, en, "链接 gguf-tools/%s 失败: %s", gt_items[i], strerror(errno));
            return false;
        }
    }
    return snprintf(out, n, "%s", rt) < (int)n;
#endif
}
