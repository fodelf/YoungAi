#ifdef _WIN32
#include "young_win32_compat.h"
#include <ctype.h>
#include <shlobj.h>

#undef open
#undef fopen
#undef close
#undef read
#undef write
#undef pipe
#undef localtime_r
#undef gmtime_r
#undef sleep
#undef usleep
#undef nanosleep
#undef sysconf
#undef posix_memalign
#undef getpwuid
#undef getuid
#undef dlopen
#undef dlsym
#undef dlclose
#undef dlerror
#undef strndup
#undef strcasestr
#undef memmem
#undef getline
#undef dprintf
#undef setenv
#undef unsetenv

struct tm *ds4_win_localtime_r(const time_t *t, struct tm *out) {
    struct tm *r = localtime(t);
    if (r && out) *out = *r;
    return r ? out : NULL;
}
struct tm *ds4_win_gmtime_r(const time_t *t, struct tm *out) {
    struct tm *r = gmtime(t);
    if (r && out) *out = *r;
    return r ? out : NULL;
}
unsigned ds4_win_sleep(unsigned sec) { Sleep(sec * 1000U); return 0; }
int ds4_win_usleep(unsigned usec) {
    DWORD ms = (usec + 999U) / 1000U;
    Sleep(ms > 0 ? ms : (usec ? 1U : 0U));
    return 0;
}
int ds4_win_nanosleep(const struct timespec *req, struct timespec *rem) {
    (void)rem;
    if (!req) return 0;
    DWORD ms = (DWORD)(req->tv_sec * 1000LL + (req->tv_nsec + 999999LL) / 1000000LL);
    Sleep(ms);
    return 0;
}
long ds4_win_sysconf(int name) {
    SYSTEM_INFO si; GetSystemInfo(&si);
    MEMORYSTATUSEX ms; ms.dwLength = sizeof ms; GlobalMemoryStatusEx(&ms);
    if (name == _SC_PAGESIZE) return (long)si.dwPageSize;
    if (name == _SC_NPROCESSORS_ONLN) return (long)si.dwNumberOfProcessors;
    if (name == _SC_PHYS_PAGES) return (long)(ms.ullTotalPhys / (si.dwPageSize ? si.dwPageSize : 4096));
    if (name == _SC_OPEN_MAX) return 1024;
    return -1;
}
int ds4_win_posix_memalign(void **memptr, size_t align, size_t size) {
    void *p = _aligned_malloc(size ? size : 1, align);
    if (!p) return ENOMEM;
    *memptr = p;
    return 0;
}
struct passwd *ds4_win_getpwuid(uid_t uid) {
    (void)uid;
    static char home_u8[MAX_PATH * 3] = ".";
    static char name_u8[128] = "user";
    static char shell_u8[] = "cmd.exe";
    static struct passwd pw = { name_u8, home_u8, shell_u8 };
    static volatile long done = 0;
    if (InterlockedCompareExchange(&done, 1, 0) == 0) {
        wchar_t wh[MAX_PATH];
        if (SHGetFolderPathW(NULL, CSIDL_PROFILE, NULL, 0, wh) == S_OK) {
            WideCharToMultiByte(CP_UTF8, 0, wh, -1, home_u8, sizeof home_u8, NULL, NULL);
        }
        wchar_t wu[128]; DWORD wun = 128;
        if (GetUserNameW(wu, &wun)) {
            WideCharToMultiByte(CP_UTF8, 0, wu, -1, name_u8, sizeof name_u8, NULL, NULL);
        }
    }
    return &pw;
}
uid_t ds4_win_getuid(void) { return 1000; }

void *ds4_win_dlopen(const char *file, int mode) { (void)mode; return (void *)LoadLibraryA(file); }
void *ds4_win_dlsym(void *h, const char *sym) { return (void *)GetProcAddress((HMODULE)h, sym); }
int ds4_win_dlclose(void *h) { return FreeLibrary((HMODULE)h) ? 0 : -1; }
const char *ds4_win_dlerror(void) { return "win32 dlerror"; }

char *ds4_win_strndup(const char *s, size_t n) {
    size_t l = 0; while (l < n && s[l]) l++;
    char *r = malloc(l + 1);
    if (r) { memcpy(r, s, l); r[l] = '\0'; }
    return r;
}
char *ds4_win_strcasestr(const char *hay, const char *needle) {
    if (!*needle) return (char *)hay;
    size_t nl = strlen(needle);
    for (; *hay; hay++) if (_strnicmp(hay, needle, nl) == 0) return (char *)hay;
    return NULL;
}
void *ds4_win_memmem(const void *hay, size_t hl, const void *needle, size_t nl) {
    if (nl == 0) return (void *)hay;
    if (hl < nl) return NULL;
    const unsigned char *h = (const unsigned char *)hay;
    for (size_t i = 0; i <= hl - nl; i++) {
        if (memcmp(h + i, needle, nl) == 0) return (void *)(h + i);
    }
    return NULL;
}
ssize_t ds4_win_getline(char **lineptr, size_t *n, FILE *stream) {
    if (!lineptr || !n || !stream) return -1;
    if (!*lineptr || *n < 128) {
        size_t ns = 256; char *p = realloc(*lineptr, ns);
        if (!p) return -1;
        *lineptr = p; *n = ns;
    }
    size_t len = 0; int c;
    while ((c = fgetc(stream)) != EOF) {
        if (len + 2 > *n) {
            size_t ns = (*n) * 2; char *p = realloc(*lineptr, ns);
            if (!p) return -1;
            *lineptr = p; *n = ns;
        }
        (*lineptr)[len++] = (char)c;
        if (c == '\n') break;
    }
    if (len == 0) return -1;
    (*lineptr)[len] = '\0';
    return (ssize_t)len;
}
int ds4_win_dprintf(int fd, const char *fmt, ...) {
    char buf[4096];
    va_list ap; va_start(ap, fmt);
    int r = vsnprintf(buf, sizeof buf, fmt, ap);
    va_end(ap);
    if (r > 0) (void)_write(fd, buf, (unsigned)(r < (int)sizeof buf ? r : (int)sizeof buf - 1));
    return r;
}
int ds4_win_setenv(const char *k, const char *v, int overwrite) {
    if (!overwrite && getenv(k)) return 0;
    return _putenv_s(k, v ? v : "") == 0 ? 0 : -1;
}
int ds4_win_unsetenv(const char *k) { return _putenv_s(k, "") == 0 ? 0 : -1; }

static wchar_t *u8_alloc_w(const char *s) {
    if (!s) return NULL;
    int n = MultiByteToWideChar(CP_UTF8, 0, s, -1, NULL, 0);
    wchar_t *w = n > 0 ? calloc((size_t)n, sizeof(wchar_t)) : NULL;
    if (w) MultiByteToWideChar(CP_UTF8, 0, s, -1, w, n);
    return w;
}
static void append_quoted_w(wchar_t **buf, size_t *len, size_t *cap, const wchar_t *arg) {
    bool need_q = !arg[0] || wcspbrk(arg, L" \t\n\v\"") != NULL;
    size_t add = wcslen(arg) * 2 + 4;
    if (*len + add >= *cap) {
        size_t nc = (*cap ? *cap * 2 : 512) + add;
        wchar_t *nb = realloc(*buf, nc * sizeof(wchar_t));
        if (!nb) return;
        *buf = nb; *cap = nc;
    }
    if (*len > 0) (*buf)[(*len)++] = L' ';
    if (need_q) (*buf)[(*len)++] = L'"';
    for (const wchar_t *p = arg; *p; p++) {
        size_t bs = 0;
        while (*p == L'\\') { bs++; p++; }
        if (!*p) { for (size_t k = 0; k < (need_q ? bs * 2 : bs); k++) (*buf)[(*len)++] = L'\\'; break; }
        if (*p == L'"') { for (size_t k = 0; k < bs * 2 + 1; k++) (*buf)[(*len)++] = L'\\'; (*buf)[(*len)++] = L'"'; }
        else { for (size_t k = 0; k < bs; k++) (*buf)[(*len)++] = L'\\'; (*buf)[(*len)++] = *p; }
    }
    if (need_q) (*buf)[(*len)++] = L'"';
    (*buf)[*len] = L'\0';
}
static wchar_t *build_cmdline(const char *const argv[]) {
    wchar_t *cmd = NULL; size_t len = 0, cap = 0;
    for (int i = 0; argv[i]; i++) {
        wchar_t *wa = u8_alloc_w(argv[i]);
        if (wa) { append_quoted_w(&cmd, &len, &cap, wa); free(wa); }
    }
    return cmd;
}
static wchar_t *resolve_exe_w(const char *prog) {
    wchar_t *wp = u8_alloc_w(prog);
    if (!wp) return NULL;
    if (wcschr(wp, L'\\') || wcschr(wp, L'/')) return wp;
    wchar_t found[MAX_PATH];
    if (SearchPathW(NULL, wp, L".exe", MAX_PATH, found, NULL) > 0) { free(wp); return _wcsdup(found); }
    return wp;
}

long ds4_win_spawn_log(const char *const argv[], const char *cwd, const char *log_path,
                       bool append, bool detach, const char *const extra_env[]) {
    (void)extra_env;
    if (!argv || !argv[0]) return -1;
    wchar_t *wcmd = build_cmdline(argv), *wexe = resolve_exe_w(argv[0]);
    wchar_t *wcwd = cwd ? u8_alloc_w(cwd) : NULL;
    wchar_t *wlog = log_path ? u8_alloc_w(log_path) : NULL;
    SECURITY_ATTRIBUTES sa = { sizeof sa, NULL, TRUE };
    HANDLE hlog = CreateFileW(wlog ? wlog : L"NUL", append ? FILE_APPEND_DATA : GENERIC_WRITE,
                              FILE_SHARE_READ | FILE_SHARE_WRITE, &sa,
                              append ? OPEN_ALWAYS : CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, NULL);
    HANDLE hnul = CreateFileW(L"NUL", GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, &sa, OPEN_EXISTING, 0, NULL);
    STARTUPINFOW si; PROCESS_INFORMATION pi;
    memset(&si, 0, sizeof si); memset(&pi, 0, sizeof pi);
    si.cb = sizeof si; si.dwFlags = STARTF_USESTDHANDLES;
    si.hStdInput = hnul; si.hStdOutput = hlog; si.hStdError = hlog;
    DWORD cf = CREATE_NO_WINDOW | (detach ? CREATE_NEW_PROCESS_GROUP : 0);
    BOOL ok = CreateProcessW(wexe, wcmd, NULL, NULL, TRUE, cf, NULL, wcwd, &si, &pi);
    if (hlog != INVALID_HANDLE_VALUE) CloseHandle(hlog);
    if (hnul != INVALID_HANDLE_VALUE) CloseHandle(hnul);
    free(wcmd); free(wexe); free(wcwd); free(wlog);
    if (!ok) return -1;
    long pid = (long)pi.dwProcessId;
    CloseHandle(pi.hThread); CloseHandle(pi.hProcess);
    return pid;
}

struct win_in_arg { HANDLE h; const char *buf; size_t len; };
static DWORD WINAPI win_in_writer(LPVOID p) {
    struct win_in_arg *a = (struct win_in_arg *)p;
    size_t off = 0;
    while (off < a->len) {
        DWORD chunk = (a->len - off > 65536) ? 65536 : (DWORD)(a->len - off);
        DWORD nw = 0;
        if (!WriteFile(a->h, a->buf + off, chunk, &nw, NULL) || nw == 0) break;
        off += nw;
    }
    CloseHandle(a->h);
    free(a);
    return 0;
}

int ds4_win_exec_capture(const char *const argv[], const char *cwd, const char *in, size_t in_len,
                         char **out_buf, size_t *out_len, size_t max_out, int timeout_s,
                         const char *const extra_env[]) {
    (void)extra_env;
    if (out_buf) *out_buf = NULL;
    if (out_len) *out_len = 0;
    if (!argv || !argv[0]) return -1;
    SECURITY_ATTRIBUTES sa = { sizeof sa, NULL, TRUE };
    HANDLE rp = NULL, wp = NULL, in_rp = NULL, in_wp = NULL;
    if (!CreatePipe(&rp, &wp, &sa, 0)) return -1;
    SetHandleInformation(rp, HANDLE_FLAG_INHERIT, 0);
    if (in && in_len > 0) {
        if (!CreatePipe(&in_rp, &in_wp, &sa, 0)) { CloseHandle(rp); CloseHandle(wp); return -1; }
        SetHandleInformation(in_wp, HANDLE_FLAG_INHERIT, 0);
    } else {
        in_rp = CreateFileW(L"NUL", GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, &sa, OPEN_EXISTING, 0, NULL);
    }
    wchar_t *wcmd = build_cmdline(argv), *wexe = resolve_exe_w(argv[0]);
    wchar_t *wcwd = cwd ? u8_alloc_w(cwd) : NULL;
    STARTUPINFOW si; PROCESS_INFORMATION pi;
    memset(&si, 0, sizeof si); memset(&pi, 0, sizeof pi);
    si.cb = sizeof si; si.dwFlags = STARTF_USESTDHANDLES;
    si.hStdInput = in_rp; si.hStdOutput = wp; si.hStdError = wp;
    BOOL ok = CreateProcessW(wexe, wcmd, NULL, NULL, TRUE, CREATE_NO_WINDOW, NULL, wcwd, &si, &pi);
    CloseHandle(wp); if (in_rp != INVALID_HANDLE_VALUE) CloseHandle(in_rp);
    free(wcmd); free(wexe); free(wcwd);
    if (!ok) { if (in_wp) CloseHandle(in_wp); CloseHandle(rp); return 127; }
    if (in_wp) {
        struct win_in_arg *wa = malloc(sizeof *wa);
        HANDLE wt = wa ? CreateThread(NULL, 0, win_in_writer, (wa->h = in_wp, wa->buf = in, wa->len = in_len, wa), 0, NULL) : NULL;
        if (wt) CloseHandle(wt);
        else { free(wa); CloseHandle(in_wp); }
    }
    size_t cap = 4096, len = 0; char *buf = malloc(cap);
    ULONGLONG dl = timeout_s > 0 ? GetTickCount64() + (ULONGLONG)timeout_s * 1000ULL : ~0ULL;
    bool timed_out = false;
    for (;;) {
        DWORD avail = 0;
        if (PeekNamedPipe(rp, NULL, 0, NULL, &avail, NULL) && avail > 0) {
            char tmp[8192]; DWORD nr = 0;
            if (!ReadFile(rp, tmp, sizeof tmp, &nr, NULL) || nr == 0) break;
            if (buf && len < max_out) {
                if (len + nr + 1 > cap) {
                    size_t nc = cap * 2 + nr + 1; char *nb = realloc(buf, nc);
                    if (nb) { buf = nb; cap = nc; }
                }
                if (len + nr + 1 <= cap) { memcpy(buf + len, tmp, nr); len += nr; }
            }
        } else {
            if (WaitForSingleObject(pi.hProcess, 20) == WAIT_OBJECT_0) {
                while (PeekNamedPipe(rp, NULL, 0, NULL, &avail, NULL) && avail > 0) {
                    char tmp[8192]; DWORD nr = 0;
                    if (!ReadFile(rp, tmp, sizeof tmp, &nr, NULL) || nr == 0) break;
                    if (buf && len < max_out && len + nr + 1 <= cap) { memcpy(buf + len, tmp, nr); len += nr; }
                }
                break;
            }
            if (GetTickCount64() >= dl) { TerminateProcess(pi.hProcess, 1); timed_out = true; break; }
        }
    }
    DWORD ec = 0;
    WaitForSingleObject(pi.hProcess, 2000);
    GetExitCodeProcess(pi.hProcess, &ec);
    CloseHandle(pi.hThread); CloseHandle(pi.hProcess); CloseHandle(rp);
    if (buf) { buf[len] = '\0'; if (out_buf) *out_buf = buf; else free(buf); if (out_len) *out_len = len; }
    return timed_out ? -2 : (int)ec;
}

bool ds4_win_kill_pid(long pid) {
    if (pid <= 0) return false;
    HANDLE h = OpenProcess(PROCESS_TERMINATE, FALSE, (DWORD)pid);
    if (!h) return false;
    BOOL ok = TerminateProcess(h, 15);
    CloseHandle(h);
    return ok != FALSE;
}
int ds4_win_wait_pid(long pid, int timeout_ms, bool *exited) {
    if (exited) *exited = false;
    if (pid <= 0) { if (exited) *exited = true; return -1; }
    HANDLE h = OpenProcess(SYNCHRONIZE | PROCESS_QUERY_LIMITED_INFORMATION, FALSE, (DWORD)pid);
    if (!h) { if (exited) *exited = true; return 0; }
    DWORD r = WaitForSingleObject(h, timeout_ms < 0 ? INFINITE : (DWORD)timeout_ms);
    int ec = 0;
    if (r == WAIT_OBJECT_0) {
        DWORD dec = 0;
        if (GetExitCodeProcess(h, &dec)) ec = (int)dec;
        if (exited) *exited = true;
    }
    CloseHandle(h);
    return ec;
}
bool ds4_win_pid_alive(long pid) {
    if (pid <= 0) return false;
    HANDLE h = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, FALSE, (DWORD)pid);
    if (!h) return false;
    DWORD ec = 0;
    bool alive = GetExitCodeProcess(h, &ec) && ec == STILL_ACTIVE;
    CloseHandle(h);
    return alive;
}
long ds4_win_mem_avail_mb(void) {
    MEMORYSTATUSEX ms; ms.dwLength = sizeof ms;
    return GlobalMemoryStatusEx(&ms) ? (long)(ms.ullAvailPhys >> 20) : -1;
}
long ds4_win_mem_total_mb(void) {
    MEMORYSTATUSEX ms; ms.dwLength = sizeof ms;
    return GlobalMemoryStatusEx(&ms) ? (long)(ms.ullTotalPhys >> 20) : -1;
}
#endif /* _WIN32 */
