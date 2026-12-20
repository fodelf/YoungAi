#ifdef _WIN32
#include "young_win32_compat.h"
#include <ctype.h>
#include <limits.h>
#include <shlobj.h>

#undef socket
#undef bind
#undef listen
#undef accept
#undef connect
#undef shutdown
#undef getsockopt
#undef setsockopt
#undef getsockname
#undef getpeername
#undef recv
#undef send
#undef open
#undef fopen
#undef close
#undef read
#undef write
#undef pread
#undef poll
#undef fcntl
#undef mkdir
#undef stat
#undef lstat
#undef symlink
#undef readlink
#undef realpath
#undef pipe
#undef flock
#undef localtime_r
#undef gmtime_r
#undef sleep
#undef usleep
#undef nanosleep
#undef sysconf
#undef posix_memalign
#undef mmap
#undef munmap
#undef madvise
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

static volatile long g_wsa_done = 0;
__attribute__((constructor))
static void wsa_ctor(void) {
    if (InterlockedCompareExchange(&g_wsa_done, 1, 0) == 0) {
        WSADATA wd;
        WSAStartup(MAKEWORD(2, 2), &wd);
    }
}
static void ensure_wsa(void) { if (!g_wsa_done) wsa_ctor(); }

static int wsa_to_errno(int we) {
    switch (we) {
    case WSAEWOULDBLOCK: return EAGAIN;
    case WSAEINPROGRESS:
    case WSAEALREADY: return EINPROGRESS;
    case WSAEINTR: return EINTR;
    case WSAECONNREFUSED: return ECONNREFUSED;
    case WSAECONNRESET:
    case WSAECONNABORTED: return ECONNRESET;
    case WSAETIMEDOUT: return ETIMEDOUT;
    case WSAEADDRINUSE: return EADDRINUSE;
    case WSAENOTCONN: return ENOTCONN;
    case WSAEBADF:
    case WSAENOTSOCK: return EBADF;
    default: return EIO;
    }
}

static bool is_sock(int fd) {
    if (fd < 0) return false;
    int ty = 0, tl = (int)sizeof ty;
    return getsockopt((SOCKET)(intptr_t)fd, SOL_SOCKET, SO_TYPE, (char *)&ty, &tl) == 0;
}

int ds4_win_socket(int domain, int type, int protocol) {
    ensure_wsa();
    SOCKET s = socket(domain, type, protocol);
    if (s == INVALID_SOCKET) { errno = wsa_to_errno(WSAGetLastError()); return -1; }
    return (int)s;
}
int ds4_win_bind(int fd, const struct sockaddr *addr, socklen_t len) {
    int r = bind((SOCKET)(intptr_t)fd, addr, len);
    if (r != 0) errno = wsa_to_errno(WSAGetLastError());
    return r;
}
int ds4_win_listen(int fd, int backlog) {
    int r = listen((SOCKET)(intptr_t)fd, backlog);
    if (r != 0) errno = wsa_to_errno(WSAGetLastError());
    return r;
}
int ds4_win_accept(int fd, struct sockaddr *addr, socklen_t *len) {
    SOCKET s = accept((SOCKET)(intptr_t)fd, addr, len);
    if (s == INVALID_SOCKET) { errno = wsa_to_errno(WSAGetLastError()); return -1; }
    return (int)s;
}
int ds4_win_connect(int fd, const struct sockaddr *addr, socklen_t len) {
    int r = connect((SOCKET)(intptr_t)fd, addr, len);
    if (r != 0) {
        int we = WSAGetLastError();
        errno = (we == WSAEWOULDBLOCK) ? EINPROGRESS : wsa_to_errno(we);
    }
    return r;
}
int ds4_win_shutdown(int fd, int how) {
    int r = shutdown((SOCKET)(intptr_t)fd, how);
    if (r != 0) errno = wsa_to_errno(WSAGetLastError());
    return r;
}
int ds4_win_getsockopt(int fd, int level, int opt, void *val, socklen_t *len) {
    int r = getsockopt((SOCKET)(intptr_t)fd, level, opt, (char *)val, len);
    if (r != 0) errno = wsa_to_errno(WSAGetLastError());
    return r;
}
int ds4_win_setsockopt(int fd, int level, int opt, const void *val, socklen_t len) {
    if (level == SOL_SOCKET && (opt == SO_RCVTIMEO || opt == SO_SNDTIMEO) &&
        val && (size_t)len == sizeof(struct timeval)) {
        const struct timeval *tv = (const struct timeval *)val;
        DWORD ms = (DWORD)(tv->tv_sec * 1000L + (tv->tv_usec + 999L) / 1000L);
        int r = setsockopt((SOCKET)(intptr_t)fd, level, opt, (const char *)&ms, (int)sizeof ms);
        if (r != 0) errno = wsa_to_errno(WSAGetLastError());
        return r;
    }
    int r = setsockopt((SOCKET)(intptr_t)fd, level, opt, (const char *)val, len);
    if (r != 0) errno = wsa_to_errno(WSAGetLastError());
    return r;
}
int ds4_win_getsockname(int fd, struct sockaddr *addr, socklen_t *len) {
    int r = getsockname((SOCKET)(intptr_t)fd, addr, len);
    if (r != 0) errno = wsa_to_errno(WSAGetLastError());
    return r;
}
int ds4_win_getpeername(int fd, struct sockaddr *addr, socklen_t *len) {
    int r = getpeername((SOCKET)(intptr_t)fd, addr, len);
    if (r != 0) errno = wsa_to_errno(WSAGetLastError());
    return r;
}
ssize_t ds4_win_recv(int fd, void *buf, size_t len, int flags) {
    int r = recv((SOCKET)(intptr_t)fd, (char *)buf, len > INT_MAX ? INT_MAX : (int)len, flags);
    if (r < 0) errno = wsa_to_errno(WSAGetLastError());
    return (ssize_t)r;
}
ssize_t ds4_win_send(int fd, const void *buf, size_t len, int flags) {
    int r = send((SOCKET)(intptr_t)fd, (const char *)buf, len > INT_MAX ? INT_MAX : (int)len, flags);
    if (r < 0) errno = wsa_to_errno(WSAGetLastError());
    return (ssize_t)r;
}

static bool u8_to_w(const char *s, wchar_t *w, int wn) {
    return s && MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, s, -1, w, wn) > 0;
}
static void fill_random(void *buf, size_t len) {
    typedef BOOLEAN (WINAPI *rtl_rng_fn)(PVOID, ULONG);
    HMODULE adv = GetModuleHandleA("advapi32.dll");
    if (!adv) adv = LoadLibraryA("advapi32.dll");
    rtl_rng_fn fn = adv ? (rtl_rng_fn)(void *)GetProcAddress(adv, "SystemFunction036") : NULL;
    if (fn && fn(buf, (ULONG)len)) return;
    uint64_t x = (uint64_t)GetTickCount64() ^ ((uint64_t)GetCurrentProcessId() << 16);
    uint8_t *p = (uint8_t *)buf;
    for (size_t i = 0; i < len; i++) { x = x * 6364136223846793005ULL + 1442695040888963407ULL; p[i] = (uint8_t)(x >> 56); }
}
static int open_urandom_fd(void) {
    int pf[2];
    if (_pipe(pf, 256, _O_BINARY) != 0) return -1;
    uint8_t rnd[64];
    fill_random(rnd, sizeof rnd);
    (void)_write(pf[1], rnd, sizeof rnd);
    _close(pf[1]);
    return pf[0];
}
int ds4_win_open(const char *path, int flags, ...) {
    int mode = 0;
    if (flags & _O_CREAT) {
        va_list ap; va_start(ap, flags); mode = va_arg(ap, int); va_end(ap);
    }
    if (!path) { errno = EINVAL; return -1; }
    if (!strcmp(path, "/dev/null")) path = "NUL";
    else if (!strcmp(path, "/dev/urandom") || !strcmp(path, "/dev/random")) return open_urandom_fd();
    wchar_t wpath[4096];
    int wf = flags | _O_BINARY;
    int pm = (mode & 0400 ? _S_IREAD : 0) | (mode & 0200 ? _S_IWRITE : 0);
    if ((wf & _O_CREAT) && !pm) pm = _S_IREAD | _S_IWRITE;
    if (u8_to_w(path, wpath, 4096)) {
        int fd = _wopen(wpath, wf, pm);
        if (fd >= 0) return fd;
    }
    return _open(path, wf, pm);
}
FILE *ds4_win_fopen(const char *path, const char *mode) {
    if (!path || !mode) { errno = EINVAL; return NULL; }
    if (!strcmp(path, "/dev/null")) path = "NUL";
    else if (!strcmp(path, "/dev/urandom") || !strcmp(path, "/dev/random")) {
        int fd = open_urandom_fd();
        if (fd < 0) return NULL;
        FILE *f = _fdopen(fd, mode);
        if (!f) _close(fd);
        return f;
    }
    wchar_t wp[4096], wm[32];
    if (u8_to_w(path, wp, 4096) && u8_to_w(mode, wm, 32)) {
        FILE *f = _wfopen(wp, wm);
        if (f) return f;
    }
    return fopen(path, mode);
}
int ds4_win_close(int fd) {
    if (is_sock(fd)) {
        int r = closesocket((SOCKET)(intptr_t)fd);
        if (r != 0) errno = wsa_to_errno(WSAGetLastError());
        return r;
    }
    return _close(fd);
}
ssize_t ds4_win_read(int fd, void *buf, size_t len) {
    if (is_sock(fd)) return ds4_win_recv(fd, buf, len, 0);
    return (ssize_t)_read(fd, buf, len > INT_MAX ? INT_MAX : (unsigned)len);
}
ssize_t ds4_win_write(int fd, const void *buf, size_t len) {
    if (is_sock(fd)) return ds4_win_send(fd, buf, len, 0);
    return (ssize_t)_write(fd, buf, len > INT_MAX ? INT_MAX : (unsigned)len);
}
ssize_t ds4_win_pread(int fd, void *buf, size_t len, off_t off) {
    HANDLE h = (HANDLE)_get_osfhandle(fd);
    if (h == INVALID_HANDLE_VALUE) { errno = EBADF; return -1; }
    OVERLAPPED ov; memset(&ov, 0, sizeof ov);
    uint64_t uoff = (uint64_t)off;
    ov.Offset = (DWORD)(uoff & 0xffffffffULL);
    ov.OffsetHigh = (DWORD)(uoff >> 32);
    DWORD nr = 0;
    if (!ReadFile(h, buf, len > ULONG_MAX ? ULONG_MAX : (DWORD)len, &nr, &ov)) {
        if (GetLastError() == ERROR_HANDLE_EOF) return 0;
        errno = EIO; return -1;
    }
    return (ssize_t)nr;
}

int ds4_win_poll(struct pollfd *fds, nfds_t nfds, int timeout_ms) {
    if (!fds || nfds == 0) { Sleep(timeout_ms > 0 ? (DWORD)timeout_ms : 0); return 0; }
    bool any_sock = false;
    for (nfds_t i = 0; i < nfds; i++) {
        fds[i].revents = 0;
        if (fds[i].fd != INVALID_SOCKET && (int)fds[i].fd >= 0 && is_sock((int)fds[i].fd)) any_sock = true;
    }
    if (any_sock) {
        int r = WSAPoll(fds, (ULONG)nfds, timeout_ms);
        if (r < 0) errno = wsa_to_errno(WSAGetLastError());
        return r;
    }
    /* Pipe / CRT fallback */
    ULONGLONG start = GetTickCount64();
    for (;;) {
        int ready = 0;
        for (nfds_t i = 0; i < nfds; i++) {
            if (fds[i].fd == INVALID_SOCKET || (int)fds[i].fd < 0) continue;
            HANDLE h = (HANDLE)_get_osfhandle((int)fds[i].fd);
            DWORD avail = 0;
            if (GetFileType(h) == FILE_TYPE_PIPE) {
                if (fds[i].events & POLLIN) {
                    if (!PeekNamedPipe(h, NULL, 0, NULL, &avail, NULL)) { fds[i].revents = POLLHUP; ready++; }
                    else if (avail > 0) { fds[i].revents = POLLIN; ready++; }
                } else if (fds[i].events & POLLOUT) { fds[i].revents = POLLOUT; ready++; }
            } else {
                fds[i].revents = (short)(fds[i].events & (POLLIN | POLLOUT));
                if (fds[i].revents) ready++;
            }
        }
        if (ready > 0 || timeout_ms == 0) return ready;
        if (timeout_ms > 0 && (int)(GetTickCount64() - start) >= timeout_ms) return 0;
        Sleep(10);
    }
}

int ds4_win_fcntl(int fd, int cmd, ...) {
    va_list ap; va_start(ap, cmd);
    long arg = (cmd == F_SETFD || cmd == F_SETFL) ? va_arg(ap, long) : 0;
    va_end(ap);
    if (cmd == F_GETFD || cmd == F_SETFD || cmd == F_GETFL) return 0;
    if (cmd == F_SETFL && is_sock(fd)) {
        u_long nb = (arg & O_NONBLOCK) ? 1UL : 0UL;
        return ioctlsocket((SOCKET)(intptr_t)fd, FIONBIO, &nb) == 0 ? 0 : -1;
    }
    return 0;
}
int ds4_win_mkdir(const char *path) {
    wchar_t w[4096];
    if (u8_to_w(path, w, 4096)) return _wmkdir(w);
    return _mkdir(path);
}
static time_t ft_to_unix(FILETIME ft) {
    ULARGE_INTEGER ui;
    ui.LowPart = ft.dwLowDateTime;
    ui.HighPart = ft.dwHighDateTime;
    return (time_t)((ui.QuadPart - 116444736000000000ULL) / 10000000ULL);
}
int ds4_win_stat(const char *path, struct stat *st) {
    if (!path || !st) { errno = EINVAL; return -1; }
    wchar_t wp[4096];
    WIN32_FILE_ATTRIBUTE_DATA fa;
    if (u8_to_w(path, wp, 4096) && GetFileAttributesExW(wp, GetFileExInfoStandard, &fa)) {
        memset(st, 0, sizeof *st);
        const bool is_dir = (fa.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) != 0;
        const bool ro = (fa.dwFileAttributes & FILE_ATTRIBUTE_READONLY) != 0;
        st->st_mode = (is_dir ? _S_IFDIR : _S_IFREG) | 0444 | (ro ? 0 : 0222);
        st->st_nlink = 1;
        st->st_size = (off_t)(((uint64_t)fa.nFileSizeHigh << 32) | fa.nFileSizeLow);
        st->st_atime = ft_to_unix(fa.ftLastAccessTime);
        st->st_mtime = ft_to_unix(fa.ftLastWriteTime);
        st->st_ctime = ft_to_unix(fa.ftCreationTime);
        return 0;
    }
    return stat(path, st);
}
int ds4_win_lstat(const char *path, struct stat *st) { return ds4_win_stat(path, st); }
int ds4_win_symlink(const char *target, const char *linkpath) {
    (void)target; (void)linkpath; errno = ENOSYS; return -1;
}
ssize_t ds4_win_readlink(const char *path, char *buf, size_t bufsiz) {
    (void)path; (void)buf; (void)bufsiz; errno = EINVAL; return -1;
}
char *ds4_win_realpath(const char *path, char *resolved) {
    if (!path) return NULL;
    char *out = resolved ? resolved : malloc(MAX_PATH);
    if (!out) return NULL;
    if (!_fullpath(out, path, MAX_PATH)) { if (!resolved) free(out); return NULL; }
    if (GetFileAttributesA(out) == INVALID_FILE_ATTRIBUTES) {
        if (!resolved) free(out);
        errno = ENOENT;
        return NULL;
    }
    return out;
}
int ds4_win_pipe(int fds[2]) { return _pipe(fds, 65536, _O_BINARY); }
int ds4_win_flock(int fd, int op) {
    HANDLE h = (HANDLE)_get_osfhandle(fd);
    if (h == INVALID_HANDLE_VALUE) { errno = EBADF; return -1; }
    OVERLAPPED ov; memset(&ov, 0, sizeof ov);
    if (op & LOCK_UN) return UnlockFileEx(h, 0, 1, 0, &ov) ? 0 : -1;
    DWORD fl = ((op & LOCK_EX) ? LOCKFILE_EXCLUSIVE_LOCK : 0) | ((op & LOCK_NB) ? LOCKFILE_FAIL_IMMEDIATELY : 0);
    return LockFileEx(h, fl, 0, 1, 0, &ov) ? 0 : -1;
}

typedef struct { void *addr; HANDLE map; bool is_valloc; } win_map_ent;
static CRITICAL_SECTION g_map_cs;
static volatile long g_map_init = 0;
static win_map_ent g_maps[256];
static void map_lock(void) {
    if (InterlockedCompareExchange(&g_map_init, 1, 0) == 0) InitializeCriticalSection(&g_map_cs);
    EnterCriticalSection(&g_map_cs);
}
void *ds4_win_mmap(void *addr, size_t len, int prot, int flags, int fd, off_t off) {
    (void)addr;
    if (len == 0) { errno = EINVAL; return MAP_FAILED; }
    if ((flags & MAP_ANON) || fd < 0) {
        DWORD fl = (prot & PROT_WRITE) ? PAGE_READWRITE : PAGE_READONLY;
        void *p = VirtualAlloc(NULL, len, MEM_COMMIT | MEM_RESERVE, fl);
        if (!p) { errno = ENOMEM; return MAP_FAILED; }
        map_lock();
        for (size_t i = 0; i < 256; i++) if (!g_maps[i].addr) { g_maps[i] = (win_map_ent){ p, NULL, true }; break; }
        LeaveCriticalSection(&g_map_cs);
        return p;
    }
    HANDLE fh = (HANDLE)_get_osfhandle(fd);
    if (fh == INVALID_HANDLE_VALUE) { errno = EBADF; return MAP_FAILED; }
    DWORD fl = (prot & PROT_WRITE) ? PAGE_READWRITE : PAGE_READONLY;
    DWORD acc = (prot & PROT_WRITE) ? FILE_MAP_WRITE : FILE_MAP_READ;
    if ((flags & MAP_PRIVATE) && !(prot & PROT_WRITE)) { acc = FILE_MAP_COPY; fl = PAGE_WRITECOPY; }
    HANDLE mh = CreateFileMappingW(fh, NULL, fl, 0, 0, NULL);
    if (!mh) { errno = EACCES; return MAP_FAILED; }
    uint64_t uoff = (uint64_t)off;
    void *p = MapViewOfFile(mh, acc, (DWORD)(uoff >> 32), (DWORD)(uoff & 0xffffffffULL), len);
    if (!p) { CloseHandle(mh); errno = ENOMEM; return MAP_FAILED; }
    map_lock();
    for (size_t i = 0; i < 256; i++) if (!g_maps[i].addr) { g_maps[i] = (win_map_ent){ p, mh, false }; break; }
    LeaveCriticalSection(&g_map_cs);
    return p;
}
int ds4_win_munmap(void *addr, size_t len) {
    (void)len;
    if (!addr || addr == MAP_FAILED) return -1;
    HANDLE mh = NULL; bool va = false;
    map_lock();
    for (size_t i = 0; i < 256; i++) {
        if (g_maps[i].addr == addr) { mh = g_maps[i].map; va = g_maps[i].is_valloc; g_maps[i].addr = NULL; break; }
    }
    LeaveCriticalSection(&g_map_cs);
    if (va) return VirtualFree(addr, 0, MEM_RELEASE) ? 0 : -1;
    BOOL ok = UnmapViewOfFile(addr);
    if (mh) CloseHandle(mh);
    return ok ? 0 : -1;
}
int ds4_win_madvise(void *addr, size_t len, int advice) { (void)addr; (void)len; (void)advice; return 0; }
static int p_int(const char **s, int w, int *out) {
    int v = 0, n = 0;
    while (n < w && **s >= '0' && **s <= '9') { v = v * 10 + (**s - '0'); (*s)++; n++; }
    if (n == 0) return 0;
    *out = v; return 1;
}
char *ds4_win_strptime(const char *s, const char *fmt, struct tm *tm) {
    static const char *const mon[] = {"Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"};
    if (!s || !fmt || !tm) return NULL;
    for (const char *f = fmt; *f; f++) {
        if (*f == ' ' || *f == '\t') { while (*s == ' ' || *s == '\t') s++; continue; }
        if (*f != '%') { if (*s != *f) return NULL; s++; continue; }
        f++;
        int v = 0;
        if (*f == 'Y') { if (!p_int(&s, 4, &v)) return NULL; tm->tm_year = v - 1900; }
        else if (*f == 'm') { if (!p_int(&s, 2, &v)) return NULL; tm->tm_mon = v - 1; }
        else if (*f == 'd') { if (!p_int(&s, 2, &v)) return NULL; tm->tm_mday = v; }
        else if (*f == 'H') { if (!p_int(&s, 2, &v)) return NULL; tm->tm_hour = v; }
        else if (*f == 'M') { if (!p_int(&s, 2, &v)) return NULL; tm->tm_min = v; }
        else if (*f == 'S') { if (!p_int(&s, 2, &v)) return NULL; tm->tm_sec = v; }
        else if (*f == 'b' || *f == 'B') {
            int ok = 0;
            for (int i = 0; i < 12; i++) if (!strncasecmp(s, mon[i], 3)) { tm->tm_mon = i; s += 3; ok = 1; break; }
            if (!ok) return NULL;
        } else if (*f == 'Z') {
            if (!strncmp(s, "GMT", 3) || !strncmp(s, "UTC", 3)) s += 3;
            else if (*s == 'Z') s++;
        } else if (*f == 'T') {
            if (!(s = ds4_win_strptime(s, "%H:%M:%S", tm))) return NULL;
        } else if (*f == '%') { if (*s != '%') return NULL; s++; }
    }
    return (char *)s;
}
int ds4_win_socketpair(int domain, int type, int proto, int sv[2]) {
    (void)domain; (void)proto;
    if (!sv) { errno = EINVAL; return -1; }
    int lst = ds4_win_socket(AF_INET, type, 0);
    if (lst < 0) return -1;
    struct sockaddr_in a; memset(&a, 0, sizeof a);
    a.sin_family = AF_INET; a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    socklen_t alen = sizeof a;
    if (ds4_win_bind(lst, (struct sockaddr *)&a, alen) != 0 || ds4_win_listen(lst, 1) != 0 ||
        ds4_win_getsockname(lst, (struct sockaddr *)&a, &alen) != 0) { ds4_win_close(lst); return -1; }
    int c = ds4_win_socket(AF_INET, type, 0);
    if (c < 0 || ds4_win_connect(c, (struct sockaddr *)&a, alen) != 0) {
        if (c >= 0) ds4_win_close(c);
        ds4_win_close(lst); return -1;
    }
    int acc = ds4_win_accept(lst, NULL, NULL);
    ds4_win_close(lst);
    if (acc < 0) { ds4_win_close(c); return -1; }
    sv[0] = acc; sv[1] = c;
    return 0;
}
#endif /* _WIN32 */
