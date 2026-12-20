#ifndef DS4_WIN32_COMPAT_H
#define DS4_WIN32_COMPAT_H
#ifdef _WIN32

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef _WIN32_WINNT
#define _WIN32_WINNT 0x0A00
#endif

#include <winsock2.h>
#include <ws2tcpip.h>
#include <windows.h>
#include <direct.h>
#include <errno.h>
#include <fcntl.h>
#include <io.h>
#include <process.h>
#include <signal.h>
#include <stdarg.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <time.h>
#include <unistd.h>

#undef ERROR
#undef interface
#undef near
#undef far
#undef DELETE
#undef IN
#undef OUT

typedef int socklen_t;
typedef unsigned long nfds_t;
#ifndef _UID_T_DEFINED
typedef int uid_t;
typedef int gid_t;
#endif

struct passwd {
    char *pw_name;
    char *pw_dir;
    char *pw_shell;
};

#ifndef MSG_NOSIGNAL
#define MSG_NOSIGNAL 0
#endif
#ifndef MSG_DONTWAIT
#define MSG_DONTWAIT 0
#endif
#ifndef SHUT_RD
#define SHUT_RD SD_RECEIVE
#define SHUT_WR SD_SEND
#define SHUT_RDWR SD_BOTH
#endif
#ifndef SO_REUSEPORT
#define SO_REUSEPORT SO_REUSEADDR
#endif
#ifndef PROT_READ
#define PROT_READ 1
#define PROT_WRITE 2
#define PROT_EXEC 4
#endif
#ifndef MAP_SHARED
#define MAP_SHARED 1
#define MAP_PRIVATE 2
#define MAP_ANONYMOUS 0x20
#define MAP_ANON 0x20
#define MAP_FAILED ((void *)-1)
#endif
#ifndef MADV_NORMAL
#define MADV_NORMAL 0
#define MADV_RANDOM 1
#define MADV_SEQUENTIAL 2
#define MADV_WILLNEED 3
#define MADV_DONTNEED 4
#endif
#ifndef F_GETFD
#define F_GETFD 1
#define F_SETFD 2
#define F_GETFL 3
#define F_SETFL 4
#define FD_CLOEXEC 1
#define O_NONBLOCK 0x4000
#define O_CLOEXEC 0
#define O_NOFOLLOW 0
#define O_DIRECT 0
#endif
#ifndef WNOHANG
#define WNOHANG 1
#define WIFEXITED(s) (((s) & 0x7f) == 0)
#define WEXITSTATUS(s) (((s) >> 8) & 0xff)
#define WIFSIGNALED(s) (((s) & 0x7f) != 0)
#define WTERMSIG(s) ((s) & 0x7f)
#endif
#ifndef _SC_PAGESIZE
#define _SC_PAGESIZE 1
#define _SC_NPROCESSORS_ONLN 2
#define _SC_PHYS_PAGES 3
#define _SC_OPEN_MAX 4
#endif
#ifndef SIGPIPE
#define SIGPIPE 13
#define SIGKILL 9
#define SIGTERM 15
#define SIGHUP 1
#define SIGCHLD 17
#define SIGBUS 7
#endif
struct sigaction { void (*sa_handler)(int); int sa_flags; int sa_mask; };
static inline int sigemptyset(int *m) { if (m) *m = 0; return 0; }
static inline int sigaction(int sig, const struct sigaction *act, struct sigaction *old) {
    void (*prev)(int) = signal(sig, act ? act->sa_handler : SIG_DFL);
    if (old) { memset(old, 0, sizeof *old); old->sa_handler = (prev == SIG_ERR) ? SIG_DFL : prev; }
    return prev == SIG_ERR ? -1 : 0;
}
static inline unsigned alarm(unsigned sec) { (void)sec; return 0; }
static inline char *ds4_win_strsep(char **sp, const char *delim) {
    char *s = sp ? *sp : NULL;
    if (!s) return NULL;
    char *e = s + strcspn(s, delim);
    *sp = *e ? (*e = '\0', e + 1) : NULL;
    return s;
}
#ifndef RTLD_LAZY
#define RTLD_LAZY 1
#define RTLD_NOW 2
#endif
#ifndef S_ISLNK
#define S_ISLNK(m) 0
#endif
#ifndef LOCK_EX
#define LOCK_SH 1
#define LOCK_EX 2
#define LOCK_NB 4
#define LOCK_UN 8
#endif
#ifndef IOV_MAX
struct iovec { void *iov_base; size_t iov_len; };
#endif

/* Socket wrappers returning POSIX int fds and mapping WSA errors -> errno */
int ds4_win_socket(int domain, int type, int protocol);
int ds4_win_bind(int fd, const struct sockaddr *addr, socklen_t len);
int ds4_win_listen(int fd, int backlog);
int ds4_win_accept(int fd, struct sockaddr *addr, socklen_t *len);
int ds4_win_connect(int fd, const struct sockaddr *addr, socklen_t len);
int ds4_win_shutdown(int fd, int how);
int ds4_win_getsockopt(int fd, int level, int opt, void *val, socklen_t *len);
int ds4_win_setsockopt(int fd, int level, int opt, const void *val, socklen_t len);
int ds4_win_getsockname(int fd, struct sockaddr *addr, socklen_t *len);
int ds4_win_getpeername(int fd, struct sockaddr *addr, socklen_t *len);
ssize_t ds4_win_recv(int fd, void *buf, size_t len, int flags);
ssize_t ds4_win_send(int fd, const void *buf, size_t len, int flags);

/* Unified fd / file / OS primitives */
int ds4_win_open(const char *path, int flags, ...);
FILE *ds4_win_fopen(const char *path, const char *mode);
int ds4_win_close(int fd);
ssize_t ds4_win_read(int fd, void *buf, size_t len);
ssize_t ds4_win_write(int fd, const void *buf, size_t len);
ssize_t ds4_win_pread(int fd, void *buf, size_t len, off_t off);
int ds4_win_poll(struct pollfd *fds, nfds_t nfds, int timeout_ms);
int ds4_win_fcntl(int fd, int cmd, ...);
int ds4_win_mkdir(const char *path);
int ds4_win_stat(const char *path, struct stat *st);
int ds4_win_lstat(const char *path, struct stat *st);
int ds4_win_symlink(const char *target, const char *linkpath);
ssize_t ds4_win_readlink(const char *path, char *buf, size_t bufsiz);
char *ds4_win_realpath(const char *path, char *resolved);
int ds4_win_pipe(int fds[2]);
int ds4_win_flock(int fd, int op);
struct tm *ds4_win_localtime_r(const time_t *t, struct tm *out);
struct tm *ds4_win_gmtime_r(const time_t *t, struct tm *out);
unsigned ds4_win_sleep(unsigned sec);
int ds4_win_usleep(unsigned usec);
int ds4_win_nanosleep(const struct timespec *req, struct timespec *rem);
long ds4_win_sysconf(int name);
int ds4_win_posix_memalign(void **memptr, size_t align, size_t size);
void *ds4_win_mmap(void *addr, size_t len, int prot, int flags, int fd, off_t off);
int ds4_win_munmap(void *addr, size_t len);
int ds4_win_madvise(void *addr, size_t len, int advice);
struct passwd *ds4_win_getpwuid(uid_t uid);
uid_t ds4_win_getuid(void);
void *ds4_win_dlopen(const char *file, int mode);
void *ds4_win_dlsym(void *h, const char *sym);
int ds4_win_dlclose(void *h);
const char *ds4_win_dlerror(void);
char *ds4_win_strndup(const char *s, size_t n);
char *ds4_win_strcasestr(const char *hay, const char *needle);
void *ds4_win_memmem(const void *hay, size_t hl, const void *needle, size_t nl);
ssize_t ds4_win_getline(char **lineptr, size_t *n, FILE *stream);
int ds4_win_dprintf(int fd, const char *fmt, ...);
int ds4_win_setenv(const char *k, const char *v, int overwrite);
int ds4_win_unsetenv(const char *k);

/* Win32 process & memory helpers for ds4-train / assistant */
long ds4_win_spawn_log(const char *const argv[], const char *cwd, const char *log_path,
                       bool append, bool detach, const char *const extra_env[]);
int ds4_win_exec_capture(const char *const argv[], const char *cwd, const char *in, size_t in_len,
                         char **out_buf, size_t *out_len, size_t max_out, int timeout_s,
                         const char *const extra_env[]);
bool ds4_win_kill_pid(long pid);
int ds4_win_wait_pid(long pid, int timeout_ms, bool *exited);
bool ds4_win_pid_alive(long pid);
long ds4_win_mem_avail_mb(void);
long ds4_win_mem_total_mb(void);
char *ds4_win_strptime(const char *s, const char *fmt, struct tm *tm);
int ds4_win_socketpair(int domain, int type, int proto, int sv[2]);

#define socket(d, t, p)       ds4_win_socket(d, t, p)
#define bind(f, a, l)         ds4_win_bind(f, a, l)
#define listen(f, b)          ds4_win_listen(f, b)
#define accept(f, a, l)       ds4_win_accept(f, a, l)
#define connect(f, a, l)      ds4_win_connect(f, a, l)
#define shutdown(f, h)        ds4_win_shutdown(f, h)
#define getsockopt(f, l, o, v, n) ds4_win_getsockopt(f, l, o, v, n)
#define setsockopt(f, l, o, v, n) ds4_win_setsockopt(f, l, o, v, n)
#define getsockname(f, a, l)  ds4_win_getsockname(f, a, l)
#define getpeername(f, a, l)  ds4_win_getpeername(f, a, l)
#define recv(f, b, n, fl)     ds4_win_recv(f, b, n, fl)
#define send(f, b, n, fl)     ds4_win_send(f, b, n, fl)
#define open(...)             ds4_win_open(__VA_ARGS__)
#define fopen(p, m)           ds4_win_fopen(p, m)
#define close(f)              ds4_win_close(f)
#define read(f, b, n)         ds4_win_read(f, b, n)
#define write(f, b, n)        ds4_win_write(f, b, n)
#define pread(f, b, n, o)     ds4_win_pread(f, b, n, o)
#define poll(p, n, t)         ds4_win_poll(p, n, t)
#define fcntl(...)            ds4_win_fcntl(__VA_ARGS__)
#define mkdir(p, m)           ((void)(m), ds4_win_mkdir(p))
#define stat(p, s)            ds4_win_stat((p), (s))
#define lstat(p, s)           ds4_win_lstat(p, s)
#define symlink(a, b)         ds4_win_symlink(a, b)
#define readlink(a, b, n)     ds4_win_readlink(a, b, n)
#define realpath(p, r)        ds4_win_realpath(p, r)
#define pipe(f)               ds4_win_pipe(f)
#define flock(f, o)           ds4_win_flock(f, o)
#define localtime_r(t, r)     ds4_win_localtime_r(t, r)
#define gmtime_r(t, r)        ds4_win_gmtime_r(t, r)
#define sleep(s)              ds4_win_sleep(s)
#define usleep(u)             ds4_win_usleep(u)
#define nanosleep(r, m)       ds4_win_nanosleep(r, m)
#define sysconf(n)            ds4_win_sysconf(n)
#define posix_memalign(p, a, s) ds4_win_posix_memalign(p, a, s)
#define mmap(a, l, p, f, d, o) ds4_win_mmap(a, l, p, f, d, o)
#define munmap(a, l)          ds4_win_munmap(a, l)
#define madvise(a, l, v)      ds4_win_madvise(a, l, v)
#define getpwuid(u)           ds4_win_getpwuid(u)
#define getuid()              ds4_win_getuid()
#define dlopen(f, m)          ds4_win_dlopen(f, m)
#define dlsym(h, s)           ds4_win_dlsym(h, s)
#define dlclose(h)            ds4_win_dlclose(h)
#define dlerror()             ds4_win_dlerror()
#define strndup(s, n)         ds4_win_strndup(s, n)
#define strcasestr(h, n)      ds4_win_strcasestr(h, n)
#define memmem(h, hl, n, nl)  ds4_win_memmem(h, hl, n, nl)
#define getline(l, n, s)      ds4_win_getline(l, n, s)
#define dprintf               ds4_win_dprintf
#define setenv(k, v, o)       ds4_win_setenv(k, v, o)
#define unsetenv(k)           ds4_win_unsetenv(k)
#define fsync(fd)             _commit(fd)
#define fchmod(fd, m)         ((void)(fd), (void)(m), 0)
#define setsid()              ((pid_t)GetCurrentProcessId())
#define timegm(t)             _mkgmtime(t)
#define strsep(s, d)          ds4_win_strsep(s, d)
#define strptime(s, f, t)     ds4_win_strptime(s, f, t)
#define socketpair(d, t, p, s) ds4_win_socketpair(d, t, p, s)

#endif /* _WIN32 */
#endif /* DS4_WIN32_COMPAT_H */
