#ifndef DS4_WIN32_SYS_STATVFS_H
#define DS4_WIN32_SYS_STATVFS_H
#include "../../common/ds4_win32_compat.h"

struct statvfs {
    unsigned long f_bsize;
    unsigned long f_frsize;
    unsigned long long f_blocks;
    unsigned long long f_bfree;
    unsigned long long f_bavail;
};

static inline int statvfs(const char *path, struct statvfs *s) {
    if (!s) return -1;
    memset(s, 0, sizeof *s);
    ULARGE_INTEGER avail, total, freeb;
    avail.QuadPart = total.QuadPart = freeb.QuadPart = 0;
    wchar_t wp[MAX_PATH];
    const wchar_t *arg = NULL;
    if (path && path[0] && MultiByteToWideChar(CP_UTF8, 0, path, -1, wp, MAX_PATH) > 0) arg = wp;
    if (!GetDiskFreeSpaceExW(arg, &avail, &total, &freeb)) return -1;
    s->f_bsize = 4096;
    s->f_frsize = 4096;
    s->f_blocks = total.QuadPart / 4096;
    s->f_bfree = freeb.QuadPart / 4096;
    s->f_bavail = avail.QuadPart / 4096;
    return 0;
}

#endif
