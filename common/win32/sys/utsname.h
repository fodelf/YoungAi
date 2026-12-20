#ifndef DS4_WIN32_SYS_UTSNAME_H
#define DS4_WIN32_SYS_UTSNAME_H

struct utsname {
    char sysname[65];
    char nodename[256];
    char release[65];
    char version[65];
    char machine[65];
};

static inline int uname(struct utsname *buf) {
    if (!buf) return -1;
    snprintf(buf->sysname, sizeof(buf->sysname), "Windows");
    snprintf(buf->nodename, sizeof(buf->nodename), "windows-host");
    snprintf(buf->release, sizeof(buf->release), "10.0");
    snprintf(buf->version, sizeof(buf->version), "Win32");
    snprintf(buf->machine, sizeof(buf->machine), "x86_64");
    return 0;
}

#endif
