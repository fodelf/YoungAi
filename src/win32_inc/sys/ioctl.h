#ifndef DS4_WIN32_SYS_IOCTL_H
#define DS4_WIN32_SYS_IOCTL_H

#define TIOCGWINSZ 0x5413

struct winsize {
    unsigned short ws_row;
    unsigned short ws_col;
    unsigned short ws_xpixel;
    unsigned short ws_ypixel;
};

static inline int ioctl(int fd, unsigned long req, ...) { (void)fd; (void)req; return -1; }

#endif
