#ifndef DS4_WIN32_TERMIOS_H
#define DS4_WIN32_TERMIOS_H

#define BRKINT 0x0001
#define ICRNL  0x0002
#define INPCK  0x0004
#define ISTRIP 0x0008
#define IXON   0x0010
#define OPOST  0x0001
#define CS8    0x0030
#define ECHO   0x0008
#define ICANON 0x0002
#define IEXTEN 0x0400
#define ISIG   0x0001
#define VMIN   6
#define VTIME  5
#define TCSAFLUSH 2

struct termios {
    unsigned int c_iflag;
    unsigned int c_oflag;
    unsigned int c_cflag;
    unsigned int c_lflag;
    unsigned char c_cc[32];
};

static inline int tcgetattr(int fd, struct termios *t) { (void)fd; (void)t; return -1; }
static inline int tcsetattr(int fd, int act, const struct termios *t) { (void)fd; (void)act; (void)t; return -1; }

#endif
