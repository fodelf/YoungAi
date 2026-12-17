#ifndef DS4_WIN32_FNMATCH_H
#define DS4_WIN32_FNMATCH_H

#define FNM_NOMATCH   1
#define FNM_PATHNAME  (1 << 0)
#define FNM_NOESCAPE  (1 << 1)
#define FNM_PERIOD    (1 << 2)
#define FNM_CASEFOLD  (1 << 4)

static inline int ds4_win_fnm_ch(int c, int flags) {
    return (flags & FNM_CASEFOLD) && c >= 'A' && c <= 'Z' ? c + 32 : c;
}

static inline int fnmatch(const char *pat, const char *str, int flags) {
    const char *p = pat, *s = str, *star_p = NULL, *star_s = NULL;
    while (*s) {
        if (*p == '*') {
            star_p = p++;
            star_s = s;
            continue;
        }
        if (*p == '?' && !((flags & FNM_PATHNAME) && *s == '/')) {
            p++; s++;
            continue;
        }
        if (!(flags & FNM_NOESCAPE) && *p == '\\' && p[1]) {
            p++;
            if (ds4_win_fnm_ch((unsigned char)*p, flags) == ds4_win_fnm_ch((unsigned char)*s, flags)) {
                p++; s++;
                continue;
            }
        } else if (ds4_win_fnm_ch((unsigned char)*p, flags) == ds4_win_fnm_ch((unsigned char)*s, flags)) {
            p++; s++;
            continue;
        }
        if (star_p) {
            if ((flags & FNM_PATHNAME) && *star_s == '/') return FNM_NOMATCH;
            p = star_p + 1;
            s = ++star_s;
            continue;
        }
        return FNM_NOMATCH;
    }
    while (*p == '*') p++;
    return *p == '\0' ? 0 : FNM_NOMATCH;
}

#endif
