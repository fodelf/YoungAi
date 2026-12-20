#ifndef DS4_WIN32_REGEX_H
#define DS4_WIN32_REGEX_H

#include <ctype.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>

#define REG_EXTENDED 1
#define REG_ICASE    2
#define REG_NOSUB    4
#define REG_NEWLINE  8
#define REG_NOMATCH  1
#define REG_BADPAT   2

typedef struct {
    char *pat;
    int cflags;
} regex_t;

typedef struct { int rm_so, rm_eo; } regmatch_t;

static inline int ds4_rx_ch(int c, int ic) { return ic ? tolower((unsigned char)c) : (unsigned char)c; }

static inline int ds4_rx_class(const char *p, const char **endp, int ch, int ic) {
    int neg = 0, hit = 0;
    if (*p == '^') { neg = 1; p++; }
    const char *q = p;
    if (*q == ']') q++;
    while (*q && *q != ']') {
        if (q[1] == '-' && q[2] && q[2] != ']') {
            int lo = ds4_rx_ch(q[0], ic), hi = ds4_rx_ch(q[2], ic), c = ds4_rx_ch(ch, ic);
            if (lo <= c && c <= hi) hit = 1;
            q += 3;
        } else {
            if (ds4_rx_ch(*q, ic) == ds4_rx_ch(ch, ic)) hit = 1;
            q++;
        }
    }
    if (*q == ']') q++;
    *endp = q;
    return neg ? !hit : hit;
}

static inline int ds4_rx_atom(const char *p, const char **next, char ch, int ic) {
    if (*p == '.') { *next = p + 1; return ch != '\n'; }
    if (*p == '[') { const char *e = NULL; int r = ds4_rx_class(p + 1, &e, ch, ic); *next = e; return r; }
    if (*p == '\\' && p[1]) {
        char k = p[1]; *next = p + 2;
        if (k == 'd') return isdigit((unsigned char)ch);
        if (k == 'w') return isalnum((unsigned char)ch) || ch == '_';
        if (k == 's') return isspace((unsigned char)ch);
        return ds4_rx_ch(k, ic) == ds4_rx_ch(ch, ic);
    }
    *next = p + 1;
    return ds4_rx_ch(*p, ic) == ds4_rx_ch(ch, ic);
}

static inline const char *ds4_rx_next_atom(const char *p) {
    if (*p == '\\' && p[1]) return p + 2;
    if (*p == '[') {
        p++; if (*p == '^') p++; if (*p == ']') p++;
        while (*p && *p != ']') p++;
        return *p ? p + 1 : p;
    }
    return *p ? p + 1 : p;
}

static inline int ds4_rx_here(const char *p, const char *s, int ic, const char *s0) {
    if (!*p || *p == '|' || *p == ')') return 1;
    if (*p == '$' && (!p[1] || p[1] == '|' || p[1] == ')')) return *s == '\0';
    if (*p == '(') {
        const char *g = p + 1, *end = g;
        int dep = 1;
        while (*end && dep > 0) { if (*end == '\\' && end[1]) { end += 2; continue; } if (*end == '(') dep++; else if (*end == ')') dep--; if (dep > 0) end++; }
        const char *after = *end == ')' ? end + 1 : end;
        const char *alt = g;
        while (alt <= end) {
            const char *bar = alt; int d = 0;
            while (bar < end && !(*bar == '|' && d == 0)) { if (*bar == '\\' && bar[1]) { bar += 2; continue; } if (*bar == '(') d++; else if (*bar == ')') d--; bar++; }
            size_t len = (size_t)(bar - alt);
            char *tmp = malloc(len + strlen(after) + 1);
            if (tmp) {
                memcpy(tmp, alt, len); strcpy(tmp + len, after);
                int ok = ds4_rx_here(tmp, s, ic, s0);
                free(tmp);
                if (ok) return 1;
            }
            if (bar >= end) break;
            alt = bar + 1;
        }
        return 0;
    }
    const char *np = ds4_rx_next_atom(p);
    char q = *np;
    if (q == '*' || q == '+' || q == '?') {
        const char *rest = np + 1;
        if (q == '?') {
            const char *d = NULL;
            if (*s && ds4_rx_atom(p, &d, *s, ic) && ds4_rx_here(rest, s + 1, ic, s0)) return 1;
            return ds4_rx_here(rest, s, ic, s0);
        }
        const char *cur = s;
        if (q == '+') { const char *d = NULL; if (!*cur || !ds4_rx_atom(p, &d, *cur, ic)) return 0; cur++; }
        const char *start = cur;
        while (*cur) { const char *d = NULL; if (!ds4_rx_atom(p, &d, *cur, ic)) break; cur++; }
        for (const char *c = cur; c >= start; c--) { if (ds4_rx_here(rest, c, ic, s0)) return 1; if (c == start) break; }
        return 0;
    }
    const char *d = NULL;
    return *s && ds4_rx_atom(p, &d, *s, ic) && ds4_rx_here(np, s + 1, ic, s0);
}

static inline int regcomp(regex_t *preg, const char *pat, int cflags) {
    if (!preg || !pat) return REG_BADPAT;
    preg->pat = strdup(pat);
    preg->cflags = cflags;
    return preg->pat ? 0 : REG_BADPAT;
}

static inline int regexec(const regex_t *preg, const char *str, size_t nmatch, regmatch_t pmatch[], int eflags) {
    (void)nmatch; (void)pmatch; (void)eflags;
    if (!preg || !preg->pat || !str) return REG_NOMATCH;
    int ic = (preg->cflags & REG_ICASE) != 0;
    const char *p = preg->pat;
    for (;;) {
        const char *bar = p; int d = 0;
        while (*bar && !(*bar == '|' && d == 0)) { if (*bar == '\\' && bar[1]) { bar += 2; continue; } if (*bar == '(') d++; else if (*bar == ')') d--; bar++; }
        size_t len = (size_t)(bar - p);
        char *sub = malloc(len + 1);
        if (!sub) return REG_NOMATCH;
        memcpy(sub, p, len); sub[len] = '\0';
        int match = 0;
        if (sub[0] == '^') match = ds4_rx_here(sub + 1, str, ic, str);
        else { for (const char *s = str; ; s++) { if (ds4_rx_here(sub, s, ic, str)) { match = 1; break; } if (!*s) break; } }
        free(sub);
        if (match) return 0;
        if (!*bar) break;
        p = bar + 1;
    }
    return REG_NOMATCH;
}

static inline void regfree(regex_t *preg) { if (preg) { free(preg->pat); preg->pat = NULL; } }
static inline size_t regerror(int errcode, const regex_t *preg, char *buf, size_t bufsz) {
    (void)errcode; (void)preg;
    if (buf && bufsz) snprintf(buf, bufsz, "regex error");
    return 11;
}

#endif
