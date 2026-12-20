/* ds4_pretok_qwen4.c — Qwen4 pre-tokenizer piece splitter matching tokenizer-compat/tokenizer.json:
 *   (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}|
 *    ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
 */
#include "young_pretok.h"
#include "young_qwen4_unicode.inc"
#include <stdbool.h>
#include <string.h>

static bool q4_urange_has(const ds4_qwen4_urange *r, size_t n, uint32_t cp) {
    size_t lo = 0, hi = n;
    while (lo < hi) {
        const size_t mid = (lo + hi) / 2;
        if (cp < r[mid].lo) hi = mid;
        else if (cp > r[mid].hi) lo = mid + 1;
        else return true;
    }
    return false;
}

#define Q4_CLASS(name_, cp_) \
    q4_urange_has(ds4_qwen4_##name_##_ranges, \
                  sizeof(ds4_qwen4_##name_##_ranges) / sizeof(ds4_qwen4_##name_##_ranges[0]), (cp_))

typedef struct {
    uint32_t cp;
    size_t next;
    bool valid, letter, mark, number, space;
} q4_ch;

static uint32_t q4_utf8_peek(const char *s, size_t len, size_t pos, size_t *next) {
    if (pos >= len) { *next = pos; return 0; }
    const uint8_t b0 = (uint8_t)s[pos];
    if (b0 < 0x80u) { *next = pos + 1u; return b0; }
    if ((b0 & 0xE0u) == 0xC0u && pos + 1u < len) {
        *next = pos + 2u;
        return ((uint32_t)(b0 & 0x1Fu) << 6) | (uint32_t)((uint8_t)s[pos + 1u] & 0x3Fu);
    }
    if ((b0 & 0xF0u) == 0xE0u && pos + 2u < len) {
        *next = pos + 3u;
        return ((uint32_t)(b0 & 0x0Fu) << 12) | ((uint32_t)((uint8_t)s[pos + 1u] & 0x3Fu) << 6) |
               (uint32_t)((uint8_t)s[pos + 2u] & 0x3Fu);
    }
    if ((b0 & 0xF8u) == 0xF0u && pos + 3u < len) {
        *next = pos + 4u;
        return ((uint32_t)(b0 & 0x07u) << 18) | ((uint32_t)((uint8_t)s[pos + 1u] & 0x3Fu) << 12) |
               ((uint32_t)((uint8_t)s[pos + 2u] & 0x3Fu) << 6) | (uint32_t)((uint8_t)s[pos + 3u] & 0x3Fu);
    }
    *next = pos + 1u;
    return b0;
}

static q4_ch q4_char_at(const char *s, size_t len, size_t pos) {
    q4_ch c;
    memset(&c, 0, sizeof c);
    if (pos >= len) return c;
    c.valid = true;
    c.cp = q4_utf8_peek(s, len, pos, &c.next);
    c.letter = Q4_CLASS(letter, c.cp);
    c.mark = Q4_CLASS(mark, c.cp);
    c.number = Q4_CLASS(number, c.cp);
    c.space = Q4_CLASS(space, c.cp);
    return c;
}

static uint32_t q4_tolower(uint32_t cp) {
    return (cp >= 'A' && cp <= 'Z') ? cp + ('a' - 'A') : cp;
}

size_t ds4_pretok_next_qwen4(const char *s, size_t len, size_t pos) {
    if (pos >= len) return len;
    const q4_ch cur = q4_char_at(s, len, pos);
    if (!cur.valid) return len;

    if (cur.cp == '\'' && cur.next < len) {
        const q4_ch n1 = q4_char_at(s, len, cur.next);
        const uint32_t c1 = q4_tolower(n1.cp);
        if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') return n1.next;
        if (n1.valid && n1.next < len) {
            const q4_ch n2 = q4_char_at(s, len, n1.next);
            const uint32_t c2 = q4_tolower(n2.cp);
            if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) return n2.next;
        }
    }

    {
        size_t run = (size_t)-1;
        if (cur.letter || cur.mark) {
            run = cur.next;
        } else if (cur.cp != '\r' && cur.cp != '\n' && !cur.number) {
            const q4_ch n1 = q4_char_at(s, len, cur.next);
            if (n1.valid && (n1.letter || n1.mark)) run = n1.next;
        }
        if (run != (size_t)-1) {
            size_t p = run;
            while (p < len) {
                const q4_ch scan = q4_char_at(s, len, p);
                if (!scan.valid || !(scan.letter || scan.mark)) break;
                p = scan.next;
            }
            return p;
        }
    }

    if (cur.number) return cur.next;

    {
        q4_ch punct = cur;
        size_t punct_pos = pos;
        if (cur.cp == ' ') {
            punct_pos = cur.next;
            punct = q4_char_at(s, len, punct_pos);
        }
        if (punct.valid && !punct.space && !punct.letter && !punct.mark && !punct.number) {
            size_t p = punct_pos;
            while (p < len) {
                const q4_ch scan = q4_char_at(s, len, p);
                if (!scan.valid || scan.space || scan.letter || scan.mark || scan.number) break;
                p = scan.next;
            }
            while (p < len) {
                const q4_ch scan = q4_char_at(s, len, p);
                if (!scan.valid || !(scan.cp == '\r' || scan.cp == '\n')) break;
                p = scan.next;
            }
            return p;
        }
    }

    if (cur.space) {
        size_t p = pos, last_nl = 0, last_ws = pos;
        int nsp = 0;
        while (p < len) {
            const q4_ch scan = q4_char_at(s, len, p);
            if (!scan.valid || !scan.space) break;
            last_ws = p;
            if (scan.cp == '\r' || scan.cp == '\n') last_nl = scan.next;
            p = scan.next;
            nsp++;
        }
        if (last_nl) return last_nl;
        if (nsp > 1 && p < len) return last_ws;
        return p;
    }

    return cur.next > pos ? cur.next : pos + 1u;
}
