/* tool_desktop.c — Skydive 桌面操控的平台无关核心: 开关文件、工具分发、AX 元素表格式化、
 * 首帧自动上下文、最近一帧缓存(给守门命中测试)以及复用现有 asst_tts 的 WAV 语音播报封装。 */
#include "../asst_desktop.h"
#include "young_paths.h"
#include <ctype.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#define DESK_SETTLE_MS 380
#define DESK_APP_SETTLE_MS 650
#define DESK_TTS_MAX_BYTES 900

static pthread_mutex_t g_mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_mutex_t g_tts_mu = PTHREAD_MUTEX_INITIALIZER;
static char g_switch[ASST_PATH + 32];
static bool g_running;
static char g_run_sid[ASST_ID_LEN + 1];
static char g_abort_reason[64];
static asst_desk_snap g_last;

static void ensure_switch_path(void) {
    if (!g_switch[0]) young_user_subpath("studio/desktop", g_switch, sizeof g_switch);
}

void asst_desktop_set_switch_path(const char *path) {
    pthread_mutex_lock(&g_mu);
    snprintf(g_switch, sizeof g_switch, "%s", path ? path : "");
    pthread_mutex_unlock(&g_mu);
}

static bool switch_read(void) {
    ensure_switch_path();
    FILE *f = fopen(g_switch, "r");
    if (!f) return false;
    char line[128];
    bool on = false;
    int v = 0;
    while (fgets(line, sizeof line, f)) {
        if (sscanf(line, "desktop %d", &v) == 1) on = v != 0;
    }
    fclose(f);
    return on;
}

static bool switch_write(bool on, char *err, size_t errn) {
    ensure_switch_path();
    char dir[ASST_PATH + 32];
    snprintf(dir, sizeof dir, "%s", g_switch);
    char *sl = strrchr(dir, '/');
    if (sl && sl != dir) { *sl = 0; asst_mkdir_p(dir); }
    char body[64];
    snprintf(body, sizeof body, "young-studio-desktop 1\ndesktop %d\n", on ? 1 : 0);
    if (!asst_write_file(g_switch, body, strlen(body), 0600)) {
        if (err && errn) snprintf(err, errn, "cannot write %s", g_switch);
        return false;
    }
    return true;
}

void asst_desktop_snap_free(asst_desk_snap *s) {
    if (!s) return;
    free(s->elems);
    memset(s, 0, sizeof *s);
}

static void snap_copy(asst_desk_snap *dst, const asst_desk_snap *src) {
    asst_desktop_snap_free(dst);
    *dst = *src;
    dst->elems = NULL;
    if (src->elems && src->nelems > 0) {
        dst->elems = malloc((size_t)src->nelems * sizeof *dst->elems);
        if (dst->elems) memcpy(dst->elems, src->elems, (size_t)src->nelems * sizeof *dst->elems);
        else dst->nelems = 0;
    }
}

static void frame_save(const asst_desk_snap *s) {
    pthread_mutex_lock(&g_mu);
    snap_copy(&g_last, s);
    pthread_mutex_unlock(&g_mu);
}

bool asst_desktop_last_frame(asst_desk_snap *out) {
    memset(out, 0, sizeof *out);
    pthread_mutex_lock(&g_mu);
    const bool have = g_last.ts > 0;
    if (have) snap_copy(out, &g_last);
    pthread_mutex_unlock(&g_mu);
    return have;
}

void asst_desktop_init(void) {
    pthread_mutex_lock(&g_mu);
    ensure_switch_path();
    const bool on = switch_read();
    pthread_mutex_unlock(&g_mu);
    if (on && asst_desk_os_supported()) asst_desk_hud_start();
}

void asst_desktop_shutdown(void) {
    asst_desk_hud_stop();
    pthread_mutex_lock(&g_mu);
    asst_desktop_snap_free(&g_last);
    g_running = false;
    g_run_sid[0] = 0;
    pthread_mutex_unlock(&g_mu);
}

bool asst_desktop_on(void) {
    if (!asst_desk_os_supported()) return false;
    pthread_mutex_lock(&g_mu);
    const bool on = switch_read();
    pthread_mutex_unlock(&g_mu);
    return on;
}

bool asst_desktop_enable(char *err, size_t errn) {
    if (!asst_desk_os_supported()) {
        if (err && errn) snprintf(err, errn, "desktop control is not available on this host (%s)", asst_desk_os_platform());
        return false;
    }
    pthread_mutex_lock(&g_mu);
    const bool ok = switch_write(true, err, errn);
    g_abort_reason[0] = 0;
    pthread_mutex_unlock(&g_mu);
    if (ok) asst_desk_hud_start();
    return ok;
}

bool asst_desktop_disable(char *err, size_t errn) {
    pthread_mutex_lock(&g_mu);
    const bool ok = switch_write(false, err, errn);
    g_abort_reason[0] = 0;
    pthread_mutex_unlock(&g_mu);
    asst_desk_hud_stop();
    return ok;
}

void asst_desktop_status(asst_desk_st *st) {
    memset(st, 0, sizeof *st);
    st->supported = asst_desk_os_supported();
    snprintf(st->platform, sizeof st->platform, "%s", asst_desk_os_platform());
    st->tts_available = asst_tts_kind()[0] != 0;
    pthread_mutex_lock(&g_mu);
    st->enabled = st->supported && switch_read();
    st->running = g_running;
    snprintf(st->abort_reason, sizeof st->abort_reason, "%s", g_abort_reason);
    pthread_mutex_unlock(&g_mu);
    if (!st->supported) {
        snprintf(st->err, sizeof st->err, "native desktop control requires a local macOS GUI session");
        return;
    }
    asst_desk_os_perms(&st->screen_perm, &st->ax_perm);
    asst_desk_os_screen_size(&st->width, &st->height, &st->scale);
    char bundle[128] = "";
    asst_desk_os_front_app(st->front_app, sizeof st->front_app, bundle, sizeof bundle, st->front_title, sizeof st->front_title);
    st->hud_running = asst_desk_hud_running();
    st->ready = st->enabled && st->screen_perm && st->ax_perm;
    if (st->enabled && (!st->screen_perm || !st->ax_perm)) {
        if (!st->screen_perm && !st->ax_perm) snprintf(st->err, sizeof st->err, "grant Screen Recording and Accessibility permissions in System Settings");
        else if (!st->screen_perm) snprintf(st->err, sizeof st->err, "grant Screen Recording permission in System Settings");
        else snprintf(st->err, sizeof st->err, "grant Accessibility permission in System Settings");
    }
}

void asst_desktop_set_running(bool on, const char *sid, const char *status_text) {
    if (on && asst_run_stopping()) return;
    pthread_mutex_lock(&g_mu);
    g_running = on;
    snprintf(g_run_sid, sizeof g_run_sid, "%s", on && sid ? sid : "");
    if (on) g_abort_reason[0] = 0;
    pthread_mutex_unlock(&g_mu);
    if (asst_desktop_on()) asst_desk_hud_status(on, status_text ? status_text : (on ? "Skydive running" : "Skydive ready"));
}

void asst_desktop_abort_run(const char *reason) {
    char sid[ASST_ID_LEN + 1] = "";
    pthread_mutex_lock(&g_mu);
    snprintf(g_abort_reason, sizeof g_abort_reason, "%s", reason && reason[0] ? reason : "user_abort");
    snprintf(sid, sizeof sid, "%s", g_run_sid);
    g_running = false;
    g_run_sid[0] = 0;
    pthread_mutex_unlock(&g_mu);
    if (sid[0]) {
        ds4_buf e = {0};
        ds4_buf_puts(&e, "{\"ev\":\"stop_request\",\"client\":\"skydive_hud\",\"how\":");
        ds4_json_escape(&e, reason ? reason : "abort");
        ds4_buf_putc(&e, '}');
        asst_ev(sid, e.ptr);
        ds4_buf_free(&e);
        asst_run_stop(sid);
    }
    asst_desk_hud_clear();
    asst_desk_hud_status(false, "");
}

bool asst_desktop_tool(const char *name) { return name && !strncmp(name, "desktop_", 8); }

bool asst_desktop_capture_png(ds4_buf *png, int *w, int *h, double *scale, char *err, size_t errn) {
    return asst_desk_os_capture_png(png, w, h, scale, err, errn);
}

bool asst_desktop_probe_ui(asst_desk_snap *s, int max_elems, char *err, size_t errn) {
    memset(s, 0, sizeof *s);
    if (max_elems <= 0) max_elems = 80;
    if (max_elems > ASST_DESK_MAX_ELEMS) max_elems = ASST_DESK_MAX_ELEMS;
    return asst_desk_os_ui_tree(s, max_elems, err, errn);
}

bool asst_desktop_request_perms(const char *which, char *err, size_t errn) {
    return asst_desk_os_request_perms(which, err, errn);
}

bool asst_desktop_annotate(const char *args_json, char *err, size_t errn) {
    if (!asst_desktop_on()) {
        if (err && errn) snprintf(err, errn, "Skydive desktop mode is off");
        return false;
    }
    if (!asst_desk_hud_running()) asst_desk_hud_start();
    char *act = NULL;
    asst_jstr(args_json ? args_json : "{}", "action", &act);
    const bool clr = act && !strcmp(act, "clear");
    free(act);
    if (clr) { asst_desk_hud_clear(); return true; }
    ds4_buf cmd = {0};
    ds4_buf_puts(&cmd, "{\"cmd\":\"annotate\",\"payload\":");
    ds4_buf_puts(&cmd, (args_json && args_json[0]) ? args_json : "{}");
    ds4_buf_putc(&cmd, '}');
    asst_desk_hud_send(cmd.ptr);
    ds4_buf_free(&cmd);
    return true;
}

static const char *short_role(const char *r) { return !strncmp(r, "AX", 2) ? r + 2 : r; }

char *asst_desktop_ui_text(const asst_desk_snap *s) {
    ds4_buf b = {0};
    ds4_buf_printf(&b, "screen: %dx%d (logical points, origin top-left; cursor at %d,%d)\n", s->width, s->height, s->cursor_x, s->cursor_y);
    if (s->app[0] || s->title[0]) {
        ds4_buf_printf(&b, "frontmost: %s", s->app[0] ? s->app : "(unknown)");
        if (s->title[0]) ds4_buf_printf(&b, " — \"%s\"", s->title);
        if (s->focused_secure) ds4_buf_puts(&b, " [SECURE PASSWORD FIELD FOCUSED]");
        ds4_buf_putc(&b, '\n');
    }
    if (!s->nelems) {
        ds4_buf_puts(&b, "elements: none (no accessibility tree exposed or Accessibility permission not granted; estimate coordinates from the screenshot)\n");
        return ds4_buf_take(&b);
    }
    ds4_buf_printf(&b, "elements (%d; prefer x,y here over guessing from pixels):\n", s->nelems);
    for (int i = 0; i < s->nelems; i++) {
        const asst_desk_elem *e = &s->elems[i];
        ds4_buf_printf(&b, "#%d ", i + 1);
        if (e->title[0]) ds4_buf_printf(&b, "\"%s\" ", e->title);
        if (e->value[0] && strcmp(e->value, e->title)) ds4_buf_printf(&b, "val=\"%s\" ", e->value);
        if (e->desc[0] && strcmp(e->desc, e->title) && strcmp(e->desc, e->value)) ds4_buf_printf(&b, "(%s) ", e->desc);
        ds4_buf_printf(&b, "%s at %d,%d (%dx%d)%s%s%s%s\n", short_role(e->role), e->x, e->y, e->w, e->h,
                       e->clickable ? " [clickable]" : "", e->editable ? " [editable]" : "",
                       e->focused ? " [focused]" : "", e->secure ? " [secure]" : "");
    }
    return ds4_buf_take(&b);
}

char *asst_desktop_ui_json(const asst_desk_snap *s) {
    ds4_buf b = {0};
    ds4_buf_printf(&b, "{\"width\":%d,\"height\":%d,\"scale\":%.2f,\"cursor\":{\"x\":%d,\"y\":%d},\"app\":",
                   s->width, s->height, s->scale > 0 ? s->scale : 1.0, s->cursor_x, s->cursor_y);
    ds4_json_escape(&b, s->app);
    ds4_buf_puts(&b, ",\"title\":"); ds4_json_escape(&b, s->title);
    ds4_buf_printf(&b, ",\"focused_secure\":%s,\"elements\":[", s->focused_secure ? "true" : "false");
    for (int i = 0; i < s->nelems; i++) {
        const asst_desk_elem *e = &s->elems[i];
        ds4_buf_printf(&b, "%s{\"i\":%d,\"role\":", i ? "," : "", i + 1); ds4_json_escape(&b, short_role(e->role));
        ds4_buf_puts(&b, ",\"title\":"); ds4_json_escape(&b, e->title);
        ds4_buf_puts(&b, ",\"value\":"); ds4_json_escape(&b, e->value);
        ds4_buf_puts(&b, ",\"desc\":"); ds4_json_escape(&b, e->desc);
        ds4_buf_printf(&b, ",\"x\":%d,\"y\":%d,\"w\":%d,\"h\":%d,\"clickable\":%s,\"editable\":%s,\"focused\":%s,\"secure\":%s}",
                       e->x, e->y, e->w, e->h, e->clickable ? "true" : "false", e->editable ? "true" : "false",
                       e->focused ? "true" : "false", e->secure ? "true" : "false");
    }
    ds4_buf_puts(&b, "]}");
    return ds4_buf_take(&b);
}

bool asst_desktop_hit(const asst_desk_snap *s, int x, int y, char *label, size_t n) {
    if (label && n) label[0] = 0;
    if (!s || !s->elems || s->nelems <= 0) return false;
    int best = -1;
    long best_area = 0;
    for (int i = 0; i < s->nelems; i++) {
        const asst_desk_elem *e = &s->elems[i];
        if (!e->title[0] && !e->desc[0] && !e->value[0]) continue;
        if (x < e->x1 || x >= e->x1 + e->w || y < e->y1 || y >= e->y1 + e->h) continue;
        const long area = (long)e->w * e->h;
        if (best < 0 || area < best_area) { best = i; best_area = area; }
    }
    if (best < 0) return false;
    const asst_desk_elem *e = &s->elems[best];
    const char *txt = e->title[0] ? e->title : (e->desc[0] ? e->desc : e->value);
    if (label && n) snprintf(label, n, "%s", txt);
    return true;
}

/* 抓一张桌面帧: PNG 落工作区 .desktop/ + AX 控件树 + 存进最近帧缓存 */
static char *look_frame(int max_elems, int *ok, char *shot_out, size_t shot_n) {
    if (shot_out && shot_n) shot_out[0] = 0;
    char err[256] = "", ui_err[256] = "";
    ds4_buf png = {0};
    int sw = 0, sh = 0; double sc = 1.0;
    const bool shot = asst_desk_os_capture_png(&png, &sw, &sh, &sc, err, sizeof err);
    char rel[96] = "";
    bool saved = false;
    if (shot && png.len > 0 && asst_ws[0]) {
        char dir[ASST_PATH + 24]; snprintf(dir, sizeof dir, "%s/.desktop", asst_ws); mkdir(dir, 0700);
        static unsigned seq;
        snprintf(rel, sizeof rel, ".desktop/screen-%ld-%u.png", (long)time(NULL) % 100000, ++seq);
        char path[ASST_PATH + 128]; snprintf(path, sizeof path, "%s/%s", asst_ws, rel);
        saved = asst_write_file(path, png.ptr, png.len, 0600);
    }
    ds4_buf_free(&png);
    asst_desk_snap snap;
    const bool ui_ok = asst_desktop_probe_ui(&snap, max_elems, ui_err, sizeof ui_err);
    if (sw > 0 && snap.width <= 0) { snap.width = sw; snap.height = sh; snap.scale = sc; }
    snap.ts = (long)time(NULL);
    if (saved) {
        snprintf(snap.shot_rel, sizeof snap.shot_rel, "%s", rel);
        if (shot_out && shot_n) snprintf(shot_out, shot_n, "%s", rel);
    }
    frame_save(&snap);
    ds4_buf b = {0};
    if (saved) ds4_buf_printf(&b, "screenshot: %s\n", rel);
    else ds4_buf_printf(&b, "screenshot: none (%s)\n", shot ? "could not save file" : (err[0] ? err : "screen capture unavailable"));
    char *ut = asst_desktop_ui_text(&snap);
    ds4_buf_puts(&b, ut);
    free(ut);
    if (!ui_ok && ui_err[0]) ds4_buf_printf(&b, "accessibility_note: %s\n", ui_err);
    asst_desktop_snap_free(&snap);
    if (ok) *ok = saved || ui_ok;
    return ds4_buf_take(&b);
}

/* Turn-0 首帧自动上下文: Skydive 开启且用户发消息时自动抓一帧, 零额外往返即可看屏 */
char *asst_desktop_auto_context(bool zh, char *shot_rel_out, size_t sn) {
    if (shot_rel_out && sn) shot_rel_out[0] = 0;
    if (!asst_desktop_on()) return NULL;
    int ok = 0;
    char *frame = look_frame(45, &ok, shot_rel_out, sn);
    asst_desk_snap last;
    const bool have = asst_desktop_last_frame(&last);
    ds4_buf b = {0};
    if (zh) ds4_buf_printf(&b, "[桌面 Skydive: %s %dx%d · 前台: %s%s%s]\n",
                           asst_desk_os_platform(), have ? last.width : 0, have ? last.height : 0,
                           have && last.app[0] ? last.app : "未知",
                           have && last.title[0] ? " — " : "", have && last.title[0] ? last.title : "");
    else ds4_buf_printf(&b, "[desktop Skydive: %s %dx%d · frontmost: %s%s%s]\n",
                        asst_desk_os_platform(), have ? last.width : 0, have ? last.height : 0,
                        have && last.app[0] ? last.app : "unknown",
                        have && last.title[0] ? " — " : "", have && last.title[0] ? last.title : "");
    if (frame) { ds4_buf_puts(&b, frame); free(frame); }
    asst_desktop_snap_free(&last);
    return ds4_buf_take(&b);
}

static void settle_ms(int ms) {
    for (int t = 0; t < ms; t += 40) {
        if (asst_run_stopping()) break;
        usleep(40000);
    }
}

static void hud_act(const char *msg) { if (!asst_run_stopping()) asst_desk_hud_status(true, msg); }
char *asst_desktop_tool_exec(const char *sid, const char *tool, const char *args, int *ok) {
    (void)sid;
    *ok = 0;
    if (!asst_desktop_on()) return strdup("error: desktop Skydive mode is turned off\n");
    char err[256] = "";
    if (!strcmp(tool, "desktop_screen")) {
        long maxe = 80; asst_jint(args, "max_elements", &maxe);
        hud_act("Capturing screen...");
        return look_frame((int)maxe, ok, NULL, 0);
    }
    if (!strcmp(tool, "desktop_annotate")) {
        if (!asst_desktop_annotate(args, err, sizeof err)) {
            ds4_buf b = {0}; ds4_buf_printf(&b, "error: %s\n", err); return ds4_buf_take(&b);
        }
        *ok = 1;
        return strdup("ok: screen overlay updated\n");
    }
    bool done = false;
    int wait_ms = DESK_SETTLE_MS;
    if (!strcmp(tool, "desktop_click")) {
        long x = -1, y = -1, clicks = 1;
        char *btn = NULL, *mods = NULL;
        asst_jint(args, "x", &x); asst_jint(args, "y", &y); asst_jint(args, "clicks", &clicks);
        asst_jstr(args, "button", &btn); asst_jstr(args, "modifiers", &mods);
        if (x < 0 || y < 0) { free(btn); free(mods); return strdup("error: desktop_click requires x and y\n"); }
        char msg[96]; snprintf(msg, sizeof msg, "Click (%ld, %ld)", x, y);
        hud_act(msg);
        asst_desk_hud_ripple((int)x, (int)y, btn && !strcmp(btn, "right") ? "Right Click" : (clicks == 2 ? "Double Click" : "Click"));
        done = asst_desk_os_click((int)x, (int)y, btn ? btn : "left", (int)clicks, mods ? mods : "", err, sizeof err);
        free(btn); free(mods);
    } else if (!strcmp(tool, "desktop_drag")) {
        long x1 = -1, y1 = -1, x2 = -1, y2 = -1, ms = 300;
        asst_jint(args, "x1", &x1); asst_jint(args, "y1", &y1);
        asst_jint(args, "x2", &x2); asst_jint(args, "y2", &y2); asst_jint(args, "duration_ms", &ms);
        if (x1 < 0 || y1 < 0 || x2 < 0 || y2 < 0) return strdup("error: desktop_drag requires x1, y1, x2, y2\n");
        hud_act("Dragging...");
        asst_desk_hud_drag((int)x1, (int)y1, (int)x2, (int)y2);
        done = asst_desk_os_drag((int)x1, (int)y1, (int)x2, (int)y2, (int)ms, err, sizeof err);
    } else if (!strcmp(tool, "desktop_scroll")) {
        long x = -1, y = -1, dx = 0, dy = 0;
        asst_jint(args, "x", &x); asst_jint(args, "y", &y); asst_jint(args, "dx", &dx); asst_jint(args, "dy", &dy);
        if (x < 0 || y < 0) return strdup("error: desktop_scroll requires x and y\n");
        hud_act("Scrolling...");
        asst_desk_hud_ripple((int)x, (int)y, dy < 0 ? "Scroll Down" : dy > 0 ? "Scroll Up" : "Scroll");
        done = asst_desk_os_scroll((int)x, (int)y, (int)dx, (int)dy, err, sizeof err);
    } else if (!strcmp(tool, "desktop_type")) {
        char *txt = NULL; bool submit = false;
        asst_jstr(args, "text", &txt); asst_jbool(args, "submit", &submit);
        if (!txt || !txt[0]) { free(txt); return strdup("error: desktop_type requires text\n"); }
        hud_act("Typing...");
        done = asst_desk_os_type(txt, submit, err, sizeof err);
        free(txt);
    } else if (!strcmp(tool, "desktop_key")) {
        char *k = NULL; asst_jstr(args, "key", &k);
        if (!k || !k[0]) { free(k); return strdup("error: desktop_key requires key\n"); }
        char msg[96]; snprintf(msg, sizeof msg, "Key: %.64s", k);
        hud_act(msg);
        done = asst_desk_os_key(k, err, sizeof err);
        free(k);
    } else if (!strcmp(tool, "desktop_open_app")) {
        char *app = NULL; asst_jstr(args, "app", &app);
        if (!app || !app[0]) { free(app); return strdup("error: desktop_open_app requires app\n"); }
        char msg[96]; snprintf(msg, sizeof msg, "Open %.64s", app);
        hud_act(msg);
        done = asst_desk_os_open_app(app, err, sizeof err);
        wait_ms = DESK_APP_SETTLE_MS;
        free(app);
    } else {
        return strdup("error: unknown desktop tool\n");
    }
    if (!done) {
        ds4_buf b = {0}; ds4_buf_printf(&b, "error: %s\n", err[0] ? err : "desktop action failed");
        return ds4_buf_take(&b);
    }
    settle_ms(wait_ms);
    return look_frame(80, ok, NULL, 0);
}

/* 清洗 Markdown 符号用于语音朗读, 按完整 UTF-8 字符拷贝避免截断多字节中文 */
static size_t utf8_char_len(unsigned char c) { return c < 0x80 ? 1 : (c & 0xE0) == 0xC0 ? 2 : (c & 0xF0) == 0xE0 ? 3 : (c & 0xF8) == 0xF0 ? 4 : 1; }
static void clean_for_tts(const char *src, char *dst, size_t n) {
    size_t k = 0; bool in_code = false;
    for (const char *p = src; p && *p && k + 1 < n; ) {
        if (!strncmp(p, "```", 3)) { in_code = !in_code; p += 3; continue; }
        if (in_code) { p++; continue; }
        if (*p == '*' || *p == '`' || *p == '#' || *p == '~' || *p == '>') { p++; continue; }
        if (*p == '[' && strchr(p, ']')) { p++; continue; }
        if (*p == ']' && p[1] == '(') { const char *e = strchr(p + 2, ')'); if (e) { p = e + 1; continue; } }
        if (*p == '\n' || *p == '\r') { if (k && dst[k - 1] != ' ') dst[k++] = ' '; p++; continue; }
        size_t cl = utf8_char_len((unsigned char)*p);
        if (k + cl >= n) break;
        for (size_t i = 0; i < cl && *p; i++) dst[k++] = *p++;
    }
    dst[k] = 0;
}

static void put_u16_le(uint8_t *p, uint16_t v) { p[0] = (uint8_t)(v & 0xFF); p[1] = (uint8_t)(v >> 8); }
static void put_u32_le(uint8_t *p, uint32_t v) { p[0] = (uint8_t)v; p[1] = (uint8_t)(v >> 8); p[2] = (uint8_t)(v >> 16); p[3] = (uint8_t)(v >> 24); }

/* 复用仓内现有 asst_tts(macOS say / Linux Piper VITS GGUF) 合成 22050 Hz 单声道 WAV */
bool asst_desktop_tts_wav(const char *text, ds4_buf *wav, char *err, size_t errn) {
    if (!text || !text[0]) { if (err && errn) snprintf(err, errn, "empty text"); return false; }
    if (!asst_tts_kind()[0]) { if (err && errn) snprintf(err, errn, "no local TTS engine available"); return false; }
    char clean[DESK_TTS_MAX_BYTES + 16];
    clean_for_tts(text, clean, sizeof clean);
    if (!clean[0]) { if (err && errn) snprintf(err, errn, "nothing speakable"); return false; }
    char tmpdir[ASST_PATH + 32];
    if (asst_ws[0]) { snprintf(tmpdir, sizeof tmpdir, "%s/.desktop", asst_ws); mkdir(tmpdir, 0700); }
    else snprintf(tmpdir, sizeof tmpdir, "/tmp");
    size_t nsamples = 0;
    char voice[96] = "";
    pthread_mutex_lock(&g_tts_mu);
    int16_t *pcm = asst_tts(clean, tmpdir, &nsamples, voice, sizeof voice, err, errn);
    pthread_mutex_unlock(&g_tts_mu);
    if (!pcm || !nsamples) { free(pcm); return false; }
    const uint32_t data_bytes = (uint32_t)(nsamples * 2);
    uint8_t hdr[44];
    memcpy(hdr + 0, "RIFF", 4); put_u32_le(hdr + 4, 36 + data_bytes);
    memcpy(hdr + 8, "WAVE", 4); memcpy(hdr + 12, "fmt ", 4);
    put_u32_le(hdr + 16, 16); put_u16_le(hdr + 20, 1); put_u16_le(hdr + 22, 1);
    put_u32_le(hdr + 24, 22050); put_u32_le(hdr + 28, 22050 * 2);
    put_u16_le(hdr + 32, 2); put_u16_le(hdr + 34, 16);
    memcpy(hdr + 36, "data", 4); put_u32_le(hdr + 40, data_bytes);
    ds4_buf_append(wav, (const char *)hdr, 44);
    ds4_buf_append(wav, (const char *)pcm, data_bytes);
    free(pcm);
    return true;
}
