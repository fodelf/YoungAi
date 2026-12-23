/* tool_desktop_proxy_mac.c — macOS 下 young-studio 侧的 Skydive 后端代理:
 * 优先经 ~/.young/studio/skydive.sock 把权限检查、抓屏、控件树与键鼠操控转发给主包 YoungAi.app 执行,
 * 使系统设置中授予 YoungAi 的「屏幕录制」与「辅助功能」权限即时生效且全程一致;
 * 若未运行桌面客户端(纯终端起 young-studio 或离线单测), 则无缝回退到本进程 asst_desk_mac_*。 */
#ifdef __APPLE__
#include "../asst_desktop.h"
#include "young_paths.h"
#include <errno.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <sys/un.h>
#include <unistd.h>

static bool write_all(int fd, const void *buf, size_t n) {
    const uint8_t *p = (const uint8_t *)buf;
    while (n > 0) {
        ssize_t w = write(fd, p, n);
        if (w < 0) { if (errno == EINTR) continue; return false; }
        if (w == 0) return false;
        p += (size_t)w; n -= (size_t)w;
    }
    return true;
}

static bool read_exact(int fd, void *buf, size_t n) {
    uint8_t *p = (uint8_t *)buf;
    while (n > 0) {
        ssize_t r = read(fd, p, n);
        if (r < 0) { if (errno == EINTR) continue; return false; }
        if (r == 0) return false;
        p += (size_t)r; n -= (size_t)r;
    }
    return true;
}

static bool host_rpc(const char *req_json, ds4_buf *resp_json, ds4_buf *bin_out, int tmo_s) {
    char path[256] = "";
    if (!young_user_subpath("studio/skydive.sock", path, sizeof path)) return false;
    struct sockaddr_un sa;
    memset(&sa, 0, sizeof sa);
    if (strlen(path) >= sizeof sa.sun_path) return false;
    int fd = socket(AF_UNIX, SOCK_STREAM, 0);
    if (fd < 0) return false;
    struct timeval tv = { tmo_s > 0 ? tmo_s : 4, 0 };
    setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof tv);
    setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof tv);
    sa.sun_family = AF_UNIX;
    snprintf(sa.sun_path, sizeof sa.sun_path, "%s", path);
    if (connect(fd, (struct sockaddr *)&sa, sizeof sa) != 0) { close(fd); return false; }
    const bool sent = write_all(fd, req_json, strlen(req_json)) && write_all(fd, "\n", 1);
    if (!sent) { close(fd); return false; }
    char c;
    while (resp_json->len < 65536) {
        ssize_t r = read(fd, &c, 1);
        if (r < 0) { if (errno == EINTR) continue; close(fd); return false; }
        if (r == 0 || c == '\n') break;
        ds4_buf_putc(resp_json, c);
    }
    ds4_buf_putc(resp_json, 0);
    if (resp_json->len <= 1) { close(fd); return false; }
    int64_t blen = 0;
    if (bin_out && asst_jint(resp_json->ptr, "bin_len", &blen) && blen > 0 && blen < 32 * 1024 * 1024) {
        char *tmp = malloc((size_t)blen);
        if (!tmp || !read_exact(fd, tmp, (size_t)blen)) { free(tmp); close(fd); return false; }
        ds4_buf_append(bin_out, tmp, (size_t)blen);
        free(tmp);
    }
    close(fd);
    return true;
}

static bool j_bool(const char *j, const char *k) {
    bool v = false;
    return asst_jbool(j, k, &v) && v;
}

static void j_copy_str(const char *j, const char *k, char *out, size_t n) {
    if (!out || !n) return;
    out[0] = 0;
    char *v = NULL;
    if (asst_jstr(j, k, &v) && v) snprintf(out, n, "%s", v);
    free(v);
}

static double j_double(const char *j, const char *k, double def) {
    char key[64];
    snprintf(key, sizeof key, "\"%s\"", k);
    const char *p = strstr(j, key);
    if (!p) return def;
    p = strchr(p + strlen(key), ':');
    if (!p) return def;
    return strtod(p + 1, NULL);
}

static bool host_simple_action(const char *req, char *err, size_t errn, bool *handled) {
    ds4_buf r = {0};
    *handled = host_rpc(req, &r, NULL, 6);
    if (!*handled) { ds4_buf_free(&r); return false; }
    const bool ok = j_bool(r.ptr, "ok");
    if (!ok && err && errn) j_copy_str(r.ptr, "err", err, errn);
    ds4_buf_free(&r);
    return ok;
}

void asst_desk_os_probe_screen(void) {
    ds4_buf r = {0};
    if (host_rpc("{\"op\":\"perms\",\"probe\":true}", &r, NULL, 4)) { ds4_buf_free(&r); return; }
    ds4_buf_free(&r);
    asst_desk_mac_probe_screen();
}

void asst_desk_os_perms(bool *screen_perm, bool *ax_perm) {
    ds4_buf r = {0};
    if (host_rpc("{\"op\":\"perms\"}", &r, NULL, 3)) {
        if (screen_perm) *screen_perm = j_bool(r.ptr, "screen");
        if (ax_perm) *ax_perm = j_bool(r.ptr, "ax");
        ds4_buf_free(&r);
        return;
    }
    ds4_buf_free(&r);
    asst_desk_mac_perms(screen_perm, ax_perm);
}

bool asst_desk_os_request_perms(const char *which, char *err, size_t errn) {
    ds4_buf q = {0};
    ds4_buf_puts(&q, "{\"op\":\"request_perms\",\"which\":");
    ds4_json_escape(&q, which ? which : "");
    ds4_buf_putc(&q, '}');
    bool handled = false;
    const bool ok = host_simple_action(q.ptr, err, errn, &handled);
    ds4_buf_free(&q);
    if (handled) return ok;
    return asst_desk_mac_request_perms(which, err, errn);
}

void asst_desk_os_screen_size(int *w, int *h, double *scale) {
    asst_desk_mac_screen_size(w, h, scale);
}

void asst_desk_os_front_app(char *app, size_t an, char *bundle, size_t bn, char *title, size_t tn) {
    ds4_buf r = {0};
    if (host_rpc("{\"op\":\"perms\"}", &r, NULL, 3)) {
        j_copy_str(r.ptr, "app", app, an);
        j_copy_str(r.ptr, "bundle", bundle, bn);
        j_copy_str(r.ptr, "title", title, tn);
        ds4_buf_free(&r);
        return;
    }
    ds4_buf_free(&r);
    asst_desk_mac_front_app(app, an, bundle, bn, title, tn);
}

bool asst_desk_os_focused_secure(void) {
    ds4_buf r = {0};
    if (host_rpc("{\"op\":\"perms\"}", &r, NULL, 2)) {
        const bool sec = j_bool(r.ptr, "sec");
        ds4_buf_free(&r);
        return sec;
    }
    ds4_buf_free(&r);
    return asst_desk_mac_focused_secure();
}

bool asst_desk_os_capture_png(ds4_buf *png, int *w, int *h, double *scale, char *err, size_t errn) {
    ds4_buf r = {0}, bin = {0};
    if (host_rpc("{\"op\":\"capture\"}", &r, &bin, 9)) {
        int64_t iw = 0, ih = 0;
        if (w && asst_jint(r.ptr, "w", &iw)) *w = (int)iw;
        if (h && asst_jint(r.ptr, "h", &ih)) *h = (int)ih;
        if (scale) *scale = j_double(r.ptr, "scale", 1.0);
        const bool ok = j_bool(r.ptr, "ok") && bin.len > 0;
        if (ok) ds4_buf_append(png, bin.ptr, bin.len);
        else if (err && errn) j_copy_str(r.ptr, "err", err, errn);
        ds4_buf_free(&r); ds4_buf_free(&bin);
        return ok;
    }
    ds4_buf_free(&r); ds4_buf_free(&bin);
    return asst_desk_mac_capture_png(png, w, h, scale, err, errn);
}

bool asst_desk_os_ui_tree(asst_desk_snap *snap, int max_elems, char *err, size_t errn) {
    char req[96];
    snprintf(req, sizeof req, "{\"op\":\"ui\",\"max\":%d}", max_elems);
    ds4_buf r = {0}, bin = {0};
    if (host_rpc(req, &r, &bin, 6)) {
        int64_t iw = 0, ih = 0, cx = 0, cy = 0, ne = 0;
        if (asst_jint(r.ptr, "w", &iw)) snap->width = (int)iw;
        if (asst_jint(r.ptr, "h", &ih)) snap->height = (int)ih;
        snap->scale = j_double(r.ptr, "scale", 1.0);
        if (asst_jint(r.ptr, "cx", &cx)) snap->cursor_x = (int)cx;
        if (asst_jint(r.ptr, "cy", &cy)) snap->cursor_y = (int)cy;
        snap->focused_secure = j_bool(r.ptr, "sec");
        j_copy_str(r.ptr, "app", snap->app, sizeof snap->app);
        j_copy_str(r.ptr, "bundle", snap->bundle, sizeof snap->bundle);
        j_copy_str(r.ptr, "title", snap->title, sizeof snap->title);
        const bool ok = j_bool(r.ptr, "ok");
        if (ok && asst_jint(r.ptr, "nelems", &ne) && ne > 0 && bin.len == (size_t)ne * sizeof(asst_desk_elem)) {
            snap->elems = malloc(bin.len);
            if (snap->elems) { memcpy(snap->elems, bin.ptr, bin.len); snap->nelems = (int)ne; }
        }
        if (!ok && err && errn) j_copy_str(r.ptr, "err", err, errn);
        ds4_buf_free(&r); ds4_buf_free(&bin);
        return ok;
    }
    ds4_buf_free(&r); ds4_buf_free(&bin);
    return asst_desk_mac_ui_tree(snap, max_elems, err, errn);
}

bool asst_desk_os_click(int x, int y, const char *button, int clicks, const char *mods, char *err, size_t errn) {
    ds4_buf q = {0};
    ds4_buf_printf(&q, "{\"op\":\"click\",\"x\":%d,\"y\":%d,\"clicks\":%d,\"button\":", x, y, clicks);
    ds4_json_escape(&q, button ? button : "left");
    ds4_buf_puts(&q, ",\"mods\":"); ds4_json_escape(&q, mods ? mods : "");
    ds4_buf_putc(&q, '}');
    bool handled = false;
    const bool ok = host_simple_action(q.ptr, err, errn, &handled);
    ds4_buf_free(&q);
    return handled ? ok : asst_desk_mac_click(x, y, button, clicks, mods, err, errn);
}

bool asst_desk_os_drag(int x1, int y1, int x2, int y2, int ms, char *err, size_t errn) {
    char q[160];
    snprintf(q, sizeof q, "{\"op\":\"drag\",\"x1\":%d,\"y1\":%d,\"x2\":%d,\"y2\":%d,\"ms\":%d}", x1, y1, x2, y2, ms);
    bool handled = false;
    const bool ok = host_simple_action(q, err, errn, &handled);
    return handled ? ok : asst_desk_mac_drag(x1, y1, x2, y2, ms, err, errn);
}

bool asst_desk_os_scroll(int x, int y, int dx, int dy, char *err, size_t errn) {
    char q[128];
    snprintf(q, sizeof q, "{\"op\":\"scroll\",\"x\":%d,\"y\":%d,\"dx\":%d,\"dy\":%d}", x, y, dx, dy);
    bool handled = false;
    const bool ok = host_simple_action(q, err, errn, &handled);
    return handled ? ok : asst_desk_mac_scroll(x, y, dx, dy, err, errn);
}

bool asst_desk_os_type(const char *text, bool submit, char *err, size_t errn) {
    ds4_buf q = {0};
    ds4_buf_printf(&q, "{\"op\":\"type\",\"submit\":%s,\"text\":", submit ? "true" : "false");
    ds4_json_escape(&q, text ? text : "");
    ds4_buf_putc(&q, '}');
    bool handled = false;
    const bool ok = host_simple_action(q.ptr, err, errn, &handled);
    ds4_buf_free(&q);
    return handled ? ok : asst_desk_mac_type(text, submit, err, errn);
}

bool asst_desk_os_key(const char *key, char *err, size_t errn) {
    ds4_buf q = {0};
    ds4_buf_puts(&q, "{\"op\":\"key\",\"key\":");
    ds4_json_escape(&q, key ? key : "");
    ds4_buf_putc(&q, '}');
    bool handled = false;
    const bool ok = host_simple_action(q.ptr, err, errn, &handled);
    ds4_buf_free(&q);
    return handled ? ok : asst_desk_mac_key(key, err, errn);
}

bool asst_desk_os_open_app(const char *app, char *err, size_t errn) {
    ds4_buf q = {0};
    ds4_buf_puts(&q, "{\"op\":\"open_app\",\"app\":");
    ds4_json_escape(&q, app ? app : "");
    ds4_buf_putc(&q, '}');
    bool handled = false;
    const bool ok = host_simple_action(q.ptr, err, errn, &handled);
    ds4_buf_free(&q);
    return handled ? ok : asst_desk_mac_open_app(app, err, errn);
}
#else
typedef int young_desk_proxy_non_apple_dummy;
#endif
