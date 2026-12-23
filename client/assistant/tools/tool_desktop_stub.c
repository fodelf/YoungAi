/* tool_desktop_stub.c — 非 macOS 平台(Linux / Windows)的 Skydive 桌面后端诚实桩。
 * Linux 服务器(如无桌面 DGX Spark)与 Windows 交叉编译保持零告警、诚实回报平台能力边界。 */
#ifndef __APPLE__
#include "../asst_desktop.h"

bool asst_desk_os_supported(void) { return false; }

const char *asst_desk_os_platform(void) {
#ifdef _WIN32
    return "windows";
#else
    return "linux";
#endif
}

void asst_desk_os_perms(bool *screen_perm, bool *ax_perm) {
    if (screen_perm) *screen_perm = false;
    if (ax_perm) *ax_perm = false;
}
void asst_desk_os_probe_screen(void) {}

bool asst_desk_os_request_perms(const char *which, char *err, size_t errn) {
    (void)which;
    if (err && errn) snprintf(err, errn, "native Skydive desktop control is currently macOS-only");
    return false;
}

void asst_desk_os_screen_size(int *w, int *h, double *scale) {
    if (w) *w = 0;
    if (h) *h = 0;
    if (scale) *scale = 1.0;
}

void asst_desk_os_front_app(char *app, size_t an, char *bundle, size_t bn, char *title, size_t tn) {
    if (app && an) app[0] = 0;
    if (bundle && bn) bundle[0] = 0;
    if (title && tn) title[0] = 0;
}

bool asst_desk_os_focused_secure(void) { return false; }

bool asst_desk_os_capture_png(ds4_buf *png, int *w, int *h, double *scale, char *err, size_t errn) {
    (void)png;
    asst_desk_os_screen_size(w, h, scale);
    if (err && errn) snprintf(err, errn, "desktop screen capture is currently macOS-only");
    return false;
}

bool asst_desk_os_ui_tree(asst_desk_snap *snap, int max_elems, char *err, size_t errn) {
    (void)snap; (void)max_elems;
    if (err && errn) snprintf(err, errn, "desktop accessibility tree is currently macOS-only");
    return false;
}

bool asst_desk_os_click(int x, int y, const char *button, int clicks, const char *mods, char *err, size_t errn) {
    (void)x; (void)y; (void)button; (void)clicks; (void)mods;
    if (err && errn) snprintf(err, errn, "desktop click is currently macOS-only");
    return false;
}

bool asst_desk_os_drag(int x1, int y1, int x2, int y2, int ms, char *err, size_t errn) {
    (void)x1; (void)y1; (void)x2; (void)y2; (void)ms;
    if (err && errn) snprintf(err, errn, "desktop drag is currently macOS-only");
    return false;
}

bool asst_desk_os_scroll(int x, int y, int dx, int dy, char *err, size_t errn) {
    (void)x; (void)y; (void)dx; (void)dy;
    if (err && errn) snprintf(err, errn, "desktop scroll is currently macOS-only");
    return false;
}

bool asst_desk_os_type(const char *text, bool submit, char *err, size_t errn) {
    (void)text; (void)submit;
    if (err && errn) snprintf(err, errn, "desktop type is currently macOS-only");
    return false;
}

bool asst_desk_os_key(const char *key, char *err, size_t errn) {
    (void)key;
    if (err && errn) snprintf(err, errn, "desktop key is currently macOS-only");
    return false;
}

bool asst_desk_os_open_app(const char *app, char *err, size_t errn) {
    (void)app;
    if (err && errn) snprintf(err, errn, "desktop open_app is currently macOS-only");
    return false;
}
#endif
