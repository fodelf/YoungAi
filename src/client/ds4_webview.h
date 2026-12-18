/* ds4_webview.h — 跨平台纯 C 内嵌 WebView 抽象层。
 * 后端: macOS (Cocoa + WKWebView)、Linux (dlopen GTK3 + WebKitGTK)、Windows (Win32 + Edge WebView2 COM)。
 * 所有平台实现保持纯 C99(macOS 仅在系统强制的 Objective-C 壳使用 ARC .m)，无 C++ 与三方 webview 依赖。 */
#ifndef DS4_WEBVIEW_H
#define DS4_WEBVIEW_H

#include <stdbool.h>
#include <stddef.h>

typedef struct ds4_wv ds4_wv;

typedef void (*ds4_wv_msg_fn)(ds4_wv *w, const char *msg, void *ud);
typedef bool (*ds4_wv_before_close_fn)(ds4_wv *w, void *ud);
typedef void (*ds4_wv_close_fn)(ds4_wv *w, void *ud);
typedef void (*ds4_wv_task_fn)(ds4_wv *w, void *ud);

typedef struct {
    const char *title;
    const char *data_dir;
    const char *icon_path;
    const char *allowed_origin;
    int width;
    int height;
    bool devtools;
    ds4_wv_msg_fn on_msg;
    void *on_msg_ud;
    ds4_wv_before_close_fn on_before_close;
    void *on_before_close_ud;
    ds4_wv_close_fn on_close;
    void *on_close_ud;
} ds4_wv_cfg;

const char *ds4_wv_platform(void);
const char *ds4_wv_engine(void);

ds4_wv *ds4_wv_create(const ds4_wv_cfg *cfg, char *err, size_t err_len);
void ds4_wv_destroy(ds4_wv *w);

void ds4_wv_run(ds4_wv *w);
void ds4_wv_terminate(ds4_wv *w);
void ds4_wv_dispatch(ds4_wv *w, ds4_wv_task_fn fn, void *ud);

void ds4_wv_set_title(ds4_wv *w, const char *title);
void ds4_wv_activate(ds4_wv *w);
void ds4_wv_set_allowed_origin(ds4_wv *w, const char *origin);
void ds4_wv_init_js(ds4_wv *w, const char *js);
void ds4_wv_navigate(ds4_wv *w, const char *url);
void ds4_wv_set_html(ds4_wv *w, const char *html, const char *base_url);
void ds4_wv_eval(ds4_wv *w, const char *js);
void ds4_wv_reload(ds4_wv *w);
void ds4_wv_open_devtools(ds4_wv *w);
bool ds4_wv_confirm(ds4_wv *w, const char *title, const char *message,
                    const char *ok_label, const char *cancel_label);
bool ds4_wv_open_external(const char *url);

#endif
