/* client_wv_linux.c — Linux 原生客户端后端 (纯 C99 + dlopen GTK3 / WebKitGTK 4.1/4.0)。
 * 编译期零 GTK/WebKit 头文件与 pkg-config 依赖; 运行时动态解析 libgtk-3 与 libwebkit2gtk-4.1(回退 4.0)。
 * 支持: 浅色主题/底色(#ffffff)、持久化 DataManager、script-message-received 桥接、同源弹窗、
 * 外链 xdg-open、下载保存对话框、媒体流权限、F5/Ctrl+R 刷新、F12/Ctrl+Shift+I 开发者工具。 */
#include "client_internal.h"
#include <dlfcn.h>
#include <errno.h>
#include <pwd.h>
#include <signal.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

typedef int gboolean;
typedef unsigned long gulong;
typedef void *gpointer;
typedef struct { double red, green, blue, alpha; } ds4_gdk_rgba;
typedef struct {
    int type; void *window; int8_t send_event; uint32_t time;
    unsigned state; unsigned keyval;
} ds4_gdk_key;

enum {
    DS4_GTK_WINDOW_TOPLEVEL = 0, DS4_GTK_FILE_CHOOSER_ACTION_SAVE = 1,
    DS4_GTK_RESPONSE_ACCEPT = -3, DS4_GTK_RESPONSE_CANCEL = -6,
    DS4_GDK_SHIFT_MASK = 1, DS4_GDK_CONTROL_MASK = 4,
    DS4_GDK_KEY_F5 = 0xffc2, DS4_GDK_KEY_F12 = 0xffc9,
    DS4_GDK_KEY_R = 0x52, DS4_GDK_KEY_r = 0x72,
    DS4_GDK_KEY_I = 0x49, DS4_GDK_KEY_i = 0x69,
    DS4_GDK_KEY_Q = 0x51, DS4_GDK_KEY_q = 0x71,
    DS4_WEBKIT_POLICY_NEW_WINDOW = 1, DS4_WEBKIT_INJECT_ALL_FRAMES = 0,
    DS4_WEBKIT_INJECT_DOC_START = 0, DS4_WEBKIT_HW_ACCEL_NEVER = 2
};
typedef struct { int x, y, width, height; } ds4_gdk_rect;

typedef struct {
    void *h_glib, *h_gobj, *h_gtk, *h_wk, *h_jsc;
    unsigned (*g_idle_add)(gboolean (*fn)(gpointer), gpointer);
    unsigned (*g_timeout_add)(unsigned interval, gboolean (*fn)(gpointer), gpointer);
    void (*g_free)(gpointer);
    gulong (*g_signal_connect_data)(gpointer, const char *, void (*)(void), gpointer, void (*)(void), int);
    void (*g_object_set)(gpointer, const char *, ...);
    gpointer (*g_object_new)(size_t, const char *, ...);
    void (*g_object_unref)(gpointer);
    gboolean (*gtk_init_check)(int *, char ***);
    void *(*gtk_window_new)(int);
    void (*gtk_window_set_title)(void *, const char *);
    void (*gtk_window_set_default_size)(void *, int, int);
    gboolean (*gtk_window_set_icon_from_file)(void *, const char *, void **);
    void (*gtk_window_present)(void *);
    void (*gtk_window_deiconify)(void *);
    void (*gtk_window_set_position)(void *, int);
    void *(*gdk_disp_def)(void);
    void *(*gdk_mon_prim)(void *);
    void *(*gdk_mon_get)(void *, int);
    void (*gdk_mon_wa)(void *, ds4_gdk_rect *);
    void *(*gdk_scr_def)(void);
    int (*gdk_scr_w)(void);
    int (*gdk_scr_h)(void);
    void (*gtk_container_add)(void *, void *);
    void (*gtk_widget_show_all)(void *);
    void (*gtk_widget_destroy)(void *);
    void (*gtk_main)(void);
    void (*gtk_main_quit)(void);
    void *(*gtk_settings_get_default)(void);
    void *(*gtk_file_chooser_dialog_new)(const char *, void *, int, const char *, ...);
    void (*gtk_file_chooser_set_current_name)(void *, const char *);
    gboolean (*gtk_file_chooser_set_current_folder)(void *, const char *);
    char *(*gtk_file_chooser_get_filename)(void *);
    int (*gtk_dialog_run)(void *);
    void *(*gtk_msg_dialog_new)(void *, int, int, int, const char *, ...);
    void *(*wk_data_mgr_new)(const char *, ...);
    void *(*wk_ctx_new_with_dm)(void *);
    void *(*wk_ucm_new)(void);
    gboolean (*wk_ucm_reg_msg)(void *, const char *);
    void (*wk_ucm_add_script)(void *, void *);
    void *(*wk_user_script_new)(const char *, int, int, const char *const *, const char *const *);
    void (*wk_user_script_unref)(void *);
    size_t (*wk_webview_get_type)(void);
    void *(*wk_webview_new_with_ctx)(void *);
    void *(*wk_webview_get_settings)(void *);
    void (*wk_set_devtools)(void *, gboolean);
    void (*wk_set_js)(void *, gboolean);
    void (*wk_set_webgl)(void *, gboolean);
    void (*wk_set_media)(void *, gboolean);
    void (*wk_set_clipboard)(void *, gboolean);
    void (*wk_set_hw_accel)(void *, int);
    void (*wk_set_bg)(void *, const ds4_gdk_rgba *);
    void (*wk_load_uri)(void *, const char *);
    void (*wk_load_html)(void *, const char *, const char *);
    void (*wk_reload)(void *);
    void *(*wk_get_inspector)(void *);
    void (*wk_inspector_show)(void *);
    void (*wk_eval_js)(void *, const char *, ptrdiff_t, const char *, const char *, void *, void (*)(void), gpointer);
    void (*wk_run_js)(void *, const char *, void *, void (*)(void), gpointer);
    void *(*wk_js_res_get_val)(void *);
    char *(*jsc_val_to_str)(void *);
    void (*wk_perm_allow)(void *);
    void (*wk_perm_deny)(void *);
    void (*wk_policy_ignore)(void *);
    void *(*wk_nav_policy_get_act)(void *);
    void *(*wk_nav_act_get_req)(void *);
    const char *(*wk_uri_req_get_uri)(void *);
    void (*wk_dl_set_dest)(void *, const char *);
    void (*wk_dl_cancel)(void *);
} linux_api;

struct ds4_wv {
    linux_api api;
    void *win, *wv, *ctx, *ucm;
    char allowed_origin[128];
    bool devtools, terminated, closing_confirmed;
    ds4_wv_msg_fn on_msg; void *on_msg_ud;
    ds4_wv_before_close_fn on_before_close; void *on_before_close_ud;
    ds4_wv_close_fn on_close; void *on_close_ud;
};

typedef struct { ds4_wv *w; ds4_wv_task_fn fn; gpointer ud; } idle_task;
static volatile sig_atomic_t g_sig_quit = 0;

static void on_posix_sig(int sig) { (void)sig; g_sig_quit = 1; }

static gboolean sig_poll_cb(gpointer ud) {
    ds4_wv *w = (ds4_wv *)ud;
    if (g_sig_quit && w && !w->terminated) {
        if (w->on_close) {
            ds4_wv_close_fn cb = w->on_close; void *cud = w->on_close_ud;
            w->on_close = NULL; cb(w, cud);
        }
        ds4_wv_terminate(w);
        return 0;
    }
    return 1;
}

static void *dl_sym_any(void *h1, void *h2, const char *name) {
    void *p = h1 ? dlsym(h1, name) : NULL;
    if (!p && h2) p = dlsym(h2, name);
    return p ? p : dlsym(RTLD_DEFAULT, name);
}

typedef struct { size_t off; const char *name; int lib; bool req; } sym_spec;

static bool load_linux_api(linux_api *a, char *err, size_t en) {
    a->h_glib = dlopen("libglib-2.0.so.0", RTLD_LAZY | RTLD_GLOBAL);
    a->h_gobj = dlopen("libgobject-2.0.so.0", RTLD_LAZY | RTLD_GLOBAL);
    a->h_gtk = dlopen("libgtk-3.so.0", RTLD_LAZY | RTLD_GLOBAL);
    a->h_wk = dlopen("libwebkit2gtk-4.1.so.0", RTLD_LAZY | RTLD_GLOBAL);
    a->h_jsc = dlopen("libjavascriptcoregtk-4.1.so.0", RTLD_LAZY | RTLD_GLOBAL);
    if (!a->h_wk) {
        a->h_wk = dlopen("libwebkit2gtk-4.0.so.0", RTLD_LAZY | RTLD_GLOBAL);
        a->h_jsc = dlopen("libjavascriptcoregtk-4.0.so.0", RTLD_LAZY | RTLD_GLOBAL);
    }
    if (!a->h_glib || !a->h_gobj || !a->h_gtk || !a->h_wk) {
        snprintf(err, en, "缺少 GTK3 或 WebKitGTK 运行库(libgtk-3-0 / libwebkit2gtk-4.1-0): %s",
                 dlerror() ? dlerror() : "unknown");
        return false;
    }
    static const sym_spec specs[] = {
        { offsetof(linux_api, g_idle_add), "g_idle_add", 0, true },
        { offsetof(linux_api, g_timeout_add), "g_timeout_add", 0, true },
        { offsetof(linux_api, g_free), "g_free", 0, true },
        { offsetof(linux_api, g_signal_connect_data), "g_signal_connect_data", 1, true },
        { offsetof(linux_api, g_object_set), "g_object_set", 1, true },
        { offsetof(linux_api, g_object_new), "g_object_new", 1, true },
        { offsetof(linux_api, g_object_unref), "g_object_unref", 1, true },
        { offsetof(linux_api, gtk_init_check), "gtk_init_check", 2, true },
        { offsetof(linux_api, gtk_window_new), "gtk_window_new", 2, true },
        { offsetof(linux_api, gtk_window_set_title), "gtk_window_set_title", 2, true },
        { offsetof(linux_api, gtk_window_set_default_size), "gtk_window_set_default_size", 2, true },
        { offsetof(linux_api, gtk_window_set_icon_from_file), "gtk_window_set_icon_from_file", 2, false },
        { offsetof(linux_api, gtk_window_present), "gtk_window_present", 2, false },
        { offsetof(linux_api, gtk_window_deiconify), "gtk_window_deiconify", 2, false },
        { offsetof(linux_api, gtk_window_set_position), "gtk_window_set_position", 2, false },
        { offsetof(linux_api, gdk_disp_def), "gdk_display_get_default", 2, false },
        { offsetof(linux_api, gdk_mon_prim), "gdk_display_get_primary_monitor", 2, false },
        { offsetof(linux_api, gdk_mon_get), "gdk_display_get_monitor", 2, false },
        { offsetof(linux_api, gdk_mon_wa), "gdk_monitor_get_workarea", 2, false },
        { offsetof(linux_api, gdk_scr_def), "gdk_screen_get_default", 2, false },
        { offsetof(linux_api, gdk_scr_w), "gdk_screen_width", 2, false },
        { offsetof(linux_api, gdk_scr_h), "gdk_screen_height", 2, false },
        { offsetof(linux_api, gtk_container_add), "gtk_container_add", 2, true },
        { offsetof(linux_api, gtk_widget_show_all), "gtk_widget_show_all", 2, true },
        { offsetof(linux_api, gtk_widget_destroy), "gtk_widget_destroy", 2, true },
        { offsetof(linux_api, gtk_main), "gtk_main", 2, true },
        { offsetof(linux_api, gtk_main_quit), "gtk_main_quit", 2, true },
        { offsetof(linux_api, gtk_settings_get_default), "gtk_settings_get_default", 2, false },
        { offsetof(linux_api, gtk_file_chooser_dialog_new), "gtk_file_chooser_dialog_new", 2, false },
        { offsetof(linux_api, gtk_file_chooser_set_current_name), "gtk_file_chooser_set_current_name", 2, false },
        { offsetof(linux_api, gtk_file_chooser_set_current_folder), "gtk_file_chooser_set_current_folder", 2, false },
        { offsetof(linux_api, gtk_file_chooser_get_filename), "gtk_file_chooser_get_filename", 2, false },
        { offsetof(linux_api, gtk_dialog_run), "gtk_dialog_run", 2, false },
        { offsetof(linux_api, gtk_msg_dialog_new), "gtk_message_dialog_new", 2, false },
        { offsetof(linux_api, wk_data_mgr_new), "webkit_website_data_manager_new", 3, true },
        { offsetof(linux_api, wk_ctx_new_with_dm), "webkit_web_context_new_with_website_data_manager", 3, true },
        { offsetof(linux_api, wk_ucm_new), "webkit_user_content_manager_new", 3, true },
        { offsetof(linux_api, wk_ucm_reg_msg), "webkit_user_content_manager_register_script_message_handler", 3, true },
        { offsetof(linux_api, wk_ucm_add_script), "webkit_user_content_manager_add_script", 3, true },
        { offsetof(linux_api, wk_user_script_new), "webkit_user_script_new", 3, true },
        { offsetof(linux_api, wk_user_script_unref), "webkit_user_script_unref", 3, true },
        { offsetof(linux_api, wk_webview_get_type), "webkit_web_view_get_type", 3, true },
        { offsetof(linux_api, wk_webview_new_with_ctx), "webkit_web_view_new_with_context", 3, false },
        { offsetof(linux_api, wk_webview_get_settings), "webkit_web_view_get_settings", 3, true },
        { offsetof(linux_api, wk_set_devtools), "webkit_settings_set_enable_developer_extras", 3, true },
        { offsetof(linux_api, wk_set_js), "webkit_settings_set_enable_javascript", 3, true },
        { offsetof(linux_api, wk_set_webgl), "webkit_settings_set_enable_webgl", 3, true },
        { offsetof(linux_api, wk_set_media), "webkit_settings_set_enable_media_stream", 3, false },
        { offsetof(linux_api, wk_set_clipboard), "webkit_settings_set_javascript_can_access_clipboard", 3, false },
        { offsetof(linux_api, wk_set_hw_accel), "webkit_settings_set_hardware_acceleration_policy", 3, false },
        { offsetof(linux_api, wk_set_bg), "webkit_web_view_set_background_color", 3, true },
        { offsetof(linux_api, wk_load_uri), "webkit_web_view_load_uri", 3, true },
        { offsetof(linux_api, wk_load_html), "webkit_web_view_load_html", 3, true },
        { offsetof(linux_api, wk_reload), "webkit_web_view_reload", 3, true },
        { offsetof(linux_api, wk_get_inspector), "webkit_web_view_get_inspector", 3, true },
        { offsetof(linux_api, wk_inspector_show), "webkit_web_inspector_show", 3, true },
        { offsetof(linux_api, wk_eval_js), "webkit_web_view_evaluate_javascript", 3, false },
        { offsetof(linux_api, wk_run_js), "webkit_web_view_run_javascript", 3, false },
        { offsetof(linux_api, wk_js_res_get_val), "webkit_javascript_result_get_js_value", 3, true },
        { offsetof(linux_api, jsc_val_to_str), "jsc_value_to_string", 4, true },
        { offsetof(linux_api, wk_perm_allow), "webkit_permission_request_allow", 3, true },
        { offsetof(linux_api, wk_perm_deny), "webkit_permission_request_deny", 3, true },
        { offsetof(linux_api, wk_policy_ignore), "webkit_policy_decision_ignore", 3, true },
        { offsetof(linux_api, wk_nav_policy_get_act), "webkit_navigation_policy_decision_get_navigation_action", 3, true },
        { offsetof(linux_api, wk_nav_act_get_req), "webkit_navigation_action_get_request", 3, true },
        { offsetof(linux_api, wk_uri_req_get_uri), "webkit_uri_request_get_uri", 3, true },
        { offsetof(linux_api, wk_dl_set_dest), "webkit_download_set_destination", 3, false },
        { offsetof(linux_api, wk_dl_cancel), "webkit_download_cancel", 3, false }
    };
    void *libs[5] = { a->h_glib, a->h_gobj, a->h_gtk, a->h_wk, a->h_jsc };
    for (size_t i = 0; i < sizeof specs / sizeof specs[0]; i++) {
        void *p = dl_sym_any(libs[specs[i].lib], a->h_wk, specs[i].name);
        if (!p && specs[i].req) { snprintf(err, en, "缺少符号 %s", specs[i].name); return false; }
        memcpy((char *)a + specs[i].off, &p, sizeof p);
    }
    if ((!a->wk_eval_js && !a->wk_run_js) || !a->jsc_val_to_str) {
        snprintf(err, en, "WebKitGTK 缺少 JavaScript 执行接口");
        return false;
    }
    return true;
}

static void sig_connect(linux_api *a, gpointer obj, const char *sig, void (*cb)(void), gpointer ud) {
    a->g_signal_connect_data(obj, sig, cb, ud, NULL, 0);
}

static gboolean on_win_delete(void *win, void *ev, gpointer ud) {
    (void)win; (void)ev;
    ds4_wv *w = (ds4_wv *)ud;
    if (!w || w->terminated || w->closing_confirmed || !w->on_before_close) return 0;
    if (!w->on_before_close(w, w->on_before_close_ud)) return 1;
    w->closing_confirmed = true;
    return 0;
}

static void on_win_destroy(void *win, gpointer ud) {
    (void)win;
    ds4_wv *w = (ds4_wv *)ud;
    if (w->on_close) {
        ds4_wv_close_fn cb = w->on_close;
        void *cud = w->on_close_ud;
        w->on_close = NULL;
        cb(w, cud);
    }
    ds4_wv_terminate(w);
}

static void on_script_msg(void *ucm, void *js_res, gpointer ud) {
    (void)ucm;
    ds4_wv *w = (ds4_wv *)ud;
    if (!w->on_msg || !js_res) return;
    void *val = w->api.wk_js_res_get_val(js_res);
    if (!val) return;
    char *s = w->api.jsc_val_to_str(val);
    if (s) {
        w->on_msg(w, s, w->on_msg_ud);
        w->api.g_free(s);
    }
}

static gboolean on_perm_req(void *wv, void *req, gpointer ud) {
    (void)wv;
    ds4_wv *w = (ds4_wv *)ud;
    w->api.wk_perm_allow(req);
    return 1;
}

static gboolean on_decide_policy(void *wv, void *dec, int type, gpointer ud) {
    (void)wv;
    ds4_wv *w = (ds4_wv *)ud;
    if (type != DS4_WEBKIT_POLICY_NEW_WINDOW) return 0;
    void *act = w->api.wk_nav_policy_get_act(dec);
    void *req = act ? w->api.wk_nav_act_get_req(act) : NULL;
    const char *uri = req ? w->api.wk_uri_req_get_uri(req) : NULL;
    if (!uri || !uri[0]) return 0;
    if (ds4_client_is_same_origin(uri, w->allowed_origin)) {
        void *pwin = w->api.gtk_window_new(DS4_GTK_WINDOW_TOPLEVEL);
        w->api.gtk_window_set_default_size(pwin, 960, 720);
        w->api.gtk_window_set_title(pwin, "YoungAi");
        void *pwv = w->api.wk_webview_new_with_ctx
            ? w->api.wk_webview_new_with_ctx(w->ctx)
            : w->api.g_object_new(w->api.wk_webview_get_type(), "web-context", w->ctx, NULL);
        ds4_gdk_rgba bg = { 1.0, 1.0, 1.0, 1.0 };
        w->api.wk_set_bg(pwv, &bg);
        if (w->api.wk_set_hw_accel) w->api.wk_set_hw_accel(w->api.wk_webview_get_settings(pwv), DS4_WEBKIT_HW_ACCEL_NEVER);
        w->api.gtk_container_add(pwin, pwv);
        w->api.gtk_widget_show_all(pwin);
        w->api.wk_load_uri(pwv, uri);
        w->api.wk_policy_ignore(dec);
        return 1;
    }
    if (ds4_client_is_external_url(uri, w->allowed_origin)) {
        ds4_wv_open_external(uri); w->api.wk_policy_ignore(dec); return 1;
    }
    return 0;
}

static gboolean on_dl_decide_dest(void *dl, const char *suggested, gpointer ud) {
    ds4_wv *w = (ds4_wv *)ud;
    if (!w->api.gtk_file_chooser_dialog_new || !w->api.wk_dl_set_dest) return 0;
    void *dlg = w->api.gtk_file_chooser_dialog_new(
        "保存文件 / Save File", w->win, DS4_GTK_FILE_CHOOSER_ACTION_SAVE,
        "_Cancel", DS4_GTK_RESPONSE_CANCEL, "_Save", DS4_GTK_RESPONSE_ACCEPT, NULL);
    if (!dlg) return 0;
    if (w->api.gtk_file_chooser_set_current_name && suggested && suggested[0])
        w->api.gtk_file_chooser_set_current_name(dlg, suggested);
    const struct passwd *pw = getpwuid(getuid());
    if (pw && pw->pw_dir && w->api.gtk_file_chooser_set_current_folder) {
        char dldir[DS4_CLIENT_PATH]; snprintf(dldir, sizeof dldir, "%s/Downloads", pw->pw_dir);
        w->api.gtk_file_chooser_set_current_folder(dlg, dldir);
    }
    if (w->api.gtk_dialog_run(dlg) == DS4_GTK_RESPONSE_ACCEPT && w->api.gtk_file_chooser_get_filename) {
        char *fn = w->api.gtk_file_chooser_get_filename(dlg);
        if (fn) {
            size_t fl = strlen(fn); char *uri = malloc(fl + 16);
            if (uri) { snprintf(uri, fl + 16, "file://%s", fn); w->api.wk_dl_set_dest(dl, uri); free(uri); }
            w->api.g_free(fn);
        }
    } else if (w->api.wk_dl_cancel) w->api.wk_dl_cancel(dl);
    w->api.gtk_widget_destroy(dlg);
    return 1;
}
static void on_dl_started(void *ctx, void *dl, gpointer ud) {
    (void)ctx; ds4_wv *w = (ds4_wv *)ud;
    sig_connect(&w->api, dl, "decide-destination", (void (*)(void))on_dl_decide_dest, w);
}
static gboolean on_key_press(void *win, ds4_gdk_key *ev, gpointer ud) {
    (void)win; ds4_wv *w = (ds4_wv *)ud;
    if (!ev) return 0;
    unsigned mods = ev->state & (DS4_GDK_CONTROL_MASK | DS4_GDK_SHIFT_MASK);
    if (ev->keyval == DS4_GDK_KEY_F5 || ((mods & DS4_GDK_CONTROL_MASK) &&
        (ev->keyval == DS4_GDK_KEY_r || ev->keyval == DS4_GDK_KEY_R))) { ds4_wv_reload(w); return 1; }
    if (w->devtools && (ev->keyval == DS4_GDK_KEY_F12 ||
        (mods == (DS4_GDK_CONTROL_MASK | DS4_GDK_SHIFT_MASK) &&
         (ev->keyval == DS4_GDK_KEY_i || ev->keyval == DS4_GDK_KEY_I)))) { ds4_wv_open_devtools(w); return 1; }
    if ((mods & DS4_GDK_CONTROL_MASK) && (ev->keyval == DS4_GDK_KEY_q || ev->keyval == DS4_GDK_KEY_Q)) {
        on_win_destroy(win, w); return 1;
    }
    return 0;
}
static gboolean idle_dispatch_cb(gpointer ud) {
    idle_task *t = (idle_task *)ud; t->fn(t->w, t->ud); free(t); return 0;
}
const char *ds4_wv_platform(void) { return "linux"; }
const char *ds4_wv_engine(void) { return "WebKitGTK"; }

static void query_workarea(const linux_api *a, int *wa_w, int *wa_h) {
    void *disp = a->gdk_disp_def ? a->gdk_disp_def() : NULL;
    void *mon = (disp && a->gdk_mon_prim) ? a->gdk_mon_prim(disp) : ((disp && a->gdk_mon_get) ? a->gdk_mon_get(disp, 0) : NULL);
    if (mon && a->gdk_mon_wa) {
        ds4_gdk_rect rc = {0}; a->gdk_mon_wa(mon, &rc);
        if (rc.width > 0 && rc.height > 0) { *wa_w = rc.width; *wa_h = rc.height; return; }
    }
    if (a->gdk_scr_def && a->gdk_scr_def() && a->gdk_scr_w && a->gdk_scr_h) {
        *wa_w = a->gdk_scr_w(); *wa_h = a->gdk_scr_h();
    }
}

static bool create_gtk_widgets(ds4_wv *w, const ds4_wv_cfg *cfg) {
    if (w->api.gtk_settings_get_default) {
        void *gset = w->api.gtk_settings_get_default();
        if (gset) w->api.g_object_set(gset, "gtk-application-prefer-dark-theme", 0, NULL);
    }
    if (cfg->data_dir && cfg->data_dir[0]) {
        char ddir[DS4_CLIENT_PATH], cdir[DS4_CLIENT_PATH];
        snprintf(ddir, sizeof ddir, "%s/webkit-data", cfg->data_dir);
        snprintf(cdir, sizeof cdir, "%s/webkit-cache", cfg->data_dir);
        mkdir(ddir, 0700); mkdir(cdir, 0700);
        void *dm = w->api.wk_data_mgr_new("base-data-directory", ddir, "base-cache-directory", cdir, NULL);
        w->ctx = w->api.wk_ctx_new_with_dm(dm); w->api.g_object_unref(dm);
    } else {
        void *dm = w->api.wk_data_mgr_new(NULL);
        w->ctx = w->api.wk_ctx_new_with_dm(dm); w->api.g_object_unref(dm);
    }
    sig_connect(&w->api, w->ctx, "download-started", (void (*)(void))on_dl_started, w);
    w->ucm = w->api.wk_ucm_new();
    w->api.wk_ucm_reg_msg(w->ucm, "youngClient");
    w->api.wk_ucm_reg_msg(w->ucm, "ds4Client");
    sig_connect(&w->api, w->ucm, "script-message-received::youngClient", (void (*)(void))on_script_msg, w);
    sig_connect(&w->api, w->ucm, "script-message-received::ds4Client", (void (*)(void))on_script_msg, w);
    w->wv = w->api.g_object_new(w->api.wk_webview_get_type(),
                                "web-context", w->ctx, "user-content-manager", w->ucm, NULL);
    void *ws = w->api.wk_webview_get_settings(w->wv);
    w->api.wk_set_js(ws, 1); w->api.wk_set_webgl(ws, 1);
    if (w->api.wk_set_hw_accel) w->api.wk_set_hw_accel(ws, DS4_WEBKIT_HW_ACCEL_NEVER);
    w->api.wk_set_devtools(ws, cfg->devtools ? 1 : 0);
    if (w->api.wk_set_media) w->api.wk_set_media(ws, 1);
    if (w->api.wk_set_clipboard) w->api.wk_set_clipboard(ws, 1);
    ds4_gdk_rgba bg = { 1.0, 1.0, 1.0, 1.0 };
    w->api.wk_set_bg(w->wv, &bg);
    sig_connect(&w->api, w->wv, "permission-request", (void (*)(void))on_perm_req, w);
    sig_connect(&w->api, w->wv, "decide-policy", (void (*)(void))on_decide_policy, w);
    w->win = w->api.gtk_window_new(DS4_GTK_WINDOW_TOPLEVEL);
    w->api.gtk_window_set_title(w->win, cfg->title ? cfg->title : "YoungAi");
    int wa_w = 0, wa_h = 0, win_w = 0, win_h = 0;
    query_workarea(&w->api, &wa_w, &wa_h);
    ds4_client_fit_window_size(wa_w, wa_h, cfg->width, cfg->height, &win_w, &win_h);
    w->api.gtk_window_set_default_size(w->win, win_w, win_h);
    if (w->api.gtk_window_set_position) w->api.gtk_window_set_position(w->win, 1);
    if (cfg->icon_path && cfg->icon_path[0] && w->api.gtk_window_set_icon_from_file) {
        w->api.gtk_window_set_icon_from_file(w->win, cfg->icon_path, NULL);
    }
    sig_connect(&w->api, w->win, "delete-event", (void (*)(void))on_win_delete, w);
    sig_connect(&w->api, w->win, "destroy", (void (*)(void))on_win_destroy, w);
    sig_connect(&w->api, w->win, "key-press-event", (void (*)(void))on_key_press, w);
    w->api.gtk_container_add(w->win, w->wv); w->api.gtk_widget_show_all(w->win);
    return true;
}

ds4_wv *ds4_wv_create(const ds4_wv_cfg *cfg, char *err, size_t err_len) {
    if (!cfg) { snprintf(err, err_len, "cfg is NULL"); return NULL; }
    ds4_wv *w = calloc(1, sizeof *w);
    if (!w) { snprintf(err, err_len, "out of memory"); return NULL; }
    if (!load_linux_api(&w->api, err, err_len)) { free(w); return NULL; }
    char arg0[] = "youngai";
    char *argv_arr[] = { arg0, NULL };
    int argc = 1; char **argv = argv_arr;
    if (!w->api.gtk_init_check(&argc, &argv)) {
        snprintf(err, err_len, "GTK3 初始化失败（请确认 DISPLAY / WAYLAND_DISPLAY 可用）");
        free(w); return NULL;
    }
    w->devtools = cfg->devtools;
    w->on_msg = cfg->on_msg; w->on_msg_ud = cfg->on_msg_ud;
    w->on_before_close = cfg->on_before_close; w->on_before_close_ud = cfg->on_before_close_ud;
    w->on_close = cfg->on_close; w->on_close_ud = cfg->on_close_ud;
    snprintf(w->allowed_origin, sizeof w->allowed_origin, "%s", cfg->allowed_origin ? cfg->allowed_origin : "");
    create_gtk_widgets(w, cfg);
    signal(SIGINT, on_posix_sig); signal(SIGTERM, on_posix_sig);
    w->api.g_timeout_add(100, sig_poll_cb, w);
    return w;
}

void ds4_wv_destroy(ds4_wv *w) {
    if (!w) return;
    if (w->ucm) w->api.g_object_unref(w->ucm);
    if (w->ctx) w->api.g_object_unref(w->ctx);
    free(w);
}

void ds4_wv_run(ds4_wv *w) { if (w) w->api.gtk_main(); }

void ds4_wv_terminate(ds4_wv *w) {
    if (!w || w->terminated) return;
    w->terminated = true;
    w->api.gtk_main_quit();
}

void ds4_wv_dispatch(ds4_wv *w, ds4_wv_task_fn fn, void *ud) {
    if (!w || !fn) return;
    idle_task *t = malloc(sizeof *t);
    if (!t) return;
    t->w = w; t->fn = fn; t->ud = ud;
    w->api.g_idle_add(idle_dispatch_cb, t);
}

void ds4_wv_set_title(ds4_wv *w, const char *title) { if (w && w->win && title) w->api.gtk_window_set_title(w->win, title); }
void ds4_wv_activate(ds4_wv *w) {
    if (!w || !w->win) return;
    if (w->api.gtk_window_deiconify) w->api.gtk_window_deiconify(w->win);
    if (w->api.gtk_window_present) w->api.gtk_window_present(w->win);
}
void ds4_wv_set_allowed_origin(ds4_wv *w, const char *o) { if (w) snprintf(w->allowed_origin, sizeof w->allowed_origin, "%s", o ? o : ""); }
void ds4_wv_init_js(ds4_wv *w, const char *js) {
    if (!w || !w->ucm || !js) return;
    void *s = w->api.wk_user_script_new(js, DS4_WEBKIT_INJECT_ALL_FRAMES, DS4_WEBKIT_INJECT_DOC_START, NULL, NULL);
    if (s) { w->api.wk_ucm_add_script(w->ucm, s); w->api.wk_user_script_unref(s); }
}
void ds4_wv_navigate(ds4_wv *w, const char *url) { if (w && w->wv && url) w->api.wk_load_uri(w->wv, url); }
void ds4_wv_set_html(ds4_wv *w, const char *html, const char *base_url) { if (w && w->wv && html) w->api.wk_load_html(w->wv, html, base_url); }

void ds4_wv_eval(ds4_wv *w, const char *js) {
    if (!w || !w->wv || !js) return;
    if (w->api.wk_eval_js) w->api.wk_eval_js(w->wv, js, -1, NULL, NULL, NULL, NULL, NULL);
    else if (w->api.wk_run_js) w->api.wk_run_js(w->wv, js, NULL, NULL, NULL);
}

void ds4_wv_reload(ds4_wv *w) { if (w && w->wv) w->api.wk_reload(w->wv); }

void ds4_wv_open_devtools(ds4_wv *w) {
    if (!w || !w->wv || !w->devtools) return;
    void *insp = w->api.wk_get_inspector(w->wv);
    if (insp) w->api.wk_inspector_show(insp);
}

bool ds4_wv_confirm(ds4_wv *w, const char *title, const char *message,
                    const char *ok_label, const char *cancel_label) {
    (void)ok_label; (void)cancel_label;
    if (!w || !w->api.gtk_msg_dialog_new || !w->api.gtk_dialog_run) return true;
    void *dlg = w->api.gtk_msg_dialog_new(w->win, 1, 1, 4, "%s\n\n%s",
                                          title ? title : "YoungAi", message ? message : "");
    if (!dlg) return true;
    int rc = w->api.gtk_dialog_run(dlg);
    w->api.gtk_widget_destroy(dlg);
    return rc == -8;
}

bool ds4_wv_open_external(const char *url) {
    if (!ds4_client_url_scheme_ok(url)) return false;
    pid_t pid = fork();
    if (pid < 0) return false;
    if (pid == 0) {
        const char *argv[] = { "xdg-open", url, NULL };
        execvp("xdg-open", (char *const *)argv);
        _exit(127);
    }
    return true;
}
