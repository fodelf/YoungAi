/* client_main.c — young 入口: 创建跨平台 WebView 窗口、异步托管/附着 ds4-train、
 * 处理 JS↔C 消息(retry / quit / reload / devtools / open_external)并在退出时清理托管进程。 */
#ifdef _WIN32
#include <windows.h>
#include <shellapi.h>
#else
#include <pthread.h>
#include <signal.h>
#endif

#include "client_internal.h"
#include "client_update.h"
#include <stdlib.h>
#include <string.h>

typedef enum { UPD_NONE = 0, UPD_AUTO_CHECK, UPD_MANUAL_CHECK, UPD_INSTALL } upd_mode_t;

typedef struct {
    ds4_client_opts opts;
    ds4_instance *inst;
    ds4_wv *wv;
    ds4_backend backend;
    char data_dir[DS4_CLIENT_PATH];
    volatile int cancel;
    volatile int booting;
    ds4_update_info upd_info;
    bool has_upd_info;
    bool upd_checked_once;
    volatile int upd_busy;
    bool restart_after_exit;
    upd_mode_t upd_mode;
#ifdef _WIN32
    HANDLE th, upd_th;
#else
    pthread_t th, upd_th;
#endif
    bool has_th, has_upd_th;
} ds4_app;

typedef struct {
    ds4_app *app;
    char phase[16], title[160], detail[512], log_tail[2048], url[256], origin[256];
    int port;
} ui_event;

typedef struct {
    ds4_app *app;
    char state[16], ver[64], detail[512], url[512];
} upd_ui_ev;

static void start_upd_thread(ds4_app *app, upd_mode_t mode);

static bool allow_lo_url(const ds4_client_opts *opts) {
    return opts->update_url[0] &&
           ds4_update_url_allowed(opts->update_url, true) &&
           !ds4_update_url_allowed(opts->update_url, false);
}

static void ui_apply_upd(ds4_wv *w, void *ud) {
    upd_ui_ev *ev = (upd_ui_ev *)ud;
    if (!ev->app->cancel) {
        ds4_buf js = {0};
        ds4_update_banner_js(&js, ev->state, ev->ver, ev->detail, ev->url);
        ds4_wv_eval(w, js.ptr);
        ds4_buf_free(&js);
    }
    free(ev);
}

static void dispatch_upd(ds4_app *app, const char *st, const char *ver,
                         const char *det, const char *url) {
    if (app->cancel) return;
    upd_ui_ev *ev = calloc(1, sizeof *ev);
    if (!ev) return;
    ev->app = app;
    snprintf(ev->state, sizeof ev->state, "%s", st ? st : "");
    snprintf(ev->ver, sizeof ev->ver, "%s", ver ? ver : "");
    snprintf(ev->detail, sizeof ev->detail, "%s", det ? det : "");
    snprintf(ev->url, sizeof ev->url, "%s", url ? url : "");
    ds4_wv_dispatch(app->wv, ui_apply_upd, ev);
}

static void ui_apply_restart(ds4_wv *w, void *ud) {
    ds4_app *app = (ds4_app *)ud;
    app->restart_after_exit = true;
    app->cancel = 1;
    ds4_wv_terminate(w);
}

static void on_upd_step(const char *msg, void *ud) {
    ds4_app *app = (ds4_app *)ud;
    dispatch_upd(app, "progress", app->upd_info.tag, msg ? msg : "", "");
}

static void ui_apply_status(ds4_wv *w, void *ud) {
    ui_event *ev = (ui_event *)ud;
    if (!ev->app->cancel) {
        ds4_buf js = {0};
        ds4_client_status_js(&js, ev->phase, ev->title, ev->detail, ev->log_tail);
        ds4_wv_eval(w, js.ptr);
        ds4_buf_free(&js);
    }
    free(ev);
}

static void ui_apply_ready(ds4_wv *w, void *ud) {
    ui_event *ev = (ui_event *)ud;
    if (!ev->app->cancel) {
        ds4_buf init = {0};
        ds4_client_build_init_js(&init, ds4_wv_platform(), ds4_wv_engine(), ev->port);
        ds4_wv_init_js(w, init.ptr);
        ds4_buf_free(&init);
        ds4_wv_set_allowed_origin(w, ev->origin);
        ds4_wv_navigate(w, ev->url);
        if (!ev->app->opts.no_update_check && !ev->app->upd_checked_once) {
            ev->app->upd_checked_once = true;
            start_upd_thread(ev->app, UPD_AUTO_CHECK);
        }
    }
    free(ev);
}

static void on_boot_step(const char *msg, void *ud) {
    ds4_app *app = (ds4_app *)ud;
    if (app->cancel) return;
    ui_event *ev = calloc(1, sizeof *ev);
    if (!ev) return;
    ev->app = app;
    snprintf(ev->phase, sizeof ev->phase, "loading");
    snprintf(ev->title, sizeof ev->title, "正在连接 YoungAi 工作台…");
    snprintf(ev->detail, sizeof ev->detail, "%s", msg ? msg : "");
    ds4_wv_dispatch(app->wv, ui_apply_status, ev);
}

static void run_boot(ds4_app *app) {
    char err[512] = "";
    bool ok = ds4_backend_ensure(&app->backend, &app->opts, app->data_dir,
                                 &app->cancel, on_boot_step, app, err, sizeof err);
    if (app->cancel) {
        app->booting = 0;
        return;
    }
    ui_event *ev = calloc(1, sizeof *ev);
    if (!ev) {
        app->booting = 0;
        return;
    }
    ev->app = app;
    if (ok) {
        ev->port = app->backend.port;
        snprintf(ev->origin, sizeof ev->origin, "%s", app->backend.origin);
        snprintf(ev->url, sizeof ev->url, "%s", app->backend.url);
        app->booting = 0;
        ds4_wv_dispatch(app->wv, ui_apply_ready, ev);
    } else {
        snprintf(ev->phase, sizeof ev->phase, "error");
        snprintf(ev->title, sizeof ev->title, "无法连接工作台后端");
        snprintf(ev->detail, sizeof ev->detail, "%s", err[0] ? err : "启动失败");
        ds4_client_read_tail(app->backend.log_path, ev->log_tail, sizeof ev->log_tail, 20);
        app->booting = 0;
        ds4_wv_dispatch(app->wv, ui_apply_status, ev);
    }
}

static void run_upd(ds4_app *app) {
    char err[512] = "", det[192] = "";
    if (app->upd_mode == UPD_AUTO_CHECK) {
        for (int i = 0; i < 30 && !app->cancel; i++) ds4_os_sleep_ms(50);
        if (!app->cancel) {
            ds4_update_info info;
            if (ds4_update_check(&app->opts, NULL, &info, err, sizeof err) && !app->cancel && info.has_update) {
                app->upd_info = info;
                app->has_upd_info = true;
                snprintf(det, sizeof det, "当前 %s → 最新 %s", info.current_version, info.tag);
                app->upd_busy = 0;
                dispatch_upd(app, "available", info.tag, det, info.html_url);
                return;
            }
        }
        app->upd_busy = 0;
        return;
    }
    if (app->upd_mode == UPD_MANUAL_CHECK) {
        dispatch_upd(app, "progress", ds4_client_version(), "正在检查 GitHub Release…", "");
        ds4_update_info info;
        bool ok = ds4_update_check(&app->opts, NULL, &info, err, sizeof err);
        if (app->cancel) { app->upd_busy = 0; return; }
        if (!ok) {
            app->upd_busy = 0;
            dispatch_upd(app, "error", "", err[0] ? err : "检查更新失败", "");
        } else if (info.has_update) {
            app->upd_info = info;
            app->has_upd_info = true;
            snprintf(det, sizeof det, "当前 %s → 最新 %s", info.current_version, info.tag);
            app->upd_busy = 0;
            dispatch_upd(app, "available", info.tag, det, info.html_url);
        } else {
            snprintf(det, sizeof det, "当前 %s (最新 %s)", info.current_version, info.tag);
            app->upd_busy = 0;
            dispatch_upd(app, "uptodate", info.tag, det, "");
        }
        return;
    }
    if (app->upd_mode == UPD_INSTALL) {
        ds4_update_info info = app->upd_info;
        if (!app->has_upd_info) {
            dispatch_upd(app, "progress", ds4_client_version(), "正在获取最新版本信息…", "");
            if (!ds4_update_check(&app->opts, NULL, &info, err, sizeof err)) {
                app->upd_busy = 0;
                if (!app->cancel) dispatch_upd(app, "error", "", err[0] ? err : "检查更新失败", "");
                return;
            }
            if (!info.has_update) {
                snprintf(det, sizeof det, "当前 %s (最新 %s)", info.current_version, info.tag);
                app->upd_busy = 0;
                if (!app->cancel) dispatch_upd(app, "uptodate", info.tag, det, "");
                return;
            }
            app->upd_info = info;
            app->has_upd_info = true;
        }
        bool ok = ds4_update_install(NULL, &info, allow_lo_url(&app->opts),
                                     &app->cancel, on_upd_step, app, err, sizeof err);
        if (ok && !app->cancel) {
            dispatch_upd(app, "progress", info.tag, "升级完成，正在重启客户端…", "");
            ds4_os_sleep_ms(300);
            app->upd_busy = 0;
            if (!app->cancel) ds4_wv_dispatch(app->wv, ui_apply_restart, app);
            return;
        }
        app->upd_busy = 0;
        if (!app->cancel) dispatch_upd(app, "error", info.tag, err[0] ? err : "升级失败", "");
    }
}

#ifdef _WIN32
static DWORD WINAPI boot_thread_proc(LPVOID arg) { run_boot((ds4_app *)arg); return 0; }
static DWORD WINAPI upd_thread_proc(LPVOID arg) { run_upd((ds4_app *)arg); return 0; }
static void join_handle(HANDLE *h, bool *has) {
    if (!*has) return;
    WaitForSingleObject(*h, INFINITE);
    CloseHandle(*h);
    *h = NULL; *has = false;
}
static bool spawn_handle(HANDLE *h, LPTHREAD_START_ROUTINE fn, void *arg) {
    *h = CreateThread(NULL, 0, fn, arg, 0, NULL);
    return *h != NULL;
}
#else
static void *boot_thread_proc(void *arg) { run_boot((ds4_app *)arg); return NULL; }
static void *upd_thread_proc(void *arg) { run_upd((ds4_app *)arg); return NULL; }
static void join_handle(pthread_t *h, bool *has) {
    if (!*has) return;
    pthread_join(*h, NULL);
    *has = false;
}
static bool spawn_handle(pthread_t *h, void *(*fn)(void *), void *arg) {
    return pthread_create(h, NULL, fn, arg) == 0;
}
#endif

static void start_boot_thread(ds4_app *app) {
    join_handle(&app->th, &app->has_th);
    app->booting = 1;
    app->has_th = spawn_handle(&app->th, boot_thread_proc, app);
    if (!app->has_th) app->booting = 0;
}

static void start_upd_thread(ds4_app *app, upd_mode_t mode) {
    if (app->upd_busy) return;
    join_handle(&app->upd_th, &app->has_upd_th);
    app->upd_mode = mode;
    app->upd_busy = 1;
    app->has_upd_th = spawn_handle(&app->upd_th, upd_thread_proc, app);
    if (!app->has_upd_th) app->upd_busy = 0;
}

static bool json_obj_get_str(const char *json, const char *key, char *out, size_t n) {
    out[0] = '\0';
    if (!json) return false;
    const char *p = json;
    json_ws(&p);
    if (*p != '{') return false;
    p++;
    for (;;) {
        json_ws(&p);
        if (*p == '}' || !*p) return false;
        char *k = NULL;
        if (!json_string(&p, &k)) return false;
        json_ws(&p);
        if (*p != ':') { free(k); return false; }
        p++;
        if (!strcmp(k, key)) {
            free(k);
            json_ws(&p);
            if (*p != '"') return false;
            char *v = NULL;
            if (!json_string(&p, &v)) return false;
            snprintf(out, n, "%s", v);
            free(v);
            return true;
        }
        free(k);
        if (!json_skip_value(&p)) return false;
        json_ws(&p);
        if (*p == ',') p++;
    }
}

static void on_wv_msg(ds4_wv *w, const char *msg, void *ud) {
    ds4_app *app = (ds4_app *)ud;
    char type[64];
    if (!json_obj_get_str(msg, "type", type, sizeof type)) return;
    if (!strcmp(type, "retry")) {
        if (!app->booting) {
            on_boot_step("正在重试启动工作台…", app);
            start_boot_thread(app);
        }
    } else if (!strcmp(type, "quit")) {
        app->cancel = 1;
        ds4_wv_terminate(w);
    } else if (!strcmp(type, "reload")) {
        ds4_wv_reload(w);
    } else if (!strcmp(type, "devtools")) {
        if (app->opts.devtools) ds4_wv_open_devtools(w);
    } else if (!strcmp(type, "open_external")) {
        char url[1024];
        if (json_obj_get_str(msg, "url", url, sizeof url)) ds4_wv_open_external(url);
    } else if (!strcmp(type, "connect_url")) {
        char url[256];
        if (!json_obj_get_str(msg, "url", url, sizeof url) || !ds4_client_origin_from_url(url, NULL, 0, NULL)) {
            ds4_buf js = {0};
            ds4_client_status_js(&js, "error", "连接地址格式无效", "请输入以 http:// 或 https:// 开头的地址", "");
            ds4_wv_eval(w, js.ptr);
            ds4_buf_free(&js);
        } else if (!app->booting) {
            snprintf(app->opts.remote_url, sizeof app->opts.remote_url, "%s", url);
            ds4_client_save_remote_url(app->data_dir, url);
            on_boot_step("正在连接远程工作台…", app);
            start_boot_thread(app);
        }
    } else if (!strcmp(type, "update_check")) {
        start_upd_thread(app, UPD_MANUAL_CHECK);
    } else if (!strcmp(type, "update_install")) {
        start_upd_thread(app, UPD_INSTALL);
    }
}

static bool on_wv_before_close(ds4_wv *w, void *ud) {
    ds4_app *app = (ds4_app *)ud;
    if (!app || app->cancel || app->restart_after_exit || app->opts.remote_url[0] || app->backend.port <= 0)
        return true;
    if (!ds4_client_backend_downloading(app->backend.port, 500))
        return true;
    if (!ds4_wv_confirm(w,
                        "模型正在下载",
                        "当前有模型正在下载，关闭客户端将中断本次下载（已下载进度会保留，下次可继续下载）。确定要关闭吗？",
                        "中断并关闭",
                        "继续下载"))
        return false;
    ds4_client_backend_cancel_download(app->backend.port, 5000);
    return true;
}

static void on_wv_close(ds4_wv *w, void *ud) { (void)w; ((ds4_app *)ud)->cancel = 1; }
static void ui_apply_activate(ds4_wv *w, void *ud) { (void)ud; ds4_wv_activate(w); }
static void on_instance_activate(void *ud) {
    ds4_app *app = (ds4_app *)ud;
    if (!app->cancel && app->wv) ds4_wv_dispatch(app->wv, ui_apply_activate, NULL);
}
static void cli_upd_step(const char *msg, void *ud) { (void)ud; printf("young: %s\n", msg); fflush(stdout); }

static int run_cli_update(const ds4_client_opts *opts) {
    ds4_update_info info;
    char err[512] = "";
    if (!ds4_update_check(opts, NULL, &info, err, sizeof err)) {
        fprintf(stderr, "young: 检查更新失败: %s\n", err[0] ? err : "未知错误");
        return 1;
    }
    if (!info.has_update) {
        printf("young %s 已是最新版本 (最新 Release: %s)\n", info.current_version, info.tag);
        return 0;
    }
    printf("发现新版本: %s -> %s\n资产: %s\n发布页: %s\n",
           info.current_version, info.tag, info.asset_name, info.html_url);
    if (!opts->do_upgrade) return 0;
    if (!ds4_update_install(NULL, &info, allow_lo_url(opts), NULL, cli_upd_step, NULL, err, sizeof err)) {
        fprintf(stderr, "young: 升级失败: %s\n", err[0] ? err : "未知错误");
        return 1;
    }
    ds4_update_finish_staged(NULL, false);
    printf("升级完成: %s -> %s，请重新启动 young\n", info.current_version, info.tag);
    return 0;
}

int main(int argc, char **argv) {
#ifndef _WIN32
    signal(SIGPIPE, SIG_IGN);
#endif
    ds4_update_cleanup_old_exe();
    ds4_app app;
    memset(&app, 0, sizeof app);
#ifndef _WIN32
    app.backend.pid = -1;
#endif
    char err[512] = "";
    if (!ds4_client_parse_args(argc, argv, &app.opts, err, sizeof err)) {
        fprintf(stderr, "young: %s\n", err);
        ds4_client_usage(stderr);
        return 1;
    }
    if (app.opts.show_help) { ds4_client_usage(stdout); return 0; }
    if (app.opts.show_version) {
        printf("young %s (%s/%s, %s, repo=%s, asset=%s)\n",
               ds4_client_version(), ds4_wv_platform(), ds4_client_arch(),
               ds4_wv_engine(), app.opts.update_repo, ds4_client_asset_name());
        return 0;
    }
    if (app.opts.check_update || app.opts.do_upgrade) return run_cli_update(&app.opts);
    if (app.opts.install_desktop) return ds4_client_run_install_desktop(&app.opts);
    if (!ds4_client_data_dir(app.data_dir, sizeof app.data_dir)) app.data_dir[0] = '\0';
    if (!ds4_instance_acquire(app.data_dir, &app.inst, err, sizeof err)) {
        fprintf(stderr, "young: %s\n", err[0] ? err : "单实例检查失败");
        return 1;
    }
    if (!app.inst) return 0;
    char root[DS4_CLIENT_PATH] = "", srv[DS4_CLIENT_PATH] = "", icon[DS4_CLIENT_PATH] = "", perr[512] = "";
    ds4_client_resolve_paths(&app.opts, root, sizeof root, srv, sizeof srv, icon, sizeof icon, perr, sizeof perr);
    ds4_client_maybe_install_desktop(&app.opts);
    char origin[256];
    snprintf(origin, sizeof origin, "http://127.0.0.1:%d", app.opts.port);
    ds4_wv_cfg cfg = {
        .title = app.opts.title, .data_dir = app.data_dir[0] ? app.data_dir : NULL,
        .icon_path = icon[0] ? icon : NULL, .allowed_origin = origin,
        .width = app.opts.width, .height = app.opts.height, .devtools = app.opts.devtools,
        .on_msg = on_wv_msg, .on_msg_ud = &app,
        .on_before_close = on_wv_before_close, .on_before_close_ud = &app,
        .on_close = on_wv_close, .on_close_ud = &app
    };

    app.wv = ds4_wv_create(&cfg, err, sizeof err);
    if (!app.wv) {
        fprintf(stderr, "young (%s/%s): %s\n", ds4_wv_platform(), ds4_wv_engine(), err);
        ds4_instance_release(app.inst);
        return 1;
    }
    ds4_instance_listen(app.inst, on_instance_activate, &app);

    ds4_buf init = {0};
    ds4_client_build_init_js(&init, ds4_wv_platform(), ds4_wv_engine(), app.opts.port);
    ds4_wv_init_js(app.wv, init.ptr);
    ds4_buf_free(&init);

    ds4_wv_set_html(app.wv, ds4_client_splash_html(), NULL);
    start_boot_thread(&app);

    ds4_wv_run(app.wv);

    app.cancel = 1;
    join_handle(&app.th, &app.has_th);
    join_handle(&app.upd_th, &app.has_upd_th);
    ds4_wv_destroy(app.wv);
    ds4_backend_stop(&app.backend);
    ds4_instance_release(app.inst);
    if (app.restart_after_exit) {
        char exe[DS4_CLIENT_PATH];
        if (!ds4_update_finish_staged(argv, true) && ds4_os_exe_path(exe, sizeof exe))
            ds4_update_relaunch(exe, argv);
    }
    return 0;
}

#ifdef _WIN32
int WINAPI WinMain(HINSTANCE hInst, HINSTANCE hPrev, LPSTR lpCmdLine, int nShowCmd) {
    (void)hInst; (void)hPrev; (void)lpCmdLine; (void)nShowCmd;
    int argc = 0;
    LPWSTR *wargv = CommandLineToArgvW(GetCommandLineW(), &argc);
    if (!wargv) return main(0, NULL);
    char **argv = calloc((size_t)argc + 1, sizeof(char *));
    if (!argv) { LocalFree(wargv); return 1; }
    for (int i = 0; i < argc; i++) {
        int n = WideCharToMultiByte(CP_UTF8, 0, wargv[i], -1, NULL, 0, NULL, NULL);
        argv[i] = malloc(n > 0 ? (size_t)n : 1);
        if (argv[i] && n > 0) WideCharToMultiByte(CP_UTF8, 0, wargv[i], -1, argv[i], n, NULL, NULL);
        else if (argv[i]) argv[i][0] = '\0';
    }
    LocalFree(wargv);
    int rc = main(argc, argv);
    for (int i = 0; i < argc; i++) free(argv[i]);
    free(argv);
    return rc;
}
#endif
