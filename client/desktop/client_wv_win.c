/* client_wv_win.c — Windows 原生客户端后端 (纯 C99 Win32 + Microsoft Edge WebView2 COM)。
 * 特性: 双级加载(WebView2Loader.dll 或注册表 Evergreen EmbeddedBrowserWebView.dll)、
 * 浅色标题栏(DWMWA_USE_IMMERSIVE_DARK_MODE=FALSE)与 #ffffff 初始底色、高 DPI Per-Monitor V2、
 * 异步初始化队列防竞态、持久化用户目录、外链交系统浏览器、F5/Ctrl+R 与 F12/Ctrl+Shift+I 快捷键。 */
#include "client_wv_win_com.h"
#include "client_internal.h"
#include <dwmapi.h>
#include <shellapi.h>
#include <shlwapi.h>
#include <stdlib.h>
#include <string.h>

#define DS4_WM_DISPATCH (WM_APP + 1)
#define DS4_WM_ACTIVATE (WM_APP + 2)
#define DS4_MAX_INIT_JS 16
#define DS4_MAX_PENDING_EVAL 32

#ifndef DWMWA_USE_IMMERSIVE_DARK_MODE
#define DWMWA_USE_IMMERSIVE_DARK_MODE 20
#endif

typedef HRESULT (STDMETHODCALLTYPE *fn_CreateEnvWithOpts)(
    PCWSTR, PCWSTR, void *, ICoreWebView2CreateCoreWebView2EnvironmentCompletedHandler *);
typedef HRESULT (STDMETHODCALLTYPE *fn_CreateEnvInternal)(
    BOOL, int, PCWSTR, void *, ICoreWebView2CreateCoreWebView2EnvironmentCompletedHandler *);

typedef struct {
    const void *lpVtbl;
    ds4_wv *w;
    const GUID *iid;
    volatile LONG ref;
} com_cb;

struct ds4_wv {
    HWND hwnd;
    HBRUSH bg_brush;
    HMODULE loader_dll;
    ICoreWebView2Environment *env;
    ICoreWebView2Controller *ctrl;
    ICoreWebView2 *core;
    com_cb env_cb, ctrl_cb, msg_cb, newwin_cb, perm_cb;
    char allowed_origin[128];
    bool devtools;
    bool ready;
    bool terminated;
    bool closing_confirmed;
    ds4_wv_msg_fn on_msg;
    void *on_msg_ud;
    ds4_wv_before_close_fn on_before_close;
    void *on_before_close_ud;
    ds4_wv_close_fn on_close;
    void *on_close_ud;
    char *pending_init_js[DS4_MAX_INIT_JS];
    int n_init_js;
    char *pending_nav;
    char *pending_html;
    char *pending_eval[DS4_MAX_PENDING_EVAL];
    int n_eval;
};

typedef struct {
    ds4_wv_task_fn fn;
    void *ud;
} win_task;

static wchar_t *to_wide(const char *s) {
    if (!s) return NULL;
    int n = MultiByteToWideChar(CP_UTF8, 0, s, -1, NULL, 0);
    wchar_t *w = n > 0 ? calloc((size_t)n, sizeof(wchar_t)) : NULL;
    if (w) MultiByteToWideChar(CP_UTF8, 0, s, -1, w, n);
    return w;
}
static char *to_utf8(const wchar_t *w) {
    if (!w) return NULL;
    int n = WideCharToMultiByte(CP_UTF8, 0, w, -1, NULL, 0, NULL, NULL);
    char *s = n > 0 ? calloc((size_t)n, 1) : NULL;
    if (s) WideCharToMultiByte(CP_UTF8, 0, w, -1, s, n, NULL, NULL);
    return s;
}
static char *dup_str(const char *s) {
    if (!s) return NULL;
    size_t n = strlen(s) + 1; char *p = malloc(n);
    if (p) memcpy(p, s, n);
    return p;
}
static HRESULT STDMETHODCALLTYPE cb_qi(void *This, REFIID riid, void **ppv) {
    com_cb *c = (com_cb *)This;
    if (!ppv) return E_POINTER;
    if (IsEqualIID(riid, &IID_IUnknown) || IsEqualIID(riid, c->iid)) {
        *ppv = This; InterlockedIncrement(&c->ref); return S_OK;
    }
    *ppv = NULL; return E_NOINTERFACE;
}
static ULONG STDMETHODCALLTYPE cb_addref(void *This) { return (ULONG)InterlockedIncrement(&((com_cb *)This)->ref); }
static ULONG STDMETHODCALLTYPE cb_release(void *This) { return (ULONG)InterlockedDecrement(&((com_cb *)This)->ref); }

static void resize_webview(ds4_wv *w) {
    if (!w || !w->ctrl || !w->hwnd) return;
    RECT rc; GetClientRect(w->hwnd, &rc);
    w->ctrl->lpVtbl->put_Bounds(w->ctrl, rc);
}

static HRESULT STDMETHODCALLTYPE msg_invoke(
    ICoreWebView2WebMessageReceivedEventHandler *This,
    ICoreWebView2 *sender, ICoreWebView2WebMessageReceivedEventArgs *args) {
    (void)sender;
    ds4_wv *w = ((com_cb *)This)->w;
    if (!w || !w->on_msg || !args) return S_OK;
    LPWSTR wmsg = NULL;
    HRESULT hr = args->lpVtbl->TryGetWebMessageAsString(args, &wmsg);
    if ((FAILED(hr) || !wmsg)) hr = args->lpVtbl->get_WebMessageAsJson(args, &wmsg);
    if (SUCCEEDED(hr) && wmsg) {
        char *u = to_utf8(wmsg);
        if (u) { w->on_msg(w, u, w->on_msg_ud); free(u); }
        CoTaskMemFree(wmsg);
    }
    return S_OK;
}

static HRESULT STDMETHODCALLTYPE newwin_invoke(
    ICoreWebView2NewWindowRequestedEventHandler *This,
    ICoreWebView2 *sender, ICoreWebView2NewWindowRequestedEventArgs *args) {
    (void)sender;
    ds4_wv *w = ((com_cb *)This)->w;
    if (!w || !args) return S_OK;
    LPWSTR wuri = NULL;
    if (SUCCEEDED(args->lpVtbl->get_Uri(args, &wuri)) && wuri) {
        char *uri = to_utf8(wuri); CoTaskMemFree(wuri);
        if (uri && ds4_client_is_external_url(uri, w->allowed_origin)) {
            args->lpVtbl->put_Handled(args, TRUE);
            ds4_wv_open_external(uri);
        }
        free(uri);
    }
    return S_OK;
}

static HRESULT STDMETHODCALLTYPE perm_invoke(
    ICoreWebView2PermissionRequestedEventHandler *This,
    ICoreWebView2 *sender, ICoreWebView2PermissionRequestedEventArgs *args) {
    (void)sender;
    ds4_wv *w = ((com_cb *)This)->w;
    if (!w || !args) return S_OK;
    LPWSTR wuri = NULL;
    if (SUCCEEDED(args->lpVtbl->get_Uri(args, &wuri)) && wuri) {
        char *uri = to_utf8(wuri); CoTaskMemFree(wuri);
        if (uri && ds4_client_is_same_origin(uri, w->allowed_origin)) {
            args->lpVtbl->put_State(args, COREWEBVIEW2_PERMISSION_STATE_ALLOW);
        }
        free(uri);
    }
    return S_OK;
}

static void free_pending_lists(ds4_wv *w) {
    for (int i = 0; i < w->n_init_js; i++) { free(w->pending_init_js[i]); w->pending_init_js[i] = NULL; }
    w->n_init_js = 0;
    free(w->pending_nav); w->pending_nav = NULL;
    free(w->pending_html); w->pending_html = NULL;
    for (int i = 0; i < w->n_eval; i++) { free(w->pending_eval[i]); w->pending_eval[i] = NULL; }
    w->n_eval = 0;
}

static void flush_pending(ds4_wv *w) {
    for (int i = 0; i < w->n_init_js; i++) {
        wchar_t *wj = to_wide(w->pending_init_js[i]);
        if (wj) { w->core->lpVtbl->AddScriptToExecuteOnDocumentCreated(w->core, wj, NULL); free(wj); }
    }
    if (w->pending_nav) {
        wchar_t *wu = to_wide(w->pending_nav);
        if (wu) { w->core->lpVtbl->Navigate(w->core, wu); free(wu); }
    } else if (w->pending_html) {
        wchar_t *wh = to_wide(w->pending_html);
        if (wh) { w->core->lpVtbl->NavigateToString(w->core, wh); free(wh); }
    }
    for (int i = 0; i < w->n_eval; i++) {
        wchar_t *wj = to_wide(w->pending_eval[i]);
        if (wj) { w->core->lpVtbl->ExecuteScript(w->core, wj, NULL); free(wj); }
    }
    free_pending_lists(w);
}

static void configure_webview(ds4_wv *w, ICoreWebView2Controller *ctrl) {
    ICoreWebView2Controller2 *ctrl2 = NULL;
    if (SUCCEEDED(ctrl->lpVtbl->QueryInterface(ctrl, &DS4_IID_ICoreWebView2Controller2, (void **)&ctrl2)) && ctrl2) {
        COREWEBVIEW2_COLOR bg = { 255, 255, 255, 255 };
        ctrl2->lpVtbl->put_DefaultBackgroundColor(ctrl2, bg);
        ctrl2->lpVtbl->Release(ctrl2);
    }
    ICoreWebView2Settings *st = NULL;
    if (SUCCEEDED(w->core->lpVtbl->get_Settings(w->core, &st)) && st) {
        st->lpVtbl->put_IsScriptEnabled(st, TRUE);
        st->lpVtbl->put_IsWebMessageEnabled(st, TRUE);
        st->lpVtbl->put_AreDefaultScriptDialogsEnabled(st, TRUE);
        st->lpVtbl->put_IsStatusBarEnabled(st, FALSE);
        st->lpVtbl->put_AreDevToolsEnabled(st, w->devtools ? TRUE : FALSE);
        st->lpVtbl->put_AreDefaultContextMenusEnabled(st, TRUE);
        st->lpVtbl->Release(st);
    }
    EventRegistrationToken tok = {0};
    w->core->lpVtbl->add_WebMessageReceived(w->core,
        (ICoreWebView2WebMessageReceivedEventHandler *)&w->msg_cb, &tok);
    w->core->lpVtbl->add_NewWindowRequested(w->core,
        (ICoreWebView2NewWindowRequestedEventHandler *)&w->newwin_cb, &tok);
    w->core->lpVtbl->add_PermissionRequested(w->core,
        (ICoreWebView2PermissionRequestedEventHandler *)&w->perm_cb, &tok);
}

static HRESULT STDMETHODCALLTYPE ctrl_invoke(
    ICoreWebView2CreateCoreWebView2ControllerCompletedHandler *This,
    HRESULT res, ICoreWebView2Controller *ctrl) {
    ds4_wv *w = ((com_cb *)This)->w;
    if (!w || FAILED(res) || !ctrl) return S_OK;
    w->ctrl = ctrl; ctrl->lpVtbl->AddRef(ctrl);
    ctrl->lpVtbl->get_CoreWebView2(ctrl, &w->core);
    if (!w->core) return S_OK;
    configure_webview(w, ctrl);
    resize_webview(w);
    ctrl->lpVtbl->put_IsVisible(ctrl, TRUE);
    w->ready = true;
    flush_pending(w);
    return S_OK;
}

static HRESULT STDMETHODCALLTYPE env_invoke(
    ICoreWebView2CreateCoreWebView2EnvironmentCompletedHandler *This,
    HRESULT res, ICoreWebView2Environment *env) {
    ds4_wv *w = ((com_cb *)This)->w;
    if (!w || FAILED(res) || !env) return S_OK;
    w->env = env;
    env->lpVtbl->AddRef(env);
    env->lpVtbl->CreateCoreWebView2Controller(env, w->hwnd,
        (ICoreWebView2CreateCoreWebView2ControllerCompletedHandler *)&w->ctrl_cb);
    return S_OK;
}

static const ICoreWebView2CreateCoreWebView2EnvironmentCompletedHandlerVtbl g_env_vtbl = {
    (void *)cb_qi, (void *)cb_addref, (void *)cb_release, env_invoke };
static const ICoreWebView2CreateCoreWebView2ControllerCompletedHandlerVtbl g_ctrl_vtbl = {
    (void *)cb_qi, (void *)cb_addref, (void *)cb_release, ctrl_invoke };
static const ICoreWebView2WebMessageReceivedEventHandlerVtbl g_msg_vtbl = {
    (void *)cb_qi, (void *)cb_addref, (void *)cb_release, msg_invoke };
static const ICoreWebView2NewWindowRequestedEventHandlerVtbl g_newwin_vtbl = {
    (void *)cb_qi, (void *)cb_addref, (void *)cb_release, newwin_invoke };
static const ICoreWebView2PermissionRequestedEventHandlerVtbl g_perm_vtbl = {
    (void *)cb_qi, (void *)cb_addref, (void *)cb_release, perm_invoke };

static bool find_evergreen_dll(wchar_t *out, size_t out_chars) {
    static const struct { HKEY root; const wchar_t *sub; } keys[] = {
        { HKEY_LOCAL_MACHINE, L"SOFTWARE\\WOW6432Node\\Microsoft\\EdgeUpdate\\Clients\\{F3017226-FE2A-4295-8BDF-00C3A9A7E4C5}" },
        { HKEY_CURRENT_USER,  L"SOFTWARE\\Microsoft\\EdgeUpdate\\Clients\\{F3017226-FE2A-4295-8BDF-00C3A9A7E4C5}" },
        { HKEY_LOCAL_MACHINE, L"SOFTWARE\\Microsoft\\EdgeUpdate\\Clients\\{F3017226-FE2A-4295-8BDF-00C3A9A7E4C5}" }
    };
#ifdef _M_ARM64
    const wchar_t *arch = L"arm64";
#elif defined(_WIN64)
    const wchar_t *arch = L"x64";
#else
    const wchar_t *arch = L"x86";
#endif
    for (size_t i = 0; i < sizeof keys / sizeof keys[0]; i++) {
        wchar_t path[MAX_PATH] = {0}; DWORD sz = sizeof path;
        if (RegGetValueW(keys[i].root, keys[i].sub, L"EBWebView", RRF_RT_REG_SZ, NULL, path, &sz) == ERROR_SUCCESS && path[0]) {
            _snwprintf(out, out_chars, L"%ls\\EBWebView\\%ls\\EmbeddedBrowserWebView.dll", path, arch);
            if (GetFileAttributesW(out) != INVALID_FILE_ATTRIBUTES) return true;
        }
    }
    return false;
}

static bool start_webview2(ds4_wv *w, const wchar_t *wdata, char *err, size_t en) {
    HMODULE mod = LoadLibraryW(L"WebView2Loader.dll");
    if (mod) {
        fn_CreateEnvWithOpts fn = (fn_CreateEnvWithOpts)(void *)GetProcAddress(mod, "CreateCoreWebView2EnvironmentWithOptions");
        if (fn && (w->loader_dll = mod) != NULL && SUCCEEDED(fn(NULL, wdata, NULL,
            (ICoreWebView2CreateCoreWebView2EnvironmentCompletedHandler *)&w->env_cb))) return true;
        FreeLibrary(mod); w->loader_dll = NULL;
    }
    wchar_t dll_path[MAX_PATH * 2];
    if (find_evergreen_dll(dll_path, sizeof dll_path / sizeof dll_path[0]) && (mod = LoadLibraryW(dll_path)) != NULL) {
        fn_CreateEnvInternal fn = (fn_CreateEnvInternal)(void *)GetProcAddress(mod, "CreateWebViewEnvironmentWithOptionsInternal");
        if (fn && (w->loader_dll = mod) != NULL && SUCCEEDED(fn(TRUE, 0, wdata, NULL,
            (ICoreWebView2CreateCoreWebView2EnvironmentCompletedHandler *)&w->env_cb))) return true;
        FreeLibrary(mod); w->loader_dll = NULL;
    }
    snprintf(err, en, "未检测到 Microsoft Edge WebView2 Runtime (请安装 WebView2 运行时或放置 WebView2Loader.dll)");
    return false;
}

static LRESULT CALLBACK wnd_proc(HWND hwnd, UINT msg, WPARAM wp, LPARAM lp) {
    ds4_wv *w = (ds4_wv *)GetWindowLongPtrW(hwnd, GWLP_USERDATA);
    switch (msg) {
    case WM_SIZE: resize_webview(w); return 0;
    case WM_MOVE:
    case WM_MOVING:
        if (w && w->ctrl) w->ctrl->lpVtbl->NotifyParentWindowPositionChanged(w->ctrl);
        return 0;
    case WM_GETMINMAXINFO: {
        MINMAXINFO *mm = (MINMAXINFO *)lp;
        mm->ptMinTrackSize.x = 720; mm->ptMinTrackSize.y = 520;
        return 0;
    }
    case DS4_WM_DISPATCH: {
        win_task *t = (win_task *)lp;
        if (t && w) t->fn(w, t->ud);
        free(t);
        return 0;
    }
    case DS4_WM_ACTIVATE:
        if (w) ds4_wv_activate(w);
        return 0;
    case WM_CLOSE:
        if (w && !w->terminated && !w->closing_confirmed && w->on_before_close) {
            if (!w->on_before_close(w, w->on_before_close_ud)) return 0;
            w->closing_confirmed = true;
        }
        if (w && w->on_close) {
            ds4_wv_close_fn cb = w->on_close; void *ud = w->on_close_ud;
            w->on_close = NULL; cb(w, ud);
        }
        DestroyWindow(hwnd);
        return 0;
    case WM_DESTROY: PostQuitMessage(0); return 0;
    default: return DefWindowProcW(hwnd, msg, wp, lp);
    }
}

const char *ds4_wv_platform(void) { return "windows"; }
const char *ds4_wv_engine(void) { return "WebView2"; }

static void init_win32_window(ds4_wv *w, const ds4_wv_cfg *cfg, char *err, size_t err_len) {
    w->bg_brush = CreateSolidBrush(RGB(255, 255, 255));
    WNDCLASSEXW wc; memset(&wc, 0, sizeof wc);
    wc.cbSize = sizeof wc; wc.lpfnWndProc = wnd_proc;
    wc.hInstance = GetModuleHandleW(NULL); wc.hCursor = LoadCursorW(NULL, IDC_ARROW);
    wc.hIcon = LoadIconW(wc.hInstance, MAKEINTRESOURCEW(1));
    wc.hIconSm = (HICON)LoadImageW(wc.hInstance, MAKEINTRESOURCEW(1), IMAGE_ICON, 16, 16, LR_DEFAULTCOLOR);
    wc.hbrBackground = w->bg_brush; wc.lpszClassName = L"DS4WebViewClass";
    RegisterClassExW(&wc);
    wchar_t *wtitle = to_wide(cfg->title ? cfg->title : "YoungAi");
    RECT wa = {0};
    int wa_w = 0, wa_h = 0, width = 0, height = 0;
    if (SystemParametersInfoW(SPI_GETWORKAREA, 0, &wa, 0)) {
        wa_w = wa.right - wa.left; wa_h = wa.bottom - wa.top;
    }
    ds4_client_fit_window_size(wa_w, wa_h, cfg->width, cfg->height, &width, &height);
    int px = wa_w > width ? wa.left + (wa_w - width) / 2 : CW_USEDEFAULT;
    int py = wa_h > height ? wa.top + (wa_h - height) / 2 : CW_USEDEFAULT;
    w->hwnd = CreateWindowExW(0, L"DS4WebViewClass", wtitle ? wtitle : L"YoungAi",
        WS_OVERLAPPEDWINDOW, px, py, width, height,
        NULL, NULL, wc.hInstance, NULL);
    free(wtitle);
    if (!w->hwnd) { snprintf(err, err_len, "创建 Win32 窗口失败"); return; }
    SetWindowLongPtrW(w->hwnd, GWLP_USERDATA, (LONG_PTR)w);
    BOOL dark = FALSE;
    DwmSetWindowAttribute(w->hwnd, DWMWA_USE_IMMERSIVE_DARK_MODE, &dark, sizeof dark);
}

ds4_wv *ds4_wv_create(const ds4_wv_cfg *cfg, char *err, size_t err_len) {
    if (!cfg) { snprintf(err, err_len, "cfg is NULL"); return NULL; }
    typedef BOOL (WINAPI *fn_SetDpiCtx)(HANDLE);
    HMODULE u32 = GetModuleHandleW(L"user32.dll");
    fn_SetDpiCtx set_dpi = u32 ? (fn_SetDpiCtx)(void *)GetProcAddress(u32, "SetProcessDpiAwarenessContext") : NULL;
    if (set_dpi) set_dpi((HANDLE)(INT_PTR)-4);
    CoInitializeEx(NULL, COINIT_APARTMENTTHREADED);

    ds4_wv *w = calloc(1, sizeof *w);
    if (!w) { snprintf(err, err_len, "out of memory"); return NULL; }
    w->devtools = cfg->devtools;
    w->on_msg = cfg->on_msg; w->on_msg_ud = cfg->on_msg_ud;
    w->on_before_close = cfg->on_before_close; w->on_before_close_ud = cfg->on_before_close_ud;
    w->on_close = cfg->on_close; w->on_close_ud = cfg->on_close_ud;
    snprintf(w->allowed_origin, sizeof w->allowed_origin, "%s", cfg->allowed_origin ? cfg->allowed_origin : "");
    w->env_cb = (com_cb){ &g_env_vtbl, w, &DS4_IID_EnvCompleted, 1 };
    w->ctrl_cb = (com_cb){ &g_ctrl_vtbl, w, &DS4_IID_CtrlCompleted, 1 };
    w->msg_cb = (com_cb){ &g_msg_vtbl, w, &DS4_IID_WebMsgHandler, 1 };
    w->newwin_cb = (com_cb){ &g_newwin_vtbl, w, &DS4_IID_NewWinHandler, 1 };
    w->perm_cb = (com_cb){ &g_perm_vtbl, w, &DS4_IID_PermHandler, 1 };

    err[0] = '\0';
    init_win32_window(w, cfg, err, err_len);
    if (err[0]) { ds4_wv_destroy(w); return NULL; }
    wchar_t *wdata = cfg->data_dir ? to_wide(cfg->data_dir) : NULL;
    bool ok = start_webview2(w, wdata, err, err_len);
    free(wdata);
    if (!ok) { ds4_wv_destroy(w); return NULL; }
    ShowWindow(w->hwnd, SW_SHOW);
    UpdateWindow(w->hwnd);
    return w;
}

void ds4_wv_destroy(ds4_wv *w) {
    if (!w) return;
    free_pending_lists(w);
    if (w->core) { w->core->lpVtbl->Release(w->core); w->core = NULL; }
    if (w->ctrl) { w->ctrl->lpVtbl->Close(w->ctrl); w->ctrl->lpVtbl->Release(w->ctrl); w->ctrl = NULL; }
    if (w->env) { w->env->lpVtbl->Release(w->env); w->env = NULL; }
    if (w->hwnd && IsWindow(w->hwnd)) DestroyWindow(w->hwnd);
    if (w->bg_brush) DeleteObject(w->bg_brush);
    if (w->loader_dll) FreeLibrary(w->loader_dll);
    free(w);
}

void ds4_wv_run(ds4_wv *w) {
    (void)w;
    MSG msg;
    while (GetMessageW(&msg, NULL, 0, 0) > 0) { TranslateMessage(&msg); DispatchMessageW(&msg); }
}

void ds4_wv_terminate(ds4_wv *w) {
    if (!w || w->terminated) return;
    w->terminated = true;
    if (w->hwnd && IsWindow(w->hwnd)) PostMessageW(w->hwnd, WM_CLOSE, 0, 0);
    else PostQuitMessage(0);
}

void ds4_wv_dispatch(ds4_wv *w, ds4_wv_task_fn fn, void *ud) {
    if (!w || !fn || !w->hwnd) return;
    win_task *t = malloc(sizeof *t);
    if (!t) return;
    t->fn = fn; t->ud = ud;
    if (!PostMessageW(w->hwnd, DS4_WM_DISPATCH, 0, (LPARAM)t)) free(t);
}

void ds4_wv_set_title(ds4_wv *w, const char *title) {
    if (!w || !w->hwnd || !title) return;
    wchar_t *wt = to_wide(title);
    if (wt) { SetWindowTextW(w->hwnd, wt); free(wt); }
}

void ds4_wv_activate(ds4_wv *w) {
    if (!w || !w->hwnd) return;
    if (IsIconic(w->hwnd)) ShowWindow(w->hwnd, SW_RESTORE);
    else ShowWindow(w->hwnd, SW_SHOW);
    SetForegroundWindow(w->hwnd);
}

void ds4_wv_set_allowed_origin(ds4_wv *w, const char *origin) {
    if (w) snprintf(w->allowed_origin, sizeof w->allowed_origin, "%s", origin ? origin : "");
}

void ds4_wv_init_js(ds4_wv *w, const char *js) {
    if (!w || !js) return;
    if (w->ready && w->core) {
        wchar_t *wj = to_wide(js);
        if (wj) { w->core->lpVtbl->AddScriptToExecuteOnDocumentCreated(w->core, wj, NULL); free(wj); }
    } else if (w->n_init_js < DS4_MAX_INIT_JS) {
        w->pending_init_js[w->n_init_js++] = dup_str(js);
    }
}

void ds4_wv_navigate(ds4_wv *w, const char *url) {
    if (!w || !url) return;
    if (w->ready && w->core) {
        wchar_t *wu = to_wide(url);
        if (wu) { w->core->lpVtbl->Navigate(w->core, wu); free(wu); }
    } else {
        free(w->pending_nav); w->pending_nav = dup_str(url);
        free(w->pending_html); w->pending_html = NULL;
    }
}

void ds4_wv_set_html(ds4_wv *w, const char *html, const char *base_url) {
    (void)base_url;
    if (!w || !html) return;
    if (w->ready && w->core) {
        wchar_t *wh = to_wide(html);
        if (wh) { w->core->lpVtbl->NavigateToString(w->core, wh); free(wh); }
    } else {
        free(w->pending_html); w->pending_html = dup_str(html);
        free(w->pending_nav); w->pending_nav = NULL;
    }
}

void ds4_wv_eval(ds4_wv *w, const char *js) {
    if (!w || !js) return;
    if (w->ready && w->core) {
        wchar_t *wj = to_wide(js);
        if (wj) { w->core->lpVtbl->ExecuteScript(w->core, wj, NULL); free(wj); }
    } else if (w->n_eval < DS4_MAX_PENDING_EVAL) {
        w->pending_eval[w->n_eval++] = dup_str(js);
    }
}

void ds4_wv_reload(ds4_wv *w) {
    if (w && w->ready && w->core) w->core->lpVtbl->Reload(w->core);
}

void ds4_wv_open_devtools(ds4_wv *w) {
    if (w && w->devtools && w->ready && w->core) w->core->lpVtbl->OpenDevToolsWindow(w->core);
}

bool ds4_wv_confirm(ds4_wv *w, const char *title, const char *message,
                    const char *ok_label, const char *cancel_label) {
    (void)ok_label; (void)cancel_label;
    wchar_t *wt = to_wide(title ? title : "YoungAi");
    wchar_t *wm = to_wide(message ? message : "");
    int r = MessageBoxW(w ? w->hwnd : NULL, wm ? wm : L"", wt ? wt : L"YoungAi",
                        MB_YESNO | MB_ICONWARNING | MB_DEFBUTTON2);
    free(wt); free(wm);
    return r == IDYES;
}

bool ds4_wv_open_external(const char *url) {
    if (!ds4_client_url_scheme_ok(url)) return false;
    wchar_t *wu = to_wide(url);
    if (!wu) return false;
    INT_PTR r = (INT_PTR)ShellExecuteW(NULL, L"open", wu, NULL, NULL, SW_SHOWNORMAL);
    free(wu);
    return r > 32;
}
