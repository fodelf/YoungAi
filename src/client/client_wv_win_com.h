/* client_wv_win_com.h — 纯 C99 Microsoft Edge WebView2 COM 接口/虚表/IID 契约 (零 C++、零三方 SDK 头)。
 * 严格按 Microsoft.Web.WebView2 1.0.2903.40 官方 WebView2.h 虚表槽位顺序定义。 */
#ifndef DS4_CLIENT_WV_WIN_COM_H
#define DS4_CLIENT_WV_WIN_COM_H

#include <windows.h>
#include <objbase.h>
#include <eventtoken.h>

typedef struct COREWEBVIEW2_COLOR { BYTE A, R, G, B; } COREWEBVIEW2_COLOR;
typedef enum {
    COREWEBVIEW2_PERMISSION_STATE_DEFAULT = 0,
    COREWEBVIEW2_PERMISSION_STATE_ALLOW = 1,
    COREWEBVIEW2_PERMISSION_STATE_DENY = 2
} COREWEBVIEW2_PERMISSION_STATE;

#define DS4_FWD(n) typedef struct n n
DS4_FWD(ICoreWebView2);
DS4_FWD(ICoreWebView2Settings);
DS4_FWD(ICoreWebView2Environment);
DS4_FWD(ICoreWebView2Controller);
DS4_FWD(ICoreWebView2Controller2);
DS4_FWD(ICoreWebView2WebMessageReceivedEventArgs);
DS4_FWD(ICoreWebView2NewWindowRequestedEventArgs);
DS4_FWD(ICoreWebView2PermissionRequestedEventArgs);
DS4_FWD(ICoreWebView2CreateCoreWebView2EnvironmentCompletedHandler);
DS4_FWD(ICoreWebView2CreateCoreWebView2ControllerCompletedHandler);
DS4_FWD(ICoreWebView2WebMessageReceivedEventHandler);
DS4_FWD(ICoreWebView2NewWindowRequestedEventHandler);
DS4_FWD(ICoreWebView2PermissionRequestedEventHandler);
DS4_FWD(ICoreWebView2DocumentTitleChangedEventHandler);
#undef DS4_FWD

#define DS4_IUNK_SLOTS(T) \
    HRESULT (STDMETHODCALLTYPE *QueryInterface)(T *This, REFIID riid, void **ppv); \
    ULONG   (STDMETHODCALLTYPE *AddRef)(T *This); \
    ULONG   (STDMETHODCALLTYPE *Release)(T *This)

#define DS4_CB_IFACE(Name, Arg1, Arg2) \
    typedef struct Name##Vtbl { \
        DS4_IUNK_SLOTS(Name); \
        HRESULT (STDMETHODCALLTYPE *Invoke)(Name *This, Arg1 a1, Arg2 a2); \
    } Name##Vtbl; \
    struct Name { const Name##Vtbl *lpVtbl; }

DS4_CB_IFACE(ICoreWebView2CreateCoreWebView2EnvironmentCompletedHandler, HRESULT, ICoreWebView2Environment *);
DS4_CB_IFACE(ICoreWebView2CreateCoreWebView2ControllerCompletedHandler, HRESULT, ICoreWebView2Controller *);
DS4_CB_IFACE(ICoreWebView2WebMessageReceivedEventHandler, ICoreWebView2 *, ICoreWebView2WebMessageReceivedEventArgs *);
DS4_CB_IFACE(ICoreWebView2NewWindowRequestedEventHandler, ICoreWebView2 *, ICoreWebView2NewWindowRequestedEventArgs *);
DS4_CB_IFACE(ICoreWebView2PermissionRequestedEventHandler, ICoreWebView2 *, ICoreWebView2PermissionRequestedEventArgs *);
DS4_CB_IFACE(ICoreWebView2DocumentTitleChangedEventHandler, ICoreWebView2 *, IUnknown *);
#undef DS4_CB_IFACE

typedef struct ICoreWebView2EnvironmentVtbl {
    DS4_IUNK_SLOTS(ICoreWebView2Environment);
    HRESULT (STDMETHODCALLTYPE *CreateCoreWebView2Controller)(ICoreWebView2Environment *, HWND,
        ICoreWebView2CreateCoreWebView2ControllerCompletedHandler *);
    HRESULT (STDMETHODCALLTYPE *CreateWebResourceResponse)(ICoreWebView2Environment *, void *, int,
        LPCWSTR, LPCWSTR, void **);
    HRESULT (STDMETHODCALLTYPE *get_BrowserVersionString)(ICoreWebView2Environment *, LPWSTR *);
    HRESULT (STDMETHODCALLTYPE *add_NewBrowserVersionAvailable)(ICoreWebView2Environment *, void *, EventRegistrationToken *);
    HRESULT (STDMETHODCALLTYPE *remove_NewBrowserVersionAvailable)(ICoreWebView2Environment *, EventRegistrationToken);
} ICoreWebView2EnvironmentVtbl;
struct ICoreWebView2Environment { const ICoreWebView2EnvironmentVtbl *lpVtbl; };

#define DS4_CTRL_BASE_SLOTS(T) \
    DS4_IUNK_SLOTS(T); \
    HRESULT (STDMETHODCALLTYPE *get_IsVisible)(T *, BOOL *); \
    HRESULT (STDMETHODCALLTYPE *put_IsVisible)(T *, BOOL); \
    HRESULT (STDMETHODCALLTYPE *get_Bounds)(T *, RECT *); \
    HRESULT (STDMETHODCALLTYPE *put_Bounds)(T *, RECT); \
    HRESULT (STDMETHODCALLTYPE *get_ZoomFactor)(T *, double *); \
    HRESULT (STDMETHODCALLTYPE *put_ZoomFactor)(T *, double); \
    HRESULT (STDMETHODCALLTYPE *add_ZoomFactorChanged)(T *, void *, EventRegistrationToken *); \
    HRESULT (STDMETHODCALLTYPE *remove_ZoomFactorChanged)(T *, EventRegistrationToken); \
    HRESULT (STDMETHODCALLTYPE *SetBoundsAndZoomFactor)(T *, RECT, double); \
    HRESULT (STDMETHODCALLTYPE *MoveFocus)(T *, int); \
    HRESULT (STDMETHODCALLTYPE *add_MoveFocusRequested)(T *, void *, EventRegistrationToken *); \
    HRESULT (STDMETHODCALLTYPE *remove_MoveFocusRequested)(T *, EventRegistrationToken); \
    HRESULT (STDMETHODCALLTYPE *add_GotFocus)(T *, void *, EventRegistrationToken *); \
    HRESULT (STDMETHODCALLTYPE *remove_GotFocus)(T *, EventRegistrationToken); \
    HRESULT (STDMETHODCALLTYPE *add_LostFocus)(T *, void *, EventRegistrationToken *); \
    HRESULT (STDMETHODCALLTYPE *remove_LostFocus)(T *, EventRegistrationToken); \
    HRESULT (STDMETHODCALLTYPE *add_AcceleratorKeyPressed)(T *, void *, EventRegistrationToken *); \
    HRESULT (STDMETHODCALLTYPE *remove_AcceleratorKeyPressed)(T *, EventRegistrationToken); \
    HRESULT (STDMETHODCALLTYPE *get_ParentWindow)(T *, HWND *); \
    HRESULT (STDMETHODCALLTYPE *put_ParentWindow)(T *, HWND); \
    HRESULT (STDMETHODCALLTYPE *NotifyParentWindowPositionChanged)(T *); \
    HRESULT (STDMETHODCALLTYPE *Close)(T *); \
    HRESULT (STDMETHODCALLTYPE *get_CoreWebView2)(T *, ICoreWebView2 **)

typedef struct ICoreWebView2ControllerVtbl { DS4_CTRL_BASE_SLOTS(ICoreWebView2Controller); } ICoreWebView2ControllerVtbl;
struct ICoreWebView2Controller { const ICoreWebView2ControllerVtbl *lpVtbl; };

typedef struct ICoreWebView2Controller2Vtbl {
    DS4_CTRL_BASE_SLOTS(ICoreWebView2Controller2);
    HRESULT (STDMETHODCALLTYPE *get_DefaultBackgroundColor)(ICoreWebView2Controller2 *, COREWEBVIEW2_COLOR *);
    HRESULT (STDMETHODCALLTYPE *put_DefaultBackgroundColor)(ICoreWebView2Controller2 *, COREWEBVIEW2_COLOR);
} ICoreWebView2Controller2Vtbl;
struct ICoreWebView2Controller2 { const ICoreWebView2Controller2Vtbl *lpVtbl; };

typedef struct ICoreWebView2SettingsVtbl {
    DS4_IUNK_SLOTS(ICoreWebView2Settings);
    HRESULT (STDMETHODCALLTYPE *get_IsScriptEnabled)(ICoreWebView2Settings *, BOOL *);
    HRESULT (STDMETHODCALLTYPE *put_IsScriptEnabled)(ICoreWebView2Settings *, BOOL);
    HRESULT (STDMETHODCALLTYPE *get_IsWebMessageEnabled)(ICoreWebView2Settings *, BOOL *);
    HRESULT (STDMETHODCALLTYPE *put_IsWebMessageEnabled)(ICoreWebView2Settings *, BOOL);
    HRESULT (STDMETHODCALLTYPE *get_AreDefaultScriptDialogsEnabled)(ICoreWebView2Settings *, BOOL *);
    HRESULT (STDMETHODCALLTYPE *put_AreDefaultScriptDialogsEnabled)(ICoreWebView2Settings *, BOOL);
    HRESULT (STDMETHODCALLTYPE *get_IsStatusBarEnabled)(ICoreWebView2Settings *, BOOL *);
    HRESULT (STDMETHODCALLTYPE *put_IsStatusBarEnabled)(ICoreWebView2Settings *, BOOL);
    HRESULT (STDMETHODCALLTYPE *get_AreDevToolsEnabled)(ICoreWebView2Settings *, BOOL *);
    HRESULT (STDMETHODCALLTYPE *put_AreDevToolsEnabled)(ICoreWebView2Settings *, BOOL);
    HRESULT (STDMETHODCALLTYPE *get_AreDefaultContextMenusEnabled)(ICoreWebView2Settings *, BOOL *);
    HRESULT (STDMETHODCALLTYPE *put_AreDefaultContextMenusEnabled)(ICoreWebView2Settings *, BOOL);
    HRESULT (STDMETHODCALLTYPE *get_AreHostObjectsAllowed)(ICoreWebView2Settings *, BOOL *);
    HRESULT (STDMETHODCALLTYPE *put_AreHostObjectsAllowed)(ICoreWebView2Settings *, BOOL);
    HRESULT (STDMETHODCALLTYPE *get_IsZoomControlEnabled)(ICoreWebView2Settings *, BOOL *);
    HRESULT (STDMETHODCALLTYPE *put_IsZoomControlEnabled)(ICoreWebView2Settings *, BOOL);
    HRESULT (STDMETHODCALLTYPE *get_IsBuiltInErrorPageEnabled)(ICoreWebView2Settings *, BOOL *);
    HRESULT (STDMETHODCALLTYPE *put_IsBuiltInErrorPageEnabled)(ICoreWebView2Settings *, BOOL);
} ICoreWebView2SettingsVtbl;
struct ICoreWebView2Settings { const ICoreWebView2SettingsVtbl *lpVtbl; };

typedef struct ICoreWebView2Vtbl {
    DS4_IUNK_SLOTS(ICoreWebView2);                                                        /* 0..2 */
    HRESULT (STDMETHODCALLTYPE *get_Settings)(ICoreWebView2 *, ICoreWebView2Settings **); /* 3 */
    HRESULT (STDMETHODCALLTYPE *get_Source)(ICoreWebView2 *, LPWSTR *);                   /* 4 */
    HRESULT (STDMETHODCALLTYPE *Navigate)(ICoreWebView2 *, LPCWSTR);                      /* 5 */
    HRESULT (STDMETHODCALLTYPE *NavigateToString)(ICoreWebView2 *, LPCWSTR);              /* 6 */
    void *s07_add_NavigationStarting;                                                     /* 7 */
    void *s08_remove_NavigationStarting;                                                  /* 8 */
    void *s09_add_ContentLoading;                                                         /* 9 */
    void *s10_remove_ContentLoading;                                                      /* 10 */
    void *s11_add_SourceChanged;                                                          /* 11 */
    void *s12_remove_SourceChanged;                                                       /* 12 */
    void *s13_add_HistoryChanged;                                                         /* 13 */
    void *s14_remove_HistoryChanged;                                                      /* 14 */
    void *s15_add_NavigationCompleted;                                                    /* 15 */
    void *s16_remove_NavigationCompleted;                                                 /* 16 */
    void *s17_add_FrameNavigationStarting;                                                /* 17 */
    void *s18_remove_FrameNavigationStarting;                                             /* 18 */
    void *s19_add_FrameNavigationCompleted;                                               /* 19 */
    void *s20_remove_FrameNavigationCompleted;                                            /* 20 */
    void *s21_add_ScriptDialogOpening;                                                    /* 21 */
    void *s22_remove_ScriptDialogOpening;                                                 /* 22 */
    HRESULT (STDMETHODCALLTYPE *add_PermissionRequested)(ICoreWebView2 *,
        ICoreWebView2PermissionRequestedEventHandler *, EventRegistrationToken *);        /* 23 */
    void *s24_remove_PermissionRequested;                                                 /* 24 */
    void *s25_add_ProcessFailed;                                                          /* 25 */
    void *s26_remove_ProcessFailed;                                                       /* 26 */
    HRESULT (STDMETHODCALLTYPE *AddScriptToExecuteOnDocumentCreated)(ICoreWebView2 *,
        LPCWSTR, void *);                                                                 /* 27 */
    void *s28_RemoveScriptToExecuteOnDocumentCreated;                                     /* 28 */
    HRESULT (STDMETHODCALLTYPE *ExecuteScript)(ICoreWebView2 *, LPCWSTR, void *);         /* 29 */
    void *s30_CapturePreview;                                                             /* 30 */
    HRESULT (STDMETHODCALLTYPE *Reload)(ICoreWebView2 *);                                 /* 31 */
    void *s32_PostWebMessageAsJson;                                                       /* 32 */
    void *s33_PostWebMessageAsString;                                                     /* 33 */
    HRESULT (STDMETHODCALLTYPE *add_WebMessageReceived)(ICoreWebView2 *,
        ICoreWebView2WebMessageReceivedEventHandler *, EventRegistrationToken *);         /* 34 */
    void *s35_remove_WebMessageReceived;                                                  /* 35 */
    void *s36_CallDevToolsProtocolMethod;                                                 /* 36 */
    void *s37_get_BrowserProcessId;                                                       /* 37 */
    void *s38_get_CanGoBack;                                                              /* 38 */
    void *s39_get_CanGoForward;                                                           /* 39 */
    void *s40_GoBack;                                                                     /* 40 */
    void *s41_GoForward;                                                                  /* 41 */
    void *s42_GetDevToolsProtocolEventReceiver;                                           /* 42 */
    void *s43_Stop;                                                                       /* 43 */
    HRESULT (STDMETHODCALLTYPE *add_NewWindowRequested)(ICoreWebView2 *,
        ICoreWebView2NewWindowRequestedEventHandler *, EventRegistrationToken *);         /* 44 */
    void *s45_remove_NewWindowRequested;                                                  /* 45 */
    HRESULT (STDMETHODCALLTYPE *add_DocumentTitleChanged)(ICoreWebView2 *,
        ICoreWebView2DocumentTitleChangedEventHandler *, EventRegistrationToken *);       /* 46 */
    void *s47_remove_DocumentTitleChanged;                                                /* 47 */
    HRESULT (STDMETHODCALLTYPE *get_DocumentTitle)(ICoreWebView2 *, LPWSTR *);            /* 48 */
    void *s49_AddHostObjectToScript;                                                      /* 49 */
    void *s50_RemoveHostObjectFromScript;                                                 /* 50 */
    HRESULT (STDMETHODCALLTYPE *OpenDevToolsWindow)(ICoreWebView2 *);                     /* 51 */
    void *s52_add_ContainsFullScreenElementChanged;                                       /* 52 */
    void *s53_remove_ContainsFullScreenElementChanged;                                    /* 53 */
    void *s54_get_ContainsFullScreenElement;                                              /* 54 */
    void *s55_add_WebResourceRequested;                                                   /* 55 */
    void *s56_remove_WebResourceRequested;                                                /* 56 */
    void *s57_AddWebResourceRequestedFilter;                                              /* 57 */
    void *s58_RemoveWebResourceRequestedFilter;                                           /* 58 */
    void *s59_add_WindowCloseRequested;                                                   /* 59 */
    void *s60_remove_WindowCloseRequested;                                                /* 60 */
} ICoreWebView2Vtbl;
struct ICoreWebView2 { const ICoreWebView2Vtbl *lpVtbl; };

typedef struct ICoreWebView2WebMessageReceivedEventArgsVtbl {
    DS4_IUNK_SLOTS(ICoreWebView2WebMessageReceivedEventArgs);
    HRESULT (STDMETHODCALLTYPE *get_Source)(ICoreWebView2WebMessageReceivedEventArgs *, LPWSTR *);
    HRESULT (STDMETHODCALLTYPE *get_WebMessageAsJson)(ICoreWebView2WebMessageReceivedEventArgs *, LPWSTR *);
    HRESULT (STDMETHODCALLTYPE *TryGetWebMessageAsString)(ICoreWebView2WebMessageReceivedEventArgs *, LPWSTR *);
} ICoreWebView2WebMessageReceivedEventArgsVtbl;
struct ICoreWebView2WebMessageReceivedEventArgs { const ICoreWebView2WebMessageReceivedEventArgsVtbl *lpVtbl; };

typedef struct ICoreWebView2NewWindowRequestedEventArgsVtbl {
    DS4_IUNK_SLOTS(ICoreWebView2NewWindowRequestedEventArgs);
    HRESULT (STDMETHODCALLTYPE *get_Uri)(ICoreWebView2NewWindowRequestedEventArgs *, LPWSTR *);
    HRESULT (STDMETHODCALLTYPE *put_NewWindow)(ICoreWebView2NewWindowRequestedEventArgs *, ICoreWebView2 *);
    HRESULT (STDMETHODCALLTYPE *get_NewWindow)(ICoreWebView2NewWindowRequestedEventArgs *, ICoreWebView2 **);
    HRESULT (STDMETHODCALLTYPE *put_Handled)(ICoreWebView2NewWindowRequestedEventArgs *, BOOL);
    HRESULT (STDMETHODCALLTYPE *get_Handled)(ICoreWebView2NewWindowRequestedEventArgs *, BOOL *);
    HRESULT (STDMETHODCALLTYPE *get_IsUserInitiated)(ICoreWebView2NewWindowRequestedEventArgs *, BOOL *);
    HRESULT (STDMETHODCALLTYPE *GetDeferral)(ICoreWebView2NewWindowRequestedEventArgs *, void **);
    HRESULT (STDMETHODCALLTYPE *get_WindowFeatures)(ICoreWebView2NewWindowRequestedEventArgs *, void **);
} ICoreWebView2NewWindowRequestedEventArgsVtbl;
struct ICoreWebView2NewWindowRequestedEventArgs { const ICoreWebView2NewWindowRequestedEventArgsVtbl *lpVtbl; };

typedef struct ICoreWebView2PermissionRequestedEventArgsVtbl {
    DS4_IUNK_SLOTS(ICoreWebView2PermissionRequestedEventArgs);
    HRESULT (STDMETHODCALLTYPE *get_Uri)(ICoreWebView2PermissionRequestedEventArgs *, LPWSTR *);
    HRESULT (STDMETHODCALLTYPE *get_PermissionKind)(ICoreWebView2PermissionRequestedEventArgs *, int *);
    HRESULT (STDMETHODCALLTYPE *get_IsUserInitiated)(ICoreWebView2PermissionRequestedEventArgs *, BOOL *);
    HRESULT (STDMETHODCALLTYPE *get_State)(ICoreWebView2PermissionRequestedEventArgs *, int *);
    HRESULT (STDMETHODCALLTYPE *put_State)(ICoreWebView2PermissionRequestedEventArgs *, int);
    HRESULT (STDMETHODCALLTYPE *GetDeferral)(ICoreWebView2PermissionRequestedEventArgs *, void **);
} ICoreWebView2PermissionRequestedEventArgsVtbl;
struct ICoreWebView2PermissionRequestedEventArgs { const ICoreWebView2PermissionRequestedEventArgsVtbl *lpVtbl; };

static const GUID DS4_IID_ICoreWebView2Controller2 =
    {0xc979903e, 0xd4ca, 0x4228, {0x92, 0xeb, 0x47, 0xee, 0x3f, 0xa9, 0x6e, 0xab}};
static const GUID DS4_IID_EnvCompleted =
    {0x4e8a3389, 0xc9d8, 0x4bd2, {0xb6, 0xb5, 0x12, 0x4f, 0xee, 0x6c, 0xc1, 0x4d}};
static const GUID DS4_IID_CtrlCompleted =
    {0x6c4819f3, 0xc9b7, 0x4260, {0x81, 0x27, 0xc9, 0xf5, 0xbd, 0xe7, 0xf6, 0x8c}};
static const GUID DS4_IID_WebMsgHandler =
    {0x57213f19, 0x00e6, 0x49fa, {0x8e, 0x07, 0x89, 0x8e, 0xa0, 0x1e, 0xcb, 0xd2}};
static const GUID DS4_IID_NewWinHandler =
    {0xd4c185fe, 0xc81c, 0x4989, {0x97, 0xaf, 0x2d, 0x3f, 0xa7, 0xab, 0x56, 0x51}};
static const GUID DS4_IID_PermHandler =
    {0x15e1c6a3, 0xc72a, 0x4df3, {0x91, 0xd7, 0xd0, 0x97, 0xfb, 0xec, 0x6b, 0xfd}};
static const GUID DS4_IID_TitleHandler =
    {0xf5f2b923, 0x953e, 0x4042, {0x9f, 0x95, 0xf3, 0xa1, 0x18, 0xe1, 0xaf, 0xd4}};

#endif
