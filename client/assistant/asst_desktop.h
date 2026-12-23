/* asst_desktop.h — 桌面实况操控(Skydive 模式, 方案稿 docs/assistant/assistant_skydive.md)。
 * 独立头(遵守 <=500 行守卫, 不挤爆 asst_internal.h): 桌面状态开关、混合感知(抓屏+AX控件树)、
 * 原生输入注入、透明屏幕浮层 HUD 控制、安全守门与语音播报(TTS WAV)。 */
#ifndef DS4_ASST_DESKTOP_H
#define DS4_ASST_DESKTOP_H
#include "asst_internal.h"

#define ASST_DESK_MAX_ELEMS 150

typedef struct {
    char role[40];
    char title[128];
    char value[128];
    char desc[128];
    int x, y, w, h;        /* 中心 (x,y) 与宽高 (w,h), 逻辑屏幕坐标 */
    int x1, y1;            /* 左上角 (x1,y1), 命中测试用 */
    bool clickable, editable, secure, focused;
} asst_desk_elem;

typedef struct {
    int width, height;     /* 主屏逻辑尺寸(点) */
    double scale;          /* Retina 缩放倍率 */
    int cursor_x, cursor_y;
    char app[128], bundle[128], title[256];
    bool focused_secure;   /* 当前焦点控件是密码框或位于敏感安全应用 */
    asst_desk_elem *elems;
    int nelems;
    char shot_rel[96];     /* 工作区相对路径 .desktop/screen-*.png */
    long ts;
} asst_desk_snap;

typedef struct {
    bool supported, enabled, screen_perm, ax_perm, ready, hud_running, tts_available, running;
    char platform[16];
    char front_app[128], front_title[256];
    char abort_reason[64], err[256];
    int width, height;
    double scale;
} asst_desk_st;

typedef struct {
    bool deny;             /* 密码框/口令直接拒 */
    bool hit;              /* 高危落点/破坏性快捷键/敏感应用: 一次性审批(红卡) */
    bool secure;
    char why[256], app[128], text[128], shot[96];
    int x, y, w, h;        /* 落点与屏幕尺寸(页面红圈按比例画) */
} asst_desk_sig;

/* ---------------- 生命周期与状态(tool_desktop.c) ---------------- */
void asst_desktop_init(void);
void asst_desktop_shutdown(void);
void asst_desktop_set_switch_path(const char *path);   /* 单测覆盖开关路径, 不碰真实 ~/.young/studio/desktop */
void asst_desktop_status(asst_desk_st *st);
bool asst_desktop_enable(char *err, size_t errn);
bool asst_desktop_disable(char *err, size_t errn);
bool asst_desktop_on(void);
void asst_desktop_set_running(bool on, const char *sid, const char *status_text);
void asst_desktop_abort_run(const char *reason);

/* ---------------- 工具执行与首帧感知(tool_desktop.c) ---------------- */
bool asst_desktop_tool(const char *name);
char *asst_desktop_tool_exec(const char *sid, const char *tool, const char *args, int *ok);
char *asst_desktop_auto_context(bool zh, char *shot_rel_out, size_t sn);
char *asst_desktop_ui_text(const asst_desk_snap *s);
char *asst_desktop_ui_json(const asst_desk_snap *s);
bool asst_desktop_hit(const asst_desk_snap *s, int x, int y, char *label, size_t n);
void asst_desktop_snap_free(asst_desk_snap *s);
bool asst_desktop_last_frame(asst_desk_snap *out);
bool asst_desktop_capture_png(ds4_buf *png, int *w, int *h, double *scale, char *err, size_t errn);
bool asst_desktop_probe_ui(asst_desk_snap *s, int max_elems, char *err, size_t errn);
bool asst_desktop_request_perms(const char *which, char *err, size_t errn);
bool asst_desktop_annotate(const char *args_json, char *err, size_t errn);
bool asst_desktop_tts_wav(const char *text, ds4_buf *wav, char *err, size_t errn);

/* ---------------- 守门(sbx_desktop_guard.c) ---------------- */
void asst_desktop_guard_judge(const char *tool, const char *args, const asst_desk_snap *frame,
                              bool focused_secure, asst_desk_sig *sig);
void asst_desktop_guard_check(const char *tool, const char *args, asst_desk_sig *sig);
void asst_desktop_guard_extra(const asst_desk_sig *sig, char *out, size_t n);

/* ---------------- HUD 子进程管理(tool_desktop_hud.c) ---------------- */
void asst_desk_hud_start(void);
void asst_desk_hud_stop(void);
bool asst_desk_hud_running(void);
void asst_desk_hud_send(const char *json_line);
void asst_desk_hud_status(bool active, const char *text);
void asst_desk_hud_ripple(int x, int y, const char *label);
void asst_desk_hud_drag(int x1, int y1, int x2, int y2);
void asst_desk_hud_clear(void);

/* ---------------- 平台后端(tool_desktop_mac.m / tool_desktop_stub.c) ---------------- */
bool asst_desk_os_supported(void);
const char *asst_desk_os_platform(void);
void asst_desk_os_perms(bool *screen_perm, bool *ax_perm);
void asst_desk_os_probe_screen(void);
bool asst_desk_os_request_perms(const char *which, char *err, size_t errn);
void asst_desk_os_screen_size(int *w, int *h, double *scale);
void asst_desk_os_front_app(char *app, size_t an, char *bundle, size_t bn, char *title, size_t tn);
bool asst_desk_os_focused_secure(void);
bool asst_desk_os_capture_png(ds4_buf *png, int *w, int *h, double *scale, char *err, size_t errn);
bool asst_desk_os_ui_tree(asst_desk_snap *snap, int max_elems, char *err, size_t errn);
bool asst_desk_os_click(int x, int y, const char *button, int clicks, const char *mods, char *err, size_t errn);
bool asst_desk_os_drag(int x1, int y1, int x2, int y2, int ms, char *err, size_t errn);
bool asst_desk_os_scroll(int x, int y, int dx, int dy, char *err, size_t errn);
bool asst_desk_os_type(const char *text, bool submit, char *err, size_t errn);
bool asst_desk_os_key(const char *key, char *err, size_t errn);
bool asst_desk_os_open_app(const char *app, char *err, size_t errn);

#ifdef __APPLE__
/* 直接在当前进程执行 macOS 系统调用(供 YoungAi.app 宿主进程直接执行, 或无宿主时兜底) */
void asst_desk_mac_perms(bool *screen_perm, bool *ax_perm);
void asst_desk_mac_probe_screen(void);
bool asst_desk_mac_request_perms(const char *which, char *err, size_t errn);
void asst_desk_mac_screen_size(int *w, int *h, double *scale);
void asst_desk_mac_front_app(char *app, size_t an, char *bundle, size_t bn, char *title, size_t tn);
bool asst_desk_mac_focused_secure(void);
bool asst_desk_mac_capture_png(ds4_buf *png, int *w, int *h, double *scale, char *err, size_t errn);
bool asst_desk_mac_ui_tree(asst_desk_snap *snap, int max_elems, char *err, size_t errn);
bool asst_desk_mac_click(int x, int y, const char *button, int clicks, const char *mods, char *err, size_t errn);
bool asst_desk_mac_drag(int x1, int y1, int x2, int y2, int ms, char *err, size_t errn);
bool asst_desk_mac_scroll(int x, int y, int dx, int dy, char *err, size_t errn);
bool asst_desk_mac_type(const char *text, bool submit, char *err, size_t errn);
bool asst_desk_mac_key(const char *key, char *err, size_t errn);
bool asst_desk_mac_open_app(const char *app, char *err, size_t errn);
#endif

#endif
