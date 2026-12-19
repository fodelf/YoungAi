/* client_internal.h — ds4-client 应用层内部契约: 参数、本地后端生命周期、URL 归属与启动页生成。 */
#ifndef DS4_CLIENT_INTERNAL_H
#define DS4_CLIENT_INTERNAL_H

#include "ds4_webview.h"
#include "../common/ds4_json.h"
#include <stdbool.h>
#include <stddef.h>
#include <stdio.h>

#define DS4_CLIENT_PATH 1024
#define DS4_CLIENT_DEFAULT_PORT 8000
#define DS4_CLIENT_DEFAULT_W 1440
#define DS4_CLIENT_DEFAULT_H 920

typedef struct {
    int port;
    bool port_explicit;
    int width;
    int height;
    bool devtools;
    bool no_spawn;
    bool show_help;
    bool show_version;
    bool check_update;
    bool do_upgrade;
    bool prerelease;
    bool no_update_check;
    bool install_desktop;
    char host[64];
    char root[DS4_CLIENT_PATH];
    char server_bin[DS4_CLIENT_PATH];
    char title[128];
    char update_repo[128];
    char update_url[512];
    char remote_url[256];
} ds4_client_opts;

typedef enum {
    DS4_PROBE_DOWN = 0,
    DS4_PROBE_STUDIO = 1,
    DS4_PROBE_OTHER = 2
} ds4_probe_res;

typedef struct {
    int port;
    bool owned;
    char url[256];
    char origin[256];
    char log_path[DS4_CLIENT_PATH];
    char app_root[DS4_CLIENT_PATH];
    char run_root[DS4_CLIENT_PATH];
#ifdef _WIN32
    void *proc;
    void *job;
#else
    long pid;
#endif
} ds4_backend;

/* client_splash.c */
void ds4_client_fit_window_size(int wa_w, int wa_h, int req_w, int req_h, int *out_w, int *out_h);
int ds4_client_strncasecmp(const char *a, const char *b, size_t n);
bool ds4_client_parse_args(int argc, char **argv, ds4_client_opts *o, char *err, size_t err_len);
void ds4_client_usage(FILE *f);
bool ds4_client_url_scheme_ok(const char *url);
bool ds4_client_is_same_origin(const char *url, const char *allowed_origin);
bool ds4_client_is_external_url(const char *url, const char *allowed_origin);
void ds4_client_build_init_js(ds4_buf *out, const char *platform, const char *engine, int port);
const char *ds4_client_splash_html(void);
void ds4_client_status_js(ds4_buf *out, const char *phase, const char *title,
                          const char *detail, const char *log_tail);

/* client_backend.c & client_backend_os.c */
bool ds4_client_data_dir(char *out, size_t n);
bool ds4_client_resolve_paths(const ds4_client_opts *o, char *root, size_t rn,
                              char *srv, size_t sn, char *icon, size_t in,
                              char *err, size_t en);
bool ds4_client_origin_from_url(const char *url, char *origin, size_t n, int *port_out);
bool ds4_client_load_remote_url(const char *data_dir, char *out, size_t n);
bool ds4_client_save_remote_url(const char *data_dir, const char *url);
bool ds4_os_prepare_runtime_root(const char *app_root, const char *data_dir,
                                 char *out, size_t n, char *err, size_t en);
void ds4_runtime_stop_model_server(const char *app_root, const char *run_root);
ds4_probe_res ds4_client_probe_studio(int port, int timeout_ms);
bool ds4_client_probe_model_server(int port, int timeout_ms);
bool ds4_client_backend_downloading(int port, int timeout_ms);
bool ds4_client_backend_cancel_download(int port, int timeout_ms);
bool ds4_client_port_free(int port);
void ds4_client_read_tail(const char *path, char *out, size_t out_n, int max_lines);
bool ds4_backend_ensure(ds4_backend *b, const ds4_client_opts *o, const char *data_dir,
                        const volatile int *cancel, void (*on_step)(const char *msg, void *ud),
                        void *ud, char *err, size_t err_len);
void ds4_backend_stop(ds4_backend *b);

void ds4_os_sleep_ms(int ms);
long long ds4_os_now_ms(void);
bool ds4_os_file_exists(const char *path);
bool ds4_os_exe_exists(const char *path);
bool ds4_os_exe_path(char *out, size_t n);
bool ds4_os_exe_dir(char *out, size_t n);
bool ds4_os_cwd(char *out, size_t n);
bool ds4_os_spawn_backend(ds4_backend *b, const char *srv, const char *root,
                          const char *host, int port, char *err, size_t en);
bool ds4_os_child_exited(ds4_backend *b, int *exit_code);

/* client_desktop.c */
bool ds4_client_parse_xdg_desktop(const char *content, const char *home, char *out, size_t n);
bool ds4_client_format_desktop_entry(const char *exe, const char *root, const char *icon,
                                     char *out, size_t n);
bool ds4_client_install_desktop(const ds4_client_opts *o, char *desktop_out, size_t dn,
                                char *app_out, size_t an, char *err, size_t en);
int ds4_client_run_install_desktop(const ds4_client_opts *o);
void ds4_client_maybe_install_desktop(const ds4_client_opts *o);

/* client_instance.c */
typedef struct ds4_instance ds4_instance;
typedef void (*ds4_instance_activate_fn)(void *ud);
bool ds4_instance_acquire(const char *data_dir, ds4_instance **out, char *err, size_t err_len);
void ds4_instance_listen(ds4_instance *inst, ds4_instance_activate_fn on_activate, void *ud);
void ds4_instance_release(ds4_instance *inst);

#endif
