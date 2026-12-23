/* client_update.h — GitHub Releases 自升级契约: 版本比较、Release 解析、SHA-256 校验、跨平台 HTTP 与原子替换。 */
#ifndef DS4_CLIENT_UPDATE_H
#define DS4_CLIENT_UPDATE_H

#include "client_internal.h"
#include <stdint.h>

#ifndef DS4_CLIENT_VERSION
#define DS4_CLIENT_VERSION "v0.6.10-dev"
#endif

#ifndef DS4_UPDATE_DEFAULT_REPO
#define DS4_UPDATE_DEFAULT_REPO "fodelf/YoungAi"
#endif

typedef struct {
    bool has_update;
    bool prerelease;
    char current_version[64];
    char tag[64];
    char html_url[512];
    char asset_name[96];
    char asset_url[512];
    char sha256_url[512];
    char notes[1024];
    uint64_t asset_size;
} ds4_update_info;

/* 编译期元数据与目标平台资产名 */
const char *ds4_client_version(void);
const char *ds4_client_arch(void);
const char *ds4_client_asset_name(void);
bool ds4_update_is_installer(const char *asset_name);

/* 仓库与 URL 安全校验、SemVer 2.0 比较 */
bool ds4_update_repo_ok(const char *repo);
bool ds4_update_url_allowed(const char *url, bool allow_loopback_http);
int ds4_ver_cmp(const char *a, const char *b);
bool ds4_ver_is_newer(const char *cur, const char *cand);

/* Release JSON 与 sha256sums 解析及文件校验 */
bool ds4_update_parse_release(const char *json, const char *asset_name,
                              bool allow_prerelease, bool allow_loopback_http,
                              ds4_update_info *out, char *err, size_t err_len);
bool ds4_update_find_sha256(const char *manifest, const char *filename, char hex_out[65]);
bool ds4_update_sha256_file(const char *path, char hex_out[65]);

/* 高层检查、下载验证安装、前端暗色提示条脚本 */
bool ds4_update_check(const ds4_client_opts *opts, const char *cur_ver,
                      ds4_update_info *out, char *err, size_t err_len);
bool ds4_update_install(const char *target_exe, const ds4_update_info *info,
                        bool allow_loopback_http, const volatile int *cancel,
                        void (*on_step)(const char *msg, void *ud), void *ud,
                        char *err, size_t err_len);
void ds4_update_banner_js(ds4_buf *out, const char *state, const char *ver,
                          const char *detail, const char *html_url);

/* 平台 HTTPS 获取/下载、可执行文件原子替换、遗留 .old 清理与重启 (client_update_http.c) */
bool ds4_http_get_buf(const char *url, ds4_buf *out, size_t max_bytes,
                      int timeout_sec, char *err, size_t err_len);
bool ds4_http_download_file(const char *url, const char *dest_path,
                            const volatile int *cancel, int timeout_sec,
                            char *err, size_t err_len);
bool ds4_update_replace_exe(const char *target_exe, const char *staged_file,
                            char *err, size_t err_len);
void ds4_update_cleanup_old_exe(void);
bool ds4_update_relaunch(const char *exe_path, char *const *argv);

/* 原地安装包升级与重启切换 (client_update_apply.c) */
bool ds4_update_find_app_bundle(const char *exe_path, char *out, size_t n);
bool ds4_update_apply_installer(const char *exe_path, const char *staged_file,
                                const char *asset_name,
                                void (*on_step)(const char *msg, void *ud), void *ud,
                                char *err, size_t err_len);
bool ds4_update_finish_staged(char *const *argv, bool relaunch);

#endif
