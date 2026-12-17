/* client_backend.c — 本地一体式工作台后端(ds4-train)生命周期管理:
 * 探测 127.0.0.1:<port>/api/auth/status、解析工作台目录/图标/可执行文件、拉起托管子进程并等待就绪。
 * 平台底层原语(目录/进程/回环套接字)见 client_backend_os.c; 全文件零 getenv/DS4_* 环境变量。 */
#include "client_internal.h"
#include <stdlib.h>
#include <string.h>

static bool join_path(char *out, size_t n, const char *a, const char *b) {
    int r = snprintf(out, n, "%s/%s", a, b);
    return r > 0 && (size_t)r < n;
}

static bool has_studio_html(const char *root) {
    char p[DS4_CLIENT_PATH];
    return root && root[0] && join_path(p, sizeof p, root, "web/studio.html") && ds4_os_file_exists(p);
}

bool ds4_client_resolve_paths(const ds4_client_opts *o, char *root, size_t rn,
                              char *srv, size_t sn, char *icon, size_t in,
                              char *err, size_t en) {
    if (root && rn) root[0] = '\0';
    if (srv && sn) srv[0] = '\0';
    if (icon && in) icon[0] = '\0';
    if (err && en) err[0] = '\0';

    char exe_dir[DS4_CLIENT_PATH] = "";
    char cwd[DS4_CLIENT_PATH] = "";
    ds4_os_exe_dir(exe_dir, sizeof exe_dir);
    ds4_os_cwd(cwd, sizeof cwd);

    char found_root[DS4_CLIENT_PATH] = "";
    if (o && o->root[0]) {
        if (!has_studio_html(o->root)) {
            snprintf(err, en, "--root 目录下缺少 web/studio.html: %s", o->root);
            return false;
        }
        snprintf(found_root, sizeof found_root, "%s", o->root);
    } else if (has_studio_html(exe_dir)) {
        snprintf(found_root, sizeof found_root, "%s", exe_dir);
    } else if (has_studio_html(cwd)) {
        snprintf(found_root, sizeof found_root, "%s", cwd);
    } else {
        snprintf(err, en, "未找到 web/studio.html（请在仓库根目录运行或通过 --root 指定）");
        return false;
    }
    if (root && rn) snprintf(root, rn, "%s", found_root);

    if (icon && in) {
        char p[DS4_CLIENT_PATH];
        if (join_path(p, sizeof p, found_root, "web/icon-512.png") && ds4_os_file_exists(p)) {
            snprintf(icon, in, "%s", p);
        } else if (join_path(p, sizeof p, found_root, "web/logo.jpg") && ds4_os_file_exists(p)) {
            snprintf(icon, in, "%s", p);
        }
    }

#ifdef _WIN32
    const char *bin_name = "ds4-train.exe";
#else
    const char *bin_name = "ds4-train";
#endif
    char found_srv[DS4_CLIENT_PATH] = "";
    if (o && o->server_bin[0]) {
        if (!ds4_os_exe_exists(o->server_bin)) {
            snprintf(err, en, "--server-bin 不可执行或不存在: %s", o->server_bin);
            return false;
        }
        snprintf(found_srv, sizeof found_srv, "%s", o->server_bin);
    } else {
        char p1[DS4_CLIENT_PATH] = "", p2[DS4_CLIENT_PATH] = "";
        if (exe_dir[0] && join_path(p1, sizeof p1, exe_dir, bin_name) && ds4_os_exe_exists(p1)) {
            snprintf(found_srv, sizeof found_srv, "%s", p1);
        } else if (join_path(p2, sizeof p2, found_root, bin_name) && ds4_os_exe_exists(p2)) {
            snprintf(found_srv, sizeof found_srv, "%s", p2);
        } else {
            snprintf(err, en, "未找到工作台后端 %s（请先执行 make 编译或使用 --server-bin 指定）", bin_name);
            return false;
        }
    }
    if (srv && sn) snprintf(srv, sn, "%s", found_srv);
    return true;
}

void ds4_client_read_tail(const char *path, char *out, size_t out_n, int max_lines) {
    if (!out || out_n == 0) return;
    out[0] = '\0';
    if (!path || !path[0] || max_lines <= 0) return;
    FILE *f = fopen(path, "rb");
    if (!f) return;
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return; }
    long sz = ftell(f);
    if (sz <= 0) { fclose(f); return; }
    long start = sz > 8192 ? sz - 8192 : 0;
    if (fseek(f, start, SEEK_SET) != 0) { fclose(f); return; }
    size_t want = (size_t)(sz - start);
    char *buf = malloc(want + 1);
    if (!buf) { fclose(f); return; }
    size_t rd = fread(buf, 1, want, f);
    fclose(f);
    buf[rd] = '\0';
    while (rd > 0 && (buf[rd - 1] == '\n' || buf[rd - 1] == '\r')) buf[--rd] = '\0';
    if (rd == 0) { free(buf); return; }

    const char *p = buf + rd;
    int lines = 0;
    while (p > buf) {
        if (p[-1] == '\n') {
            lines++;
            if (lines >= max_lines) break;
        }
        p--;
    }
    snprintf(out, out_n, "%s", p);
    free(buf);
}

static void set_backend_port(ds4_backend *b, int port, bool owned) {
    b->port = port;
    b->owned = owned;
    snprintf(b->origin, sizeof b->origin, "http://127.0.0.1:%d", port);
    snprintf(b->url, sizeof b->url, "http://127.0.0.1:%d/", port);
}

bool ds4_backend_ensure(ds4_backend *b, const ds4_client_opts *o, const char *data_dir,
                        const volatile int *cancel, void (*on_step)(const char *msg, void *ud),
                        void *ud, char *err, size_t err_len) {
    memset(b, 0, sizeof *b);
#ifndef _WIN32
    b->pid = -1;
#endif
    if (err && err_len) err[0] = '\0';
    if (data_dir && data_dir[0]) {
        snprintf(b->log_path, sizeof b->log_path, "%s/ds4-train.log", data_dir);
    }

    if (on_step) on_step("正在检测本地工作台服务…", ud);
    ds4_probe_res pr = ds4_client_probe_studio(o->port, 250);
    if (pr == DS4_PROBE_STUDIO) {
        set_backend_port(b, o->port, false);
        return true;
    }
    if (pr == DS4_PROBE_OTHER && o->port_explicit) {
        snprintf(err, err_len, "端口 %d 已被其他程序占用，请使用 --port 指定空闲端口", o->port);
        return false;
    }
    if (o->no_spawn) {
        snprintf(err, err_len, "未检测到运行中的 ds4-train (127.0.0.1:%d)，且已指定 --no-spawn", o->port);
        return false;
    }

    int target_port = 0;
    if (o->port_explicit) {
        if (!ds4_client_port_free(o->port) || !ds4_client_port_free(o->port + 1)) {
            snprintf(err, err_len, "指定端口 %d 或其模型端口 %d 已被占用", o->port, o->port + 1);
            return false;
        }
        target_port = o->port;
    } else {
        for (int p = o->port; p <= o->port + 40 && p <= 65534; p += 2) {
            ds4_probe_res rp = ds4_client_probe_studio(p, 150);
            if (rp == DS4_PROBE_STUDIO) {
                set_backend_port(b, p, false);
                return true;
            }
            if (rp == DS4_PROBE_DOWN && ds4_client_port_free(p) && ds4_client_port_free(p + 1)) {
                target_port = p;
                break;
            }
        }
        if (target_port == 0) {
            snprintf(err, err_len, "从 %d 起的端口均被占用，请用 --port 指定空闲端口", o->port);
            return false;
        }
    }

    char root[DS4_CLIENT_PATH], srv[DS4_CLIENT_PATH];
    if (!ds4_client_resolve_paths(o, root, sizeof root, srv, sizeof srv, NULL, 0, err, err_len)) {
        return false;
    }

    char step_msg[128];
    snprintf(step_msg, sizeof step_msg, "正在启动本地工作台 (127.0.0.1:%d)…", target_port);
    if (on_step) on_step(step_msg, ud);
    if (!ds4_os_spawn_backend(b, srv, root, o->host, target_port, err, err_len)) return false;

    long long deadline = ds4_os_now_ms() + 15000LL;
    while (ds4_os_now_ms() < deadline) {
        if (cancel && *cancel) {
            ds4_backend_stop(b);
            snprintf(err, err_len, "启动已取消");
            return false;
        }
        int ec = 0;
        if (ds4_os_child_exited(b, &ec)) {
            snprintf(err, err_len, "ds4-train 提前退出 (code=%d)", ec);
            return false;
        }
        if (ds4_client_probe_studio(target_port, 250) == DS4_PROBE_STUDIO) {
            set_backend_port(b, target_port, true);
            return true;
        }
        ds4_os_sleep_ms(80);
    }
    ds4_backend_stop(b);
    snprintf(err, err_len, "等待 ds4-train 就绪超时 (127.0.0.1:%d)", target_port);
    return false;
}
