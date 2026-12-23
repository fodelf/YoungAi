/* client_skydive_host_mac.m — 运行在 YoungAi.app 主进程内的 macOS Skydive 宿主服务:
 * 为什么必须由 YoungAi.app 自身执行 TCC / ScreenCaptureKit / AXUIElement / CGEvent:
 *   macOS 对自签名(ad-hoc)应用的辅助功能与录屏权限严格绑定在主包 YoungAi.app (ai.young.desktop) 上,
 *   子进程 young-studio 拥有独立签名与 CDHash, 即使在系统设置里勾选了 YoungAi, young-studio 里的
 *   AXIsProcessTrusted() 仍永远返回 false。
 * 本模块在 YoungAi.app 内监听 0600 权限的本机 Unix Socket (~/.young/studio/skydive.sock),
 * 让 young-studio 的桌面权限查询/授权引导/抓屏/控件树/键鼠操控全部由 YoungAi.app 本尊执行。 */
#ifdef __APPLE__
#import "../assistant/asst_desktop.h"
#import "young_paths.h"
#import <Cocoa/Cocoa.h>
#import <errno.h>
#import <pthread.h>
#import <sys/socket.h>
#import <sys/stat.h>
#import <sys/un.h>
#import <unistd.h>

static int g_srv_fd = -1;
static volatile int g_srv_run = 0;
static pthread_t g_srv_th;
static bool g_srv_started;
static char g_sock_path[256];

static bool write_all(int fd, const void *buf, size_t n) {
    const uint8_t *p = (const uint8_t *)buf;
    while (n > 0) {
        ssize_t w = write(fd, p, n);
        if (w < 0) { if (errno == EINTR) continue; return false; }
        if (w == 0) return false;
        p += (size_t)w;
        n -= (size_t)w;
    }
    return true;
}

static bool read_line(int fd, ds4_buf *out) {
    char c;
    while (out->len < 65536) {
        ssize_t r = read(fd, &c, 1);
        if (r < 0) { if (errno == EINTR) continue; return false; }
        if (r == 0) break;
        if (c == '\n') break;
        ds4_buf_putc(out, c);
    }
    ds4_buf_putc(out, 0);
    return out->len > 1;
}

static void send_reply(int fd, NSDictionary *hdr, const void *bin, size_t bin_len) {
    NSMutableDictionary *m = [hdr mutableCopy];
    if (bin && bin_len > 0) m[@"bin_len"] = @(bin_len);
    NSData *jd = [NSJSONSerialization dataWithJSONObject:m options:0 error:nil];
    if (!jd) return;
    if (!write_all(fd, jd.bytes, jd.length) || !write_all(fd, "\n", 1)) return;
    if (bin && bin_len > 0) write_all(fd, bin, bin_len);
}

static NSString *s_val(NSDictionary *d, NSString *k) {
    id v = d[k];
    return [v isKindOfClass:[NSString class]] ? (NSString *)v : @"";
}

static void handle_client(int fd) {
    struct timeval tv = { 8, 0 };
    setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof tv);
    setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof tv);
    ds4_buf line = {0};
    if (!read_line(fd, &line)) { ds4_buf_free(&line); return; }
    @autoreleasepool {
        NSData *d = [NSData dataWithBytes:line.ptr length:line.len - 1];
        ds4_buf_free(&line);
        id parsed = [NSJSONSerialization JSONObjectWithData:d options:0 error:nil];
        if (![parsed isKindOfClass:[NSDictionary class]]) {
            send_reply(fd, @{ @"ok": @NO, @"err": @"bad json" }, NULL, 0);
            return;
        }
        NSDictionary *req = (NSDictionary *)parsed;
        NSString *op = s_val(req, @"op");
        char err[256] = "";

        if ([op isEqualToString:@"perms"]) {
            if ([req[@"probe"] boolValue]) asst_desk_mac_probe_screen();
            bool sc = false, ax = false;
            asst_desk_mac_perms(&sc, &ax);
            int w = 0, h = 0; double scale = 1.0;
            asst_desk_mac_screen_size(&w, &h, &scale);
            char app[128] = "", bun[128] = "", tit[256] = "";
            asst_desk_mac_front_app(app, sizeof app, bun, sizeof bun, tit, sizeof tit);
            bool sec = asst_desk_mac_focused_secure();
            send_reply(fd, @{
                @"ok": @YES, @"screen": @(sc), @"ax": @(ax),
                @"w": @(w), @"h": @(h), @"scale": @(scale),
                @"app": [NSString stringWithUTF8String:app] ?: @"",
                @"bundle": [NSString stringWithUTF8String:bun] ?: @"",
                @"title": [NSString stringWithUTF8String:tit] ?: @"",
                @"sec": @(sec)
            }, NULL, 0);
            return;
        }
        if ([op isEqualToString:@"request_perms"]) {
            NSString *which = s_val(req, @"which");
            __block bool ok = false;
            __block NSString *emsg = @"";
            dispatch_sync(dispatch_get_main_queue(), ^{
                char e[256] = "";
                ok = asst_desk_mac_request_perms(which.UTF8String, e, sizeof e);
                if (e[0]) emsg = [NSString stringWithUTF8String:e] ?: @"";
            });
            send_reply(fd, @{ @"ok": @(ok), @"err": emsg }, NULL, 0);
            return;
        }
        if ([op isEqualToString:@"capture"]) {
            ds4_buf png = {0};
            int w = 0, h = 0; double scale = 1.0;
            bool ok = asst_desk_mac_capture_png(&png, &w, &h, &scale, err, sizeof err);
            send_reply(fd, @{
                @"ok": @(ok), @"w": @(w), @"h": @(h), @"scale": @(scale),
                @"err": [NSString stringWithUTF8String:err] ?: @""
            }, ok ? png.ptr : NULL, ok ? png.len : 0);
            ds4_buf_free(&png);
            return;
        }
        if ([op isEqualToString:@"ui"]) {
            int max_e = [req[@"max"] intValue];
            if (max_e <= 0 || max_e > ASST_DESK_MAX_ELEMS) max_e = 80;
            asst_desk_snap snap; memset(&snap, 0, sizeof snap);
            bool ok = asst_desk_mac_ui_tree(&snap, max_e, err, sizeof err);
            size_t blen = (snap.elems && snap.nelems > 0) ? (size_t)snap.nelems * sizeof(asst_desk_elem) : 0;
            send_reply(fd, @{
                @"ok": @(ok), @"w": @(snap.width), @"h": @(snap.height), @"scale": @(snap.scale),
                @"cx": @(snap.cursor_x), @"cy": @(snap.cursor_y), @"sec": @(snap.focused_secure),
                @"app": [NSString stringWithUTF8String:snap.app] ?: @"",
                @"bundle": [NSString stringWithUTF8String:snap.bundle] ?: @"",
                @"title": [NSString stringWithUTF8String:snap.title] ?: @"",
                @"nelems": @(snap.nelems),
                @"err": [NSString stringWithUTF8String:err] ?: @""
            }, blen ? snap.elems : NULL, blen);
            free(snap.elems);
            return;
        }
        if ([op isEqualToString:@"click"]) {
            bool ok = asst_desk_mac_click([req[@"x"] intValue], [req[@"y"] intValue],
                s_val(req, @"button").UTF8String, [req[@"clicks"] intValue],
                s_val(req, @"mods").UTF8String, err, sizeof err);
            send_reply(fd, @{ @"ok": @(ok), @"err": [NSString stringWithUTF8String:err] ?: @"" }, NULL, 0);
            return;
        }
        if ([op isEqualToString:@"drag"]) {
            bool ok = asst_desk_mac_drag([req[@"x1"] intValue], [req[@"y1"] intValue],
                [req[@"x2"] intValue], [req[@"y2"] intValue], [req[@"ms"] intValue], err, sizeof err);
            send_reply(fd, @{ @"ok": @(ok), @"err": [NSString stringWithUTF8String:err] ?: @"" }, NULL, 0);
            return;
        }
        if ([op isEqualToString:@"scroll"]) {
            bool ok = asst_desk_mac_scroll([req[@"x"] intValue], [req[@"y"] intValue],
                [req[@"dx"] intValue], [req[@"dy"] intValue], err, sizeof err);
            send_reply(fd, @{ @"ok": @(ok), @"err": [NSString stringWithUTF8String:err] ?: @"" }, NULL, 0);
            return;
        }
        if ([op isEqualToString:@"type"]) {
            bool ok = asst_desk_mac_type(s_val(req, @"text").UTF8String, [req[@"submit"] boolValue], err, sizeof err);
            send_reply(fd, @{ @"ok": @(ok), @"err": [NSString stringWithUTF8String:err] ?: @"" }, NULL, 0);
            return;
        }
        if ([op isEqualToString:@"key"]) {
            bool ok = asst_desk_mac_key(s_val(req, @"key").UTF8String, err, sizeof err);
            send_reply(fd, @{ @"ok": @(ok), @"err": [NSString stringWithUTF8String:err] ?: @"" }, NULL, 0);
            return;
        }
        if ([op isEqualToString:@"open_app"]) {
            bool ok = asst_desk_mac_open_app(s_val(req, @"app").UTF8String, err, sizeof err);
            send_reply(fd, @{ @"ok": @(ok), @"err": [NSString stringWithUTF8String:err] ?: @"" }, NULL, 0);
            return;
        }
        send_reply(fd, @{ @"ok": @NO, @"err": @"unknown op" }, NULL, 0);
    }
}

static void *srv_loop(void *arg) {
    (void)arg;
    while (g_srv_run) {
        int cfd = accept(g_srv_fd, NULL, NULL);
        if (cfd < 0) {
            if (errno == EINTR) continue;
            if (!g_srv_run) break;
            usleep(20000);
            continue;
        }
        handle_client(cfd);
        close(cfd);
    }
    return NULL;
}

void ds4_mac_skydive_host_start(void) {
    if (g_srv_started) return;
    char dir[256] = "";
    if (!young_user_subpath("studio", dir, sizeof dir)) return;
    char root[256] = "";
    if (young_user_root(root, sizeof root)) mkdir(root, 0700);
    mkdir(dir, 0700);
    if (!young_user_subpath("studio/skydive.sock", g_sock_path, sizeof g_sock_path)) return;
    struct sockaddr_un sa;
    memset(&sa, 0, sizeof sa);
    if (strlen(g_sock_path) >= sizeof sa.sun_path) return;
    int fd = socket(AF_UNIX, SOCK_STREAM, 0);
    if (fd < 0) return;
    unlink(g_sock_path);
    sa.sun_family = AF_UNIX;
    snprintf(sa.sun_path, sizeof sa.sun_path, "%s", g_sock_path);
    if (bind(fd, (struct sockaddr *)&sa, sizeof sa) != 0 || listen(fd, 16) != 0) {
        close(fd);
        unlink(g_sock_path);
        return;
    }
    chmod(g_sock_path, 0600);
    g_srv_fd = fd;
    g_srv_run = 1;
    if (pthread_create(&g_srv_th, NULL, srv_loop, NULL) == 0) {
        g_srv_started = true;
    } else {
        g_srv_run = 0;
        close(fd); g_srv_fd = -1;
        unlink(g_sock_path);
    }
}

void ds4_mac_skydive_host_stop(void) {
    if (!g_srv_started) return;
    g_srv_run = 0;
    if (g_srv_fd >= 0) { shutdown(g_srv_fd, SHUT_RDWR); close(g_srv_fd); g_srv_fd = -1; }
    pthread_join(g_srv_th, NULL);
    if (g_sock_path[0]) { unlink(g_sock_path); g_sock_path[0] = 0; }
    g_srv_started = false;
}
#endif
