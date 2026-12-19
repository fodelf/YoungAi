/* t_client.c — 离线测试套件: 参数解析、URL/同源安全规则、启动页脚本生成、回环探测与本地 ds4-train 生命周期。 */
#include "../../src/client/client_internal.h"
#include <arpa/inet.h>
#include <errno.h>
#include <netinet/in.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <unistd.h>

static int g_pass, g_fail;
#define CHECK(c, what) do { if (c) g_pass++; else { g_fail++; printf("  FAIL client: %s (%s:%d)\n", what, __FILE__, __LINE__); } } while (0)

typedef struct {
    int lfd;
    int status_code;
    const char *body;
    int root_status_code;
    const char *root_body;
    volatile int stop;
    pthread_t th;
} mock_srv;

static int open_ephemeral_srv(mock_srv *m, int code, const char *body) {
    memset(m, 0, sizeof *m);
    m->status_code = code;
    m->body = body;
    m->lfd = socket(AF_INET, SOCK_STREAM, 0);
    if (m->lfd < 0) return -1;
    int one = 1;
    setsockopt(m->lfd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
    struct sockaddr_in a;
    memset(&a, 0, sizeof a);
    a.sin_family = AF_INET;
    a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    a.sin_port = 0;
    if (bind(m->lfd, (struct sockaddr *)&a, sizeof a) != 0 || listen(m->lfd, 8) != 0) {
        close(m->lfd);
        return -1;
    }
    socklen_t al = sizeof a;
    if (getsockname(m->lfd, (struct sockaddr *)&a, &al) != 0) {
        close(m->lfd);
        return -1;
    }
    return ntohs(a.sin_port);
}

static void *mock_srv_loop(void *arg) {
    mock_srv *m = (mock_srv *)arg;
    while (!m->stop) {
        int cfd = accept(m->lfd, NULL, NULL);
        if (cfd < 0) {
            if (errno == EINTR) continue;
            break;
        }
        char req[1024];
        recv(cfd, req, sizeof req, 0);
        const bool is_root = m->root_status_code && strstr(req, "GET / ") != NULL;
        const int code = is_root ? m->root_status_code : m->status_code;
        const char *body = (is_root && m->root_body) ? m->root_body : m->body;
        char resp[2048];
        size_t bl = strlen(body);
        int n = snprintf(resp, sizeof resp,
            "HTTP/1.1 %d OK\r\nContent-Type: application/json\r\nContent-Length: %zu\r\nConnection: close\r\n\r\n%s",
            code, bl, body);
        if (n > 0) send(cfd, resp, (size_t)n, 0);
        close(cfd);
    }
    return NULL;
}

static void stop_mock_srv(mock_srv *m) {
    m->stop = 1;
    shutdown(m->lfd, SHUT_RDWR);
    close(m->lfd);
    pthread_join(m->th, NULL);
}

static void test_cli_parse(void) {
    ds4_client_opts o;
    char err[256];
    char *av0[] = { "young" };
    CHECK(ds4_client_parse_args(1, av0, &o, err, sizeof err), "defaults parse");
    CHECK(o.port == 8000 && !o.port_explicit && o.width == 0 && o.height == 0 &&
          !o.devtools && !o.no_spawn && !strcmp(o.title, "YoungAi"),
          "default option values");

    int fw = 0, fh = 0;
    ds4_client_fit_window_size(0, 0, 0, 0, &fw, &fh);
    CHECK(fw == DS4_CLIENT_DEFAULT_W && fh == DS4_CLIENT_DEFAULT_H, "fit window fallback without workarea");
    ds4_client_fit_window_size(1440, 875, 0, 0, &fw, &fh);
    CHECK(fw == 1360 && fh == 827, "fit window 1440x875 laptop");
    ds4_client_fit_window_size(1920, 1040, 0, 0, &fw, &fh);
    CHECK(fw == 1497 && fh == 873, "fit window 1920x1040 1080p");
    ds4_client_fit_window_size(2560, 1400, 0, 0, &fw, &fh);
    CHECK(fw == 1996 && fh == 1176, "fit window 2560x1400 2K");
    ds4_client_fit_window_size(3774, 2128, 0, 0, &fw, &fh);
    CHECK(fw == 2560 && fh == 1600, "fit window 3774x2128 Spark 4K");
    ds4_client_fit_window_size(3774, 2128, 1000, 700, &fw, &fh);
    CHECK(fw == 1000 && fh == 700, "fit window honors explicit size");

    char *av1[] = { "young", "--port", "9010", "--host", "127.0.0.1", "--root", "/tmp/r",
                    "--server-bin", "/tmp/s", "--width", "1440", "--height", "900", "--title", "MyStudio",
                    "--dev", "--no-spawn" };
    CHECK(ds4_client_parse_args((int)(sizeof av1 / sizeof av1[0]), av1, &o, err, sizeof err), "full args parse");
    CHECK(o.port == 9010 && o.port_explicit && o.width == 1440 && o.height == 900 && o.devtools && o.no_spawn,
          "full args values");
    CHECK(!strcmp(o.root, "/tmp/r") && !strcmp(o.server_bin, "/tmp/s") && !strcmp(o.title, "MyStudio"),
          "string options values");

    char *av_help[] = { "young", "-h" };
    CHECK(ds4_client_parse_args(2, av_help, &o, err, sizeof err) && o.show_help, "-h flag");

    char *av_desk[] = { "young", "--install-desktop" };
    CHECK(ds4_client_parse_args(2, av_desk, &o, err, sizeof err) && o.install_desktop, "--install-desktop flag");

    char *av_url[] = { "young", "--url", "https://spark.local:8443/studio" };
    CHECK(ds4_client_parse_args(3, av_url, &o, err, sizeof err) &&
          !strcmp(o.remote_url, "https://spark.local:8443/studio"), "--url flag");
    char *av_bad_url[] = { "young", "--url", "javascript:alert(1)" };
    CHECK(!ds4_client_parse_args(3, av_bad_url, &o, err, sizeof err), "reject bad --url scheme");
    char *av_ws_url[] = { "young", "--url", "http://bad host:8000" };
    CHECK(!ds4_client_parse_args(3, av_ws_url, &o, err, sizeof err), "reject whitespace in --url");

    char *av_bad_p1[] = { "young", "--port", "0" };
    CHECK(!ds4_client_parse_args(3, av_bad_p1, &o, err, sizeof err), "reject port 0");
    char *av_bad_p2[] = { "young", "--port", "65535" };
    CHECK(!ds4_client_parse_args(3, av_bad_p2, &o, err, sizeof err), "reject port 65535 (needs +1)");
    char *av_bad_p3[] = { "young", "--port", "abc" };
    CHECK(!ds4_client_parse_args(3, av_bad_p3, &o, err, sizeof err), "reject non-numeric port");
    char *av_unk[] = { "young", "--bogus" };
    CHECK(!ds4_client_parse_args(2, av_unk, &o, err, sizeof err), "reject unknown flag");
}

static void test_urls_and_splash(void) {
    const char *orig = "http://127.0.0.1:8000";
    CHECK(ds4_client_is_same_origin("http://127.0.0.1:8000/p/abc", orig), "same origin 127.0.0.1");
    CHECK(ds4_client_is_same_origin("http://localhost:8000/#chat", orig), "same origin localhost equivalence");
    CHECK(ds4_client_is_same_origin("/monitor", orig), "relative path is same origin");
    CHECK(!ds4_client_is_same_origin("http://127.0.0.1:8001/", orig), "different port is not same origin");
    CHECK(!ds4_client_is_same_origin("https://huggingface.co/foo", orig), "remote https is not same origin");
    CHECK(ds4_client_is_external_url("https://huggingface.co/foo", orig), "https remote is external");
    CHECK(ds4_client_is_external_url("mailto:a@b.com", orig), "mailto allowed as external");
    CHECK(!ds4_client_url_scheme_ok("javascript:alert(1)"), "reject javascript: scheme");
    CHECK(!ds4_client_url_scheme_ok("file:///etc/passwd"), "reject file: scheme");
    CHECK(!ds4_client_url_scheme_ok("http://evil.com/\nfoo"), "reject newline in url");

    const char *html = ds4_client_splash_html();
    CHECK(strstr(html, "color-scheme:light") != NULL && strstr(html, "--bg:#ffffff") != NULL &&
          strstr(html, "<title>YoungAi</title>") != NULL &&
          strstr(html, "__ds4Status") != NULL && strstr(html, "ds4Client.postMessage") != NULL,
          "splash html contents");

    ds4_buf init = {0};
    ds4_client_build_init_js(&init, "macos", "WKWebView", 8000);
    CHECK(init.ptr && strstr(init.ptr, "__DS4_CLIENT__") && strstr(init.ptr, "ds4Client"), "init js contents");
    ds4_buf_free(&init);

    ds4_buf st = {0};
    ds4_client_status_js(&st, "error", "标题\"引号", "明细\n换行", "line1\\path");
    CHECK(st.ptr && strstr(st.ptr, "\\\"引号") && strstr(st.ptr, "\\n换行") && strstr(st.ptr, "\\\\path"),
          "status js escapes special chars safely");
    ds4_buf_free(&st);
}

static void test_probe_and_tail(void) {
    mock_srv m1;
    int p1 = open_ephemeral_srv(&m1, 200, "{\"state\":\"login\",\"rev\":2,\"file\":\"/tmp/auth\"}");
    CHECK(p1 > 0, "ephemeral mock studio server 1");
    pthread_create(&m1.th, NULL, mock_srv_loop, &m1);
    CHECK(ds4_client_probe_studio(p1, 1000) == DS4_PROBE_STUDIO, "probe 200 studio");
    stop_mock_srv(&m1);
    CHECK(ds4_client_probe_studio(p1, 300) == DS4_PROBE_DOWN, "probe closed port is DOWN");

    mock_srv m_old;
    int p_old = open_ephemeral_srv(&m_old, 200, "{\"state\":\"login\",\"file\":\"/tmp/auth\"}");
    CHECK(p_old > 0, "ephemeral legacy studio server (no rev:2)");
    pthread_create(&m_old.th, NULL, mock_srv_loop, &m_old);
    CHECK(ds4_client_probe_studio(p_old, 1000) == DS4_PROBE_OTHER, "probe legacy studio without rev:2 is OTHER");
    stop_mock_srv(&m_old);

    mock_srv m2;
    int p2 = open_ephemeral_srv(&m2, 500, "{\"error\":\"auth_broken\"}");
    CHECK(p2 > 0, "ephemeral mock studio server 2 (auth_broken)");
    pthread_create(&m2.th, NULL, mock_srv_loop, &m2);
    CHECK(ds4_client_probe_studio(p2, 1000) == DS4_PROBE_STUDIO, "probe 500 auth_broken studio");
    stop_mock_srv(&m2);

    mock_srv m3;
    int p3 = open_ephemeral_srv(&m3, 200, "<html>nginx</html>");
    CHECK(p3 > 0, "ephemeral foreign server");
    pthread_create(&m3.th, NULL, mock_srv_loop, &m3);
    CHECK(ds4_client_probe_studio(p3, 1000) == DS4_PROBE_OTHER, "probe foreign http is OTHER");
    CHECK(!ds4_client_port_free(p3), "port_free returns false while bound");
    stop_mock_srv(&m3);
    CHECK(ds4_client_port_free(p3), "port_free returns true after unbind");

    mock_srv m4;
    int p4 = open_ephemeral_srv(&m4, 200, "{\"state\":\"login\",\"rev\":2,\"file\":\"/tmp/auth\"}");
    m4.root_status_code = 404;
    m4.root_body = "{\"error\":\"没有 web/studio.html(要在仓库根起)\"}";
    CHECK(p4 > 0, "ephemeral broken-root studio server");
    pthread_create(&m4.th, NULL, mock_srv_loop, &m4);
    CHECK(ds4_client_probe_studio(p4, 1000) == DS4_PROBE_OTHER, "probe studio returning 404 on / is OTHER");
    stop_mock_srv(&m4);

    mock_srv mm;
    int pm_srv = open_ephemeral_srv(&mm, 200, "{\"object\":\"list\",\"data\":[{\"id\":\"qwen4\",\"owned_by\":\"ds4.c\"}]}");
    CHECK(pm_srv > 0, "ephemeral mock ds4-server");
    pthread_create(&mm.th, NULL, mock_srv_loop, &mm);
    CHECK(ds4_client_probe_model_server(pm_srv, 1000), "probe_model_server recognizes ds4.c /v1/models");
    stop_mock_srv(&mm);
    CHECK(!ds4_client_probe_model_server(pm_srv, 300), "probe_model_server false after stop");

    mock_srv mf;
    int pf = open_ephemeral_srv(&mf, 200, "<html>nginx</html>");
    CHECK(pf > 0, "ephemeral foreign server for model check");
    pthread_create(&mf.th, NULL, mock_srv_loop, &mf);
    CHECK(!ds4_client_probe_model_server(pf, 1000), "probe_model_server rejects foreign server");
    stop_mock_srv(&mf);

    char tmp_path[256];
    snprintf(tmp_path, sizeof tmp_path, "/tmp/ds4_client_tail_%d.log", (int)getpid());
    FILE *f = fopen(tmp_path, "wb");
    CHECK(f != NULL, "create temp log for read_tail");
    if (f) {
        for (int i = 1; i <= 25; i++) fprintf(f, "log-line-%02d\n", i);
        fclose(f);
        char tail[512];
        ds4_client_read_tail(tmp_path, tail, sizeof tail, 3);
        CHECK(strstr(tail, "log-line-22") == NULL && strstr(tail, "log-line-23") != NULL &&
              strstr(tail, "log-line-25") != NULL, "read_tail keeps last N lines");
        unlink(tmp_path);
    }
}

static void test_backend_attach_and_spawn(void) {
    char tmp_dir[256], data_dir[256], root_dir[256], web_dir[256];
    snprintf(tmp_dir, sizeof tmp_dir, "/tmp/ds4_client_test_%d", (int)getpid());
    snprintf(data_dir, sizeof data_dir, "%s/data", tmp_dir);
    snprintf(root_dir, sizeof root_dir, "%s/root", tmp_dir);
    snprintf(web_dir, sizeof web_dir, "%s/web", root_dir);
    mkdir(tmp_dir, 0700);
    mkdir(data_dir, 0700);
    mkdir(root_dir, 0700);
    mkdir(web_dir, 0700);

    char studio_html[300];
    snprintf(studio_html, sizeof studio_html, "%s/studio.html", web_dir);
    FILE *hf = fopen(studio_html, "wb");
    if (hf) { fprintf(hf, "<html>YoungAi</html>"); fclose(hf); }

    /* 1. Attach mode */
    mock_srv m;
    int pm = open_ephemeral_srv(&m, 200, "{\"state\":\"ok\",\"rev\":2,\"file\":\"/tmp/auth\"}");
    pthread_create(&m.th, NULL, mock_srv_loop, &m);
    ds4_client_opts o;
    ds4_backend b;
    char err[256];
    volatile int cancel = 0;
    char *av[] = { "young", "--port", "0", "--root", root_dir };
    (void)av;
    memset(&o, 0, sizeof o);
    o.port = pm; o.port_explicit = true;
    snprintf(o.host, sizeof o.host, "127.0.0.1");
    snprintf(o.root, sizeof o.root, "%s", root_dir);
    CHECK(ds4_backend_ensure(&b, &o, data_dir, &cancel, NULL, NULL, err, sizeof err), "attach existing studio");
    CHECK(!b.owned && b.port == pm, "attach sets owned=false");
    ds4_backend_stop(&b);
    CHECK(ds4_client_probe_studio(pm, 500) == DS4_PROBE_STUDIO, "stop on unowned does not kill server");
    stop_mock_srv(&m);

    /* 2. Early crash mode */
    char crash_sh[300];
    snprintf(crash_sh, sizeof crash_sh, "%s/crash.sh", tmp_dir);
    FILE *cf = fopen(crash_sh, "wb");
    if (cf) {
        fprintf(cf, "#!/bin/sh\necho 'boom_on_stderr' >&2\nexit 3\n");
        fclose(cf);
        chmod(crash_sh, 0755);
    }
    o.port = pm; o.port_explicit = true;
    snprintf(o.server_bin, sizeof o.server_bin, "%s", crash_sh);
    CHECK(!ds4_backend_ensure(&b, &o, data_dir, &cancel, NULL, NULL, err, sizeof err), "early crash detected");
    CHECK(strstr(err, "code=3") != NULL, "early crash reports exit code");
    char tail[256];
    ds4_client_read_tail(b.log_path, tail, sizeof tail, 5);
    CHECK(strstr(tail, "boom_on_stderr") != NULL, "early crash captured stderr into log");

    /* 3. Spawn & clean stop mode (real child serving /api/auth/status via python3) */
    char srv_sh[300];
    snprintf(srv_sh, sizeof srv_sh, "%s/mock_train.sh", tmp_dir);
    FILE *sf = fopen(srv_sh, "wb");
    if (sf) {
        fprintf(sf,
            "#!/bin/sh\n"
            "PORT=8000\n"
            "while [ $# -gt 0 ]; do\n"
            "  if [ \"$1\" = \"--port\" ]; then PORT=\"$2\"; shift 2; else shift; fi\n"
            "done\n"
            "exec python3 -c '\n"
            "import http.server, sys\n"
            "class H(http.server.BaseHTTPRequestHandler):\n"
            "  def do_GET(self):\n"
            "    b = b\"{\\\"state\\\":\\\"setup\\\",\\\"rev\\\":2,\\\"file\\\":\\\"/tmp/a\\\"}\"\n"
            "    self.send_response(200); self.send_header(\"Content-Length\", str(len(b))); self.end_headers(); self.wfile.write(b)\n"
            "  def log_message(self, *a): pass\n"
            "http.server.HTTPServer((\"127.0.0.1\", int(sys.argv[1])), H).serve_forever()\n"
            "' \"$PORT\"\n");
        fclose(sf);
        chmod(srv_sh, 0755);
    }
    snprintf(o.server_bin, sizeof o.server_bin, "%s", srv_sh);
    o.port = pm; o.port_explicit = true;
    if (system("command -v python3 >/dev/null 2>&1") == 0) {
        CHECK(ds4_backend_ensure(&b, &o, data_dir, &cancel, NULL, NULL, err, sizeof err), "spawn local mock train");
        CHECK(b.owned && b.port == pm && ds4_client_probe_studio(pm, 500) == DS4_PROBE_STUDIO,
              "spawned backend is owned and serving");
        ds4_backend_stop(&b);
        CHECK(!b.owned && ds4_client_probe_studio(pm, 300) == DS4_PROBE_DOWN,
              "stop on owned terminates child cleanly");
    }

    unlink(srv_sh);
    unlink(crash_sh);
    unlink(b.log_path);
    unlink(studio_html);
    rmdir(web_dir);
    rmdir(root_dir);
    rmdir(data_dir);
    rmdir(tmp_dir);
}

static void test_desktop_entry(void) {
    char out[256];
    CHECK(ds4_client_parse_xdg_desktop("XDG_DESKTOP_DIR=\"$HOME/Desktop\"\n", "/home/fodelf", out, sizeof out) &&
          !strcmp(out, "/home/fodelf/Desktop"), "parse XDG_DESKTOP_DIR $HOME/Desktop");
    CHECK(ds4_client_parse_xdg_desktop("XDG_DESKTOP_DIR=\"$HOME/桌面\"\n", "/home/fodelf", out, sizeof out) &&
          !strcmp(out, "/home/fodelf/桌面"), "parse localized XDG_DESKTOP_DIR");
    CHECK(ds4_client_parse_xdg_desktop("# XDG_DESKTOP_DIR=\"$HOME/Ignored\"\nXDG_DESKTOP_DIR=\"$HOME/Work/\"\n",
          "/home/fodelf", out, sizeof out) && !strcmp(out, "/home/fodelf/Work"), "ignore comments and strip slash");
    CHECK(ds4_client_parse_xdg_desktop("XDG_DESKTOP_DIR=/data/Desktop\n", "/home/fodelf", out, sizeof out) &&
          !strcmp(out, "/data/Desktop"), "parse absolute desktop dir");
    CHECK(!ds4_client_parse_xdg_desktop("XDG_DESKTOP_DIR=\"$HOME/../etc\"\n", "/home/fodelf", out, sizeof out),
          "reject .. traversal in XDG_DESKTOP_DIR");
    CHECK(!ds4_client_parse_xdg_desktop("XDG_DOWNLOAD_DIR=\"$HOME/Downloads\"\n", "/home/fodelf", out, sizeof out),
          "missing XDG_DESKTOP_DIR returns false");

    char entry[2048];
    CHECK(ds4_client_format_desktop_entry("/opt/youngai/young", "/opt/youngai", "/opt/youngai/web/icon-512.png",
          entry, sizeof entry), "format normal desktop entry");
    CHECK(strstr(entry, "Exec=/opt/youngai/young\n") != NULL &&
          strstr(entry, "Path=/opt/youngai\n") != NULL &&
          strstr(entry, "Icon=/opt/youngai/web/icon-512.png\n") != NULL &&
          strstr(entry, "StartupWMClass=youngai\n") != NULL, "desktop entry contains expected fields");

    CHECK(ds4_client_format_desktop_entry("/opt/my app/young", "/opt/my app", "", entry, sizeof entry),
          "format desktop entry with spaces and empty icon");
    CHECK(strstr(entry, "Exec=\"/opt/my app/young\"\n") != NULL &&
          strstr(entry, "\nIcon=") == NULL, "spaces quoted in Exec and empty Icon omitted");

    CHECK(!ds4_client_format_desktop_entry("/opt/bad\nline/young", "/opt/r", NULL, entry, sizeof entry),
          "reject newline injection in exe");
    CHECK(!ds4_client_format_desktop_entry("/opt/ok", "/opt/r", "/opt/bad\ricon.png", entry, sizeof entry),
          "reject CR injection in icon");
}

static pthread_mutex_t g_act_mu = PTHREAD_MUTEX_INITIALIZER;
static int g_act_hits = 0;

static void on_test_activate(void *ud) {
    (void)ud;
    pthread_mutex_lock(&g_act_mu);
    g_act_hits++;
    pthread_mutex_unlock(&g_act_mu);
}

static int read_test_hits(void) {
    pthread_mutex_lock(&g_act_mu);
    int v = g_act_hits;
    pthread_mutex_unlock(&g_act_mu);
    return v;
}

static void test_single_instance(void) {
    char dir[256], lockp[300], sockp[300], err[256];
    snprintf(dir, sizeof dir, "/tmp/ds4_inst_%d", (int)getpid());
    snprintf(lockp, sizeof lockp, "%s/client.lock", dir);
    snprintf(sockp, sizeof sockp, "%s/client.sock", dir);
    unlink(sockp); unlink(lockp);
    mkdir(dir, 0700);

    pthread_mutex_lock(&g_act_mu);
    g_act_hits = 0;
    pthread_mutex_unlock(&g_act_mu);

    ds4_instance *i1 = NULL;
    CHECK(ds4_instance_acquire(dir, &i1, err, sizeof err) && i1 != NULL, "primary acquires single-instance lock");
    ds4_instance_listen(i1, on_test_activate, NULL);

    ds4_instance *i2 = (ds4_instance *)0x1, *i3 = (ds4_instance *)0x1;
    CHECK(ds4_instance_acquire(dir, &i2, err, sizeof err) && i2 == NULL, "second launch detects running primary");
    CHECK(ds4_instance_acquire(dir, &i3, err, sizeof err) && i3 == NULL, "third launch detects running primary");

    int got = 0;
    for (int k = 0; k < 50; k++) {
        got = read_test_hits();
        if (got == 2) break;
        ds4_os_sleep_ms(20);
    }
    CHECK(got == 2, "duplicate launches trigger primary activation twice");

    ds4_instance_release(i1);

    ds4_instance *i_re = NULL;
    CHECK(ds4_instance_acquire(dir, &i_re, err, sizeof err) && i_re != NULL, "re-acquire succeeds after release");
    ds4_instance_release(i_re);

    FILE *sf = fopen(sockp, "wb");
    if (sf) { fprintf(sf, "stale"); fclose(sf); }
    ds4_instance *i_stale = NULL;
    CHECK(ds4_instance_acquire(dir, &i_stale, err, sizeof err) && i_stale != NULL, "recovers from stale socket");
    ds4_instance_release(i_stale);

    unlink(sockp); unlink(lockp); rmdir(dir);
}

static void test_remote_url_and_ro_runtime(void) {
    char orig[256] = "";
    int port = 0;
    CHECK(ds4_client_origin_from_url("HTTP://192.168.1.20:8000/chat", orig, sizeof orig, &port) &&
          !strcmp(orig, "http://192.168.1.20:8000") && port == 8000, "origin parses host:port");
    CHECK(ds4_client_origin_from_url("https://Studio.Example.COM/", orig, sizeof orig, &port) &&
          !strcmp(orig, "https://studio.example.com") && port == 443, "origin omits default 443");
    CHECK(ds4_client_origin_from_url("http://[::1]:9000/p", orig, sizeof orig, &port) &&
          !strcmp(orig, "http://[::1]:9000") && port == 9000, "origin supports IPv6");
    CHECK(!ds4_client_origin_from_url("ftp://1.2.3.4", orig, sizeof orig, &port), "origin rejects ftp");

    char tmp[256], data[300], app[300], web[320], sk[320], gt[320], gts[340], srv[320], rt[300], err[256];
    snprintf(tmp, sizeof tmp, "/tmp/ds4_ro_rt_%d", (int)getpid());
    snprintf(data, sizeof data, "%s/data", tmp);
    snprintf(app, sizeof app, "%s/app", tmp);
    snprintf(web, sizeof web, "%s/web", app);
    snprintf(sk, sizeof sk, "%s/skills", app);
    snprintf(gt, sizeof gt, "%s/gguf-tools", app);
    snprintf(gts, sizeof gts, "%s/scripts", gt);
    snprintf(srv, sizeof srv, "%s/ds4-server", app);
    mkdir(tmp, 0700); mkdir(data, 0700); mkdir(app, 0700);
    mkdir(web, 0700); mkdir(sk, 0700); mkdir(gt, 0700); mkdir(gts, 0700);
    FILE *f = fopen(srv, "wb"); if (f) { fputs("#!/bin/sh\n", f); fclose(f); chmod(srv, 0755); }
    char sh[340]; snprintf(sh, sizeof sh, "%s/studio.html", web);
    f = fopen(sh, "wb"); if (f) { fputs("<html></html>", f); fclose(f); }

    CHECK(ds4_client_save_remote_url(data, "http://10.0.0.5:8000"), "save remote_url.txt");
    char loaded[256] = "";
    CHECK(ds4_client_load_remote_url(data, loaded, sizeof loaded) &&
          !strcmp(loaded, "http://10.0.0.5:8000"), "load remote_url.txt");
    ds4_client_opts ro; memset(&ro, 0, sizeof ro); ro.port = 59991;
    snprintf(ro.host, sizeof ro.host, "127.0.0.1");
    snprintf(ro.root, sizeof ro.root, "%s/missing_root", tmp);
    ds4_backend rb; volatile int cancel = 0;
    CHECK(ds4_backend_ensure(&rb, &ro, data, &cancel, NULL, NULL, err, sizeof err) &&
          !rb.owned && rb.port == 8000 && !strcmp(rb.url, "http://10.0.0.5:8000"),
          "backend_ensure falls back to saved remote_url when local backend absent");
    CHECK(ds4_client_save_remote_url(data, "") && !ds4_client_load_remote_url(data, loaded, sizeof loaded),
          "empty remote_url clears saved file");

    chmod(app, 0500);
    CHECK(ds4_os_prepare_runtime_root(app, data, rt, sizeof rt, err, sizeof err),
          "prepare_runtime_root succeeds for read-only app dir");
    char exp_rt[300], chk[340];
    snprintf(exp_rt, sizeof exp_rt, "%s/runtime", data);
    CHECK(!strcmp(rt, exp_rt), "read-only app dir maps to data_dir/runtime");
    snprintf(chk, sizeof chk, "%s/gguf", rt);
    struct stat st; CHECK(stat(chk, &st) == 0 && S_ISDIR(st.st_mode) && access(chk, W_OK) == 0,
                          "runtime/gguf is writable directory");
    snprintf(chk, sizeof chk, "%s/web/studio.html", rt);
    CHECK(access(chk, R_OK) == 0, "runtime/web symlinks cleanly");
    snprintf(chk, sizeof chk, "%s/gguf-tools/scripts", rt);
    CHECK(stat(chk, &st) == 0 && S_ISDIR(st.st_mode), "runtime/gguf-tools/scripts symlinks cleanly");
    snprintf(chk, sizeof chk, "%s/ds4-server", rt);
    CHECK(access(chk, X_OK) == 0, "runtime/ds4-server symlinks cleanly");

    /* Simulate stale copied regular file + real metal directory left by an old build. */
    char app_metal[320]; snprintf(app_metal, sizeof app_metal, "%s/metal", app);
    chmod(app, 0700); mkdir(app_metal, 0700); chmod(app, 0500);
    unlink(chk);
    f = fopen(chk, "wb"); if (f) { fputs("#!/bin/sh\nexit 99\n", f); fclose(f); chmod(chk, 0755); }
    char rt_metal[340]; snprintf(rt_metal, sizeof rt_metal, "%s/metal", rt);
    mkdir(rt_metal, 0700);
    char stale_sh[380]; snprintf(stale_sh, sizeof stale_sh, "%s/old.metal", rt_metal);
    f = fopen(stale_sh, "wb"); if (f) { fputs("// old", f); fclose(f); }
    CHECK(ds4_os_prepare_runtime_root(app, data, rt, sizeof rt, err, sizeof err),
          "prepare_runtime_root refreshes stale real files/dirs");
    struct stat lst;
    CHECK(lstat(chk, &lst) == 0 && S_ISLNK(lst.st_mode), "stale real ds4-server replaced with symlink");
    CHECK(lstat(rt_metal, &lst) == 0 && S_ISLNK(lst.st_mode), "stale real metal dir replaced with symlink");
    snprintf(chk, sizeof chk, "%s/.engine_ver", rt);
    CHECK(access(chk, R_OK) == 0, "runtime/.engine_ver stamp written");

    chmod(app, 0700);
    char rm_cmd[320]; snprintf(rm_cmd, sizeof rm_cmd, "rm -rf %s", tmp);
    (void)system(rm_cmd);
}

extern void run_client_update_tests(int *pass, int *fail);

int main(void) {
    test_cli_parse();
    test_urls_and_splash();
    test_probe_and_tail();
    test_backend_attach_and_spawn();
    test_desktop_entry();
    test_single_instance();
    test_remote_url_and_ro_runtime();
    run_client_update_tests(&g_pass, &g_fail);
    printf("ds4_client_test: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail ? 1 : 0;
}
