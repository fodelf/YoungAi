/* client_splash.c — 命令行解析、URL 同源/外链安全判定、C↔JS 桥接初始化脚本与暗色加载/错误页。 */
#include "client_internal.h"
#include "client_update.h"
#include <ctype.h>
#include <stdlib.h>
#include <string.h>

int ds4_client_strncasecmp(const char *a, const char *b, size_t n) {
    for (size_t i = 0; i < n; i++) {
        unsigned char ca = (unsigned char)a[i], cb = (unsigned char)b[i];
        int d = tolower(ca) - tolower(cb);
        if (d != 0 || ca == 0) return d;
    }
    return 0;
}

static bool parse_int_range(const char *s, int lo, int hi, int *out) {
    if (!s || !*s) return false;
    char *end = NULL;
    long v = strtol(s, &end, 10);
    if (!end || *end != '\0' || v < lo || v > hi) return false;
    *out = (int)v;
    return true;
}

void ds4_client_usage(FILE *f) {
    fprintf(f,
        "用法: young [选项]\n"
        "  --port <1..65534>     工作台端口(默认 8000; 占用 port 与 port+1)\n"
        "  --host <ip>           托管 ds4-train 监听地址(默认 127.0.0.1)\n"
        "  --root <dir>          仓库根目录(含 web/studio.html)\n"
        "  --server-bin <path>   指定 ds4-train 可执行文件路径\n"
        "  --url <url>           直连远程 YoungAi 工作台 (http:// 或 https://)\n"
        "  --width <px>          窗口宽度(默认按屏幕自适应)\n"
        "  --height <px>         窗口高度(默认按屏幕自适应)\n"
        "  --title <text>        窗口标题(默认 YoungAi)\n"
        "  --dev                 启用 WebView 开发者工具\n"
        "  --no-spawn            仅附着已运行的本地 ds4-train，不自动拉起\n"
        "  --update-repo <o/r>   指定 GitHub Release 更新仓库(默认 " DS4_UPDATE_DEFAULT_REPO ")\n"
        "  --update-url <url>    覆盖更新检查 API 地址\n"
        "  --prerelease          包含预发布版本 (rc/beta)\n"
        "  --no-update-check     启动工作台时不自动检查更新\n"
        "  --check-update        仅检查是否有可用更新并退出\n"
        "  --upgrade             在命令行下载校验并就地升级后退出\n"
        "  --install-desktop     在 Linux 桌面与应用菜单安装快捷方式后退出\n"
        "  -v, --version         显示版本与目标平台信息\n"
        "  -h, --help            显示帮助\n");
}

void ds4_client_fit_window_size(int wa_w, int wa_h, int req_w, int req_h, int *out_w, int *out_h) {
    int w = req_w, h = req_h;
    if (w <= 0) {
        if (wa_w > 0) {
            w = (int)(((long long)wa_w * 78) / 100);
            if (w < 1360) w = 1360;
            if (w > 2560) w = 2560;
            if (wa_w > 400 && w > wa_w - 40) w = wa_w - 40;
        } else {
            w = DS4_CLIENT_DEFAULT_W;
        }
    }
    if (h <= 0) {
        if (wa_h > 0) {
            h = (int)(((long long)wa_h * 84) / 100);
            if (h < 860) h = 860;
            if (h > 1600) h = 1600;
            if (wa_h > 320 && h > wa_h - 48) h = wa_h - 48;
        } else {
            h = DS4_CLIENT_DEFAULT_H;
        }
    }
    if (out_w) *out_w = w;
    if (out_h) *out_h = h;
}

bool ds4_client_parse_args(int argc, char **argv, ds4_client_opts *o, char *err, size_t err_len) {
    memset(o, 0, sizeof *o);
    o->port = DS4_CLIENT_DEFAULT_PORT;
    o->width = 0;
    o->height = 0;
    snprintf(o->host, sizeof o->host, "127.0.0.1");
    snprintf(o->title, sizeof o->title, "YoungAi");
    snprintf(o->update_repo, sizeof o->update_repo, "%s", DS4_UPDATE_DEFAULT_REPO);
    if (err && err_len) err[0] = '\0';

    for (int i = 1; i < argc; i++) {
        const char *a = argv[i];
        if (!strcmp(a, "-h") || !strcmp(a, "--help")) {
            o->show_help = true;
            return true;
        } else if (!strcmp(a, "-v") || !strcmp(a, "--version")) {
            o->show_version = true;
            return true;
        } else if (!strcmp(a, "--dev")) {
            o->devtools = true;
        } else if (!strcmp(a, "--no-spawn")) {
            o->no_spawn = true;
        } else if (!strcmp(a, "--check-update")) {
            o->check_update = true;
        } else if (!strcmp(a, "--upgrade")) {
            o->do_upgrade = true;
        } else if (!strcmp(a, "--prerelease")) {
            o->prerelease = true;
        } else if (!strcmp(a, "--no-update-check")) {
            o->no_update_check = true;
        } else if (!strcmp(a, "--install-desktop")) {
            o->install_desktop = true;
        } else if (!strcmp(a, "--port")) {
            if (i + 1 >= argc || !parse_int_range(argv[++i], 1, 65534, &o->port)) {
                snprintf(err, err_len, "--port 需要 1..65534 之间的整数");
                return false;
            }
            o->port_explicit = true;
        } else if (!strcmp(a, "--width")) {
            if (i + 1 >= argc || !parse_int_range(argv[++i], 320, 7680, &o->width)) {
                snprintf(err, err_len, "--width 需要 320..7680 之间的整数");
                return false;
            }
        } else if (!strcmp(a, "--height")) {
            if (i + 1 >= argc || !parse_int_range(argv[++i], 240, 4320, &o->height)) {
                snprintf(err, err_len, "--height 需要 240..4320 之间的整数");
                return false;
            }
        } else if (!strcmp(a, "--host")) {
            if (i + 1 >= argc || !argv[i + 1][0]) {
                snprintf(err, err_len, "--host 需要监听地址");
                return false;
            }
            snprintf(o->host, sizeof o->host, "%s", argv[++i]);
        } else if (!strcmp(a, "--root")) {
            if (i + 1 >= argc || !argv[i + 1][0]) {
                snprintf(err, err_len, "--root 需要目录路径");
                return false;
            }
            snprintf(o->root, sizeof o->root, "%s", argv[++i]);
        } else if (!strcmp(a, "--server-bin")) {
            if (i + 1 >= argc || !argv[i + 1][0]) {
                snprintf(err, err_len, "--server-bin 需要可执行文件路径");
                return false;
            }
            snprintf(o->server_bin, sizeof o->server_bin, "%s", argv[++i]);
        } else if (!strcmp(a, "--url")) {
            if (i + 1 >= argc || !ds4_client_origin_from_url(argv[++i], NULL, 0, NULL)) {
                snprintf(err, err_len, "--url 需要合法的 http:// 或 https:// 地址");
                return false;
            }
            snprintf(o->remote_url, sizeof o->remote_url, "%s", argv[i]);
        } else if (!strcmp(a, "--title")) {
            if (i + 1 >= argc || !argv[i + 1][0]) {
                snprintf(err, err_len, "--title 需要非空标题");
                return false;
            }
            snprintf(o->title, sizeof o->title, "%s", argv[++i]);
        } else if (!strcmp(a, "--update-repo")) {
            if (i + 1 >= argc || !ds4_update_repo_ok(argv[++i])) {
                snprintf(err, err_len, "--update-repo 需要合法的 owner/repo");
                return false;
            }
            snprintf(o->update_repo, sizeof o->update_repo, "%s", argv[i]);
        } else if (!strcmp(a, "--update-url")) {
            if (i + 1 >= argc || !ds4_update_url_allowed(argv[++i], true)) {
                snprintf(err, err_len, "--update-url 需要合法的 https:// 或本地回环 URL");
                return false;
            }
            snprintf(o->update_url, sizeof o->update_url, "%s", argv[i]);
        } else {
            snprintf(err, err_len, "未知参数: %s", a);
            return false;
        }
    }
    return true;
}

bool ds4_client_url_scheme_ok(const char *url) {
    if (!url || !*url) return false;
    for (const unsigned char *p = (const unsigned char *)url; *p; p++) {
        if (*p < 0x20 || *p == 0x7f || isspace(*p)) return false;
    }
    return ds4_client_strncasecmp(url, "http://", 7) == 0 ||
           ds4_client_strncasecmp(url, "https://", 8) == 0 ||
           ds4_client_strncasecmp(url, "mailto:", 7) == 0;
}

typedef struct {
    char scheme[16];
    char host[128];
    int port;
} parsed_origin;

static bool parse_origin(const char *url, parsed_origin *out) {
    memset(out, 0, sizeof *out);
    if (!url) return false;
    const char *sep = strstr(url, "://");
    if (!sep || sep == url || (size_t)(sep - url) >= sizeof out->scheme) return false;
    for (size_t i = 0; i < (size_t)(sep - url); i++) {
        out->scheme[i] = (char)tolower((unsigned char)url[i]);
    }
    if (strcmp(out->scheme, "http") != 0 && strcmp(out->scheme, "https") != 0) return false;
    const char *hp = sep + 3;
    const char *end = hp;
    while (*end && *end != '/' && *end != '?' && *end != '#') end++;
    const char *colon = NULL;
    if (*hp == '[') {
        const char *rb = memchr(hp, ']', (size_t)(end - hp));
        if (!rb) return false;
        if (rb + 1 < end && rb[1] == ':') colon = rb + 1;
    } else {
        colon = memchr(hp, ':', (size_t)(end - hp));
    }
    size_t hlen = colon ? (size_t)(colon - hp) : (size_t)(end - hp);
    if (hlen == 0 || hlen >= sizeof out->host) return false;
    for (size_t i = 0; i < hlen; i++) out->host[i] = (char)tolower((unsigned char)hp[i]);
    if (colon) {
        int p = 0;
        for (const char *q = colon + 1; q < end; q++) {
            if (!isdigit((unsigned char)*q)) return false;
            p = p * 10 + (*q - '0');
            if (p > 65535) return false;
        }
        if (p <= 0) return false;
        out->port = p;
    } else {
        out->port = strcmp(out->scheme, "https") == 0 ? 443 : 80;
    }
    return true;
}

static bool host_equiv(const char *a, const char *b) {
    if (strcmp(a, b) == 0) return true;
    bool a_lo = strcmp(a, "127.0.0.1") == 0 || strcmp(a, "localhost") == 0;
    bool b_lo = strcmp(b, "127.0.0.1") == 0 || strcmp(b, "localhost") == 0;
    return a_lo && b_lo;
}

bool ds4_client_is_same_origin(const char *url, const char *allowed_origin) {
    if (!url || !*url) return false;
    if (url[0] == '/' && url[1] != '/') return true;
    parsed_origin u, a;
    if (!parse_origin(url, &u) || !parse_origin(allowed_origin, &a)) return false;
    return strcmp(u.scheme, a.scheme) == 0 && u.port == a.port && host_equiv(u.host, a.host);
}

bool ds4_client_is_external_url(const char *url, const char *allowed_origin) {
    return ds4_client_url_scheme_ok(url) && !ds4_client_is_same_origin(url, allowed_origin);
}

void ds4_client_build_init_js(ds4_buf *out, const char *platform, const char *engine, int port) {
    ds4_buf_puts(out, "window.__YOUNG_CLIENT__={platform:");
    ds4_json_escape(out, platform ? platform : "");
    ds4_buf_puts(out, ",engine:");
    ds4_json_escape(out, engine ? engine : "");
    ds4_buf_puts(out, ",version:");
    ds4_json_escape(out, ds4_client_version());
    ds4_buf_printf(out, ",port:%d};window.__DS4_CLIENT__=window.__YOUNG_CLIENT__;", port);
    ds4_buf_puts(out,
        "window.youngClient=window.youngClient||{postMessage:function(m){"
        "var s=typeof m==='string'?m:JSON.stringify(m);"
        "if(window.webkit&&window.webkit.messageHandlers&&window.webkit.messageHandlers.youngClient){"
        "window.webkit.messageHandlers.youngClient.postMessage(s);}"
        "else if(window.webkit&&window.webkit.messageHandlers&&window.webkit.messageHandlers.ds4Client){"
        "window.webkit.messageHandlers.ds4Client.postMessage(s);}"
        "else if(window.chrome&&window.chrome.webview&&window.chrome.webview.postMessage){"
        "window.chrome.webview.postMessage(s);}"
        "},checkUpdate:function(){this.postMessage({type:'update_check'});},"
        "installUpdate:function(){this.postMessage({type:'update_install'});}};window.ds4Client=window.youngClient;");
}

const char *ds4_client_splash_html(void) {
    return
        "<!doctype html><html lang=\"zh-CN\"><head><meta charset=\"utf-8\">"
        "<title>YoungAi</title>"
        "<style>"
        ":root{color-scheme:light;--bg:#ffffff;--panel:#ffffff;--border:rgba(15,23,42,.12);"
        "--text:#0f172a;--dim:#526077;--accent:#2563eb;--err:#dc2626;}"
        "*{box-sizing:border-box}html,body{height:100%;margin:0}"
        "body{background:var(--bg);color:var(--text);display:flex;align-items:center;"
        "justify-content:center;font:14.5px/1.6 system-ui,-apple-system,\"PingFang SC\","
        "\"Microsoft YaHei\",sans-serif;padding:24px}"
        ".card{width:min(540px,100%);background:var(--panel);border:1px solid var(--border);"
        "border-radius:16px;padding:28px 26px;box-shadow:0 12px 36px rgba(15,23,42,.10)}"
        ".head{display:flex;align-items:center;gap:14px}"
        ".spin{width:34px;height:34px;border-radius:50%;flex:none;"
        "border:3px solid rgba(37,99,235,.18);border-top-color:var(--accent);"
        "animation:sp .85s linear infinite}"
        ".card.err .spin{border-color:rgba(220,38,38,.22);border-top-color:var(--err);animation:none}"
        "@keyframes sp{to{transform:rotate(360deg)}}"
        "h1{margin:0;font-size:17px;font-weight:650}"
        "#detail{margin:10px 0 0;color:var(--dim);font-size:13.5px;word-break:break-word}"
        "pre{display:none;margin:16px 0 0;padding:12px;background:#f6f8fa;border:1px solid var(--border);"
        "border-radius:10px;color:#334155;font:12px/1.5 ui-monospace,SFMono-Regular,Consolas,monospace;"
        "max-height:220px;overflow:auto;white-space:pre-wrap;word-break:break-all}"
        ".card.err pre.haslog{display:block}"
        ".conn{display:none;gap:8px;margin-top:16px;align-items:center}"
        ".card.err .conn{display:flex}"
        ".conn input{flex:1;min-width:0;padding:8px 11px;border-radius:9px;border:1px solid var(--border);"
        "font:13.5px/1.4 system-ui,-apple-system,sans-serif;color:var(--text);background:#fff;outline:none}"
        ".conn input:focus{border-color:var(--accent)}"
        ".acts{display:none;gap:10px;margin-top:14px;justify-content:flex-end}"
        ".card.err .acts{display:flex}"
        "button{border:1px solid var(--border);background:#f1f5f9;color:var(--text);"
        "padding:8px 16px;border-radius:9px;font-size:13.5px;cursor:pointer;white-space:nowrap}"
        "button.pri{background:linear-gradient(135deg,#2563eb,#4f46e5);color:#fff;border-color:transparent;font-weight:600}"
        "</style></head><body>"
        "<div class=\"card\" id=\"card\">"
        "<div class=\"head\"><div class=\"spin\"></div>"
        "<div><h1 id=\"title\">正在连接 YoungAi 工作台…</h1>"
        "<div id=\"detail\">正在启动本地工作台…</div></div></div>"
        "<pre id=\"log\"></pre>"
        "<div class=\"conn\">"
        "<input id=\"rem-url\" type=\"url\" placeholder=\"连接远程工作台，例如 http://192.168.1.10:8000\" />"
        "<button id=\"btn-conn\">连接 / Connect</button></div>"
        "<div class=\"acts\">"
        "<button id=\"btn-quit\">退出 / Quit</button>"
        "<button class=\"pri\" id=\"btn-retry\">重试 / Retry</button>"
        "</div></div>"
        "<script>"
        "window.__ds4Status=function(phase,title,detail,log){"
        "var c=document.getElementById('card');"
        "c.className=phase==='error'?'card err':'card';"
        "document.getElementById('title').textContent=title||'';"
        "document.getElementById('detail').textContent=detail||'';"
        "var l=document.getElementById('log');l.textContent=log||'';"
        "l.className=log?'haslog':'';"
        "};"
        "function post(o){var c=window.youngClient||window.ds4Client;if(c)c.postMessage(JSON.stringify(o));}"
        "function doConn(){var u=(document.getElementById('rem-url').value||'').trim();"
        "post({type:'connect_url',url:u});}"
        "document.getElementById('btn-conn').onclick=doConn;"
        "document.getElementById('rem-url').onkeydown=function(e){if(e.key==='Enter')doConn();};"
        "document.getElementById('btn-retry').onclick=function(){post({type:'retry'});};"
        "document.getElementById('btn-quit').onclick=function(){post({type:'quit'});};"
        "</script></body></html>";
}

void ds4_client_status_js(ds4_buf *out, const char *phase, const char *title,
                          const char *detail, const char *log_tail) {
    ds4_buf_puts(out, "if(window.__ds4Status)window.__ds4Status(");
    ds4_json_escape(out, phase ? phase : "");
    ds4_buf_putc(out, ',');
    ds4_json_escape(out, title ? title : "");
    ds4_buf_putc(out, ',');
    ds4_json_escape(out, detail ? detail : "");
    ds4_buf_putc(out, ',');
    ds4_json_escape(out, log_tail ? log_tail : "");
    ds4_buf_puts(out, ");");
}

void ds4_update_banner_js(ds4_buf *out, const char *state, const char *ver,
                          const char *detail, const char *html_url) {
    ds4_buf_puts(out, "(function(st,ver,det,url){function show(){if(!document.body)return;");
    ds4_buf_puts(out, "var el=document.getElementById('ds4-upd-toast');if(!el){el=document.createElement('div');");
    ds4_buf_puts(out, "el.id='ds4-upd-toast';el.style.cssText='position:fixed;right:18px;bottom:18px;z-index:2147483647;"
                      "max-width:360px;background:var(--panel,#ffffff);border:1px solid var(--border-strong,rgba(15,23,42,.16));"
                      "color:var(--text,#0f172a);border-radius:12px;padding:14px 16px;"
                      "box-shadow:var(--shadow-lg,0 14px 36px rgba(15,23,42,.14));font:13.5px/1.5 system-ui,sans-serif';");
    ds4_buf_puts(out, "document.body.appendChild(el);}var t=st==='available'?'发现新版本 '+ver:(st==='progress'?'正在升级到 '+ver:"
                      "(st==='error'?'升级失败':'已是最新版本'));");
    ds4_buf_puts(out, "el.innerHTML='';var h=document.createElement('div');h.style.cssText='font-weight:650;margin-bottom:4px';h.textContent=t;");
    ds4_buf_puts(out, "var d=document.createElement('div');d.style.cssText='color:var(--dim,#526077);font-size:12.5px;word-break:break-word';d.textContent=det||'';");
    ds4_buf_puts(out, "el.appendChild(h);el.appendChild(d);if(st==='available'||st==='error'){");
    ds4_buf_puts(out, "var row=document.createElement('div');row.style.cssText='display:flex;gap:8px;margin-top:10px;justify-content:flex-end';");
    ds4_buf_puts(out, "var b1=document.createElement('button');b1.textContent=st==='available'?'立即升级':'重试';"
                      "b1.style.cssText='background:var(--accent,#2563eb);color:#fff;border:0;border-radius:8px;padding:6px 12px;cursor:pointer;font-size:12.5px';"
                      "b1.onclick=function(){var c=window.youngClient||window.ds4Client;if(c)c.postMessage({type:'update_install'});};row.appendChild(b1);");
    ds4_buf_puts(out, "if(url&&st==='available'){var b2=document.createElement('button');b2.textContent='更新日志';"
                      "b2.style.cssText='background:var(--panel-2,#f1f5f9);color:var(--text,#0f172a);border:1px solid var(--border-strong,rgba(15,23,42,.16));"
                      "border-radius:8px;padding:6px 10px;cursor:pointer;font-size:12.5px';"
                      "b2.onclick=function(){var c=window.youngClient||window.ds4Client;if(c)c.postMessage({type:'open_external',url:url});};row.appendChild(b2);}");
    ds4_buf_puts(out, "var bx=document.createElement('button');bx.textContent='×';bx.style.cssText='background:transparent;color:var(--dim,#526077);"
                      "border:1px solid var(--border-strong,rgba(15,23,42,.16));border-radius:8px;padding:6px 10px;cursor:pointer';"
                      "bx.onclick=function(){el.remove();};row.appendChild(bx);el.appendChild(row);}");
    ds4_buf_puts(out, "if(st==='uptodate'){setTimeout(function(){var x=document.getElementById('ds4-upd-toast');if(x)x.remove();},3000);}}");
    ds4_buf_puts(out, "if(document.body)show();else document.addEventListener('DOMContentLoaded',show,{once:true});})(");
    ds4_json_escape(out, state ? state : "");
    ds4_buf_putc(out, ',');
    ds4_json_escape(out, ver ? ver : "");
    ds4_buf_putc(out, ',');
    ds4_json_escape(out, detail ? detail : "");
    ds4_buf_putc(out, ',');
    ds4_json_escape(out, html_url ? html_url : "");
    ds4_buf_puts(out, ");");
}
