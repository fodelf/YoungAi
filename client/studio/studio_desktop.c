/* studio_desktop.c — Skydive 桌面操控的 REST 接口(/api/desktop/…):
 * 挂在主进程端口、走统一登录闸(studio_auth.c); 为工作台前端提供状态查询、开关、权限引导、
 * 实时预览抓图、控件树、浮层标注、急停与本地语音播报(TTS WAV)。 */
#include "studio_internal.h"
#include "../assistant/asst_desktop.h"
#include <errno.h>
#include <pthread.h>
#include <sys/socket.h>
#include <unistd.h>

bool tr_desktop_path(const char *path) { return path && !strncmp(path, "/api/desktop/", 13); }

static int jerr(ds4_buf *out, int code, const char *msg) {
    ds4_buf_puts(out, "{\"error\":");
    ds4_json_escape(out, msg ? msg : "error");
    ds4_buf_putc(out, '}');
    return code;
}

static void status_json(ds4_buf *out) {
    asst_desk_st st;
    asst_desktop_status(&st);
    ds4_buf_printf(out,
        "{\"supported\":%s,\"platform\":\"%s\",\"enabled\":%s,\"screen_perm\":%s,\"ax_perm\":%s,"
        "\"ready\":%s,\"hud_running\":%s,\"tts_available\":%s,\"running\":%s,"
        "\"width\":%d,\"height\":%d,\"scale\":%.2f,\"front_app\":",
        st.supported ? "true" : "false", st.platform, st.enabled ? "true" : "false",
        st.screen_perm ? "true" : "false", st.ax_perm ? "true" : "false",
        st.ready ? "true" : "false", st.hud_running ? "true" : "false",
        st.tts_available ? "true" : "false", st.running ? "true" : "false",
        st.width, st.height, st.scale > 0 ? st.scale : 1.0);
    ds4_json_escape(out, st.front_app);
    ds4_buf_puts(out, ",\"front_title\":"); ds4_json_escape(out, st.front_title);
    ds4_buf_puts(out, ",\"abort_reason\":"); ds4_json_escape(out, st.abort_reason);
    ds4_buf_puts(out, ",\"err\":"); ds4_json_escape(out, st.err);
    ds4_buf_putc(out, '}');
}

typedef struct { int fd; char *txt; } tts_job;
static bool tts_send_all(int fd, const char *p, size_t n) {
    while (n) {
        ssize_t w = send(fd, p, n, MSG_NOSIGNAL);
        if (w < 0) { if (errno == EINTR) continue; return false; }
        p += (size_t)w; n -= (size_t)w;
    }
    return true;
}
static void *tts_worker(void *arg) {
    tts_job *j = arg;
    ds4_buf wav = {0}, body = {0}, hdr = {0};
    char err[256] = "";
    const bool ok = asst_desktop_tts_wav(j->txt, &wav, err, sizeof err);
    if (ok) {
        ds4_buf_printf(&hdr, "HTTP/1.1 200 OK\r\nContent-Type: audio/wav\r\nContent-Length: %zu\r\nCache-Control: no-store\r\nConnection: close\r\n\r\n", wav.len);
        if (tts_send_all(j->fd, hdr.ptr, hdr.len) && wav.len) tts_send_all(j->fd, wav.ptr, wav.len);
    } else {
        jerr(&body, 500, err[0] ? err : "tts failed");
        ds4_buf_printf(&hdr, "HTTP/1.1 500 Internal Server Error\r\nContent-Type: application/json; charset=utf-8\r\nContent-Length: %zu\r\nCache-Control: no-store\r\nConnection: close\r\n\r\n", body.len);
        if (tts_send_all(j->fd, hdr.ptr, hdr.len) && body.len) tts_send_all(j->fd, body.ptr, body.len);
    }
    ds4_buf_free(&wav); ds4_buf_free(&body); ds4_buf_free(&hdr);
    close(j->fd); free(j->txt); free(j);
    return NULL;
}
bool tr_desktop_takeover(int fd, const tr_req *rq) {
    if (!rq || strcmp(rq->path, "/api/desktop/tts") || strcmp(rq->method, "POST")) return false;
    char *txt = NULL;
    if (!asst_jstr(rq->body ? rq->body : "{}", "text", &txt) || !txt || !txt[0]) { free(txt); return false; }
    tts_job *j = malloc(sizeof *j);
    if (!j) { free(txt); return false; }
    j->fd = fd; j->txt = txt;
    pthread_t th; pthread_attr_t at; pthread_attr_init(&at); pthread_attr_setdetachstate(&at, PTHREAD_CREATE_DETACHED);
    if (pthread_create(&th, &at, tts_worker, j) != 0) { pthread_attr_destroy(&at); free(txt); free(j); return false; }
    pthread_attr_destroy(&at);
    return true;
}

int tr_desktop_api(const tr_req *rq, ds4_buf *out, const char **ctype) {
    const char *op = rq->path + 13;
    const bool post = !strcmp(rq->method, "POST");
    char err[256] = "";
    if (!strcmp(op, "status")) {
        if (rq->query[0] && strstr(rq->query, "probe=1")) asst_desk_os_probe_screen();
        status_json(out);
        return 200;
    }
    if (!strcmp(op, "enable") || !strcmp(op, "disable")) {
        if (!post) return jerr(out, 405, "POST");
        const bool ok = !strcmp(op, "enable") ? asst_desktop_enable(err, sizeof err) : asst_desktop_disable(err, sizeof err);
        if (!ok) return jerr(out, 400, err);
        status_json(out);
        return 200;
    }
    if (!strcmp(op, "request_perms")) {
        if (!post) return jerr(out, 405, "POST");
        char *which = NULL;
        asst_jstr(rq->body ? rq->body : "{}", "which", &which);
        const bool ok = asst_desktop_request_perms(which ? which : "", err, sizeof err);
        free(which);
        if (!ok) return jerr(out, 400, err);
        status_json(out);
        return 200;
    }
    if (!strcmp(op, "stop")) {
        if (!post) return jerr(out, 405, "POST");
        char *why = NULL;
        asst_jstr(rq->body ? rq->body : "{}", "reason", &why);
        asst_desktop_abort_run(why ? why : "api_stop");
        free(why);
        status_json(out);
        return 200;
    }
    if (!strcmp(op, "tts")) {
        if (!post) return jerr(out, 405, "POST");
        char *txt = NULL;
        if (!asst_jstr(rq->body ? rq->body : "{}", "text", &txt) || !txt || !txt[0]) {
            free(txt);
            return jerr(out, 400, "text required");
        }
        ds4_buf wav = {0};
        const bool ok = asst_desktop_tts_wav(txt, &wav, err, sizeof err);
        free(txt);
        if (!ok) { ds4_buf_free(&wav); return jerr(out, 500, err[0] ? err : "tts failed"); }
        ds4_buf_append(out, wav.ptr, wav.len);
        ds4_buf_free(&wav);
        *ctype = "audio/wav";
        return 200;
    }
    if (!asst_desktop_on()) return jerr(out, 409, "desktop_off");
    if (!strcmp(op, "screen")) {
        ds4_buf png = {0};
        int w = 0, h = 0; double sc = 1.0;
        if (!asst_desktop_capture_png(&png, &w, &h, &sc, err, sizeof err)) {
            ds4_buf_free(&png);
            return jerr(out, 502, err[0] ? err : "screen capture failed");
        }
        ds4_buf_append(out, png.ptr, png.len);
        ds4_buf_free(&png);
        *ctype = "image/png";
        return 200;
    }
    if (!strcmp(op, "ui")) {
        asst_desk_snap snap;
        const bool ok = asst_desktop_probe_ui(&snap, 80, err, sizeof err);
        if (!ok && snap.width <= 0) { asst_desktop_snap_free(&snap); return jerr(out, 502, err); }
        char *j = asst_desktop_ui_json(&snap);
        asst_desktop_snap_free(&snap);
        ds4_buf_puts(out, j);
        free(j);
        return 200;
    }
    if (!strcmp(op, "annotate")) {
        if (!post) return jerr(out, 405, "POST");
        if (!asst_desktop_annotate(rq->body ? rq->body : "{}", err, sizeof err)) return jerr(out, 400, err);
        ds4_buf_puts(out, "{\"ok\":true}");
        return 200;
    }
    return jerr(out, 404, "no such desktop op");
}
