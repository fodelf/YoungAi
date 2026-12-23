/* tool_desktop_hud.c — Skydive 透明浮层辅助进程(young-skydive-hud)的管道托管:
 * 主进程 young-studio 通过 stdin 写换行分隔 JSON 控制 HUD(状态胶囊/点击波纹/拖拽轨迹/教学标注),
 * 读线程从 stdout 接收急停事件(double_esc / mouse_takeover / hud_stop)并立刻回调 asst_desktop_abort_run。 */
#include "../asst_desktop.h"
#ifdef __APPLE__
#include <errno.h>
#include <fcntl.h>
#include <signal.h>
#include <sys/wait.h>
#include <unistd.h>
#include <mach-o/dyld.h>

static pthread_mutex_t h_mu = PTHREAD_MUTEX_INITIALIZER;
static pid_t h_pid = -1;
static int h_in = -1, h_out = -1;
static bool find_hud_bin(char *out, size_t n) {
    char exe[ASST_PATH] = "", raw[ASST_PATH] = "";
    uint32_t rs = sizeof raw;
    if (_NSGetExecutablePath(raw, &rs) == 0 && realpath(raw, exe)) {
        char *sl = strrchr(exe, '/');
        if (sl) {
            *sl = 0;
            if (snprintf(out, n, "%s/young-skydive-hud", exe) < (int)n && access(out, X_OK) == 0) return true;
        }
    }
    static const char *const rels[] = { "young-skydive-hud", "build/bin/young-skydive-hud", NULL };
    for (int i = 0; rels[i]; i++) {
        if (asst_repo[0] && snprintf(out, n, "%s/%s", asst_repo, rels[i]) < (int)n && access(out, X_OK) == 0) return true;
        if (snprintf(out, n, "./%s", rels[i]) < (int)n && access(out, X_OK) == 0) return true;
    }
    return false;
}

static void *hud_reader(void *arg) {
    const int fd = (int)(intptr_t)arg;
    char buf[1024], line[1024];
    size_t ln = 0;
    for (;;) {
        const ssize_t r = read(fd, buf, sizeof buf);
        if (r <= 0) { if (r < 0 && errno == EINTR) continue; break; }
        for (ssize_t i = 0; i < r; i++) {
            if (buf[i] == '\n') {
                line[ln] = 0;
                if (ln > 0 && line[0] == '{') {
                    char *ev = NULL, *why = NULL;
                    if (asst_jstr(line, "ev", &ev) && ev && !strcmp(ev, "abort")) {
                        asst_jstr(line, "reason", &why);
                        asst_desktop_abort_run(why ? why : "hud_abort");
                    }
                    free(ev); free(why);
                }
                ln = 0;
            } else if (ln + 1 < sizeof line) {
                line[ln++] = buf[i];
            }
        }
    }
    close(fd);
    pthread_mutex_lock(&h_mu);
    if (h_out == fd) {
        h_out = -1;
        if (h_in >= 0) { close(h_in); h_in = -1; }
        if (h_pid > 0) { int st = 0; waitpid(h_pid, &st, WNOHANG); h_pid = -1; }
    }
    pthread_mutex_unlock(&h_mu);
    return NULL;
}

void asst_desk_hud_start(void) {
    pthread_mutex_lock(&h_mu);
    if (h_pid > 0 && kill(h_pid, 0) == 0) { pthread_mutex_unlock(&h_mu); return; }
    char bin[ASST_PATH + 64];
    if (!find_hud_bin(bin, sizeof bin)) { pthread_mutex_unlock(&h_mu); return; }
    int p_in[2], p_out[2];
    if (pipe(p_in) != 0) { pthread_mutex_unlock(&h_mu); return; }
    if (pipe(p_out) != 0) { close(p_in[0]); close(p_in[1]); pthread_mutex_unlock(&h_mu); return; }
    const pid_t pid = fork();
    if (pid < 0) {
        close(p_in[0]); close(p_in[1]); close(p_out[0]); close(p_out[1]);
        pthread_mutex_unlock(&h_mu);
        return;
    }
    if (pid == 0) {
        dup2(p_in[0], STDIN_FILENO);
        dup2(p_out[1], STDOUT_FILENO);
        close(p_in[0]); close(p_in[1]); close(p_out[0]); close(p_out[1]);
        const int nul = open("/dev/null", O_WRONLY);
        if (nul >= 0) { dup2(nul, STDERR_FILENO); close(nul); }
        char *argv[] = { bin, NULL };
        execv(bin, argv);
        _exit(127);
    }
    close(p_in[0]);
    close(p_out[1]);
    fcntl(p_in[1], F_SETFD, FD_CLOEXEC);
    fcntl(p_out[0], F_SETFD, FD_CLOEXEC);
    h_pid = pid;
    h_in = p_in[1];
    h_out = p_out[0];
    pthread_t th;
    pthread_attr_t at;
    pthread_attr_init(&at);
    pthread_attr_setdetachstate(&at, PTHREAD_CREATE_DETACHED);
    if (pthread_create(&th, &at, hud_reader, (void *)(intptr_t)h_out) != 0) {
        close(h_out); h_out = -1;
    }
    pthread_attr_destroy(&at);
    pthread_mutex_unlock(&h_mu);
}

void asst_desk_hud_stop(void) {
    pid_t pid = -1;
    pthread_mutex_lock(&h_mu);
    if (h_in >= 0) {
        const char *q = "{\"cmd\":\"quit\"}\n";
        if (write(h_in, q, strlen(q))) {}
        close(h_in);
        h_in = -1;
    }
    pid = h_pid;
    h_pid = -1;
    pthread_mutex_unlock(&h_mu);
    if (pid > 0) {
        for (int i = 0; i < 15; i++) {
            int st = 0;
            if (waitpid(pid, &st, WNOHANG) == pid) return;
            usleep(20000);
        }
        kill(pid, SIGTERM);
        int st = 0;
        waitpid(pid, &st, WNOHANG);
    }
}

bool asst_desk_hud_running(void) {
    pthread_mutex_lock(&h_mu);
    const bool ok = h_pid > 0 && h_in >= 0 && kill(h_pid, 0) == 0;
    pthread_mutex_unlock(&h_mu);
    return ok;
}

void asst_desk_hud_send(const char *json_line) {
    if (!json_line || !json_line[0]) return;
    pthread_mutex_lock(&h_mu);
    if (h_in >= 0) {
        const size_t n = strlen(json_line);
        if (write(h_in, json_line, n) < 0 || write(h_in, "\n", 1) < 0) {
            close(h_in); h_in = -1;
        }
    }
    pthread_mutex_unlock(&h_mu);
}
#else
void asst_desk_hud_start(void) {}
void asst_desk_hud_stop(void) {}
bool asst_desk_hud_running(void) { return false; }
void asst_desk_hud_send(const char *json_line) { (void)json_line; }
#endif

void asst_desk_hud_status(bool active, const char *text) {
    ds4_buf b = {0};
    ds4_buf_printf(&b, "{\"cmd\":\"status\",\"active\":%s,\"text\":", active ? "true" : "false");
    ds4_json_escape(&b, text ? text : "");
    ds4_buf_putc(&b, '}');
    asst_desk_hud_send(b.ptr);
    ds4_buf_free(&b);
}

void asst_desk_hud_ripple(int x, int y, const char *label) {
    ds4_buf b = {0};
    ds4_buf_printf(&b, "{\"cmd\":\"ripple\",\"x\":%d,\"y\":%d,\"label\":", x, y);
    ds4_json_escape(&b, label ? label : "");
    ds4_buf_putc(&b, '}');
    asst_desk_hud_send(b.ptr);
    ds4_buf_free(&b);
}

void asst_desk_hud_drag(int x1, int y1, int x2, int y2) {
    char b[160];
    snprintf(b, sizeof b, "{\"cmd\":\"drag\",\"x1\":%d,\"y1\":%d,\"x2\":%d,\"y2\":%d}", x1, y1, x2, y2);
    asst_desk_hud_send(b);
}

void asst_desk_hud_clear(void) {
    asst_desk_hud_send("{\"cmd\":\"clear\"}");
}
