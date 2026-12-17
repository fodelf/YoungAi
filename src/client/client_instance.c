/* client_instance.c — 跨平台单实例互斥锁与唤醒机制:
 * 确保同一用户同时只运行一个 ds4-client GUI 实例；重复启动时唤醒已有窗口并退出。 */
#ifdef _WIN32
#include <windows.h>
#else
#if defined(__linux__)
#ifndef _DEFAULT_SOURCE
#define _DEFAULT_SOURCE
#endif
#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif
#endif
#include <errno.h>
#include <fcntl.h>
#include <poll.h>
#include <pthread.h>
#include <sys/file.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <unistd.h>
#endif

#include "client_internal.h"
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32

struct ds4_instance {
    HANDLE mtx;
};

bool ds4_instance_acquire(const char *data_dir, ds4_instance **out, char *err, size_t err_len) {
    (void)data_dir;
    if (err && err_len) err[0] = '\0';
    if (!out) return false;
    *out = NULL;

    HANDLE mtx = CreateMutexW(NULL, FALSE, L"Local\\YoungAi_DS4Client_SingleInstance");
    if (!mtx) {
        if (err && err_len) snprintf(err, err_len, "创建单实例互斥锁失败 (%lu)", (unsigned long)GetLastError());
        return false;
    }
    if (GetLastError() == ERROR_ALREADY_EXISTS) {
        CloseHandle(mtx);
        HWND hw = FindWindowW(L"DS4WebViewClass", NULL);
        if (hw) PostMessageW(hw, WM_APP + 2, 0, 0);
        return true;
    }
    ds4_instance *inst = calloc(1, sizeof *inst);
    if (!inst) {
        CloseHandle(mtx);
        if (err && err_len) snprintf(err, err_len, "out of memory");
        return false;
    }
    inst->mtx = mtx;
    *out = inst;
    return true;
}

void ds4_instance_listen(ds4_instance *inst, ds4_instance_activate_fn on_activate, void *ud) {
    (void)inst; (void)on_activate; (void)ud;
}

void ds4_instance_release(ds4_instance *inst) {
    if (!inst) return;
    if (inst->mtx) CloseHandle(inst->mtx);
    free(inst);
}

#else

struct ds4_instance {
    int lock_fd;
    int srv_fd;
    int wake_pipe[2];
    char lock_path[DS4_CLIENT_PATH];
    char sock_path[128];
    pthread_t th;
    bool listening;
    ds4_instance_activate_fn on_activate;
    void *ud;
};

static void set_cloexec(int fd) {
    int fl = fcntl(fd, F_GETFD);
    if (fl >= 0) fcntl(fd, F_SETFD, fl | FD_CLOEXEC);
}

static bool build_paths(const char *data_dir, char *lock_path, size_t lcap,
                        char *sock_path, size_t scap) {
    struct sockaddr_un sa;
    size_t max_sun = sizeof sa.sun_path - 1;
    if (max_sun >= scap) max_sun = scap - 1;

    if (data_dir && data_dir[0]) {
        if (snprintf(lock_path, lcap, "%s/client.lock", data_dir) >= (int)lcap) return false;
        int sn = snprintf(sock_path, scap, "%s/client.sock", data_dir);
        if (sn > 0 && (size_t)sn <= max_sun) return true;
    } else {
        if (snprintf(lock_path, lcap, "/tmp/ds4-client-%ld.lock", (long)getuid()) >= (int)lcap) return false;
    }
    int fn = snprintf(sock_path, scap, "/tmp/ds4-client-%ld.sock", (long)getuid());
    return fn > 0 && (size_t)fn <= max_sun;
}

static void notify_primary(const char *sock_path) {
    struct sockaddr_un sa;
    memset(&sa, 0, sizeof sa);
    sa.sun_family = AF_UNIX;
    if (strlen(sock_path) >= sizeof sa.sun_path) return;
    snprintf(sa.sun_path, sizeof sa.sun_path, "%s", sock_path);

    for (int i = 0; i < 10; i++) {
        int fd = socket(AF_UNIX, SOCK_STREAM, 0);
        if (fd < 0) return;
        set_cloexec(fd);
        if (connect(fd, (struct sockaddr *)&sa, sizeof sa) == 0) {
            static const char msg[] = "ACTIVATE\n";
            ssize_t w = write(fd, msg, sizeof msg - 1);
            (void)w;
            close(fd);
            return;
        }
        close(fd);
        ds4_os_sleep_ms(30);
    }
}

static void *listen_thread(void *arg) {
    ds4_instance *inst = (ds4_instance *)arg;
    for (;;) {
        struct pollfd pf[2];
        pf[0].fd = inst->srv_fd; pf[0].events = POLLIN; pf[0].revents = 0;
        pf[1].fd = inst->wake_pipe[0]; pf[1].events = POLLIN; pf[1].revents = 0;
        int r = poll(pf, 2, -1);
        if (r < 0) {
            if (errno == EINTR) continue;
            break;
        }
        if (pf[1].revents & (POLLIN | POLLHUP | POLLERR)) break;
        if (pf[0].revents & POLLIN) {
            int cfd = accept(inst->srv_fd, NULL, NULL);
            if (cfd >= 0) {
                char buf[64];
                ssize_t n = read(cfd, buf, sizeof buf);
                (void)n;
                close(cfd);
                if (inst->on_activate) inst->on_activate(inst->ud);
            }
        }
    }
    return NULL;
}

bool ds4_instance_acquire(const char *data_dir, ds4_instance **out, char *err, size_t err_len) {
    if (err && err_len) err[0] = '\0';
    if (!out) return false;
    *out = NULL;

    char lock_path[DS4_CLIENT_PATH], sock_path[128];
    if (!build_paths(data_dir, lock_path, sizeof lock_path, sock_path, sizeof sock_path)) {
        if (err && err_len) snprintf(err, err_len, "单实例锁路径过长");
        return false;
    }

    int lfd = open(lock_path, O_RDWR | O_CREAT | O_CLOEXEC, 0600);
    if (lfd < 0) {
        if (err && err_len) snprintf(err, err_len, "无法打开单实例锁文件 %s: %s", lock_path, strerror(errno));
        return false;
    }
    if (flock(lfd, LOCK_EX | LOCK_NB) != 0) {
        int e = errno;
        close(lfd);
        if (e == EWOULDBLOCK || e == EAGAIN) {
            notify_primary(sock_path);
            return true;
        }
        if (err && err_len) snprintf(err, err_len, "单实例加锁失败: %s", strerror(e));
        return false;
    }

    if (ftruncate(lfd, 0) == 0) {
        char pid[32];
        int pn = snprintf(pid, sizeof pid, "%ld\n", (long)getpid());
        if (pn > 0) {
            ssize_t w = write(lfd, pid, (size_t)pn);
            (void)w;
        }
    }

    unlink(sock_path);
    int sfd = socket(AF_UNIX, SOCK_STREAM, 0);
    if (sfd < 0) {
        if (err && err_len) snprintf(err, err_len, "创建单实例套接字失败: %s", strerror(errno));
        close(lfd);
        return false;
    }
    set_cloexec(sfd);

    struct sockaddr_un sa;
    memset(&sa, 0, sizeof sa);
    sa.sun_family = AF_UNIX;
    snprintf(sa.sun_path, sizeof sa.sun_path, "%s", sock_path);
    if (bind(sfd, (struct sockaddr *)&sa, sizeof sa) != 0 ||
        chmod(sock_path, 0600) != 0 ||
        listen(sfd, 8) != 0) {
        if (err && err_len) snprintf(err, err_len, "绑定单实例套接字 %s 失败: %s", sock_path, strerror(errno));
        close(sfd);
        unlink(sock_path);
        close(lfd);
        return false;
    }

    int wp[2] = { -1, -1 };
    if (pipe(wp) != 0) {
        if (err && err_len) snprintf(err, err_len, "创建唤醒管道失败: %s", strerror(errno));
        close(sfd);
        unlink(sock_path);
        close(lfd);
        return false;
    }
    set_cloexec(wp[0]);
    set_cloexec(wp[1]);

    ds4_instance *inst = calloc(1, sizeof *inst);
    if (!inst) {
        if (err && err_len) snprintf(err, err_len, "out of memory");
        close(wp[0]); close(wp[1]); close(sfd);
        unlink(sock_path);
        close(lfd);
        return false;
    }
    inst->lock_fd = lfd;
    inst->srv_fd = sfd;
    inst->wake_pipe[0] = wp[0];
    inst->wake_pipe[1] = wp[1];
    snprintf(inst->lock_path, sizeof inst->lock_path, "%s", lock_path);
    snprintf(inst->sock_path, sizeof inst->sock_path, "%s", sock_path);
    *out = inst;
    return true;
}

void ds4_instance_listen(ds4_instance *inst, ds4_instance_activate_fn on_activate, void *ud) {
    if (!inst || !on_activate || inst->listening || inst->srv_fd < 0) return;
    inst->on_activate = on_activate;
    inst->ud = ud;
    if (pthread_create(&inst->th, NULL, listen_thread, inst) == 0) {
        inst->listening = true;
    }
}

void ds4_instance_release(ds4_instance *inst) {
    if (!inst) return;
    if (inst->listening && inst->wake_pipe[1] >= 0) {
        char b = 1;
        ssize_t w = write(inst->wake_pipe[1], &b, 1);
        (void)w;
        pthread_join(inst->th, NULL);
        inst->listening = false;
    }
    if (inst->wake_pipe[0] >= 0) close(inst->wake_pipe[0]);
    if (inst->wake_pipe[1] >= 0) close(inst->wake_pipe[1]);
    if (inst->srv_fd >= 0) close(inst->srv_fd);
    if (inst->sock_path[0]) unlink(inst->sock_path);
    if (inst->lock_fd >= 0) close(inst->lock_fd);
    free(inst);
}

#endif
