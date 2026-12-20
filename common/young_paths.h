/* young_paths.h — 统一用户数据根目录(~/.young, 自动兼容已有 ~/.ds4)。
 * 为什么: 项目从 ds4 升级为 YoungAi, 默认用户目录切为 ~/.young; 若本机尚未创建 ~/.young
 *   但存在旧 ~/.ds4, 则继续使用 ~/.ds4, 保证老用户的登录/密钥/会话/记忆/任务/技能/KV 无损升级。 */
#ifndef YOUNG_PATHS_H
#define YOUNG_PATHS_H

#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/stat.h>

#ifndef _WIN32
#include <pwd.h>
#include <unistd.h>
#endif

static inline const char *young_home_dir(void) {
#ifdef _WIN32
    const char *u = getenv("USERPROFILE");
    if (u && u[0]) return u;
    return ".";
#else
    const char *h = getenv("HOME");
    if (h && h[0]) return h;
    const struct passwd *pw = getpwuid(getuid());
    return (pw && pw->pw_dir && pw->pw_dir[0]) ? pw->pw_dir : ".";
#endif
}

static inline int young_path_is_dir(const char *p) {
    struct stat st;
    return p && p[0] && stat(p, &st) == 0 && S_ISDIR(st.st_mode);
}

/* 写入用户数据根目录到 out(不带尾斜杠): 默认 <home>/.young, 若不存在且 <home>/.ds4 存在则返回 <home>/.ds4。 */
static inline int young_user_root(char *out, size_t n) {
    if (!out || n == 0) return 0;
    const char *home = young_home_dir();
    char ny[1024], od[1024];
#ifdef _WIN32
    const char sep = '\\';
#else
    const char sep = '/';
#endif
    int r1 = snprintf(ny, sizeof ny, "%s%c.young", home, sep);
    if (r1 > 0 && (size_t)r1 < sizeof ny && young_path_is_dir(ny)) {
        return snprintf(out, n, "%s", ny) < (int)n;
    }
    int r2 = snprintf(od, sizeof od, "%s%c.ds4", home, sep);
    if (r2 > 0 && (size_t)r2 < sizeof od && young_path_is_dir(od)) {
        return snprintf(out, n, "%s", od) < (int)n;
    }
    return snprintf(out, n, "%s%c.young", home, sep) < (int)n;
}

/* 构造 <user_root>/<subpath> */
static inline int young_user_subpath(const char *sub, char *out, size_t n) {
    if (!out || n == 0) return 0;
    char root[1024];
    if (!young_user_root(root, sizeof root)) return 0;
#ifdef _WIN32
    int r = snprintf(out, n, "%s\\%s", root, sub ? sub : "");
#else
    int r = snprintf(out, n, "%s/%s", root, sub ? sub : "");
#endif
    return r > 0 && (size_t)r < n;
}

#endif
