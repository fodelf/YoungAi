#ifndef ASST_REALADB_H
#define ASST_REALADB_H 1
/* 真手机(11-30): 外部 adb 二进制 + 无线调试; 开关文件仍是 ~/.ds4/studio/danger。手机本体 = 一台已连接的 Pixel 6a / Android 16 / 1080x2400,
 * 不再是 ds4-phone 的虚拟 Android 13。sbx_realadb.c 走外部 <仓库根>/gguf/phone/adbtools/adb; sbx_adb.c 的 adbd 线协议只留给 redroid 单测。 */
#define ASST_REALADB_BIN_REL "gguf/phone/adbtools/adb"   /* 外部二进制; 随包的 lib 同目录 */
#define ASST_REALADB_LIB_REL "gguf/phone/adbtools/lib"
#define ASST_PHONE_W_DEFAULT 1080       /* 手机没报 wm size 前的缺省(真机 1080x2400; redroid 720x1280 已不在这条路上) */
#define ASST_PHONE_H_DEFAULT 2400
typedef bool (*asst_radb_sink)(const void *data, size_t n, void *ud);   /* false = 不要了 → 子进程杀 */
void asst_realadb_probe(asst_phone_st *st);   /* 外部二进制/libs、server、设备表、wm size、唤醒/keyguard */
bool asst_realadb_wake(const char *serial, char *err, size_t errn);
bool asst_realadb_pair(const char *host, int pairport, const char *code, char *err, size_t errn);
bool asst_realadb_connect(const char *host, int port, char *err, size_t errn);
char *asst_realadb_shell(const char *serial, const char *cmd, int timeout_ms, char *err, size_t errn);
bool asst_realadb_screencap(const char *serial, ds4_buf *png, char *err, size_t errn);
bool asst_realadb_record(const char *serial, int w, int h, int bitrate, int time_limit_s, asst_radb_sink sink, void *ud, char *err, size_t errn);
bool asst_realadb_install(const char *serial, const void *apk, size_t n, char *pkg, size_t pn, char *err, size_t errn);
#endif
