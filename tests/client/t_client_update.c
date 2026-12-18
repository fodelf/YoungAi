/* t_client_update.c — 自升级单元测试与本地回环端到端测试 (SemVer / Release 解析 / SHA-256 / 原子替换)。 */
#include "../../src/client/client_update.h"
#include "../../src/common/ds4_sha256.h"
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

static int *gp, *gf;
#define UCHECK(c, what) do { if (c) (*gp)++; else { (*gf)++; printf("  FAIL client_update: %s (%s:%d)\n", what, __FILE__, __LINE__); } } while (0)

typedef struct {
    int lfd;
    volatile int stop;
    pthread_t th;
    char rel_json[2048];
    char sums_txt[512];
    const char *bin_data;
    size_t bin_len;
} rel_mock_srv;

static void *rel_mock_loop(void *arg) {
    rel_mock_srv *m = (rel_mock_srv *)arg;
    while (!m->stop) {
        int cfd = accept(m->lfd, NULL, NULL);
        if (cfd < 0) { if (errno == EINTR) continue; break; }
        char req[1024] = "";
        recv(cfd, req, sizeof req - 1, 0);
        const char *ct = "application/json";
        const char *body = "";
        size_t bl = 0;
        int code = 200;
        if (strstr(req, "GET /releases/latest ")) {
            body = m->rel_json; bl = strlen(body);
        } else if (strstr(req, "GET /dl/sums ")) {
            ct = "text/plain"; body = m->sums_txt; bl = strlen(body);
        } else if (strstr(req, "GET /dl/bin ")) {
            ct = "application/octet-stream"; body = m->bin_data; bl = m->bin_len;
        } else {
            code = 404; body = "not found"; bl = strlen(body);
        }
        char hdr[256];
        int hn = snprintf(hdr, sizeof hdr,
            "HTTP/1.1 %d %s\r\nContent-Type: %s\r\nContent-Length: %zu\r\nConnection: close\r\n\r\n",
            code, code == 200 ? "OK" : "Not Found", ct, bl);
        if (hn > 0) send(cfd, hdr, (size_t)hn, 0);
        for (size_t off = 0; off < bl; ) {
            ssize_t wr = send(cfd, body + off, bl - off, 0);
            if (wr <= 0) break;
            off += (size_t)wr;
        }
        close(cfd);
    }
    return NULL;
}

static int start_rel_mock(rel_mock_srv *m, const char *bin, size_t blen) {
    memset(m, 0, sizeof *m);
    m->bin_data = bin; m->bin_len = blen;
    m->lfd = socket(AF_INET, SOCK_STREAM, 0);
    if (m->lfd < 0) return -1;
    int one = 1;
    setsockopt(m->lfd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
    struct sockaddr_in a; memset(&a, 0, sizeof a);
    a.sin_family = AF_INET; a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    if (bind(m->lfd, (struct sockaddr *)&a, sizeof a) != 0 || listen(m->lfd, 8) != 0) {
        close(m->lfd); return -1;
    }
    socklen_t al = sizeof a;
    if (getsockname(m->lfd, (struct sockaddr *)&a, &al) != 0) { close(m->lfd); return -1; }
    int port = ntohs(a.sin_port);
    pthread_create(&m->th, NULL, rel_mock_loop, m);
    return port;
}

static void stop_rel_mock(rel_mock_srv *m) {
    m->stop = 1;
    shutdown(m->lfd, SHUT_RDWR);
    close(m->lfd);
    pthread_join(m->th, NULL);
}

static void test_semver_and_security(void) {
    UCHECK(ds4_ver_is_newer("v0.5.0-rc", "v0.5.0"), "0.5.0-rc < 0.5.0");
    UCHECK(ds4_ver_is_newer("0.5.0", "v0.5.1"), "0.5.0 < 0.5.1");
    UCHECK(ds4_ver_is_newer("v0.5.1", "v0.6.0"), "0.5.1 < 0.6.0");
    UCHECK(ds4_ver_is_newer("v0.5.0-rc.2", "v0.5.0-rc.10"), "prerelease numeric rc.2 < rc.10");
    UCHECK(ds4_ver_is_newer("v0.5.0-alpha", "v0.5.0-beta"), "alpha < beta");
    UCHECK(ds4_ver_cmp("v0.5.0+build1", "0.5.0") == 0, "build metadata ignored");
    UCHECK(ds4_ver_cmp("v1.0", "1.0.0") == 0, "two-part semver");
    UCHECK(!ds4_ver_is_newer("v0.6.0", "v0.5.9"), "newer does not downgrade");
    UCHECK(!ds4_ver_is_newer("v0.5.0", "bad-ver"), "invalid cand rejected");

    UCHECK(ds4_update_repo_ok("fodelf/YoungAi"), "valid owner/repo");
    UCHECK(!ds4_update_repo_ok("badrepo"), "missing slash rejected");
    UCHECK(!ds4_update_repo_ok("a/b/c"), "extra slash rejected");
    UCHECK(!ds4_update_repo_ok("../foo"), "dotdot rejected");

    UCHECK(ds4_update_url_allowed("https://api.github.com/repos/a/b", false), "https allowed");
    UCHECK(!ds4_update_url_allowed("http://example.com/a", true), "remote http always rejected");
    UCHECK(!ds4_update_url_allowed("http://127.0.0.1:8080/r", false), "loopback http off by default");
    UCHECK(ds4_update_url_allowed("http://127.0.0.1:8080/r", true), "loopback http when enabled");
    UCHECK(!ds4_update_url_allowed("http://localhost.evil.com/r", true), "lookalike host rejected");
}

static void test_release_parse_and_sha256(void) {
    ds4_update_info info;
    char err[256];
    const char *an = ds4_client_asset_name();
    char jarr[2048];
    snprintf(jarr, sizeof jarr,
        "["
        "{\"tag_name\":\"v9.0.0\",\"draft\":true,\"prerelease\":false,\"assets\":[{\"name\":\"%s\",\"browser_download_url\":\"https://example.com/draft\"}]},"
        "{\"tag_name\":\"v0.8.0-rc1\",\"draft\":false,\"prerelease\":true,\"html_url\":\"https://github.com/f/Y/releases/v0.8.0-rc1\",\"body\":null,\"assets\":[{\"name\":\"%s\",\"browser_download_url\":\"https://github.com/rc\"},{\"name\":\"YoungAi-sha256sums.txt\",\"browser_download_url\":\"https://github.com/rcsum\"}]},"
        "{\"tag_name\":\"v0.7.0\",\"draft\":false,\"prerelease\":false,\"html_url\":\"https://github.com/f/Y/releases/v0.7.0\",\"body\":\"Bugfix\",\"assets\":[{\"name\":\"%s\",\"browser_download_url\":\"https://github.com/ok\",\"size\":12345},{\"name\":\"YoungAi-sha256sums.txt\",\"browser_download_url\":\"https://github.com/sum\"}]}"
        "]", an, an, an);

    UCHECK(ds4_update_parse_release(jarr, an, false, false, &info, err, sizeof err), "parse stable skips draft+pre");
    UCHECK(!strcmp(info.tag, "v0.7.0") && info.asset_size == 12345 && !strcmp(info.sha256_url, "https://github.com/sum"),
           "selected stable asset & sums");

    UCHECK(ds4_update_parse_release(jarr, an, true, false, &info, err, sizeof err), "parse with prerelease");
    UCHECK(!strcmp(info.tag, "v0.8.0-rc1") && info.prerelease, "selected prerelease when enabled");

    const char *jmiss = "{\"tag_name\":\"v0.7.0\",\"draft\":false,\"prerelease\":false,\"assets\":[{\"name\":\"other-bin\",\"browser_download_url\":\"https://github.com/x\"}]}";
    UCHECK(!ds4_update_parse_release(jmiss, an, false, false, &info, err, sizeof err), "missing platform asset fails");
    UCHECK(strstr(err, an) != NULL, "missing asset error names expected asset");

    const char *man =
        "# comment line\n"
        "BA7816BF8F01CFEA414140DE5DAE2223B00361A396177A9CB410FF61F20015AD *./young-darwin-arm64\n"
        "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa  other\n";
    char hex[65];
    UCHECK(ds4_update_find_sha256(man, "young-darwin-arm64", hex), "find sha256 with *./ prefix");
    UCHECK(!strcmp(hex, "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"), "hex lowercased");
    UCHECK(!ds4_update_find_sha256(man, "missing", hex), "missing filename returns false");

    char p[256];
    snprintf(p, sizeof p, "/tmp/ds4_sha_%d.bin", (int)getpid());
    FILE *f = fopen(p, "wb");
    if (f) { fwrite("abc", 1, 3, f); fclose(f); }
    UCHECK(ds4_update_sha256_file(p, hex), "sha256_file reads abc");
    UCHECK(!strcmp(hex, "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"), "NIST abc sha256 match");
    unlink(p);

    UCHECK(ds4_update_is_installer("YoungAi-v0.6.3-macos-arm64.dmg") &&
           ds4_update_is_installer("YoungAi-v0.6.3-linux-arm64.deb") &&
           ds4_update_is_installer("YoungAi-v0.6.3-windows-x64-setup.exe") &&
           ds4_update_is_installer("Young-v0.6.0-macos-arm64.dmg") &&
           ds4_update_is_installer("young-v0.6.0-linux-arm64.deb") &&
           ds4_update_is_installer("Young-v0.6.0-windows-x64-setup.exe") &&
           !ds4_update_is_installer("young-darwin-arm64"),
           "installer filename detection");
#ifdef __APPLE__
#if defined(__aarch64__) || defined(_M_ARM64)
    const char *inst_name = "YoungAi-v0.7.0-macos-arm64.dmg";
#else
    const char *inst_name = "YoungAi-v0.7.0-macos-x64.dmg";
#endif
#elif defined(_WIN32)
    const char *inst_name = "YoungAi-v0.7.0-windows-x64-setup.exe";
#else
#if defined(__aarch64__) || defined(_M_ARM64)
    const char *inst_name = "YoungAi-v0.7.0-linux-arm64.deb";
#else
    const char *inst_name = "YoungAi-v0.7.0-linux-amd64.deb";
#endif
#endif
    char jinst[512];
    snprintf(jinst, sizeof jinst,
        "{\"tag_name\":\"v0.7.0\",\"draft\":false,\"prerelease\":false,\"assets\":[{\"name\":\"%s\",\"browser_download_url\":\"https://github.com/f/Y/dl/%s\",\"size\":999}]}",
        inst_name, inst_name);
    UCHECK(ds4_update_parse_release(jinst, an, false, false, &info, err, sizeof err) &&
           !strcmp(info.asset_name, inst_name), "matches platform native installer asset");
    UCHECK(!ds4_update_install("/tmp/nope", &info, false, NULL, NULL, NULL, err, sizeof err),
           "ds4_update_install without sha256sums fails");

    char app_buf[256];
    UCHECK(ds4_update_find_app_bundle("/Applications/YoungAi.app/Contents/MacOS/young", app_buf, sizeof app_buf) &&
           !strcmp(app_buf, "/Applications/YoungAi.app"), "find_app_bundle extracts .app path");
    UCHECK(!ds4_update_find_app_bundle("/usr/local/bin/young", app_buf, sizeof app_buf),
           "find_app_bundle rejects non-bundle path");
}

static void test_cli_update_flags_and_js(void) {
    ds4_client_opts o;
    char err[256];
    char *av[] = { "young", "--update-repo", "myorg/YoungAi", "--update-url", "https://mirror.example/rel",
                   "--prerelease", "--no-update-check", "--check-update" };
    UCHECK(ds4_client_parse_args((int)(sizeof av / sizeof av[0]), av, &o, err, sizeof err), "parse update flags");
    UCHECK(!strcmp(o.update_repo, "myorg/YoungAi") && !strcmp(o.update_url, "https://mirror.example/rel") &&
           o.prerelease && o.no_update_check && o.check_update, "update flags values");

    char *av_bad_r[] = { "young", "--update-repo", "invalid" };
    UCHECK(!ds4_client_parse_args(3, av_bad_r, &o, err, sizeof err), "reject bad --update-repo");
    char *av_bad_u[] = { "young", "--update-url", "http://evil.com/rel" };
    UCHECK(!ds4_client_parse_args(3, av_bad_u, &o, err, sizeof err), "reject remote http --update-url");

    ds4_buf js = {0};
    ds4_update_banner_js(&js, "available", "v0.9.0", "desc\"line\n2", "https://github.com/f/Y");
    UCHECK(js.ptr && strstr(js.ptr, "ds4-upd-toast") && strstr(js.ptr, "\\\"line\\n2"), "banner js safe escaping");
    ds4_buf_free(&js);
}

static void test_mock_upgrade_e2e(void) {
    const char *new_payload = "#!/bin/sh\necho upgraded-v99\n";
    uint8_t dig[32];
    ds4_sha256(new_payload, strlen(new_payload), dig);
    char good_hex[65];
    static const char hx[] = "0123456789abcdef";
    for (int i = 0; i < 32; i++) { good_hex[i * 2] = hx[dig[i] >> 4]; good_hex[i * 2 + 1] = hx[dig[i] & 0xf]; }
    good_hex[64] = '\0';

    rel_mock_srv m;
    int port = start_rel_mock(&m, new_payload, strlen(new_payload));
    UCHECK(port > 0, "start mock release server");
    const char *an = ds4_client_asset_name();
    snprintf(m.rel_json, sizeof m.rel_json,
        "{\"tag_name\":\"v99.0.0\",\"draft\":false,\"prerelease\":false,"
        "\"html_url\":\"https://github.com/f/Y/releases/v99.0.0\",\"body\":\"Release notes\","
        "\"assets\":[{\"name\":\"%s\",\"browser_download_url\":\"http://127.0.0.1:%d/dl/bin\",\"size\":%zu},"
        "{\"name\":\"YoungAi-sha256sums.txt\",\"browser_download_url\":\"http://127.0.0.1:%d/dl/sums\"}]}",
        an, port, strlen(new_payload), port);
    snprintf(m.sums_txt, sizeof m.sums_txt,
        "0000000000000000000000000000000000000000000000000000000000000000  %s\n", an);

    char tgt[256];
    snprintf(tgt, sizeof tgt, "/tmp/ds4_upd_e2e_%d", (int)getpid());
    FILE *tf = fopen(tgt, "wb");
    if (tf) { fputs("old-v0", tf); fclose(tf); chmod(tgt, 0755); }

    ds4_client_opts o;
    memset(&o, 0, sizeof o);
    snprintf(o.update_url, sizeof o.update_url, "http://127.0.0.1:%d/releases/latest", port);
    ds4_update_info info;
    char err[256];
    UCHECK(ds4_update_check(&o, "v0.5.0-rc", &info, err, sizeof err) && info.has_update, "e2e check detects v99.0.0");

    /* Tampered checksum must fail and keep old binary untouched */
    UCHECK(!ds4_update_install(tgt, &info, true, NULL, NULL, NULL, err, sizeof err), "tampered sha256 fails");
    UCHECK(strstr(err, "SHA-256") != NULL, "tampered error mentions SHA-256");
    char buf[64] = "";
    FILE *rf = fopen(tgt, "rb");
    if (rf) { size_t n = fread(buf, 1, sizeof buf - 1, rf); buf[n] = '\0'; fclose(rf); }
    UCHECK(!strcmp(buf, "old-v0"), "tamper failure leaves target binary untouched");

    /* Valid checksum upgrades target atomically with 0755 permissions */
    snprintf(m.sums_txt, sizeof m.sums_txt, "%s  %s\n", good_hex, an);
    UCHECK(ds4_update_install(tgt, &info, true, NULL, NULL, NULL, err, sizeof err), "e2e install succeeds");
    rf = fopen(tgt, "rb");
    memset(buf, 0, sizeof buf);
    if (rf) { size_t n = fread(buf, 1, sizeof buf - 1, rf); buf[n] = '\0'; fclose(rf); }
    UCHECK(!strcmp(buf, new_payload), "upgraded binary matches new payload");
    struct stat st;
    UCHECK(stat(tgt, &st) == 0 && (st.st_mode & 0111) != 0, "upgraded binary is executable");

    unlink(tgt);
    stop_rel_mock(&m);
}

#ifdef __APPLE__
static void test_macos_dmg_inplace_upgrade(void) {
    char base[256], dst_app[256], dst_bin[320], src_dir[256], src_app[256], src_bin[320], dmg[256], cmd[1024];
    snprintf(base, sizeof base, "/tmp/ds4_dmg_e2e_%d", (int)getpid());
    snprintf(dst_app, sizeof dst_app, "%s/YoungAi.app", base);
    snprintf(dst_bin, sizeof dst_bin, "%s/Contents/MacOS/young", dst_app);
    snprintf(src_dir, sizeof src_dir, "%s/dmgsrc", base);
    snprintf(src_app, sizeof src_app, "%s/YoungAi.app", src_dir);
    snprintf(src_bin, sizeof src_bin, "%s/Contents/MacOS/young", src_app);
    snprintf(dmg, sizeof dmg, "%s/YoungAi-v99.0.0-macos-arm64.dmg", base);

    snprintf(cmd, sizeof cmd, "rm -rf '%s' && mkdir -p '%s/Contents/MacOS' '%s/Contents/MacOS'", base, dst_app, src_app);
    UCHECK(system(cmd) == 0, "create fake v1 and v2 app dirs");
    FILE *f1 = fopen(dst_bin, "wb"); if (f1) { fputs("#!/bin/sh\necho v1\n", f1); fclose(f1); chmod(dst_bin, 0755); }
    FILE *f2 = fopen(src_bin, "wb"); if (f2) { fputs("#!/bin/sh\necho v2-upgraded\n", f2); fclose(f2); chmod(src_bin, 0755); }

    snprintf(cmd, sizeof cmd, "/usr/bin/hdiutil create -volname YoungUpdTest -srcfolder '%s' -ov -format UDZO '%s' >/dev/null 2>&1", src_dir, dmg);
    UCHECK(system(cmd) == 0, "create test dmg");

    FILE *df = fopen(dmg, "rb");
    UCHECK(df != NULL, "open created dmg");
    char *dbuf = NULL; long dlen = 0;
    if (df) {
        fseek(df, 0, SEEK_END); dlen = ftell(df); fseek(df, 0, SEEK_SET);
        if (dlen > 0) { dbuf = malloc((size_t)dlen); if (dbuf) fread(dbuf, 1, (size_t)dlen, df); }
        fclose(df);
    }
    UCHECK(dbuf && dlen > 0, "read dmg bytes");
    if (!dbuf || dlen <= 0) { free(dbuf); return; }

    uint8_t dig[32]; ds4_sha256(dbuf, (size_t)dlen, dig);
    char hex[65]; static const char hx[] = "0123456789abcdef";
    for (int i = 0; i < 32; i++) { hex[i * 2] = hx[dig[i] >> 4]; hex[i * 2 + 1] = hx[dig[i] & 0xf]; }
    hex[64] = '\0';

    rel_mock_srv m;
    int port = start_rel_mock(&m, dbuf, (size_t)dlen);
    UCHECK(port > 0, "start dmg mock server");
#if defined(__aarch64__) || defined(_M_ARM64)
    const char *an = "YoungAi-v99.0.0-macos-arm64.dmg";
#else
    const char *an = "YoungAi-v99.0.0-macos-x64.dmg";
#endif
    snprintf(m.rel_json, sizeof m.rel_json,
        "{\"tag_name\":\"v99.0.0\",\"draft\":false,\"prerelease\":false,"
        "\"html_url\":\"https://github.com/f/Y/releases/v99.0.0\","
        "\"assets\":[{\"name\":\"%s\",\"browser_download_url\":\"http://127.0.0.1:%d/dl/bin\",\"size\":%ld},"
        "{\"name\":\"YoungAi-sha256sums.txt\",\"browser_download_url\":\"http://127.0.0.1:%d/dl/sums\"}]}",
        an, port, dlen, port);
    snprintf(m.sums_txt, sizeof m.sums_txt, "%s  %s\n", hex, an);

    ds4_client_opts o; memset(&o, 0, sizeof o);
    snprintf(o.update_url, sizeof o.update_url, "http://127.0.0.1:%d/releases/latest", port);
    ds4_update_info info; char err[256];
    UCHECK(ds4_update_check(&o, "v0.6.0", &info, err, sizeof err) && info.has_update, "dmg check detects v99.0.0");
    UCHECK(ds4_update_install(dst_bin, &info, true, NULL, NULL, NULL, err, sizeof err), "dmg install stages v2 app");
    UCHECK(ds4_update_finish_staged(NULL, false), "dmg finish_staged swaps app bundle");

    char out[128] = "";
    FILE *vf = fopen(dst_bin, "rb");
    if (vf) { size_t n = fread(out, 1, sizeof out - 1, vf); out[n] = '\0'; fclose(vf); }
    UCHECK(strstr(out, "v2-upgraded") != NULL, "upgraded Young.app contains v2 payload");

    stop_rel_mock(&m);
    free(dbuf);
    snprintf(cmd, sizeof cmd, "rm -rf '%s'", base);
    (void)system(cmd);
}
#endif

void run_client_update_tests(int *pass, int *fail) {
    gp = pass; gf = fail;
    test_semver_and_security();
    test_release_parse_and_sha256();
    test_cli_update_flags_and_js();
    test_mock_upgrade_e2e();
#ifdef __APPLE__
    test_macos_dmg_inplace_upgrade();
#endif
}
