/* t_studio_models.c — 模型页"删除"(src/model/model_catalog.c 的 api_delete)离线单测。仓库根指到临时目录, 模型用 ftruncate 造的 9 GiB
 * 稀疏文件(列表只认 ≥ 8 GiB 的 .gguf; 稀疏不占盘)。查: 路径越界 / 软链 / 下次要装的拒删且文件还在; 正常删掉 GGUF 本体、侧车目录留着。
 * 由 t_asst_sbx.c 的 main 调用, 返回失败条数。 */
#include "../../../client/studio/studio_internal.h"
#include "young_gr_fnv.h"
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

static int fails, passes;
#define CHECKM(cond, ...) do { if (cond) passes++; else { fails++; printf("FAIL %s:%d: ", __FILE__, __LINE__); printf(__VA_ARGS__); printf("\n"); } } while (0)

static int del(const char *body, int serving, ds4_buf *out) {
    tr_req r; memset(&r, 0, sizeof r);
    snprintf(r.method, sizeof r.method, "POST"); snprintf(r.path, sizeof r.path, "/api/models/delete");
    r.body = body; r.body_len = strlen(body);
    out->len = 0; if (out->ptr) out->ptr[0] = 0;
    return tr_models_api(&r, out, serving, 18000);
}
static bool sparse(const char *p) {
    const int fd = open(p, O_WRONLY | O_CREAT | O_TRUNC, 0600);
    const bool ok = fd >= 0 && ftruncate(fd, (off_t)9 << 30) == 0;
    if (fd >= 0) close(fd);
    return ok;
}
static bool exists(const char *p) { struct stat st; return lstat(p, &st) == 0; }
static void mk_dir_p(const char *p) { char buf[4600]; snprintf(buf, sizeof buf, "%s", p); for (char *s = buf + 1; *s; s++) if (*s == '/') { *s = 0; mkdir(buf, 0700); *s = '/'; } mkdir(buf, 0700); }
static void write_str(const char *p, const char *s) { FILE *f = fopen(p, "w"); if (f) { fputs(s, f); fclose(f); } }

static char m_amp[1024], m_pt[1024], m_cal[1024];
static char l_amp[1024], l_pt[1024], l_cal[1024];
static int mock_req(const char *a, const char *p, const char *c, char *err, size_t en) {
    (void)err; (void)en;
    snprintf(m_amp, sizeof m_amp, "%s", a ? a : "");
    snprintf(m_pt, sizeof m_pt, "%s", p ? p : "");
    snprintf(m_cal, sizeof m_cal, "%s", c ? c : "");
    return 0;
}
static bool m_asr_loaded = false;
static char m_asr_id[64] = "";
static bool mock_asr_loaded(void) { return m_asr_loaded; }
static void mock_asr_loaded_id(char *out, size_t n) { snprintf(out, n, "%s", m_asr_loaded ? m_asr_id : ""); }
static void mock_asr_unload(void) { m_asr_loaded = false; m_asr_id[0] = 0; }
static void mock_status(char *a, size_t an, char *p, size_t pn, char *c, size_t cn, int *pend, char *err, size_t en) {
    snprintf(a, an, "%s", l_amp); snprintf(p, pn, "%s", l_pt);
    if (c && cn) snprintf(c, cn, "%s", l_cal);
    *pend = 0; if (err && en) err[0] = 0;
}
static int tr_call(const char *method, const char *path, const char *body, int serving, ds4_buf *out) {
    tr_req r; memset(&r, 0, sizeof r);
    snprintf(r.method, sizeof r.method, "%s", method); snprintf(r.path, sizeof r.path, "%s", path);
    r.body = body; r.body_len = body ? strlen(body) : 0;
    out->len = 0; if (out->ptr) out->ptr[0] = 0;
    const char *ct = NULL;
    return tr_api(&r, out, &ct, serving, 18000);
}
static int plug_post(const char *body, ds4_buf *out) {
    tr_req r; memset(&r, 0, sizeof r);
    snprintf(r.method, sizeof r.method, "POST"); snprintf(r.path, sizeof r.path, "/api/models/plugins");
    r.body = body; r.body_len = strlen(body);
    out->len = 0; if (out->ptr) out->ptr[0] = 0;
    return tr_models_api(&r, out, 1, 18000);
}

int studio_models_test(const char *base) {
    char root_save[TR_PATH]; snprintf(root_save, sizeof root_save, "%s", tr_root);
    char d[4200], a[4400], b[4400], sc[4400], ln[4400], pick[4400];
    snprintf(d, sizeof d, "%s/models-root", base); tr_init(d);
    snprintf(a, sizeof a, "%s/gguf", d); mkdir(d, 0700); mkdir(a, 0700);
    snprintf(a, sizeof a, "%s/gguf/m", d); mkdir(a, 0700);
    snprintf(a, sizeof a, "%s/gguf/m/alpha.gguf", d); snprintf(b, sizeof b, "%s/gguf/m/beta.gguf", d);
    snprintf(sc, sizeof sc, "%s/gguf/m/alpha-grrb", d); snprintf(ln, sizeof ln, "%s/gguf/m/alias.gguf", d);
    CHECKM(sparse(a) && sparse(b), "sparse fixtures");
    mkdir(sc, 0700); { char m[4500]; snprintf(m, sizeof m, "%s/manifest.txt", sc); FILE *f = fopen(m, "w"); if (f) { fputs("x\n", f); fclose(f); } }
    unlink(ln); CHECKM(symlink("alpha.gguf", ln) == 0, "symlink fixture");
    snprintf(pick, sizeof pick, "%s/gguf/serve_pick.txt", d);
    { FILE *f = fopen(pick, "w"); if (f) { fprintf(f, "%s\nnone\n", b); fclose(f); } }   /* 下次要装 = beta */

    ds4_buf out = {0};
    CHECKM(del("{\"gguf\":\"gguf/../gguf/m/alpha.gguf\"}", 0, &out) == 400 && exists(a), "dotdot refused: %s", out.ptr);
    CHECKM(del("{\"gguf\":\"/etc/passwd\"}", 0, &out) == 400, "absolute refused: %s", out.ptr);
    CHECKM(del("{\"gguf\":\"gguf/m/alias.gguf\"}", 0, &out) == 400 && exists(ln) && exists(a), "symlink refused, target kept: %s", out.ptr);
    CHECKM(del("{\"gguf\":\"gguf/m/nope.gguf\"}", 0, &out) == 400, "missing refused: %s", out.ptr);
    CHECKM(del("{\"gguf\":\"gguf/m/beta.gguf\"}", 0, &out) == 409 && exists(b) && strstr(out.ptr, "serve_pick"), "picked model refused: %s", out.ptr);
    CHECKM(del("{\"gguf\":\"gguf/m/alpha.gguf\"}", 1, &out) == 409 && exists(a), "model child process refuses: %s", out.ptr);
    CHECKM(del("{\"gguf\":\"gguf/m/alpha.gguf\"}", 0, &out) == 200 && strstr(out.ptr, "\"ok\":true"), "delete ok: %s", out.ptr);
    CHECKM(!exists(a) && exists(sc) && exists(b), "gguf gone, sidecar dir and other model kept");
    { tr_req r; memset(&r, 0, sizeof r); snprintf(r.method, sizeof r.method, "GET"); snprintf(r.path, sizeof r.path, "/api/models/delete");
      out.len = 0; CHECKM(tr_models_api(&r, &out, 0, 18000) == 405, "GET refused"); }

    /* "本机已有 n-gram 分片"提示只认 hf/<install.sh 的 BASE_REPO 斜杠后半截>/: 新旧两版底座的分片同名同大小、表不同, 扫到别的目录
     * 就把旧表提示给新模型(加载不报错, 只是答得变差)。probe 跑的是真 hf_install.sh(软链进临时仓库根), 底座名从它读, 换底座不用改这里。 */
    { char sh[4400], bn[256] = "", l[512], p[4600], want[400], cwd[4096] = "";
      if (!getcwd(cwd, sizeof cwd)) cwd[0] = 0;   /* 测试从仓库根跑(make test 同); tr_root 在测试进程里没设过 */
      snprintf(sh, sizeof sh, "%s/client/packaging/hf_install.sh", cwd);
      FILE *f = fopen(sh, "r");
      while (f && fgets(l, sizeof l, f)) if (sscanf(l, "BASE_REPO=\"%*[^/]/%255[^\"]\"", bn) == 1) break;
      if (f) fclose(f);
      CHECKM(bn[0], "BASE_REPO in %s", sh);
      snprintf(p, sizeof p, "%s/scripts", d); mkdir(p, 0700);
      snprintf(p, sizeof p, "%s/scripts/hf_install.sh", d); unlink(p); CHECKM(symlink(sh, p) == 0, "install.sh symlink");
      char qsh[4400], qbn[256] = "";
      snprintf(qsh, sizeof qsh, "%s/client/packaging/qwen4_install.sh", cwd);
      FILE *qf = fopen(qsh, "r");
      while (qf && fgets(l, sizeof l, qf)) if (sscanf(l, "BASE_REPO=\"%*[^/]/%255[^\"]\"", qbn) == 1) break;
      if (qf) fclose(qf);
      CHECKM(qbn[0], "BASE_REPO in %s", qsh);
      snprintf(p, sizeof p, "%s/scripts/qwen4_install.sh", d); unlink(p); CHECKM(symlink(qsh, p) == 0, "qwen4_install.sh symlink");
      snprintf(p, sizeof p, "%s/hf", d); mkdir(p, 0700);
      const char *dirs[] = { "older-release", bn };
      for (int i = 0; i < 2; i++) {
          snprintf(p, sizeof p, "%s/hf/%s", d, dirs[i]); mkdir(p, 0700);
          snprintf(p, sizeof p, "%s/hf/%s/model-00047-of-00048.safetensors", d, dirs[i]); FILE *s = fopen(p, "w"); if (s) fclose(s);
          tr_req r; memset(&r, 0, sizeof r); snprintf(r.method, sizeof r.method, "GET"); snprintf(r.path, sizeof r.path, "/api/models/list");
          out.len = 0; const int rc = tr_models_api(&r, &out, 0, 18000);
          if (i == 0) snprintf(want, sizeof want, "\"engram_hint\":\"\""); else snprintf(want, sizeof want, "\"engram_hint\":\"hf/%s\"", bn);
          CHECKM(rc == 200 && out.ptr && strstr(out.ptr, "\"repo\":\"") && strstr(out.ptr, want),   /* 有 repo = probe 真跑了, 空提示才算数 */
                 "%s with shards in hf/%s: %s", want, dirs[i], out.ptr ? strstr(out.ptr, "\"engram_hint\"") : "");
      }
      /* 本机模型列当前底座(hf_install.sh 与 qwen4_install.sh 的 BASE_REPO), 跳过 -fp-ref; 下次要装的 beta 不是这个底座也照列; 备份目录里的同名拷贝不再列一行 */
      char cur[4600], bk[4600], old[4600], qcur[4600], qref[4600], cs[4700], k[700], qk[700];
      snprintf(cur, sizeof cur, "%s/gguf/m/%s-q4.gguf", d, bn); snprintf(old, sizeof old, "%s/gguf/m/older-base-q4.gguf", d);
      snprintf(qcur, sizeof qcur, "%s/gguf/m/%s-1bit.gguf", d, qbn); snprintf(qref, sizeof qref, "%s/gguf/m/%s-fp-ref.gguf", d, qbn);
      snprintf(p, sizeof p, "%s/gguf/m/bk", d); mkdir(p, 0700); snprintf(bk, sizeof bk, "%s/gguf/m/bk/%s-q4.gguf", d, bn);
      CHECKM(sparse(cur) && sparse(old) && sparse(bk) && sparse(qcur) && sparse(qref), "base fixtures");
      snprintf(cs, sizeof cs, "%s/gguf/m/%s-q4-grrb", d, bn); mkdir(cs, 0700);
      { char m[4800]; snprintf(m, sizeof m, "%s/manifest.txt", cs); FILE *s = fopen(m, "w"); if (s) { fputs("x\n", s); fclose(s); } }
      tr_req r; memset(&r, 0, sizeof r); snprintf(r.method, sizeof r.method, "GET"); snprintf(r.path, sizeof r.path, "/api/models/list");
      out.len = 0; const int rc = tr_models_api(&r, &out, 0, 18000);
      snprintf(k, sizeof k, "\"path\":\"gguf/m/%s-q4.gguf\"", bn);
      snprintf(qk, sizeof qk, "\"path\":\"gguf/m/%s-1bit.gguf\"", qbn);
      const char *loc = out.ptr ? strstr(out.ptr, "\"local\":") : NULL;
      const char *hubs = out.ptr ? strstr(out.ptr, "\"hubs\":[") : NULL;
      CHECKM(rc == 200 && loc && strstr(loc, k) && strstr(loc, qk), "current bases listed: %s", loc);
      CHECKM(loc && !strstr(loc, "older-base") && !strstr(loc, "-fp-ref.") && !strstr(loc, "gguf/m/bk/"), "older base, fp-ref and backup copy hidden: %s", loc);
      CHECKM(loc && strstr(loc, "\"path\":\"gguf/m/beta.gguf\""), "picked model of another base still listed: %s", loc);
      CHECKM(hubs && strstr(hubs, "\"id\":\"deepseek-v41\"") && strstr(hubs, "\"id\":\"qwen4-35b\""), "hubs list includes both models: %s", hubs ? hubs : "");
      { char egd[4600], eg_q4[4600], eg_ds4[4600], gq4[4600], gds4[4600];
        snprintf(egd, sizeof egd, "%s/gguf/deepseek-engram", d); mkdir(egd, 0700);
        snprintf(gq4, sizeof gq4, "%s/gguf/qwen4/Qwen4-35B-A3B-1bit.gguf", d);
        snprintf(gds4, sizeof gds4, "%s/gguf/v41/DeepSeek-V4.1-Flash-1214-vq8sh14-q4k-mtpnative.gguf", d);
        tr_engram_of(gq4, eg_q4, sizeof eg_q4);
        tr_engram_of(gds4, eg_ds4, sizeof eg_ds4);
        CHECKM(eg_q4[0] == 0, "tr_engram_of skips deepseek-engram for qwen4: %s", eg_q4);
        CHECKM(!strcmp(eg_ds4, egd), "tr_engram_of resolves deepseek-engram for ds4: %s", eg_ds4);
        rmdir(egd); }
      unlink(cur); unlink(old); unlink(bk); unlink(qcur); unlink(qref); }

    /* 选轮的 wt2 教师锚按装着的 GGUF 选(model_train_pick.c tr_wt2_teacher): 最长的底座名前缀胜, 名字后面必须紧跟 '-' 或 '.', 都不对上用不带后缀的 */
    { const char *tf[] = { "teacher_g7_wt2_n512.bin", "teacher_g7_wt2_n512_Base-X.bin", "teacher_g7_wt2_n512_Base-X-1017.bin", "log_teacher_g7_wt2_n512_Base-X-1017-q.txt" };
      char p[4600], got[4800];
      snprintf(p, sizeof p, "%s/gguf/v41judge", d); mkdir(p, 0700);
      for (int i = 0; i < 4; i++) { snprintf(p, sizeof p, "%s/gguf/v41judge/%s", d, tf[i]); FILE *s = fopen(p, "w"); if (s) fclose(s); }
      const char *cases[][2] = { { "/x/gguf/v41/Base-X-1017-vq8-q4k.gguf", "teacher_g7_wt2_n512_Base-X-1017.bin" },
                                 { "/x/gguf/v41/Base-X-vq8-q4k.gguf", "teacher_g7_wt2_n512_Base-X.bin" },
                                 { "Base-X-10170-q.gguf", "teacher_g7_wt2_n512_Base-X.bin" },   /* Base-X-1017 后面跟的是 '0', 不算 */
                                 { "/x/Other-q4.gguf", "teacher_g7_wt2_n512.bin" } };
      for (int i = 0; i < 4; i++) {
          tr_wt2_teacher(cases[i][0], got, sizeof got);
          const char *bn = strrchr(got, '/');
          CHECKM(bn && !strcmp(bn + 1, cases[i][1]) && !strncmp(got, d, strlen(d)), "wt2 teacher for %s: %s (want %s)", cases[i][0], got, cases[i][1]);
      }
      for (int i = 0; i < 4; i++) { snprintf(p, sizeof p, "%s/gguf/v41judge/%s", d, tf[i]); unlink(p); } }

    /* 校准叠加件 ④(--posttrain-cal): 发现(直接包 & pick.txt 选轮包 & 忽略无权重空目录)、serve_pick 读写、/api/models/list 与 /api/models/plugins 校验 */
    { tr_live_t live_save = tr_live;
      char p[4600], sc1[4600], sc2[4600], pt_run[4600], pt_ck[4600], cal_dir[4600], cal_run[4600], cal_ck[4600], cal_emp[4600], cal_bad[4600], err[256] = "";
      snprintf(sc1, sizeof sc1, "%s/gguf/m/beta-grrb", d); mk_dir_p(sc1);
      snprintf(p, sizeof p, "%s/gr_L00.bin", sc1); write_str(p, "grtest");
      snprintf(sc2, sizeof sc2, "%s/gguf/m/beta-grrb2", d); mk_dir_p(sc2);
      snprintf(p, sizeof p, "%s/gr_L00.bin", sc2); write_str(p, "other");
      unsigned cnt1 = 0, cnt2 = 0; char fnv1[40], fnv2[40];
      snprintf(fnv1, sizeof fnv1, "%016llx %u\n", (unsigned long long)ds4_gr_dir_fnv(sc1, 64, &cnt1), cnt1);
      snprintf(fnv2, sizeof fnv2, "%016llx %u\n", (unsigned long long)ds4_gr_dir_fnv(sc2, 64, &cnt2), cnt2);

      snprintf(pt_run, sizeof pt_run, "%s/gguf/v41/posttrain/kd-demo", d); snprintf(pt_ck, sizeof pt_ck, "%s/ckpt_e01", pt_run); mk_dir_p(pt_ck);
      snprintf(p, sizeof p, "%s/pick.txt", pt_run); write_str(p, "ckpt_e01\n");
      snprintf(p, sizeof p, "%s/base.fnv", pt_ck); write_str(p, fnv1);
      snprintf(p, sizeof p, "%s/amp_L00.bin", pt_ck); write_str(p, "x");

      snprintf(cal_dir, sizeof cal_dir, "%s/gguf/v41/posttrain_cal/cal-direct", d); mk_dir_p(cal_dir);
      snprintf(p, sizeof p, "%s/base.fnv", cal_dir); write_str(p, fnv1);
      snprintf(p, sizeof p, "%s/amp_L00.bin", cal_dir); write_str(p, "x");

      snprintf(cal_run, sizeof cal_run, "%s/gguf/v41/posttrain_cal/cal-run", d); snprintf(cal_ck, sizeof cal_ck, "%s/ckpt_e01", cal_run); mk_dir_p(cal_ck);
      snprintf(p, sizeof p, "%s/pick.txt", cal_run); write_str(p, "ckpt_e01\n");
      snprintf(p, sizeof p, "%s/base.fnv", cal_ck); write_str(p, fnv1);
      snprintf(p, sizeof p, "%s/amp_L00.bin", cal_ck); write_str(p, "x");

      snprintf(cal_emp, sizeof cal_emp, "%s/gguf/v41/posttrain_cal/cal-empty", d); mk_dir_p(cal_emp);
      snprintf(p, sizeof p, "%s/base.fnv", cal_emp); write_str(p, fnv1);

      snprintf(cal_bad, sizeof cal_bad, "%s/gguf/v41/posttrain_cal/cal-wrong", d); mk_dir_p(cal_bad);
      snprintf(p, sizeof p, "%s/base.fnv", cal_bad); write_str(p, fnv2);
      snprintf(p, sizeof p, "%s/amp_L00.bin", cal_bad); write_str(p, "x");

      /* serve_pick.txt 往返: 全四项 / 仅校准 / 无 */
      char rg[512], rz[512], rp[512], rc_[512];
      CHECKM(tr_pick_write(b, sc1, pt_ck, cal_dir, err, sizeof err), "pick_write 4: %s", err);
      tr_pick_read_all(rg, sizeof rg, rz, sizeof rz, rp, sizeof rp, rc_, sizeof rc_);
      CHECKM(!strcmp(rg, b) && !strcmp(rz, sc1) && !strcmp(rp, pt_ck) && !strcmp(rc_, cal_dir), "pick round-trip 4");
      CHECKM(tr_pick_write(b, NULL, NULL, cal_dir, err, sizeof err), "pick_write cal-only: %s", err);
      tr_pick_read_all(rg, sizeof rg, rz, sizeof rz, rp, sizeof rp, rc_, sizeof rc_);
      CHECKM(!strcmp(rz, "none") && !rp[0] && !strcmp(rc_, cal_dir), "pick round-trip cal-only");
      CHECKM(tr_pick_write(b, NULL, NULL, NULL, err, sizeof err), "pick_write bare");
      tr_pick_read_all(rg, sizeof rg, rz, sizeof rz, rp, sizeof rp, rc_, sizeof rc_);
      CHECKM(!strcmp(rz, "none") && !rp[0] && !rc_[0], "pick round-trip bare");

      /* /api/models/list?hub=0 发现与 loaded/pick 输出 */
      CHECKM(tr_pick_write(b, sc1, pt_ck, cal_dir, err, sizeof err), "pick_write restore");
      snprintf(l_amp, sizeof l_amp, "%s", sc1); snprintf(l_pt, sizeof l_pt, "%s", pt_ck); snprintf(l_cal, sizeof l_cal, "%s", cal_dir);
      tr_live.gguf = "gguf/m/beta.gguf"; tr_live.request = mock_req; tr_live.status = mock_status;
      { tr_req r; memset(&r, 0, sizeof r); snprintf(r.method, sizeof r.method, "GET");
        snprintf(r.path, sizeof r.path, "/api/models/list"); snprintf(r.query, sizeof r.query, "hub=0");
        out.len = 0; const int rc = tr_models_api(&r, &out, 1, 18000);
        const char *ptp = out.ptr ? strstr(out.ptr, "\"posttrains\":[") : NULL;
        const char *cp = out.ptr ? strstr(out.ptr, "\"cal_posttrains\":[") : NULL;
        CHECKM(rc == 200 && ptp && strstr(ptp, "kd-demo/ckpt_e01"),
               "posttrains listed cleanly: %s", out.ptr ? out.ptr : "");
        CHECKM(rc == 200 && cp && strstr(cp, "cal-direct") && strstr(cp, "cal-run/ckpt_e01") && !strstr(cp, "cal-empty"),
               "cal_posttrains listed cleanly: %s", out.ptr ? out.ptr : "");
        CHECKM(out.ptr && strstr(out.ptr, "\"posttrain_cal\":\"gguf/v41/posttrain_cal/cal-direct\""),
               "loaded/pick posttrain_cal emitted: %s", out.ptr ? out.ptr : ""); }

      /* tr_best_cal_for 与 tr_best_bundled_pt: 工作台默认选用匹配的 ③/④, 跳过无权重空目录与指纹不匹配包 */
      { char fnv1_trim[40], best_cal[TR_PATH + 600];
        snprintf(fnv1_trim, sizeof fnv1_trim, "%s", fnv1);
        fnv1_trim[strcspn(fnv1_trim, "\n")] = 0;
        CHECKM(tr_best_cal_for(fnv1_trim, best_cal, sizeof best_cal) &&
               (!strcmp(best_cal, cal_dir) || !strcmp(best_cal, cal_ck)),
               "tr_best_cal_for picks valid matching cal: %s", best_cal);
        CHECKM(!tr_best_cal_for("deadbeefdeadbeef 9", best_cal, sizeof best_cal) && !best_cal[0],
               "tr_best_cal_for rejects unmatched fnv");

        char pt1214[4600], cal1214[4600], out_pt[TR_PATH * 2 + 8];
        snprintf(pt1214, sizeof pt1214, "%s/gguf/m/posttrain-restore-20261215", d); mk_dir_p(pt1214);
        snprintf(p, sizeof p, "%s/base.fnv", pt1214); write_str(p, fnv1);
        snprintf(p, sizeof p, "%s/amp_L00.bin", pt1214); write_str(p, "x");
        snprintf(cal1214, sizeof cal1214, "%s/gguf/m/posttrain-cal-20261215", d); mk_dir_p(cal1214);
        snprintf(p, sizeof p, "%s/base.fnv", cal1214); write_str(p, fnv1);
        snprintf(p, sizeof p, "%s/amp_L00.bin", cal1214); write_str(p, "x");
        CHECKM(tr_best_bundled_pt(b, "posttrain-restore", fnv1_trim, out_pt, sizeof out_pt) &&
               !strcmp(out_pt, pt1214), "tr_best_bundled_pt finds bundled posttrain-restore: %s", out_pt);
        CHECKM(tr_best_bundled_pt(b, "posttrain-cal", fnv1_trim, out_pt, sizeof out_pt) &&
               !strcmp(out_pt, cal1214), "tr_best_bundled_pt finds bundled posttrain-cal: %s", out_pt);
        CHECKM(!tr_best_bundled_pt(b, "posttrain-restore", "deadbeefdeadbeef 9", out_pt, sizeof out_pt) && !out_pt[0],
               "tr_best_bundled_pt rejects mismatched fnv"); }

      /* /api/models/plugins 校验与向后兼容 */
      CHECKM(plug_post("{\"zchain\":\"gguf/m/beta-grrb\",\"posttrain\":\"\",\"posttrain_cal\":\"gguf/../etc\"}", &out) == 400, "cal dotdot rejected");
      CHECKM(plug_post("{\"zchain\":\"gguf/m/beta-grrb\",\"posttrain\":\"\",\"posttrain_cal\":\"/tmp/x\"}", &out) == 400, "cal non-gguf rejected");
      CHECKM(plug_post("{\"zchain\":\"gguf/m/beta-grrb\",\"posttrain\":\"\",\"posttrain_cal\":\"gguf/v41/posttrain_cal/cal-wrong\"}", &out) == 400, "cal fnv mismatch rejected");
      CHECKM(plug_post("{\"zchain\":\"gguf/m/beta-grrb\",\"posttrain\":\"\",\"posttrain_cal\":\"gguf/v41/posttrain_cal/cal-empty\"}", &out) == 400, "cal missing weights rejected");
      l_pt[0] = 0; l_cal[0] = 0;
      CHECKM(plug_post("{\"zchain\":\"gguf/m/beta-grrb\",\"posttrain\":\"gguf/v41/posttrain/kd-demo/ckpt_e01\",\"posttrain_cal\":\"gguf/v41/posttrain_cal/cal-direct\"}", &out) == 200, "switch all 3 ok: %s", out.ptr);
      CHECKM(!strcmp(m_amp, sc1) && !strcmp(m_pt, pt_ck) && !strcmp(m_cal, cal_dir), "mock request received all 3");
      snprintf(l_pt, sizeof l_pt, "%s", pt_ck); snprintf(l_cal, sizeof l_cal, "%s", cal_dir);
      CHECKM(plug_post("{\"zchain\":\"gguf/m/beta-grrb\",\"posttrain\":\"\"}", &out) == 200 && !strcmp(m_cal, cal_dir), "omitted cal preserved on same sidecar");
      CHECKM(plug_post("{\"zchain\":\"gguf/m/beta-grrb2\",\"posttrain\":\"\"}", &out) == 200 && !m_cal[0], "omitted cal cleared on sidecar change");
      CHECKM(plug_post("{\"zchain\":\"gguf/m/beta-grrb\",\"posttrain\":\"\",\"posttrain_cal\":\"\"}", &out) == 200 && !m_cal[0], "explicit empty cal detaches");
      tr_live = live_save; }

    {
        char ui_logs[4600], log_ds4[4800], log_q4[4800];
        snprintf(ui_logs, sizeof ui_logs, "%s/gguf/v41/posttrain/ui_logs", d);
        mk_dir_p(ui_logs);
        snprintf(log_ds4, sizeof log_ds4, "%s/hub_ds4_20261218_120000.log", ui_logs);
        snprintf(log_q4, sizeof log_q4, "%s/hub_qwen4_20261218_120001.log", ui_logs);
        write_str(log_ds4, "[youngai] ERROR: need 236 GB more free space\n");
        write_str(log_q4, "[youngai] disk ok: 23 GB remaining\n");
        tr_req r; memset(&r, 0, sizeof r);
        snprintf(r.method, sizeof r.method, "GET");
        snprintf(r.path, sizeof r.path, "/api/models/list");
        out.len = 0;
        const int rc = tr_models_api(&r, &out, 0, 18000);
        const char *ds_obj = out.ptr ? strstr(out.ptr, "\"id\":\"deepseek-v41\"") : NULL;
        const char *q4_obj = out.ptr ? strstr(out.ptr, "\"id\":\"qwen4-35b\"") : NULL;
        const char *ds_log = ds_obj ? strstr(ds_obj, "\"log\":\"") : NULL;
        const char *q4_log = q4_obj ? strstr(q4_obj, "\"log\":\"") : NULL;
        const char *hubs_end = q4_log ? strstr(q4_log, "],") : NULL;
        const char *q4_bad = q4_log ? strstr(q4_log, "need 236 GB") : NULL;
        const char *q4_ok = q4_log ? strstr(q4_log, "disk ok") : NULL;
        CHECKM(rc == 200 && ds_obj && q4_obj && ds_obj < q4_obj && ds_log && ds_log < q4_obj && q4_log && hubs_end,
               "hubs carry separate per-model log fields");
        CHECKM(ds_log && strstr(ds_log, "need 236 GB") && strstr(ds_log, "need 236 GB") < q4_obj,
               "deepseek hub log keeps its own error");
        CHECKM(q4_ok && q4_ok < hubs_end && (!q4_bad || q4_bad > hubs_end),
               "qwen4 hub log isolated from deepseek error: %s", q4_log ? q4_log : "");
        unlink(log_ds4);
        unlink(log_q4);
    }

    {
        bool ds4 = false, q4 = false;
        tr_proc_match_dl_cmd("bash '/a/b/hf_install.sh' probe --dir '/a/b/gguf/hub'", &ds4, &q4);
        CHECKM(!ds4 && !q4, "hf probe is not active download");
        ds4 = false; q4 = false;
        tr_proc_match_dl_cmd("bash '/a/b/qwen4_install.sh' probe --dir '/a/b/gguf/hub-qwen4'", &ds4, &q4);
        CHECKM(!ds4 && !q4, "qwen4 probe is not active download");
        ds4 = false; q4 = false;
        tr_proc_match_dl_cmd("bash /Users/u/Application Support/Young/scripts/qwen4_install.sh download --dir /x/gguf/hub-qwen4", &ds4, &q4);
        CHECKM(!ds4 && q4, "qwen4 download matches only qwen4");
        ds4 = false; q4 = false;
        tr_proc_match_dl_cmd("bash /x/scripts/hf_install.sh download --dir /x/gguf/hub", &ds4, &q4);
        CHECKM(ds4 && !q4, "hf download matches only ds4");
        ds4 = false; q4 = false;
        tr_proc_match_dl_cmd("tail -f hf_install.sh download", &ds4, &q4);
        CHECKM(!ds4 && !q4, "tail cmd does not match download");
        CHECKM(tr_server_port_from_cmd("/path/ds4-server --metal -m x.gguf --host 127.0.0.1 --port 8001") == 8001,
               "tr_server_port_from_cmd parses --port");
        CHECKM(tr_server_port_from_cmd("ds4-server -p 18001") == 18001,
               "tr_server_port_from_cmd parses -p");
        CHECKM(tr_server_port_from_cmd("tail -f ds4-server.log --port 8001") == 0,
               "tr_server_port_from_cmd ignores non-ds4-server cmd");
        CHECKM(tr_server_port_from_cmd("ds4-server --port bad") == 0,
               "tr_server_port_from_cmd rejects bad port");
    }
    {
        long dfree = -1, dtot = -1;
        tr_disk_info(d, &dfree, &dtot);
        CHECKM(dfree >= 0 && dtot > 0, "tr_disk_info reports disk space (%ld / %ld MB)", dfree, dtot);
        tr_req lr; memset(&lr, 0, sizeof lr);
        snprintf(lr.method, sizeof lr.method, "GET");
        snprintf(lr.path, sizeof lr.path, "/api/models/list");
        snprintf(lr.query, sizeof lr.query, "hub=0");
        out.len = 0;
        CHECKM(tr_models_api(&lr, &out, 0, 18000) == 200 && out.ptr && strstr(out.ptr, "\"disk_free_mb\":") && strstr(out.ptr, "\"model_dir\":") && strstr(out.ptr, "\"gpu_unified\":"),
               "models list emits hardware & disk info");

        char hq[4600], hm[4600], hg[4600], hpk[4600], hpt[4600];
        snprintf(hq, sizeof hq, "%s/gguf/hub-qwen4", d); mk_dir_p(hq);
        snprintf(hm, sizeof hm, "%s/model", hq); mk_dir_p(hm);
        snprintf(hg, sizeof hg, "%s/Qwen4-35B-A3B-1bit.gguf", hm);
        snprintf(hpt, sizeof hpt, "%s/Qwen4-35B-A3B-1bit.gguf.partdownload", hm);
        CHECKM(sparse(hg), "hub qwen4 sparse fixture");
        write_str(hpt, "part");
        snprintf(hpk, sizeof hpk, "%s/gguf/serve_pick.txt", d);
        { FILE *f = fopen(hpk, "w"); if (f) { fprintf(f, "%s\nnone\n", hg); fclose(f); } }
        CHECKM(del("{\"gguf\":\"gguf/hub-qwen4/model/Qwen4-35B-A3B-1bit.gguf\"}", 0, &out) == 409,
               "delete picked without force still returns 409");
        CHECKM(del("{\"gguf\":\"gguf/hub-qwen4/model/Qwen4-35B-A3B-1bit.gguf\",\"force\":true,\"clean_hub\":true}", 0, &out) == 200,
               "force + clean_hub delete removes picked hub model: %s", out.ptr ? out.ptr : "");
        CHECKM(!exists(hg) && !exists(hpt) && !exists(hpk), "force + clean_hub cleared gguf, partdownload, and serve_pick.txt");
    }

    /* 后训练结果列表、训练名称(meta.json)与"一个基座模型只能启用一个后训练结果"互斥 */
    {
        tr_live_t live_save = tr_live;
        char qg[4600], scb[4600], p[4800], b1[4600], b2[4600], q1[4600], q2[4600], bad[4600];
        snprintf(qg, sizeof qg, "%s/gguf/m/qwen.gguf", d); CHECKM(sparse(qg), "qwen sparse");
        snprintf(scb, sizeof scb, "%s/gguf/m/beta-grrb", d); mk_dir_p(scb);
        snprintf(p, sizeof p, "%s/gr_L00.bin", scb); write_str(p, "grtest");
        unsigned cntb = 0; char fnvb[40], bare[40];
        snprintf(fnvb, sizeof fnvb, "%016llx %u\n", (unsigned long long)ds4_gr_dir_fnv(scb, 64, &cntb), cntb);
        tr_bare_fnv(bare, sizeof bare); strcat(bare, "\n");
        const struct { char *dir; const char *run, *title, *gg, *zc, *fnv; } rs[] = {
            { b1, "kd-b1", "训练-20261220200001", "gguf/m/beta.gguf", "gguf/m/beta-grrb", fnvb },
            { b2, "kd-b2", "训练-20261220200002", "gguf/m/beta.gguf", "gguf/m/beta-grrb", fnvb },
            { q1, "kd-q1", "训练-20261220200003", "gguf/m/qwen.gguf", "", bare },
            { q2, "kd-q2", "训练-20261220200004", "gguf/m/qwen.gguf", "", bare },
            { bad, "kd-bad", "训练-缺失模型", "gguf/m/missing.gguf", "", bare },
        };
        for (int i = 0; i < 5; i++) {
            snprintf(rs[i].dir, 4600, "%s/gguf/v41/posttrain/%s", d, rs[i].run);
            snprintf(p, sizeof p, "%s/ckpt_e01", rs[i].dir); mk_dir_p(p);
            snprintf(p, sizeof p, "%s/pick.txt", rs[i].dir); write_str(p, "ckpt_e01\n");
            snprintf(p, sizeof p, "%s/ckpt_e01/base.fnv", rs[i].dir); write_str(p, rs[i].fnv);
            snprintf(p, sizeof p, "%s/ptrain.cfg", rs[i].dir); write_str(p, "data=quant/data/posttrain/a.jsonl\nepochs=1\n");
            CHECKM(tr_meta_write(rs[i].dir, rs[i].title, rs[i].gg, rs[i].zc, 1797769900 + i), "meta_write %s", rs[i].run);
        }
        tr_run_meta rm; tr_meta_read(b1, &rm);
        CHECKM(!strcmp(rm.title, "训练-20261220200001") && !strcmp(rm.gguf, "gguf/m/beta.gguf"), "meta_read roundtrip");
        CHECKM(tr_valid_title("训练-20261220203143") && !tr_valid_title("bad\nname"), "tr_valid_title");
        CHECKM(tr_call("GET", "/api/train/runs", NULL, 0, &out) == 200 && out.ptr && strstr(out.ptr, "\"title\":\"训练-20261220200001\""), "runs exposes title");
        CHECKM(tr_call("POST", "/api/train/start", "{\"data\":\"quant/data/posttrain/a.jsonl\",\"title\":\"x\\ny\"}", 0, &out) == 400, "start rejects bad title");
        CHECKM(tr_call("POST", "/api/train/start", "{\"gguf\":\"gguf/m/nope.gguf\",\"data\":\"quant/data/posttrain/a.jsonl\"}", 0, &out) == 400, "start rejects missing gguf");
        CHECKM(tr_call("POST", "/api/train/start", "{\"gguf\":\"gguf/../etc/passwd.gguf\",\"data\":\"quant/data/posttrain/a.jsonl\"}", 0, &out) == 400, "start rejects dotdot gguf");
        CHECKM(tr_call("POST", "/api/train/start", "{\"gguf\":\"gguf/m/alias.gguf\",\"data\":\"quant/data/posttrain/a.jsonl\"}", 0, &out) == 400, "start rejects symlink gguf");

        char err[256] = "", rg[512], rz[512], rp[512], rc_[512], act_z[TR_PATH * 2 + 8] = "none", act_p[TR_PATH * 2 + 8] = "";
        CHECKM(tr_pick_write(b, scb, NULL, NULL, err, sizeof err), "pick beta bare");
        CHECKM(tr_call("POST", "/api/train/results/toggle", "{\"path\":\"gguf/v41/posttrain/kd-b1/ckpt_e01\",\"enabled\":true}", 0, &out) == 200 && strstr(out.ptr, "\"ok\":true"), "enable b1: %s", out.ptr);
        tr_pick_read_all(rg, sizeof rg, rz, sizeof rz, rp, sizeof rp, rc_, sizeof rc_);
        CHECKM(strstr(rp, "kd-b1/ckpt_e01"), "serve_pick updated to b1: %s", rp);
        CHECKM(tr_call("POST", "/api/train/results/toggle", "{\"path\":\"gguf/v41/posttrain/kd-b2/ckpt_e01\",\"enabled\":true}", 0, &out) == 200 && strstr(out.ptr, "\"replaced_title\":\"训练-20261220200001\""), "enable b2 replaces b1: %s", out.ptr);
        CHECKM(tr_call("POST", "/api/train/results/toggle", "{\"path\":\"gguf/v41/posttrain/kd-q1/ckpt_e01\",\"enabled\":true}", 0, &out) == 200 && strstr(out.ptr, "\"replaced\":\"\""), "enable q1 independent of beta: %s", out.ptr);
        CHECKM(tr_call("POST", "/api/train/results/toggle", "{\"path\":\"gguf/v41/posttrain/kd-q2/ckpt_e01\",\"enabled\":true}", 0, &out) == 200 && strstr(out.ptr, "\"replaced_title\":\"训练-20261220200003\""), "enable q2 replaces q1: %s", out.ptr);
        CHECKM(tr_resolve_active_pt(b, true, act_z, sizeof act_z, act_p, sizeof act_p) && strstr(act_p, "kd-b2/ckpt_e01"), "resolve_active_pt beta -> b2");
        CHECKM(tr_resolve_active_pt(qg, true, act_z, sizeof act_z, act_p, sizeof act_p) && strstr(act_p, "kd-q2/ckpt_e01") && !strcmp(act_z, "none"), "resolve_active_pt qwen -> q2");
        CHECKM(tr_call("GET", "/api/train/results", NULL, 0, &out) == 200 && out.ptr, "GET /api/train/results ok");
        const char *pb1 = strstr(out.ptr, "\"run\":\"kd-b1\""), *pb2 = strstr(out.ptr, "\"run\":\"kd-b2\"");
        const char *pq1 = strstr(out.ptr, "\"run\":\"kd-q1\""), *pq2 = strstr(out.ptr, "\"run\":\"kd-q2\"");
        CHECKM(pb1 && pb2 && pq1 && pq2, "all 4 results listed");
        CHECKM(strstr(pb1, "\"enabled\":false") < strstr(pb1, "\"has_run\":") && strstr(pb2, "\"enabled\":true") < strstr(pb2, "\"has_run\":"), "beta has only b2 enabled");
        CHECKM(strstr(pq1, "\"enabled\":false") < strstr(pq1, "\"has_run\":") && strstr(pq2, "\"enabled\":true") < strstr(pq2, "\"has_run\":"), "qwen has only q2 enabled");
        CHECKM(tr_call("POST", "/api/train/results/toggle", "{\"path\":\"gguf/v41/posttrain/kd-bad/ckpt_e01\",\"enabled\":true}", 0, &out) == 400, "missing model cannot enable");
        CHECKM(tr_call("POST", "/api/train/results/toggle", "{\"path\":\"gguf/v41/posttrain/../etc\",\"enabled\":true}", 0, &out) == 400, "dotdot path rejected");
        CHECKM(tr_call("POST", "/api/train/results/toggle", "{\"path\":\"gguf/v41/posttrain/kd-b2/ckpt_e01\",\"enabled\":false}", 0, &out) == 200, "disable b2 ok");
        tr_pick_read_all(rg, sizeof rg, rz, sizeof rz, rp, sizeof rp, rc_, sizeof rc_);
        CHECKM(!rp[0], "serve_pick posttrain cleared on disable: %s", rp);

        /* 运行态热切: 同模型走 tr_live.request, 另一模型只落盘 active_results.json 不打扰运行中模型 */
        snprintf(l_amp, sizeof l_amp, "%s", scb); snprintf(l_pt, sizeof l_pt, "%s/ckpt_e01", b1); l_cal[0] = 0; m_pt[0] = 0;
        tr_live.gguf = "gguf/m/beta.gguf"; tr_live.request = mock_req; tr_live.status = mock_status;
        CHECKM(tr_call("POST", "/api/train/results/toggle", "{\"path\":\"gguf/v41/posttrain/kd-b2/ckpt_e01\",\"enabled\":true}", 1, &out) == 200 && strstr(out.ptr, "\"applied_live\":true") && strstr(out.ptr, "\"replaced_title\":\"训练-20261220200001\"") && strstr(m_pt, "kd-b2/ckpt_e01"), "live switch b1 -> b2: %s", out.ptr);
        m_pt[0] = 0;
        CHECKM(tr_call("POST", "/api/train/results/toggle", "{\"path\":\"gguf/v41/posttrain/kd-q1/ckpt_e01\",\"enabled\":true}", 1, &out) == 200 && strstr(out.ptr, "\"applied_live\":false") && !m_pt[0], "other model toggle while live does not touch live engine");
        snprintf(l_pt, sizeof l_pt, "%s/ckpt_e01", b2);
        CHECKM(tr_call("POST", "/api/train/results/toggle", "{\"path\":\"gguf/v41/posttrain/kd-b2/ckpt_e01\",\"enabled\":false}", 1, &out) == 200 && strstr(out.ptr, "\"applied_live\":true") && !m_pt[0], "live disable b2 clears posttrain");
        tr_live = live_save;
        unlink(qg);
    }
    /* 语音识别模型(moonshine-tiny-zh / moonshine-tiny, model_asr.c)按需下载探测/校验/切换/卸载/删除 */
    {
        char ad_zh[4600], ad_en[4600], fp[4700], ready[TR_PATH + 300] = "";
        tr_req lr; memset(&lr, 0, sizeof lr);
        snprintf(lr.method, sizeof lr.method, "GET"); snprintf(lr.path, sizeof lr.path, "/api/models/list"); snprintf(lr.query, sizeof lr.query, "hub=0");
        snprintf(ad_zh, sizeof ad_zh, "%s/gguf/asr/moonshine-tiny-zh", d);
        snprintf(ad_en, sizeof ad_en, "%s/gguf/asr/moonshine-tiny", d);
        CHECKM(!tr_asr_ready_dir(ready, sizeof ready), "asr absent initially");
        out.len = 0; CHECKM(tr_models_api(&lr, &out, 0, 18000) == 200 && out.ptr && strstr(out.ptr, "\"moonshine-tiny-zh\"") && strstr(out.ptr, "\"moonshine-tiny\"") && strstr(out.ptr, "\"installed\":false"), "list?hub=0 emits zh+en asr absent: %s", out.ptr ? out.ptr : "");
        CHECKM(tr_call("POST", "/api/models/download", "{\"model\":\"moonshine-tiny\",\"endpoint\":\"http://bad.example\"}", 0, &out) == 400, "asr bad endpoint rejected: %s", out.ptr);
        CHECKM(tr_call("POST", "/api/models/download", "{\"model\":\"moonshine-tiny-zh\"}", 1, &out) == 409, "asr download refused on serving child");
        CHECKM(tr_call("POST", "/api/models/cancel", "{\"model\":\"moonshine-tiny\"}", 0, &out) == 409, "asr cancel when idle returns 409");
        CHECKM(tr_call("POST", "/api/models/asr/unload", "{}", 0, &out) == 409, "asr unload refused on main process");
        CHECKM(tr_call("POST", "/api/models/asr/use", "{\"model\":\"moonshine-tiny\"}", 0, &out) == 400, "asr use missing model returns 400");
        mk_dir_p(ad_zh);
        snprintf(fp, sizeof fp, "%s/model.safetensors.partdownload", ad_zh); write_str(fp, "1234567890");
        CHECKM(!tr_asr_ready_dir(ready, sizeof ready), "partial partdownload not ready");
        out.len = 0; CHECKM(tr_models_api(&lr, &out, 0, 18000) == 200 && out.ptr && strstr(out.ptr, "\"have\":10"), "partdownload bytes counted: %s", out.ptr);
        unlink(fp);
        static const char *const req_f[] = { "config.json", "preprocessor_config.json", "tokenizer.json", "model.safetensors" };
        for (int i = 0; i < 4; i++) { snprintf(fp, sizeof fp, "%s/%s", ad_zh, req_f[i]); write_str(fp, "ok"); }
        mk_dir_p(ad_en);
        for (int i = 0; i < 4; i++) { snprintf(fp, sizeof fp, "%s/%s", ad_en, req_f[i]); write_str(fp, "ok"); }
        CHECKM(tr_asr_ready_dir(ready, sizeof ready) && strstr(ready, "moonshine-tiny-zh"), "asr defaults to zh when both installed");
        CHECKM(tr_call("POST", "/api/models/asr/use", "{\"model\":\"moonshine-tiny\"}", 0, &out) == 200, "switch active asr to en ok: %s", out.ptr);
        CHECKM(tr_asr_ready_dir(ready, sizeof ready) && !strcmp(ready + strlen(ready) - 14, "moonshine-tiny"), "asr ready_dir follows .active en: %s", ready);
        tr_live_t save_l = tr_live; m_asr_loaded = true; snprintf(m_asr_id, sizeof m_asr_id, "moonshine-tiny");
        tr_live.asr_loaded = mock_asr_loaded; tr_live.asr_loaded_id = mock_asr_loaded_id; tr_live.asr_unload = mock_asr_unload;
        out.len = 0; CHECKM(tr_models_api(&lr, &out, 1, 18000) == 200 && out.ptr && strstr(out.ptr, "\"active\":\"moonshine-tiny\"") && strstr(out.ptr, "\"loaded_id\":\"moonshine-tiny\""), "asr en active+loaded reported: %s", out.ptr);
        CHECKM(tr_call("POST", "/api/models/asr/unload", "{}", 1, &out) == 200 && !m_asr_loaded, "asr unload hook invoked on serving child");
        tr_live = save_l;
        CHECKM(tr_call("POST", "/api/models/download", "{\"model\":\"moonshine-tiny\"}", 0, &out) == 409, "asr en already installed rejected");
        CHECKM(tr_call("POST", "/api/models/delete", "{\"model\":\"moonshine-tiny\"}", 0, &out) == 200, "asr delete en ok: %s", out.ptr);
        CHECKM(tr_asr_ready_dir(ready, sizeof ready) && strstr(ready, "moonshine-tiny-zh"), "deleting active en falls back to zh: %s", ready);
        CHECKM(tr_call("POST", "/api/models/delete", "{\"model\":\"moonshine-tiny-zh\"}", 0, &out) == 200 && !tr_asr_ready_dir(ready, sizeof ready), "asr delete zh ok: %s", out.ptr);
        CHECKM(tr_call("POST", "/api/models/delete", "{\"model\":\"moonshine-tiny-zh\"}", 0, &out) == 400, "second asr delete returns 400");
    }
    unlink(ln); unlink(b); unlink(pick);
    ds4_buf_free(&out);
    tr_init(root_save);
    printf("studio models: %d passed, %d failed\n", passes, fails);
    return fails;
}
