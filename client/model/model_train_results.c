/* model_train_results.c — 后训练结果列表与启用/关闭(/api/train/results, /api/train/results/toggle)。
 * 规则: 每个基座模型(按 GGUF 相对路径区分)同一时刻最多启用一个后训练结果; 启用同基座模型的新结果时自动替换原结果。
 * 若该基座模型正在运行(tr_live 在), 通过 tr_live.request 热切生效(server_plugins_apply 成功后同步落盘 serve_pick.txt 与 active_results.json);
 * 若未运行(大厅或正在跑别的模型), 直接更新 active_results.json(及匹配的 serve_pick.txt), 下次加载该模型时按它自动挂载。 */
#include "model_internal.h"
#include <dirent.h>
#include <sys/stat.h>

static bool is_dir(const char *p) { struct stat st; return stat(p, &st) == 0 && S_ISDIR(st.st_mode); }
static bool is_reg(const char *p) { struct stat st; return lstat(p, &st) == 0 && S_ISREG(st.st_mode); }
static bool ends_with(const char *s, const char *suf) { const size_t a = strlen(s), b = strlen(suf); return a >= b && !strcmp(s + a - b, suf); }

/* ---------------- 基座模型扫描与结果→模型关联 ---------------- */
typedef struct {
    char abs[TR_PATH + 600], rel[TR_PATH + 600];
    char *sc[TR_MAX_SIDECARS];
    char sc_fnv[TR_MAX_SIDECARS][40];
    int nsc;
} mdl_info;
typedef struct { mdl_info *v; int n, cap; } mdl_list;

static void mdl_list_free(mdl_list *ml) {
    for (int i = 0; i < ml->n; i++) for (int j = 0; j < ml->v[i].nsc; j++) free(ml->v[i].sc[j]);
    free(ml->v); memset(ml, 0, sizeof *ml);
}

static void mdl_add(mdl_list *ml, const char *abs) {
    if (!abs || !abs[0] || !is_reg(abs)) return;
    const char *rel = tr_rel(abs);
    for (int i = 0; i < ml->n; i++) if (!strcmp(ml->v[i].rel, rel)) return;
    if (ml->n == ml->cap) {
        mdl_info *nv = realloc(ml->v, (size_t)(ml->cap = ml->cap ? ml->cap * 2 : 8) * sizeof *nv);
        if (!nv) return;
        ml->v = nv;
    }
    mdl_info *m = &ml->v[ml->n++];
    memset(m, 0, sizeof *m);
    snprintf(m->abs, sizeof m->abs, "%s", abs);
    snprintf(m->rel, sizeof m->rel, "%s", rel);
    m->nsc = tr_list_sidecars(abs, m->sc, TR_MAX_SIDECARS);
    for (int j = 0; j < m->nsc; j++) tr_sidecar_fnv(m->sc[j], m->sc_fnv[j], sizeof m->sc_fnv[j]);
}

static void mdl_scan(mdl_list *ml, const char *dir, int depth) {
    DIR *d = opendir(dir); if (!d) return;
    struct dirent *de;
    while ((de = readdir(d))) {
        if (de->d_name[0] == '.') continue;
        const bool gg = ends_with(de->d_name, ".gguf");
#ifndef _WIN32
        if (!gg && de->d_type != DT_DIR && de->d_type != DT_UNKNOWN) continue;
#endif
        char p[TR_PATH + 600]; snprintf(p, sizeof p, "%s/%s", dir, de->d_name);
        struct stat st; if (lstat(p, &st)) continue;
        if (S_ISDIR(st.st_mode)) { if (depth > 0 && !ends_with(de->d_name, "-engine")) mdl_scan(ml, p, depth - 1); }
        else if (gg && S_ISREG(st.st_mode) && (unsigned long long)st.st_size >= TR_MODEL_MIN_BYTES && !strstr(de->d_name, "-fp-ref."))
            mdl_add(ml, p);
    }
    closedir(d);
}

static void bare_fnv_str(char out[40]) { tr_bare_fnv(out, 40); }

static bool find_sidecar_by_fnv(const mdl_info *m, const char *fnv, char *zch_rel, size_t zn) {
    for (int j = 0; j < m->nsc; j++) {
        if (!strcmp(m->sc_fnv[j], fnv)) { snprintf(zch_rel, zn, "%s", tr_rel(m->sc[j])); return true; }
    }
    return false;
}

static void resolve_model(const mdl_list *ml, const tr_run_meta *meta, const char *fnv,
                          const char *lg_rel, const char *lz_rel, const char *pg_rel, const char *pz_rel,
                          char *gguf_rel, size_t gn, char *zch_rel, size_t zn, bool *model_exists, bool *fnv_match) {
    gguf_rel[0] = zch_rel[0] = 0; *model_exists = false; *fnv_match = false;
    char bare[40]; bare_fnv_str(bare);
    const bool is_bare = !strcmp(fnv, bare);
    if (meta->gguf[0]) {
        snprintf(gguf_rel, gn, "%s", meta->gguf);
        char ga[TR_PATH * 2 + 8]; snprintf(ga, sizeof ga, "%s/%s", tr_root, meta->gguf);
        *model_exists = is_reg(ga);
        if (!*model_exists) return;
        if (is_bare) { *fnv_match = true; return; }
        if (meta->zchain[0]) {
            char za[TR_PATH * 2 + 8], fv[40]; snprintf(za, sizeof za, "%s/%s", tr_root, meta->zchain);
            if (is_dir(za) && tr_is_sidecar_dir(za)) {
                tr_sidecar_fnv(za, fv, sizeof fv);
                if (!strcmp(fv, fnv)) { snprintf(zch_rel, zn, "%s", meta->zchain); *fnv_match = true; return; }
            }
        }
        for (int i = 0; i < ml->n; i++) {
            if (!strcmp(ml->v[i].rel, meta->gguf)) {
                if (find_sidecar_by_fnv(&ml->v[i], fnv, zch_rel, zn)) *fnv_match = true;
                return;
            }
        }
        char *sc[TR_MAX_SIDECARS]; const int ns = tr_list_sidecars(ga, sc, TR_MAX_SIDECARS);
        for (int j = 0; j < ns; j++) {
            char fv[40]; tr_sidecar_fnv(sc[j], fv, sizeof fv);
            if (!*fnv_match && !strcmp(fv, fnv)) { snprintf(zch_rel, zn, "%s", tr_rel(sc[j])); *fnv_match = true; }
            free(sc[j]);
        }
        return;
    }
    if (!is_bare) {
        const char *pref[2] = { lg_rel, pg_rel };
        for (int pass = 0; pass < 3; pass++) {
            for (int i = 0; i < ml->n; i++) {
                if (pass < 2 && (!pref[pass][0] || strcmp(ml->v[i].rel, pref[pass]) != 0)) continue;
                if (find_sidecar_by_fnv(&ml->v[i], fnv, zch_rel, zn)) {
                    snprintf(gguf_rel, gn, "%s", ml->v[i].rel); *model_exists = true; *fnv_match = true; return;
                }
            }
        }
        return;
    }
    if (lg_rel[0] && !lz_rel[0]) { snprintf(gguf_rel, gn, "%s", lg_rel); *model_exists = true; *fnv_match = true; return; }
    if (pg_rel[0] && (!pz_rel[0] || !strcmp(pz_rel, "none"))) { snprintf(gguf_rel, gn, "%s", pg_rel); *model_exists = true; *fnv_match = true; return; }
    int bare_idx = -1, bare_cnt = 0;
    for (int i = 0; i < ml->n; i++) if (ml->v[i].nsc == 0) { bare_idx = i; bare_cnt++; }
    if (bare_cnt == 1) { snprintf(gguf_rel, gn, "%s", ml->v[bare_idx].rel); *model_exists = true; *fnv_match = true; }
}

bool tr_resolve_active_pt(const char *gguf_abs, bool z_auto, char *zch_abs, size_t zn, char *pt_abs, size_t pn) {
    if (pt_abs && pn) pt_abs[0] = 0;
    if (!gguf_abs || !gguf_abs[0] || !pt_abs || !pn) return false;
    char pt_rel[TR_PATH] = "", cand[TR_PATH * 2 + 8], pt_fnv[40] = "", bare[40], have[40];
    if (!tr_active_result_get(tr_rel(gguf_abs), pt_rel, sizeof pt_rel)) return false;
    snprintf(cand, sizeof cand, "%s/%s", tr_root, pt_rel);
    if (!is_dir(cand)) return false;
    tr_read_fnv_file(cand, pt_fnv, sizeof pt_fnv);
    if (!pt_fnv[0]) return false;
    bare_fnv_str(bare);
    if (z_auto && zch_abs && zn) {
        if (!strcmp(pt_fnv, bare)) snprintf(zch_abs, zn, "none");
        else {
            char *sc[TR_MAX_SIDECARS]; const int ns = tr_list_sidecars(gguf_abs, sc, TR_MAX_SIDECARS);
            for (int i = 0; i < ns; i++) {
                char fv[40]; tr_sidecar_fnv(sc[i], fv, sizeof fv);
                if (!strcmp(fv, pt_fnv)) snprintf(zch_abs, zn, "%s", sc[i]);
                free(sc[i]);
            }
        }
    }
    if (zch_abs && zch_abs[0] && strcmp(zch_abs, "none")) tr_sidecar_fnv(zch_abs, have, sizeof have);
    else snprintf(have, sizeof have, "%s", bare);
    if (strcmp(pt_fnv, have) != 0) return false;
    snprintf(pt_abs, pn, "%s", cand);
    return true;
}

/* ---------------- GET /api/train/results & POST /api/train/results/toggle ---------------- */
typedef struct {
    char run[256], pick[64], path[TR_PATH + 600], fnv[40];
    time_t mtime;
    bool has_run;
} res_ent;

static int cmp_res_desc(const void *a, const void *b) {
    const res_ent *x = a, *y = b;
    return x->mtime < y->mtime ? 1 : x->mtime > y->mtime ? -1 : strcmp(x->run, y->run);
}

static bool title_of_pt_rel(const char *pt_rel, char *out, size_t n) {
    out[0] = 0;
    const char *pfx = "gguf/v41/posttrain/";
    if (!pt_rel || strncmp(pt_rel, pfx, strlen(pfx))) return false;
    const char *r = pt_rel + strlen(pfx), *sl = strchr(r, '/');
    if (!sl || sl == r) return false;
    char run[256], rdir[TR_PATH + 300];
    snprintf(run, sizeof run, "%.*s", (int)(sl - r < 255 ? sl - r : 255), r);
    snprintf(rdir, sizeof rdir, "%s/%s", tr_ftd, run);
    tr_run_meta m; tr_meta_read(rdir, &m);
    snprintf(out, n, "%s", m.title[0] ? m.title : run);
    return true;
}

int tr_api_results(ds4_buf *out, int serving) {
    char lg[TR_PATH * 2 + 8] = "", lz[TR_PATH * 2 + 8] = "", lpt[TR_PATH * 2 + 8] = "", lcal[TR_PATH * 2 + 8] = "", serr[256] = "";
    char pg[TR_PATH * 2 + 8] = "", pz[TR_PATH * 2 + 8] = "", ppt[TR_PATH * 2 + 8] = "", pcal[TR_PATH * 2 + 8] = "";
    int pending = 0;
    tr_current_quad(lg, sizeof lg, lz, sizeof lz, lpt, sizeof lpt, lcal, sizeof lcal, &pending, serr, sizeof serr);
    tr_pick_read_all(pg, sizeof pg, pz, sizeof pz, ppt, sizeof ppt, pcal, sizeof pcal);
    const char *lg_rel = lg[0] ? tr_rel(lg) : "", *lz_rel = lz[0] ? tr_rel(lz) : "", *lpt_rel = lpt[0] ? tr_rel(lpt) : "";
    const char *pg_rel = pg[0] ? tr_rel(pg) : "", *pz_rel = (pz[0] && strcmp(pz, "none")) ? tr_rel(pz) : "", *ppt_rel = ppt[0] ? tr_rel(ppt) : "";

    mdl_list ml = {0};
    mdl_add(&ml, lg); mdl_add(&ml, pg);
    char gg[TR_PATH + 16]; snprintf(gg, sizeof gg, "%s/gguf", tr_root);
    mdl_scan(&ml, gg, 3);

    res_ent *ents = NULL; size_t n = 0;
    DIR *d = opendir(tr_ftd); struct dirent *de;
    while (d && (de = readdir(d))) {
        if (de->d_name[0] == '.' || !strcmp(de->d_name, "ui_logs")) continue;
        char dirp[TR_PATH + 300], pickp[TR_PATH + 320], cfgp[TR_PATH + 320], tgt[TR_PATH + 600], pk[64] = "", fnv[40] = "";
        struct stat st;
        snprintf(dirp, sizeof dirp, "%s/%s", tr_ftd, de->d_name);
        if (!is_dir(dirp)) continue;
        snprintf(pickp, sizeof pickp, "%s/pick.txt", dirp);
        FILE *f = stat(pickp, &st) == 0 ? fopen(pickp, "r") : NULL;
        if (!f) continue;
        if (!fgets(pk, sizeof pk, f)) pk[0] = 0;
        fclose(f); pk[strcspn(pk, "\r\n")] = 0;
        if (!pk[0] || !tr_clean(pk, "_")) continue;
        snprintf(tgt, sizeof tgt, "%s/%s", dirp, pk);
        if (!is_dir(tgt)) continue;
        tr_read_fnv_file(tgt, fnv, sizeof fnv);
        if (!fnv[0]) continue;
        res_ent *ne = realloc(ents, (n + 1) * sizeof *ne);
        if (!ne) break;
        ents = ne;
        snprintf(ents[n].run, sizeof ents[n].run, "%s", de->d_name);
        snprintf(ents[n].pick, sizeof ents[n].pick, "%s", pk);
        snprintf(ents[n].path, sizeof ents[n].path, "%s", tr_rel(tgt));
        snprintf(ents[n].fnv, sizeof ents[n].fnv, "%s", fnv);
        ents[n].mtime = st.st_mtime;
        snprintf(cfgp, sizeof cfgp, "%s/ptrain.cfg", dirp);
        ents[n].has_run = is_reg(cfgp);
        n++;
    }
    if (d) closedir(d);
    if (n > 1) qsort(ents, n, sizeof *ents, cmp_res_desc);

    ds4_buf_printf(out, "{\"live\":%s,\"loaded_gguf\":", (serving && tr_live.request) ? "true" : "false");
    ds4_json_escape(out, lg_rel);
    ds4_buf_printf(out, ",\"switch\":{\"pending\":%s,\"error\":", pending ? "true" : "false");
    ds4_json_escape(out, serr);
    ds4_buf_puts(out, "},\"results\":[");
    for (size_t i = 0; i < n; i++) {
        char rdir[TR_PATH + 300], mg[TR_PATH] = "", mz[TR_PATH] = "", act[TR_PATH] = "";
        bool mexists = false, fmatch = false;
        snprintf(rdir, sizeof rdir, "%s/%s", tr_ftd, ents[i].run);
        tr_run_meta meta; tr_meta_read(rdir, &meta);
        resolve_model(&ml, &meta, ents[i].fnv, lg_rel, lz_rel, pg_rel, pz_rel, mg, sizeof mg, mz, sizeof mz, &mexists, &fmatch);
        const bool on_live_mdl = lg_rel[0] && mg[0] && !strcmp(lg_rel, mg);
        const bool active_live = lpt_rel[0] && !strcmp(lpt_rel, ents[i].path);
        bool enabled = false;
        if (on_live_mdl) enabled = active_live;
        else if (mg[0]) {
            if (tr_active_result_get(mg, act, sizeof act)) enabled = !strcmp(act, ents[i].path);
            else if (pg_rel[0] && !strcmp(pg_rel, mg) && ppt_rel[0]) enabled = !strcmp(ppt_rel, ents[i].path);
        } else enabled = active_live;
        if (i) ds4_buf_putc(out, ',');
        ds4_buf_puts(out, "{\"run\":"); ds4_json_escape(out, ents[i].run);
        ds4_buf_puts(out, ",\"title\":"); ds4_json_escape(out, meta.title[0] ? meta.title : ents[i].run);
        ds4_buf_puts(out, ",\"path\":"); ds4_json_escape(out, ents[i].path);
        ds4_buf_puts(out, ",\"pick\":"); ds4_json_escape(out, ents[i].pick);
        ds4_buf_puts(out, ",\"gguf\":"); ds4_json_escape(out, mg);
        ds4_buf_puts(out, ",\"zchain\":"); ds4_json_escape(out, mz);
        ds4_buf_puts(out, ",\"fnv\":"); ds4_json_escape(out, ents[i].fnv);
        ds4_buf_printf(out, ",\"time\":%ld,\"enabled\":%s,\"active_live\":%s,\"model_exists\":%s,\"can_enable\":%s,\"has_run\":%s}",
                       (long)ents[i].mtime, enabled ? "true" : "false", active_live ? "true" : "false",
                       mexists ? "true" : "false", (mg[0] && mexists && fmatch) ? "true" : "false",
                       ents[i].has_run ? "true" : "false");
    }
    ds4_buf_puts(out, "]}");
    free(ents);
    mdl_list_free(&ml);
    return 200;
}

static int toggle_reply(ds4_buf *out, bool ok, bool live, bool pend, const char *repl, const char *repl_title, const char *err, int code) {
    ds4_buf_printf(out, "{\"ok\":%s,\"applied_live\":%s,\"pending\":%s,\"replaced\":",
                   ok ? "true" : "false", live ? "true" : "false", pend ? "true" : "false");
    ds4_json_escape(out, repl ? repl : "");
    ds4_buf_puts(out, ",\"replaced_title\":"); ds4_json_escape(out, repl_title ? repl_title : "");
    ds4_buf_puts(out, ",\"error\":"); ds4_json_escape(out, err ? err : "");
    ds4_buf_putc(out, '}');
    return ok ? 200 : code;
}

int tr_api_result_toggle(const tr_req *rq, ds4_buf *out, int serving) {
    char path[TR_PATH] = "", en_s[16] = "", err[256] = "";
    tr_body_get(rq, "path", path, sizeof path);
    const bool has_en = tr_body_get(rq, "enabled", en_s, sizeof en_s);
    if (!has_en || (strcmp(en_s, "true") && strcmp(en_s, "false") && strcmp(en_s, "1") && strcmp(en_s, "0")))
        return toggle_reply(out, false, false, false, "", "", "缺少 enabled 参数(true/false)", 400);
    const bool enable = !strcmp(en_s, "true") || !strcmp(en_s, "1");
    const char *pfx = "gguf/v41/posttrain/";
    if (!path[0] || !tr_clean(path, "._/-") || strstr(path, "..") || strncmp(path, pfx, strlen(pfx)))
        return toggle_reply(out, false, false, false, "", "", "训练结果路径不合法", 400);
    const char *rest = path + strlen(pfx), *sl = strchr(rest, '/');
    if (!sl || sl == rest || !sl[1] || strchr(sl + 1, '/'))
        return toggle_reply(out, false, false, false, "", "", "训练结果路径不合法", 400);
    char run[256], rdir[TR_PATH + 300], pt_abs[TR_PATH * 2 + 8], fnv[40] = "";
    snprintf(run, sizeof run, "%.*s", (int)(sl - rest < 255 ? sl - rest : 255), rest);
    snprintf(rdir, sizeof rdir, "%s/%s", tr_ftd, run);
    snprintf(pt_abs, sizeof pt_abs, "%s/%s", tr_root, path);
    if (!is_dir(pt_abs)) return toggle_reply(out, false, false, false, "", "", "训练结果目录不存在", 404);
    tr_read_fnv_file(pt_abs, fnv, sizeof fnv);
    if (!fnv[0]) return toggle_reply(out, false, false, false, "", "", "训练结果缺少 base.fnv", 400);
    if (!serving) {
        const tr_model_phase mp = tr_model_state();
        if (mp == TR_MODEL_STARTING || mp == TR_MODEL_STOPPING)
            return toggle_reply(out, false, false, false, "", "", "模型正在启动或停止中，请稍候", 409);
    }
    char lg[TR_PATH * 2 + 8] = "", lz[TR_PATH * 2 + 8] = "", lpt[TR_PATH * 2 + 8] = "", lcal[TR_PATH * 2 + 8] = "", serr[256] = "";
    char pg[TR_PATH * 2 + 8] = "", pz[TR_PATH * 2 + 8] = "", ppt[TR_PATH * 2 + 8] = "", pcal[TR_PATH * 2 + 8] = "";
    int pending = 0;
    tr_current_quad(lg, sizeof lg, lz, sizeof lz, lpt, sizeof lpt, lcal, sizeof lcal, &pending, serr, sizeof serr);
    if (pending) return toggle_reply(out, false, false, true, "", "", "上一次切换还在排队，请稍候", 409);
    tr_pick_read_all(pg, sizeof pg, pz, sizeof pz, ppt, sizeof ppt, pcal, sizeof pcal);
    const char *lg_rel = lg[0] ? tr_rel(lg) : "", *lz_rel = lz[0] ? tr_rel(lz) : "", *lpt_rel = lpt[0] ? tr_rel(lpt) : "";
    const char *pg_rel = pg[0] ? tr_rel(pg) : "", *pz_rel = (pz[0] && strcmp(pz, "none")) ? tr_rel(pz) : "";

    mdl_list ml = {0};
    mdl_add(&ml, lg); mdl_add(&ml, pg);
    char gg[TR_PATH + 16]; snprintf(gg, sizeof gg, "%s/gguf", tr_root);
    mdl_scan(&ml, gg, 3);
    tr_run_meta meta; tr_meta_read(rdir, &meta);
    char mg[TR_PATH] = "", mz[TR_PATH] = "";
    bool mexists = false, fmatch = false;
    resolve_model(&ml, &meta, fnv, lg_rel, lz_rel, pg_rel, pz_rel, mg, sizeof mg, mz, sizeof mz, &mexists, &fmatch);
    mdl_list_free(&ml);

    bool live_match = serving && tr_live.request && lg_rel[0] && mg[0] && !strcmp(lg_rel, mg);
    if (!enable && !live_match && serving && tr_live.request && lpt_rel[0] && !strcmp(lpt_rel, path)) {
        live_match = true; snprintf(mg, sizeof mg, "%s", lg_rel);
    }
    char repl[TR_PATH] = "", repl_title[256] = "";
    if (enable) {
        if (!mg[0] || !mexists) return toggle_reply(out, false, false, false, "", "", "未找到关联的基座模型，无法启用", 400);
        if (!fmatch) return toggle_reply(out, false, false, false, "", "", "该训练结果与关联基座模型的侧车指纹(base.fnv)不匹配，无法启用", 400);
        char za[TR_PATH * 2 + 8] = "", ca[TR_PATH * 2 + 8] = "";
        if (mz[0]) snprintf(za, sizeof za, "%s/%s", tr_root, mz);
        if (live_match) {
            if (lpt_rel[0] && !strncmp(lpt_rel, pfx, strlen(pfx)) && strcmp(lpt_rel, path) != 0) {
                snprintf(repl, sizeof repl, "%s", lpt_rel);
                title_of_pt_rel(repl, repl_title, sizeof repl_title);
            }
            if (!strcmp(lz, za)) snprintf(ca, sizeof ca, "%s", lcal);
            else if (!tr_best_bundled_pt(lg, "posttrain-cal", fnv, ca, sizeof ca)) tr_best_cal_for(fnv, ca, sizeof ca);
            if (!strcmp(lz, za) && !strcmp(lpt, pt_abs) && !strcmp(lcal, ca)) {
                tr_active_result_set(mg, path, NULL, 0, NULL, 0);
                return toggle_reply(out, true, true, false, "", "", "", 200);
            }
            if (tr_live.request(za, pt_abs, ca, err, sizeof err) != 0)
                return toggle_reply(out, false, true, false, "", "", err, 409);
            return toggle_reply(out, true, true, true, repl, repl_title, "", 200);
        }
        char prev[TR_PATH] = "";
        if (!tr_active_result_set(mg, path, prev, sizeof prev, err, sizeof err))
            return toggle_reply(out, false, false, false, "", "", err, 500);
        if (prev[0] && strcmp(prev, path) != 0) {
            char pa[TR_PATH * 2 + 8]; snprintf(pa, sizeof pa, "%s/%s", tr_root, prev);
            if (is_dir(pa)) snprintf(repl, sizeof repl, "%s", prev);
        } else if (pg_rel[0] && !strcmp(pg_rel, mg) && ppt[0] && !strncmp(tr_rel(ppt), pfx, strlen(pfx)) && strcmp(tr_rel(ppt), path) != 0) {
            if (is_dir(ppt)) snprintf(repl, sizeof repl, "%s", tr_rel(ppt));
        }
        if (repl[0]) title_of_pt_rel(repl, repl_title, sizeof repl_title);
        if (pg_rel[0] && !strcmp(pg_rel, mg)) {
            char ga[TR_PATH * 2 + 8]; snprintf(ga, sizeof ga, "%s/%s", tr_root, mg);
            const char *pz_cmp = !strcmp(pz, "none") ? "" : pz;
            if (!strcmp(pz_cmp, za)) snprintf(ca, sizeof ca, "%s", pcal);
            else if (!tr_best_bundled_pt(ga, "posttrain-cal", fnv, ca, sizeof ca)) tr_best_cal_for(fnv, ca, sizeof ca);
            tr_pick_write(ga, za[0] ? za : NULL, pt_abs, ca[0] ? ca : NULL, err, sizeof err);
        }
        return toggle_reply(out, true, false, false, repl, repl_title, "", 200);
    }
    if (live_match) {
        if (lpt_rel[0] && !strcmp(lpt_rel, path)) {
            if (tr_live.request(lz, "", lcal, err, sizeof err) != 0)
                return toggle_reply(out, false, true, false, "", "", err, 409);
            return toggle_reply(out, true, true, true, "", "", "", 200);
        }
        char cur[TR_PATH] = "";
        if (mg[0] && tr_active_result_get(mg, cur, sizeof cur) && !strcmp(cur, path))
            tr_active_result_set(mg, "", NULL, 0, NULL, 0);
        return toggle_reply(out, true, true, false, "", "", "", 200);
    }
    if (mg[0]) {
        char cur[TR_PATH] = "";
        if (tr_active_result_get(mg, cur, sizeof cur) && !strcmp(cur, path)) {
            if (!tr_active_result_set(mg, "", NULL, 0, err, sizeof err))
                return toggle_reply(out, false, false, false, "", "", err, 500);
        }
        if (pg_rel[0] && !strcmp(pg_rel, mg) && ppt[0] && !strcmp(tr_rel(ppt), path))
            tr_pick_write(pg, (pz[0] && strcmp(pz, "none")) ? pz : NULL, NULL, pcal[0] ? pcal : NULL, err, sizeof err);
    }
    return toggle_reply(out, true, false, false, "", "", "", 200);
}
