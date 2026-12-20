/* t_asst_project.c — 双模式工作台(项目模式 / Git 实时引擎 / 编程 Agent 工具与内核沙盒隔离)单测。
 * 由 t_asst_sbx.c 的 main 调用(在 logic 之后: asst_init 与测试根目录已建好)。 */
#include "../../../client/assistant/asst_project.h"
#include "../../../client/assistant/asst_verify.h"
#include <dirent.h>
#include <sys/stat.h>
#include <unistd.h>

static int pfails, ppasses;
#define PCHECK(cond, ...) do { if (cond) ppasses++; else { pfails++; printf("FAIL %s:%d: ", __FILE__, __LINE__); printf(__VA_ARGS__); printf("\n"); } } while (0)

static void p_put(const char *path, const char *txt) {
    char d[ASST_PATH * 2]; snprintf(d, sizeof d, "%s", path);
    char *sl = strrchr(d, '/'); if (sl && sl != d) { *sl = 0; asst_mkdir_p(d); }
    FILE *f = fopen(path, "w"); if (f) { fputs(txt, f); fclose(f); }
}

static asst_gres GP(const char *sid, const char *tool, const char *args) {
    asst_gres g; asst_guard(sid, tool, args, &g); return g;
}

static void init_repo(const char *repo) {
    char p[ASST_PATH * 2], cmd[ASST_PATH * 3];
    asst_mkdir_p(repo);
    snprintf(p, sizeof p, "%s/hello.c", repo);
    p_put(p, "#include <stdio.h>\nint greet(void) {\n    int a = 1;\n    int b = 2;\n    return a + b;\n}\n");
    snprintf(p, sizeof p, "%s/AGENTS.md", repo);
    p_put(p, "# Repo Rules\nAlways run make test after editing C files.\n");
    snprintf(cmd, sizeof cmd,
             "cd '%s' && git init -q && git config user.email t@t.local && git config user.name Test && git add . && git commit -q -m init",
             repo);
    PCHECK(system(cmd) == 0, "git init repo failed");
}

static void test_project_registry_and_git(const char *base, const char *repo, asst_project *out_proj) {
    char notgit[ASST_PATH + 32], body[ASST_PATH * 2], err[256] = "";
    snprintf(notgit, sizeof notgit, "%s/notgit", base); asst_mkdir_p(notgit);
    ds4_buf out = {0};

    /* 安全边界拒: /, asst_home, 包含 asst_root 的目录, 不存在的目录, ~/.ssh */
    PCHECK(!asst_project_op("{\"op\":\"add\",\"path\":\"/\"}", &out, err, sizeof err), "reject /");
    ds4_buf_free(&out); out = (ds4_buf){0};
    snprintf(body, sizeof body, "{\"op\":\"add\",\"path\":\"%s\"}", base);
    PCHECK(!asst_project_op(body, &out, err, sizeof err), "reject parent containing asst_root");
    ds4_buf_free(&out); out = (ds4_buf){0};
    snprintf(body, sizeof body, "{\"op\":\"add\",\"path\":\"%s\"}", notgit);
    PCHECK(asst_project_op(body, &out, err, sizeof err), "add notgit dir: %s", err);
    char *np_obj = NULL, *np_id = NULL;
    asst_jraw(out.ptr, "project", &np_obj); asst_jstr(np_obj, "id", &np_id);
    ds4_buf_free(&out); out = (ds4_buf){0};

    /* 浏览目录 API: 识别 git 仓与普通目录 */
    PCHECK(asst_fs_browse(base, &out) == 200 && out.ptr && strstr(out.ptr, "\"is_git\":true") && strstr(out.ptr, "\"is_git\":false"),
           "browse detects git vs non-git: %.300s", out.ptr ? out.ptr : "");
    ds4_buf_free(&out); out = (ds4_buf){0};

    /* 移除 notgit 后加 git 仓 + 重命名 + 权限切换 + 去重 */
    if (np_id) {
        snprintf(body, sizeof body, "{\"op\":\"remove\",\"id\":\"%s\"}", np_id);
        PCHECK(asst_project_op(body, &out, err, sizeof err), "remove notgit");
        ds4_buf_free(&out); out = (ds4_buf){0};
    }
    free(np_obj); free(np_id);

    snprintf(body, sizeof body, "{\"op\":\"add\",\"path\":\"%s\"}", repo);
    PCHECK(asst_project_op(body, &out, err, sizeof err), "add git repo: %s", err);
    char *pobj = NULL, *pid = NULL;
    asst_jraw(out.ptr, "project", &pobj); asst_jstr(pobj, "id", &pid);
    PCHECK(pid && asst_id_ok(pid), "project id generated: %s", pid ? pid : "(null)");
    free(pobj); ds4_buf_free(&out); out = (ds4_buf){0};

    /* 去重: 再次 add 同路径返回同一个 id */
    PCHECK(asst_project_op(body, &out, err, sizeof err), "re-add same repo dedupes");
    char *pobj2 = NULL, *pid2 = NULL;
    asst_jraw(out.ptr, "project", &pobj2); asst_jstr(pobj2, "id", &pid2);
    PCHECK(pid && pid2 && !strcmp(pid, pid2), "re-add returns existing id");
    free(pobj2); free(pid2); ds4_buf_free(&out); out = (ds4_buf){0};

    snprintf(body, sizeof body, "{\"op\":\"rename\",\"id\":\"%s\",\"name\":\"DS4Repo\"}", pid);
    PCHECK(asst_project_op(body, &out, err, sizeof err) && strstr(out.ptr, "DS4Repo"), "rename project");
    ds4_buf_free(&out); out = (ds4_buf){0};

    PCHECK(asst_project_get(pid, out_proj) && !strcmp(out_proj->name, "DS4Repo"), "project_get after rename");
    free(pid);

    /* Git 探测 / 分支切换 / 脏工作区 / Diff */
    asst_git_state gs; asst_git_file files[16]; int nf = 0;
    asst_git_probe(repo, true, &gs, files, 16, &nf);
    PCHECK(gs.exists && gs.is_git && !gs.dirty && gs.changed == 0 && gs.branch[0], "clean git repo probed: branch=%s", gs.branch);
    PCHECK(!asst_git_checkout(repo, "-rf", false, err, sizeof err), "reject branch starting with -");
    PCHECK(!asst_git_checkout(repo, "bad..name", false, err, sizeof err), "reject branch with ..");
    PCHECK(asst_git_checkout(repo, "feat/ui", true, err, sizeof err), "checkout -b feat/ui: %s", err);
    asst_git_probe(repo, true, &gs, files, 16, &nf);
    PCHECK(!strcmp(gs.branch, "feat/ui") && !gs.detached, "live branch switched to feat/ui: %s", gs.branch);

    char hp[ASST_PATH * 2], up[ASST_PATH * 2];
    snprintf(hp, sizeof hp, "%s/hello.c", repo);
    p_put(hp, "#include <stdio.h>\nint greet(void) {\n    return 42;\n}\n");
    snprintf(up, sizeof up, "%s/untracked.c", repo);
    p_put(up, "int extra(void) { return 7; }\n");
    asst_git_probe(repo, true, &gs, files, 16, &nf);
    PCHECK(gs.dirty && gs.modified == 1 && gs.untracked == 1 && gs.changed == 2 && nf == 2,
           "dirty repo counts: m=%d u=%d ch=%d nf=%d", gs.modified, gs.untracked, gs.changed, nf);
    PCHECK(asst_git_diff_json(repo, "hello.c", &out, err, sizeof err) && strstr(out.ptr, "+    return 42;"), "diff modified hello.c");
    ds4_buf_free(&out); out = (ds4_buf){0};
    PCHECK(asst_git_diff_json(repo, "untracked.c", &out, err, sizeof err) && strstr(out.ptr, "+int extra(void)"), "diff untracked file");
    ds4_buf_free(&out);
}

static void test_code_tools_and_sandbox(const char *base, const char *repo, const asst_project *proj) {
    char trash[ASST_PATH + 64], scratch[ASST_PATH];
    PCHECK(asst_project_scratch(proj->id, scratch, sizeof scratch), "project scratch created");
    snprintf(trash, sizeof trash, "%s/trash", scratch);

    /* find_files / search_files / edit_file [upto] / delete_file */
    char fp[ASST_PATH * 2], nm[ASST_PATH * 2];
    snprintf(fp, sizeof fp, "%s/src/mod.c", repo);
    p_put(fp, "int alpha(int x) {\n    int step1 = x + 1;\n    int step2 = step1 * 2;\n    return step2;\n}\n");
    snprintf(nm, sizeof nm, "%s/node_modules/ignore.c", repo);
    p_put(nm, "int ignored_fn(void) { return 0; }\n");

    asst_find_args fa = { repo, "*.c" };
    char *fo = asst_fs_find(&fa);
    PCHECK(fo && strstr(fo, "src/mod.c") && strstr(fo, "hello.c") && !strstr(fo, "node_modules"), "find_files *.c skips node_modules: %s", fo ? fo : "");
    free(fo);

    asst_csearch_args sa = { repo, "alpha\\(int", "*.c", true, false, 1, 20 };
    char *so = asst_fs_search_code(&sa);
    PCHECK(so && strstr(so, "1 match") && strstr(so, "src/mod.c:1:") && strstr(so, "src/mod.c-2"), "regex search with context: %s", so ? so : "");
    free(so);

    /* [upto] 锚点替换 + 校验上下文 + diff */
    asst_edit_args ea = { fp, "int alpha(int x) {\n[upto]\n    return step2;\n}", "int alpha(int x) {\n    return (x + 1) * 2;\n}", false, trash };
    char *eo = asst_fs_edit_code(&ea);
    PCHECK(eo && strstr(eo, "via [upto]") && strstr(eo, "Current file around edit") && strstr(eo, "--- diff ---") && strstr(eo, "+    return (x + 1) * 2;"),
           "[upto] edit output: %s", eo ? eo : "");
    free(eo);
    char *edited = asst_slurp(fp, NULL);
    PCHECK(edited && strstr(edited, "return (x + 1) * 2;") && !strstr(edited, "step1"), "edited content matches");
    free(edited);

    asst_del_args da = { fp, trash };
    char *dlo = asst_fs_delete(&da);
    struct stat st;
    PCHECK(dlo && !strncmp(dlo, "deleted", 7) && stat(fp, &st) != 0, "delete_file unlinked");
    free(dlo);

    /* 会话创建、system.txt 含 AGENTS.md、工具表过滤、守门规则与内核沙盒隔离 */
    char sid[ASST_ID_LEN + 1];
    PCHECK(asst_session_new_ex(sid, "代码测试", "帮我改一下 hello.c", 0, proj), "session_new_ex");
    char *msgs = asst_messages(sid);
    PCHECK(msgs && strstr(msgs, "DS4Repo") && strstr(msgs, "Always run make test") && strstr(msgs, "用中文"), "code system prompt has AGENTS.md & ZH anchor");
    free(msgs);
    char *fact = asst_project_fact_line(proj, true);
    PCHECK(fact && strstr(fact, "DS4Repo") && strstr(fact, "feat/ui") && strstr(fact, "未提交"), "project fact line: %s", fact ? fact : "");
    free(fact);

    asst_tctx tc = { "file,share,geolocation", "", NULL, false, proj->id, proj->path };
    char *tools = asst_tools_json(&tc);
    PCHECK(tools && strstr(tools, "\"find_files\"") && strstr(tools, "\"delete_file\"") && strstr(tools, "\"edit_file\"") && strstr(tools, "\"run\"") &&
           !strstr(tools, "\"market_data\"") && !strstr(tools, "\"make_video\"") && !strstr(tools, "\"share\""),
           "coding mode keeps code tools and filters assistant life tools");
    { char *ml = asst_tool_load(&tc, "market_data"); PCHECK(ml && !strncmp(ml, "error:", 6), "coding mode refuses loading life tools"); free(ml); }
    free(tools);

    asst_gres g = GP(sid, "write_file", "{\"path\":\"src/x.c\",\"content\":\"x\"}");
    PCHECK(g.dec == ASST_ALLOW, "write inside project allowed");
    g = GP(sid, "write_file", "{\"path\":\".git/hooks/pre-commit\",\"content\":\"#!/bin/sh\"}");
    PCHECK(g.dec == ASST_ASK && g.once_only && g.warn, "writing .git/hooks requires once_only warning approval: dec=%d", g.dec);
    g = GP(sid, "write_file", "{\"path\":\"../outside_proj.txt\",\"content\":\"x\"}");
    PCHECK(g.dec == ASST_ASK, "write outside project asks");
    char ws_note[ASST_PATH * 2]; snprintf(ws_note, sizeof ws_note, "{\"path\":\"%s/note.txt\"}", asst_ws);
    g = GP(sid, "read_file", ws_note);
    PCHECK(g.dec == ASST_DENY, "project session cannot read personal assistant workspace");

    /* readonly 权限禁止写和 run */
    char rbody[256], err[256];
    snprintf(rbody, sizeof rbody, "{\"op\":\"perm\",\"id\":\"%s\",\"perm\":\"readonly\"}", proj->id);
    PCHECK(asst_project_op(rbody, NULL, err, sizeof err), "set readonly");
    g = GP(sid, "write_file", "{\"path\":\"src/x.c\",\"content\":\"x\"}");
    PCHECK(g.dec == ASST_DENY, "readonly refuses write");
    g = GP(sid, "run", "{\"command\":\"ls\"}");
    PCHECK(g.dec == ASST_DENY, "readonly refuses run");
    snprintf(rbody, sizeof rbody, "{\"op\":\"perm\",\"id\":\"%s\",\"perm\":\"workspace\"}", proj->id);
    PCHECK(asst_project_op(rbody, NULL, err, sizeof err), "restore workspace perm");

    /* 在真正内核沙盒里执行 run & write_file: 能写 repo, 不能写 repo 外, 且 repo 内零 .tmp/.trash */
    int ok = 0; char out_esc[ASST_PATH * 2];
    snprintf(out_esc, sizeof out_esc, "%s/escaped.txt", base);
    char cmd[ASST_PATH * 3];
    snprintf(cmd, sizeof cmd, "{\"command\":\"touch sandbox_ok.txt && echo HOME=$HOME > env.txt && touch '%s' || echo BLOCKED\"}", out_esc);
    g = GP(sid, "run", cmd);
    PCHECK(g.dec == ASST_ALLOW, "project run allowed");
    char *ro = asst_tool_exec(sid, "run", cmd, &g, &ok);
    char okf[ASST_PATH * 2], dot_tmp[ASST_PATH * 2];
    snprintf(okf, sizeof okf, "%s/sandbox_ok.txt", repo);
    snprintf(dot_tmp, sizeof dot_tmp, "%s/.tmp", repo);
    PCHECK(ok && ro && strstr(ro, "BLOCKED") && stat(okf, &st) == 0 && stat(out_esc, &st) != 0 && stat(dot_tmp, &st) != 0,
           "project kernel sandbox works & keeps repo clean of .tmp: %s", ro ? ro : "");
    free(ro);

    /* SSE project_state 事件 + sessions JSON 包含 project */
    asst_git_emit_event(sid, proj);
    char ep[ASST_PATH + 64]; asst_spath(sid, "events.jsonl", ep, sizeof ep);
    char *evs = asst_slurp(ep, NULL);
    PCHECK(evs && strstr(evs, "\"ev\":\"project_state\"") && strstr(evs, "\"branch\":\"feat/ui\""), "project_state SSE event emitted");
    free(evs);

    ds4_buf sj = {0}; asst_sessions_json(&sj);
    PCHECK(sj.ptr && strstr(sj.ptr, proj->id) && strstr(sj.ptr, "\"mode\":\"code\""), "sessions json includes project & mode");
    ds4_buf_free(&sj);
}

int asst_test_project(const char *base) {
    char repo[ASST_PATH + 32]; snprintf(repo, sizeof repo, "%s/repo", base);
    init_repo(repo);
    asst_project proj; memset(&proj, 0, sizeof proj);
    test_project_registry_and_git(base, repo, &proj);
    if (proj.id[0]) test_code_tools_and_sandbox(base, repo, &proj);
    char body[256], err[256];
    if (proj.id[0]) {
        snprintf(body, sizeof body, "{\"op\":\"remove\",\"id\":\"%s\"}", proj.id);
        PCHECK(asst_project_op(body, NULL, err, sizeof err), "remove project keeps files");
    }
    char hp[ASST_PATH * 2]; snprintf(hp, sizeof hp, "%s/hello.c", repo);
    struct stat st; PCHECK(stat(hp, &st) == 0, "repo files untouched after project remove");
    printf("asst project: %d passed, %d failed\n", ppasses, pfails);
    return pfails;
}
