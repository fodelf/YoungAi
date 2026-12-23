/* sbx_guard.c — 守门: 一次工具调用 → 放行 / 问你 / 拒绝。一个确定性函数, 决策序固定(方案稿 §4.1), 不请第二个模型当裁判:
 *   一份 100+ GB 的模型装不下两个; 模型裁判会被提示词绕, 而这里的每一条都能单测钉死。
 * 决策序(命中即返回):
 *   ① 助理自己的控制目录(~/.ds4/assistant 里除工作区外的一切: 口令、policy、审批表、会话)→ 拒, 不可审批 —— 不然模型改 policy 就能给自己开权限;
 *   ② 工作区内 → 放行(沙盒保证它出不去, 所以工作区里随便写);
 *   ③ 敏感目录(~/.ssh ~/.gnupg ~/.aws 浏览器配置 …)→ 只能"仅这次", 卡片标红;
 *   ④ 污点: 上过网之后写工作区外 → 只能"仅这次"; 读过工作区外的私有文件之后再上网 → 只能"仅这次"(网址/搜索词就是外送通道);
 *   ⑤ 你在 policy 里给的目录 → 放行(写要该目录 write=true);
 *   ⑥ 永久授权 / 本会话授权 → 放行; 都没有 → 问你。
 *   云手机: 危险模式开着就放行, 除了钱真正出去的那一步(安全窗口 / 确认支付类按钮, sbx_pay.c): 问、只能仅这次、存不进授权表; 安全窗口批一次管这一页。
 *   run: 沙盒里跑, 不审批(10-12 用户定; 安全靠沙盒: 没网络、只能写工作区); 命令里像密文的直接拒。网页: 本机/内网地址与非 http(s) 直接拒。
 * 守门只决定"问不问"; 真正能碰什么由 asst_guard_spec 给出的沙盒规则决定, 两层互不信任。
 * 最后一道(10-15, 计划模式 docs/assistant_plan.md §3.3): 这段对话是等用户按"开始"的计划时, 会动东西的(写/run/通知/手机/交出去的设备动作)一律拒、不弹卡 ——
 *   "开始"这个决定在计划卡上做一次, 不该散到每张审批卡上; 也不放 run: 它在沙盒里但会改工作区, "按开始之前什么都没动"一条都不例外用户才敢放着不管。 */
#include "../assistant/asst_project.h"
#include "../assistant/asst_desktop.h"
#include <strings.h>

bool asst_policy_run(void);
bool asst_policy_dir(int i, char *path, size_t n, bool *write);
bool asst_approved_always(const char *cls, const char *path);
bool asst_approved_session(const char *sid, const char *cls, const char *path);
bool asst_host_private(const char *host);

static void set(asst_gres *r, asst_gdec d, const char *reason) { r->dec = d; snprintf(r->reason, sizeof r->reason, "%s", reason); }

static bool meta_flag(const char *sid, const char *key) {
    char *v = NULL; const bool on = asst_meta_get(sid, key, &v) && v && !strcmp(v, "true"); free(v); return on;
}

static void dirname_of(const char *path, char *out, size_t n) {
    snprintf(out, n, "%s", path);
    char *sl = strrchr(out, '/');
    if (sl && sl != out) *sl = 0; else snprintf(out, n, "/");
}

static bool sensitive(const char *path) {
    static const char *const rel[] = { "/.ssh", "/.gnupg", "/.aws", "/.azure", "/.kube", "/.docker", "/.netrc", "/.git-credentials", "/.config/gh", "/.config/gcloud",
                                       "/.mozilla", "/snap/firefox", "/.config/google-chrome", "/Library/Application Support/Google/Chrome", "/Library/Keychains", "/.password-store", NULL };
    char p[ASST_PATH * 2];
    for (int i = 0; rel[i]; i++) { snprintf(p, sizeof p, "%s%s", asst_home, rel[i]); if (asst_under(path, p)) return true; }
    return false;
}

/* path 落在 policy 目录里吗; need_write 时要该目录 write=true */
static bool in_policy(const char *path, bool need_write) {
    char d[ASST_PATH]; bool w;
    for (int i = 0; asst_policy_dir(i, d, sizeof d, &w); i++) if (asst_under(path, d) && (w || !need_write)) return true;
    return false;
}

static const char *hard_warn(const char *cmd) {
    static const char *const pats[] = { "rm -rf", "rm -fr", "rm -r ", "mkfs", "dd if=", "sudo ", "| sh", "|sh", "| bash", "|bash", "chmod -R", "chown -R", ":(){", "> /dev/", "shred ", NULL };
    for (int i = 0; pats[i]; i++) if (strstr(cmd, pats[i])) return pats[i];
    return NULL;
}

static bool git_sensitive(const char *path, const char *proj_root) {
    if (!proj_root[0]) return false;
    char hk[ASST_PATH + 32], cf[ASST_PATH + 32];
    snprintf(hk, sizeof hk, "%.980s/.git/hooks", proj_root);
    snprintf(cf, sizeof cf, "%.980s/.git/config", proj_root);
    return asst_under(path, hk) || !strcmp(path, cf);
}

static void guard_file(const char *sid, bool write, const char *tool, const char *args, asst_gres *r) {
    char *in = NULL;
    asst_jstr(args, "path", &in);
    snprintf(r->cls, sizeof r->cls, "%s", write ? "write" : "read");
    r->rw = write;
    char work[ASST_PATH], scratch[ASST_PATH]; asst_project proj;
    asst_session_roots(sid, work, sizeof work, scratch, sizeof scratch, &proj);
    const bool has_proj = proj.id[0] != 0;
    if (!asst_path_resolve_at(work, in && in[0] ? in : "", r->path, sizeof r->path)) { free(in); set(r, ASST_DENY, "path too long or unresolvable"); return; }
    free(in);
    /* 技能文件夹: 读放行(用户装的做法说明和脚本, 模型就是要读它们), 写一律拒 —— 模型能改自己的技能, 网页里一句注入就能长期住进去; 改要在页面"技能"tab 里改 */
    if (asst_skills[0] && asst_under(r->path, asst_skills)) {
        if (write) set(r, ASST_DENY, "skills are read-only for tools; the user edits them in the Skills tab"); else set(r, ASST_ALLOW, "inside an installed skill (read-only)");
        return;
    }
    if (asst_under(r->path, asst_root) && (has_proj || !asst_under(r->path, asst_ws))) { set(r, ASST_DENY, "this is the assistant's own control folder (token, policy, approvals, sessions); it cannot be read or changed by tools"); return; }
    const bool dir_target = !strcmp(tool, "list_dir") || !strcmp(tool, "search_files") || !strcmp(tool, "find_files");
    if (dir_target && !write) snprintf(r->target, sizeof r->target, "%s", r->path); else dirname_of(r->path, r->target, sizeof r->target);
    if (has_proj && asst_under(r->path, work)) {
        if (write && git_sensitive(r->path, work)) { r->once_only = true; r->warn = true; set(r, ASST_ASK, "modify .git/hooks or .git/config inside project"); return; }
        if (write && !strcmp(proj.perm, "readonly")) { set(r, ASST_DENY, "project is in read-only mode"); return; }
        if (write && !strcmp(proj.perm, "ask")) { set(r, ASST_ASK, "write inside project (ask mode)"); return; }
        set(r, ASST_ALLOW, "inside project");
        return;
    }
    if (!has_proj && asst_under(r->path, asst_ws)) { set(r, ASST_ALLOW, "inside workspace"); return; }
    if (sensitive(r->path)) { r->once_only = true; r->warn = true; set(r, ASST_ASK, write ? "write into a credentials/browser-profile folder" : "read a credentials/browser-profile folder"); return; }
    const bool web = meta_flag(sid, "taint_web");
    if (write && web) { r->once_only = true; set(r, ASST_ASK, "write outside workspace after reading web content (possible prompt injection)"); return; }
    if (in_policy(r->path, write)) { set(r, ASST_ALLOW, "inside a folder you allowed"); return; }
    if (asst_approved_always(r->cls, r->path) || asst_approved_session(sid, r->cls, r->path)) { set(r, ASST_ALLOW, "you approved this folder before"); return; }
    set(r, ASST_ASK, write ? "write outside workspace" : "read outside workspace");
}

bool asst_url_host(const char *url, char *host, size_t n) {
    const char *p = !strncasecmp(url, "https://", 8) ? url + 8 : !strncasecmp(url, "http://", 7) ? url + 7 : NULL;
    if (!p) return false;
    const char *at = NULL; for (const char *q = p; *q && *q != '/' && *q != '?' && *q != '#'; q++) if (*q == '@') at = q;
    if (at) p = at + 1;   /* user:pass@host: 主机在 @ 后面(反过来就是绕过检查的老把戏) */
    size_t k = 0;
    if (*p == '[') { p++; while (*p && *p != ']' && k + 1 < n) host[k++] = *p++; }
    else while (*p && *p != '/' && *p != ':' && *p != '?' && *p != '#' && k + 1 < n) host[k++] = *p++;
    host[k] = 0;
    return k > 0;
}

static void guard_decide(const char *sid, const char *tool, const char *args, asst_gres *r);

void asst_guard(const char *sid, const char *tool, const char *args, asst_gres *r) {
    guard_decide(sid, tool, args, r);
    if (r->dec == ASST_DENY) return;
    const bool desk_ro = !strcmp(tool, "desktop_screen") || !strcmp(tool, "desktop_annotate");
    const bool acts = !strcmp(r->cls, "write") || !strcmp(r->cls, "exec") || !strcmp(r->cls, "notify") || !strcmp(r->cls, "phone") || !strcmp(r->cls, "pay") || (!strcmp(r->cls, "desktop") && !desk_ro) || asst_device_tool(tool) == 2 || !strcmp(tool, "fetch_image");
    if (acts && asst_plan_waiting(sid)) { r->once_only = false; set(r, ASST_DENY, "the plan is waiting for the user's decision; until they press Start on the plan card only looking things up is allowed"); }
}

static void guard_decide(const char *sid, const char *tool, const char *args, asst_gres *r) {
    memset(r, 0, sizeof *r);
    if (!strcmp(tool, "remember") || !strcmp(tool, "forget")) { snprintf(r->cls, sizeof r->cls, "mem"); set(r, ASST_ALLOW, "memory"); return; }
    if (!strcmp(tool, "use_skill")) { snprintf(r->cls, sizeof r->cls, "skill"); set(r, ASST_ALLOW, "installed skill"); return; }   /* 主进程读 skills/<名>/SKILL.md, 不进沙盒; 用户自己装的, 不置污点 */
    if (!strcmp(tool, "use_tool")) { snprintf(r->cls, sizeof r->cls, "tool"); set(r, ASST_ALLOW, "tool schema"); return; }
    if (!strcmp(tool, "query_db")) {   /* 用户自己登记的库, 只读(代码保证): 放行不审批; 结果是用户的私有数据, 执行后置 taint_priv(asst_guard_mark), 之后上网只能"仅这次" */
        snprintf(r->cls, sizeof r->cls, "db"); char *cn = NULL; asst_jstr(args, "connector", &cn); snprintf(r->target, sizeof r->target, "%s", cn ? cn : "db"); free(cn);
        set(r, ASST_ALLOW, "the user's own database, read-only"); return;
    }
    if (!strcmp(tool, "nearby")) { snprintf(r->cls, sizeof r->cls, "geo"); set(r, ASST_ALLOW, "places near the user"); return; }   /* 出门的只有查询词与坐标, key 由 C 填; 不置污点 */
    if (asst_task_tool(tool) || asst_plan_tool(tool)) { snprintf(r->cls, sizeof r->cls, "task"); set(r, ASST_ALLOW, "task schedule"); return; }   /* 只改自己这个任务的下次时间/状态, 不碰文件系统; 不进沙盒 */
    if (asst_notify_tool(tool)) {   /* 推到用户自己的设备: 出门的只有标题与正文(加密后经推送服务), 像密文的不推 */
        snprintf(r->cls, sizeof r->cls, "notify"); snprintf(r->target, sizeof r->target, "notify");
        char *tx = NULL; asst_jstr(args, "text", &tx);
        if (tx && asst_secret_like(tx)) set(r, ASST_DENY, "the notification text looks like a password, key or card number"); else set(r, ASST_ALLOW, "notification to the user's own devices");
        free(tx); return;
    }
    if (asst_device_tool(tool)) { snprintf(r->cls, sizeof r->cls, "dev"); set(r, ASST_ALLOW, "device"); return; }   /* 在用户自己的设备上、由用户的浏览器执行(剪贴板读取 iOS 还要用户点一下): 放行, 不进沙盒 */
    if (asst_phone_tool(tool)) {   /* 云手机: 开关是用户在设置里拨的, 每一步再弹卡就没法用; 执行时再核一次开关 —— 运行中途被关掉, 模型手里的旧工具表不算数 */
        snprintf(r->cls, sizeof r->cls, "phone"); snprintf(r->target, sizeof r->target, "phone");
        if (!asst_phone_on()) { set(r, ASST_DENY, "danger mode is off: the virtual phone is not running (the user can turn it on in Settings)"); return; }
        /* 交易(10-16 用户: "付款场景必须要审批" → "最后打款的那个行为再审批", sbx_pay.c): 只问付出去的那一步、只能仅这次、存不进授权表、policy 关不掉;
         * 安全窗口上批过一次, 同一窗口后续操作放行; 安全窗口上打字直接拒; 读不到前台 = 拒 */
        asst_paysig ps; asst_pay_check(tool, args, &ps);
        if (!ps.ok || ps.deny) set(r, ASST_DENY, ps.why);
        else if (ps.hit && ps.secure && asst_pay_window_ok(sid, ps.win)) { snprintf(r->cls, sizeof r->cls, "pay"); set(r, ASST_ALLOW, "payment page the user already approved (same window)"); }
        else if (ps.hit) {
            snprintf(r->cls, sizeof r->cls, "pay"); r->once_only = true; r->warn = true;
            asst_pay_extra(&ps, r->extra, sizeof r->extra);
            char why[sizeof r->reason]; snprintf(why, sizeof why, "payment: %.230s", ps.why); set(r, ASST_ASK, why);
        } else set(r, ASST_ALLOW, "virtual phone (danger mode on)");
        return;
    }
    if (asst_desktop_tool(tool)) {   /* Skydive 桌面操控: 总开关控制可见性, 密码框直接拒, 高危按钮/敏感应用/破坏性快捷键一次性红卡审批 */
        snprintf(r->cls, sizeof r->cls, "desktop"); snprintf(r->target, sizeof r->target, "desktop");
        if (!asst_desktop_on()) { set(r, ASST_DENY, "Skydive desktop mode is off (turn it on in the composer or Settings)"); return; }
        asst_desk_sig ds; asst_desktop_guard_check(tool, args, &ds);
        if (ds.deny) set(r, ASST_DENY, ds.why);
        else if (ds.hit) {
            r->once_only = true; r->warn = true;
            asst_desktop_guard_extra(&ds, r->extra, sizeof r->extra);
            char why[sizeof r->reason]; snprintf(why, sizeof why, "desktop: %.230s", ds.why);
            set(r, ASST_ASK, why);
        } else set(r, ASST_ALLOW, "desktop Skydive mode on");
        return;
    }
    if (!strcmp(tool, "read_file") || !strcmp(tool, "list_dir") || !strcmp(tool, "search_files") || !strcmp(tool, "find_files") || !strcmp(tool, "view_image") || !strcmp(tool, "view_file")) { guard_file(sid, false, tool, args, r); return; }
    if (!strcmp(tool, "write_file") || !strcmp(tool, "edit_file") || !strcmp(tool, "delete_file") || asst_office_tool(tool) || !strcmp(tool, "make_video") || !strcmp(tool, "render_image") || !strcmp(tool, "edit_image")) { guard_file(sid, true, tool, args, r); return; }   /* 产出工具 = 写一个文件, 守门口径与 write_file 同 */
    if (!strcmp(tool, "run")) {   /* 沙盒里跑, 不审批(10-12 用户: "确保在沙箱当中, 暂时不要审批"): 安全靠沙盒不靠审批 —— 没网络就没有外送通道, 只能写工作区/项目区且 .trash 留旧版; 污点态也不降级。
                                   * 硬警告词只标红进审计(它在沙盒里本来就碰不到工作区以外); 像密文的仍拒: 密码不该出现在审计流水里 */
        char work[ASST_PATH], scratch[ASST_PATH]; asst_project proj;
        asst_session_roots(sid, work, sizeof work, scratch, sizeof scratch, &proj);
        const bool has_proj = proj.id[0] != 0;
        snprintf(r->cls, sizeof r->cls, "exec"); snprintf(r->path, sizeof r->path, "%s", work); snprintf(r->target, sizeof r->target, "run");
        char *cmd = NULL; asst_jstr(args, "command", &cmd);
        if (!asst_policy_run()) set(r, ASST_DENY, "run is turned off; the user can turn it on in Settings");
        else if (has_proj && !strcmp(proj.perm, "readonly")) set(r, ASST_DENY, "project is in read-only mode; shell commands are disabled");
        else if (!cmd || !cmd[0]) set(r, ASST_DENY, "run requires command");
        else if (asst_secret_like(cmd)) set(r, ASST_DENY, "the command contains something that looks like a password, key or card number");
        else if (has_proj && !strcmp(proj.perm, "ask")) { r->once_only = true; r->warn = hard_warn(cmd) != NULL; set(r, ASST_ASK, "run command inside project (ask mode)"); }
        else { r->warn = hard_warn(cmd) != NULL; set(r, ASST_ALLOW, has_proj ? "sandboxed command (project only, no network)" : "sandboxed command (workspace only, no network)"); }
        free(cmd); return;
    }
    if (!strcmp(tool, "web_search") || !strcmp(tool, "visit_page")) {
        snprintf(r->cls, sizeof r->cls, "web");
        const bool visit = !strcmp(tool, "visit_page");
        char *v = NULL; asst_jstr(args, visit ? "url" : "query", &v);
        if (!v || !v[0]) { free(v); set(r, ASST_DENY, visit ? "visit_page requires url" : "web_search requires query"); return; }
        snprintf(r->path, sizeof r->path, "%s", v);
        if (visit) {
            if (!asst_url_host(v, r->target, sizeof r->target)) { free(v); set(r, ASST_DENY, "only http:// and https:// pages can be visited"); return; }
            if (asst_host_private(r->target)) { free(v); set(r, ASST_DENY, "local and private-network addresses are not allowed"); return; }
        } else snprintf(r->target, sizeof r->target, "web search");
        const bool secret = asst_secret_like(v);
        free(v);
        if (secret) { set(r, ASST_DENY, "this would send something that looks like a password, key or card number to a website"); return; }
        if (meta_flag(sid, "taint_priv")) { r->once_only = true; set(r, ASST_ASK, "go online after reading your private files (the address or query could carry them out)"); return; }
        set(r, ASST_ALLOW, "web"); return;
    }
    if (!strcmp(tool, "market_data")) {   /* 联网只读: 出门的只有代码/名字/关键词(按 web 守: 像密文的拒, 读过私有文件后问一次); 资讯摘要是别人写的字, cls=web 置污点 */
        snprintf(r->cls, sizeof r->cls, "web"); snprintf(r->target, sizeof r->target, "market data");
        char *s = NULL; asst_jstr(args, "symbols", &s); snprintf(r->path, sizeof r->path, "%s", s ? s : "");
        const bool secret = s && asst_secret_like(s);
        free(s);
        if (secret) { set(r, ASST_DENY, "this would send something that looks like a password, key or card number to a website"); return; }
        if (meta_flag(sid, "taint_priv")) { r->once_only = true; set(r, ASST_ASK, "go online after reading your private files (the symbols or keyword could carry them out)"); return; }
        set(r, ASST_ALLOW, "market data"); return;
    }
    if (!strcmp(tool, "lottery_data")) {   /* 联网只读, 而且出门的只有玩法代号、校验过的纯数字期号和日期(工具里拼网址前就校验); league 只在本地筛, 不出门 ——
                                            * 没有能带走私有内容的口子, 所以读过私有文件后也不必问。结果是别人网站的字(队名), cls=web 置污点 */
        snprintf(r->cls, sizeof r->cls, "web"); snprintf(r->target, sizeof r->target, "lottery data");
        set(r, ASST_ALLOW, "lottery data"); return;
    }
    if (!strcmp(tool, "fetch_image")) {   /* 联网 + 写文件: 出门的只有查询词(按 web 守: 像密文的拒, 读过私有文件后问一次); 落点只许工作区(网上的图不往用户别的目录放) */
        snprintf(r->cls, sizeof r->cls, "web"); snprintf(r->target, sizeof r->target, "web image"); r->rw = true;
        char *q = NULL, *nm = NULL, *in = NULL; asst_jstr(args, "query", &q); asst_jstr(args, "name", &nm); asst_jstr(args, "path", &in);
        const bool has_q = (q && q[0]) || (nm && nm[0]);
        const bool pathok = in && in[0] && asst_path_resolve(in, r->path, sizeof r->path);
        const bool secret = (q && asst_secret_like(q)) || (nm && asst_secret_like(nm));
        free(q); free(nm); free(in);
        if (!has_q) { set(r, ASST_DENY, "fetch_image requires query"); return; }
        if (!pathok) { set(r, ASST_DENY, "fetch_image requires path"); return; }
        if (!asst_under(r->path, asst_ws)) { set(r, ASST_DENY, "fetch_image saves inside the workspace only (a relative path)"); return; }
        if (secret) { set(r, ASST_DENY, "this would send something that looks like a password, key or card number to a website"); return; }
        if (meta_flag(sid, "taint_priv")) { r->once_only = true; set(r, ASST_ASK, "go online after reading your private files (the query could carry them out)"); return; }
        set(r, ASST_ALLOW, "web"); return;
    }
    set(r, ASST_DENY, "unknown tool");
}

void asst_guard_mark(const char *sid, const char *cls, const char *path) {
    char work[ASST_PATH], scratch[ASST_PATH];
    asst_session_roots(sid, work, sizeof work, scratch, sizeof scratch, NULL);
    if (!strcmp(cls, "web") || !strcmp(cls, "phone") || !strcmp(cls, "pay") || !strcmp(cls, "desktop")) { if (!meta_flag(sid, "taint_web")) asst_meta_set(sid, "taint_web", "true"); }   /* 手机/桌面屏幕上的字和网页一样是别人写的 */
    else if (!strcmp(cls, "db")) { if (!meta_flag(sid, "taint_priv")) asst_meta_set(sid, "taint_priv", "true"); }   /* 库里的是用户自己的数据, 和读工作区外的私有文件同级 */
    else if ((!strcmp(cls, "read") || !strcmp(cls, "exec")) && path && !asst_under(path, work) && !(asst_skills[0] && asst_under(path, asst_skills))) { if (!meta_flag(sid, "taint_priv")) asst_meta_set(sid, "taint_priv", "true"); }   /* 技能是用户装的, 读它不算读私有文件 */
}

void asst_guard_spec_for(const char *sid, const asst_gres *r, bool exec, asst_sbx_spec *sp) {
    memset(sp, 0, sizeof *sp);
    sp->timeout_s = exec ? 0 : 30;   /* exec 的超时由调用方按 bash 参数设 */
    sp->exec = exec;
    char work[ASST_PATH], scratch[ASST_PATH]; asst_project proj;
    asst_session_roots(sid, work, sizeof work, scratch, sizeof scratch, &proj);
    asst_sbx_add(sp, true, work);
    if (proj.id[0] && strcmp(scratch, work)) asst_sbx_add(sp, true, scratch);
    if (asst_skills[0]) asst_sbx_add(sp, false, asst_skills);   /* 技能文件夹只读: run 能跑里面的脚本、read_file 能读参考资料, 写不进去 */
    char d[ASST_PATH]; bool w;
    for (int i = 0; asst_policy_dir(i, d, sizeof d, &w); i++) asst_sbx_add(sp, w, d);
    if (exec || !r->path[0] || asst_under(r->path, work)) return;
    /* 这一次点名的目标: 读 = 它本身; 写 = 它最近一个存在的上级目录(要在里面建临时文件再 rename) */
    if (!r->rw) { asst_sbx_add(sp, false, r->path); return; }
    char p[ASST_PATH]; snprintf(p, sizeof p, "%s", r->path);
    for (;;) { char *sl = strrchr(p, '/'); if (!sl || sl == p) break; *sl = 0; if (asst_sbx_add(sp, true, p)) break; }
}

void asst_guard_spec(const asst_gres *r, bool exec, asst_sbx_spec *sp) { asst_guard_spec_for(NULL, r, exec, sp); }
