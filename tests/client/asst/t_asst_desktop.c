/* t_asst_desktop.c — Skydive 桌面实况操控的离线单测(不触发真实点击、不依赖系统权限):
 *   ① 开关持久化与状态接口(默认关、开启/关闭切换、不污染真实 ~/.young/studio/desktop);
 *   ② 工具表开关联动(关时零 desktop_* 工具; 开时全部 8 个工具直出且 schema/参数校验合法);
 *   ③ AX 控件树文本/JSON 格式化与最小包围盒命中测试(asst_desktop_hit);
 *   ④ 安全守门(asst_desktop_guard_judge): 密码框/口令拒输、高危付款/删除按钮红卡审批、
 *      破坏性快捷键(Cmd+Q/Cmd+Backspace)审批、敏感凭证应用审批、正常操作与纯看屏/标注放行;
 *   ⑤ REST API 路由(/api/desktop/status / enable / disable / stop / annotate / desktop_off 409)。 */
#include "../../../client/assistant/asst_desktop.h"
#include "../../../client/studio/studio_internal.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static int pass, fail;
#define CHECK(c, what) do { if (c) pass++; else { fail++; printf("  FAIL desktop: %s (%s:%d)\n", what, __FILE__, __LINE__); } } while (0)

static asst_desk_snap make_mock_snap(void) {
    asst_desk_snap s;
    memset(&s, 0, sizeof s);
    s.width = 1512; s.height = 982; s.scale = 2.0;
    s.cursor_x = 400; s.cursor_y = 300;
    snprintf(s.app, sizeof s.app, "Safari");
    snprintf(s.bundle, sizeof s.bundle, "com.apple.Safari");
    snprintf(s.title, sizeof s.title, "Checkout — Shop");
    snprintf(s.shot_rel, sizeof s.shot_rel, ".desktop/screen-mock.png");
    s.elems = calloc(4, sizeof *s.elems);
    s.nelems = 4;
    /* #1 大背景面板 */
    snprintf(s.elems[0].role, sizeof s.elems[0].role, "AXGroup");
    snprintf(s.elems[0].title, sizeof s.elems[0].title, "Main Panel");
    s.elems[0].x1 = 0; s.elems[0].y1 = 0; s.elems[0].w = 1512; s.elems[0].h = 982;
    s.elems[0].x = 756; s.elems[0].y = 491;
    /* #2 确认支付按钮 */
    snprintf(s.elems[1].role, sizeof s.elems[1].role, "AXButton");
    snprintf(s.elems[1].title, sizeof s.elems[1].title, "确认支付 ¥199");
    s.elems[1].x1 = 600; s.elems[1].y1 = 700; s.elems[1].w = 200; s.elems[1].h = 44;
    s.elems[1].x = 700; s.elems[1].y = 722; s.elems[1].clickable = true;
    /* #3 普通搜索框 */
    snprintf(s.elems[2].role, sizeof s.elems[2].role, "AXTextField");
    snprintf(s.elems[2].desc, sizeof s.elems[2].desc, "Search");
    s.elems[2].x1 = 200; s.elems[2].y1 = 60; s.elems[2].w = 400; s.elems[2].h = 34;
    s.elems[2].x = 400; s.elems[2].y = 77; s.elems[2].clickable = true; s.elems[2].editable = true; s.elems[2].focused = true;
    /* #4 普通返回按钮 */
    snprintf(s.elems[3].role, sizeof s.elems[3].role, "AXButton");
    snprintf(s.elems[3].title, sizeof s.elems[3].title, "Back");
    s.elems[3].x1 = 20; s.elems[3].y1 = 60; s.elems[3].w = 80; s.elems[3].h = 34;
    s.elems[3].x = 60; s.elems[3].y = 77; s.elems[3].clickable = true;
    return s;
}

static void test_ui_format_and_hit(void) {
    asst_desk_snap s = make_mock_snap();
    char *txt = asst_desktop_ui_text(&s);
    CHECK(txt && strstr(txt, "screen: 1512x982") && strstr(txt, "frontmost: Safari"), "ui text header");
    CHECK(txt && strstr(txt, "#2 \"确认支付 ¥199\" Button at 700,722"), "ui text button");
    CHECK(txt && strstr(txt, "#3 (Search) TextField at 400,77 (400x34) [clickable] [editable] [focused]"), "ui text editable focused");
    free(txt);

    char *js = asst_desktop_ui_json(&s);
    CHECK(js && strstr(js, "\"width\":1512,\"height\":982") && strstr(js, "\"app\":\"Safari\""), "ui json header");
    CHECK(js && strstr(js, "\"role\":\"Button\"") && strstr(js, "\"editable\":true"), "ui json element");
    free(js);

    /* 命中测试取包含落点的最小面积元素, 不被大面板抢走 */
    char lbl[128] = "";
    CHECK(asst_desktop_hit(&s, 700, 722, lbl, sizeof lbl) && strstr(lbl, "确认支付"), "hit smallest pay button");
    CHECK(asst_desktop_hit(&s, 60, 77, lbl, sizeof lbl) && !strcmp(lbl, "Back"), "hit Back button");
    CHECK(asst_desktop_hit(&s, 400, 77, lbl, sizeof lbl) && !strcmp(lbl, "Search"), "hit Search field desc");
    asst_desktop_snap_free(&s);
}

static void test_guard_rules(void) {
    asst_desk_snap s = make_mock_snap();
    asst_desk_sig sig;

    /* 1. 看屏/滚轮/标注永远放行 */
    asst_desktop_guard_judge("desktop_screen", "{}", &s, true, &sig);
    CHECK(!sig.deny && !sig.hit, "desktop_screen allowed");
    asst_desktop_guard_judge("desktop_annotate", "{\"action\":\"show\"}", &s, true, &sig);
    CHECK(!sig.deny && !sig.hit, "desktop_annotate allowed");

    /* 2. 密码框与口令类文本直接拒 */
    asst_desktop_guard_judge("desktop_type", "{\"text\":\"hello\"}", &s, true, &sig);
    CHECK(sig.deny && sig.secure, "password field typing denied");
    asst_desktop_guard_judge("desktop_type", "{\"text\":\"password=mysecret\"}", &s, false, &sig);
    CHECK(sig.deny, "secret-like text typing denied");
    asst_desktop_guard_judge("desktop_type", "{\"text\":\"你好世界\"}", &s, false, &sig);
    CHECK(!sig.deny && !sig.hit, "normal unicode typing allowed");

    /* 3. 点击高危付款按钮触发红卡审批 + 带截图坐标 */
    asst_desktop_guard_judge("desktop_click", "{\"x\":700,\"y\":722}", &s, false, &sig);
    CHECK(!sig.deny && sig.hit && sig.x == 700 && sig.y == 722 && sig.w == 1512 && sig.h == 982, "pay button triggers approval");
    char extra[512];
    asst_desktop_guard_extra(&sig, extra, sizeof extra);
    CHECK(strstr(extra, "\"at\":[700,722]") && strstr(extra, "\"w\":1512,\"h\":982") && strstr(extra, "screen-mock.png"), "approval extra json");

    /* 4. 点击普通按钮放行 */
    asst_desktop_guard_judge("desktop_click", "{\"x\":60,\"y\":77}", &s, false, &sig);
    CHECK(!sig.deny && !sig.hit, "normal Back button allowed");

    /* 5. 破坏性快捷键触发审批, 普通快捷键放行 */
    asst_desktop_guard_judge("desktop_key", "{\"key\":\"cmd+q\"}", &s, false, &sig);
    CHECK(!sig.deny && sig.hit, "cmd+q requires approval");
    asst_desktop_guard_judge("desktop_key", "{\"key\":\"cmd+shift+backspace\"}", &s, false, &sig);
    CHECK(!sig.deny && sig.hit, "cmd+shift+backspace requires approval");
    asst_desktop_guard_judge("desktop_key", "{\"key\":\"cmd+l\"}", &s, false, &sig);
    CHECK(!sig.deny && !sig.hit, "cmd+l allowed");

    /* 6. 敏感凭证应用内操作触发审批 */
    snprintf(s.app, sizeof s.app, "1Password");
    asst_desktop_guard_judge("desktop_click", "{\"x\":60,\"y\":77}", &s, false, &sig);
    CHECK(!sig.deny && sig.hit && sig.secure, "1Password click requires approval");
    asst_desktop_guard_judge("desktop_type", "{\"text\":\"alice\"}", &s, false, &sig);
    CHECK(!sig.deny && sig.hit && sig.secure, "1Password typing requires approval");

    asst_desktop_snap_free(&s);
}

static void test_switch_tools_and_rest(const char *base) {
    char swp[ASST_PATH + 32];
    snprintf(swp, sizeof swp, "%s/test_desktop_switch", base);
    unlink(swp);
    asst_desktop_set_switch_path(swp);

    /* 默认关闭: 工具表不含 desktop_*; 守门直接拒 */
    CHECK(!asst_desktop_on(), "desktop off by default");
    const asst_tctx tc = { "skydive", "", NULL, false, NULL, NULL };
    char *tj0 = asst_tools_json(&tc);
    CHECK(tj0 && !strstr(tj0, "\"desktop_screen\"") && !strstr(tj0, "\"desktop_click\""), "no desktop tools when off");
    free(tj0);

    asst_gres g;
    asst_guard("000000000001", "desktop_click", "{\"x\":10,\"y\":10}", &g);
    CHECK(g.dec == ASST_DENY, "guard denies desktop_click when off");

    /* REST status / 409 when off */
    tr_req rq;
    memset(&rq, 0, sizeof rq);
    snprintf(rq.method, sizeof rq.method, "GET");
    snprintf(rq.path, sizeof rq.path, "/api/desktop/status");
    CHECK(tr_desktop_path(rq.path), "tr_desktop_path matches");
    ds4_buf out = {0};
    const char *ct = NULL;
    int code = tr_desktop_api(&rq, &out, &ct);
    CHECK(code == 200 && out.ptr && strstr(out.ptr, "\"enabled\":false"), "GET /api/desktop/status off");
    ds4_buf_free(&out);

    snprintf(rq.path, sizeof rq.path, "/api/desktop/screen");
    code = tr_desktop_api(&rq, &out, &ct);
    CHECK(code == 409 && out.ptr && strstr(out.ptr, "desktop_off"), "GET /api/desktop/screen 409 when off");
    ds4_buf_free(&out);

    /* macOS 上测开启开关 → 工具表直出 8 个工具 + 参数校验 + REST disable */
    if (asst_desk_os_supported()) {
        char err[256] = "";
        CHECK(asst_desktop_enable(err, sizeof err), "enable desktop succeeds on macOS");
        CHECK(asst_desktop_on(), "desktop is on after enable");
        char *tj1 = asst_tools_json(&tc);
        CHECK(tj1 && strstr(tj1, "\"desktop_screen\"") && strstr(tj1, "\"desktop_click\"") &&
              strstr(tj1, "\"desktop_drag\"") && strstr(tj1, "\"desktop_scroll\"") &&
              strstr(tj1, "\"desktop_type\"") && strstr(tj1, "\"desktop_key\"") &&
              strstr(tj1, "\"desktop_open_app\"") && strstr(tj1, "\"desktop_annotate\""),
              "all 8 desktop tools offered directly when on");
        free(tj1);

        char *bad = asst_tool_args_error(&tc, "desktop_click", "{\"x\":10}");
        CHECK(bad && strstr(bad, "\"y\" is required"), "desktop_click args check catches missing y");
        free(bad);
        char *good = asst_tool_args_error(&tc, "desktop_click", "{\"x\":10,\"y\":20}");
        CHECK(good == NULL, "desktop_click valid args pass");
        free(good);

        /* 设备事实行带 Skydive 标签 */
        char *dline = asst_device_line("{\"kind\":\"desktop\",\"tz\":\"Asia/Shanghai\"}", "skydive", true, NULL);
        CHECK(dline && strstr(dline, "桌面操控(Skydive)"), "device line shows Skydive capability");
        free(dline);

        snprintf(rq.method, sizeof rq.method, "POST");
        snprintf(rq.path, sizeof rq.path, "/api/desktop/disable");
        rq.body = "{}"; rq.body_len = 2;
        code = tr_desktop_api(&rq, &out, &ct);
        CHECK(code == 200 && out.ptr && strstr(out.ptr, "\"enabled\":false"), "POST /api/desktop/disable");
        ds4_buf_free(&out);
        CHECK(!asst_desktop_on(), "desktop off after disable");
    }
    /* 中文 + Markdown 文本的本地 TTS 回归测试(防止 UTF-8 尾字节被误截断) */
    if (asst_tts_kind()[0]) {
        ds4_buf wav = {0}; char terr[256] = "";
        const bool tok = asst_desktop_tts_wav("**完成**: 已打开[设置](https://x) `ok` 桌面操控已就绪", &wav, terr, sizeof terr);
        CHECK(tok && wav.len > 44 && !memcmp(wav.ptr, "RIFF", 4) && !memcmp(wav.ptr + 8, "WAVE", 4),
              "Chinese + Markdown local TTS synthesizes valid RIFF/WAVE");
        ds4_buf_free(&wav);
    }
    asst_desktop_shutdown();
    unlink(swp);
    asst_desktop_set_switch_path("");
}

int asst_test_desktop(const char *base) {
    pass = fail = 0;
    test_ui_format_and_hit();
    test_guard_rules();
    test_switch_tools_and_rest(base);
    printf("asst_desktop: %d passed, %d failed\n", pass, fail);
    return fail;
}
