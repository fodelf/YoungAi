/* sbx_desktop_guard.c — Skydive 桌面操控的确定性守门(参照 sbx_pay.c 架构):
 *   ① 密码框(AXSecureTextField)与口令类文本 → 直接拒(ASST_DENY), 密码绝不经模型输入;
 *   ② 敏感凭证应用(Keychain Access / 1Password / Passwords / Bitwarden / KeePassXC)内点击/按键/输入 → 一次性红卡审批;
 *   ③ 破坏性快捷键(Cmd+Q / Cmd+Delete / Cmd+Shift+Delete / Cmd+Option+Esc) → 一次性红卡审批;
 *   ④ 点击落点命中高危按钮(付款/支付/转账/下单/永久删除/清空废纸篓/发送资金/Checkout/Pay/Erase) → 一次性红卡审批并带现场截图与落点坐标;
 *   ⑤ 仅看屏(desktop_screen)与纯透明标注(desktop_annotate)不修改系统状态, 开着 Skydive 即放行。 */
#include "../assistant/asst_desktop.h"
#include <ctype.h>
#include <strings.h>

static bool ci_has(const char *hay, const char *needle) {
    if (!hay || !needle || !needle[0]) return false;
    const size_t nl = strlen(needle);
    for (const char *p = hay; *p; p++) {
        size_t i = 0;
        while (i < nl && p[i] && tolower((unsigned char)p[i]) == tolower((unsigned char)needle[i])) i++;
        if (i == nl) return true;
    }
    return false;
}

static bool is_sensitive_app(const char *app, const char *bundle) {
    static const char *const APPS[] = {
        "Keychain Access", "钥匙串访问", "Passwords", "密码", "1Password", "Bitwarden", "KeePass", "LastPass", "Dashlane", NULL
    };
    for (int i = 0; APPS[i]; i++) {
        if ((app && ci_has(app, APPS[i])) || (bundle && ci_has(bundle, APPS[i]))) return true;
    }
    return false;
}

static const char *hit_risky_label(const char *label) {
    if (!label || !label[0]) return NULL;
    static const char *const RISKY[] = {
        "确认支付", "立即支付", "付款", "转账", "确认下单", "立即购买", "提交订单", "结算",
        "永久删除", "彻底删除", "清空废纸篓", "抹掉", "格式化", "恢复出厂",
        "Confirm Payment", "Pay Now", "Place Order", "Transfer", "Send Money", "Purchase",
        "Checkout", "Delete Permanently", "Empty Trash", "Erase All", "Format Disk", NULL
    };
    for (int i = 0; RISKY[i]; i++) if (ci_has(label, RISKY[i])) return RISKY[i];
    return NULL;
}

static bool is_risky_hotkey(const char *combo) {
    if (!combo || !combo[0]) return false;
    const bool cmd = ci_has(combo, "cmd") || ci_has(combo, "command") || ci_has(combo, "meta");
    if (!cmd) return false;
    char norm[128]; snprintf(norm, sizeof norm, "%s", combo);
    bool has_q = false, has_del = false, has_esc = false, has_opt = false;
    for (char *s = norm, *tok; (tok = strsep(&s, "+")); ) {
        while (*tok == ' ') tok++;
        if (!strcasecmp(tok, "q")) has_q = true;
        else if (!strcasecmp(tok, "backspace") || !strcasecmp(tok, "delete") || !strcasecmp(tok, "forwarddelete")) has_del = true;
        else if (!strcasecmp(tok, "esc") || !strcasecmp(tok, "escape")) has_esc = true;
        else if (!strcasecmp(tok, "opt") || !strcasecmp(tok, "option") || !strcasecmp(tok, "alt")) has_opt = true;
    }
    return has_q || has_del || (has_opt && has_esc);
}

void asst_desktop_guard_judge(const char *tool, const char *args, const asst_desk_snap *frame,
                              bool focused_secure, asst_desk_sig *sig) {
    memset(sig, 0, sizeof *sig);
    sig->x = sig->y = -1;
    if (frame) {
        snprintf(sig->app, sizeof sig->app, "%s", frame->app);
        snprintf(sig->shot, sizeof sig->shot, "%s", frame->shot_rel);
        sig->w = frame->width;
        sig->h = frame->height;
    }
    if (!tool || !strcmp(tool, "desktop_screen") || !strcmp(tool, "desktop_annotate") || !strcmp(tool, "desktop_scroll")) return;
    const bool sec_app = frame && is_sensitive_app(frame->app, frame->bundle);
    const bool sec_field = focused_secure || (frame && frame->focused_secure);
    if (!strcmp(tool, "desktop_type")) {
        char *txt = NULL; asst_jstr(args ? args : "{}", "text", &txt);
        if (sec_field) {
            sig->deny = true; sig->secure = true;
            snprintf(sig->why, sizeof sig->why, "refused to type into a password / secure text field; type passwords yourself");
        } else if (txt && asst_secret_like(txt)) {
            sig->deny = true; sig->secure = true;
            snprintf(sig->why, sizeof sig->why, "the text looks like a password, key or card number");
        } else if (sec_app) {
            sig->hit = true; sig->secure = true;
            snprintf(sig->why, sizeof sig->why, "typing inside sensitive credential app (%s)", frame->app);
        }
        free(txt);
        return;
    }
    if (!strcmp(tool, "desktop_key")) {
        char *k = NULL; asst_jstr(args ? args : "{}", "key", &k);
        if (k && is_risky_hotkey(k)) {
            sig->hit = true;
            snprintf(sig->text, sizeof sig->text, "%s", k);
            snprintf(sig->why, sizeof sig->why, "destructive or quit shortcut (%s)", k);
        } else if (sec_app) {
            sig->hit = true; sig->secure = true;
            snprintf(sig->why, sizeof sig->why, "key press inside sensitive credential app (%s)", frame->app);
        }
        free(k);
        return;
    }
    if (!strcmp(tool, "desktop_click") || !strcmp(tool, "desktop_drag")) {
        long x = -1, y = -1;
        if (!strcmp(tool, "desktop_click")) { asst_jint(args, "x", &x); asst_jint(args, "y", &y); }
        else { asst_jint(args, "x2", &x); asst_jint(args, "y2", &y); }
        sig->x = (int)x; sig->y = (int)y;
        char lbl[128] = "";
        if (frame && x >= 0 && y >= 0 && asst_desktop_hit(frame, (int)x, (int)y, lbl, sizeof lbl)) {
            snprintf(sig->text, sizeof sig->text, "%s", lbl);
            const char *kw = hit_risky_label(lbl);
            if (kw) {
                sig->hit = true;
                snprintf(sig->why, sizeof sig->why, "high-risk action \"%s\" on %s", lbl, frame->app[0] ? frame->app : "desktop");
                return;
            }
        }
        if (sec_app) {
            sig->hit = true; sig->secure = true;
            snprintf(sig->why, sizeof sig->why, "clicking inside sensitive credential app (%s)", frame->app);
        }
    }
}

void asst_desktop_guard_check(const char *tool, const char *args, asst_desk_sig *sig) {
    asst_desk_snap last;
    const bool have = asst_desktop_last_frame(&last);
    const bool sec = !strcmp(tool, "desktop_type") && asst_desk_os_focused_secure();
    asst_desktop_guard_judge(tool, args, have ? &last : NULL, sec, sig);
    asst_desktop_snap_free(&last);
}

void asst_desktop_guard_extra(const asst_desk_sig *sig, char *out, size_t n) {
    ds4_buf b = {0};
    ds4_buf_puts(&b, "{\"app\":"); ds4_json_escape(&b, sig->app[0] ? sig->app : "Desktop");
    ds4_buf_printf(&b, ",\"secure\":%s,\"screen\":", sig->secure ? "true" : "false");
    ds4_json_escape(&b, sig->shot);
    if (sig->x >= 0 && sig->y >= 0) ds4_buf_printf(&b, ",\"at\":[%d,%d]", sig->x, sig->y);
    if (sig->w > 0 && sig->h > 0) ds4_buf_printf(&b, ",\"w\":%d,\"h\":%d", sig->w, sig->h);
    ds4_buf_puts(&b, ",\"hit\":"); ds4_json_escape(&b, sig->text[0] ? sig->text : sig->why);
    ds4_buf_puts(&b, ",\"amounts\":[]}");
    snprintf(out, n, "%s", b.ptr ? b.ptr : "{}");
    ds4_buf_free(&b);
}
