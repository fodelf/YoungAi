/* client_skydive_mac.m — macOS 原生桌面客户端(young)的 Skydive 悬浮迷你条与系统全局唤起热键:
 * 1. 悬浮迷你条: 将现有工作台窗口平滑收拢为置顶跨空间悬浮条(复用 studio.html 原有输入框、语音与停止键),
 *    退出悬浮时精确还原原窗口尺寸与层级。
 * 2. 系统全局热键(Carbon RegisterEventHotKey): 无需辅助功能权限即可在任意应用/全屏空间全局响应,
 *    默认 Option+Space(避开 Spotlight 与中文输入法 Ctrl+Space), 可在设置页切换并实时反馈冲突状态。
 *    唤起时置顶切入悬浮条并交由页面开启 Skydive/免提语音; 悬浮态再按一次立刻停麦收起并交还焦点。 */
#ifdef __APPLE__
#import <Carbon/Carbon.h>
#import <Cocoa/Cocoa.h>
#import <WebKit/WebKit.h>
#import <stdbool.h>
#import <string.h>

static bool g_floating;
static NSRect g_saved_frame;
static NSSize g_saved_min;

static __weak NSWindow *g_win;
static __weak WKWebView *g_wv;
static EventHotKeyRef g_hk_ref;
static EventHandlerRef g_hk_handler;
static char g_hk_combo[32] = "opt+space";
static bool g_hk_ok;
static char g_hk_err[128];
static id g_esc_mon;
static NSTimeInterval g_esc_t0;

extern void ds4_mac_skydive_host_start(void);
extern void ds4_mac_skydive_host_stop(void);

static void notify_hotkey_status(void) {
    WKWebView *wv = g_wv;
    if (!wv) return;
    NSString *combo = [NSString stringWithUTF8String:g_hk_combo];
    NSString *err = [NSString stringWithUTF8String:g_hk_err];
    NSDictionary *d = @{ @"combo": combo ?: @"", @"ok": @(g_hk_ok), @"err": err ?: @"" };
    NSData *jd = [NSJSONSerialization dataWithJSONObject:d options:0 error:nil];
    if (!jd) return;
    NSString *js = [NSString stringWithFormat:
        @"window.__skydiveHotkeyStatus && window.__skydiveHotkeyStatus(%@);",
        [[NSString alloc] initWithData:jd encoding:NSUTF8StringEncoding]];
    dispatch_async(dispatch_get_main_queue(), ^{
        [wv evaluateJavaScript:js completionHandler:nil];
    });
}

void ds4_mac_set_skydive_float(NSWindow *win, bool on) {
    if (!win) return;
    if (on == g_floating) return;
    if (on) {
        g_saved_frame = win.frame;
        g_saved_min = win.minSize;
        NSScreen *scr = win.screen ?: [NSScreen mainScreen];
        NSRect vf = scr ? scr.visibleFrame : NSMakeRect(0, 0, 1440, 900);
        CGFloat w = MIN(740.0, MAX(480.0, vf.size.width - 48.0));
        CGFloat h = 196.0;
        NSRect target = NSMakeRect(NSMidX(vf) - w * 0.5, vf.origin.y + 24.0, w, h);
        win.minSize = NSMakeSize(440.0, 136.0);
        win.level = NSFloatingWindowLevel;
        win.collectionBehavior |= NSWindowCollectionBehaviorCanJoinAllSpaces | NSWindowCollectionBehaviorMoveToActiveSpace;
        [win setFrame:target display:YES animate:YES];
        g_floating = true;
    } else {
        win.level = NSNormalWindowLevel;
        win.collectionBehavior &= ~(NSWindowCollectionBehaviorCanJoinAllSpaces | NSWindowCollectionBehaviorMoveToActiveSpace);
        win.minSize = (g_saved_min.width > 0 && g_saved_min.height > 0) ? g_saved_min : NSMakeSize(720.0, 520.0);
        if (g_saved_frame.size.width >= 400.0 && g_saved_frame.size.height >= 300.0) {
            [win setFrame:g_saved_frame display:YES animate:YES];
        }
        g_floating = false;
    }
}

static bool parse_combo(const char *s, UInt32 *vk, UInt32 *mods) {
    if (!s || !s[0] || !strcmp(s, "off") || !strcmp(s, "none")) return false;
    *vk = kVK_Space;
    *mods = 0;
    if (!strcmp(s, "opt+space")) { *mods = optionKey; return true; }
    if (!strcmp(s, "ctrl+space")) { *mods = controlKey; return true; }
    if (!strcmp(s, "ctrl+opt+space")) { *mods = controlKey | optionKey; return true; }
    if (!strcmp(s, "cmd+shift+space")) { *mods = cmdKey | shiftKey; return true; }
    return false;
}

static void on_hotkey_fired(void) {
    NSWindow *win = g_win;
    WKWebView *wv = g_wv;
    if (!win || !wv) return;
    const BOOL active = [NSApp isActive] && [win isVisible] && ![win isMiniaturized];
    if (active && g_floating) {
        [wv evaluateJavaScript:@"window.__skydiveHotkey && window.__skydiveHotkey('dismiss');" completionHandler:nil];
        return;
    }
    if ([win isMiniaturized]) [win deminiaturize:nil];
    [win makeKeyAndOrderFront:nil];
    [NSApp activateIgnoringOtherApps:YES];
    [wv evaluateJavaScript:@"window.__skydiveHotkey && window.__skydiveHotkey('summon');" completionHandler:nil];
}

static OSStatus hk_callback(EventHandlerCallRef next, EventRef ev, void *ud) {
    (void)next; (void)ud;
    EventHotKeyID hid = {0};
    if (GetEventParameter(ev, kEventParamDirectObject, typeEventHotKeyID, NULL, sizeof hid, NULL, &hid) == noErr &&
        hid.signature == 'YNGD' && hid.id == 1) {
        dispatch_async(dispatch_get_main_queue(), ^{ on_hotkey_fired(); });
    }
    return noErr;
}

static void register_hotkey(const char *combo) {
    if (g_hk_ref) { UnregisterEventHotKey(g_hk_ref); g_hk_ref = NULL; }
    snprintf(g_hk_combo, sizeof g_hk_combo, "%s", (combo && combo[0]) ? combo : "off");
    g_hk_err[0] = 0;
    if (!strcmp(g_hk_combo, "off") || !strcmp(g_hk_combo, "none")) {
        g_hk_ok = true;
        notify_hotkey_status();
        return;
    }
    UInt32 vk = 0, mods = 0;
    if (!parse_combo(g_hk_combo, &vk, &mods)) {
        g_hk_ok = false;
        snprintf(g_hk_err, sizeof g_hk_err, "unsupported hotkey");
        notify_hotkey_status();
        return;
    }
    if (!g_hk_handler) {
        EventTypeSpec spec = { kEventClassKeyboard, kEventHotKeyPressed };
        InstallApplicationEventHandler(NewEventHandlerUPP(hk_callback), 1, &spec, NULL, &g_hk_handler);
    }
    EventHotKeyID hid = { 'YNGD', 1 };
    const OSStatus st = RegisterEventHotKey(vk, mods, hid, GetApplicationEventTarget(), 0, &g_hk_ref);
    if (st != noErr) {
        g_hk_ref = NULL;
        g_hk_ok = false;
        snprintf(g_hk_err, sizeof g_hk_err, "shortcut conflict (OSStatus %d)", (int)st);
    } else {
        g_hk_ok = true;
    }
    notify_hotkey_status();
}

void ds4_mac_skydive_attach(NSWindow *win, WKWebView *wv) {
    g_win = win;
    g_wv = wv;
    ds4_mac_skydive_host_start();
    register_hotkey(g_hk_combo);
    if (!g_esc_mon) {
        g_esc_mon = [NSEvent addGlobalMonitorForEventsMatchingMask:NSEventMaskKeyDown handler:^(NSEvent *ev) {
            if (ev.keyCode != 53 /* Escape */) return;
            NSTimeInterval now = [NSDate timeIntervalSinceReferenceDate];
            if (now - g_esc_t0 <= 0.55) {
                g_esc_t0 = 0;
                WKWebView *v = g_wv;
                if (v) dispatch_async(dispatch_get_main_queue(), ^{
                    [v evaluateJavaScript:@"window.__skydiveAbort && window.__skydiveAbort('double_esc');" completionHandler:nil];
                });
            } else {
                g_esc_t0 = now;
            }
        }];
    }
}

void ds4_mac_skydive_detach(void) {
    if (g_esc_mon) { [NSEvent removeMonitor:g_esc_mon]; g_esc_mon = nil; }
    if (g_hk_ref) { UnregisterEventHotKey(g_hk_ref); g_hk_ref = NULL; }
    if (g_hk_handler) { RemoveEventHandler(g_hk_handler); g_hk_handler = NULL; }
    ds4_mac_skydive_host_stop();
    g_win = nil;
    g_wv = nil;
    g_floating = false;
}

bool ds4_mac_skydive_handle_msg(NSWindow *win, WKWebView *wv, NSString *msgStr) {
    if (!msgStr || ![msgStr containsString:@"\"skydive_"]) return false;
    NSData *d = [msgStr dataUsingEncoding:NSUTF8StringEncoding];
    NSDictionary *obj = d ? [NSJSONSerialization JSONObjectWithData:d options:0 error:nil] : nil;
    NSString *type = [obj isKindOfClass:[NSDictionary class]] ? obj[@"type"] : nil;
    if (![type isKindOfClass:[NSString class]]) return false;
    if ([type isEqualToString:@"skydive_float"]) {
        ds4_mac_set_skydive_float(win, [obj[@"on"] boolValue]);
        return true;
    }
    if ([type isEqualToString:@"skydive_hide"]) {
        if (g_floating) ds4_mac_set_skydive_float(win, false);
        [NSApp hide:nil];
        return true;
    }
    if ([type isEqualToString:@"skydive_hotkey"]) {
        g_win = win;
        g_wv = wv;
        NSString *combo = [obj[@"combo"] isKindOfClass:[NSString class]] ? obj[@"combo"] : @"opt+space";
        register_hotkey(combo.UTF8String);
        return true;
    }
    return false;
}
#endif
