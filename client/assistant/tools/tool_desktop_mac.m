/* tool_desktop_mac.m — macOS 原生 Skydive 感知与操控后端(Objective-C ARC):
 *   - 抓屏: macOS 14+ ScreenCaptureKit (SCScreenshotManager, 排除自身 HUD 窗口, 按 1x 逻辑点输出使像素与坐标 1:1)
 *   - 控件树: ApplicationServices AXUIElement (递归限深限数提取按钮/输入框/链接/菜单与精确坐标 + 密码框识别)
 *   - 输入注入: CoreGraphics CGEvent (点击/双击/右键/拖拽/滚轮/快捷键/中文安全粘贴)
 *   - 应用切换与系统权限引导: NSWorkspace + CGPreflightScreenCaptureAccess + AXIsProcessTrusted */
#ifdef __APPLE__
#import "../asst_desktop.h"
#import <AppKit/AppKit.h>
#import <ApplicationServices/ApplicationServices.h>
#import <CoreGraphics/CoreGraphics.h>
#import <ImageIO/ImageIO.h>
#import <ScreenCaptureKit/ScreenCaptureKit.h>
#import <UniformTypeIdentifiers/UniformTypeIdentifiers.h>
#import <ctype.h>
#import <unistd.h>

bool asst_desk_os_supported(void) { return true; }
const char *asst_desk_os_platform(void) { return "macos"; }

static bool g_sc_ok;

static bool need_ax(char *err, size_t errn) {
    if (AXIsProcessTrusted()) return true;
    if (err && errn) snprintf(err, errn, "macOS Accessibility permission not granted");
    return false;
}

static bool live_screen_perm(void) {
    @autoreleasepool {
        CFArrayRef list = CGWindowListCopyWindowInfo(kCGWindowListOptionOnScreenOnly | kCGWindowListExcludeDesktopElements, kCGNullWindowID);
        if (!list) return false;
        const pid_t me = getpid();
        bool ok = false;
        for (NSDictionary *w in (__bridge NSArray *)list) {
            pid_t pid = (pid_t)[w[(__bridge id)kCGWindowOwnerPID] intValue];
            int layer = [w[(__bridge id)kCGWindowLayer] intValue];
            NSString *owner = w[(__bridge id)kCGWindowOwnerName], *name = w[(__bridge id)kCGWindowName];
            if (pid == me || layer != 0 || !name.length) continue;
            if ([owner isEqualToString:@"Window Server"] || [owner isEqualToString:@"Dock"] ||
                [owner isEqualToString:@"Control Center"] || [owner isEqualToString:@"SystemUIServer"]) continue;
            ok = true; break;
        }
        CFRelease(list);
        return ok;
    }
}

void asst_desk_mac_probe_screen(void) {
    if (CGPreflightScreenCaptureAccess() || live_screen_perm()) { g_sc_ok = true; return; }
    @autoreleasepool {
        if (@available(macOS 14.0, *)) {
            dispatch_semaphore_t sem = dispatch_semaphore_create(0);
            __block bool ok = false;
            [SCShareableContent getShareableContentExcludingDesktopWindows:NO onScreenWindowsOnly:YES
                completionHandler:^(SCShareableContent *c, NSError *e) { ok = (c && !e && c.displays.count > 0); dispatch_semaphore_signal(sem); }];
            if (dispatch_semaphore_wait(sem, dispatch_time(DISPATCH_TIME_NOW, 1500LL * NSEC_PER_MSEC)) == 0) g_sc_ok = ok;
        }
    }
}

void asst_desk_mac_perms(bool *screen_perm, bool *ax_perm) {
    if (screen_perm) { if (!g_sc_ok && (CGPreflightScreenCaptureAccess() || live_screen_perm())) g_sc_ok = true; *screen_perm = g_sc_ok; }
    if (ax_perm) *ax_perm = AXIsProcessTrusted();
}

bool asst_desk_mac_request_perms(const char *which, char *err, size_t errn) {
    @autoreleasepool {
        if (!which || !which[0] || !strcmp(which, "screen")) {
            CGRequestScreenCaptureAccess();
            NSURL *u = [NSURL URLWithString:@"x-apple.systempreferences:com.apple.preference.security?Privacy_ScreenCapture"];
            if (u) [[NSWorkspace sharedWorkspace] openURL:u];
        }
        if (!which || !which[0] || !strcmp(which, "accessibility")) {
            NSDictionary *opts = @{ (__bridge id)kAXTrustedCheckOptionPrompt : @YES };
            AXIsProcessTrustedWithOptions((__bridge CFDictionaryRef)opts);
            NSURL *u = [NSURL URLWithString:@"x-apple.systempreferences:com.apple.preference.security?Privacy_Accessibility"];
            if (u) [[NSWorkspace sharedWorkspace] openURL:u];
        }
        (void)err; (void)errn;
        return true;
    }
}

void asst_desk_mac_screen_size(int *w, int *h, double *scale) {
    CGDirectDisplayID d = CGMainDisplayID();
    CGRect b = CGDisplayBounds(d);
    if (w) *w = (int)b.size.width;
    if (h) *h = (int)b.size.height;
    if (scale) {
        size_t pw = CGDisplayPixelsWide(d);
        *scale = (b.size.width > 0 && pw > 0) ? ((double)pw / (double)b.size.width) : 1.0;
    }
}

static void copy_ns(NSString *s, char *out, size_t n) {
    if (!out || !n) return;
    out[0] = 0;
    if (!s || !s.length) return;
    const char *u = [s UTF8String];
    if (u) snprintf(out, n, "%s", u);
}

static bool ax_copy_str(AXUIElementRef el, CFStringRef attr, char *out, size_t n) {
    out[0] = 0;
    CFTypeRef v = NULL;
    if (AXUIElementCopyAttributeValue(el, attr, &v) != kAXErrorSuccess || !v) return false;
    bool ok = false;
    if (CFGetTypeID(v) == CFStringGetTypeID()) {
        copy_ns((__bridge NSString *)v, out, n);
        ok = out[0] != 0;
    }
    CFRelease(v);
    return ok;
}

void asst_desk_mac_front_app(char *app, size_t an, char *bundle, size_t bn, char *title, size_t tn) {
    if (app && an) app[0] = 0;
    if (bundle && bn) bundle[0] = 0;
    if (title && tn) title[0] = 0;
    @autoreleasepool {
        NSRunningApplication *fa = [[NSWorkspace sharedWorkspace] frontmostApplication];
        if (!fa) return;
        copy_ns(fa.localizedName, app, an);
        copy_ns(fa.bundleIdentifier, bundle, bn);
        if (AXIsProcessTrusted() && title && tn) {
            AXUIElementRef appEl = AXUIElementCreateApplication(fa.processIdentifier);
            if (appEl) {
                CFTypeRef win = NULL;
                if (AXUIElementCopyAttributeValue(appEl, kAXFocusedWindowAttribute, &win) == kAXErrorSuccess && win) {
                    ax_copy_str((AXUIElementRef)win, kAXTitleAttribute, title, tn);
                    CFRelease(win);
                }
                CFRelease(appEl);
            }
        }
    }
}

bool asst_desk_mac_focused_secure(void) {
    if (!AXIsProcessTrusted()) return false;
    AXUIElementRef sys = AXUIElementCreateSystemWide();
    if (!sys) return false;
    CFTypeRef foc = NULL;
    bool sec = false;
    if (AXUIElementCopyAttributeValue(sys, kAXFocusedUIElementAttribute, &foc) == kAXErrorSuccess && foc) {
        char role[64] = "", sub[64] = "";
        ax_copy_str((AXUIElementRef)foc, kAXRoleAttribute, role, sizeof role);
        ax_copy_str((AXUIElementRef)foc, kAXSubroleAttribute, sub, sizeof sub);
        if (strstr(role, "Secure") || strstr(sub, "Secure")) sec = true;
        CFRelease(foc);
    }
    CFRelease(sys);
    return sec;
}

static bool encode_png(CGImageRef img, ds4_buf *out) {
    if (!img) return false;
    CFMutableDataRef data = CFDataCreateMutable(kCFAllocatorDefault, 0);
    if (!data) return false;
    CGImageDestinationRef dest = CGImageDestinationCreateWithData(data, (__bridge CFStringRef)UTTypePNG.identifier, 1, NULL);
    bool ok = false;
    if (dest) {
        CGImageDestinationAddImage(dest, img, NULL);
        ok = CGImageDestinationFinalize(dest);
        CFRelease(dest);
    }
    if (ok && CFDataGetLength(data) > 0) {
        ds4_buf_append(out, (const char *)CFDataGetBytePtr(data), (size_t)CFDataGetLength(data));
    }
    CFRelease(data);
    return ok && out->len > 0;
}

bool asst_desk_mac_capture_png(ds4_buf *png, int *w, int *h, double *scale, char *err, size_t errn) {
    asst_desk_mac_screen_size(w, h, scale);
    @autoreleasepool {
        if (@available(macOS 14.0, *)) {
            dispatch_semaphore_t sem = dispatch_semaphore_create(0);
            __block CGImageRef captured = NULL;
            __block NSString *cerr = nil;
            [SCShareableContent getShareableContentExcludingDesktopWindows:NO onScreenWindowsOnly:YES
                completionHandler:^(SCShareableContent *content, NSError *e) {
                    if (!content || e || content.displays.count == 0) {
                        cerr = e ? e.localizedDescription : @"no display";
                        dispatch_semaphore_signal(sem);
                        return;
                    }
                    CGDirectDisplayID mainID = CGMainDisplayID();
                    SCDisplay *disp = content.displays[0];
                    for (SCDisplay *d in content.displays) if (d.displayID == mainID) { disp = d; break; }
                    NSMutableArray<SCWindow *> *excl = [NSMutableArray array];
                    for (SCWindow *win in content.windows) {
                        NSString *an = win.owningApplication.applicationName ?: @"";
                        if ([an isEqualToString:@"young-skydive-hud"]) [excl addObject:win];
                    }
                    SCContentFilter *filter = [[SCContentFilter alloc] initWithDisplay:disp excludingWindows:excl];
                    SCStreamConfiguration *cfg = [SCStreamConfiguration new];
                    /* 按逻辑点分辨率抓取(上限 1920 宽): 体积小且与 AX/CGEvent 坐标 1:1 对应 */
                    size_t cw = (size_t)disp.width, ch = (size_t)disp.height;
                    if (cw > 1920 && ch > 0) { ch = (size_t)((double)ch * 1920.0 / (double)cw); cw = 1920; }
                    cfg.width = cw > 0 ? cw : 1280;
                    cfg.height = ch > 0 ? ch : 800;
                    cfg.showsCursor = YES;
                    cfg.scalesToFit = YES;
                    [SCScreenshotManager captureImageWithFilter:filter configuration:cfg
                        completionHandler:^(CGImageRef img, NSError *e2) {
                            if (img) captured = CGImageRetain(img);
                            else if (e2) cerr = e2.localizedDescription;
                            dispatch_semaphore_signal(sem);
                        }];
                }];
            if (dispatch_semaphore_wait(sem, dispatch_time(DISPATCH_TIME_NOW, 6LL * NSEC_PER_SEC)) != 0) {
                if (err && errn) snprintf(err, errn, "screen capture timed out");
                return false;
            }
            if (!captured) {
                g_sc_ok = false;
                if (err && errn) snprintf(err, errn, "%s", cerr.length ? cerr.UTF8String : "ScreenCaptureKit returned no image");
                return false;
            }
            g_sc_ok = true;
            const bool ok = encode_png(captured, png);
            CGImageRelease(captured);
            if (!ok && err && errn) snprintf(err, errn, "PNG encode failed");
            return ok;
        }
        if (err && errn) snprintf(err, errn, "ScreenCaptureKit requires macOS 14+");
        return false;
    }
}

/* ---- AXUIElement 树遍历 ---- */
typedef struct {
    asst_desk_elem *elems;
    int n, max, visited;
    int sw, sh;
    AXUIElementRef focused;
} ax_walk_ctx;

static bool ax_rect(AXUIElementRef el, CGRect *out) {
    CFTypeRef posv = NULL, szv = NULL;
    CGPoint pt = CGPointZero; CGSize sz = CGSizeZero;
    bool ok = false;
    if (AXUIElementCopyAttributeValue(el, kAXPositionAttribute, &posv) == kAXErrorSuccess && posv &&
        AXUIElementCopyAttributeValue(el, kAXSizeAttribute, &szv) == kAXErrorSuccess && szv) {
        if (AXValueGetValue((AXValueRef)posv, kAXValueTypeCGPoint, &pt) &&
            AXValueGetValue((AXValueRef)szv, kAXValueTypeCGSize, &sz)) {
            *out = CGRectMake(pt.x, pt.y, sz.width, sz.height);
            ok = sz.width >= 4 && sz.height >= 4;
        }
    }
    if (posv) CFRelease(posv);
    if (szv) CFRelease(szv);
    return ok;
}

static bool role_in(const char *r, const char *const *list) {
    for (int i = 0; list[i]; i++) if (!strcmp(r, list[i])) return true;
    return false;
}

static void ax_walk(AXUIElementRef el, ax_walk_ctx *cx, int depth) {
    if (!el || depth > 10 || cx->n >= cx->max || cx->visited >= 650) return;
    cx->visited++;
    char role[40] = "", sub[40] = "", title[128] = "", val[128] = "", desc[128] = "";
    ax_copy_str(el, kAXRoleAttribute, role, sizeof role);
    ax_copy_str(el, kAXSubroleAttribute, sub, sizeof sub);
    ax_copy_str(el, kAXTitleAttribute, title, sizeof title);
    ax_copy_str(el, kAXDescriptionAttribute, desc, sizeof desc);
    const bool sec = strstr(role, "Secure") || strstr(sub, "Secure");
    if (!sec) ax_copy_str(el, kAXValueAttribute, val, sizeof val);
    static const char *const CLICKABLE[] = {
        "AXButton", "AXMenuItem", "AXMenuBarItem", "AXMenuButton", "AXPopUpButton",
        "AXCheckBox", "AXRadioButton", "AXLink", "AXTab", "AXSegmentedControl",
        "AXDisclosureTriangle", "AXToolbarButton", "AXRow", "AXCell", NULL
    };
    static const char *const EDITABLE[] = { "AXTextField", "AXTextArea", "AXComboBox", "AXSearchField", "AXSecureTextField", NULL };
    const bool click = role_in(role, CLICKABLE);
    const bool edit = role_in(role, EDITABLE) || sec;
    const bool keep_text = !strcmp(role, "AXStaticText") && (title[0] || val[0]);
    CGRect rc;
    if ((click || edit || keep_text) && ax_rect(el, &rc)) {
        const int cxp = (int)(rc.origin.x + rc.size.width * 0.5);
        const int cyp = (int)(rc.origin.y + rc.size.height * 0.5);
        if (cxp >= 0 && cyp >= 0 && cxp <= cx->sw && cyp <= cx->sh && (title[0] || desc[0] || val[0] || edit)) {
            asst_desk_elem *e = &cx->elems[cx->n++];
            memset(e, 0, sizeof *e);
            snprintf(e->role, sizeof e->role, "%s", role);
            snprintf(e->title, sizeof e->title, "%s", title);
            snprintf(e->value, sizeof e->value, "%s", sec ? "" : val);
            snprintf(e->desc, sizeof e->desc, "%s", desc);
            e->x1 = (int)rc.origin.x; e->y1 = (int)rc.origin.y;
            e->w = (int)rc.size.width; e->h = (int)rc.size.height;
            e->x = cxp; e->y = cyp;
            e->clickable = click || edit; e->editable = edit; e->secure = sec;
            e->focused = cx->focused && CFEqual(el, cx->focused);
        }
    }
    CFTypeRef kids = NULL;
    if (AXUIElementCopyAttributeValue(el, kAXChildrenAttribute, &kids) == kAXErrorSuccess && kids) {
        if (CFGetTypeID(kids) == CFArrayGetTypeID()) {
            CFIndex cnt = CFArrayGetCount((CFArrayRef)kids);
            if (cnt > 80) cnt = 80;
            for (CFIndex i = 0; i < cnt && cx->n < cx->max && cx->visited < 650; i++) {
                ax_walk((AXUIElementRef)CFArrayGetValueAtIndex((CFArrayRef)kids, i), cx, depth + 1);
            }
        }
        CFRelease(kids);
    }
}

bool asst_desk_mac_ui_tree(asst_desk_snap *snap, int max_elems, char *err, size_t errn) {
    asst_desk_mac_screen_size(&snap->width, &snap->height, &snap->scale);
    asst_desk_mac_front_app(snap->app, sizeof snap->app, snap->bundle, sizeof snap->bundle, snap->title, sizeof snap->title);
    CGEventRef ev = CGEventCreate(NULL);
    if (ev) { CGPoint p = CGEventGetLocation(ev); snap->cursor_x = (int)p.x; snap->cursor_y = (int)p.y; CFRelease(ev); }
    if (!need_ax(err, errn)) return false;
    @autoreleasepool {
        NSRunningApplication *fa = [[NSWorkspace sharedWorkspace] frontmostApplication];
        if (!fa) { if (err && errn) snprintf(err, errn, "no frontmost application"); return false; }
        snap->focused_secure = asst_desk_mac_focused_secure();
        AXUIElementRef appEl = AXUIElementCreateApplication(fa.processIdentifier);
        if (!appEl) return false;
        AXUIElementRef sys = AXUIElementCreateSystemWide(); CFTypeRef foc = NULL, win = NULL;
        if (sys) { AXUIElementCopyAttributeValue(sys, kAXFocusedUIElementAttribute, &foc); CFRelease(sys); }
        ax_walk_ctx cx; memset(&cx, 0, sizeof cx);
        cx.elems = calloc((size_t)max_elems, sizeof *cx.elems);
        cx.max = max_elems; cx.sw = snap->width; cx.sh = snap->height; cx.focused = (AXUIElementRef)foc;
        if (AXUIElementCopyAttributeValue(appEl, kAXFocusedWindowAttribute, &win) == kAXErrorSuccess && win) { ax_walk((AXUIElementRef)win, &cx, 0); CFRelease(win); }
        else ax_walk(appEl, &cx, 0);
        if (foc) CFRelease(foc);
        CFRelease(appEl);
        snap->elems = cx.elems; snap->nelems = cx.n;
        return true;
    }
}

/* ---- CGEvent 原生输入注入 ---- */
static CGEventFlags parse_mods(const char *s) {
    CGEventFlags f = 0;
    if (!s || !s[0]) return 0;
    if (strcasestr(s, "cmd") || strcasestr(s, "command") || strcasestr(s, "meta")) f |= kCGEventFlagMaskCommand;
    if (strcasestr(s, "shift")) f |= kCGEventFlagMaskShift;
    if (strcasestr(s, "alt") || strcasestr(s, "opt")) f |= kCGEventFlagMaskAlternate;
    if (strcasestr(s, "ctrl") || strcasestr(s, "control")) f |= kCGEventFlagMaskControl;
    return f;
}

bool asst_desk_mac_click(int x, int y, const char *button, int clicks, const char *mods, char *err, size_t errn) {
    if (!need_ax(err, errn)) return false;
    if (clicks < 1) clicks = 1; else if (clicks > 3) clicks = 3;
    const bool right = button && !strcasecmp(button, "right"), mid = button && !strcasecmp(button, "middle");
    const CGMouseButton mb = right ? kCGMouseButtonRight : (mid ? kCGMouseButtonCenter : kCGMouseButtonLeft);
    const CGEventType downT = right ? kCGEventRightMouseDown : (mid ? kCGEventOtherMouseDown : kCGEventLeftMouseDown);
    const CGEventType upT = right ? kCGEventRightMouseUp : (mid ? kCGEventOtherMouseUp : kCGEventLeftMouseUp);
    const CGPoint pt = CGPointMake(x, y); const CGEventFlags fl = parse_mods(mods);
    CGEventRef mv = CGEventCreateMouseEvent(NULL, kCGEventMouseMoved, pt, kCGMouseButtonLeft);
    if (mv) { CGEventPost(kCGHIDEventTap, mv); CFRelease(mv); }
    usleep(25000);
    for (int i = 1; i <= clicks; i++) {
        CGEventRef dn = CGEventCreateMouseEvent(NULL, downT, pt, mb), up = CGEventCreateMouseEvent(NULL, upT, pt, mb);
        if (!dn || !up) { if (dn) CFRelease(dn); if (up) CFRelease(up); return false; }
        CGEventSetIntegerValueField(dn, kCGMouseEventClickState, i); CGEventSetIntegerValueField(up, kCGMouseEventClickState, i);
        if (fl) { CGEventSetFlags(dn, fl); CGEventSetFlags(up, fl); }
        CGEventPost(kCGHIDEventTap, dn); usleep(20000); CGEventPost(kCGHIDEventTap, up);
        CFRelease(dn); CFRelease(up);
        if (i < clicks) usleep(35000);
    }
    return true;
}

bool asst_desk_mac_drag(int x1, int y1, int x2, int y2, int ms, char *err, size_t errn) {
    if (!need_ax(err, errn)) return false;
    if (ms < 80) ms = 80; else if (ms > 3000) ms = 3000;
    const int steps = 16; CGPoint p0 = CGPointMake(x1, y1), p1 = CGPointMake(x2, y2);
    CGEventRef mv = CGEventCreateMouseEvent(NULL, kCGEventMouseMoved, p0, kCGMouseButtonLeft);
    if (mv) { CGEventPost(kCGHIDEventTap, mv); CFRelease(mv); }
    usleep(25000);
    CGEventRef dn = CGEventCreateMouseEvent(NULL, kCGEventLeftMouseDown, p0, kCGMouseButtonLeft);
    if (dn) { CGEventPost(kCGHIDEventTap, dn); CFRelease(dn); }
    for (int i = 1; i <= steps; i++) {
        usleep((useconds_t)(ms * 1000 / steps));
        const double t = (double)i / (double)steps;
        CGEventRef dr = CGEventCreateMouseEvent(NULL, kCGEventLeftMouseDragged, CGPointMake(x1 + (x2 - x1) * t, y1 + (y2 - y1) * t), kCGMouseButtonLeft);
        if (dr) { CGEventPost(kCGHIDEventTap, dr); CFRelease(dr); }
    }
    CGEventRef up = CGEventCreateMouseEvent(NULL, kCGEventLeftMouseUp, p1, kCGMouseButtonLeft);
    if (up) { CGEventPost(kCGHIDEventTap, up); CFRelease(up); }
    return true;
}

bool asst_desk_mac_scroll(int x, int y, int dx, int dy, char *err, size_t errn) {
    if (!need_ax(err, errn)) return false;
    CGEventRef mv = CGEventCreateMouseEvent(NULL, kCGEventMouseMoved, CGPointMake(x, y), kCGMouseButtonLeft);
    if (mv) { CGEventPost(kCGHIDEventTap, mv); CFRelease(mv); }
    usleep(20000);
    CGEventRef sc = CGEventCreateScrollWheelEvent(NULL, kCGScrollEventUnitLine, 2, (int32_t)dy, (int32_t)dx);
    if (!sc) { if (err && errn) snprintf(err, errn, "scroll event failed"); return false; }
    CGEventPost(kCGHIDEventTap, sc); CFRelease(sc);
    return true;
}

static int mac_keycode(const char *k) {
    static const struct { const char *name; int code; } T[] = {
        { "a", 0 }, { "s", 1 }, { "d", 2 }, { "f", 3 }, { "h", 4 }, { "g", 5 }, { "z", 6 }, { "x", 7 },
        { "c", 8 }, { "v", 9 }, { "b", 11 }, { "q", 12 }, { "w", 13 }, { "e", 14 }, { "r", 15 }, { "y", 16 },
        { "t", 17 }, { "1", 18 }, { "2", 19 }, { "3", 20 }, { "4", 21 }, { "6", 22 }, { "5", 23 }, { "=", 24 },
        { "9", 25 }, { "7", 26 }, { "-", 27 }, { "8", 28 }, { "0", 29 }, { "]", 30 }, { "o", 31 }, { "u", 32 },
        { "[", 33 }, { "i", 34 }, { "p", 35 }, { "return", 36 }, { "enter", 36 }, { "l", 37 }, { "j", 38 },
        { "'", 39 }, { "k", 40 }, { ";", 41 }, { "\\", 42 }, { ",", 43 }, { "/", 44 }, { "n", 45 }, { "m", 46 },
        { ".", 47 }, { "tab", 48 }, { "space", 49 }, { "`", 50 }, { "backspace", 51 }, { "delete", 51 },
        { "escape", 53 }, { "esc", 53 }, { "f5", 96 }, { "f6", 97 }, { "f7", 98 }, { "f3", 99 }, { "f8", 100 },
        { "f9", 101 }, { "f11", 103 }, { "f10", 109 }, { "f12", 111 }, { "home", 115 }, { "pageup", 116 },
        { "forwarddelete", 117 }, { "f4", 118 }, { "end", 119 }, { "f2", 120 }, { "pagedown", 121 }, { "f1", 122 },
        { "left", 123 }, { "right", 124 }, { "down", 125 }, { "up", 126 }, { NULL, -1 }
    };
    for (int i = 0; T[i].name; i++) if (!strcasecmp(k, T[i].name)) return T[i].code;
    return -1;
}

static bool post_key(CGKeyCode kc, CGEventFlags fl) {
    CGEventRef dn = CGEventCreateKeyboardEvent(NULL, kc, true), up = CGEventCreateKeyboardEvent(NULL, kc, false);
    if (!dn || !up) { if (dn) CFRelease(dn); if (up) CFRelease(up); return false; }
    if (fl) { CGEventSetFlags(dn, fl); CGEventSetFlags(up, fl); }
    CGEventPost(kCGHIDEventTap, dn); usleep(18000); CGEventPost(kCGHIDEventTap, up);
    CFRelease(dn); CFRelease(up);
    return true;
}

bool asst_desk_mac_key(const char *combo, char *err, size_t errn) {
    if (!need_ax(err, errn)) return false;
    char buf[128]; snprintf(buf, sizeof buf, "%s", combo ? combo : "");
    CGEventFlags fl = 0;
    int kc = -1;
    for (char *s = buf, *tok; (tok = strsep(&s, "+")); ) {
        while (*tok == ' ') tok++;
        if (!*tok) continue;
        if (!strcasecmp(tok, "cmd") || !strcasecmp(tok, "command") || !strcasecmp(tok, "meta")) fl |= kCGEventFlagMaskCommand;
        else if (!strcasecmp(tok, "shift")) fl |= kCGEventFlagMaskShift;
        else if (!strcasecmp(tok, "alt") || !strcasecmp(tok, "opt") || !strcasecmp(tok, "option")) fl |= kCGEventFlagMaskAlternate;
        else if (!strcasecmp(tok, "ctrl") || !strcasecmp(tok, "control")) fl |= kCGEventFlagMaskControl;
        else kc = mac_keycode(tok);
    }
    if (kc < 0) { if (err && errn) snprintf(err, errn, "unknown key: %s", combo ? combo : ""); return false; }
    return post_key((CGKeyCode)kc, fl);
}

bool asst_desk_mac_type(const char *text, bool submit, char *err, size_t errn) {
    if (!need_ax(err, errn)) return false;
    bool simple_ascii = strlen(text) <= 48;
    for (const unsigned char *p = (const unsigned char *)text; simple_ascii && *p; p++)
        if (*p < 0x20 || *p > 0x7E) simple_ascii = false;
    if (simple_ascii) {
        for (const char *p = text; *p; p++) {
            UniChar ch = (UniChar)(unsigned char)*p;
            CGEventRef dn = CGEventCreateKeyboardEvent(NULL, 0, true), up = CGEventCreateKeyboardEvent(NULL, 0, false);
            if (dn && up) {
                CGEventKeyboardSetUnicodeString(dn, 1, &ch); CGEventKeyboardSetUnicodeString(up, 1, &ch);
                CGEventPost(kCGHIDEventTap, dn); CGEventPost(kCGHIDEventTap, up);
            }
            if (dn) CFRelease(dn); if (up) CFRelease(up);
            usleep(8000);
        }
    } else {
        /* 中文 / 多行 / Emoji 走剪贴板备份 → Cmd+V → 还原: 绕开中文输入法选词乱码 */
        @autoreleasepool {
            NSPasteboard *pb = [NSPasteboard generalPasteboard];
            NSString *prev = [pb stringForType:NSPasteboardTypeString], *ns = [NSString stringWithUTF8String:text];
            if (!ns) { if (err && errn) snprintf(err, errn, "invalid UTF-8 text"); return false; }
            [pb clearContents]; [pb setString:ns forType:NSPasteboardTypeString];
            usleep(30000); post_key(9 /* 'v' */, kCGEventFlagMaskCommand); usleep(120000);
            if (prev) { [pb clearContents]; [pb setString:prev forType:NSPasteboardTypeString]; }
        }
    }
    if (submit) { usleep(35000); post_key(36 /* return */, 0); }
    return true;
}

bool asst_desk_mac_open_app(const char *app, char *err, size_t errn) {
    @autoreleasepool {
        NSString *name = [NSString stringWithUTF8String:app];
        if (!name || !name.length) { if (err && errn) snprintf(err, errn, "empty app name"); return false; }
        for (NSRunningApplication *ra in [[NSWorkspace sharedWorkspace] runningApplications]) {
            if ((ra.localizedName && [ra.localizedName caseInsensitiveCompare:name] == NSOrderedSame) ||
                (ra.bundleIdentifier && [ra.bundleIdentifier caseInsensitiveCompare:name] == NSOrderedSame)) {
                [ra activateWithOptions:NSApplicationActivateAllWindows]; return true;
            }
        }
        NSTask *t = [NSTask new]; t.executableURL = [NSURL fileURLWithPath:@"/usr/bin/open"]; t.arguments = @[ @"-a", name ];
        NSError *e = nil;
        if (![t launchAndReturnError:&e]) { if (err && errn) snprintf(err, errn, "%s", e ? e.localizedDescription.UTF8String : "open failed"); return false; }
        [t waitUntilExit];
        if (t.terminationStatus != 0) { if (err && errn) snprintf(err, errn, "could not open app \"%s\"", app); return false; }
        return true;
    }
}
#endif
