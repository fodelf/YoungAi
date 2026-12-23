/* client_wv_mac.m — macOS 原生客户端后端 (Cocoa + WKWebView, Objective-C ARC)。
 * 支持: 浅色窗体(#ffffff)防暗闪、独立持久化 DataStore (macOS 14+ UUID)、
 * 文件/目录选择器(含 webkitdirectory)、blob/响应下载保存面板、同源弹窗、外链交系统浏览器、
 * 麦克风媒体权限自动授权(本机回环)、标准 Edit/View/Window 菜单栏与 SIGINT/SIGTERM 优雅退出。 */
#import "client_internal.h"
#import <AVFoundation/AVFoundation.h>
#import <Cocoa/Cocoa.h>
#import <WebKit/WebKit.h>
#import <signal.h>
#import <stdlib.h>
#import <string.h>

@class DS4MacDelegate;
@class DS4ScriptProxy;

struct ds4_wv {
    NSWindow *window;
    WKWebView *webView;
    DS4MacDelegate *delegate;
    DS4ScriptProxy *scriptProxy;
    NSMutableArray<NSWindow *> *popups;
    dispatch_source_t sigInt;
    dispatch_source_t sigTerm;
    char allowed_origin[128];
    bool devtools;
    bool terminated;
    bool closing_confirmed;
    ds4_wv_msg_fn on_msg;
    void *on_msg_ud;
    ds4_wv_before_close_fn on_before_close;
    void *on_before_close_ud;
    ds4_wv_close_fn on_close;
    void *on_close_ud;
};

@interface DS4ScriptProxy : NSObject <WKScriptMessageHandler>
@property (nonatomic, assign) struct ds4_wv *wv;
@end

@implementation DS4ScriptProxy
- (void)userContentController:(WKUserContentController *)ucc
      didReceiveScriptMessage:(WKScriptMessage *)message {
    (void)ucc;
    struct ds4_wv *w = self.wv;
    if (!w || !message.body) return;
    NSString *msgStr = [message.body isKindOfClass:[NSString class]] ? (NSString *)message.body : nil;
    if (!msgStr && [NSJSONSerialization isValidJSONObject:message.body]) {
        NSData *d = [NSJSONSerialization dataWithJSONObject:message.body options:0 error:nil];
        if (d) msgStr = [[NSString alloc] initWithData:d encoding:NSUTF8StringEncoding];
    }
    if (!msgStr) return;
    if (w->window && [msgStr containsString:@"\"win_drag\""]) {
        NSEvent *ev = [NSApp currentEvent]; if (ev) [w->window performWindowDragWithEvent:ev];
        return;
    }
    if (w->window && [msgStr containsString:@"\"win_zoom\""]) { [w->window performZoom:nil]; return; }
    extern bool ds4_mac_skydive_handle_msg(NSWindow *win, WKWebView *wv, NSString *msgStr);
    if (w->window && ds4_mac_skydive_handle_msg(w->window, w->webView, msgStr)) return;
    if (w->on_msg) w->on_msg(w, [msgStr UTF8String], w->on_msg_ud);
}
@end

@interface DS4PopupDelegate : NSObject <NSWindowDelegate>
@property (nonatomic, assign) struct ds4_wv *wv;
@end

@implementation DS4PopupDelegate
- (void)windowWillClose:(NSNotification *)note {
    struct ds4_wv *w = self.wv;
    NSWindow *win = (NSWindow *)note.object;
    if (w && w->popups && win) [w->popups removeObject:win];
}
@end

@interface DS4MacDelegate : NSObject
    <NSApplicationDelegate, NSWindowDelegate, WKUIDelegate, WKNavigationDelegate, WKDownloadDelegate>
@property (nonatomic, assign) struct ds4_wv *wv;
@property (nonatomic, strong) NSMutableArray<DS4PopupDelegate *> *popupDelegates;
@end

static bool confirm_close_if_needed(struct ds4_wv *w) {
    if (!w || w->terminated || w->closing_confirmed || !w->on_before_close) return true;
    if (!w->on_before_close(w, w->on_before_close_ud)) return false;
    w->closing_confirmed = true;
    return true;
}

@implementation DS4MacDelegate

- (BOOL)applicationShouldTerminateAfterLastWindowClosed:(NSApplication *)sender {
    (void)sender;
    return YES;
}

- (NSApplicationTerminateReply)applicationShouldTerminate:(NSApplication *)sender {
    (void)sender;
    return confirm_close_if_needed(self.wv) ? NSTerminateNow : NSTerminateCancel;
}

- (BOOL)windowShouldClose:(NSWindow *)sender {
    (void)sender;
    return confirm_close_if_needed(self.wv) ? YES : NO;
}

- (void)windowWillClose:(NSNotification *)note {
    (void)note;
    struct ds4_wv *w = self.wv;
    if (!w) return;
    if (w->on_close) {
        ds4_wv_close_fn cb = w->on_close;
        void *ud = w->on_close_ud;
        w->on_close = NULL;
        cb(w, ud);
    }
    ds4_wv_terminate(w);
}

- (void)menuReload:(id)sender { (void)sender; if (self.wv) ds4_wv_reload(self.wv); }
- (void)menuDevTools:(id)sender { (void)sender; if (self.wv) ds4_wv_open_devtools(self.wv); }
- (void)menuZoomReset:(id)sender { (void)sender; if (self.wv) self.wv->webView.pageZoom = 1.0; }
- (void)menuZoomIn:(id)sender { (void)sender; if (self.wv) self.wv->webView.pageZoom += 0.1; }
- (void)menuZoomOut:(id)sender {
    (void)sender;
    if (self.wv && self.wv->webView.pageZoom > 0.5) self.wv->webView.pageZoom -= 0.1;
}

- (void)webView:(WKWebView *)webView runOpenPanelWithParameters:(WKOpenPanelParameters *)params
    initiatedByFrame:(WKFrameInfo *)frame completionHandler:(void (^)(NSArray<NSURL *> * _Nullable))done {
    (void)webView; (void)frame;
    NSOpenPanel *panel = [NSOpenPanel openPanel];
    panel.allowsMultipleSelection = params.allowsMultipleSelection;
    BOOL dirs = NO;
    if (@available(macOS 10.13.4, *)) dirs = params.allowsDirectories;
    panel.canChooseDirectories = dirs;
    panel.canChooseFiles = !dirs;
    panel.canCreateDirectories = NO;
    [panel beginSheetModalForWindow:self.wv->window completionHandler:^(NSModalResponse r) {
        done(r == NSModalResponseOK ? panel.URLs : nil);
    }];
}

- (void)webView:(WKWebView *)webView requestMediaCapturePermissionForOrigin:(WKSecurityOrigin *)origin
    initiatedByFrame:(WKFrameInfo *)frame type:(WKMediaCaptureType)type
    decisionHandler:(void (^)(WKPermissionDecision))handler API_AVAILABLE(macos(12.0)) {
    (void)webView; (void)frame; (void)type;
    NSString *h = origin.host ?: @"";
    if (![h isEqualToString:@"127.0.0.1"] && ![h isEqualToString:@"localhost"]) {
        handler(WKPermissionDecisionPrompt);
        return;
    }
    AVAuthorizationStatus st = [AVCaptureDevice authorizationStatusForMediaType:AVMediaTypeAudio];
    if (st == AVAuthorizationStatusAuthorized) { handler(WKPermissionDecisionGrant); return; }
    if (st == AVAuthorizationStatusDenied || st == AVAuthorizationStatusRestricted) {
        handler(WKPermissionDecisionDeny);
        return;
    }
    [AVCaptureDevice requestAccessForMediaType:AVMediaTypeAudio completionHandler:^(BOOL ok) {
        dispatch_async(dispatch_get_main_queue(), ^{
            handler(ok ? WKPermissionDecisionGrant : WKPermissionDecisionDeny);
        });
    }];
}

- (WKWebView *)webView:(WKWebView *)webView createWebViewWithConfiguration:(WKWebViewConfiguration *)cfg
    forNavigationAction:(WKNavigationAction *)action windowFeatures:(WKWindowFeatures *)wf {
    (void)webView; (void)wf;
    NSURL *nsurl = action.request.URL;
    const char *u = nsurl ? nsurl.absoluteString.UTF8String : "";
    struct ds4_wv *w = self.wv;
    if (!w || !u[0]) return nil;
    if (ds4_client_is_same_origin(u, w->allowed_origin)) {
        NSRect rect = NSMakeRect(0, 0, 960, 720);
        NSUInteger style = NSWindowStyleMaskTitled | NSWindowStyleMaskClosable |
                           NSWindowStyleMaskMiniaturizable | NSWindowStyleMaskResizable;
        NSWindow *pwin = [[NSWindow alloc] initWithContentRect:rect styleMask:style
                                                       backing:NSBackingStoreBuffered defer:NO];
        pwin.releasedWhenClosed = NO;
        pwin.backgroundColor = [NSColor whiteColor];
        pwin.title = @"YoungAi";
        [pwin center];
        WKWebView *pwv = [[WKWebView alloc] initWithFrame:rect configuration:cfg];
        [pwv setValue:@NO forKey:@"drawsBackground"];
        pwv.UIDelegate = self;
        pwv.navigationDelegate = self;
        DS4PopupDelegate *pd = [DS4PopupDelegate new];
        pd.wv = w;
        if (!self.popupDelegates) self.popupDelegates = [NSMutableArray array];
        [self.popupDelegates addObject:pd];
        pwin.delegate = pd;
        pwin.contentView = pwv;
        [w->popups addObject:pwin];
        [pwin makeKeyAndOrderFront:nil];
        return pwv;
    }
    if (ds4_client_is_external_url(u, w->allowed_origin)) {
        [[NSWorkspace sharedWorkspace] openURL:nsurl];
    }
    return nil;
}

- (void)webView:(WKWebView *)webView decidePolicyForNavigationAction:(WKNavigationAction *)action
    decisionHandler:(void (^)(WKNavigationActionPolicy))handler {
    (void)webView;
    if (@available(macOS 11.3, *)) {
        if (action.shouldPerformDownload) { handler(WKNavigationActionPolicyDownload); return; }
    }
    if (action.targetFrame == nil && action.request.URL) {
        const char *u = action.request.URL.absoluteString.UTF8String;
        if (u && ds4_client_is_external_url(u, self.wv->allowed_origin)) {
            [[NSWorkspace sharedWorkspace] openURL:action.request.URL];
            handler(WKNavigationActionPolicyCancel);
            return;
        }
    }
    handler(WKNavigationActionPolicyAllow);
}

- (void)webView:(WKWebView *)webView decidePolicyForNavigationResponse:(WKNavigationResponse *)resp
    decisionHandler:(void (^)(WKNavigationResponsePolicy))handler {
    (void)webView;
    if (!resp.canShowMIMEType) {
        if (@available(macOS 11.3, *)) { handler(WKNavigationResponsePolicyDownload); return; }
    }
    handler(WKNavigationResponsePolicyAllow);
}

- (void)webView:(WKWebView *)webView navigationAction:(WKNavigationAction *)action
    didBecomeDownload:(WKDownload *)download API_AVAILABLE(macos(11.3)) {
    (void)webView; (void)action;
    download.delegate = self;
}

- (void)webView:(WKWebView *)webView navigationResponse:(WKNavigationResponse *)resp
    didBecomeDownload:(WKDownload *)download API_AVAILABLE(macos(11.3)) {
    (void)webView; (void)resp;
    download.delegate = self;
}

- (void)download:(WKDownload *)download decideDestinationUsingResponse:(NSURLResponse *)resp
    suggestedFilename:(NSString *)fname
    completionHandler:(void (^)(NSURL * _Nullable))handler API_AVAILABLE(macos(11.3)) {
    (void)download; (void)resp;
    NSSavePanel *sp = [NSSavePanel savePanel];
    sp.nameFieldStringValue = fname.length ? fname : @"download";
    NSArray<NSURL *> *dlDirs = [[NSFileManager defaultManager]
        URLsForDirectory:NSDownloadsDirectory inDomains:NSUserDomainMask];
    if (dlDirs.count) sp.directoryURL = dlDirs[0];
    [sp beginSheetModalForWindow:self.wv->window completionHandler:^(NSModalResponse r) {
        handler(r == NSModalResponseOK ? sp.URL : nil);
    }];
}

- (void)webView:(WKWebView *)wv runJavaScriptAlertPanelWithMessage:(NSString *)msg
    initiatedByFrame:(WKFrameInfo *)frame completionHandler:(void (^)(void))done {
    (void)wv; (void)frame;
    NSAlert *a = [NSAlert new]; a.messageText = @"YoungAi"; a.informativeText = msg ?: @"";
    [a addButtonWithTitle:@"OK"];
    [a beginSheetModalForWindow:self.wv->window completionHandler:^(NSModalResponse r) { (void)r; done(); }];
}

- (void)webView:(WKWebView *)wv runJavaScriptConfirmPanelWithMessage:(NSString *)msg
    initiatedByFrame:(WKFrameInfo *)frame completionHandler:(void (^)(BOOL))done {
    (void)wv; (void)frame;
    NSAlert *a = [NSAlert new]; a.messageText = @"YoungAi"; a.informativeText = msg ?: @"";
    [a addButtonWithTitle:@"OK"]; [a addButtonWithTitle:@"Cancel"];
    [a beginSheetModalForWindow:self.wv->window completionHandler:^(NSModalResponse r) {
        done(r == NSAlertFirstButtonReturn);
    }];
}

- (void)webView:(WKWebView *)wv runJavaScriptTextInputPanelWithPrompt:(NSString *)prompt
    defaultText:(NSString *)def initiatedByFrame:(WKFrameInfo *)frame
    completionHandler:(void (^)(NSString * _Nullable))done {
    (void)wv; (void)frame;
    NSAlert *a = [NSAlert new]; a.messageText = prompt ?: @"YoungAi";
    NSTextField *tf = [[NSTextField alloc] initWithFrame:NSMakeRect(0, 0, 320, 24)];
    tf.stringValue = def ?: @""; a.accessoryView = tf;
    [a addButtonWithTitle:@"OK"]; [a addButtonWithTitle:@"Cancel"];
    [a beginSheetModalForWindow:self.wv->window completionHandler:^(NSModalResponse r) {
        done(r == NSAlertFirstButtonReturn ? tf.stringValue : nil);
    }];
}

@end

static void add_item(NSMenu *m, NSString *title, SEL act, NSString *key, NSEventModifierFlags mods, id tgt) {
    NSMenuItem *it = [[NSMenuItem alloc] initWithTitle:title action:act keyEquivalent:key];
    if (mods) it.keyEquivalentModifierMask = mods;
    if (tgt) it.target = tgt;
    [m addItem:it];
}

static NSMenuItem *make_sub(NSString *title, NSMenu **out_menu) {
    NSMenuItem *it = [NSMenuItem new];
    NSMenu *m = [[NSMenu alloc] initWithTitle:title];
    it.submenu = m;
    *out_menu = m;
    return it;
}

static void setup_menus(DS4MacDelegate *del, bool devtools) {
    NSMenu *bar = [NSMenu new], *m = nil;
    [bar addItem:make_sub(@"", &m)];
    add_item(m, @"Hide YoungAi", @selector(hide:), @"h", 0, nil);
    [m addItem:[NSMenuItem separatorItem]];
    add_item(m, @"Quit YoungAi", @selector(terminate:), @"q", 0, nil);

    [bar addItem:make_sub(@"Edit", &m)];
    add_item(m, @"Undo", @selector(undo:), @"z", 0, nil);
    add_item(m, @"Redo", @selector(redo:), @"Z", NSEventModifierFlagCommand | NSEventModifierFlagShift, nil);
    [m addItem:[NSMenuItem separatorItem]];
    add_item(m, @"Cut", @selector(cut:), @"x", 0, nil);
    add_item(m, @"Copy", @selector(copy:), @"c", 0, nil);
    add_item(m, @"Paste", @selector(paste:), @"v", 0, nil);
    add_item(m, @"Select All", @selector(selectAll:), @"a", 0, nil);

    [bar addItem:make_sub(@"View", &m)];
    add_item(m, @"Reload", @selector(menuReload:), @"r", 0, del);
    [m addItem:[NSMenuItem separatorItem]];
    add_item(m, @"Actual Size", @selector(menuZoomReset:), @"0", 0, del);
    add_item(m, @"Zoom In", @selector(menuZoomIn:), @"+", 0, del);
    add_item(m, @"Zoom Out", @selector(menuZoomOut:), @"-", 0, del);
    if (devtools) {
        [m addItem:[NSMenuItem separatorItem]];
        add_item(m, @"Web Inspector", @selector(menuDevTools:), @"i",
                 NSEventModifierFlagCommand | NSEventModifierFlagOption, del);
    }

    [bar addItem:make_sub(@"Window", &m)];
    add_item(m, @"Minimize", @selector(performMiniaturize:), @"m", 0, nil);
    add_item(m, @"Zoom", @selector(performZoom:), @"", 0, nil);
    add_item(m, @"Close", @selector(performClose:), @"w", 0, nil);
    [NSApp setMainMenu:bar];
    [NSApp setWindowsMenu:m];
}

static dispatch_source_t install_sig_source(int sig, struct ds4_wv *w) {
    signal(sig, SIG_IGN);
    dispatch_source_t s = dispatch_source_create(DISPATCH_SOURCE_TYPE_SIGNAL, (uintptr_t)sig, 0,
                                                 dispatch_get_main_queue());
    dispatch_source_set_event_handler(s, ^{ ds4_wv_terminate(w); });
    dispatch_resume(s);
    return s;
}

const char *ds4_wv_platform(void) { return "macos"; }
const char *ds4_wv_engine(void) { return "WKWebView"; }

ds4_wv *ds4_wv_create(const ds4_wv_cfg *cfg, char *err, size_t err_len) {
    if (!cfg) { snprintf(err, err_len, "cfg is NULL"); return NULL; }
    @autoreleasepool {
        [NSApplication sharedApplication];
        [NSApp setActivationPolicy:NSApplicationActivationPolicyRegular];
        [NSApp setAppearance:[NSAppearance appearanceNamed:NSAppearanceNameAqua]];
        if (![[NSBundle mainBundle] pathForResource:@"AppIcon" ofType:@"icns"] && cfg->icon_path && cfg->icon_path[0]) {
            NSImage *src = [[NSImage alloc] initWithContentsOfFile:[NSString stringWithUTF8String:cfg->icon_path]];
            if (src) [NSApp setApplicationIconImage:[NSImage imageWithSize:NSMakeSize(512, 512) flipped:NO drawingHandler:^BOOL(NSRect r) {
                (void)r; NSBezierPath *p = [NSBezierPath bezierPathWithRoundedRect:NSMakeRect(50, 50, 412, 412) xRadius:92.5 yRadius:92.5];
                [[NSColor whiteColor] setFill]; [p fill]; [p addClip];
                [src drawInRect:NSMakeRect(70, 70, 372, 372) fromRect:NSZeroRect operation:NSCompositingOperationSourceOver fraction:1.0];
                [[NSColor colorWithWhite:0 alpha:0.08] setStroke]; p.lineWidth = 1.0; [p stroke]; return YES;
            }]];
        }
        ds4_wv *w = calloc(1, sizeof *w);
        if (!w) { snprintf(err, err_len, "out of memory"); return NULL; }
        w->devtools = cfg->devtools;
        w->on_msg = cfg->on_msg; w->on_msg_ud = cfg->on_msg_ud;
        w->on_before_close = cfg->on_before_close; w->on_before_close_ud = cfg->on_before_close_ud;
        w->on_close = cfg->on_close; w->on_close_ud = cfg->on_close_ud;
        w->popups = [NSMutableArray array];
        snprintf(w->allowed_origin, sizeof w->allowed_origin, "%s",
                 cfg->allowed_origin ? cfg->allowed_origin : "");

        DS4MacDelegate *del = [DS4MacDelegate new];
        del.wv = w; w->delegate = del;
        [NSApp setDelegate:del];
        setup_menus(del, cfg->devtools);

        WKWebViewConfiguration *wcfg = [WKWebViewConfiguration new];
        if (@available(macOS 14.0, *)) {
            NSUUID *uid = [[NSUUID alloc] initWithUUIDString:@"9E6B4C72-4F51-4A8D-9C2E-7D4A1F6B38E0"];
            wcfg.websiteDataStore = [WKWebsiteDataStore dataStoreForIdentifier:uid];
        } else {
            wcfg.websiteDataStore = [WKWebsiteDataStore defaultDataStore];
        }
        wcfg.preferences.javaScriptCanOpenWindowsAutomatically = YES;
        wcfg.mediaTypesRequiringUserActionForPlayback = WKAudiovisualMediaTypeNone;
        @try { [wcfg.preferences setValue:@YES forKey:@"mediaDevicesEnabled"]; }
        @catch (NSException *ex) { (void)ex; }
        if (cfg->devtools) {
            @try { [wcfg.preferences setValue:@YES forKey:@"developerExtrasEnabled"]; }
            @catch (NSException *ex) { (void)ex; }
        }
        DS4ScriptProxy *proxy = [DS4ScriptProxy new]; proxy.wv = w;
        w->scriptProxy = proxy;
        [wcfg.userContentController addScriptMessageHandler:proxy name:@"youngClient"];
        [wcfg.userContentController addScriptMessageHandler:proxy name:@"ds4Client"];

        NSRect vf = [NSScreen mainScreen] ? [NSScreen mainScreen].visibleFrame : NSZeroRect;
        int win_w = 0, win_h = 0;
        ds4_client_fit_window_size((int)vf.size.width, (int)vf.size.height,
                                   cfg->width, cfg->height, &win_w, &win_h);
        NSRect rect = NSMakeRect(0, 0, win_w, win_h);
        NSUInteger style = NSWindowStyleMaskTitled | NSWindowStyleMaskClosable |
                           NSWindowStyleMaskMiniaturizable | NSWindowStyleMaskResizable |
                           NSWindowStyleMaskFullSizeContentView;
        NSWindow *win = [[NSWindow alloc] initWithContentRect:rect styleMask:style
                                                      backing:NSBackingStoreBuffered defer:NO];
        win.releasedWhenClosed = NO;
        win.backgroundColor = [NSColor whiteColor];
        win.titlebarAppearsTransparent = YES;
        win.titleVisibility = NSWindowTitleHidden;
        win.minSize = NSMakeSize(720, 520);
        win.title = [NSString stringWithUTF8String:cfg->title ? cfg->title : "YoungAi"];
        win.delegate = del;
        [win center];

        WKWebView *wv = [[WKWebView alloc] initWithFrame:rect configuration:wcfg];
        @try { [wv setValue:@NO forKey:@"drawsBackground"]; }
        @catch (NSException *ex) { (void)ex; }
        if (@available(macOS 13.3, *)) { if (cfg->devtools) wv.inspectable = YES; }
        wv.UIDelegate = del; wv.navigationDelegate = del;

        win.contentView = wv; w->window = win; w->webView = wv;
        extern void ds4_mac_skydive_attach(NSWindow *win, WKWebView *wv);
        ds4_mac_skydive_attach(win, wv);
        w->sigInt = install_sig_source(SIGINT, w);
        w->sigTerm = install_sig_source(SIGTERM, w);
        [win makeKeyAndOrderFront:nil];
        [NSApp activateIgnoringOtherApps:YES];
        return w;
    }
}

void ds4_wv_destroy(ds4_wv *w) {
    if (!w) return;
    @autoreleasepool {
        extern void ds4_mac_skydive_detach(void);
        ds4_mac_skydive_detach();
        if (w->sigInt) { dispatch_source_cancel(w->sigInt); w->sigInt = nil; }
        if (w->sigTerm) { dispatch_source_cancel(w->sigTerm); w->sigTerm = nil; }
        if (w->scriptProxy) { w->scriptProxy.wv = NULL; }
        if (w->delegate) {
            w->delegate.wv = NULL;
            for (DS4PopupDelegate *pd in w->delegate.popupDelegates) pd.wv = NULL;
            if ([NSApp delegate] == w->delegate) [NSApp setDelegate:nil];
        }
        if (w->webView) {
            [w->webView.configuration.userContentController removeScriptMessageHandlerForName:@"youngClient"];
            [w->webView.configuration.userContentController removeScriptMessageHandlerForName:@"ds4Client"];
            w->webView.UIDelegate = nil; w->webView.navigationDelegate = nil;
        }
        for (NSWindow *pw in w->popups) { pw.delegate = nil; [pw close]; }
        [w->popups removeAllObjects];
        if (w->window) { w->window.delegate = nil; [w->window close]; w->window.contentView = nil; }
        w->scriptProxy = nil; w->popups = nil; w->webView = nil; w->window = nil; w->delegate = nil;
        free(w);
    }
}

void ds4_wv_run(ds4_wv *w) { (void)w; @autoreleasepool { [NSApp run]; } }

void ds4_wv_terminate(ds4_wv *w) {
    if (!w || w->terminated) return;
    w->terminated = true;
    @autoreleasepool {
        [NSApp stop:nil];
        NSEvent *ev = [NSEvent otherEventWithType:NSEventTypeApplicationDefined
                                         location:NSZeroPoint modifierFlags:0 timestamp:0
                                     windowNumber:0 context:nil subtype:0 data1:0 data2:0];
        [NSApp postEvent:ev atStart:YES];
    }
}

void ds4_wv_dispatch(ds4_wv *w, ds4_wv_task_fn fn, void *ud) {
    if (w && fn) dispatch_async(dispatch_get_main_queue(), ^{ fn(w, ud); });
}

void ds4_wv_set_title(ds4_wv *w, const char *title) {
    if (w && w->window && title) @autoreleasepool { w->window.title = [NSString stringWithUTF8String:title]; }
}

void ds4_wv_activate(ds4_wv *w) {
    if (!w || !w->window) return;
    @autoreleasepool {
        if ([w->window isMiniaturized]) [w->window deminiaturize:nil];
        [w->window makeKeyAndOrderFront:nil];
        [NSApp activateIgnoringOtherApps:YES];
    }
}

void ds4_wv_set_allowed_origin(ds4_wv *w, const char *origin) {
    if (w) snprintf(w->allowed_origin, sizeof w->allowed_origin, "%s", origin ? origin : "");
}

void ds4_wv_init_js(ds4_wv *w, const char *js) {
    if (!w || !w->webView || !js) return;
    @autoreleasepool {
        WKUserScript *us = [[WKUserScript alloc] initWithSource:[NSString stringWithUTF8String:js]
                                                  injectionTime:WKUserScriptInjectionTimeAtDocumentStart
                                               forMainFrameOnly:NO];
        [w->webView.configuration.userContentController addUserScript:us];
    }
}

void ds4_wv_navigate(ds4_wv *w, const char *url) {
    if (!w || !w->webView || !url) return;
    @autoreleasepool {
        NSURL *u = [NSURL URLWithString:[NSString stringWithUTF8String:url]];
        if (u) [w->webView loadRequest:[NSURLRequest requestWithURL:u]];
    }
}

void ds4_wv_set_html(ds4_wv *w, const char *html, const char *base_url) {
    if (!w || !w->webView || !html) return;
    @autoreleasepool {
        NSURL *b = base_url ? [NSURL URLWithString:[NSString stringWithUTF8String:base_url]] : nil;
        [w->webView loadHTMLString:[NSString stringWithUTF8String:html] baseURL:b];
    }
}

void ds4_wv_eval(ds4_wv *w, const char *js) {
    if (w && w->webView && js)
        @autoreleasepool { [w->webView evaluateJavaScript:[NSString stringWithUTF8String:js] completionHandler:nil]; }
}

void ds4_wv_reload(ds4_wv *w) {
    if (w && w->webView) @autoreleasepool { [w->webView reload]; }
}

void ds4_wv_open_devtools(ds4_wv *w) {
    if (!w || !w->webView || !w->devtools) return;
    @autoreleasepool {
        @try {
            id insp = [w->webView valueForKey:@"_inspector"];
            SEL sel = NSSelectorFromString(@"show:");
            if (insp && [insp respondsToSelector:sel]) {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Warc-performSelector-leaks"
                [insp performSelector:sel withObject:nil];
#pragma clang diagnostic pop
            }
        } @catch (NSException *ex) { (void)ex; }
    }
}

bool ds4_wv_confirm(ds4_wv *w, const char *title, const char *message,
                    const char *ok_label, const char *cancel_label) {
    (void)w;
    @autoreleasepool {
        NSAlert *a = [NSAlert new];
        a.alertStyle = NSAlertStyleWarning;
        a.messageText = title ? [NSString stringWithUTF8String:title] : @"YoungAi";
        a.informativeText = message ? [NSString stringWithUTF8String:message] : @"";
        [a addButtonWithTitle:ok_label ? [NSString stringWithUTF8String:ok_label] : @"OK"];
        [a addButtonWithTitle:cancel_label ? [NSString stringWithUTF8String:cancel_label] : @"Cancel"];
        return [a runModal] == NSAlertFirstButtonReturn;
    }
}

bool ds4_wv_open_external(const char *url) {
    if (!ds4_client_url_scheme_ok(url)) return false;
    @autoreleasepool {
        NSURL *u = [NSURL URLWithString:[NSString stringWithUTF8String:url]];
        return u && [[NSWorkspace sharedWorkspace] openURL:u];
    }
}
