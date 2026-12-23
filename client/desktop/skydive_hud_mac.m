/* skydive_hud_mac.m — macOS 原生 Skydive 透明浮层守护(young-skydive-hud, Objective-C ARC):
 *   1. 全屏鼠标穿透画布(NSWindowSharingNone → ScreenCaptureKit 抓屏不可见, 不污染模型画面):
 *      - 点击脉冲波纹与十字准星(ripple)
 *      - 拖拽箭头轨迹(drag)
 *      - 教学高亮框 / 圆圈 / 箭头 / 文字气泡标注(annotate, 自动淡出)
 *   2. 顶部居中 Skydive 胶囊状态栏(NonactivatingPanel, 不抢焦点) + 一键「停止」按钮;
 *   3. 全局急停监听: 双击 Esc (500ms 内) 或 Agent 运行中物理鼠标手动偏移 >95pt 立即向 stdout 输出 abort JSON;
 *   4. stdin 读换行分隔 JSON 指令, 管道关闭(EOF)立即自退, 绝不残留孤儿进程。 */
#ifdef __APPLE__
#import <Cocoa/Cocoa.h>
#import <QuartzCore/QuartzCore.h>
#import <math.h>
#import <stdio.h>

@interface SkydiveRipple : NSObject
@property (nonatomic) CGPoint pt;
@property (nonatomic, copy) NSString *label;
@property (nonatomic) NSTimeInterval t0;
@end
@implementation SkydiveRipple
@end

@interface SkydiveDrag : NSObject
@property (nonatomic) CGPoint p1, p2;
@property (nonatomic) NSTimeInterval t0;
@end
@implementation SkydiveDrag
@end

@interface SkydiveAnnot : NSObject
@property (nonatomic, copy) NSString *kind;   /* box | circle | arrow | label */
@property (nonatomic) CGRect rect;
@property (nonatomic) CGPoint p2;
@property (nonatomic, copy) NSString *text;
@property (nonatomic, strong) NSColor *color;
@property (nonatomic) NSTimeInterval expireAt;
@end
@implementation SkydiveAnnot
@end

static NSColor *parse_hex_color(NSString *hex, NSColor *def) {
    if (![hex isKindOfClass:[NSString class]] || hex.length < 6) return def;
    NSString *s = [hex hasPrefix:@"#"] ? [hex substringFromIndex:1] : hex;
    if (s.length != 6) return def;
    unsigned rgb = 0;
    if (![[NSScanner scannerWithString:s] scanHexInt:&rgb]) return def;
    return [NSColor colorWithSRGBRed:((rgb >> 16) & 255) / 255.0
                               green:((rgb >> 8) & 255) / 255.0
                                blue:(rgb & 255) / 255.0
                               alpha:1.0];
}

static void emit_abort(const char *reason) {
    printf("{\"ev\":\"abort\",\"reason\":\"%s\"}\n", reason ? reason : "abort");
    fflush(stdout);
}

/* 全屏透明覆盖视图(isFlipped=YES → 左上原点, 与 CGEvent/AX 逻辑点坐标 1:1) */
@interface SkydiveCanvasView : NSView
@property (nonatomic, strong) NSMutableArray<SkydiveRipple *> *ripples;
@property (nonatomic, strong) NSMutableArray<SkydiveDrag *> *drags;
@property (nonatomic, strong) NSMutableArray<SkydiveAnnot *> *annots;
@property (nonatomic) BOOL activeBorder;
@end

@implementation SkydiveCanvasView
- (instancetype)initWithFrame:(NSRect)frame {
    if ((self = [super initWithFrame:frame])) {
        _ripples = [NSMutableArray array];
        _drags = [NSMutableArray array];
        _annots = [NSMutableArray array];
    }
    return self;
}
- (BOOL)isFlipped { return YES; }

- (void)drawPillText:(NSString *)txt at:(CGPoint)pt bg:(NSColor *)bg {
    if (!txt.length) return;
    NSDictionary *attrs = @{
        NSFontAttributeName: [NSFont systemFontOfSize:12.5 weight:NSFontWeightSemibold],
        NSForegroundColorAttributeName: [NSColor whiteColor]
    };
    NSSize sz = [txt sizeWithAttributes:attrs];
    CGFloat padX = 9, padY = 4;
    CGRect box = CGRectMake(pt.x, pt.y, sz.width + padX * 2, sz.height + padY * 2);
    if (box.origin.x + box.size.width > self.bounds.size.width - 12)
        box.origin.x = self.bounds.size.width - box.size.width - 12;
    if (box.origin.x < 12) box.origin.x = 12;
    if (box.origin.y < 12) box.origin.y = 12;
    NSBezierPath *bp = [NSBezierPath bezierPathWithRoundedRect:box xRadius:7 yRadius:7];
    [bg setFill];
    [bp fill];
    [txt drawAtPoint:NSMakePoint(box.origin.x + padX, box.origin.y + padY) withAttributes:attrs];
}

- (void)drawArrowFrom:(CGPoint)a to:(CGPoint)b color:(NSColor *)c width:(CGFloat)w {
    NSBezierPath *line = [NSBezierPath bezierPath];
    line.lineWidth = w;
    line.lineCapStyle = NSLineCapStyleRound;
    [line moveToPoint:a];
    [line lineToPoint:b];
    [c setStroke];
    [line stroke];
    CGFloat ang = atan2(b.y - a.y, b.x - a.x);
    CGFloat len = 14.0;
    NSBezierPath *hd = [NSBezierPath bezierPath];
    [hd moveToPoint:b];
    [hd lineToPoint:CGPointMake(b.x - len * cos(ang - 0.45), b.y - len * sin(ang - 0.45))];
    [hd lineToPoint:CGPointMake(b.x - len * cos(ang + 0.45), b.y - len * sin(ang + 0.45))];
    [hd closePath];
    [c setFill];
    [hd fill];
}

- (void)drawRect:(NSRect)dirtyRect {
    (void)dirtyRect;
    [[NSColor clearColor] setFill];
    NSRectFill(self.bounds);
    NSTimeInterval now = [NSDate timeIntervalSinceReferenceDate];

    /* 活跃操控时的细微屏幕边框光晕, 提示用户 Skydive 正在操控桌面 */
    if (self.activeBorder) {
        NSBezierPath *fr = [NSBezierPath bezierPathWithRect:NSInsetRect(self.bounds, 2, 2)];
        fr.lineWidth = 4.0;
        [[NSColor colorWithSRGBRed:0.14 green:0.58 blue:0.98 alpha:0.55] setStroke];
        [fr stroke];
    }

    /* 1. 教学标注(高亮框 / 圆 / 箭头 / 文字标签) */
    for (SkydiveAnnot *a in self.annots) {
        CGFloat alpha = 1.0;
        if (a.expireAt > 0 && a.expireAt - now < 0.6) alpha = MAX(0.0, (a.expireAt - now) / 0.6);
        NSColor *c = [a.color colorWithAlphaComponent:alpha];
        NSColor *fill = [a.color colorWithAlphaComponent:0.16 * alpha];
        if ([a.kind isEqualToString:@"arrow"]) {
            [self drawArrowFrom:a.rect.origin to:a.p2 color:c width:3.5];
            [self drawPillText:a.text at:CGPointMake(a.rect.origin.x + 8, a.rect.origin.y - 28)
                            bg:[[NSColor colorWithSRGBRed:0.08 green:0.12 blue:0.20 alpha:0.92] colorWithAlphaComponent:alpha]];
        } else if ([a.kind isEqualToString:@"circle"]) {
            CGFloat r = MAX(18.0, a.rect.size.width > 0 ? a.rect.size.width * 0.5 : 28.0);
            CGRect cr = CGRectMake(a.rect.origin.x - r, a.rect.origin.y - r, r * 2, r * 2);
            NSBezierPath *cp = [NSBezierPath bezierPathWithOvalInRect:cr];
            cp.lineWidth = 3.0;
            [fill setFill]; [cp fill];
            [c setStroke]; [cp stroke];
            [self drawPillText:a.text at:CGPointMake(cr.origin.x, cr.origin.y - 30)
                            bg:[[NSColor colorWithSRGBRed:0.08 green:0.12 blue:0.20 alpha:0.92] colorWithAlphaComponent:alpha]];
        } else if ([a.kind isEqualToString:@"label"]) {
            [self drawPillText:a.text at:a.rect.origin bg:[a.color colorWithAlphaComponent:0.94 * alpha]];
        } else {
            CGRect r = a.rect;
            if (r.size.width < 12) r.size.width = 48;
            if (r.size.height < 12) r.size.height = 32;
            NSBezierPath *bp = [NSBezierPath bezierPathWithRoundedRect:r xRadius:8 yRadius:8];
            bp.lineWidth = 3.0;
            [fill setFill]; [bp fill];
            [c setStroke]; [bp stroke];
            [self drawPillText:a.text at:CGPointMake(r.origin.x, r.origin.y - 30)
                            bg:[[NSColor colorWithSRGBRed:0.08 green:0.12 blue:0.20 alpha:0.92] colorWithAlphaComponent:alpha]];
        }
    }

    /* 2. 拖拽轨迹 */
    for (SkydiveDrag *d in self.drags) {
        double dt = now - d.t0;
        CGFloat a = MAX(0.0, 1.0 - dt / 1.0);
        NSColor *c = [NSColor colorWithSRGBRed:0.14 green:0.78 blue:0.95 alpha:0.9 * a];
        [self drawArrowFrom:d.p1 to:d.p2 color:c width:3.5];
    }

    /* 3. 点击脉冲波纹 */
    for (SkydiveRipple *r in self.ripples) {
        double dt = now - r.t0;
        double p = MIN(1.0, dt / 0.85);
        CGFloat alpha = (CGFloat)(1.0 - p);
        CGFloat rad = 10.0 + 36.0 * (CGFloat)p;
        NSColor *ring = [NSColor colorWithSRGBRed:0.15 green:0.65 blue:1.0 alpha:0.95 * alpha];
        NSBezierPath *ov = [NSBezierPath bezierPathWithOvalInRect:CGRectMake(r.pt.x - rad, r.pt.y - rad, rad * 2, rad * 2)];
        ov.lineWidth = 3.0;
        [ring setStroke]; [ov stroke];
        NSBezierPath *dot = [NSBezierPath bezierPathWithOvalInRect:CGRectMake(r.pt.x - 5, r.pt.y - 5, 10, 10)];
        [[NSColor colorWithSRGBRed:0.20 green:0.72 blue:1.0 alpha:0.9 * alpha] setFill];
        [dot fill];
        if (r.label.length) {
            [self drawPillText:r.label at:CGPointMake(r.pt.x + 14, r.pt.y - 14)
                            bg:[NSColor colorWithSRGBRed:0.07 green:0.11 blue:0.19 alpha:0.88 * alpha]];
        }
    }
}
@end

/* 顶部胶囊状态栏视图 */
@interface SkydiveHUDApp : NSObject <NSApplicationDelegate>
@property (nonatomic, strong) NSPanel *overlayWin;
@property (nonatomic, strong) SkydiveCanvasView *canvas;
@property (nonatomic, strong) NSPanel *pillWin;
@property (nonatomic, strong) NSTextField *pillLabel;
@property (nonatomic, strong) NSView *pillDot;
@property (nonatomic, strong) NSButton *stopBtn;
@property (nonatomic, strong) NSTimer *animTimer;
@property (nonatomic) BOOL agentActive;
@property (nonatomic) NSTimeInterval lastEscTime;
@property (nonatomic) CGPoint lastAgentPt;
@property (nonatomic) NSTimeInterval lastAgentMoveTime;
@property (nonatomic) BOOL hasAgentPt;
@property (nonatomic, strong) id keyMonitor;
@property (nonatomic, strong) id mouseMonitor;
@end

@implementation SkydiveHUDApp

- (void)setupWindows {
    NSScreen *scr = [NSScreen mainScreen];
    NSRect full = scr ? scr.frame : NSMakeRect(0, 0, 1440, 900);
    NSUInteger mask = NSWindowStyleMaskBorderless | NSWindowStyleMaskNonactivatingPanel;
    NSPanel *ov = [[NSPanel alloc] initWithContentRect:full styleMask:mask backing:NSBackingStoreBuffered defer:NO];
    ov.opaque = NO;
    ov.backgroundColor = [NSColor clearColor];
    ov.hasShadow = NO;
    ov.ignoresMouseEvents = YES;
    ov.level = NSScreenSaverWindowLevel;
    ov.sharingType = NSWindowSharingNone;   /* 关键: 对 ScreenCaptureKit 不可见 */
    ov.collectionBehavior = NSWindowCollectionBehaviorCanJoinAllSpaces | NSWindowCollectionBehaviorFullScreenAuxiliary | NSWindowCollectionBehaviorStationary;
    SkydiveCanvasView *cv = [[SkydiveCanvasView alloc] initWithFrame:NSMakeRect(0, 0, full.size.width, full.size.height)];
    ov.contentView = cv;
    [ov orderOut:nil];
    self.overlayWin = ov;
    self.canvas = cv;

    CGFloat pw = 360, ph = 38;
    NSRect vf = scr ? scr.visibleFrame : full;
    NSRect pr = NSMakeRect(NSMidX(vf) - pw * 0.5, NSMaxY(vf) - ph - 10, pw, ph);
    NSPanel *pill = [[NSPanel alloc] initWithContentRect:pr styleMask:mask backing:NSBackingStoreBuffered defer:NO];
    pill.opaque = NO;
    pill.backgroundColor = [NSColor clearColor];
    pill.hasShadow = YES;
    pill.level = NSScreenSaverWindowLevel + 1;
    pill.sharingType = NSWindowSharingNone;
    pill.collectionBehavior = NSWindowCollectionBehaviorCanJoinAllSpaces | NSWindowCollectionBehaviorFullScreenAuxiliary;

    NSView *root = [[NSView alloc] initWithFrame:NSMakeRect(0, 0, pw, ph)];
    root.wantsLayer = YES;
    root.layer.cornerRadius = ph * 0.5;
    root.layer.backgroundColor = [NSColor colorWithSRGBRed:0.07 green:0.10 blue:0.16 alpha:0.90].CGColor;
    root.layer.borderWidth = 1.0;
    root.layer.borderColor = [NSColor colorWithSRGBRed:0.25 green:0.65 blue:1.0 alpha:0.45].CGColor;

    NSView *dot = [[NSView alloc] initWithFrame:NSMakeRect(14, 14, 10, 10)];
    dot.wantsLayer = YES;
    dot.layer.cornerRadius = 5;
    dot.layer.backgroundColor = [NSColor colorWithSRGBRed:0.18 green:0.80 blue:0.44 alpha:1.0].CGColor;
    [root addSubview:dot];
    self.pillDot = dot;

    NSTextField *lbl = [NSTextField labelWithString:@"Skydive · 就绪 · 双击 Esc 停止"];
    lbl.frame = NSMakeRect(32, 9, pw - 106, 20);
    lbl.textColor = [NSColor colorWithSRGBRed:0.94 green:0.96 blue:1.0 alpha:1.0];
    lbl.font = [NSFont systemFontOfSize:12.5 weight:NSFontWeightMedium];
    lbl.lineBreakMode = NSLineBreakByTruncatingTail;
    [root addSubview:lbl];
    self.pillLabel = lbl;

    NSButton *sb = [[NSButton alloc] initWithFrame:NSMakeRect(pw - 68, 6, 58, 26)];
    sb.title = @"停止";
    sb.bezelStyle = NSBezelStyleRounded;
    sb.bordered = NO;
    sb.wantsLayer = YES;
    sb.layer.cornerRadius = 13;
    sb.layer.backgroundColor = [NSColor colorWithSRGBRed:0.88 green:0.22 blue:0.25 alpha:0.92].CGColor;
    sb.attributedTitle = [[NSAttributedString alloc] initWithString:@"停止" attributes:@{
        NSForegroundColorAttributeName: [NSColor whiteColor],
        NSFontAttributeName: [NSFont systemFontOfSize:12 weight:NSFontWeightSemibold]
    }];
    sb.target = self;
    sb.action = @selector(onStopClick:);
    [root addSubview:sb];
    self.stopBtn = sb;

    pill.contentView = root;
    [pill orderOut:nil];
    self.pillWin = pill;
}

- (void)syncVisibility {
    if (self.agentActive) [self.pillWin orderFrontRegardless];
    else [self.pillWin orderOut:nil];
    BOOL needOv = self.agentActive || self.canvas.ripples.count || self.canvas.drags.count || self.canvas.annots.count;
    if (needOv) [self.overlayWin orderFrontRegardless];
    else [self.overlayWin orderOut:nil];
}

- (void)stopAndHide:(const char *)reason {
    self.agentActive = NO;
    self.hasAgentPt = NO;
    self.canvas.activeBorder = NO;
    [self.canvas.ripples removeAllObjects];
    [self.canvas.drags removeAllObjects];
    [self.canvas.annots removeAllObjects];
    [self.canvas setNeedsDisplay:YES];
    [self syncVisibility];
    emit_abort(reason);
}

- (void)onStopClick:(id)sender {
    (void)sender;
    [self stopAndHide:"hud_stop"];
}

- (void)setupMonitors {
    __weak SkydiveHUDApp *wself = self;
    self.keyMonitor = [NSEvent addGlobalMonitorForEventsMatchingMask:NSEventMaskKeyDown handler:^(NSEvent *ev) {
        if (!wself.agentActive) return;
        if (ev.keyCode == 53 /* Escape */) {
            NSTimeInterval now = [NSDate timeIntervalSinceReferenceDate];
            if (now - wself.lastEscTime <= 0.55) {
                wself.lastEscTime = 0;
                [wself stopAndHide:"double_esc"];
            } else {
                wself.lastEscTime = now;
            }
        }
    }];
    self.mouseMonitor = [NSEvent addGlobalMonitorForEventsMatchingMask:NSEventMaskMouseMoved handler:^(NSEvent *ev) {
        (void)ev;
        if (!wself.agentActive || !wself.hasAgentPt) return;
        NSTimeInterval now = [NSDate timeIntervalSinceReferenceDate];
        if (now - wself.lastAgentMoveTime < 0.65) return;   /* 跳过 Agent 刚移动的宽限窗 */
        CGEventRef ce = CGEventCreate(NULL);
        if (!ce) return;
        CGPoint cur = CGEventGetLocation(ce);
        CFRelease(ce);
        double dist = hypot(cur.x - wself.lastAgentPt.x, cur.y - wself.lastAgentPt.y);
        if (dist > 95.0) [wself stopAndHide:"mouse_takeover"];
    }];
}

- (void)ensureTimer {
    if (self.animTimer) return;
    self.animTimer = [NSTimer scheduledTimerWithTimeInterval:1.0 / 30.0 target:self selector:@selector(onTick:) userInfo:nil repeats:YES];
}

- (void)onTick:(NSTimer *)t {
    (void)t;
    NSTimeInterval now = [NSDate timeIntervalSinceReferenceDate];
    NSMutableArray *kr = [NSMutableArray array];
    for (SkydiveRipple *r in self.canvas.ripples) if (now - r.t0 < 0.85) [kr addObject:r];
    self.canvas.ripples = kr;
    NSMutableArray *kd = [NSMutableArray array];
    for (SkydiveDrag *d in self.canvas.drags) if (now - d.t0 < 1.0) [kd addObject:d];
    self.canvas.drags = kd;
    NSMutableArray *ka = [NSMutableArray array];
    for (SkydiveAnnot *a in self.canvas.annots) if (a.expireAt <= 0 || now < a.expireAt) [ka addObject:a];
    self.canvas.annots = ka;
    [self.canvas setNeedsDisplay:YES];
    if (!kr.count && !kd.count && !ka.count) {
        [self.animTimer invalidate];
        self.animTimer = nil;
        [self syncVisibility];
    }
}

- (void)handleCommand:(NSDictionary *)obj {
    NSString *cmd = [obj[@"cmd"] isKindOfClass:[NSString class]] ? obj[@"cmd"] : @"";
    NSTimeInterval now = [NSDate timeIntervalSinceReferenceDate];
    if ([cmd isEqualToString:@"quit"]) {
        [NSApp terminate:nil];
        return;
    }
    if ([cmd isEqualToString:@"clear"]) {
        [self.canvas.annots removeAllObjects];
        [self.canvas setNeedsDisplay:YES];
        [self syncVisibility];
        return;
    }
    if ([cmd isEqualToString:@"status"]) {
        BOOL act = [obj[@"active"] boolValue];
        NSString *txt = [obj[@"text"] isKindOfClass:[NSString class]] ? obj[@"text"] : @"";
        self.agentActive = act;
        if (!act) self.hasAgentPt = NO;
        self.canvas.activeBorder = act;
        [self.canvas setNeedsDisplay:YES];
        self.pillDot.layer.backgroundColor = [NSColor colorWithSRGBRed:0.15 green:0.65 blue:1.0 alpha:1.0].CGColor;
        self.pillLabel.stringValue = txt.length ? [NSString stringWithFormat:@"Skydive · %@", txt] : @"Skydive · 运行中 · 双击 Esc 停止";
        [self syncVisibility];
        return;
    }
    if ([cmd isEqualToString:@"ripple"]) {
        SkydiveRipple *r = [SkydiveRipple new];
        r.pt = CGPointMake([obj[@"x"] doubleValue], [obj[@"y"] doubleValue]);
        r.label = [obj[@"label"] isKindOfClass:[NSString class]] ? obj[@"label"] : @"";
        r.t0 = now;
        self.lastAgentPt = r.pt;
        self.lastAgentMoveTime = now;
        self.hasAgentPt = YES;
        [self.canvas.ripples addObject:r];
        [self syncVisibility];
        [self ensureTimer];
        [self.canvas setNeedsDisplay:YES];
        return;
    }
    if ([cmd isEqualToString:@"drag"]) {
        SkydiveDrag *d = [SkydiveDrag new];
        d.p1 = CGPointMake([obj[@"x1"] doubleValue], [obj[@"y1"] doubleValue]);
        d.p2 = CGPointMake([obj[@"x2"] doubleValue], [obj[@"y2"] doubleValue]);
        d.t0 = now;
        self.lastAgentPt = d.p2;
        self.lastAgentMoveTime = now;
        self.hasAgentPt = YES;
        [self.canvas.drags addObject:d];
        [self syncVisibility];
        [self ensureTimer];
        [self.canvas setNeedsDisplay:YES];
        return;
    }
    if ([cmd isEqualToString:@"annotate"]) {
        NSDictionary *pay = [obj[@"payload"] isKindOfClass:[NSDictionary class]] ? obj[@"payload"] : obj;
        NSString *act = [pay[@"action"] isKindOfClass:[NSString class]] ? pay[@"action"] : @"show";
        if ([act isEqualToString:@"clear"]) {
            [self.canvas.annots removeAllObjects];
            [self.canvas setNeedsDisplay:YES];
            [self syncVisibility];
            return;
        }
        double dur = [pay[@"duration_sec"] doubleValue];
        if (dur <= 0) dur = 12.0;
        if (dur > 60.0) dur = 60.0;
        [self.canvas.annots removeAllObjects];
        NSArray *items = [pay[@"items"] isKindOfClass:[NSArray class]] ? pay[@"items"] : @[];
        NSColor *defC = [NSColor colorWithSRGBRed:0.15 green:0.65 blue:1.0 alpha:1.0];
        for (id it in items) {
            if (![it isKindOfClass:[NSDictionary class]]) continue;
            NSDictionary *m = (NSDictionary *)it;
            SkydiveAnnot *a = [SkydiveAnnot new];
            a.kind = [m[@"kind"] isKindOfClass:[NSString class]] ? m[@"kind"] : @"box";
            a.rect = CGRectMake([m[@"x"] doubleValue], [m[@"y"] doubleValue], [m[@"w"] doubleValue], [m[@"h"] doubleValue]);
            a.p2 = CGPointMake([m[@"x2"] doubleValue], [m[@"y2"] doubleValue]);
            a.text = [m[@"text"] isKindOfClass:[NSString class]] ? m[@"text"] : @"";
            a.color = parse_hex_color(m[@"color"], defC);
            a.expireAt = now + dur;
            [self.canvas.annots addObject:a];
        }
        [self syncVisibility];
        [self ensureTimer];
        [self.canvas setNeedsDisplay:YES];
    }
}

- (void)startStdinLoop {
    dispatch_async(dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
        char buf[32768];
        while (fgets(buf, sizeof buf, stdin)) {
            NSData *d = [NSData dataWithBytes:buf length:strlen(buf)];
            id obj = [NSJSONSerialization JSONObjectWithData:d options:0 error:nil];
            if ([obj isKindOfClass:[NSDictionary class]]) {
                dispatch_async(dispatch_get_main_queue(), ^{ [self handleCommand:(NSDictionary *)obj]; });
            }
        }
        dispatch_async(dispatch_get_main_queue(), ^{ [NSApp terminate:nil]; });
    });
}

- (void)applicationDidFinishLaunching:(NSNotification *)note {
    (void)note;
    [self setupWindows];
    [self setupMonitors];
    [self startStdinLoop];
}
@end

int main(void) {
    @autoreleasepool {
        [NSApplication sharedApplication];
        [NSApp setActivationPolicy:NSApplicationActivationPolicyAccessory];
        SkydiveHUDApp *del = [SkydiveHUDApp new];
        [NSApp setDelegate:del];
        [NSApp run];
    }
    return 0;
}
#endif
