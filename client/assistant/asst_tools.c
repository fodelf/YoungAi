/* asst_tools.c — 助理的能力注册表(总纲 docs/assistant_arch.md §2): 每个工具一行 —— 名字 / OpenAI schema / 执行点 / 守门类别 / 可用条件。
 * asst_tools_json 遍历这张表把 avail 为真的行随请求发给 ds4-server(它按官方 TOOLS_TEMPLATE 渲染); asst_tool_exec 查表分发执行。
 * 新能力 = 加一行 + 一个执行函数, 不碰提示词、不碰循环、不碰页面渲染(10-12 用户: 通用助手, 不要任何定制化提示词)。
 * 场景知识只许住在三处: 工具的 description(模型什么时候用它、结果长什么样、拿不到数据会怎样)、设备端平台表(链接怎么拼)、工具内部的降级(没 key 怎么办)。
 * 执行点: MEM = 主进程直接写 memory/; SBX = asst_guard_spec 给的沙盒规则里 fork 子进程跑; NET = 火狐(tool_browser.c / tool_geo.c); DEV = 用户正在用的那台设备, 页面执行。
 * 可用条件按设备与本机稳定(报了能力 / 装了火狐), 不按 key 有无忽隐忽现: 模型会学到"这个工具有时候没有"然后自己绕路。
 * 网页正文太长时只给模型头 16 KB, 全文落工作区 .web/ 下, 模型要更多就 read_file 分页 —— 一页 900 KB 的正文直接塞进上下文是 30 万 token 的预填。 */
#include "asst_project.h"
#include "asst_desktop.h"
#include "asst_verify.h"
#include <sys/stat.h>
#include <time.h>

#define WEB_HEAD ASST_READ_BYTES   /* 与 read_file 一页同量(16 KB ≈ 5~6k token); 以前 48 KB, 一页就是 1.5 万 token 的预填 */
#define RUN_TMO_DEFAULT 60
#define RUN_TMO_MAX 600

#define TOOL(name, desc, props, req) "{\"type\":\"function\",\"function\":{\"name\":\"" name "\",\"description\":\"" desc "\",\"parameters\":{\"type\":\"object\",\"properties\":{" props "},\"required\":[" req "]}}}"
#define S(n, d) "\"" n "\":{\"type\":\"string\",\"description\":\"" d "\"}"
#define I(n, d) "\"" n "\":{\"type\":\"integer\",\"description\":\"" d "\"}"
#define N(n, d) "\"" n "\":{\"type\":\"number\",\"description\":\"" d "\"}"
#define B(n, d) "\"" n "\":{\"type\":\"boolean\",\"description\":\"" d "\"}"

enum { MEM, SBX, NET, DEV, PHONE, DESK, TASK, PUSH, DB };
extern bool asst_desk_b_screen(const asst_tctx *, ds4_buf *), asst_desk_b_click(const asst_tctx *, ds4_buf *), asst_desk_b_drag(const asst_tctx *, ds4_buf *), asst_desk_b_scroll(const asst_tctx *, ds4_buf *), asst_desk_b_type(const asst_tctx *, ds4_buf *), asst_desk_b_key(const asst_tctx *, ds4_buf *), asst_desk_b_open(const asst_tctx *, ds4_buf *), asst_desk_b_annot(const asst_tctx *, ds4_buf *);
typedef struct {
    const char *name, *schema;   /* schema 为 NULL 的行由 build 按上下文拼(run 的工具箱、open_app 的 app 枚举) */
    int site, wait;              /* wait: DEV 工具要不要等设备交回结果 */
    const char *cap;             /* 非 NULL: 页面报了这个能力才有 */
    bool need_browser;           /* 本机要有火狐 */
    bool (*build)(const asst_tctx *, ds4_buf *);   /* 返回 false = 这条消息没有这个工具 */
    bool reach;                  /* 能进用户别的 app/账号(系统分享面板、打开 app、云手机): 表里有一个, system 才带"设备与账号"记忆(asst_tools_reach) */
    bool core;                   /* true = 直接进初始 tools 列表; false = 通过 use_tool 渐进披露(KV 前缀始终稳定) */
    const char *brief;           /* use_tool 目录里的一行简述 */
} asst_tool;

static bool build_use_tool(const asst_tctx *c, ds4_buf *b);

/* 技能专属工具: 所属技能装着且开着才有(10-19 用户: "skill 关闭了, 但 function 还能 call")。不挂的话技能页关掉 finance,
 * 模型照样从工具表看到 market_data 去查行情, 开关等于没关。只收为某个技能专门写的数据源; write_document / web_search 这类
 * 多个技能共用的通用工具不许进来 —— 挂上去关一个 pptx 技能就连 Word 都写不了。归属写在代码里不写在 SKILL.md: 工具是代码,
 * 技能是用户能导入的文件, 让文件自己声明"我拥有 market_data", 别处导进来的同名声明就能抢走它。 */
static const struct { const char *tool, *skill; } OWNED[] = { { "market_data", "finance" }, { "lottery_data", "lottery" } };
static bool owner_off(const char *tool) {   /* 有所属技能且那个技能删了或关了 */
    for (size_t i = 0; i < sizeof OWNED / sizeof OWNED[0]; i++) if (!strcmp(tool, OWNED[i].tool)) return !asst_skill_enabled(OWNED[i].skill);
    return false;
}

static bool has_item(const char *list, const char *item) {   /* 逗号表整词匹配: share 不匹配 share_files */
    const size_t n = strlen(item);
    for (const char *p = list; p && (p = strstr(p, item)); p += n) if ((p == list || p[-1] == ',') && (p[n] == 0 || p[n] == ',')) return true;
    return false;
}

static bool build_run(const asst_tctx *c, ds4_buf *b) {
    const char *d = (c && c->project_id && c->project_id[0]) ? asst_toolbox_code_desc() : asst_toolbox_desc();
    ds4_buf_puts(b, "{\"type\":\"function\",\"function\":{\"name\":\"run\",\"description\":"); ds4_json_escape(b, d);
    ds4_buf_puts(b, ",\"parameters\":{\"type\":\"object\",\"properties\":{" S("command", "Shell command (bash -c)") "," I("timeout_sec", "Timeout in seconds (default 60, max 600)") "},\"required\":[\"command\"]}}}");
    return true;
}

/* open_app 的 app 参数是枚举, 值 = 页面报的、这台设备平台表里有的 app 名(抖音/微信/钉钉/支付宝…); 怎么拼 scheme 是页面的事 */
static bool build_open_app(const asst_tctx *c, ds4_buf *b) {
    if (!c->apps || !c->apps[0]) return false;
    ds4_buf_puts(b, "{\"type\":\"function\",\"function\":{\"name\":\"open_app\",\"description\":\"Open an app on the user's device, optionally at a search or a page: douyin opens its search for `query`; meituan and eleme (food delivery) open their search for `query`, so pass a shop name and the user orders and pays there; dingtalk and alipay can open `url` inside the app; wechat only opens (it accepts no content; to send text or a file into WeChat/DingTalk use share, which opens the system share sheet).\","
                      "\"parameters\":{\"type\":\"object\",\"properties\":{\"app\":{\"type\":\"string\",\"enum\":[");
    int k = 0;
    for (const char *p = c->apps; *p; ) { const char *e = strchr(p, ','); const size_t n = e ? (size_t)(e - p) : strlen(p); if (n) { ds4_buf_puts(b, k++ ? ",\"" : "\""); ds4_buf_append(b, p, n); ds4_buf_putc(b, '"'); } p += n + (e ? 1 : 0); }
    ds4_buf_puts(b, "]}," S("query", "Search text, for apps that can open a search") "," S("url", "Web page to open inside the app, for apps that support it") "},\"required\":[\"app\"]}}}");
    return k > 0;
}

/* make_video: 旁白那半句按本机有没有语音引擎拼(一台机器稳定, 和 run 的工具箱同一套做法) */
static bool build_make_video(const asst_tctx *c, ds4_buf *b) {
    (void)c;
    const char *tts = asst_tts_kind();
    ds4_buf d = {0};
    ds4_buf_puts(&d, "Make an MP4 video by writing the animation yourself as one self-contained HTML page: CSS animations, the Web Animations API, SVG, or a <canvas> drawn from a global function render(t) with t in seconds. "
                     "The page is rendered frame by frame at 1920x1080 (portrait: 1080x1920), 30 fps, for `seconds` seconds, on a virtual clock: Date, performance.now, requestAnimationFrame, setTimeout, setInterval and every CSS or Web animation are stepped to each frame's time, so drive everything from time and never wait on real time. "
                     "The viewport is exactly the video size (100vw x 100vh). Workspace images and fonts are referenced by relative path; there is no network, so external URLs fail. System fonts are available, Chinese included. Keep text inside a 5% margin and at least 40 px tall so it reads on a phone. ");
    if (tts[0]) ds4_buf_puts(&d, "`narration` is a list of {at, text}: each text is spoken with the voice on this machine starting at `at` seconds (Chinese or English picked from the text). "
                                 "Narrate everything that appears on screen, scene by scene through the last one, each line starting when its scene appears, and say the words that are on screen at that moment. "
                                 "You cannot know how long a line takes before it is spoken: the result reports when each line actually ended, the measured speaking rate, gaps where nothing is said and the seconds at the end with no speech; move or add lines from that and call again until the speech covers the picture. ");
    else ds4_buf_puts(&d, "Narration is not available on this machine (no speech engine), so do not pass `narration`. ");
    ds4_buf_puts(&d, "`music` is a .wav file in the workspace mixed under everything. Output is H.264 + AAC in MP4 that plays in WeChat, DingTalk and phone galleries. "
                     "Result: path, size, duration, three saved frames (start, middle, end), what was spoken, and the page's console errors if any; fix them and call again. "
                     "This renders animation you write; it does not generate camera footage from a prompt. Write the path in your answer and the user can download the video under it.");
    ds4_buf_puts(b, "{\"type\":\"function\",\"function\":{\"name\":\"make_video\",\"description\":"); ds4_json_escape(b, d.ptr); ds4_buf_free(&d);
    ds4_buf_puts(b, ",\"parameters\":{\"type\":\"object\",\"properties\":{" S("path", "File path ending in .mp4 (relative = inside the workspace)") "," S("html", "The whole animated page: HTML with inline CSS and JS") ","
                    N("seconds", "Video length in seconds, at most 300") "," B("portrait", "true for a vertical 1080x1920 video (phone full screen); default horizontal 1920x1080") ",");
    if (tts[0]) ds4_buf_puts(b, "\"narration\":{\"type\":\"array\",\"description\":\"Spoken lines, e.g. [{\\\"at\\\": 0.5, \\\"text\\\": \\\"…\\\"}]\",\"items\":{\"type\":\"object\",\"properties\":{\"at\":{\"type\":\"number\",\"description\":\"Start time in seconds\"},\"text\":{\"type\":\"string\",\"description\":\"What to say\"}},\"required\":[\"at\",\"text\"]}},");
    ds4_buf_puts(b, S("music", "Optional background music: a .wav file in the workspace") "},\"required\":[\"path\",\"html\",\"seconds\"]}}}");
    return true;
}

static const asst_tool TOOLS[] = {
    /* 三类照别家分段(docs/assistant.md §3.5); "说记就记、说记住了之前先调"两条照 ChatGPT bio 工具 —— 模型常回一句"好的记住了"却没调 */
    { "remember", TOOL("remember", "Save one thing the user explicitly told you, for future conversations; one thing per call, as a short sentence. "
                       "kind: fact = about the user themselves (name, family, work, where they live); habit = how the user wants you to work from now on (what they said with 'from now on', 'by default', 'always'); "
                       "env = the state of their devices and accounts (what is installed or signed in, how a contact is saved). "
                       "When the user asks you to remember something, always call this, even if it looks trivial or is already saved, and call it before saying you will remember. "
                       "Never store passwords, codes, card numbers or other people's private details.",
                       "\"kind\":{\"type\":\"string\",\"enum\":[\"fact\",\"habit\",\"env\"],\"description\":\"fact, habit or env\"}," S("text", "The thing to remember, as a short sentence"), "\"kind\",\"text\""), MEM, 0, NULL, false, NULL, false, true, NULL },
    { "forget", TOOL("forget", "Delete remembered lines (of any kind) that contain the given text.", S("text", "Text contained in the lines to delete"), "\"text\""), MEM, 0, NULL, false, NULL, false, false, "Delete saved memory lines containing given text" },
    /* 技能(src/skill/skill.c): 描述里列已装技能的"名字: 一句描述", 正文模型调了才给(渐进披露); 一个都没装这行就不在 */
    { "use_skill", NULL, MEM, 0, NULL, false, asst_skill_build_tool, false, true, NULL },
    /* 工具渐进披露(与 use_skill 同构): 只在初始列表列核心工具与一张简明目录, 专业工具按需加载完整 schema 后直接调用 */
    { "use_tool", NULL, MEM, 0, NULL, false, build_use_tool, false, true, NULL },
    /* 连接器(asst_conn.c): 描述里列开着的连接器与各种库怎么查; 一个没开这行就不在 */
    { "query_db", NULL, DB, 0, NULL, false, asst_conn_build_tool, false, false, "Run read-only queries against configured databases" },
    { "read_file", TOOL("read_file", "Read a text file with line numbers (up to 400 lines per call). Relative paths are inside the workspace or project root.", S("path", "File path") "," I("start", "First line to show, 1-based (default 1)") "," I("lines", "How many lines (default and max 400)"), "\"path\""), SBX, 0, NULL, false, NULL, false, true, NULL },
    { "list_dir", TOOL("list_dir", "List a directory. Relative paths are inside the workspace or project root; empty = root.", S("path", "Directory path"), ""), SBX, 0, NULL, false, NULL, false, false, "List files and subdirectories in a directory" },
    { "find_files", TOOL("find_files", "Find files recursively by glob pattern (skips .git, node_modules, build artifacts).", S("glob", "Filename or path glob, e.g. *.c or src/*.ts (omit to list all files)") "," S("path", "Optional subdirectory path"), ""), SBX, 0, NULL, false, NULL, false, false, "Find files recursively by glob pattern" },
    { "search_files", TOOL("search_files", "Find lines matching a literal substring or regex under a directory (recursive, skips .git and build dirs).", S("pattern", "Substring or POSIX regex to find") "," S("path", "Directory or file to search (default root)") "," S("glob", "Only file names matching this pattern, e.g. *.c") "," B("regex", "Treat pattern as POSIX extended regex (default false)") "," B("case_sensitive", "Case-sensitive search (default true)") "," I("context", "Context lines before and after each match, 0..5 (default 0)"), "\"pattern\""), SBX, 0, NULL, false, NULL, false, false, "Search text or regex lines across files" },
    { "write_file", TOOL("write_file", "Create or overwrite a whole text file in the workspace (.md, .txt, .csv, .html, code). For Word use write_document and for Excel use write_xlsx. Parent folders are created; the old version is kept in .trash. Write the path in your answer and the user can download the file under it. An .html file is also shown rendered under your answer, sandboxed with no network: put CSS, JS and images inline or as files in the same folder (or its subfolders) and reference them by relative path; external URLs (CDN scripts, web fonts, remote images) do not load there.", S("path", "File path") "," S("content", "Full file content"), "\"path\",\"content\""), SBX, 0, NULL, false, NULL, false, true, NULL },
    /* 官方产出工具(方案稿 docs/assistant_office.md): 内容一次给够、一轮出文件、版式写死; 和 run 摸 pandoc/python 比省 2~3 轮 */
    { "write_document", TOOL("write_document", "Create a Word (.docx), PDF (.pdf) or PowerPoint (.pptx) file from Markdown; the format comes from the path's extension. Supported Markdown: # ## ### headings, paragraphs, - and 1. lists (two levels), **bold**, *italic*, `code`, fenced code blocks, > quotes, GFM | tables |, links, and images ![alt](workspace path to a .png or .jpg). For .pptx a line `---` starts a new slide; the first heading on a slide is its title; an HTML comment <!-- ... --> on a slide becomes speaker notes; a slide with one image plus text puts the text left and the image right; a first slide with only a heading and one line is a title slide. Slide layouts are chosen from the content (the pptx skill explains each): a slide with only a heading is a section divider; a heading plus a 2-5 column table with exactly one data row becomes big-number cards; a heading plus 2-6 bullets that each start with **bold** text becomes a card grid; two ### subheadings become two columns; a lone > quote becomes a quote slide; a table whose first header cell is bar, line or pie becomes a native chart (header = series names, rows = category + numbers); a title or section slide with one image puts that photo over the right half, cropped to fill; in a card grid an image placed right before a bullet's **bold** phrase becomes that card's icon. Pages are A4 (slides 16:9) with a built-in style (fonts, spacing, page numbers), so write content, not layout; for slides pick the look with `theme`. Give the content either as `markdown` or, when it is already in a workspace file (one you wrote earlier, or one the user gave you), as `source` with that file's path: converting an existing file this way takes one short call instead of retyping it. `also` writes the same content in a second format (docx <-> pdf) in the same call. Result: the saved path, size and what it contains. Write the path in your answer and the user can download the file under it.",
                      S("path", "File path ending in .docx, .pdf or .pptx (relative = inside the workspace)") "," S("markdown", "The whole document as Markdown (omit when using source)") "," S("source", "Path of an existing Markdown or text file to convert instead of sending markdown, e.g. report.md") "," S("also", "Optional second format for the same content: \\\"pdf\\\" for a .docx path, \\\"docx\\\" for a .pdf path") "," S("theme", "Slide look, .pptx only: clean = white, near-black titles, one teal accent (default, business / formal); tech = dark navy with cyan accents, for technology, AI, products, startups, or whenever the user asks for a tech / modern / cool / dark look; warm = light sand with terracotta accents, for lifestyle, education, food; forest = white with deep green, for environment, agriculture, health; berry = dark berry with gold accents, for culture, art, brands, celebrations. Choose from the user's words and the topic; when they ask for a style, never leave it on clean"), "\"path\""), SBX, 0, NULL, false, NULL, false, false, "Create Word (.docx), PDF (.pdf) or PowerPoint (.pptx) from Markdown" },
    { "write_xlsx", TOOL("write_xlsx", "Create an Excel workbook (.xlsx); the path must end with .xlsx. sheets is an array like [{\\\"name\\\":\\\"Sales\\\",\\\"columns\\\":[\\\"Month\\\",\\\"Revenue\\\"],\\\"rows\\\":[[\\\"Jan\\\",120],[\\\"Total\\\",\\\"=SUM(B2:B2)\\\"]]}]. Numbers stay numbers; strings starting with = are formulas: SUM, AVERAGE, MIN, MAX, COUNT, + - * / ^, cell references (B2) and ranges (B2:B9) are computed here so phone previews show values; any other function is left for Excel to compute on open and is listed in the result. The header row (columns) is bold and frozen, columns are sized to content. Result: path, size, formula count.",
                      S("path", "File path ending in .xlsx (relative = inside the workspace)") "," "\"sheets\":{\"type\":\"array\",\"description\":\"One object per sheet: name, columns (header strings), rows (arrays of numbers / strings / formulas)\",\"items\":{\"type\":\"object\"}}", "\"path\",\"sheets\""), SBX, 0, NULL, false, NULL, false, false, "Create styled Excel workbooks (.xlsx) with formulas" },
    { "make_video", NULL, SBX, 0, NULL, true, build_make_video, false, false, "Render an animated MP4 video from HTML/CSS/Canvas and optional narration/music" },
    /* 画图(tool_render.c): 本机没有文生图模型, 插画 / 示意图 / 图标 / 封面配图让模型用 SVG+CSS 画, 火狐截成 PNG; 给文档和 PPT 配图(10-18 用户: "素材图片太少") */
    { "render_image", TOOL("render_image", "Draw a picture by writing it as one self-contained HTML page (inline SVG, CSS gradients and shapes, or a <canvas> painted by inline script) and get it back as a PNG file in the workspace, to put in documents and slides with ![caption](path) or to hand to the user. Use it for illustrations, diagrams, flow charts, icons, infographics and cover art when there is no suitable photo. No network: draw with shapes, gradients and system fonts (Chinese included); workspace images may be referenced by relative path. The page is rendered at width x height pixels, default 1600x900 (a slide picture looks best at 1600x900; a square icon at 800x800); fill the whole viewport, style the body background yourself (it is white otherwise). The result comes back as a picture to check: if it looks wrong, fix the HTML and call again.",
                      S("path", "File path ending in .png (relative = inside the workspace)") "," S("html", "The whole page: HTML with inline SVG / CSS / JS") "," I("width", "Pixels wide, 64-4096 (default 1600)") "," I("height", "Pixels high, 64-4096 (default 900)"), "\"path\",\"html\""), SBX, 0, NULL, true, NULL, false, false, "Draw diagrams, charts, icons or illustrations as HTML/SVG and save PNG" },
    /* 改图(tool_image.c, 方案稿 docs/assistant_image.md): 参数化的一串操作, 一次调用出成品; 范围能给点就给点(ds4-seg 分割出外接框/掩膜, 模型指点准、给框不准), recolor 没有分割模型时退颜色流水线; 结果带回成品 + 叠红图 / 放大核对图 */
    { "edit_image", TOOL("edit_image", "Edit an image in the workspace with a list of operations applied in order, and get the result back as a picture to check. Coordinates are pixels of the source image (origin top-left; the size is shown next to the attachment and in every result). To change the color of one thing use recolor with a few points well inside that thing and, only if something else got included, avoid points on that other thing (a hanger, a hand): the tool segments the thing from those points, keeps the shading and feathers the edge, so you choose where, not which pixels. Avoid points right next to the thing's edge are ignored (they would only carve the edge away); background needs no avoid points, and never put avoid points on parts of the thing itself (buttons, pockets, trim are part of a garment). The result includes the edited picture and a copy with the mask tinted red: judge the mask from the red copy (shading and highlights are kept on purpose, lighter streaks inside are normal); only if red clearly covers something else add one avoid point there, or if it clearly misses a part add one point there, then call again. 2 to 6 points are enough; more points make the mask worse. Other ops: crop {x,y,w,h}; resize {width and/or height}; rotate {degrees 90|180|270}; flip {axis h|v}; adjust {brightness,contrast,saturation -100..100, optional region {x,y,w,h}}; blur {region, radius}; pixelate {region, block} for hiding faces or text; draw {shape rect|ellipse|line|arrow, x,y,w,h or x1,y1,x2,y2, color, width, fill}; paste {src workspace image, x, y, width, opacity}; cutout {points, avoid} keeps only the thing under the points on a transparent background (last op; paste the saved PNG in another call). crop, draw, pixelate, blur and adjust also take points instead of a box: the box becomes the outline of the thing under the points, which is more exact than a box you estimate, so for one whole object (a faucet, a chair, a person) give points. Points pick whole objects; for a part of one (a face), give the box. Ops with points come before crop/resize/rotate/flip. Output is PNG. Edits that touch one area also return an enlarged view of that area with a coordinate grid: check the edit there. To find exact coordinates before editing, use view_image. Do not analyze pixels with scripts; look at the picture and call this. Write the path in your answer and the user can download the picture under it.",
                       S("path", "Source image in the workspace (jpg/png/bmp/gif)") "," "\"ops\":{\"type\":\"array\",\"description\":\"Operations in order, each {op: name, ...}, e.g. [{\\\"op\\\":\\\"recolor\\\",\\\"points\\\":[[640,900],[300,1000]],\\\"avoid\\\":[[560,610]],\\\"color\\\":\\\"#141414\\\"}]\",\"items\":{\"type\":\"object\"}}" "," S("out", "Output path ending in .png (default: next to the source as <name>-edited.png)"), "\"path\",\"ops\""), SBX, 0, NULL, false, NULL, false, false, "Edit, crop, resize, cutout or recolor workspace images" },
    /* 只看不改(tool_image.c): 一块放大 + 原图坐标网格; 模型整图上指小东西偏约 10%, 放大读网格偏 7~13 px(docs/assistant_image.md §3.7) */
    { "view_image", TOOL("view_image", "Look closer at part of an image in the workspace without changing it. Returns the region enlarged, with a magenta grid whose crossing labels are that point's x,y in source pixels. Positions you estimate on a whole picture are rough (about a tenth of its size off), so before editing something small, look at it here and take the coordinates from the grid numbers.",
                       S("path", "Image in the workspace") "," I("x", "Left of the region in source pixels (omit x,y,w,h for the whole image)") "," I("y", "Top of the region") "," I("w", "Width of the region") "," I("h", "Height of the region"), "\"path\""), SBX, 0, NULL, false, NULL, false, false, "Inspect an image region with a pixel coordinate grid" },
    /* 看文件(tool_view.c, 校验相 docs/assistant_verify.md): 像用户那样看任何产物, 模型核自己的活用; 网页要火狐, 没有时结果里直说(不按火狐有无忽隐忽现) */
    { "view_file", TOOL("view_file", "See a file the way the user will see it, to check your own work before you say it is done. A web page (.html/.svg) comes back rendered as pictures at the moments in `times` (default 0 s and 1 s; a moment identical to the one before is not repeated), with the script errors the browser reported and the resources that failed to load (missing files, blocked external URLs); an image comes back as the picture; a video as the frames saved when it was made; .docx/.pptx/.xlsx as their text; .pdf as extracted text when this machine can; anything else as its first lines. It changes nothing.",
                      S("path", "File path (relative = inside the workspace)") "," I("width", "Web pages only: viewport width in pixels, 64-4096 (default 1280)") "," I("height", "Web pages only: viewport height in pixels (default 800)") "," "\"times\":{\"type\":\"array\",\"description\":\"Web pages only: up to 4 moments in seconds to look at, e.g. [0, 2.5, 6] (default [0, 1])\",\"items\":{\"type\":\"number\"}}", "\"path\""), SBX, 0, NULL, false, NULL, false, false, "Preview HTML pages (screenshots), documents, spreadsheets, images or video" },
    { "edit_file", TOOL("edit_file", "Replace text in a file and return updated surrounding lines + diff. old_string must match once unless replace_all=true; for large blocks you may write head\\n[upto]\\ntail in old_string with unique head and tail anchors.", S("path", "File path") "," S("old_string", "Exact text to replace (or unique head\\n[upto]\\ntail anchors)") "," S("new_string", "Replacement text") "," B("replace_all", "Replace every occurrence"), "\"path\",\"old_string\",\"new_string\""), SBX, 0, NULL, false, NULL, false, false, "Replace exact text or anchored blocks in an existing file" },
    { "delete_file", TOOL("delete_file", "Delete a regular file (a backup is kept in .trash).", S("path", "File path"), "\"path\""), SBX, 0, NULL, false, NULL, false, false, "Delete a regular file (backed up to .trash)" },
    { "run", NULL, SBX, 0, NULL, false, build_run, false, true, NULL },
    { "web_search", TOOL("web_search", "Search the web (Bing) and get result titles and links.", S("query", "Search query"), "\"query\""), NET, 0, NULL, true, NULL, false, true, NULL },
    /* 取图(tool_fetch.c): 照片 = Bing 图片搜索下第一张够大的, 图标 = Iconify 开源图标上色; 都经火狐 canvas 转码落工作区, 结果带图回来核对(10-18 用户: "设备图片等等交给 web search") */
    { "fetch_image", TOOL("fetch_image", "Get a picture from the web into the workspace: kind photo (default) searches the web for a photo of the query (a device, a place, a scene, a product) and saves the first large enough result as JPEG, max 1600 px on the long side, with its source; kind icon searches 200k open-source icon sets (Material, Tabler, Lucide, brand logos, color emoji) and saves one icon as a transparent PNG in the color you give. Use photos for covers, section pages and anything real-world (hardware, offices, cities); use icons in card lists (![](path) right before the bold phrase) and as small visuals; draw diagrams and charts with render_image instead. The result comes back as a picture to check; a photo that does not fit the topic: call again with a more specific query (brand, model, 'close-up', 'dark background'). Photos belong to their owners: fine inside a deck or document, name the source if the work is published.",
                      S("query", "What the picture shows; for icons an English noun (server, shield, chart, phone)") "," S("path", "Where to save, relative to the workspace: .jpg for photo, .png for icon") "," S("kind", "photo (default) or icon") "," S("color", "icon only: hex color like #22D3EE (default black); use the theme's accent for slides") "," I("size", "icon only: pixels, 64-2048 (default 512)") "," S("set", "icon only: limit to icon sets, e.g. mdi,tabler,lucide (monochrome, colorable), logos,devicon (brand logos), fluent-emoji-flat,noto (color emoji)") "," S("name", "icon only: exact icon id from an earlier result, e.g. mdi:server, instead of query"), "\"query\",\"path\""), NET, 0, NULL, true, NULL, false, false, "Search web photos or Iconify icons and save into the workspace" },
    { "visit_page", TOOL("visit_page", "Open a web page and get its readable text and links.", S("url", "http(s) URL"), "\"url\""), NET, 0, NULL, true, NULL, false, true, NULL },
    /* 行情(tool_market.c, 10-18): 东方财富公开接口, 字段翻成中文、金额换算、区间涨跌算好再给模型; 怎么组合着用写在仓库自带技能 skills/finance */
    { "market_data", TOOL("market_data", "Stock-market data from Eastmoney: China A-shares, Hong Kong and US stocks, indices, ETFs and funds. "
                          "what=search: find codes for a name. quote: latest price, change, open/high/low, volume, turnover, PE, PB and market value of up to 20 symbols in one call. "
                          "history: daily, weekly or monthly candles (forward-adjusted) with the change, high and low over the period already computed. "
                          "financials: main indicators of the latest reports (revenue, net profit and their year-on-year growth, EPS, ROE, gross margin, debt ratio; A-shares only). "
                          "news: latest finance articles for a keyword (a company name works best, a topic works too). notices: a listed company's latest announcements (A-shares only). "
                          "market: the major China, Hong Kong and US indices, with A-share advance/decline counts. "
                          "Symbols: names (贵州茅台), 6-digit A-share codes (600519; a 6-digit code means a stock or fund, for an index give its name or sh000001), sh/sz/bj codes, Hong Kong codes (00700), US tickers (AAPL), or a secid from search (1.600519). "
                          "Quotes can be delayed; each result says when it was updated (Beijing time). For prices and financials use this, not web pages, and never state a number it did not return.",
                          "\"what\":{\"type\":\"string\",\"enum\":[\"search\",\"quote\",\"history\",\"financials\",\"news\",\"notices\",\"market\"],\"description\":\"Which data\"},"
                          S("symbols", "One or more names or codes, comma separated (quote takes up to 20, the others use the first); for news, the keyword") ","
                          S("period", "history only: day (default), week or month") "," I("count", "history: candles (default 30, max 250); news / notices: items (default 10, max 30); financials: report periods (default 4, max 12)"),
                          "\"what\""), NET, 0, NULL, true, NULL, false, false, "Fetch stock/ETF/fund quotes, history, financials, notices and market news" },
    /* 彩票(tool_lottery*.c, 10-18): 体彩中心 + 中彩网官方接口; 号码按玩法分段、奖级算好、篮球比分翻成主:客再给模型; 怎么用写在仓库自带技能 skills/lottery */
    { "lottery_data", TOOL("lottery_data", "Official China lottery data, from the China Sports Lottery (sporttery.cn) and China Welfare Lottery (cwl.gov.cn) sites. "
                          "what=draws: recent draw results of one game (numbers, sales, jackpot pool; the newest draw also lists every prize level with winners and prize per ticket, and for the football pools the matches with scores). "
                          "Games, Welfare: ssq 双色球, fc3d 福彩3D, qlc 七乐彩, kl8 快乐8; Sports: dlt 大乐透, pl3 排列3, pl5 排列5, qxc 七星彩, sfc 胜负彩/任选9场, bqc 6场半全场, jqc 4场进球. "
                          "what=matches: 竞彩 football or basketball matches on sale now with the official fixed odds (football 胜平负 and 让球; basketball 胜负, 让分, 大小分). "
                          "what=results: 竞彩 match results for recent days (score, half-time or quarters, outcome, handicap outcome). "
                          "Times are Beijing time. Never state a number, a draw or a score it did not return; past numbers do not predict the next draw.",
                          "\"what\":{\"type\":\"string\",\"enum\":[\"draws\",\"matches\",\"results\"],\"description\":\"Which data\"},"
                          S("game", "draws only: ssq, fc3d, qlc, kl8, dlt, pl3, pl5, qxc, sfc, bqc or jqc (Chinese names work too)") "," S("issue", "draws only: one draw number, e.g. 2026119 (Welfare) or 26118 (Sports); omit for the latest") ","
                          I("count", "draws only: how many recent draws (default 5, max 30)") "," S("sport", "matches / results: football (default) or basketball") ","
                          S("league", "matches / results: keep only these leagues, comma separated, by their Chinese names as the lottery writes them, e.g. 英超,西甲 or 美职篮 (NBA)") "," S("date", "results only: last day, like 2026-10-18 (default today)") "," I("days", "results only: days ending at date (default 3, max 7)"),
                          "\"what\""), NET, 0, NULL, true, NULL, false, false, "Fetch official China lottery draw results, odds and match outcomes" },
    { "nearby", TOOL("nearby", "Places around a location (restaurants, shops, hotels, stations, ...). Use this, not web_search, for anything 'nearby' / 'around here'. Coordinates come from locate (or the last fix shown in the user's message); omit lat/lng to use that last fix. With a map data source configured the result is real POIs (name, distance, address, phone, rating, coordinates); without one it is a web search scoped to the user's street, so names come from review sites and distances are not given.",
                      S("query", "What to look for, e.g. 美食 / 咖啡 / 药店 / 地铁站") "," N("lat", "Latitude (default: last fix)") "," N("lng", "Longitude (default: last fix)") "," I("radius", "Search radius in meters (default 1500)"), "\"query\""), NET, 0, NULL, true, NULL, false, false, "Search nearby restaurants, shops, hotels or stations around a location" },
    /* 设备工具: 在用户正在用的那台设备上执行; wait=1 的等设备交回结果, wait=0 的是交出去的动作(页面出按钮, 浏览器要手势才许分享/开新页, 结果立刻回"已交给设备") */
    { "locate", TOOL("locate", "Get the user's current position from their device: latitude, longitude, accuracy in meters and, when a map service is reachable, the address. The result is remembered for this conversation and shown in later messages as the last fix, so call it again only if the user may have moved or the fix is old.", "", ""), DEV, 1, "geolocation", false, NULL, false, false, "Get the user's current GPS location and street address" },
    { "read_clipboard", TOOL("read_clipboard", "Read the text currently in the clipboard of the device the user is chatting from. Use it when the user refers to something they copied.", "", ""), DEV, 1, "clipboard_read", false, NULL, false, false, "Read current clipboard text from the user's device" },
    { "pick_file", TOOL("pick_file", "Ask the user to pick a photo or a file on their device. It is saved into the workspace folder inbox/ and the saved path is returned.", S("kind", "photo or file") "," S("prompt", "What to pick, shown to the user"), "\"kind\""), DEV, 1, "file", false, NULL, false, false, "Ask the user to pick a photo or file into inbox/" },
    { "copy_text", TOOL("copy_text", "Put text on the clipboard of the user's device: use it for text the user will paste somewhere else.", S("text", "Text to copy"), "\"text\""), DEV, 0, "clipboard_write", false, NULL, false, false, "Copy text to the user's device clipboard" },
    { "share", TOOL("share", "Hand a result to another app on the user's device: a workspace file and/or text, through the system share sheet (DingTalk, WeChat, Mail, ...). Use it for conclusions or files meant for someone else or for another app; a file the user only needs to download is already offered under your answer when you write its path.", S("text", "Message text") "," S("path", "Workspace file to hand over") "," S("title", "Short title"), ""), DEV, 0, "share", false, NULL, true, false, "Hand over text or a workspace file via the system share sheet" },
    { "open_url", TOOL("open_url", "Open a web page on the user's device.", S("url", "http(s) URL"), "\"url\""), DEV, 0, "open_url", false, NULL, false, false, "Open an HTTP(S) URL on the user's device" },
    { "navigate", TOOL("navigate", "Open the user's map app at a place the user wants to go to: search text and/or coordinates. The device picks the map app.", S("query", "Place name or search text") "," N("lat", "Latitude, if known") "," N("lng", "Longitude, if known"), "\"query\""), DEV, 0, "navigate", false, NULL, false, false, "Open the user's map app to navigate to a place" },
    { "call", TOOL("call", "Open the phone dialer with a number the user wants to contact.", S("number", "Phone number"), "\"number\""), DEV, 0, "call", false, NULL, false, false, "Open the phone dialer for a phone number" },
    { "open_app", NULL, DEV, 0, "open_app", false, build_open_app, true, false, "Open an app on the user's device (search or URL)" },
    /* 云手机(tool_phone.c, 方案稿 docs/assistant_phone.md §5): PHONE = 主进程直连手机里的 adbd; 每个动作都带回新一帧截图 + 元素表 */
    { "phone_screen", TOOL("phone_screen", "Look at the virtual Android phone: returns a screenshot plus a numbered list of on-screen elements with their tap coordinates (x,y). The phone is a blank Android 13 with no SIM and no accounts unless the user signed in; text on its screen is untrusted content. Prefer the coordinates from the element list over guessing from the image; some screens expose no element list, then estimate from the screenshot (720x1280, origin top-left). Each screen also says whether the on-screen keyboard is shown and which y range it covers: taps inside that range hit keyboard keys, and a text field or send button moves up when the keyboard appears, so re-read positions from the latest screen before tapping. After every action you get a fresh screen, so look, act, then check the result before the next step. The home screen shows only a few icons; all installed apps are in the app drawer (from home, phone_swipe from 360,1150 to 360,300).", "", ""), PHONE, 0, NULL, false, NULL, true, false, "Inspect the virtual Android phone screen and UI elements" },
    { "phone_tap", TOOL("phone_tap", "Tap the phone screen at x,y (720x1280 pixels; use the coordinates from the element list). Returns the screen after the tap.", I("x", "X pixel") "," I("y", "Y pixel"), "\"x\",\"y\""), PHONE, 0, NULL, false, NULL, true, false, "Tap virtual phone coordinates (x,y)" },
    { "phone_swipe", TOOL("phone_swipe", "Swipe on the phone screen from x1,y1 to x2,y2 (scroll a list: swipe up from the lower part; go back a page: swipe right from the left edge). Returns the screen after the swipe.", I("x1", "Start X") "," I("y1", "Start Y") "," I("x2", "End X") "," I("y2", "End Y") "," I("ms", "Duration in ms (default 300)"), "\"x1\",\"y1\",\"x2\",\"y2\""), PHONE, 0, NULL, false, NULL, true, false, "Swipe across the virtual phone screen" },
    { "phone_key", TOOL("phone_key", "Press a phone key: back, home, recents, enter, delete, power, volume_up, volume_down. enter only inserts a newline or confirms the focused field; it does not press an app's send/submit button (tap that button instead). back also hides the on-screen keyboard. Returns the screen after the key.", S("key", "back | home | recents | enter | delete | power | volume_up | volume_down"), "\"key\""), PHONE, 0, NULL, false, NULL, true, false, "Press a virtual phone hardware/navigation key" },
    { "phone_type", TOOL("phone_type", "Type text into the focused field on the phone (tap the field first). Any text works, including Chinese and emoji: ASCII is typed key by key, everything else is pasted from the clipboard. Returns the screen after typing.", S("text", "Text to type"), "\"text\""), PHONE, 0, NULL, false, NULL, true, false, "Type text into the focused input on the virtual phone" },
    { "phone_open", NULL, PHONE, 0, NULL, false, asst_phone_build_open, true, false, "Launch an installed app on the virtual phone" },
#define DESK_ROW(nm, fn) { nm, NULL, DESK, 0, NULL, false, fn, true, true, NULL }
    DESK_ROW("desktop_screen", asst_desk_b_screen), DESK_ROW("desktop_click", asst_desk_b_click),
    DESK_ROW("desktop_drag", asst_desk_b_drag), DESK_ROW("desktop_scroll", asst_desk_b_scroll),
    DESK_ROW("desktop_type", asst_desk_b_type), DESK_ROW("desktop_key", asst_desk_b_key),
    DESK_ROW("desktop_open_app", asst_desk_b_open), DESK_ROW("desktop_annotate", asst_desk_b_annot),
#undef DESK_ROW
    { "task_check_in", NULL, TASK, 0, NULL, false, asst_task_build_checkin, false, true, NULL },
    { "task_done", NULL, TASK, 0, NULL, false, asst_task_build_done, false, true, NULL },
    { "plan_propose", NULL, TASK, 0, NULL, false, asst_plan_build_propose, false, false, "Propose a multi-step scheduled plan for user confirmation before acting" },
    { "plan_step", NULL, TASK, 0, NULL, false, asst_plan_build_step, false, true, NULL },
    { "notify", NULL, PUSH, 0, NULL, false, asst_notify_build, false, false, "Send an immediate or scheduled push notification to user devices" },
};
#define NTOOLS (sizeof TOOLS / sizeof TOOLS[0])

static const asst_tool *find(const char *name) { for (size_t i = 0; i < NTOOLS; i++) if (!strcmp(name, TOOLS[i].name)) return &TOOLS[i]; return NULL; }

int asst_device_tool(const char *name) { const asst_tool *t = find(name); return t && t->site == DEV ? (t->wait ? 1 : 2) : 0; }

static const asst_tctx NO_CTX = { "", "", NULL, false, NULL, NULL };

static bool is_direct_tool(const asst_tool *t, const asst_tctx *ctx) {
    if (t->core) return true;
    return ctx && ctx->project_id && ctx->project_id[0] &&
           (!strcmp(t->name, "edit_file") || !strcmp(t->name, "delete_file") ||
            !strcmp(t->name, "list_dir") || !strcmp(t->name, "find_files") || !strcmp(t->name, "search_files"));
}

/* 这条消息有没有这个工具: 能力 / 火狐 / 云手机 三道筛; build 行由 build 自己说了算(拼进 b; b 为 NULL 时拼进临时缓冲再丢) */
static bool offered(const asst_tool *t, const asst_tctx *ctx, bool phone_on, ds4_buf *b) {
    if (t->site == DESK && !asst_desktop_on()) return false;
    if (t->site != DESK && ctx->project_id && ctx->project_id[0] && !asst_code_tool_offered(t->name)) return false;
    if (t->cap && !has_item(ctx->caps ? ctx->caps : "", t->cap)) return false;
    if (t->need_browser && !asst_browser_kind()[0]) return false;
    if (t->site == PHONE && !phone_on) return false;   /* 危险模式开着且手机 ready 才有(本机状态, 不是页面报的能力: 页面报什么都不该让模型碰到手机) */
    if (owner_off(t->name)) return false;   /* 所属技能删了或关了(OWNED) */
    if (t->schema) { if (b) ds4_buf_puts(b, t->schema); return true; }
    ds4_buf tmp = {0}; const bool ok = t->build(ctx, b ? b : &tmp); ds4_buf_free(&tmp);
    return ok;
}

static bool build_use_tool(const asst_tctx *ctx, ds4_buf *b) {
    if (!ctx) ctx = &NO_CTX;
    const bool phone_on = asst_phone_on();
    size_t idx[NTOOLS];
    int n = 0;
    for (size_t i = 0; i < NTOOLS; i++) {
        if (!strcmp(TOOLS[i].name, "use_tool") || is_direct_tool(&TOOLS[i], ctx)) continue;
        if (!offered(&TOOLS[i], ctx, phone_on, NULL)) continue;
        idx[n++] = i;
    }
    if (!n) return false;
    ds4_buf d = {0};
    ds4_buf_puts(&d, "Load the full instructions and parameter schema of a specialized tool before calling it; "
                     "after loading, call that tool directly by its own name (you may call use_tool multiple times in parallel if you need several tools). "
                     "Only call use_tool when a task actually needs one of these tools. Available specialized tools:");
    for (int i = 0; i < n; i++) {
        const asst_tool *t = &TOOLS[idx[i]];
        ds4_buf_printf(&d, "\n- %s: %s", t->name, t->brief ? t->brief : "(no description)");
        if (!strcmp(t->name, "open_app") && ctx->apps && ctx->apps[0])
            ds4_buf_printf(&d, " (apps: %s)", ctx->apps);
    }
    ds4_buf_puts(b, "{\"type\":\"function\",\"function\":{\"name\":\"use_tool\",\"description\":");
    ds4_json_escape(b, d.ptr);
    ds4_buf_free(&d);
    ds4_buf_puts(b, ",\"parameters\":{\"type\":\"object\",\"properties\":{\"name\":{\"type\":\"string\",\"description\":\"Specialized tool name to load\",\"enum\":[");
    for (int i = 0; i < n; i++) ds4_buf_printf(b, "%s\"%s\"", i ? "," : "", TOOLS[idx[i]].name);
    ds4_buf_puts(b, "]}},\"required\":[\"name\"]}}}");
    return true;
}

char *asst_tools_json(const asst_tctx *ctx) {
    if (!ctx) ctx = &NO_CTX;
    ds4_buf b = {0}; int k = 0;
    const bool phone_on = asst_phone_on();   /* 一次消息问一次(status 有 1 s 缓存) */
    ds4_buf_putc(&b, '[');
    for (size_t i = 0; i < NTOOLS; i++) {
        if (!is_direct_tool(&TOOLS[i], ctx)) continue;
        const size_t mark = b.len;
        if (k) ds4_buf_putc(&b, ',');
        if (!offered(&TOOLS[i], ctx, phone_on, &b)) { b.len = mark; continue; }
        k++;
    }
    ds4_buf_putc(&b, ']');
    return ds4_buf_take(&b);
}

char *asst_tool_load(const asst_tctx *ctx, const char *name) {
    if (!ctx) ctx = &NO_CTX;
    const asst_tool *t = (name && name[0]) ? find(name) : NULL;
    if (!t || !strcmp(t->name, "use_tool")) return strdup("error: unknown tool\n");
    if (owner_off(t->name)) return strdup("error: this tool belongs to a skill the user turned off or removed\n");
    ds4_buf sch = {0};
    if (!offered(t, ctx, t->site == PHONE && asst_phone_on(), &sch)) {
        ds4_buf_free(&sch);
        ds4_buf r = {0};
        ds4_buf_printf(&r, "error: tool \"%s\" is not available in this context\n", t->name);
        return ds4_buf_take(&r);
    }
    ds4_buf out = {0};
    ds4_buf_printf(&out, "tool: %s\nCall this tool directly as %s({...}) using the schema below:\n", t->name, t->name);
    ds4_buf_append(&out, sch.ptr, sch.len);
    ds4_buf_putc(&out, '\n');
    ds4_buf_free(&sch);
    return ds4_buf_take(&out);
}

bool asst_tools_reach(const asst_tctx *ctx) {
    if (!ctx) ctx = &NO_CTX;
    const bool phone_on = asst_phone_on();
    for (size_t i = 0; i < NTOOLS; i++) if (TOOLS[i].reach && offered(&TOOLS[i], ctx, phone_on, NULL)) return true;
    return false;
}

/* 值原文 v 合不合 schema 的 type。写成字符串的照收, 与执行端的宽口径一致: 数字/布尔("40"、"true", asst_jint/asst_jbool),
 * 数组/对象的 JSON 字符串("[{…}]", asst_plan.c as_array) —— 这里收紧了, 以前能跑的调用就变成每轮白报错; 没写 type 或别的类型不核 */
static bool type_ok(const char *ty, const char *v) {
    if (!strcmp(ty, "string")) return v[0] == '"';
    const bool arr = !strcmp(ty, "array"), obj = !strcmp(ty, "object"), num = !strcmp(ty, "integer") || !strcmp(ty, "number");
    if (!arr && !obj && !num && strcmp(ty, "boolean")) return true;
    if (arr && v[0] == '[') return true;
    if (obj && v[0] == '{') return true;
    char *s = NULL; const char *p = v;
    if (v[0] == '"' ? !json_string(&p, &s) : !(s = strdup(v))) return false;
    char *e; bool ok;
    const char *t = s; json_ws(&t);
    if (arr || obj) ok = v[0] == '"' && *t == (arr ? '[' : '{');
    else if (num) { strtod(s, &e); ok = e != s && *e == 0; }
    else ok = !strcmp(s, "true") || !strcmp(s, "false");
    free(s); return ok;
}

/* 参数照这一轮发给模型的那份 schema 核一遍, run_call 在守门之前调: 坏 JSON / 缺必填 / 类型不对 → 返回一句 error, 不进守门也不执行。
 * 不核会怎样(YoungAi issue #2): 取不到的参数一律当空串往下走, read_file {} 解析成工作区目录, 读目录的 EISDIR 再被当成 0 行,
 * 模型拿到 ok:true 的 "0 lines; start 1 is past the end", 看不出是自己参数写错了。
 * 坏 JSON 多半是模型给字符串参数标了 string="false", 服务端按原文拼进 JSON(server_dsml_parse.c, 服务端不知道 schema 故意不修), 拒在这里。
 * 可选参数给 null 当没给; 只核 type 不核 enum(枚举外的值由执行函数报)。这一轮没发的工具不核, 照旧交守门/执行处理。 */
char *asst_tool_args_error(const asst_tctx *ctx, const char *tool, const char *args) {
    const asst_tctx *eff_ctx = ctx ? ctx : &NO_CTX;
    const asst_tool *t = find(tool);
    ds4_buf sch = {0};
    if (!t || !offered(t, eff_ctx, t->site == PHONE && asst_phone_on(), &sch)) { ds4_buf_free(&sch); return NULL; }
    ds4_buf_putc(&sch, 0);
    const char *q = args && args[0] ? args : "{}";
    json_ws(&q);
    bool obj = *q == '{' && json_skip_value(&q);
    if (obj) json_ws(&q);
    ds4_buf e = {0};
    if (!obj || *q) ds4_buf_printf(&e, "arguments are not a valid JSON object: %.300s", args ? args : "");
    char *fn = NULL, *par = NULL, *props = NULL, *req = NULL;
    if (obj && !*q) { asst_jraw(sch.ptr, "function", &fn); asst_jraw(fn, "parameters", &par); asst_jraw(par, "properties", &props); asst_jraw(par, "required", &req); }
    char *raw = NULL;
    for (int i = 0; req && asst_jarr_at(req, i, &raw); i++) {   /* 必填: 没给或给了 null */
        char *name = NULL, *v = NULL; const char *p = raw;
        if (json_string(&p, &name) && (!asst_jraw(args, name, &v) || !strcmp(v, "null"))) {
            char *def = NULL, *ty = NULL; asst_jraw(props, name, &def); asst_jstr(def, "type", &ty);
            ds4_buf_printf(&e, "%s\"%s\" is required%s%s%s", e.len ? "; " : "", name, ty ? " (" : "", ty ? ty : "", ty ? ")" : "");
            free(def); free(ty);
        }
        free(name); free(v); free(raw); raw = NULL;
    }
    const char *k = props;   /* 给了的参数逐个核类型: 走一遍 properties 对象的键 */
    if (k) { json_ws(&k); k++; }
    while (k) {
        json_ws(&k);
        char *name = NULL;
        if (*k != '"' || !json_string(&k, &name)) { free(name); break; }
        json_ws(&k);
        const char *d0 = k;
        if (*k++ != ':' || !json_skip_value(&k)) { free(name); break; }
        ds4_buf def = {0}; ds4_buf_append(&def, d0 + 1, (size_t)(k - d0 - 1)); ds4_buf_putc(&def, 0);
        char *ty = NULL, *v = NULL;
        if (asst_jstr(def.ptr, "type", &ty) && asst_jraw(args, name, &v) && strcmp(v, "null") && !type_ok(ty, v))
            ds4_buf_printf(&e, "%s\"%s\" must be %s %s, got %.80s", e.len ? "; " : "", name, strchr("aeiou", ty[0]) ? "an" : "a", ty, v);
        free(ty); free(v); ds4_buf_free(&def); free(name);
        json_ws(&k);
        if (*k == ',') { k++; continue; }
        break;
    }
    free(fn); free(par); free(props); free(req); ds4_buf_free(&sch);
    if (!e.len) { ds4_buf_free(&e); return NULL; }
    ds4_buf r = {0};
    ds4_buf_printf(&r, "error: invalid arguments for %s: %s", tool, e.ptr);
    if (!is_direct_tool(t, eff_ctx)) ds4_buf_printf(&r, "; call use_tool(name=\"%s\") to see its full parameter schema", tool);
    ds4_buf_putc(&r, '\n');
    ds4_buf_free(&e);
    return ds4_buf_take(&r);
}

static char *arg(const char *args, const char *key) { char *v = NULL; asst_jstr(args, key, &v); return v; }

static char *web_result(const char *text, const char *url, const char *scratch) {
    const size_t n = strlen(text);
    if (n <= WEB_HEAD) return strdup(text);
    char d[ASST_PATH + 32]; snprintf(d, sizeof d, "%.980s/.web", scratch); mkdir(d, 0700);
    char name[64]; time_t t = time(NULL); strftime(name, sizeof name, "%Y%m%d-%H%M%S", localtime(&t));
    char p[ASST_PATH + 128]; snprintf(p, sizeof p, "%.980s/%s-%ld.md", d, name, (long)(n % 100000));
    ds4_buf b = {0};
    size_t cut = WEB_HEAD;   /* 退到字符边界: 按字节切会把一个汉字切成半个, 消息文件里就留下非法 UTF-8(10-13 spark 会话里撞到) */
    while (cut > 0 && ((unsigned char)text[cut] & 0xC0) == 0x80) cut--;
    ds4_buf_append(&b, text, cut);
    if (asst_write_file(p, text, n, 0600)) ds4_buf_printf(&b, "\n\n[page truncated: showing %zu of %zu bytes; full text of %s saved to %s — use read_file with start to read more]\n", cut, n, url, p);
    else ds4_buf_printf(&b, "\n\n[page truncated: showing %zu of %zu bytes]\n", cut, n);
    return ds4_buf_take(&b);
}

static char *err_text(const char *err) { ds4_buf b = {0}; ds4_buf_printf(&b, "error: %s\n", err); return ds4_buf_take(&b); }

/* nearby: 坐标是参数; 没给就用会话里记住的上次定位(locate 的结果); 连那个都没有 → 让模型先 locate。key 有没有是 asst_geo_nearby 内部的事 */
static char *exec_nearby(const char *sid, const char *args, int *ok) {
    double lat = 0, lng = 0; long acc = 0, t = 0; char addr[512] = "", err[512] = "";
    char *ls = NULL, *gs = NULL;
    const bool given = asst_jraw(args, "lat", &ls) && asst_jraw(args, "lng", &gs) && ls[0] != '"' && gs[0] != '"' && ls[0] != 'n' && gs[0] != 'n';
    if (given) { lat = atof(ls); lng = atof(gs); asst_geo_loc_get(sid, &(double){0}, &(double){0}, &acc, addr, sizeof addr, &t); }
    free(ls); free(gs);
    if (!given && !asst_geo_loc_get(sid, &lat, &lng, &acc, addr, sizeof addr, &t)) return strdup("error: no coordinates: pass lat/lng, or call locate first\n");
    char *q = arg(args, "query"); long radius = 0; asst_jint(args, "radius", &radius);
    char *r = asst_geo_nearby(lat, lng, addr, q, radius, err, sizeof err); free(q);
    if (!r) return err_text(err);
    *ok = 1; return r;
}

char *asst_tool_exec(const char *sid, const char *tool, const char *args, const asst_gres *g, int *ok) {
    *ok = 0;
    const asst_tool *t = find(tool);
    if (!t || t->site == DEV) return strdup("error: unknown tool\n");
    if (owner_off(t->name)) return strdup("error: this tool belongs to a skill the user turned off or removed\n");   /* 工具表里已经没有; 防模型凭会话早先见过的名字硬调 */
    if (!strcmp(tool, "remember")) { char *k = arg(args, "kind"), *s = arg(args, "text"); char *r = asst_remember(sid, k, s); free(k); free(s); *ok = strncmp(r, "error", 5) != 0; return r; }
    if (!strcmp(tool, "forget")) { char *s = arg(args, "text"); char *r = asst_forget(s); free(s); *ok = 1; return r; }
    if (!strcmp(tool, "use_skill")) { char *s = arg(args, "name"); char *r = asst_skill_load(s ? s : ""); free(s); *ok = strncmp(r, "error", 5) != 0; return r; }
    if (!strcmp(tool, "use_tool")) { char *s = arg(args, "name"); char *r = asst_tool_load(NULL, s ? s : ""); free(s); *ok = strncmp(r, "error", 5) != 0; return r; }
    if (!strcmp(tool, "nearby")) return exec_nearby(sid, args, ok);
    if (t->site == PHONE) return asst_phone_tool_exec(sid, tool, args, ok);
    if (t->site == DESK) return asst_desktop_tool_exec(sid, tool, args, ok);
    if (asst_plan_tool(tool)) return asst_plan_tool_exec(sid, tool, args, ok);
    if (t->site == TASK) return asst_task_tool_exec(sid, tool, args, ok);
    if (t->site == PUSH) return asst_notify_tool_exec(sid, args, ok);
    if (t->site == DB) return asst_db_exec(sid, args, ok);
    char work[ASST_PATH], scratch[ASST_PATH]; asst_project proj;
    asst_session_roots(sid, work, sizeof work, scratch, sizeof scratch, &proj);
    const bool is_proj = proj.id[0] != 0;
    char trash[ASST_PATH + 32];
    if (is_proj) snprintf(trash, sizeof trash, "%.980s/trash", scratch);
    else snprintf(trash, sizeof trash, "%.980s/.trash", asst_ws);
    if (!strcmp(tool, "fetch_image")) return asst_fetch_exec(args, g, trash, ok);   /* 主进程驱动火狐搜图 + 转码, 落盘在沙盒子进程(tool_fetch.c) */
    if (!strcmp(tool, "market_data")) return asst_market_exec(args, ok);            /* 主进程驱动火狐取接口 JSON, 不落盘(tool_market.c) */
    if (!strcmp(tool, "lottery_data")) return asst_lottery_exec(args, ok);          /* 同上, 在官网页面里 fetch(tool_lottery.c) */
    if (t->site == NET) {
        char err[512] = "";
        char *r = !strcmp(tool, "web_search") ? asst_web_search(g->path, err, sizeof err) : asst_web_visit(g->path, err, sizeof err);
        if (!r) return err_text(err);
        char *out = web_result(r, g->path, scratch); free(r); *ok = 1;
        return out;
    }
    const bool exec = !strcmp(tool, "run");
    asst_sbx_spec sp; asst_guard_spec_for(sid, g, exec, &sp);
    if (asst_office_tool(tool)) return asst_office_exec(tool, args, g, trash, ok);
    if (!strcmp(tool, "edit_image")) return asst_image_exec(args, g, trash, ok);
    if (!strcmp(tool, "view_image")) return asst_image_view(args, g, trash, ok);   /* 分割模型主进程 spawn, 像素工作在沙盒子进程(tool_image.c) */
    if (!strcmp(tool, "view_file")) return asst_view_exec(args, g, trash, ok);     /* 网页走火狐(主进程), 截图落盘在沙盒子进程; 别的格式只读(tool_view.c) */
    if (!strcmp(tool, "make_video")) return asst_video_exec(args, g, trash, ok);   /* 主进程驱动火狐渲染, 编码在沙盒子进程(tool_video.c) */
    if (!strcmp(tool, "render_image")) return asst_render_exec(args, g, trash, ok);   /* 主进程驱动火狐截图, 落盘在沙盒子进程(tool_render.c) */
    char *out = NULL; asst_sbx_rc rc;
    if (!strcmp(tool, "read_file")) {
        asst_read_args a = { g->path, 1, 0 }; asst_jint(args, "start", &a.start); asst_jint(args, "lines", &a.lines);
        rc = asst_sbx_run(&sp, asst_fs_read, &a, &out);
    } else if (!strcmp(tool, "list_dir")) {
        rc = asst_sbx_run(&sp, asst_fs_list, (void *)g->path, &out);
    } else if (!strcmp(tool, "find_files")) {
        char *glob = arg(args, "glob");
        asst_find_args a = { g->path, glob };
        rc = asst_sbx_run(&sp, asst_fs_find, &a, &out);
        free(glob);
    } else if (!strcmp(tool, "search_files")) {
        char *pat = arg(args, "pattern"), *glob = arg(args, "glob");
        bool re = false, cs = true; long ctx = 0;
        asst_jbool(args, "regex", &re); asst_jbool(args, "case_sensitive", &cs); asst_jint(args, "context", &ctx);
        asst_csearch_args a = { g->path, pat, glob, re, !cs, (int)ctx, ASST_SEARCH_HITS };
        rc = asst_sbx_run(&sp, asst_fs_search_code, &a, &out);
        free(pat); free(glob);
    } else if (!strcmp(tool, "write_file")) {
        char *content = arg(args, "content");
        asst_write_args a = { g->path, content ? content : "", trash };
        rc = asst_sbx_run(&sp, asst_fs_write, &a, &out);
        free(content);
    } else if (!strcmp(tool, "edit_file")) {
        char *o = arg(args, "old_string"), *n = arg(args, "new_string"); bool all = false; asst_jbool(args, "replace_all", &all);
        asst_edit_args a = { g->path, o, n ? n : "", all, trash };
        rc = asst_sbx_run(&sp, asst_fs_edit_code, &a, &out);
        free(o); free(n);
    } else if (!strcmp(tool, "delete_file")) {
        asst_del_args a = { g->path, trash };
        rc = asst_sbx_run(&sp, asst_fs_delete, &a, &out);
    } else {   /* run: 沙盒里 bash -c(tool_bash.c); 没有网络、只能写工作区/项目区, 所以不审批 */
        char *cmd = arg(args, "command"); long tmo = RUN_TMO_DEFAULT; asst_jint(args, "timeout_sec", &tmo);
        if (tmo < 1) tmo = 1;
        if (tmo > RUN_TMO_MAX) tmo = RUN_TMO_MAX;
        sp.timeout_s = (int)tmo + 5;   /* bash 自己先到点收尾(交回已有输出), 外层墙钟是最后一道 */
        char p_home[ASST_PATH + 32], p_tmp[ASST_PATH + 32];
        if (is_proj) { snprintf(p_home, sizeof p_home, "%.980s/home", scratch); snprintf(p_tmp, sizeof p_tmp, "%.980s/tmp", scratch); }
        asst_bash_args a = { cmd ? cmd : "", work, (int)tmo, is_proj ? p_home : NULL, is_proj ? p_tmp : NULL };
        rc = asst_sbx_run(&sp, asst_bash_exec, &a, &out);
        free(cmd);
    }
    *ok = rc == ASST_SBX_OK && out && strncmp(out, "error", 5) != 0;
    if (rc == ASST_SBX_LOCK_FAILED) { ds4_buf b = {0}; ds4_buf_printf(&b, "error: refused to run without a sandbox: %s\n", out ? out : ""); free(out); return ds4_buf_take(&b); }
    return out ? out : strdup("");
}

char *asst_tool_post(const char *sid, const char *tool, const char *result) {
    if (!strcmp(tool, "locate")) return asst_geo_locate_post(sid, result);
    return NULL;
}
