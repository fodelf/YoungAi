# 桌面实况操控（Skydive 模式）：原理分析与工作台接入方案

2026-12-21。参考 OpenAI ChatGPT macOS **Skydive**（以及社区开源实现 OpenSkydive / MiniSkydive / Spacedive），
将实时看屏、原生桌面操控、屏幕透明标注浮层、语音交互与随时接管安全护栏接入 YoungAi 工作台（`young` / `young-studio` / `client/web/studio.html`）。

> 遵守 `docs/assistant_arch.md` 四条铁律与 `CLAUDE.md` 硬规矩：纯 C99（macOS 系统框架接口用 Objective-C ARC `.m`）、单文件 ≤ 500 行、零环境变量、零场景定制提示词，**直接复用工作台现有输入框（文本 / 附件 / Moonshine 语音输入 / 停止）与本地语音/视觉模型**。

---

## 1. Skydive 功能与实现原理分析

### 1.1 核心功能全景

OpenAI 于 2026 年 12 月在 ChatGPT macOS 客户端推出 **Skydive**，核心定位是“语音 + 实时看屏 + 原生操控”的桌面 Computer-Use Agent，与传统“截一张图 → 等十几秒 → 盲点一下”的慢循环有四个本质区别：

| 维度 | 传统截屏 Agent | Skydive 范式 |
|---|---|---|
| **感知方式** | 纯像素静态截屏，模型凭像素猜坐标（小按钮误差常 >10%） | **混合感知**：实时画面流（`ScreenCaptureKit`）+ 原生辅助功能控件树（`AXUIElement` 精确边界与标签）+ 前台窗口/光标状态 |
| **交互入口** | 独立表单/命令行，操作繁琐 | **语音/文本无缝混用**：直接说话或打字，随时打断、改口、补充指令，并支持语音播报反馈 |
| **屏幕反馈与教学** | 后台悄悄动鼠标，用户不知道点哪 | **透明覆盖浮层（Overlay HUD）**：操作时绘制点击波纹/拖拽轨迹；教学模式（“暗色模式在哪开？”）直接在目标控件上画高亮框、箭头、文字气泡而不代点 |
| **控制权与安全** | 失控难停、高危动作缺拦截 | **随时接管 + 分级守门**：双击 `Esc` / 手动大幅移开鼠标 / 点 HUD 停止键秒停；密码框拒输；删除/付款/发送类高危动作暂停并弹审批卡 |

### 1.2 macOS 底层技术原理拆解

Skydive 以及开源实现（OpenSkydive / MiniSkydive / Spacedive）在 macOS 上的核心技术栈由四层组成：

1. **视觉与语义感知层（Perception）**
   - **画面抓取**：macOS 14+ 使用 Apple 原生 **`ScreenCaptureKit`**（`SCShareableContent` + `SCScreenshotManager.captureImageWithFilter:configuration:`），直接按屏幕**逻辑点分辨率**抓图并包含系统光标，排除自身 HUD 浮层窗口；避免 Retina 2× 物理像素导致的坐标换算偏差，使截图 `(x, y)` 与系统坐标 `1:1` 对齐。
   - **控件树读取**：通过 **`ApplicationServices` (`AXUIElement`)** 从 `AXUIElementCreateSystemWide()` 抓取前台应用、焦点窗口、菜单栏与交互控件（`AXButton`、`AXTextField`、`AXTextArea`、`AXLink`、`AXTab`、`AXCheckBox`、`AXPopUpButton`、`AXMenuItem`、`AXStaticText` 等），提取角色、标题/值/描述、逻辑中心坐标 `(x, y)`、尺寸 `(w, h)` 及可点/可编辑/密码框状态。
   - **混合优势**：控件树给精准像素坐标，截图兜底 Canvas / WebView / 图标 / 未暴露 AX 树的应用（与仓内云手机 `tool_phone.c` 实战结论完全一致）。

2. **原生输入注入层（Execution）**
   - **`CGEvent` 注入**：`CGEventCreateMouseEvent`（移动/单击/双击/三击/右键/拖拽）、`CGEventCreateScrollWheelEvent`（滚轮）、`CGEventCreateKeyboardEvent`（快捷键与组合修饰键 `Cmd/Shift/Option/Ctrl`），经 `CGEventPost(kCGHIDEventTap, ...)` 注入系统事件队列。
   - **中文与 Unicode 安全输入**：短纯 ASCII 可直接走 `CGEventKeyboardSetUnicodeString`；中文、多行文本与 Emoji 采用“备份剪贴板 → 写入目标文本 → 发送 `Cmd+V` → 延时还原原剪贴板”方案，彻底绕开中文输入法（IME）选词态乱码问题。
   - **应用拉起与切前台**：通过 `NSWorkspace` / `open -a` 激活目标 App，每次动作后短暂停稳（~350–500 ms）并自动带回新一帧截图与最新控件树。

3. **透明屏幕浮层层（Overlay HUD & Teaching Annotations）**
   - 独立无 Dock 图标的 `NSApplicationActivationPolicyAccessory` 辅助进程（`young-skydive-hud`），永不抢占当前应用焦点：
     - **全屏鼠标穿透画布**（`NSPanel`，`ignoresMouseEvents = YES`，`NSScreenSaverWindowLevel`，`CanJoinAllSpaces | FullScreenAuxiliary`，`sharingType = NSWindowSharingNone`）：绘制点击脉冲光圈、拖拽箭头轨迹、教学高亮框/圆圈/箭头/文字标注。**关键细节**：`NSWindowSharingNone` 使浮层对人眼可见，但对 `ScreenCaptureKit` 抓屏不可见，不会污染模型看到的画面。
     - **顶部胶囊状态条**（`NSWindowStyleMaskNonactivatingPanel`，`sharingType = NSWindowSharingNone`）：空闲时完全隐藏，仅在 Agent 实际执行桌面操控期间出现在屏幕顶部居中展示当前动作与一键「停止」按钮；点击停止、双击 `Esc`、手动移鼠或本轮结束时立刻隐藏并清屏。

4. **人类主权与安全护栏层（Interruption & Guardrails）**
   - **全局急停（Kill-Switch）**：`NSEvent addGlobalMonitorForEventsMatchingMask` 监听两类硬件接管信号：
     1. **双击 `Esc`**（500 ms 内连按两次）；
     2. **手动接管鼠标**（Agent 活跃运行期间、非程序移动宽限窗外，物理鼠标移动超过 90 pt）；
     3. **HUD 停止键** / **工作台红停止键**。
     任意信号立即通知主进程终止当前运行并清空动作状态。
   - **确定性守门（复用 `sbx_guard.c` 体系）**：
     - 显式总开关（`~/.young/studio/desktop`，默认关），关闭时工具不进工具表、执行层二次核验。
     - 密码框（`AXSecureTextField`）与口令类文本（`asst_secret_like`）直接拒绝输入（`ASST_DENY`）。
     - 高危落点（命中心付款/支付/转账/下单/永久删除/清空废纸篓/发送资金等词）、敏感安全应用（钥匙串/1Password/密码）、破坏性快捷键（`Cmd+Q`、`Cmd+Delete`、`Cmd+Shift+Delete`）触发一次性红卡审批（`ASST_ASK` + `once_only` + 带红圈落点的现场截图）。
     - 污点传播：屏幕内容属不可信外部输入，`cls="desktop"` 自动标记 `taint_web`。

---

## 2. 接入 YoungAi 工作台的架构设计

### 2.1 复用现有能力（零重复造轮子）

| 能力 | 现有模块 | Skydive 接入方式 |
|---|---|---|
| **输入框（文字 + 附件 + 停止）** | `client/web/studio.html` `.composer` | 直接在 `.composer .tools` 左侧增加一枚 `Skydive` 胶囊开关，**不新建第二套输入框**；在 `young` macOS 客户端内支持全局快捷键（默认 `Option + Space`，Carbon `RegisterEventHotKey`，无需辅助功能权限即可全局唤起/收起）一键将原输入框折叠为置顶悬浮条并交还焦点 |
| **语音输入（ASR + 免提 VAD）** | `engine/multimodal/asr/` + `/v1/audio/transcriptions` + `studio.html` AudioWorklet | 保留原有微信式按住说话链路；新增 Skydive **免提连续对话（VAD）**（快捷键 `⌘D` 或热键唤起自动开启）：350 ms 预缓冲防吞首字、自适应底噪、停顿 850 ms 自动送 Moonshine 识别发送、TTS 播报时说话立刻打断、支持语音口令急停（“停/别动/stop”）；关闭/收起/急停/静默 5 分钟立刻停掉 `MediaStreamTrack` 释放麦克风，避免蓝牙耳机切 HFP 或顶部橙点常驻 |
| **语音播报（TTS）** | `client/assistant/tools/tool_tts.c`（macOS `say` / Linux Piper VITS GGUF） | 新增 `POST /api/desktop/tts` 返回 22050 Hz WAV；Skydive 模式下勾选“语音播报”即可朗读模型回复，按下说话或停止键立刻打断 |
| **视觉理解** | `asst_image.c` + `young-server` 视觉塔 + `model_llm.c` 无视觉自动降级 | 首帧自动抓屏与每次工具返回截图统一落 `workspace/.desktop/screen-*.png`，走现有 `image_url` 分块；若当前模型无视觉塔，`model_llm.c` 自动剥离图片并保留完整 AX 控件树文本 |
| **Agent 循环、审批卡、审计** | `asst_run.c` + `asst_tools.c` + `sbx_guard.c` | `desktop_*` 作为 `DESK` 类工具注册进 `TOOLS[]`，复用现有工具卡、红卡落点审批与 `audit.jsonl` |

### 2.2 工具表（`TOOLS[]`，仅在 Skydive 总开关开启时下发）

| 工具 | 作用 | 返回 |
|---|---|---|
| `desktop_screen` | 抓取当前桌面截图 + 前台应用/窗口 + 编号 AX 控件树 + 光标位置 | 截图（`image_url`）+ 元素表 |
| `desktop_click` | 在逻辑坐标 `(x, y)` 单击/双击/右键/带修饰键点击，同步触发 HUD 波纹 | 动作后最新一帧 |
| `desktop_drag` | 从 `(x1, y1)` 平滑拖拽到 `(x2, y2)`，同步绘制 HUD 轨迹 | 动作后最新一帧 |
| `desktop_scroll` | 在 `(x, y)` 滚动滚轮 `(dx, dy)` | 动作后最新一帧 |
| `desktop_type` | 向当前焦点控件输入文本（支持中英文/Emoji；密码框拒绝） | 动作后最新一帧 |
| `desktop_key` | 发送按键或快捷键（如 `cmd+l`、`return`、`escape`、`tab`） | 动作后最新一帧 |
| `desktop_open_app` | 启动或切换指定桌面应用到前台 | 动作后最新一帧 |
| `desktop_annotate` | 在透明浮层绘制/清除高亮框、圆圈、箭头、文字教学提示（不点击） | 绘制结果说明 |

**首轮零额外往返（Turn-0 Context）**：用户开启 Skydive 且勾选“自动看屏”时，`POST /api/assistant/send` 携带 `skydive: true, skydive_snap: true`，`asst_run.c` 在发给模型前自动拼入桌面事实行 `[桌面: macOS 1512x982 · 前台: Safari "…" · Skydive 已开]` 并附带当前桌面截图与首屏控件摘要，模型第一轮即可直接看屏决策或标注。

### 2.3 代码落点（全部新文件 ≤ 500 行）

- `client/assistant/asst_desktop.h`：桌面能力、守门、HUD 与 TTS 接口声明
- `client/assistant/tools/tool_desktop.c`：配置持久化、工具分发、AX 文本/JSON 格式化、首帧感知与 TTS WAV 封装
- `client/assistant/tools/tool_desktop_mac.m`：macOS 原生实现（`ScreenCaptureKit`、`AXUIElement`、`CGEvent`、`NSWorkspace`、权限探针）
- `client/assistant/tools/tool_desktop_stub.c`：Linux / Windows 跨平台桩与诚实能力探测
- `client/assistant/tools/tool_desktop_hud.c`：`young-skydive-hud` 子进程管道管理与急停事件回调
- `client/desktop/skydive_hud_mac.m`：`build/bin/young-skydive-hud` 透明屏幕浮层、波纹/标注绘制与全局双击 Esc / 鼠标准接管监听
- `client/desktop/client_skydive_mac.m`：`young` macOS 客户端悬浮迷你输入框模式切换（`skydive_float`）
- `client/sandbox/sbx_desktop_guard.c`：桌面安全守门（密码框拦截、高危词/敏感应用/破坏性快捷键审批）
- `client/studio/studio_desktop.c`：`/api/desktop/*` REST 接口（`status/enable/disable/request_perms/screen/ui/annotate/stop/tts`）
- `client/web/studio.html`：对齐 Codex/Skydive 极简交互——复用原 `.composer`，仅保留 `Skydive` 开关、`免提`（`⌘D`）与原生端 `悬浮`（`⌥ Space`）三枚轻量入口；缺权限时自动显示单行授权条并在切回窗口时实时刷新权限状态
- `tests/client/asst/t_asst_desktop.c`：离线单测（开关、工具表、元素解析/命中、守门拦截/审批、REST 接口、事实行）
