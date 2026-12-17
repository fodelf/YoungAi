# YoungAi — Personal AI Assistant Guide

**English** · [中文](ASSISTANT_GUIDE.zh-CN.md) · Back to [README](../README.en.md) · [User Guide](https://fodelf.github.io/YoungAi/guide.html)

This guide covers the YoungAi personal AI assistant's workflows, complete tool reference, on-device voice recognition, kernel-level sandbox security, mobile PWA access, and experimental virtual Android phone mode.

---

## 1. Typical Workflows

A request enters the Studio workbench, the assistant executes the necessary steps inside an isolated sandbox, and delivers actionable outputs back to the desktop browser or mobile device. For example, an autonomous multi-step web research task (such as locating the lowest-priced DGX Spark online) executes end-to-end on the local host (12 rounds, 43 tool calls, 16 minutes in a recorded run).

| Request Pattern | Execution Flow | Delivered Output |
|---|---|---|
| Local dining / POI recommendations (mobile) | Locates device → searches nearby venues → selects top candidates with rationale | Per-venue *Navigate* and *Open in Meituan / Ele.me* action buttons |
| Format conversion (`Word` → `PDF`) | Converts attached document inside the sandboxed workspace | Downloadable file card with native sharing (WeChat / DingTalk) |
| Topic research and report authoring | Searches web sources, reads full pages, compiles structured `.docx` | Formatted report file plus OS share sheet integration |
| Tabular aggregation (`CSV` → `Excel`) | Parses input CSV and writes `.xlsx` with evaluated formulas | Spreadsheet whose computed values render directly on mobile viewers |
| Product video generation (30s with narration) | Generates HTML/SVG animation, renders frame-by-frame, encodes H.264/AAC | Narrated `.mp4` playable on standard mobile players |
| Price / condition monitoring | Schedules an autonomous task whose check interval is governed by the model | Web Push notification delivered to paired devices when triggered |
| Persistent personal preferences | Stores explicit user-stated facts in local plain-text memory | Subsequent planning (e.g., travel itineraries) uses stored context automatically |

---

## 2. Complete Tool Reference

The assistant exposes the following tools directly to the model without hard-coded, scenario-specific prompt templates:

| Category | Tools | Behavior & Scope |
|---|---|---|
| Memory | `remember`, `forget` | Stores only facts explicitly stated by the user as editable plain-text files under `~/.ds4/assistant/memory/`. |
| Filesystem | `read_file`, `list_dir`, `search_files`, `write_file`, `edit_file` | Scoped to the workspace directory by default; operations targeting paths outside the workspace prompt an explicit approval card. |
| Command Execution | `run` | Runs inside a kernel sandbox (no network access, writes restricted to workspace); leverages installed local binaries (`soffice`, `pandoc`, `python3`, etc.). |
| Web Browsing | `web_search`, `visit_page` | Headless Firefox integration for web search and full-page text extraction. |
| Office Documents | `write_document`, `write_xlsx` | Built-in zero-dependency Markdown → `docx` / `pdf` / `pptx` and JSON → formula-evaluated `xlsx` generators (no Microsoft Office installation required). |
| Video Production | `make_video` | Converts model-authored HTML animations into standard `.mp4` video using an in-house H.264/AAC encoder, with optional speech narration. |
| Location & Places | `locate`, `nearby` | Uses device geolocation and AMap nearby POI search (uses AMap API when configured; falls back to street-scoped web search without a key). |
| Mobile Handoff | `share`, `copy_text`, `navigate`, `call`, `open_url`, `open_app`, `read_clipboard`, `pick_file` | Dispatched on the active client device; supports deep links to Douyin, WeChat, DingTalk, Alipay, Meituan, and Ele.me. |
| Autonomous Follow-Up | `task_check_in`, `task_done`, `notify` | Allows background tasks to schedule their own next check-in and deliver reminders or completion alerts via Web Push. |
| Skills | `use_skill` | Loads domain procedures from directories containing a `SKILL.md` file (Agent Skills specification; embedded executable scripts are disallowed). |
| Cloud Phone (Experimental) | Six `phone_*` tools | Available only when **Danger mode** is enabled in *Settings* (Linux hosts with `binder` support). |

---

## 3. On-Device Voice Input (GPU ASR)

The workbench provides a push-to-talk voice input bar modeled after mobile messaging apps: when the input box is empty, tap the microphone icon to open the **Hold to talk** control, hold to record (up to 30 seconds), release to send immediately, or slide upward before releasing to cancel. All speech recognition executes locally on the host GPU—audio never leaves the machine.

### Model & Runtime Characteristics

- **Recognizer**: [`moonshine-tiny-zh`](https://huggingface.co/moonshine-ai/moonshine-tiny-zh) (27M parameters, 108 MB), executed via native C + CUDA/Metal kernels without Python or ONNX runtime dependencies.
- **Latency**: Transcribes a 3.4-second utterance in **51 ms** on DGX Spark.
- **Language & Accuracy Scope**: **Chinese only.** As a compact edge model, the published paper reports a 29–36% character error rate (CER) on challenging crowd-sourced multi-accent test sets; clear close-talk mobile recordings perform substantially better, though below large server-scale ASR models.
- **Validation Status**: CUDA (DGX Spark) and Metal (Mac) kernel outputs match the reference implementation character-for-character and pass Spark production server smoke tests.

### Setup & Requirements

1. Download the model files into `gguf/asr/moonshine-tiny-zh/` and reload the model in the Studio **Models** tab (when the directory is absent, the microphone icon is omitted with no error):

   ```sh
   mkdir -p gguf/asr/moonshine-tiny-zh && cd gguf/asr/moonshine-tiny-zh
   for f in config.json tokenizer.json model.safetensors LICENSE.txt; do
     curl -fLO https://huggingface.co/moonshine-ai/moonshine-tiny-zh/resolve/main/$f
   done
   ```

2. **Secure Browser Context Required**: Browsers expose microphone permissions only over `https://` or `http://localhost`. Accessing the Studio over plain `http://<LAN-IP>` hides the microphone button.
3. **HTTP Transcription Endpoint**: When enabled, the server exposes `POST /v1/audio/transcriptions`. Unlike OpenAI's multipart form upload, the request body accepts a raw **16 kHz mono WAV** payload directly and returns `{"text":"..."}`; unsupported formats or sample rates return HTTP `400` describing the received parameters.
4. **License Notice**: Powered by Moonshine AI. `moonshine-tiny-zh` is **not** MIT-licensed; it is governed by the **Moonshine AI Community License** (free for research and non-commercial use; commercial deployments require registration at `moonshine.ai/community-license`, terminate automatically if you and your affiliates exceed US$1M in annual revenue, and prohibit using outputs to train foundation models). This repository does not bundle Moonshine weights.

---

## 4. Kernel Sandbox & Security Model

Security is enforced by deterministic OS primitives rather than trusting model alignment or secondary judge models:

- **Per-Call Kernel Isolation**: Every tool invocation spawns a fresh child process that locks itself into an OS kernel sandbox (**Landlock + seccomp** on Linux, **Seatbelt** on macOS) before executing. If sandbox initialization fails, execution is aborted. Over 30 sandbox-escape tests pass on both DGX Spark and macOS.
- **Deterministic C Gatekeeper**: Policy enforcement is implemented in a single deterministic C module rather than an LLM judge:
  - File writes and deletions outside the active workspace require interactive approval (*Once* / *This session* / *Always*).
  - Arguments matching passwords, payment card patterns, or one-time verification codes are rejected unconditionally.
  - The assistant's own configuration directory is protected from all tool access, preventing self-escalation of permissions.
- **Untrusted Web Taint Tracking**: After reading external web content (`visit_page`), standing ("Always") approvals for outbound actions are automatically invalidated, downgrading subsequent actions to one-time confirmation.
- **Audit Trail**: Every tool action is logged as a structured entry in `audit.jsonl` and can be inspected or revoked from the **Activity** tab.
- **Scope Boundary**: Execution relies on OS user-level sandboxing rather than full hardware virtualization (VM). The assistant runs under your OS user privileges; if the host OS account is compromised, the assistant boundary is compromised with it.

---

## 5. Mobile Access (PWA)

Open the Studio URL on a mobile browser and select **Add to Home Screen** to install YoungAi as a standalone Progressive Web App. Features requiring secure browser contexts—geolocation, clipboard integration, native sharing, Web Push notifications, microphone voice input, and hardware-accelerated H.264 Cloud Phone streaming—require `https://` access via a reverse-proxy cloud server configured in **Settings** or a private mesh VPN such as **Tailscale**. See [`docs/pwa.md`](pwa.md) for step-by-step setup and troubleshooting.

---

## 6. Experimental Danger Mode (Virtual Android Phone) — Setup & Disclaimer

**Settings** includes an experimental **Danger mode** toggle (**disabled by default**). Enabling it launches an isolated Android 13 instance on the host (Linux only; requires kernel `binder` support and is unavailable on macOS), adds a live **Phone** tab to the Studio (browser-decoded H.264 stream), and grants the model six `phone_*` UI automation tools (screen capture, tap, swipe, key events, text input, and app launching). The underlying `/api/phone/*` REST endpoints are shared across the UI, the model, and user scripts (see [`docs/assistant_phone.md`](assistant_phone.md)).

### Important Operational & Safety Terms

1. **Autonomous Device Control**: Once enabled, routine UI taps and navigation execute without step-by-step confirmation. The virtual phone initializes clean (no SIM, accounts, or preinstalled app stores), **but the model can operate any account you sign into and any APK you install inside it**—including sending messages, placing orders, making payments, or deleting data. You assume full responsibility for enabling this mode.
2. **Mandatory Confirmation Before Final Payment / Secure Windows**: Entering amounts or tapping pre-checkout actions (e.g., *Transfer*, *Buy now*) proceeds automatically, whereas before any tap, swipe, or Enter action on an OS-flagged secure window (password, login, or payment screens) or on final confirmation controls labeled *Pay*, *Place order*, *确认支付*, etc., the workbench raises a red one-time approval card showing a live screenshot with target coordinates and detected amount (or the preceding screen if secure-flag capture is blocked). Secure-window approval applies once to that window and expires on close, and the model cannot type into secure windows (passwords must be entered manually in the **Phone** tab). **Limitation**: If a final payment button has no accessible UI label on a window not marked secure, the gatekeeper cannot recognize it and the tap will proceed unprompted.
3. **Screen Content Is Untrusted Input**: Text rendered inside third-party apps or web views may contain prompt-injection attempts. While the virtual phone runs in isolated Linux namespaces with a strict memory cap and no access to your LAN or host filesystem, isolation does not guarantee immunity against misuse of accounts active inside the device.
4. **No Anti-Bot or Risk-Control Bypass**: When an app presents a slide CAPTCHA, identity check, or risk-control challenge, complete it manually in the **Phone** tab. The assistant is never instructed to bypass security controls and must not be used to violate third-party terms of service or legal rights.
5. **Runtime Architecture & Setup**: The Android system uses the third-party [`redroid`](https://github.com/remote-android/redroid-doc) image (Apache-2.0), booted directly by YoungAi's ~600-line C runtime (`ds4-phone`, without Docker). One-time host kernel preparation requires `sudo` via `scripts/phone_prepare_linux.sh`.
6. **Streaming Context Requirement**: Smooth live H.264 video via WebCodecs requires a secure context (`https://` or `localhost`); over plain `http://<LAN-IP>`, the **Phone** tab automatically falls back to polling screenshots at 1 frame per second.
