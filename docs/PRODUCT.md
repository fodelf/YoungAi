# YoungAi — Studio Workbench, Personal Assistant & On-Device Post-Training

**English** · [中文](PRODUCT.zh-CN.md) · [Back to README](../README.md) · [Technical Details](TECHNICAL.md) · [Assistant Guide](ASSISTANT_GUIDE.md) · [Website User Guide](https://fodelf.github.io/YoungAi/guide.html)

This document consolidates the product, workbench, autonomous personal assistant, mobile PWA, virtual phone, and on-device post-training features originally shown in the main README so the root `README.md` stays focused on the core quantized model stack and quick start.

---

## 1. YoungAi Studio Workbench

Build and launch the full Studio workbench (`ds4-train` / `young`) on Linux (`CUDA` / `CPU`) or macOS (`Metal`):

```sh
git clone https://github.com/fodelf/YoungAi.git ~/ds4-main && cd ~/ds4-main
make cuda-generic && ./ds4-train --host 0.0.0.0 --port 8000   # macOS: make; CPU-only: make cpu
```

Open `http://<host>:8000/` → **Models** → **Assistant** (mobile HTTPS / PWA setup: [`docs/pwa.md`](pwa.md)), or launch the native desktop WebView client (`make young && ./young`, or download prebuilt releases from [GitHub Releases](https://github.com/fodelf/YoungAi/releases)).

---

## 2. Personal AI Assistant

![YoungAi Studio autonomous assistant workflow](img/studio-agent-en.png)

- **All-in-One Execution**: Autonomous web research, native Word/PDF/PPT/Excel and narrated MP4 video generation, persistent memory, and scheduled push alerts.
- **Mobile & Local Voice**: Installable mobile web app (PWA) with native map/share handoff and on-device GPU speech input (`51 ms` via `moonshine-tiny-zh`).
- **OS-Level Sandbox**: Every tool invocation runs in a fresh isolated child process (Landlock + seccomp on Linux, Seatbelt on macOS) with automatic credential blocking, approval prompts outside the workspace, untrusted web taint tracking, and full `audit.jsonl` logs.
- **Experimental Danger Mode (Virtual Android Phone)**: Optional isolated Android 13 container on Linux hosts with kernel `binder` support (`6` `phone_*` UI tools + live H.264 stream in the **Phone** tab, with mandatory one-time confirmation before payment/secure windows).

For the complete workflow breakdown, tool reference table, GPU ASR setup, and Cloud Phone safety disclaimer, see [`docs/ASSISTANT_GUIDE.md`](ASSISTANT_GUIDE.md) and the [Website User Guide](https://fodelf.github.io/YoungAi/guide.html).

---

## 3. On-Device Post-Training

Fine-tune lightweight hot-swappable adapters on local private JSONL data directly via the Studio workbench or CLI (`./ds4 --ptrain`) without uploading data or altering the quantized base ([guide](TECHNICAL.md#43-the-post-training-file)):

```json
{"messages":[{"role":"user","content":"What was the entry price?"},{"role":"assistant","content":"30.39"}],"context":"…the source document…"}
{"text":"Raw text, trained as-is (continued pretraining)."}
```

When over-refusal calibration packages (`posttrain_cal/`) matching the active sidecar's `base.fnv` are present, Studio exposes the **Over-refusal cal** toggle in the chat bar alongside an explicit compliance confirmation dialog ([`docs/OVER_REFUSAL_CAL.md`](OVER_REFUSAL_CAL.md)).

---

## 4. Third-Party Voice License Notice

Optional voice input in the workbench is **Powered by Moonshine AI** under the **Moonshine AI Community License** (free for research and non-commercial use; commercial deployments require registration at `moonshine.ai/community-license`, terminate automatically above US\$1M annual revenue, and weights are not bundled in this repository).
