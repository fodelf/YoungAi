<div align="center">

<img src="client/web/icon-192.png" width="84" height="84" alt="YoungAi Logo" />

<h1>YoungAi</h1>

<p><strong>Run flagship LLMs locally on the computer you already own.</strong></p>

<p>No cloud bills. No server racks. Whether it's a 16 GB MacBook or a home RTX PC, open YoungAi and run DeepSeek and Qwen4 completely offline.</p>

<p>
  <a href="https://github.com/fodelf/YoungAi/releases"><img src="https://img.shields.io/github/v/release/fodelf/YoungAi?style=flat-square&color=3b7cf6" alt="Release" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-green?style=flat-square" alt="License" /></a>
  <img src="https://img.shields.io/badge/platform-macOS%20%7C%20Windows%20%7C%20Linux-lightgrey?style=flat-square" alt="Platform" />
  <img src="https://img.shields.io/badge/backend-CUDA%20%7C%20Metal%20%7C%20CPU-orange?style=flat-square" alt="Backend" />
  <a href="https://discord.com/channels/1583324651172659283/1583324652313514146"><img src="https://img.shields.io/badge/Discord-Community-5865F2?style=flat-square&logo=discord&logoColor=white" alt="Discord" /></a>
</p>

<p>
  <b>English</b> ·
  <a href="README.zh-CN.md">中文</a> ·
  <a href="https://github.com/fodelf/YoungAi/releases">Download App</a> ·
  <a href="https://discord.com/channels/1583324651172659283/1583324652313514146">Discord</a> ·
  <a href="docs/PRODUCT.md">Workbench Guide</a>
</p>

</div>

---

## Built for Everyday Hardware

Big models shouldn't require a data center. YoungAi brings frontier intelligence straight to consumer machines:

| Your Machine | What Runs Smoothly | Real-World Experience |
|---|---|---|
| **16 GB MacBook (`M1` – `M4`)** | **Qwen4-35B-A3B** (1-bit) | Runs offline with zero swap — **`34.3 tok/s`** on M4 (16 GB) and **`18.4 tok/s`** on M1 Pro (16 GB). |
| **Home RTX PC (`RTX 4090 / 5090` + RAM + NVMe SSD)** | **Qwen4-35B-A3B** & **DeepSeek-V4.1-Flash-1214** | Flies through Qwen4 and brings the `510 GB` DeepSeek-V4.1 (`1M` context) home by automatically coordinating VRAM, system RAM, and SSD behind the scenes. |
| **128 GB Desktop (`Mac Studio` / `DGX Spark`)** | **Both Models Fully Resident** | Keeps the entire model in memory for peak local speed — **`46.6 tok/s`** on DeepSeek-V4.1 and **`110.7 tok/s`** on Qwen4-35B. |

---

## Why YoungAi

- **Fits & Flies on Consumer Gear**: 1-bit compression shrinks flagship weights `2.26×–4.87×`, while automatic GPU + RAM + SSD scheduling lets you run models far larger than your VRAM.
- **Open & Chat — Zero Environment Setup**: Native desktop app and pure C engine with no Python, Conda, or framework dependencies. Download models in one click with built-in resume and local OpenAI/Anthropic APIs.
- **A Complete Local AI Workbench**: Chat, Coding Agent (live Git diff & safe file edits), Memory, Skills, Database Connectors, Scheduled Tasks, and local Fine-Tuning — everything stays privately on your machine.
- **Helpful by Default, Safe Where It Counts**: Built-in calibration cuts frustrating false refusals on everyday coding and technical questions (`96.88%` / `93.75%` helpfulness) while keeping `100% (24/24)` hard safety boundaries intact (disable anytime with `--no-cal`).

---

## Supported Models

| Model | Size (Orig → Local) | Key Benchmarks | Measured Speed | Hardware Recommendation | Downloads & Technical Docs |
|---|---|---|---|---|---|
| **DeepSeek-V4.1-Flash-1214** | `510.3 GB → 225.7 GB`<br>(`2.26×` smaller, incl. vision & lookup table) | Code Agreement: **`84.84%`** (`84.45%` w/ cal)<br>English (WT2): **`82.23%`** · `PPL 2.43`<br>Benign Helpful: **`96.88%`** (`31/32`)<br>Safety Red-Lines: **`100%`** (`24/24`)<br>`1M` context · Native Vision · `<think>` | **DGX Spark**: `46.6 / 1,184 tok/s`<br>**A100-80GB**: `42.0 / 1,760 tok/s`<br>**NVIDIA L4**: `4.0 / 48.9 tok/s`<br>**Tesla T4**: `2.8 / 13.0 tok/s` | **Discrete GPU + RAM + SSD**: `RTX 5090 / A100 / L4` (`24–80 GB` VRAM + `64 GB` RAM + NVMe SSD)<br>**Unified Memory**: `128 GB` (DGX Spark / Mac, full resident) | [Hugging Face](https://huggingface.co/wenzhouwu/DeepSeek-V4.1-Flash-1214-1bit-VQ-Uncensored-GGUF)<br>[ModelScope](https://modelscope.cn/models/wuwuwenzhou/DeepSeek-V4.1-Flash-1214-1bit-VQ-GGUF)<br>[Technical Details](docs/DEEPSEEK_V41_1214_TECHNICAL.md) |
| **Qwen4-35B-A3B-1bit** | `103.4 GiB → 21.24 GiB`<br>(`+ 0.83 GiB` dynamic vision · `4.87×` smaller) | Thinking (`<think>`): **`95.15%`** GSM8K · **`89.40%`** MATH-500 · **`88.88%`** CRUXEval-O<br>BF16 Agreement: **`82.88%`** (`96.09%` Code)<br>Benign Helpful: **`93.75%`** (`30/32`) · Safety **`100%`** (`24/24`) | **DGX Spark**: `110.7 / 2,490.3 tok/s`<br>**NVIDIA L4**: `92.84 / 2,761.5 tok/s`<br>**Apple M4 (16 GB)**: `34.35 / 141.5 tok/s` (`0 swaps`)<br>**Apple M1 Pro (16 GB)**: `18.4 / 116.9 tok/s` | **Apple Silicon Mac**: `16 GB+` Unified Memory<br>**Discrete GPU + RAM**: `RTX 4090 / 5090 / L4` (`12–24 GB` VRAM + `16–32 GB` RAM)<br>**High-RAM**: `32 GB+` (Spark / Mac) for higher speed | [Hugging Face](https://huggingface.co/wenzhouwu/Qwen4-35B-A3B-1bit-VQ-Uncensored-GGUF)<br>[ModelScope](https://modelscope.cn/models/wuwuwenzhou/Qwen4-35B-A3B-1bit-VQ-GGUF)<br>[Technical Details](docs/QWEN4_TECHNICAL.md) |

<table>
  <tr>
    <td align="center" valign="top" width="50%">
      <img src="docs/img/studio-workbench-en.png" width="100%" alt="YoungAi Desktop Workbench" />
      <br />
      <sub><em><b>YoungAi Desktop Workbench</b> — Local Assistant &amp; Coding Agent with live Git diff, sandboxed tools, Memory, Skills, and on-device Fine-Tuning.</em></sub>
    </td>
    <td align="center" valign="top" width="50%">
      <img src="docs/img/pelican-local-1214.png" width="100%" alt="Local Pelican SVG Animation Showcase" />
      <br />
      <sub><em><b>100% Offline Pelican Showcase</b> — Complete 2D SVG animation generated locally with DeepSeek-V4.1-Flash-1214 (46.6 tok/s on DGX Spark, zero runtime errors).</em></sub>
    </td>
  </tr>
</table>

---

## Get Started in 2 Minutes

### Option 1: Desktop App (Recommended)

Grab the installer for your system from [**GitHub Releases**](https://github.com/fodelf/YoungAi/releases) (macOS Apple Silicon / Intel `.dmg`, Windows `.exe`, Linux `.deb`). Launch **YoungAi** to download models with one click, switch effortlessly, chat, code, and fine-tune — all in one clean interface.

### Option 2: One-Click CLI & OpenAI/Anthropic API

**Qwen4-35B-A3B-1bit** (`16 GB+` Mac / `12–24 GB+` GPU / DGX Spark):

```sh
curl -fsSL https://huggingface.co/wenzhouwu/Qwen4-35B-A3B-1bit-VQ-Uncensored-GGUF/resolve/main/install.sh -o qwen4_install.sh
bash qwen4_install.sh          # download, verify & start OpenAI/Anthropic API (:8000)
bash qwen4_install.sh chat     # interactive CLI chat
```

**DeepSeek-V4.1-Flash-1214** (`RTX 5090 / A100 / L4 + RAM + NVMe SSD` or `128 GB` Unified Memory):

```sh
curl -fsSL https://huggingface.co/wenzhouwu/DeepSeek-V4.1-Flash-1214-1bit-VQ-Uncensored-GGUF/resolve/main/install.sh -o install.sh
bash install.sh                # download, verify & start OpenAI/Anthropic API (:8000)
bash install.sh chat           # interactive CLI chat
```

> **Useful options**: `--endpoint https://hf-mirror.com` (also auto-selected when `huggingface.co` is unreachable), `--engram-dir DIR` (reuse existing local lookup tables), `--no-cal` (disable over-refusal calibration), and `--no-xet` (plain HTTPS/LFS). For `x86_64` NVIDIA GPUs or CPU-only hosts, run `download` first and build locally (`make cuda-generic` or `make cpu`).

---

## Technical Deep Dives

Curious about how it fits and runs this fast? Full architecture notes, byte-level breakdowns, ablation tables, and calibration reports live under `docs/`:

- [DeepSeek-V4.1-1214 Technical Details](docs/DEEPSEEK_V41_1214_TECHNICAL.md) · [Qwen4 Technical Details](docs/QWEN4_TECHNICAL.md)
- [Over-Refusal Calibration Report](docs/OVER_REFUSAL_CAL.md) · [Engine & Tiering Architecture](docs/TECHNICAL.md) · [Workbench & Assistant](docs/PRODUCT.md)

---

## Community & Support

If YoungAi helps you run flagship models on your own desk, give it a **Star ⭐** on [GitHub](https://github.com/fodelf/YoungAi), come hang out on [Discord](https://discord.com/channels/1583324651172659283/1583324652313514146), and drop a **Like ❤️** on [Hugging Face](https://huggingface.co/wenzhouwu) or [ModelScope](https://modelscope.cn/models/wuwuwenzhou/DeepSeek-V4.1-Flash-1214-1bit-VQ-GGUF).

- **Author**: Wenzhou Wu (`310066827@qq.com`) · Forked from [antirez/ds4](https://github.com/antirez/ds4)
- **License**: MIT ([`LICENSE`](LICENSE), [`LICENSE-DeepSeek`](LICENSE-DeepSeek); Qwen4 upstream base weights under `Apache-2.0`)
