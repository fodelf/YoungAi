<div align="center">

<img src="web/icon-192.png" width="84" height="84" alt="YoungAi Logo" />

<h1>YoungAi</h1>

<p><strong>Run frontier 1-bit LLMs locally on Apple Silicon, NVIDIA GPUs, and CPU — zero-dependency C engine + Desktop Workbench</strong></p>

<p>
  <a href="https://github.com/fodelf/YoungAi/releases"><img src="https://img.shields.io/github/v/release/fodelf/YoungAi?style=flat-square&color=3b7cf6" alt="Release" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-green?style=flat-square" alt="License" /></a>
  <img src="https://img.shields.io/badge/backend-CUDA%20%7C%20Metal%20%7C%20CPU-orange?style=flat-square" alt="Backend" />
  <a href="https://discord.com/channels/1583324651172659283/1583324652313514146"><img src="https://img.shields.io/badge/Discord-Community-5865F2?style=flat-square&logo=discord&logoColor=white" alt="Discord" /></a>
</p>

<p>
  <b>English</b> ·
  <a href="README.zh-CN.md">中文</a> ·
  <a href="https://github.com/fodelf/YoungAi/releases">Desktop App</a> ·
  <a href="https://discord.com/channels/1583324651172659283/1583324652313514146">Discord</a> ·
  <a href="docs/PRODUCT.md">Workbench Guide</a>
</p>

</div>

---

## Why YoungAi

- **Frontier Models on Consumer Hardware**: Run **DeepSeek-V4.1-Flash-1214** (2.26× smaller, 1M context) and **Qwen4-35B-A3B** (4.87× smaller, 22 GiB total) locally in pure C with no Python or framework runtime needed at inference time.
- **Automatic Multi-Tier Caching (`VRAM + RAM + SSD`)**: Discrete GPUs (e.g. RTX 5090 / 4090 / A100 / L4) paired with system RAM and fast NVMe SSD work seamlessly out of the box, while 128 GB unified memory machines (DGX Spark / Apple Silicon) keep the full model resident for peak speed.
- **Desktop Workbench & OpenAI/Anthropic APIs**: Cross-platform desktop app (`young`) and local server with Chat, Coding Agent (sandboxed Git diff & anchored edits), Memory, Skills, Database Connectors, Scheduled Tasks, Model Manager, and Fine-Tuning.
- **Uncensored Calibration by Default**: Reduces false refusals on benign technical/coding queries (**96.88%** / **93.75%** helpfulness) while preserving **100% (24/24)** hard safety boundaries — toggleable via `--no-cal`.

---

## Supported Models

| Model | Size (Orig → Local) | Key Benchmarks | Measured Speed | Hardware Recommendation | Downloads & Technical Docs |
|---|---|---|---|---|---|
| **DeepSeek-V4.1-Flash-1214** | `510.3 GB → 225.7 GB`<br>(`2.26×` smaller, incl. vision & lookup table) | Code Agreement: **`84.84%`** (`84.45%` w/ cal)<br>English (WT2): **`82.23%`** · `PPL 2.43`<br>Benign Helpful: **`96.88%`** (`31/32`)<br>Safety Red-Lines: **`100%`** (`24/24`)<br>`1M` context · Native Vision · `<think>` | **DGX Spark**: `46.6 / 1,184 tok/s`<br>**A100-80GB**: `42.0 / 1,760 tok/s`<br>**NVIDIA L4**: `4.0 / 48.9 tok/s`<br>**Tesla T4**: `2.8 / 13.0 tok/s` | **Discrete GPU + RAM + SSD**: `RTX 5090 / A100 / L4` (`24–80 GB` VRAM + `64 GB` RAM + NVMe SSD)<br>**Unified Memory**: `128 GB` (DGX Spark / Mac, full resident) | [Hugging Face](https://huggingface.co/wenzhouwu/DeepSeek-V4.1-Flash-1214-1bit-VQ-Uncensored-GGUF)<br>[ModelScope](https://modelscope.cn/models/wuwuwenzhou/DeepSeek-V4.1-Flash-1214-1bit-VQ-GGUF)<br>[Technical Details](docs/DEEPSEEK_V41_1214_TECHNICAL.md) |
| **Qwen4-35B-A3B-1bit** | `103.4 GiB → 21.24 GiB`<br>(`+ 0.83 GiB` dynamic vision · `4.87×` smaller) | Thinking (`<think>`): **`95.15%`** GSM8K · **`89.40%`** MATH-500 · **`88.88%`** CRUXEval-O<br>BF16 Agreement: **`82.88%`** (`96.09%` Code)<br>Benign Helpful: **`93.75%`** (`30/32`) · Safety **`100%`** (`24/24`) | **DGX Spark**: `110.7 / 2,490.3 tok/s`<br>**NVIDIA L4**: `92.84 / 2,761.5 tok/s`<br>**Apple M4 (16 GiB)**: `34.35 / 141.5 tok/s` (`0 swaps`) | **Apple Silicon Mac**: `16 GB+` Unified Memory<br>**Discrete GPU + RAM**: `RTX 4090 / 5090 / L4` (`12–24 GB` VRAM + `16–32 GB` RAM)<br>**High-RAM**: `32 GB+` (Spark / Mac) for higher speed | [Hugging Face](https://huggingface.co/wenzhouwu/Qwen4-35B-A3B-1bit-VQ-Uncensored-GGUF)<br>[ModelScope](https://modelscope.cn/models/wuwuwenzhou/Qwen4-35B-A3B-1bit-VQ-GGUF)<br>[Technical Details](docs/QWEN4_TECHNICAL.md) |

<div align="center">
  <img src="docs/img/pelican-local-1214.png" width="760" alt="Local Pelican SVG Animation Showcase" />
  <br />
  <sub><em>Pelican riding a bicycle 2D SVG animation generated locally on DGX Spark with DeepSeek-V4.1-Flash-1214 1-bit (46.6 tok/s, zero runtime errors).</em></sub>
</div>

---

## Quick Start

### Option 1: Desktop Workbench App (Recommended)

Download the installer for your OS from [**GitHub Releases**](https://github.com/fodelf/YoungAi/releases) (macOS Apple Silicon / Intel `.dmg`, Linux `.deb`, Windows `.exe`), launch **YoungAi**, and download, switch, chat, or fine-tune models in one UI.

### Option 2: One-Click CLI & OpenAI/Anthropic API Server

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

## Documentation

Deep architectural notes, exact byte breakdowns, ablation tables, and calibration compliance reports live under `docs/`:

- [DeepSeek-V4.1-1214 Technical Details](docs/DEEPSEEK_V41_1214_TECHNICAL.md) · [Qwen4 Technical Details](docs/QWEN4_TECHNICAL.md)
- [Over-Refusal Calibration Report](docs/OVER_REFUSAL_CAL.md) · [Engine & Tiering Architecture](docs/TECHNICAL.md) · [Workbench & Assistant](docs/PRODUCT.md)

---

## Community & Support

If YoungAi helps you run local frontier models, please give a **Star ⭐** on [GitHub](https://github.com/fodelf/YoungAi), join our [Discord](https://discord.com/channels/1583324651172659283/1583324652313514146), and leave a **Like ❤️** on [Hugging Face](https://huggingface.co/wenzhouwu) or [ModelScope](https://modelscope.cn/models/wuwuwenzhou/DeepSeek-V4.1-Flash-1214-1bit-VQ-GGUF).

- **Author**: Wenzhou Wu (`310066827@qq.com`) · Forked from [antirez/ds4](https://github.com/antirez/ds4)
- **License**: MIT ([`LICENSE`](LICENSE), [`LICENSE-DeepSeek`](LICENSE-DeepSeek); Qwen4 upstream base weights under `Apache-2.0`)
