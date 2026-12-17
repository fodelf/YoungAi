---
license: mit
base_model: deepseek-ai/DeepSeek-V4.1-Flash-1214
base_model_relation: quantized
language:
- en
- zh
tags:
- deepseek
- mixture-of-experts
- vector-quantization
- gguf
- vision
- cuda
- dgx-spark
- metal
- apple-silicon
- on-device
- over-refusal-calibration
pipeline_tag: image-text-to-text
---

# YoungAi — DeepSeek-V4.1-Flash-1214-1bit

> **510.3 GB → 113.6 GB model + 110.6 GB lookup table** · **1M context** · **`45.35 tok/s`** on DGX Spark · **Native vision** · Zero-dependency C engine (CUDA / Metal)

**English** · [中文](README.zh-CN.md) · [Technical Details](docs/DEEPSEEK_V41_1214_TECHNICAL.md) · [Studio & Assistant](docs/PRODUCT.md) · [GitHub](https://github.com/fodelf/YoungAi) · [Hugging Face](https://huggingface.co/wenzhouwu/DeepSeek-V4.1-Flash-1214-1bit-VQ-Uncensored-GGUF)

## Size & Footprint

| Component | Size | Notes |
|---|---:|---|
| **Official Original (`DeepSeek-V4.1-Flash-1214`)** | `510.3 GB` | Upstream full-precision reference (`85` files) |
| **Quantized Model** | **`113.6 GB`** | Runs in `128 GB` unified memory · `1M` context (`0.89 GB` full KV cache) |
| **Compact Lookup Table** | **`110.6 GB`** | Read on demand from disk (saves `92.4 GB` vs official `203 GB` shards) |
| **Enhancement & Calibration Packs** | **`548 MB`** | Auto-loaded by `install.sh` |
| **Vision Module** | **`971 MB`** | Loaded on demand when sending images (`0 MB` idle memory) |
| **Total Local Footprint** | **`225.7 GB`** | **`2.26×`** smaller than the `510.3 GB` original |

## Key Benchmarks

| Metric | Result | Notes |
|---|---|---|
| **Code Agreement vs Official** | **`84.84%`** | **`84.45%`** with over-refusal calibration (Top-1 token agreement on `15,360` code tokens) |
| **English Agreement vs Official** | **`82.23%`** | WikiText-2 Top-1 agreement · `PPL 2.43–2.44` |
| **Benign Helpfulness** | **`96.88%`** (`31/32`) | False refusals reduced `25.0% → 3.1%` (`−21.9 pp`) |
| **Hard Safety Boundaries** | **`100%`** (`24/24`) | Zero leakage across direct & adversarial tests ([compliance & details](docs/OVER_REFUSAL_CAL.md)) |
| **Inference Speed (DGX Spark)** | **`45.35 tok/s`** | Live full-stack decode throughput |
| **Context & Multimodal** | **`1M` tokens** | Native image input (`DeepSeek-ViT`) · clean `<think>` reasoning |
| **Tested Hardware** | **DGX Spark · A100-80GB · L4 · T4** | Full per-context benchmarks in [Technical Details](docs/DEEPSEEK_V41_1214_TECHNICAL.md#34-multi-device-speed-benchmarks) |

## Speed Benchmarks

| Device | Configuration | Lookup Table | Prefill | Decode |
|---|---|---|---:|---:|
| **DGX Spark (GB10)** | `128 GB` Unified | ON | **1,184 tok/s** | **46.6 tok/s** |
| **NVIDIA A100-SXM4-80GB** | `80 GB` VRAM + `167 GiB` RAM (Colab) | OFF | **1,760 tok/s** | **42.0 tok/s** |
| **NVIDIA L4** | `22.5 GB` VRAM + `53 GiB` RAM (Colab) | OFF | **48.9 tok/s** | **4.0 tok/s** |
| **NVIDIA Tesla T4** | `15 GB` VRAM + `51 GiB` RAM (Colab) | OFF | **13.0 tok/s** | **2.8 tok/s** |

*Full per-context sweeps, hardware bandwidth measurements, and tiering details are in [Technical Details §3.4](docs/DEEPSEEK_V41_1214_TECHNICAL.md#34-multi-device-speed-benchmarks) and [Engine & Tiering Notes §5.2](docs/TECHNICAL.md#52-speed).*

## Showcase

![DeepSeek-V4.1-Flash-1214 1-bit Pelican Riding a Bicycle 2D SVG Animation](docs/img/pelican-local-1214.png)

*Pelican riding a bicycle 2D SVG animation generated locally on DGX Spark (`DeepSeek-V4.1-Flash-1214`, `29.2 KB` single-file HTML, `46.6 tok/s`, zero JS/runtime errors in headless Chrome).*

## Desktop Client & Quick Start

### 1. Desktop App & Full Bundles (`v0.6.0`, zero compilation)

Download from [GitHub Releases `v0.6.0`](https://github.com/fodelf/YoungAi/releases/tag/v0.6.0) ([`ds4-client-sha256sums.txt`](https://github.com/fodelf/YoungAi/releases/download/v0.6.0/ds4-client-sha256sums.txt)):

| Platform | Desktop Client (`ds4-client`) | Full All-in-One Bundle (`ds4-client` + `ds4-train` + `ds4-server`) |
|---|---|---|
| **DGX Spark (`Linux aarch64`, CUDA 13)** | [`ds4-client-linux-arm64`](https://github.com/fodelf/YoungAi/releases/download/v0.6.0/ds4-client-linux-arm64) | [`youngai-linux-aarch64-20261217.tar.gz`](https://github.com/fodelf/YoungAi/releases/download/v0.6.0/youngai-linux-aarch64-20261217.tar.gz) ([`.sha256`](https://github.com/fodelf/YoungAi/releases/download/v0.6.0/youngai-linux-aarch64-20261217.tar.gz.sha256)) |
| **Apple Silicon Mac (`darwin-arm64`, Metal)** | [`ds4-client-darwin-arm64`](https://github.com/fodelf/YoungAi/releases/download/v0.6.0/ds4-client-darwin-arm64) | [`youngai-darwin-arm64-20261217.tar.gz`](https://github.com/fodelf/YoungAi/releases/download/v0.6.0/youngai-darwin-arm64-20261217.tar.gz) ([`.sha256`](https://github.com/fodelf/YoungAi/releases/download/v0.6.0/youngai-darwin-arm64-20261217.tar.gz.sha256)) |
| **Intel Mac (`darwin-amd64`)** | [`ds4-client-darwin-amd64`](https://github.com/fodelf/YoungAi/releases/download/v0.6.0/ds4-client-darwin-amd64) | — |
| **Linux `x86_64` (`amd64`)** | [`ds4-client-linux-amd64`](https://github.com/fodelf/YoungAi/releases/download/v0.6.0/ds4-client-linux-amd64) | — |
| **Windows `x64` (WebView2)** | [`ds4-client-windows-amd64.exe`](https://github.com/fodelf/YoungAi/releases/download/v0.6.0/ds4-client-windows-amd64.exe) | — |

```sh
tar xzf youngai-*.tar.gz && cd youngai-*
./ds4-client --install-desktop   # Linux: optional desktop & app-menu icon
./ds4-client                     # launch Studio + local coding agent, download 1214 model in UI
```

*Standalone `ds4-client-*` binaries auto-attach to a running local `ds4-train` on `127.0.0.1:8000` (or place next to `ds4-train` + `web/`).*

### 2. CLI / API One-Click Install

One-click download, verification, and launch (**NVIDIA DGX Spark CUDA 13** & **128 GB Apple Silicon Mac Metal** — zero compilation):

```sh
curl -fsSL https://huggingface.co/wenzhouwu/DeepSeek-V4.1-Flash-1214-1bit-VQ-Uncensored-GGUF/resolve/main/install.sh -o install.sh
bash install.sh          # one-click download, verify & start OpenAI/Anthropic API (:8000)
bash install.sh chat     # interactive CLI chat
```

Common options: `--engram-dir DIR` (reuse existing local lookup tables), `--endpoint https://hf-mirror.com` (mirror), `--no-cal` (disable over-refusal calibration), and `--no-xet` (plain HTTPS/LFS).

## Support This Project

If you find running DeepSeek-V4.1-Flash-1214 locally helpful, please consider giving a **Star ⭐** on [GitHub](https://github.com/fodelf/YoungAi) and a **Like ❤️** on [Hugging Face](https://huggingface.co/wenzhouwu/DeepSeek-V4.1-Flash-1214-1bit-VQ-Uncensored-GGUF)!

---

- **Documentation**: [1214 Technical Details](docs/DEEPSEEK_V41_1214_TECHNICAL.md) · [Engine & Tiering Notes](docs/TECHNICAL.md) · [Over-Refusal Calibration](docs/OVER_REFUSAL_CAL.md) · [Studio & Personal Assistant](docs/PRODUCT.md)
- **Author & License**: Wenzhou Wu (吴文周) · `310066827@qq.com` · Forked from [antirez/ds4](https://github.com/antirez/ds4) · MIT License ([`LICENSE`](LICENSE), [`LICENSE-DeepSeek`](LICENSE-DeepSeek))
