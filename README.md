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
| **Supported Hardware** | **DGX Spark · 128 GB Mac** | Plus `15–40 GB` discrete NVIDIA GPUs ([hardware speed & tiering](docs/TECHNICAL.md#52-speed)) |

## Showcase

![DeepSeek-V4.1-Flash-1214 1-bit Pelican Riding a Bicycle 2D SVG Animation](docs/img/pelican-local-1214.png)

*Pelican riding a bicycle 2D SVG animation generated locally on DGX Spark (`DeepSeek-V4.1-Flash-1214`, `29.2 KB` single-file HTML, `46.6 tok/s`, zero JS/runtime errors in headless Chrome).*

## Quick Start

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
