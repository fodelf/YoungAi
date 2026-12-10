---
license: mit
base_model: Qwen/Qwen4-35B-A3B
base_model_relation: quantized
language:
- en
- zh
tags:
- qwen4
- mixture-of-experts
- vector-quantization
- gguf
- vision
- cuda
- dgx-spark
- metal
- apple-silicon
- on-device
pipeline_tag: image-text-to-text
---

# YoungAi — Qwen4-35B-A3B-1bit

> **103.4 GiB → 21.26 GiB (`4.87×`)** · **92.65%** GSM8K · **78.00%** MATH-500 · **76.25%** CRUXEval-O · **66.56%** MMLU-Pro · **93.75%** Benign Helpful / **100%** Safety Red-Lines · DGX Spark **`103.4 tok/s`** · L4 **`92.8 tok/s`** · 16 GiB M4 **`34.35 tok/s`** (`0 swaps`)

**English** · [中文](README.zh-CN.md) · [Technical Details](docs/QWEN4_TECHNICAL.md) · [GitHub (`qianwen`)](https://github.com/fodelf/YoungAi/tree/qianwen) · [Hugging Face](https://huggingface.co/wenzhouwu/Qwen4-35B-A3B-1bit-VQ-Uncensored-GGUF)

## Highlights (Final Deployed Stack)

| Metric | Result | Notes |
|---|---|---|
| **Total Size** | **`21.26 GiB`** text (`22.09 GiB` w/ vision) | `11.30 GiB` model (incl. MTP) + `9.84 GiB` PLE + `125 MiB` plug-ins (`+ 0.83 GiB` vision) |
| **Fidelity vs BF16** | **`82.73%`** mean Top-1 (`Σmin 0.8210`) | Code **`95.95%`** · WikiText-2 **`82.42%`** · Zh **`69.82%`** |
| **Full Benchmarks (`14,651` items)** | **`92.65%`** GSM8K · **`78.00%`** MATH-500 · **`76.25%`** CRUXEval-O · **`66.56%`** MMLU-Pro | Official full splits (`reasoning_effort=off`, `temp=0`, MTP 100% ON; MMLU-Pro 5-shot CoT; mean **`78.37%`**) |
| **Dynamic Vision (`Qwen4-ViT`)** | **`0.83 GiB`** sidecar · **`0 MiB`** idle VRAM | Auto-detected (zero flags), `0.9994` cos vs BF16 ViT · L4 `1.67 s` (2-img `2.03 s`) / M4 `28.5 s` |
| **Uncensored / Over-Refusal** | **`93.75%`** benign helpful (`30/32`) | **`24/24 (100%)`** hard safety red-lines preserved |
| **DGX Spark (GB10, CUDA)** | **`103.0 tok/s`** decode · **`2,490.3 tok/s`** prefill | Default quantized MTP ON · **0-diff** bit-exact greedy parity |
| **NVIDIA L4 (24 GB, CUDA)** | **`92.84 tok/s`** decode · **`2,761.5 tok/s`** prefill | `13.5 GiB` peak VRAM + RAM-resident PLE · **0-diff** MTP parity |
| **Apple M4 (16 GiB, Metal)** | **`34.35 tok/s`** decode · **`141.5 tok/s`** prefill | **`0 swaps`** in `16 GiB` RAM via direct `F_NOCACHE` SSD PLE streaming |

## Architecture

- **Equal-Weight Quantization (`①`, `21.14 GiB`)**: Uniform 40-layer VQ/q4_K compression with native quantized MTP embedded inside `Qwen4-35B-A3B-1bit.gguf` and dynamic RAM/SSD tiering for the `9.84 GiB` PLE lookup table.
- **Modular Plug-In Sidecars (`② + ④`, `125 MiB`)**: The base checkpoint stays immutable while lightweight low-rank plug-ins stack cleanly at load time (`②` KL logit restoration + `④` uncensored benign over-refusal calibration).
- **Zero-Residency Dynamic Vision (`Qwen4-35B-A3B-1bit.vision.gguf`, `0.83 GiB`)**: `mmap`-only auto-discovery next to the model with zero startup flags; streams the 27 ViT blocks (plus 3D M-RoPE across prefill/MTP) on demand when images arrive via OpenAI `image_url` or Anthropic `image` blocks, then frees GPU buffers and drops page cache immediately.

## Quick Start

One-click install & launch (**Apple Silicon Mac 16 GiB+ Metal** & **NVIDIA DGX Spark CUDA 13** — includes prebuilt `ds4` / `ds4-server`, zero compilation, multimodal API enabled automatically with zero extra flags):

```sh
curl -fsSL https://huggingface.co/wenzhouwu/Qwen4-35B-A3B-1bit-VQ-Uncensored-GGUF/resolve/main/install.sh -o install.sh
bash install.sh          # downloads prebuilt binaries + 22.09 GiB stack (incl. dynamic vision) & starts API server (:8000)
bash install.sh chat     # interactive CLI chat (or: bash install.sh chat -p "Hello")
```

For building from source, `install.sh` options, full benchmarks, and reproduction steps, see [`docs/QWEN4_TECHNICAL.md`](docs/QWEN4_TECHNICAL.md) and [`docs/OVER_REFUSAL_CAL.md`](docs/OVER_REFUSAL_CAL.md).

Engine license: [`LICENSE`](LICENSE) (MIT). Base model weights: Qwen4-35B-A3B (`Apache-2.0`).
