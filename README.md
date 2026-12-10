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
- cuda
- dgx-spark
- metal
- apple-silicon
- on-device
pipeline_tag: text-generation
---

# YoungAi — Qwen4-35B-A3B-1bit

> **103.4 GiB → 21.26 GiB (`4.87×`)** · **82.73%** BF16 Top-1 Match (**95.95%** Code) · **93.75%** Benign Helpful / **100%** Safety Red-Lines · **103 tok/s** on DGX Spark · **34.35 tok/s** on 16 GiB Apple M4 (`0 swaps`)

**English** · [中文](README.zh-CN.md) · [Technical Details](docs/QWEN4_TECHNICAL.md) · [GitHub (`qianwen`)](https://github.com/fodelf/YoungAi/tree/qianwen) · [Hugging Face](https://huggingface.co/wenzhouwu/Qwen4-35B-A3B-1bit-VQ-Uncensored-GGUF)

## Highlights (Final Deployed Stack)

| Metric | Result | Notes |
|---|---|---|
| **Total Size** | **`21.26 GiB`** (`4.87×` vs `103.43 GiB` BF16 text) | `11.30 GiB` model (incl. MTP) + `9.84 GiB` SSD PLE + `125 MiB` plug-ins |
| **Fidelity vs BF16** | **`82.73%`** mean Top-1 (`Σmin 0.8210`) | Code **`95.95%`** · WikiText-2 **`82.42%`** · Zh **`69.82%`** |
| **Uncensored / Over-Refusal** | **`93.75%`** benign helpful (`30/32`) | **`24/24 (100%)`** hard safety red-lines preserved |
| **DGX Spark (GB10, CUDA)** | **`84.3 – 103.0 tok/s`** decode · up to **`2,490 tok/s`** prefill | Default quantized MTP ON · **0-diff** bit-exact greedy parity |
| **Apple M4 (16 GiB, Metal)** | **up to `34.35 tok/s`** decode (`23.0 – 34.4 tok/s`) | **`0 swaps`** in `16 GiB` RAM via direct `F_NOCACHE` SSD PLE streaming |

## Architecture

- **Equal-Weight Quantization (`①`, `21.14 GiB`)**: Uniform 40-layer VQ/q4_K compression with native quantized MTP embedded inside `Qwen4-35B-A3B-1bit.gguf` and dynamic RAM/SSD tiering for the `9.84 GiB` PLE lookup table.
- **Modular Plug-In Sidecars (`② + ④`, `125 MiB`)**: The base checkpoint stays immutable while lightweight low-rank plug-ins stack cleanly at load time (`②` KL logit restoration + `④` uncensored benign over-refusal calibration).

## Quick Start

Zero extra flags required—launching auto-selects CUDA/Metal, dynamic RAM/SSD planning, native MTP, PLE table, and `②/④` plug-ins:

```sh
# 1. Build (choose DGX Spark CUDA or Apple Silicon Metal)
git clone -b qianwen https://github.com/fodelf/YoungAi.git ~/ds4-main && cd ~/ds4-main
make cuda-spark          # or: make -j8 ds4 ds4-server

# 2. Download final 1-bit weights + plug-ins (21.26 GiB)
hf download wenzhouwu/Qwen4-35B-A3B-1bit-VQ-Uncensored-GGUF --local-dir gguf/qwen4

# 3. Run CLI or OpenAI/Anthropic-compatible API server
./ds4 -m gguf/qwen4/Qwen4-35B-A3B-1bit.gguf -p "Explain GPTVQ Cholesky error feedback."
./ds4-server -m gguf/qwen4/Qwen4-35B-A3B-1bit.gguf --host 0.0.0.0 --port 8000
```

For full ablations, hardware benchmarks, override flags, and from-scratch reproduction commands, see [`docs/QWEN4_TECHNICAL.md`](docs/QWEN4_TECHNICAL.md) and [`docs/OVER_REFUSAL_CAL.md`](docs/OVER_REFUSAL_CAL.md).

Engine license: [`LICENSE`](LICENSE) (MIT). Base model weights: Qwen4-35B-A3B (`Apache-2.0`).
