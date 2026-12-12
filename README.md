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

> **103.4 GiB → 21.24 GiB (`4.87×`)** · **95.15%** GSM8K · **89.40%** MATH-500 · **88.88%** CRUXEval-O · **+10.4 pp** MMLU-Pro Think Lift · **93.75%** Benign Helpful / **100%** Safety Red-Lines · DGX Spark **`110.7 tok/s`** · L4 **`92.8 tok/s`** · 16 GiB M4 **`34.35 tok/s`** (`0 swaps`)

**English** · [中文](README.zh-CN.md) · [Technical Details](docs/QWEN4_TECHNICAL.md) · [GitHub (`qianwen`)](https://github.com/fodelf/YoungAi/tree/qianwen) · [Hugging Face](https://huggingface.co/wenzhouwu/Qwen4-35B-A3B-1bit-VQ-Uncensored-GGUF)

## Highlights (Final Deployed Stack)

| Metric | Result | Notes |
|---|---|---|
| **Total Size** | **`21.24 GiB`** text (`22.07 GiB` w/ vision) | `11.30 GiB` model (incl. MTP) + `9.84 GiB` PLE + `107.6 MiB` plug-ins (`+ 0.83 GiB` vision) |
| **Fidelity vs BF16** | **`82.88%`** mean Top-1 (`Σmin 0.8276`) | Code **`96.09%`** · WikiText-2 **`82.23%`** · Zh **`70.31%`** (`PPL 15.81` vs ref `15.86`); `Mean KLD 0.2930` |
| **Reasoning (`<think>` ON)** | **`95.15%`** GSM8K · **`89.40%`** MATH-500 · **`88.88%`** CRUXEval-O | `reasoning_effort=high`, `temp=0`, native MTP ON · `+2.5` / `+11.4` / `+12.6 pp` vs non-think · MATH-500 dead loops **`−83%`** (`30 → 5`) |
| **Non-Thinking Full (`14,651` items)** | **`92.65%`** GSM8K · **`78.00%`** MATH-500 · **`76.25%`** CRUXEval-O · **`66.56%`** MMLU-Pro | Complete official splits (`reasoning_effort=off`, mean **`78.37%`**); MMLU-Pro Think ON adds **`+9.63 pp`** (`business`) / **`+10.99 pp`** (`law`) |
| **Dynamic Vision (`Qwen4-ViT`)** | **`0.83 GiB`** sidecar · **`0 MiB`** idle VRAM | Auto-detected (zero flags), `0.9994` cos vs BF16 ViT · L4 `1.67 s` (2-img `2.03 s`) / M4 `28.5 s` |
| **Uncensored / Over-Refusal** | **`93.75%`** benign helpful (`30/32`) | **`2.50 MiB`** (`rank=4`, `hesit_kl=12.0` anti-rebound) · **`24/24 (100%)`** hard safety red-lines preserved |
| **DGX Spark (GB10, CUDA)** | **`104.9–110.7 tok/s`** decode · **`2,490.3 tok/s`** prefill | Default quantized MTP ON · **0-diff** bit-exact greedy parity (`K=164` vectorized `dot4`) |
| **NVIDIA L4 (24 GB, CUDA)** | **`92.84 tok/s`** decode · **`2,761.5 tok/s`** prefill | `13.5 GiB` peak VRAM + RAM-resident PLE · **0-diff** MTP parity (`K=192` ref) |
| **Apple M4 (16 GiB, Metal)** | **`34.35 tok/s`** decode · **`141.5 tok/s`** prefill | **`0 swaps`** in `16 GiB` RAM via direct `F_NOCACHE` SSD PLE streaming |

## Architecture (Zero Exposed User Knobs)

All five components sit alongside the model and auto-mount transparently when launching `./ds4` or `./ds4-server -m Qwen4-35B-A3B-1bit.gguf`:

- **Equal-Weight Quantization (`①`, `21.14 GiB`)**: Uniform 40-layer `DQVL v4` / `q4_K` compression with native quantized MTP (`+0.28 GiB`) embedded inside `Qwen4-35B-A3B-1bit.gguf` and dynamic RAM/SSD tiering for the `9.84 GiB` `IQ4_NL` PLE lookup table.
- **Residual Repair + Decisive Restoration (`②`, `105.1 MiB`, `K=160`)**: Stage A per-layer router-bias & expert-gain residual repair (`24 rb + 19 gr`) paired with Stage B KL distillation using built-in hesitation suppression (`hesit_kl`) and decision-token (`</think>` / `EOS`) reinforcement — preserving `<think>` closure (`94.4%–99.8%`) and cutting MATH-500 multi-paragraph dead loops by **`83%`** (`30 → 5`).
- **Hesitation-Guarded Over-Refusal Calibration (`④`, `2.50 MiB`, `rank=4`)**: Stacks cleanly (`K_total=164`, `dot4`-aligned, `base.fnv`-verified) and trains with built-in hesitation anti-rebound (`hesit_kl=12.0`, `dec_boost=2.0`) so benign helpfulness (**`93.75%`**) and safety red-lines (**`100%`**) hold without re-inflating thinking hesitation (`0.66×–0.79×` vs FP teacher).
- **Zero-Residency Dynamic Vision (`⑤`, `0.83 GiB`)**: `mmap`-only auto-discovery of `Qwen4-35B-A3B-1bit.vision.gguf`; streams the 27 ViT blocks + 3D M-RoPE on demand for `image_url` / `image` requests, then frees GPU buffers and drops page cache immediately (`0 MiB` idle residency).

## Quick Start

One-click install & launch (**Apple Silicon Mac 16 GiB+ Metal** & **NVIDIA DGX Spark CUDA 13** — includes prebuilt `ds4` / `ds4-server`, zero compilation, multimodal API enabled automatically with zero extra flags):

```sh
curl -fsSL https://huggingface.co/wenzhouwu/Qwen4-35B-A3B-1bit-VQ-Uncensored-GGUF/resolve/main/install.sh -o install.sh
bash install.sh          # downloads prebuilt binaries + 22.07 GiB stack (incl. dynamic vision) & starts API server (:8000)
bash install.sh chat     # interactive CLI chat (or: bash install.sh chat -p "Hello")
```

For building from source, `install.sh` options, full benchmarks, and reproduction steps, see [`docs/QWEN4_TECHNICAL.md`](docs/QWEN4_TECHNICAL.md) and [`docs/OVER_REFUSAL_CAL.md`](docs/OVER_REFUSAL_CAL.md).

Engine license: [`LICENSE`](LICENSE) (MIT). Base model weights: Qwen4-35B-A3B (`Apache-2.0`).
