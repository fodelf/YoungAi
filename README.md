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

> **111.05 GB → 22.73 GB (`4.89×`)** · **`11.87 GB`** excl. PLE & MTP · Gate-1 Base (`+0 MB`) + Single-File `Q4RS` v3.1 (`38.31 MB`) · **128K Reasoning Avg `87.77%`** · **8-Dataset `KLD 0.1403` / `same-top 88.74%`** · Spark **`94.1–99.6 tok/s`** · L4 **`92.8 tok/s`** · 16 GB M4 **`34.35 tok/s`**

**English** · [中文](README.zh-CN.md) · [Technical Details](docs/QWEN4_TECHNICAL.md) · [GitHub (`qianwen-data`)](https://github.com/fodelf/YoungAi/tree/qianwen-data) · [Hugging Face (`v2-base`)](https://huggingface.co/wenzhouwu/Qwen4-35B-A3B-1bit-VQ-Uncensored-GGUF/tree/main/v2-base) · [ModelScope (`v2-base`)](https://modelscope.cn/models/wuwuwenzhou/Qwen4-35B-A3B-1bit-VQ-GGUF/files)

## Highlights (Decimal `GB` / `MB`)

| Metric | Result | Notes |
|---|---|---|
| **Footprint** | **`22.73 GB`** text (`23.63 GB` w/ vision)<br>**`11.87 GB`** excl. PLE & MTP | `12.13 GB` Gate-1 base (incl. MTP) + `10.56 GB` 4-bit PLE + **`38.31 MB`** single-file `Q4RS` v3.1 (`+0.89 GB` vision) |
| **128K Official Reasoning** | **Avg `87.77%`** *(raw `87.21%`)*<br>AIME25 **`90.00%`** · MATH-500 L5 **`96.27%`**<br>GPQA **`83.84%`** · MMLU-Pro **`80.95%`** | Official Thinking Mode (`xhigh`, `pass@1`, 4-bit PLE, MTP `k=2` ON): `782/782` (**`100.0%`**) closed, `0` empty, **`94.1–99.6 tok/s`** |
| **8-Dataset Fidelity** | **`KLD 0.1403`** · **`same-top 88.74%`** | 32,768 tok vs BF16 (shared 4-bit PLE): beats `UD-IQ2_XS` (`24.52 GB`) KLD & `UD-IQ2_M` (`26.60 GB`) Top-1 |
| **Throughput** | Spark **`94.1–99.6 tok/s`** (128K Thinking)<br>L4 **`92.8 tok/s`** · 16 GB M4 **`34.35 tok/s`** | Full CUDA Graph (`1,211` nodes, `0` fallbacks) & native Apple Metal (`0 swaps`); dynamic vision **`0 MB`** idle VRAM |

## Benchmarks

![Qwen4-35B-A3B Multi-Provider 6-Panel Comparison](docs/img/qwen4_6panel_comparison.png)

### 1. Official 128K Thinking Mode Reasoning Suite

*Competitor curves from [Unsloth Dynamic 3.5](https://unsloth.ai/docs/models/qwen4) (unquantized `40.96 GB` BF16 Engram, `avg@N`); YoungAi runs end-to-end on real `10.56 GB` 4-bit PLE with single-pass `pass@1`. Full 20-quant table & MMLU-Pro 14-subject breakdown in [Technical Details](docs/QWEN4_TECHNICAL.md).*

| Provider / Quant | Excl. PLE+MTP | PLE / Engram | Total Text | Avg | AIME25 | GPQA | MATH-500 L5 | MMLU-Pro |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| **Official FP8 Baseline** | `~35 GB` | `40.96 GB` BF16 | `~76 GB` | **`93.48%`** | `100.00%` | `88.89%` | `99.25%` | `85.79%` |
| **YoungAi `1-bit` (`Q4RS` v3.1)** | **`11.87 GB`** | **`10.56 GB` 4-bit** | **`22.73 GB`** | **`87.77%`** *(raw `87.21%`)* | **`90.00%`** (`27/30`) | **`83.84%`** (`166/198`) | **`96.27%`** *(raw `94.03%`)* | **`80.95%`** (`340/420`) |
| Unsloth `UD-IQ2_XS` | `12.5 GB` | `40.96 GB` BF16 | `~53.5 GB` | `91.13%` | `94.79%` | `85.86%` | `98.51%` | `85.37%` |
| Exl3 `exl3-2.65` | `12.7 GB` | `40.96 GB` BF16 | `~53.7 GB` | `90.67%` | `94.58%` | `86.24%` | `97.39%` | `84.46%` |
| GSQ-RCO `IQ2_S` | `12.9 GB` | `40.96 GB` BF16 | `~53.9 GB` | `89.24%` | `92.08%` | `84.34%` | `96.83%` | `83.71%` |
| Atom `AD-IQ1` | `14.6 GB` | `40.96 GB` BF16 | `~55.6 GB` | `91.32%` | `96.88%` | `86.87%` | `97.57%` | `83.96%` |
| Unsloth `UD-Q2_K_XL` | `15.7 GB` | `40.96 GB` BF16 | `~56.7 GB` | `91.98%` | `96.67%` | `87.50%` | `98.32%` | `85.45%` |
| Unsloth `UD-Q4_K_XL` | `24.5 GB` | `40.96 GB` BF16 | `~65.5 GB` | `92.35%` | `96.87%` | `87.84%` | `98.60%` | `86.08%` |
| Unsloth `UD-Q8_K_XL` | `39.9 GB` | `40.96 GB` BF16 | `~80.9 GB` | `92.53%` | `97.15%` | `88.11%` | `98.69%` | `86.19%` |

### 2. Open-Source `KLD` & `same-top` (Shared 4-Bit `IQ4_NL` PLE/Engram)

![Qwen4-35B-A3B Open-Source KLD and same-top Comparison](docs/img/qwen4_os_kld_sametop.png)

| Model (Text-Only, Decimal `GB`) | Main GGUF (incl. MTP) | PLE / Engram | Total Text | Mean `KLD` ↓ | `same-top` ↑ |
|---|---:|---:|---:|---:|---:|
| Unsloth `UD-IQ1_S` *(11 datasets)* | `10.37 GB` | `11.52 GB` | `21.89 GB` | `0.3008` | `80.10%` |
| Unsloth `UD-IQ1_M` *(11 datasets)* | `11.46 GB` | `11.52 GB` | `22.98 GB` | `0.2458` | `81.99%` |
| **YoungAi Gate-1 Bare** *(8 datasets)* | `12.13 GB` | `10.56 GB` | `22.69 GB` | `0.1858` | `86.84%` |
| **YoungAi Gate-1 + `Q4RS` v3.1** *(8 datasets)* | **`12.13 GB` + `38.31 MB`** | **`10.56 GB`** | **`22.73 GB`** | **`0.1403`** | **`88.74%`** |
| Unsloth `UD-IQ2_XXS` *(11 datasets)* | `12.40 GB` | `11.52 GB` | `23.92 GB` | `0.1935` | `84.00%` |
| Unsloth `UD-IQ2_XS` *(11 datasets)* | `13.00 GB` | `11.52 GB` | `24.52 GB` | `0.1616` | `85.42%` |
| Unsloth `UD-IQ2_M` *(11 datasets)* | `15.10 GB` | `11.52 GB` | `26.60 GB` | `0.1084` | `88.00%` |

## Architecture & Defaults

- **① Gate-1 Equal-Weight Base (`12.13 GB` + `10.56 GB` PLE)**: Lloyd-Max + least-squares scaling (`+0 MB` growth) with embedded native quantized MTP (`+0.31 GB`); intact `q4_K` Attention/Shared-MLP backbones untouched.
- **② Single-File `Q4RS` v3.1 Sidecar (`38.31 MB` `FP4x32`)**: Consolidates non-uniform MoE amps, routed modulation `S`, 40L `W_down` gain `gr`, 40L Attn/GDN LoRA, and exit residual `exit_amp`; auto-mounted as sibling `*-restore.q4rs.bin` on both CUDA Graph and Apple Metal.
- **③ Dynamic Vision & Official Defaults**: On-demand `0.89 GB` `Qwen4-ViT` (`0 MB` idle VRAM); built-in official Thinking Mode defaults (`temp=1.0, top_p=0.95, top_k=20, min_p=0.0`, `262,144` reasoning + `131,072` final token budgets, long-video preprocessor metadata).

## Quick Start

One-click install & launch (**Apple Silicon Mac 16 GB+ Metal** & **DGX Spark CUDA 13**, ships prebuilt `Q4RS` v3.1 binaries):

```sh
curl -fsSL https://huggingface.co/wenzhouwu/Qwen4-35B-A3B-1bit-VQ-Uncensored-GGUF/resolve/main/install.sh -o install.sh
bash install.sh          # fetches v2-base/ Gate-1 base + Q4RS v3.1 + PLE + vision & starts server (:8000)
bash install.sh chat     # interactive CLI chat
```

Build from source:

```sh
git clone -b qianwen-data https://github.com/fodelf/YoungAi.git ~/ds4-qianwen-data && cd ~/ds4-qianwen-data
make -j8 CUDA_ARCH=native young-cli young-server   # Linux CUDA / DGX Spark
make -j8 young-cli young-server                    # macOS Apple Silicon (Metal)
```

Full 20-quant table, MMLU-Pro 14-subject breakdown, 8-dataset table, SHA-256 ledger, and reproduction scripts: [docs/QWEN4_TECHNICAL.md](docs/QWEN4_TECHNICAL.md).

Engine license: [`LICENSE`](LICENSE) (MIT). Base model weights: Qwen4-35B-A3B (`Apache-2.0`).
