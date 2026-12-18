# YoungAi

> **Zero-dependency pure-C inference engine (CUDA / Metal / CPU) + Desktop Workbench (`young` / `ds4-train`)** · 1-bit Vector Quantization (`DQVL`) for **DeepSeek-V4.1-Flash-1214** (128 GB class) and **Qwen4-35B-A3B** (16 GB+ Apple Silicon / 24 GB GPU)

**English** · [中文](README.zh-CN.md) · [DeepSeek-V4.1 Technical Details](docs/DEEPSEEK_V41_1214_TECHNICAL.md) · [Qwen4 Technical Details](docs/QWEN4_TECHNICAL.md) · [Studio & Assistant](docs/PRODUCT.md) · [GitHub](https://github.com/fodelf/YoungAi) · [Discord](https://discord.com/channels/1583324651172659283/1583324652313514146)

## Supported 1-bit Models

| Model | Original → Quantized | Recommended Hardware | Fidelity vs Original | Speed (Decode / Prefill) | Context & Vision | Downloads & Docs |
|---|---:|---|---|---|---|---|
| **DeepSeek-V4.1-Flash-1214-1bit** | `510.3 GB → 225.7 GB` (`2.26×`)<br>`113.6 GB` model + `110.6 GB` table + `548 MB` packs + `971 MB` vision | `128 GB` Unified Memory (DGX Spark / Mac) or A100/L4/T4 | **`84.84%`** Code (`84.45%` w/ cal)<br>**`82.23%`** WT2 · **`96.88%`** Helpful · **`100%`** Safety | DGX Spark: **`46.6 / 1,184 tok/s`** (`45.35 tok/s` full-stack)<br>A100-80GB: **`42.0 / 1,760 tok/s`** | `1M` tokens · Native `DeepSeek-ViT` (`0 MB` idle) · `<think>` | [Hugging Face](https://huggingface.co/wenzhouwu/DeepSeek-V4.1-Flash-1214-1bit-VQ-Uncensored-GGUF) · [ModelScope](https://modelscope.cn/models/wuwuwenzhou/DeepSeek-V4.1-Flash-1214-1bit-VQ-GGUF) · [Docs](docs/DEEPSEEK_V41_1214_TECHNICAL.md) |
| **Qwen4-35B-A3B-1bit** | `103.4 GiB → 21.24 GiB` (`4.87×`)<br>`11.30 GiB` model (incl. MTP) + `9.84 GiB` PLE + `107.6 MiB` packs (`+ 0.83 GiB` vision) | `16 GiB+` Apple Silicon (M4) or `24 GB` GPU (L4) / DGX Spark | **`82.88%`** mean (`Σmin 0.8276`)<br>Code **`96.09%`** · WT2 **`82.23%`** · Zh **`70.31%`** (`PPL 15.81`) | DGX Spark: **`110.7 / 2,490.3 tok/s`**<br>L4: **`92.84 / 2,761.5 tok/s`**<br>M4 (16 GiB): **`34.35 / 141.5 tok/s`** (`0 swaps`) | Native MTP · Dynamic `Qwen4-ViT` (`0 MiB` idle) · `<think>` (`95.15%` GSM8K) | [Hugging Face](https://huggingface.co/wenzhouwu/Qwen4-35B-A3B-1bit-VQ-Uncensored-GGUF) · [ModelScope](https://modelscope.cn/models/wuwuwenzhou/Qwen4-35B-A3B-1bit-VQ-GGUF) · [Docs](docs/QWEN4_TECHNICAL.md) |

---

## DeepSeek-V4.1-Flash-1214-1bit

> **510.3 GB → 113.6 GB model + 110.6 GB lookup table** · **1M context** · **`45.35 tok/s`** live on DGX Spark · **Native vision (`DeepSeek-ViT`)**

[Hugging Face](https://huggingface.co/wenzhouwu/DeepSeek-V4.1-Flash-1214-1bit-VQ-Uncensored-GGUF) · [ModelScope](https://modelscope.cn/models/wuwuwenzhou/DeepSeek-V4.1-Flash-1214-1bit-VQ-GGUF) · [1214 Technical Details](docs/DEEPSEEK_V41_1214_TECHNICAL.md) · [Over-Refusal Calibration](docs/OVER_REFUSAL_CAL.md)

### Size & Footprint

| Component | Size | Notes |
|---|---:|---|
| **Official Original (`DeepSeek-V4.1-Flash-1214`)** | `510.3 GB` | Upstream full-precision reference (`85` files) |
| **Quantized Model** | **`113.6 GB`** | Runs in `128 GB` unified memory · `1M` context (`0.89 GB` full KV cache) |
| **Compact Lookup Table** | **`110.6 GB`** | Read on demand from disk (saves `92.4 GB` vs official `203 GB` shards) |
| **Enhancement & Calibration Packs** | **`548 MB`** | Stage A (`39.7 MB`) + Stage B (`456.5 MB`) + ④ Over-Refusal Cal (`52.4 MB`), auto-loaded by `install.sh` |
| **Vision Module** | **`971 MB`** | Loaded on demand when sending images (`0 MB` idle memory) |
| **Total Local Footprint** | **`225.7 GB`** | **`2.26×`** smaller than the `510.3 GB` original |

### Key Benchmarks & Speed

| Metric | Result | Notes |
|---|---|---|
| **Code Agreement vs Official** | **`84.84%`** | **`84.45%`** with over-refusal calibration (Top-1 token agreement on `15,360` code tokens) |
| **English Agreement vs Official** | **`82.23%`** | WikiText-2 Top-1 agreement · `PPL 2.43–2.44` |
| **Benign Helpfulness** | **`96.88%`** (`31/32`) | False refusals reduced `25.0% → 3.1%` (`−21.9 pp`) |
| **Hard Safety Boundaries** | **`100%`** (`24/24`) | Zero leakage across direct & adversarial tests ([compliance & details](docs/OVER_REFUSAL_CAL.md)) |
| **Inference Speed (DGX Spark)** | **`45.35 tok/s`** | Live full-stack decode throughput |
| **Context & Multimodal** | **`1M` tokens** | Native image input (`DeepSeek-ViT`) · clean `<think>` reasoning |
| **Tested Hardware** | **DGX Spark · A100-80GB · L4 · T4** | Full per-context benchmarks in [Technical Details](docs/DEEPSEEK_V41_1214_TECHNICAL.md#34-multi-device-speed-benchmarks) |

| Device | Configuration | Lookup Table | Prefill | Decode |
|---|---|---|---:|---:|
| **DGX Spark (GB10)** | `128 GB` Unified | ON | **1,184 tok/s** | **46.6 tok/s** |
| **NVIDIA A100-SXM4-80GB** | `80 GB` VRAM + `167 GiB` RAM (Colab) | OFF | **1,760 tok/s** | **42.0 tok/s** |
| **NVIDIA L4** | `22.5 GB` VRAM + `53 GiB` RAM (Colab) | OFF | **48.9 tok/s** | **4.0 tok/s** |
| **NVIDIA Tesla T4** | `15 GB` VRAM + `51 GiB` RAM (Colab) | OFF | **13.0 tok/s** | **2.8 tok/s** |

*Full per-context sweeps, hardware bandwidth measurements, and tiering details are in [1214 Technical Details §3.4](docs/DEEPSEEK_V41_1214_TECHNICAL.md#34-multi-device-speed-benchmarks) and [Engine & Tiering Notes §5.2](docs/TECHNICAL.md#52-speed).*

### Showcase

![DeepSeek-V4.1-Flash-1214 1-bit Pelican Riding a Bicycle 2D SVG Animation](docs/img/pelican-local-1214.png)

*Pelican riding a bicycle 2D SVG animation generated locally on DGX Spark (`DeepSeek-V4.1-Flash-1214`, `29.2 KB` single-file HTML, `46.6 tok/s`, zero JS/runtime errors in headless Chrome).*

---

## Qwen4-35B-A3B-1bit

> **103.4 GiB → 21.24 GiB (`4.87×`)** · **95.15%** GSM8K · **89.40%** MATH-500 · **88.88%** CRUXEval-O · **+10.4 pp** MMLU-Pro Think Lift · **93.75%** Benign Helpful / **100%** Safety Red-Lines · DGX Spark **`110.7 tok/s`** · L4 **`92.8 tok/s`** · 16 GiB M4 **`34.35 tok/s`** (`0 swaps`)

[Hugging Face](https://huggingface.co/wenzhouwu/Qwen4-35B-A3B-1bit-VQ-Uncensored-GGUF) · [ModelScope](https://modelscope.cn/models/wuwuwenzhou/Qwen4-35B-A3B-1bit-VQ-GGUF) · [Qwen4 Technical Details](docs/QWEN4_TECHNICAL.md) · [Over-Refusal Calibration](docs/OVER_REFUSAL_CAL.md)

### Highlights (Final Deployed Stack)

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

### Architecture (Zero Exposed User Knobs)

All components sit alongside the model and auto-mount transparently when launching `./ds4` or `./ds4-server -m Qwen4-35B-A3B-1bit.gguf`:

- **Equal-Weight Quantization (`①`, `21.14 GiB`)**: Uniform 40-layer `DQVL v4` / `q4_K` compression with native quantized MTP (`+0.28 GiB`) embedded inside `Qwen4-35B-A3B-1bit.gguf` and dynamic RAM/SSD tiering for the `9.84 GiB` `IQ4_NL` PLE lookup table.
- **Residual Repair + Decisive Restoration (`②`, `105.1 MiB`, `K=160`)**: Stage A per-layer router-bias & expert-gain residual repair (`24 rb + 19 gr`) paired with Stage B KL distillation using built-in hesitation suppression (`hesit_kl`) and decision-token (`</think>` / `EOS`) reinforcement — preserving `<think>` closure (`94.4%–99.8%`) and cutting MATH-500 multi-paragraph dead loops by **`83%`** (`30 → 5`).
- **Hesitation-Guarded Over-Refusal Calibration (`④`, `2.50 MiB`, `rank=4`)**: Stacks cleanly (`K_total=164`, `dot4`-aligned, `base.fnv`-verified) and trains with built-in hesitation anti-rebound (`hesit_kl=12.0`, `dec_boost=2.0`) so benign helpfulness (**`93.75%`**) and safety red-lines (**`100%`**) hold without re-inflating thinking hesitation (`0.66×–0.79×` vs FP teacher).
- **Zero-Residency Dynamic Vision (`⑤`, `0.83 GiB`)**: `mmap`-only auto-discovery of `Qwen4-35B-A3B-1bit.vision.gguf`; streams the 27 ViT blocks + 3D M-RoPE on demand for `image_url` / `image` requests, then frees GPU buffers and drops page cache immediately (`0 MiB` idle residency).

---

## Quick Start

- **Desktop Client & Workbench (`young`)**: [**GitHub Releases**](https://github.com/fodelf/YoungAi/releases) — download, switch, fine-tune, and chat with both **DeepSeek-V4.1-Flash-1214** and **Qwen4-35B-A3B-1bit** in a single UI.
- **DeepSeek-V4.1-Flash-1214 (CLI / API One-Click, 128 GB class)**:

```sh
curl -fsSL https://huggingface.co/wenzhouwu/DeepSeek-V4.1-Flash-1214-1bit-VQ-Uncensored-GGUF/resolve/main/install.sh -o install.sh
bash install.sh          # one-click download, verify & start OpenAI/Anthropic API (:8000)
bash install.sh chat     # interactive CLI chat
```

- **Qwen4-35B-A3B-1bit (CLI / API One-Click, 16 GiB+ Mac / DGX Spark)**:

```sh
curl -fsSL https://huggingface.co/wenzhouwu/Qwen4-35B-A3B-1bit-VQ-Uncensored-GGUF/resolve/main/install.sh -o qwen4_install.sh
bash qwen4_install.sh          # downloads binaries + 22.07 GiB stack (incl. vision) & starts API (:8000)
bash qwen4_install.sh chat     # interactive CLI chat
```

*For `x86_64` GPUs (`A100` / `L4` / `T4`, etc.) or CPU-only hosts, download weights with `bash install.sh download` (or `bash qwen4_install.sh download`) and build locally (`make cuda-generic` or `make cpu`). Common options: `--engram-dir DIR` (reuse existing local lookup tables), `--endpoint https://hf-mirror.com` (mirror, also auto-switched when `huggingface.co` is unreachable), `--no-cal` (disable ④ over-refusal calibration), and `--no-xet` (plain HTTPS/LFS).*

## Support This Project

If you find running these 1-bit models locally helpful, please consider giving a **Star ⭐** on [GitHub](https://github.com/fodelf/YoungAi), joining our [Discord](https://discord.com/channels/1583324651172659283/1583324652313514146), and leaving a **Like ❤️** on [Hugging Face](https://huggingface.co/wenzhouwu) / [ModelScope](https://modelscope.cn/models/wuwuwenzhou/DeepSeek-V4.1-Flash-1214-1bit-VQ-GGUF)!

---

- **Documentation**: [DeepSeek-V4.1-1214 Technical Details](docs/DEEPSEEK_V41_1214_TECHNICAL.md) · [Qwen4 Technical Details](docs/QWEN4_TECHNICAL.md) · [Over-Refusal Calibration](docs/OVER_REFUSAL_CAL.md) · [Engine & Tiering Notes](docs/TECHNICAL.md) · [Studio & Personal Assistant](docs/PRODUCT.md)
- **Author & License**: Wenzhou Wu (吴文周) · `310066827@qq.com` · Forked from [antirez/ds4](https://github.com/antirez/ds4) · Engine MIT License ([`LICENSE`](LICENSE), [`LICENSE-DeepSeek`](LICENSE-DeepSeek), Qwen4 base weights under `Apache-2.0`)
