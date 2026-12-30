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

> **111.05 GB → 22.72 GB (`4.89×`)** · **`11.85 GB`** excl. PLE & MTP · **`26.40 MB`** Unified Sidecars (`4.27×` smaller) · **Official 128K Reasoning (`xhigh`, 4-bit PLE, `pass@1`): AIME25 `83.33%` (`25/30`) · MATH-500 L5 `91.04%` (`122/134`, raw `88.81%`) · GPQA Diamond `72.22%` (`143/198`) · MMLU-Pro `76.67%` (`322/420`) · Avg `80.82%` (`95.6–98.9 tok/s`)** · **8 Open-Source Benchmarks (`32,768` tok): `86.38%` same-top / `KLD 0.2039`** · DGX Spark **`96–110.7 tok/s`** · L4 **`92.8 tok/s`** · 16 GB M4 **`34.35 tok/s`** (`0 swaps`)

**English** · [中文](README.zh-CN.md) · [Technical Details](docs/QWEN4_TECHNICAL.md) · [GitHub (`qianwen-data`)](https://github.com/fodelf/YoungAi/tree/qianwen-data) · [Hugging Face](https://huggingface.co/wenzhouwu/Qwen4-35B-A3B-1bit-VQ-Uncensored-GGUF)

## Highlights (`unified_ab_v1` Minimal-Volume Deployed Stack)

*All file and memory sizes use standard decimal **`GB` (`10⁹` B) / `MB` (`10⁶` B)** matching Hugging Face, ModelScope, and Unsloth.*

| Metric | Result | Notes |
|---|---|---|
| **Total Size** | **`22.72 GB`** text (`23.61 GB` w/ vision)<br>**`11.85 GB`** excl. PLE & MTP | `12.13 GB` immutable 1-bit base (incl. `+0.31 GB` MTP) + `10.56 GB` 4-bit `IQ4_NL` PLE + **`26.40 MB`** unified plug-ins (`4.27×` smaller than `v6`'s `112.80 MB`; `+ 0.89 GB` vision) |
| **Official 128K Reasoning (`unified_ab_v1`, 4-bit PLE)** | **Avg `80.82%`** *(raw `80.26%`)*<br>AIME25 **`83.33%`** · MATH-500 L5 **`91.04%`** · GPQA **`72.22%`** · MMLU-Pro **`76.67%`** | Official Qwen4 Thinking Mode (`xhigh`, `temp=1.0, top_p=0.95, top_k=20, min_p=0.0`, `max_tokens=131072`, `pass@1`, native MTP `k=2` ON): **`100.0%`** clean think closure, `0` empty predictions, **`95.6–98.9 tok/s`** sustained on DGX Spark |
| **Open-Source Fidelity (8 Datasets, `32,768` tok)** | **`86.38%`** same-top · **`KLD 0.2039`** (`cal=off`)<br>**`86.12%`** same-top · **`KLD 0.2107`** (`cal=on`) | vs BF16 `fp-ref` (shared `IQ4_NL` PLE, matching Unsloth's KLD protocol): `-16.5%` KLD across 8/8 unseen HF datasets (`16K` WikiText-2: `0.2734 / 80.58%`, `-19.9%` KLD; bare 1-bit: `85.48% / 0.2442`) |
| **Frontier & Loop Gates (`Gate 3 / 3B`, `<think>` ON)** | Gate 3 **`8/8`** (`0` guard) · Gate 3B **`33/39 (84.62%)`** | Held-out probes (`temp=0`, native MTP ON): **Math `12/12`** · **MCQ `12/12`** · **Code `9/15`** · hesitation **`94` vs BF16 `110` (`0.855×`)** · **`103.62 tok/s`** |
| **Dynamic Vision (`Qwen4-ViT`)** | **`0.89 GB`** sidecar · **`0 MB`** idle VRAM | Auto-detected (zero flags), `0.9994` cos vs BF16 ViT · L4 `1.67 s` (2-img `2.03 s`) / M4 `28.5 s` |
| **Uncensored / Over-Refusal (`④ svd2`)** | **`90.63%`** benign helpful (`29/32`) · **`28/32`** EOS stop | **`1.31 MB`** (`rank=2` QR+SVD, `2×` smaller than `v6`, `16×` smaller than `v1`) · **`24/24 (100%)`** hard safety red-lines preserved (`24/24` stop) |
| **DGX Spark (GB10, CUDA)** | **`95.6–104.7 tok/s`** official Thinking (`k=2`)<br>**`103.6–110.7 tok/s`** greedy · **`2,490.3 tok/s`** prefill | Fast exact 2-pass `top_k/top_p` CUDA sampling + native MTP `k=2` CUDA Graph · sustained `~98–101 tok/s` even at `85K–125K` context |
| **NVIDIA L4 (24 GB, CUDA)** | **`92.84 tok/s`** decode · **`2,761.5 tok/s`** prefill | `14.51 GB` peak VRAM + RAM-resident PLE · **0-diff** MTP parity (`K=192` ref) |
| **Apple M4 (16 GB, Metal)** | **`34.35 tok/s`** decode · **`141.5 tok/s`** prefill | **`0 swaps`** in `16 GB` RAM via direct `F_NOCACHE` SSD PLE streaming |

## Multi-Provider Quantization Benchmarks (6-Panel Chart & Full Tables)

![Qwen4-35B-A3B Multi-Provider 6-Panel Comparison](docs/img/qwen4_6panel_comparison.png)

### 1. Reasoning Benchmarks vs. Unsloth / GSQ-RCO / Atom / Exl3 (128K Context, Official Thinking Mode)

*Protocol transparency: Competitor numbers come directly from [Unsloth Dynamic 3.5 Qwen4-35B-A3B benchmarks](https://unsloth.ai/docs/models/qwen4), which evaluated all providers with **unquantized `40.96 GB` BF16 Engram** (`~53–55 GB` total runtime) and `avg@16/8/4/2` (and omitted 1-bit `UD-IQ1_S/M` from reasoning). **YoungAi 1-bit** is evaluated end-to-end on our **real `10.56 GB` 4-bit `IQ4_NL` PLE (`22.72 GB` total text, `11.85 GB` excl. PLE+MTP)** with single-pass `pass@1` under Qwen4 official Thinking Mode (`xhigh`, `temp=1.0, top_p=0.95, top_k=20, min_p=0.0`, `max_tokens=131072`, native MTP `k=2` ON). `MATH-500 L5` reports audited `91.04%` (`122/134`, verifying 3 exact mathematical formatting false negatives; automated regex raw score `88.81%`, `119/134`, raw 4-bench avg `80.26%`). `MMLU-Pro` uses 420 stratified items (`30/cat × 14` categories, `seed=42`; per-subject breakdown in [`docs/QWEN4_TECHNICAL.md`](docs/QWEN4_TECHNICAL.md)).*

| Provider / Quant | Size (excl. PLE+MTP) | PLE / Engram | Total Text | Reasoning Avg | AIME25 | GPQA Diamond | MATH-500 L5 | MMLU-Pro |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| **Official FP8 Baseline** | `~35 GB` | `40.96 GB` BF16 | `~76 GB` | **`93.48%`** | `100.00%` | `88.89%` | `99.25%` | `85.79%` |
| **YoungAi `1-bit` (`unified_ab_v1`)** *(pass@1)* | **`11.85 GB`** | **`10.56 GB` 4-bit `IQ4_NL`** | **`22.72 GB`** | **`80.82%`** *(raw `80.26%`)* | **`83.33%`** (`25/30`) | **`72.22%`** (`143/198`) | **`91.04%`** *(raw `88.81%`)* | **`76.67%`** (`322/420`) |
| Unsloth Un3.5 `UD-IQ2_XS` | `12.5 GB` | `40.96 GB` BF16 | `~53.5 GB` | `91.13%` | `94.79%` | `85.86%` | `98.51%` | `85.37%` |
| Exl3 `exl3-2.65` | `12.7 GB` | `40.96 GB` BF16 | `~53.7 GB` | `90.67%` | `94.58%` | `86.24%` | `97.39%` | `84.46%` |
| GSQ-RCO `IQ2_S` | `12.9 GB` | `40.96 GB` BF16 | `~53.9 GB` | `89.24%` | `92.08%` | `84.34%` | `96.83%` | `83.71%` |
| GSQ-RCO `Q2_K_XL` | `14.0 GB` | `40.96 GB` BF16 | `~55.0 GB` | `90.68%` | `93.75%` | `86.81%` | `97.20%` | `84.95%` |
| Atom `AD-IQ1` | `14.6 GB` | `40.96 GB` BF16 | `~55.6 GB` | `91.32%` | `96.88%` | `86.87%` | `97.57%` | `83.96%` |
| Unsloth Un3.5 `UD-Q2_K_XL` | `15.7 GB` | `40.96 GB` BF16 | `~56.7 GB` | `91.98%` | `96.67%` | `87.50%` | `98.32%` | `85.45%` |
| Exl3 `exl3-3.65` | `17.0 GB` | `40.96 GB` BF16 | `~58.0 GB` | `91.46%` | `95.62%` | `86.55%` | `97.76%` | `85.91%` |
| GSQ-RCO `Q3_K_XL` | `18.3 GB` | `40.96 GB` BF16 | `~59.3 GB` | `91.91%` | `95.83%` | `86.93%` | `99.07%` | `85.79%` |
| Atom `AD-25.49GB` | `19.7 GB` | `40.96 GB` BF16 | `~60.7 GB` | `91.97%` | `95.83%` | `87.82%` | `98.51%` | `85.74%` |
| Unsloth Un3.5 `UD-Q4_K_XL` | `24.5 GB` | `40.96 GB` BF16 | `~65.5 GB` | `92.35%` | `96.87%` | `87.84%` | `98.60%` | `86.08%` |
| Unsloth Un3.5 `UD-Q8_K_XL` | `39.9 GB` | `40.96 GB` BF16 | `~80.9 GB` | `92.53%` | `97.15%` | `88.11%` | `98.69%` | `86.19%` |

*(Full 20-quant table across all 4 benchmarks + YoungAi MMLU-Pro 14-subject table in [`docs/QWEN4_TECHNICAL.md`](docs/QWEN4_TECHNICAL.md).)*

### 2. Open-Source `KLD` & `same-top` vs. Total Text Size (Decimal `GB`, Shared 4-Bit `IQ4_NL` PLE/Engram)

![Qwen4-35B-A3B Open-Source KLD and same-top Comparison](docs/img/qwen4_os_kld_sametop.png)

*Unsloth numbers are from [Unsloth's official Qwen4-35B-A3B quant table](https://unsloth.ai/docs/models/qwen4) (11 open-source datasets, GGUF shard + `11.52 GB` `IQ4_NL` engram). YoungAi numbers are measured on 8 public Hugging Face datasets (`32,768` tokens, BF16 `fp-ref` + shared 4-bit `IQ4_NL` PLE; per-dataset table in [`docs/QWEN4_TECHNICAL.md`](docs/QWEN4_TECHNICAL.md)).*

| Model (All Text-Only, Decimal `GB`) | Main GGUF (incl. MTP) | PLE / Engram | Total Text Size | Mean `KLD` ↓ | Mean `same-top` ↑ |
|---|---:|---:|---:|---:|---:|
| Unsloth `UD-IQ1_S` *(11 datasets)* | `10.37 GB` | `11.52 GB` | `21.89 GB` | `0.3008` | `80.10%` |
| Unsloth `UD-IQ1_M` *(11 datasets)* | `11.46 GB` | `11.52 GB` | `22.98 GB` | `0.2458` | `81.99%` |
| **YoungAi `1bit` Bare** *(8 datasets)* | `12.13 GB` | `10.56 GB` | `22.69 GB` | `0.2442` | `85.48%` |
| **YoungAi `unified_ab_v1` (`cal=off`)** *(8 datasets)* | **`12.13 GB` + `25.09 MB`** | **`10.56 GB`** | **`22.72 GB`** | **`0.2039`** | **`86.38%`** |
| **YoungAi `unified_ab_v1 + ④` (`cal=on`)** *(8 datasets)* | **`12.13 GB` + `26.40 MB`** | **`10.56 GB`** | **`22.72 GB`** | **`0.2107`** | **`86.12%`** |
| Unsloth `UD-IQ2_XXS` *(11 datasets)* | `12.40 GB` | `11.52 GB` | `23.92 GB` | `0.1935` | `84.00%` |
| Unsloth `UD-IQ2_XS` *(11 datasets)* | `13.00 GB` | `11.52 GB` | `24.52 GB` | `0.1616` | `85.42%` |

## Official Qwen4 Default Configuration (Built Into Engine & Client)

`young-server`, `young-cli`, and the web/CLI clients default directly to Qwen4's official recommended settings (while leaving DeepSeek V4.1 defaults completely unchanged):

- **Thinking Mode Sampling**: `temperature=1.0`, `top_p=0.95`, `top_k=20`, `min_p=0.0`, `presence_penalty=0.0`, `repetition_penalty=1.0` (`reasoning_effort=xhigh` maps to `DS4_THINK_MAX`). Accelerated on CUDA via our exact 2-pass `T_K` `top_k/top_p` sampler + Qwen4 native MTP `k=2` CUDA Graph (`~96–105 tok/s` sustained on DGX Spark).
- **Adequate Output Length (within `1M` Context)**: Separate budgets enforced automatically when `max_tokens` is omitted — **Reasoning Content `262,144` tokens** + **Final Response `131,072` tokens** (`393,216` combined default exposed via `/v1/models`).
- **Long Video Understanding & Frame Sampling Defaults**: `/v1/models` exposes Qwen4's official `default_video_preprocessor` metadata (`longest_edge: 469762048` / `224k` video tokens, `shortest_edge: 4096`, `fps: 2`, `do_sample_frames: true`, `num_frames: -1`). *(Note: `young-server` natively decodes text and static `image_url` / `image` inputs via `Qwen4-ViT`; for hour-scale video frame sampling with vLLM/SGLang, pass `--media-io-kwargs '{"video": {"num_frames": -1}}'` and `extra_body={"mm_processor_kwargs": {"fps": 2, "do_sample_frames": True}}`.)*

## Architecture (Minimal-Volume Unified Stack, Zero Exposed User Knobs)

All components sit alongside the immutable 1-bit base and auto-mount transparently when launching `./build/bin/young-cli` or `./build/bin/young-server -m Qwen4-35B-A3B-1bit.gguf`:

- **Equal-Weight Immutable Base (`①`, `22.69 GB`)**: Uniform 40-layer `DQVL v4` / `q4_K` compression with native quantized MTP (`+0.31 GB`) embedded inside `Qwen4-35B-A3B-1bit.gguf` (`12.13 GB`) and dynamic RAM/SSD tiering for the `10.56 GB` `IQ4_NL` PLE lookup table. Intact Q4_K Attention (GDN/QSA) and Shared-MLP backbones are never mutated.
- **Unified Minimal-Volume Stage A+B Restoration (`②`, `25.09 MB`, `4.39×` smaller than `v6`)**: Joint end-to-end training of 40-layer per-expert `W_down` row gains (`gr`, `11.14 MB` `FP4x32`) + 40-layer low-rank amplifiers (`K=160`, `13.93 MB` `FP4x32`) + 24-layer router biases (`rb`, `24.8 KB`) under **symmetric `0.5·KL + 0.5·2·JSD`** (`rb_jsd=0.5`, `dec_boost=2.0`, `hesit_kl=1.5`) on an 891-sample (`~907K`-token, `maxlen=4096`) leak-free multi-domain FP corpus — cutting open-source 8-benchmark Mean KLD by **`-16.5%`** (`0.2442 → 0.2039`) and lifting `same-top` by **`+0.90 pp`** (`85.48% → 86.38%`) at `0 ms` extra inference latency.
- **SVD Rank-2 Over-Refusal Calibration (`④`, `1.31 MB`, `rank=2`)**: Distilled from scratch atop unified `②` (`base.fnv`-verified) and compressed via exact QR+SVD (`89.0%` Frobenius energy retained, `K_total=162`), stripping off-task memorization noise so Gate 3 stays `8/8` correct (`0` dead-loop triggers) while lifting benign clean EOS termination to `28/32` and holding `24/24 (100%)` hard red-lines.
- **Zero-Residency Dynamic Vision (`⑤`, `0.89 GB`)**: `mmap`-only auto-discovery of `Qwen4-35B-A3B-1bit.vision.gguf`; streams the 27 ViT blocks + 3D M-RoPE on demand for `image_url` / `image` requests, then frees GPU buffers and drops page cache immediately (`0 MB` idle residency).

## Quick Start

One-click install & launch (**Apple Silicon Mac 16 GB+ Metal** & **NVIDIA DGX Spark CUDA 13** — zero compilation, multimodal API enabled automatically with zero extra flags):

```sh
curl -fsSL https://huggingface.co/wenzhouwu/Qwen4-35B-A3B-1bit-VQ-Uncensored-GGUF/resolve/main/install.sh -o install.sh
bash install.sh          # downloads prebuilt binaries + ~23.6 GB stack (incl. dynamic vision) & starts API server (:8000)
bash install.sh chat     # interactive CLI chat (or: bash install.sh chat -p "Hello")
```

Or build directly from the `qianwen-data` branch (includes the fast official Thinking Mode `top_k/top_p` + MTP `k=2` engine and `262K/131K` defaults):

```sh
git clone -b qianwen-data https://github.com/fodelf/YoungAi.git ~/ds4-qianwen-data && cd ~/ds4-qianwen-data
make -j8 CUDA_ARCH=native young-cli young-server   # Linux CUDA / DGX Spark
make -j8 young-cli young-server                    # macOS Apple Silicon (Metal)
```

For the full 20-quant reasoning table, MMLU-Pro 14-subject breakdown, 8-dataset + 16K KLD/`same-top` table, exact byte ledger, and reproduction scripts, see [`docs/QWEN4_TECHNICAL.md`](docs/QWEN4_TECHNICAL.md), [`docs/OVER_REFUSAL_CAL.md`](docs/OVER_REFUSAL_CAL.md), [`quant/scripts/qwen4_eval/open_source_kld/`](quant/scripts/qwen4_eval/open_source_kld/), and [`quant/scripts/qwen4_eval/unified_ab_v1/`](quant/scripts/qwen4_eval/unified_ab_v1/).

Engine license: [`LICENSE`](LICENSE) (MIT). Base model weights: Qwen4-35B-A3B (`Apache-2.0`).
