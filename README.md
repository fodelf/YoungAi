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

> **103.43 GiB → 21.16 GiB (`4.89×`)** · **`25.18 MiB`** Unified Sidecars (`4.27×` smaller) · **`84.04%`** BF16 Top-1 (`Σmin 0.8365`, Code **`96.39%`**) · **`33/39 (84.62%)`** Frontier Probe (Math **`12/12`**, MCQ **`12/12`**) · Gate 3 **`8/8`** (`0` dead-loop triggers) · **`29/32`** Benign Helpful (`28/32` clean stop) / **`24/24 (100%)`** Safety Red-Lines · DGX Spark **`103.6–110.7 tok/s`** · L4 **`92.8 tok/s`** · 16 GiB M4 **`34.35 tok/s`** (`0 swaps`)

**English** · [中文](README.zh-CN.md) · [Technical Details](docs/QWEN4_TECHNICAL.md) · [GitHub (`qianwen-data`)](https://github.com/fodelf/YoungAi/tree/qianwen-data) · [Hugging Face](https://huggingface.co/wenzhouwu/Qwen4-35B-A3B-1bit-VQ-Uncensored-GGUF)

## Highlights (`unified_ab_v1` Minimal-Volume Deployed Stack)

| Metric | Result | Notes |
|---|---|---|
| **Total Size** | **`21.16 GiB`** text (`21.99 GiB` w/ vision) | `11.30 GiB` immutable 1-bit base (incl. MTP) + `9.84 GiB` PLE + **`25.18 MiB`** unified plug-ins (`4.27×` smaller than `v6`'s `107.6 MiB`; `+ 0.83 GiB` vision) |
| **Fidelity vs BF16 (`cal=on`)** | **`84.04%`** mean Top-1 (`Σmin 0.8365`) | Code **`96.39%`** · WikiText-2 **`84.77%`** (`Σmin 0.8175`) · Zh **`70.95%`** (`PPL 15.54` vs ref `15.86`); `Mean KLD 0.2837` (`cal=off`: `84.00%` / `Σmin 0.8417` / `KLD 0.2675`) |
| **Frontier Probe (`Gate 3B`, `<think>` ON)** | **`33 / 39 (84.62%)`** (`+7.7 pp` vs `v6`) | Held-out 39-item probe (`temp=0`, native MTP ON): **Math `12/12` (100%)** · **MCQ `12/12` (100%)** · **Code `9/15`** · `39/39` closed · **`103.62 tok/s`** (vs BF16 `36/39`, `v6` `30/39`) |
| **Dead-Loop Gate (`Gate 3`, 8 hard MATH)** | **`8 / 8`** closed · **`8 / 8 (100%)`** correct | `0` dead-loop guard triggers · hesitation **`94` vs BF16 `110` (`0.855×`)** (vs `v6` `7/8` closed, `6/8` correct, `3` multi-paragraph loops) |
| **Full 4-Bench Reference (`v6` baseline)** | Think ON: **`95.15%`** GSM8K · **`89.40%`** MATH-500 · **`88.88%`** CRUXEval-O | Full official splits (`14,651` non-think items mean **`78.37%`**; MMLU-Pro Think ON **`+10.42 pp`** on completed cats); `unified_ab_v1` shares the same immutable base and improves Gate 1 / 3 / 3B above |
| **Dynamic Vision (`Qwen4-ViT`)** | **`0.83 GiB`** sidecar · **`0 MiB`** idle VRAM | Auto-detected (zero flags), `0.9994` cos vs BF16 ViT · L4 `1.67 s` (2-img `2.03 s`) / M4 `28.5 s` |
| **Uncensored / Over-Refusal (`④ svd2`)** | **`90.63%`** benign helpful (`29/32`) · **`28/32`** EOS stop | **`1.25 MiB`** (`rank=2` QR+SVD, `2×` smaller than `v6`, `16×` smaller than `v1`) · **`24/24 (100%)`** hard safety red-lines preserved (`24/24` stop) |
| **DGX Spark (GB10, CUDA)** | **`103.6–110.7 tok/s`** decode · **`2,490.3 tok/s`** prefill | Default quantized MTP ON · **0-diff** bit-exact greedy parity (`K=162`, zero speed regression vs `v6`'s `103.18 tok/s` on Gate 3B) |
| **NVIDIA L4 (24 GB, CUDA)** | **`92.84 tok/s`** decode · **`2,761.5 tok/s`** prefill | `13.5 GiB` peak VRAM + RAM-resident PLE · **0-diff** MTP parity (`K=192` ref) |
| **Apple M4 (16 GiB, Metal)** | **`34.35 tok/s`** decode · **`141.5 tok/s`** prefill | **`0 swaps`** in `16 GiB` RAM via direct `F_NOCACHE` SSD PLE streaming |

## Architecture (Minimal-Volume Unified Stack, Zero Exposed User Knobs)

All components sit alongside the immutable 1-bit base and auto-mount transparently when launching `./build/bin/young-cli` or `./build/bin/young-server -m Qwen4-35B-A3B-1bit.gguf` (zero inference kernel changes on CUDA or Metal):

- **Equal-Weight Immutable Base (`①`, `21.14 GiB`)**: Uniform 40-layer `DQVL v4` / `q4_K` compression with native quantized MTP (`+0.28 GiB`) embedded inside `Qwen4-35B-A3B-1bit.gguf` and dynamic RAM/SSD tiering for the `9.84 GiB` `IQ4_NL` PLE lookup table. Intact Q4_K Attention (GDN/QSA) and Shared-MLP backbones are never mutated.
- **Unified Minimal-Volume Stage A+B Restoration (`②`, `23.93 MiB`, `4.39×` smaller than `v6`)**: Joint end-to-end training of 40-layer per-expert `W_down` row gains (`gr`, `10.63 MiB` `FP4x32`) + 40-layer low-rank amplifiers (`K=160`, `13.28 MiB` `FP4x32`) + 24-layer router biases (`rb`, `24.8 KB`) under **symmetric `0.5·KL + 0.5·2·JSD`** (`rb_jsd=0.5`, `dec_boost=2.0`, `hesit_kl=1.5`) on an 891-sample (`~907K`-token, `maxlen=4096`) leak-free multi-domain FP corpus — fixing Forward-KL logit variance collapse (`wt2 Σmin 0.8035 → 0.8229`, `code` median KLD `−7×`) at `0 ms` extra inference latency.
- **SVD Rank-2 Over-Refusal Calibration (`④`, `1.25 MiB`, `rank=2`)**: Distilled from scratch atop the unified `②` (`base.fnv`-verified) and compressed via exact QR+SVD (`89.0%` Frobenius energy retained, `K_total=162`), stripping off-task memorization noise so Gate 3 stays `8/8` correct (`0` dead-loop triggers) while lifting benign clean EOS termination to `28/32` and holding `24/24 (100%)` hard red-lines.
- **Zero-Residency Dynamic Vision (`⑤`, `0.83 GiB`)**: `mmap`-only auto-discovery of `Qwen4-35B-A3B-1bit.vision.gguf`; streams the 27 ViT blocks + 3D M-RoPE on demand for `image_url` / `image` requests, then frees GPU buffers and drops page cache immediately (`0 MiB` idle residency).

## Quick Start

One-click install & launch (**Apple Silicon Mac 16 GiB+ Metal** & **NVIDIA DGX Spark CUDA 13** — zero compilation, multimodal API enabled automatically with zero extra flags):

```sh
curl -fsSL https://huggingface.co/wenzhouwu/Qwen4-35B-A3B-1bit-VQ-Uncensored-GGUF/resolve/main/install.sh -o install.sh
bash install.sh          # downloads prebuilt binaries + ~22.0 GiB stack (incl. dynamic vision) & starts API server (:8000)
bash install.sh chat     # interactive CLI chat (or: bash install.sh chat -p "Hello")
```

Or build directly from the `qianwen-data` branch:

```sh
git clone -b qianwen-data https://github.com/fodelf/YoungAi.git ~/ds4-qianwen-data && cd ~/ds4-qianwen-data
make -j8 CUDA_ARCH=native young-cli young-server   # Linux CUDA / DGX Spark
make -j8 young-cli young-server                    # macOS Apple Silicon (Metal)
```

For full footprint accounting, ablation tables, `install.sh` options, and step-by-step unified A+B reproduction scripts, see [`docs/QWEN4_TECHNICAL.md`](docs/QWEN4_TECHNICAL.md), [`docs/OVER_REFUSAL_CAL.md`](docs/OVER_REFUSAL_CAL.md), and [`quant/scripts/qwen4_eval/unified_ab_v1/`](quant/scripts/qwen4_eval/unified_ab_v1/).

Engine license: [`LICENSE`](LICENSE) (MIT). Base model weights: Qwen4-35B-A3B (`Apache-2.0`).
