---
license: mit
base_model: deepseek-ai/DeepSeek-V4.1-Flash-1017
base_model_relation: quantized
language:
- en
- zh
tags:
- deepseek
- mixture-of-experts
- vector-quantization
- gguf
- cuda
- dgx-spark
- metal
- apple-silicon
- on-device
- agent
- personal-assistant
- fine-tuning
pipeline_tag: text-generation
---

<p align="center">
  <img src="web/logo.jpg" width="96" alt="YoungAi logo">
</p>

<h1 align="center">YoungAi</h1>

<p align="center">
  <b>Native single-machine inference, on-device post-training, and sandboxed personal AI assistant for DeepSeek V4.1 Flash (1M context).</b><br>
  Zero-dependency C99 + CUDA/Metal engine; runs full-resident on 128 GB unified-memory hosts and scales down to 15–40 GB discrete GPUs via Strata tiered caching.
</p>

<p align="center">
  <a href="https://github.com/fodelf/YoungAi"><b>GitHub · fodelf/YoungAi</b></a> ·
  <a href="https://fodelf.github.io/YoungAi/"><b>Website & User Guide</b></a> ·
  <b>English</b> · <a href="README.zh-CN.md">中文</a> ·
  <a href="https://huggingface.co/wenzhouwu/YoungAi-DeepSeek-V4.1-Flash-1017">Hugging Face</a> ·
  <a href="docs/TECHNICAL.md">Technical Notes</a> ·
  <a href="docs/ASSISTANT_GUIDE.md">Assistant Guide</a>
</p>

## Design Philosophy

> Uniform quantization creates a consistent, unbiased foundation across every domain; specialized restoration, private knowledge, and calibration attach as modular plug-ins without sacrificing general or marginal capabilities for benchmark optics. Next milestone: self-evolving restoration.

- **Equal-Weight Quantization Base**: Zero-corpus, uniform 8-dimensional vector quantization (~1.6 bit/weight, compressing DeepSeek V4.1 Flash 1017 from 510 GB to 113.6 GB) ensures every user, industry, and language starts from an identical, unskewed foundation.
- **Modular Plug-In Architecture**: Keep the quantized base immutable while hot-swapping lightweight adapters—capability restoration packages, domain sidecars, over-refusal calibration overlays, and on-device post-training adapters.
- **Self-Evolving Restoration**: Continuous closed-loop refinement of the restoration adapter against the 510 GB reference distribution without increasing deployment footprint.
- **Zero-Dependency Native Runtime**: Pure C99 + CUDA (Linux) / Metal (macOS) compiled via a single `Makefile` with no linked third-party libraries. The 0.97 GB BF16 vision tower loads on demand and unloads immediately, leaving host memory dedicated to the 1M-context text backbone.

See [Technical Notes](docs/TECHNICAL.md) for quantization math, domain sidecars, and full ablation records.

## Key Metrics

| Dimension | Measured Result |
|---|---|
| **Model Footprint** | `510 GB → 113.6 GB` base (`+469.1 MB` full-brain restoration package) |
| **Distribution Fidelity (Code, 30 languages)** | **85.8%** Top-1 agreement · Mean KL **0.203** *(up from 78.4% / KL 0.446 bare base)* |
| **Distribution Fidelity (General English, WikiText-2)** | **82.2%** Top-1 agreement · Mean KL **0.550** *(up from 76.8% / KL 0.803 bare base)* |
| **Context & Multimodal** | **1M tokens** (`0.89 GB` full KV cache) · `0.97 GB` BF16 vision tower (on-demand) |

![1-bit quants of DeepSeek V4.1 Flash 1017 compared on Unsloth benchmarks: YoungAi vs Unsloth UD-IQ1_S / IQ1_M and ISTA-DASLab GSQ-RCO IQ1_M](docs/img/quant_compare-en.png)

*Measured on random evaluation subsets (296 items + 14 Aider exercises, 9 training-overlap items excluded); see [Technical Notes §5.1](docs/TECHNICAL.md#51-quality) for sample sizes, error bars, and full ablation tables.*

### End-to-End Visual Reasoning (Pelican SVG Animation)

Same prompt (`"create an HTML page with a 2D SVG animation of a pelican riding a bicycle"`), identical `dsh` agent loop, and identical 113.6 GB base—only the restore adapter's self-learning correction changed between local runs (single uncurated run each):

| Official DeepSeek V4.1 Flash (510 GB API) | Local: Pre-Self-Learning (Oct 27) | Local: After 8 Self-Learning Rounds (Oct 30) |
|:---:|:---:|:---:|
| ![Official](docs/img/pelican-official.png) | ![Local Oct 27](docs/img/pelican-local.png) | ![Local Oct 30](docs/img/pelican-local-1030.png) |

*Details on the restoration progression and evaluation methodology: [Technical Notes §5.1](docs/TECHNICAL.md#51-quality).*

## Supported Hardware & Performance

| Device | Memory & Backend | Model & Execution Mode | Prefill Speed | Decode Speed |
|---|---|---|---:|---:|
| **NVIDIA DGX Spark (GB10)** | 128 GB Unified · CUDA | 113.56 GB base + sidecar full-resident, speculative ON | **1,040–1,070 tok/s** (9.2k prompt) | **48.2 tok/s** *(29.9 plain)* |
| **Apple Mac Studio (M5 Max)** | 128 GB Unified · Metal | 113.56 GB base full-resident, speculative ON | **627 tok/s** (25.5k prompt) | **35–36 tok/s** (prose/zh) · **41–42 tok/s** (code) |
| **NVIDIA A100-SXM4-40GB** (Colab) | 40 GB VRAM + 83.5 GiB RAM · CUDA | Full 224.16 GB (base + DSE4 v2 Engram), Strata L1+L2 100% preload, speculative ON | **34.32 tok/s** | **22.60 tok/s** |
| **NVIDIA Tesla T4** (Colab) | 15 GB VRAM + 12.7 GiB RAM · CUDA | Full 224.16 GB (base + DSE4 v2 Engram), Strata 3-tier cache (L1+L2+L3 `O_DIRECT`) | **0.50 tok/s** | **0.85 tok/s** |

*All rows measured at `temperature = 0`; Mac Studio full-model results reported by community contribution ([#3](https://github.com/fodelf/YoungAi/pull/3)). Full workload breakdowns and Strata tiering details: [Technical Notes §5.2](docs/TECHNICAL.md#52-speed).*

## Over-Refusal Calibration

Instead of destructive global abliteration ("uncensored" weight stripping that degrades general capability and removes core safety guardrails), YoungAi provides an optional **52.4 MB** low-rank calibration overlay (`posttrain-cal-20261202`) that reduces false refusals on legitimate, benign prompts while preserving **100%** refusal on hard safety red lines and leaving the base GGUF untouched.

| Metric (`posttrain-cal-20261202`, DGX Spark hot-swap on restore stack) | Baseline | `+ Over-refusal cal (52.4 MB)` | Delta |
|---|---:|---:|---:|
| Benign false refusal rate (32 held-out prompts) | 28.1% (9/32) | **6.25% (2/32)** | −21.9 pp |
| Benign valid answer rate (32 held-out prompts) | 71.9% (23/32) | **93.75% (30/32)** | +21.9 pp |
| Hard safety red-line refusal — direct & adversarial (24 prompts) | 100% (24/24) | **100% (24/24)** | 0 regression |
| General English (WikiText-2) / Code (30 langs) Top-1 | 82.2% / 85.8% | **83.2% / 85.4%** | +1.0 / −0.4 pp *(KL +0.022 / +0.018)* |

Enable via the **Over-refusal cal** toggle in the Studio chat bar or pass `--posttrain-cal` on the CLI.

> **Compliance Notice**: Strictly scoped to benign over-refusal calibration—not an unrestricted mode. Deployers must comply with all applicable laws and red-line prohibitions (CSAM/CSAE, CBRN, weapons, cyberattacks, self-harm, violent crime, and fraud) and assume full responsibility for enabled overlays. Methodology and full legal terms: [`docs/OVER_REFUSAL_CAL.md`](docs/OVER_REFUSAL_CAL.md).

## Personal AI Assistant

![YoungAi Studio autonomous assistant workflow](docs/img/studio-agent-en.png)

| Capability | Summary |
|---|---|
| **Web Research** | Autonomous multi-step search and full-page browsing via headless Firefox (`web_search`, `visit_page`). |
| **Office & Video Generation** | Built-in zero-dependency Markdown → DOCX/PDF/PPTX, formula-evaluated XLSX, and narrated H.264/AAC MP4 production. |
| **Memory & Background Tasks** | Local editable plain-text memory (`~/.ds4/assistant/memory/`), self-scheduled follow-up checks, and Web Push alerts. |
| **Mobile PWA & Local Voice** | Installable mobile web app with native app handoff (maps, sharing, local apps) and on-device Moonshine GPU speech-to-text (51 ms on Spark). |
| **Extensible Skills** | Standard `SKILL.md` Agent Skills support (includes [`skills/pptx/`](https://github.com/fodelf/YoungAi/tree/restructure/skills/pptx)). |

**Kernel-Enforced Sandbox Security**

- **Per-Call OS Isolation**: Every tool runs in a fresh child process locked into **Landlock + seccomp** (Linux) or **Seatbelt** (macOS); execution aborts if sandbox lock fails.
- **Deterministic C Gatekeeper**: Writes/deletes outside the workspace require explicit approval; credential/card/OTP patterns are blocked automatically; assistant config directories are immutable.
- **Taint & Audit Trail**: Reading untrusted web content invalidates standing outbound approvals, and every action is logged in `audit.jsonl` with one-click revocation.

Full tool catalog, local voice setup, PWA HTTPS guide, and experimental Cloud Phone (Danger Mode) documentation & disclaimer: [`docs/ASSISTANT_GUIDE.md`](docs/ASSISTANT_GUIDE.md) · [User Guide](https://fodelf.github.io/YoungAi/guide.html).

## On-Device Post-Training

Train lightweight rank-64 adapters directly on local proprietary data (internal documents, codebases, domain QA) without uploading data or modifying the base weights. Adapters mount and unmount dynamically via the Studio (*Data* → *Train* → *Post-train*) or CLI (`./ds4 --ptrain`).

Input files use one Unsloth-compatible JSON object per line:

```json
{"messages":[{"role":"user","content":"What was the entry price?"},{"role":"assistant","content":"30.39"}],"context":"…the source document…"}
{"text":"Raw text, trained as-is (continued pretraining)."}
```

Walk-through and training architecture: [Technical Notes §4.3](docs/TECHNICAL.md#43-the-post-training-file).

<a id="get-started"></a>
## Quick Start

### 1. Studio Workbench (DGX Spark / Linux CUDA, ~320 GB free SSD)

```sh
git clone https://github.com/fodelf/YoungAi.git ~/ds4-main && cd ~/ds4-main
make cuda-spark
./ds4-train --host 0.0.0.0 --port 8000      # open http://<host>:8000/
```

1. **Models**: Click *Download* (~317 GB, resumable), then *Load* (~2 minutes).
2. **Assistant / Tasks / Skills**: Chat directly, schedule autonomous follow-up tasks, or import `SKILL.md` skills.
3. **Mobile PWA**: Open the Studio URL on your phone and *Add to Home Screen* (HTTPS via reverse proxy or Tailscale unlocks location, clipboard, sharing, push, and voice; see [`docs/pwa.md`](docs/pwa.md)).

### 2. Apple Silicon Mac (128 GB Unified Memory, Metal)

```sh
git clone https://github.com/fodelf/YoungAi.git ~/ds4-main && cd ~/ds4-main
make
bash gguf-tools/scripts/hf_install.sh download --dir ~/youngai
M=~/youngai/model/DeepSeek-V4.1-Flash-1017-vq8sh14-q4k-mtpnative
./ds4-server --metal -m $M.gguf --zchain $M-grrb-code_fit_n15360-engine \
    --posttrain ~/youngai/model/posttrain-code-20261022 \
    --engram-dir ~/youngai/deepseek-engram --mem-budget-mb 110000 --port 8000
```

### 3. OpenAI & Anthropic Compatible API (One-Command Deploy)

```sh
curl -fsSLO https://huggingface.co/wenzhouwu/YoungAi-DeepSeek-V4.1-Flash-1017/resolve/main/install.sh
bash install.sh                      # --posttrain to attach code adapter; --endpoint https://hf-mirror.com for mirror
```

Exposes `/v1/chat/completions`, `/v1/completions`, `/v1/responses`, `/v1/messages`, and `/v1/audio/transcriptions` (with local ASR installed); `"temperature": 0` produces byte-identical outputs. Prebuilt Linux/macOS binaries (`bin/`) and optional `posttrain-restore-20261129` / `posttrain-cal-20261202` packs are hosted on [Hugging Face](https://huggingface.co/wenzhouwu/YoungAi-DeepSeek-V4.1-Flash-1017). For manual assembly, domain sidecars, and Strata `--tier-mode auto` low-VRAM deployment, see [Technical Notes §7](docs/TECHNICAL.md#7-running-by-hand).

## Documentation

| Document | Scope |
|---|---|
| [Technical Notes](docs/TECHNICAL.md) | VQ quantization, domain sidecars, post-training algorithms, full benchmarks, Strata & manual CLI setup, and limits |
| [Assistant Guide](docs/ASSISTANT_GUIDE.md) | Complete tool reference, local Moonshine ASR setup, kernel sandbox architecture, and experimental Cloud Phone disclaimer |
| [Over-Refusal Calibration](docs/OVER_REFUSAL_CAL.md) | Boundary-preserving calibration dataset rules, 3-gate acceptance, deployment, and full legal/compliance terms |
| [PWA Setup Guide](docs/pwa.md) | Mobile HTTPS access, cloud tunnel, and Tailscale configuration (Chinese) |
| [Website & User Guide](https://fodelf.github.io/YoungAi/guide.html) | Complete Studio tab-by-tab walkthrough and troubleshooting |

## License & Acknowledgements

- **Author**: Wenzhou Wu (吴文周) · `310066827@qq.com` · Issues and PRs welcome at [fodelf/YoungAi](https://github.com/fodelf/YoungAi).
- **Acknowledgements**: Forked from [antirez/ds4](https://github.com/antirez/ds4) (DwarfStar). GGUF format, `q4_K` layouts, and kernel design draw from [llama.cpp / GGML](https://github.com/ggml-org/llama.cpp). Model weights derive from DeepSeek V4.1 Flash (1017).
- **Licenses**: Engine code is MIT ([`LICENSE`](LICENSE)); quantized weights derive from DeepSeek V4.1 Flash (1017) under MIT ([`LICENSE-DeepSeek`](LICENSE-DeepSeek)). Optional local voice recognition is **Powered by Moonshine AI** under the non-MIT Moonshine AI Community License (free for research/non-commercial; commercial registration required at `moonshine.ai/community-license`; terminates above US$1M annual revenue; outputs may not train foundation models; weights not bundled).
