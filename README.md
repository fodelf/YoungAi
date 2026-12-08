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
  <b>Run DeepSeek V4.1 Flash locally: 510 GB compressed to a 114.2 GB model + 110.6 GB lookup table (1M context).</b><br>
  Zero-dependency native C engine — full speed on 128 GB unified memory and runnable down to 15–40 GB GPUs.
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

- **Unbiased General Base**: Equal-weight compression without sacrificing marginal abilities for benchmark optics.
- **Modular Plug-Ins**: Keep the base clean; hot-swap domain restoration, low-refusal calibration, and private fine-tuning as lightweight plug-ins.
- **Native & Self-Evolving**: Zero-dependency C engine (CUDA / Metal), on-demand vision, and continuous self-evolving restoration toward the 510 GB original ([Technical Notes](docs/TECHNICAL.md)).

## Key Metrics

| Metric | Value |
|---|---|
| **Footprint** | **`114.2 GB` model + `110.6 GB` lookup table** (`224.8 GB` total vs `510 GB` official) |
| **Fidelity vs Official** | Code **`85.8%`** Top-1 (KL **`0.203`**) · English **`82.2%`** Top-1 (KL **`0.550`**) |
| **Context & Vision** | **1M tokens** (`0.89 GB` full KV cache) · Native vision (loaded on demand) |

![1-bit quants of DeepSeek V4.1 Flash 1017 compared on Unsloth benchmarks](docs/img/quant_compare-en.png)

| Official 510 GB | Before Self-Learning | After 8 Rounds |
|:---:|:---:|:---:|
| ![Official](docs/img/pelican-official.png) | ![Local Oct 27](docs/img/pelican-local.png) | ![Local Oct 30](docs/img/pelican-local-1030.png) |

*Pelican 2D SVG animation · identical prompt and agent loop · [full benchmarks & methodology](docs/TECHNICAL.md#51-quality).*

## Supported Hardware

**Measured Systems** (`temperature = 0`, full `224.8 GB` model + lookup table enabled):

| Device | Hardware | Prefill | Decode | Environment Notes |
|---|---|---:|---:|---|
| **DGX Spark (GB10)** | 128 GB Unified (CUDA) | 1,040–1,070 tok/s | **48.2 tok/s** | Local hardware (full model resident) |
| **Mac Studio (M5 Max)** | 128 GB Unified (Metal) | 627 tok/s | **35–42 tok/s** | Community ([#3](https://github.com/fodelf/YoungAi/pull/3), full model resident) |
| **NVIDIA A100-40GB**<br>*(Colab Constrained)* | 40 GB VRAM + 83.5 GiB RAM | 53.7 tok/s<br>*(no cloud-disk table: **836.7**)* | **22.7 tok/s**<br>*(no cloud-disk table: **28.4**)* | 1.3k–1.9k prompt; measured PCIe 12.3 GB/s + disk ~2,700 IOPS |
| **NVIDIA L4**<br>*(Colab Constrained)* | 22.5 GB VRAM + 53 GiB RAM | 18.2 tok/s | **6.06 tok/s** | 1.3k prompt; measured PCIe Gen3 + disk 0.30 GiB/s |
| **NVIDIA Tesla T4**<br>*(Colab Constrained)* | 15 GB VRAM + 12.7 GiB RAM | 0.50 tok/s | **0.85 tok/s** | 54-tok cold pass; measured disk 0.26 GiB/s |

> [!NOTE]
> The Colab discrete-GPU VMs above run on older Intel Cascade Lake hosts with throttled virtual cloud disks: live measured pinned PCIe H2D bandwidth is capped at **12.28 GB/s** (PCIe 3.0 ×16, half of PCIe 4.0) and cloud-disk reads run at **0.26–0.33 GiB/s** / **~2,700 IOPS** (16–200× slower than local PCIe 4.0 NVMe). The Colab numbers above represent strict lower bounds under constrained cloud virtualization.

**Local Hardware Re-Estimation & Common Workstation Profiles** (full `224.8 GB` + lookup table ON · PCIe 4.0 `26 GB/s` / PCIe 5.0 `52 GB/s` + local Gen4 NVMe `5 GB/s`, `500k+ IOPS` · 1.3k–2k prompt prefill / warm decode):

| Local Workstation Profile | Expert Placement & Disk Footprint | Est. Long Prefill | Est. Warm Decode |
|---|---|---:|---:|
| **NVIDIA A100-40GB** + 83.5G RAM (`PCIe 4.0 + Gen4 NVMe`) | 100% L1+L2 (0 expert SSD reads) | 1,000–1,550 tok/s | **55–68 tok/s** |
| **NVIDIA L4** 22.5G + 53G RAM (`PCIe 4.0 + Gen4 NVMe`) | 58.1% L1+L2 (43 GiB on disk) | 180–280 tok/s | **18–22 tok/s** |
| **NVIDIA Tesla T4** 15G + 12.7G RAM (`PCIe 3.0 + Gen4 NVMe`) | 15.9% L1+L2 (95 GiB on disk) | 60–85 tok/s | **5.5–8 tok/s** |
| **RTX 4060 Ti / 5060 Ti 16G** + 16G RAM (`PCIe 4.0 + Gen4 NVMe`) | ~16% L1+L2 (95 GiB on disk) | 70–100 tok/s | **7.5–11 tok/s** |
| **RTX 4090 24G** + 64G RAM (`PCIe 4.0 + Gen4 NVMe`) | ~70% L1+L2 (30 GiB on disk) | 250–380 tok/s | **28–36 tok/s** |
| **RTX 4090 24G** + 128G RAM (`PCIe 4.0 + Gen4 NVMe`) | 100% L1+L2 (0 expert SSD reads) | 900–1,400 tok/s | **50–62 tok/s** |
| **RTX 5090 32G** + 128G RAM (`PCIe 5.0 + Gen4/5 NVMe`) | 100% L1+L2 (0 expert SSD reads) | 1,600–2,400 tok/s | **95–115 tok/s** |

*Estimates are derived physically from Strata v6's measured byte/latency ledgers scaled to local PCIe and NVMe link bandwidths (not yet directly benchmarked on physical local workstations) · [full benchmarks, bus audit & tiering notes](docs/TECHNICAL.md#52-speed).*

## Over-Refusal Calibration

Optional **52.4 MB** hot-swappable calibration plug-in sharply reduces false refusals on legitimate prompts while keeping **100%** refusal on hard safety red lines:

| Metric (DGX Spark hot-swap) | Baseline | `+ Calibration (52.4 MB)` | Delta |
|---|---:|---:|---:|
| Benign false refusal (32 prompts) | 28.1% | **6.25%** | −21.9 pp *(valid answers 71.9% → **93.75%**)* |
| Hard safety red lines (24 prompts) | 100% | **100%** | 0 regression |
| English / Code Top-1 agreement | 82.2% / 85.8% | **83.2% / 85.4%** | +1.0 / −0.4 pp |

Enable via Studio toggle or `--posttrain-cal`. Strictly benign calibration (not unrestricted); deployers must follow all laws and red-line prohibitions ([details & full terms](docs/OVER_REFUSAL_CAL.md)).

## Personal AI Assistant

![YoungAi Studio autonomous assistant workflow](docs/img/studio-agent-en.png)

- **All-in-One Execution**: Autonomous web research, native Word/PDF/PPT/Excel and narrated MP4 video generation, persistent memory, and scheduled push alerts.
- **Mobile & Local Voice**: Installable mobile web app with native map/share handoff and on-device GPU speech input (51 ms).
- **OS-Level Sandbox**: Every tool runs in an isolated process with automatic credential blocking, approval prompts outside the workspace, and full audit logs.

[Assistant Guide (tools, voice, Cloud Phone disclaimer)](docs/ASSISTANT_GUIDE.md) · [User Guide](https://fodelf.github.io/YoungAi/guide.html)

## On-Device Post-Training

Fine-tune lightweight hot-swappable adapters on local private JSONL data via Studio or CLI without uploading data or altering the base ([guide](docs/TECHNICAL.md#43-the-post-training-file)):

```json
{"messages":[{"role":"user","content":"What was the entry price?"},{"role":"assistant","content":"30.39"}],"context":"…the source document…"}
{"text":"Raw text, trained as-is (continued pretraining)."}
```

<a id="get-started"></a>
## Quick Start

**Studio Workbench (DGX Spark / Linux CUDA)**:

```sh
git clone https://github.com/fodelf/YoungAi.git ~/ds4-main && cd ~/ds4-main
make cuda-spark && ./ds4-train --host 0.0.0.0 --port 8000
```

Open `http://<host>:8000/` → *Models* → *Assistant* (mobile HTTPS setup: [`docs/pwa.md`](docs/pwa.md)).

**Mac (128 GB Apple Silicon)**:

```sh
git clone https://github.com/fodelf/YoungAi.git ~/ds4-main && cd ~/ds4-main && make
bash gguf-tools/scripts/hf_install.sh download --dir ~/youngai
M=~/youngai/model/DeepSeek-V4.1-Flash-1017-vq8sh14-q4k-mtpnative
./ds4-server --metal -m $M.gguf --zchain $M-grrb-restore_fit_n15360-engine \
    --posttrain ~/youngai/model/posttrain-restore-20261208 \
    --engram-dir ~/youngai/deepseek-engram --mem-budget-mb 110000 --port 8000
```

**API One-Command Deploy (OpenAI & Anthropic Compatible)**:

```sh
curl -fsSLO https://huggingface.co/wenzhouwu/YoungAi-DeepSeek-V4.1-Flash-1017/resolve/main/install.sh
bash install.sh                      # restore stack + posttrain-restore-20261208 default (--no-posttrain to skip, --endpoint https://hf-mirror.com for mirror)
```

Prebuilt binaries and plug-in overlays live on [Hugging Face](https://huggingface.co/wenzhouwu/YoungAi-DeepSeek-V4.1-Flash-1017); manual and low-VRAM setup: [Technical Notes §7](docs/TECHNICAL.md#7-running-by-hand).

## Docs & License

[Technical Notes](docs/TECHNICAL.md) · [Assistant Guide](docs/ASSISTANT_GUIDE.md) · [Over-Refusal Calibration](docs/OVER_REFUSAL_CAL.md) · [PWA Guide (ZH)](docs/pwa.md) · [Website User Guide](https://fodelf.github.io/YoungAi/guide.html)

- **Author & Credits**: Wenzhou Wu (吴文周) · `310066827@qq.com` · Forked from [antirez/ds4](https://github.com/antirez/ds4); GGUF layout from [llama.cpp/GGML](https://github.com/ggml-org/llama.cpp); weights from DeepSeek V4.1 Flash (1017).
- **License**: Engine & derived weights under MIT ([`LICENSE`](LICENSE), [`LICENSE-DeepSeek`](LICENSE-DeepSeek)). Optional voice input is **Powered by Moonshine AI** under the Moonshine AI Community License (commercial registration required; terminates above US$1M annual revenue; weights not bundled).
