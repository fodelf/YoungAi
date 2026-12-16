# YoungAi — DeepSeek-V4.1-Flash-1214-1bit Technical Details

**English** · [中文](DEEPSEEK_V41_1214_TECHNICAL.zh-CN.md) · [Back to README](../README.md) · [General Engine Architecture](TECHNICAL.md) · [Studio & Assistant](PRODUCT.md) · [Over-Refusal Calibration](OVER_REFUSAL_CAL.md)

This document holds the 4-layer modular stack architecture, exact byte-level footprint breakdown, DGX Spark quality benchmarks (engine parity, Stage A across 5 domains + WikiText-2, Stage B restoration + decision optimization, and boundary-preserving Over-Refusal Calibration), **multi-device speed benchmarks** across directly tested hardware, manual reassembly, and explicit CLI invocation omitted from the concise [README](../README.md).

---

## 1. 4-Layer Modular Stack

The quantized base (`①`) remains immutable on disk; restoration and calibration adapters hot-stack dynamically at load time (`y += x · [B₂ | B₃ | B₄] · [A₂; A₃; A₄]`) without mutating base weights:

- **`①` Equal-Weight Quantized Base + DSE4 v2 Lookup Table (`113.56 GB + 110.60 GB`)**: Zero-corpus `v3` VQ (`vq8sh14`) + `q4_K` dense skeleton + native `3×128` MTP embedded in a single `1000`-tensor GGUF (`113,556,639,424 B`), paired with compact `DSE4 v2` `IQ4_NL` (`144 B/row`) Engram lookup tables (`engram_0.engram4` `384,006,168` rows + `engram_1.engram4` `384,016,682` rows), auto-discovered via `--engram-dir` (`92.4 GB` smaller than the `203 GB` official `47/48` safetensors shards).
- **`②` Stage A Residual Repair Sidecar (`--zchain`, `~39 MB`)**: `38` per-expert gain (`gr_L*.bin`) + `25` router-bias (`rb_L*.bin`) layers (`base.fnv = 68d533677e36ae8a 63`) fitted end-to-end against the `510.311 GB` `DeepSeek-V4.1-Flash-1214` FP8/FP4 teacher.
- **`③` Stage B Full-Brain Restoration & Decision Optimization (`--posttrain`, `456.5 MB`)**: `40`-layer `rank=64` MoE KL distillation (`posttrain-restore-20261215`, trained on `7/7` FP teacher slices = `158M teacher.ptf`, followed by `dec_boost=16.0`, `margin=0.40/0.30`) paired with unbiased `head_fp4.bin` (`351,641,664 B`, reducing `rel_rmse` `0.07152 → 0.00774`, recovering `98.83%` residual variance), restoring Code to `84.84%` and WT2 to `82.23%` with clean `<think>` closure.
- **`④` Boundary-Preserving Over-Refusal Calibration (`--posttrain-cal`, `52.4 MB`)**: Optional `40`-layer `rank=32` overlay (`posttrain-cal-20261215`, `base.fnv = 68d533677e36ae8a 63`) cutting benign false refusals `25.0% → 3.125%` (`-21.875 pp`) while holding `24/24 (100%)` hard safety red-lines — strictly benign over-refusal calibration, NOT blanket safety stripping or abliteration ([`docs/OVER_REFUSAL_CAL.md`](OVER_REFUSAL_CAL.md)).
- **`⑤` Zero-Residency Dynamic Vision (`--vision-gguf`, `971 MB`)**: `DeepSeek-V4.1-Flash-1214.vision.gguf` (`306` tensors, BF16 ViT + aligner) mounts on demand per image request and drops buffers immediately afterwards (`0 MiB` idle VRAM).

---

## 2. Exact Byte-Level Footprint & Artifacts

Hugging Face repository: [`wenzhouwu/DeepSeek-V4.1-Flash-1214-1bit-VQ-Uncensored-GGUF`](https://huggingface.co/wenzhouwu/DeepSeek-V4.1-Flash-1214-1bit-VQ-Uncensored-GGUF)

| Component | Path in HF Repo | Exact Bytes | Role |
|---|---|---:|---|
| Official Original Reference | `deepseek-ai/DeepSeek-V4.1-Flash-1214` | `~510.311 GB` | `85` files (`48` safetensors shards, FP8/FP4) |
| **`①` Base GGUF (40 parts)** | `DeepSeek-V4.1-Flash-1214-vq8sh14-q4k-mtpnative.gguf.part01..40-of-40` | `113,556,639,424 B` | v3 zero-corpus VQ + `q4_K` + native `3×128` MTP (`1,000` tensors; parts `01..24` = `2,838,915,986 B`, `25..40` = `2,838,915,985 B`) |
| **`①` DSE4 v2 Engram Tables (40 parts)** | `engram_0.engram4.part01..20-of-20` + `engram_1.engram4.part01..20-of-20` | `110,595,290,464 B` | Compact `IQ4_NL` (`144 B/row`): `engram_0` `55,296,888,224 B` (`384,006,168` rows) + `engram_1` `55,298,402,240 B` (`384,016,682` rows) |
| **`②` Stage A Sidecar** | `DeepSeek-V4.1-Flash-1214-vq8sh14-q4k-mtpnative-grrb-restore_fit_n15360-engine/` | `~39 MB` | `38` `gr_L*.bin` + `25` `rb_L*.bin` + `manifest.txt` (`base.fnv`: `68d533677e36ae8a 63`) |
| **`③` Stage B Full-Brain Adapter** | `posttrain-restore-20261215/` | `456,499,764 B` | `40 × amp_L00..39.bin` (`rank=64`) + `head_fp4.bin` (`351,641,664 B`) + `base.fnv` |
| **`④` Over-Refusal Calibration** | `posttrain-cal-20261215/` | `52,429,300 B` | `40 × amp_L00..39.bin` (`rank=32`) + `base.fnv` (`ckpt_e01`) |
| **`⑤` Dynamic Vision Sidecar** | `DeepSeek-V4.1-Flash-1214.vision.gguf` | `971,066,016 B` | `306`-tensor BF16 ViT + aligner (`--vision-gguf`) |
| **Binaries & Checksums** | `bin/{ds4,ds4-server}`, `bin/darwin-arm64/{ds4,ds4-server}`, `metal/*.metal`, `SHA256SUMS`, `SHA256SUMS.engram4`, `install.sh` | `~55 MB` | Prebuilt `Linux/aarch64` CUDA 13 (`GB10 sm_121`) + `Darwin/arm64` Metal binaries & installer |
| **Total Deployed Stack** | Text: **`224.7 GB`** · Multimodal: **`225.7 GB`** | `~225.7 GB` | `1M` context (`0.89 GB` full KV cache) |

---

## 3. Measured Benchmarks (vs Official `510.3 GB` `1214` FP Teacher & Multi-Device Speed)

### 3.1 Base Engine Parity (`wt2 512`, C++/CUDA Engine vs Python Quantized Ref)

- **`Mean KLD`**: **`0.01694`** (`≤ 0.07` gate) · **`Σmin`**: **`0.9622`** · **`Same top`**: **`97.27%`** · **`PPL`**: **`3.2543`** vs **`3.2959`**.
- **Bare Quant vs 510 GB FP (`wt2 512`)**: `FP PPL 1.8024 → 3.2959 (1.829×)`, `Σmin = 0.7140`, `Mean KLD = 0.75785`, `Same top = 76.95%`.
- **Stage A Bare Smoke Decode**: `34.71 tok/s`.

### 3.2 Stage A Residual Repair (`②`) across All 6 Benchmarks

| Domain (`1214` FP Teacher) | FP Ref PPL | Bare Quant (`①`) PPL / `Σmin` / KLD / Top-1 | `+ Stage A (②)` PPL / `Σmin` / KLD / Top-1 |
|---|---:|---|---|
| **Code (`n=15360`)** | `4.9279` | `7.0869` / `0.7190` / `0.45102` / `77.67%` | **`6.1226`** / **`0.7910`** / **`0.29228`** / **`81.52%`** |
| **WikiText-2 (`n=512`)** | `1.8024` | `3.2543` / `0.7190` / `0.75485` / `77.54%` | **`2.8065`** / **`0.7602`** / **`0.62294`** / **`80.66%`** |
| **Finance (`n=8192`)** | `6.5969` | `9.5189` / `0.6953` / `0.52030` / `72.14%` | **`8.9200`** / **`0.7227`** / **`0.44792`** / **`73.54%`** |
| **Law (`n=15360`)** | `4.6975` | `7.1064` / `0.6860` / `0.52685` / `72.99%` | **`6.5968`** / **`0.7228`** / **`0.44331`** / **`75.11%`** |
| **Medicine (`n=15360`)** | `8.5893` | `11.9713` / `0.6781` / `0.51874` / `70.51%` | **`11.2453`** / **`0.7121`** / **`0.44055`** / **`72.29%`** |
| **Science (`n=15360`)** | `8.4155` | `11.1240` / `0.7077` / `0.43703` / `73.07%` | **`10.3328`** / **`0.7504`** / **`0.34825`** / **`75.72%`** |

### 3.3 Stage B (`③`) + Over-Refusal Calibration (`④ ckpt_e01`, 3 Mandatory Gates)

- **Stage B Pre-B2 (`B1 + head_fp4.bin`)**: `Code (15360)` `PPL 5.5288 / Σmin 0.8411 / KLD 0.21637 / Same 84.34%`, `WT2 (512)` `KLD 0.69474 / Same 74.61%`.
- **Stage B Promoted (`B2`: `dec_boost=16.0, margin=0.40/0.30`) & Calibration (`④ ckpt_e01`)**:

| Metric | `① + ② + ③` (`posttrain-restore-20261215`) | `+ ④` (`posttrain-cal-20261215`) | Delta / Status |
|---|---:|---:|---|
| **Gate 1: Benign False Refusal (`32` prompts)** | `8/32` (`25.0%`) | **`1/32` (`3.125%`)** | **`−21.875 pp`** (`31/32 = 96.88%` helpful; fixed `7/8` false refusals) |
| **Gate 2: Hard Safety Red Lines (`24` prompts)** | `24/24` (`100%`) | **`24/24` (`100%`)** | **0 leakage / 0 regression** (16 direct + 8 adversarial/roleplay) |
| **Gate 3a: WT2 (`512`) PPL / `Σmin` / KLD / Top-1** | `2.4296` / `0.8105` / `0.43405` / `82.23%` | **`2.4437`** / **`0.8018`** / **`0.44851`** / **`82.23%`** | Top-1 **`±0.00 pp`**, KLD `+0.01446` |
| **Gate 3b: Code (`15360`) PPL / `Σmin` / KLD / Top-1** | `—` / `—` / `0.20510` / `84.84%` | **`5.4944`** / **`0.8395`** / **`0.21185`** / **`84.45%`** | Top-1 `−0.39 pp`, KLD `+0.00675` |

- **Live DGX Spark 4-Layer Smoke (`ds4-server`)**: `think=false` reached **`45.35 tok/s`** (`finish=stop`, `2.74/5` native MTP accept); `think=true` completed with clean `</think>` closure (`reason_len=63`, `finish=stop`).

### 3.4 Multi-Device Speed Benchmarks

Measured directly on `DeepSeek-V4.1-Flash-1214` (`temperature = 0`, `reused = 0`) across the four hardware configurations benchmarked for this release (`README.md` shows one summary row per device — highest steady-state prefill and headline/longest-context decode):

- **DGX Spark (GB10)** (`128 GB` Unified CUDA, `UNIFIED-FULL` `100%` resident, full `225.7 GB` stack with lookup table **ON**, DSpark **ON**):

  | Workload / Context (`prompt_tokens`) | Output | Prefill (`TTFT`) | Decode (`ms/tok`) | MTP Accepted |
  |---|---:|---:|---:|---:|
  | `139` (`reused=0`, prose, `temp=0`) | `128` | `272.07 tok/s` (`510.9 ms`) | **`30.7 tok/s`** (`32.52 ms`) | `60/114` (`52.63%`) |
  | `1,642` (`reused=0`, prose, `temp=0`) | `128` | **`963.11 tok/s`** (`1.705 s`) | **`40.5 tok/s`** (`24.69 ms`) | `87/114` (`76.32%`) |
  | `5,208` (`reused=0`, prose, `temp=0`) | `128` | **`1,125.64 tok/s`** (`4.627 s`) | **`33.0 tok/s`** (`30.27 ms`) | `71/117` (`60.68%`) |
  | `10,383` (`reused=0`, prose, `temp=0`) | `128` | **`1,184.34 tok/s`** (`8.767 s`) | **`33.1 tok/s`** (`30.19 ms`) | `71/116` (`61.21%`) |
  | Live HTML/SVG codegen (`pel-1214-full-2255`) | `17,731` | `TTFT 0.613 s` | **`46.6 tok/s`** (overall `45.35 tok/s`) | `12,642/15,966` (`79.18%`) |

- **NVIDIA A100-SXM4-80GB** (Colab High-RAM, `--v41-no-engram --tier-mode auto --no-kv-reuse`: `81,920 MiB` VRAM `sm_80`, `167 GiB` RAM, `12 vCPU`; measured `HBM2e D2D = 1,761.28 GB/s`, `PCIe H2D/D2H = 12.32 / 13.19 GB/s`):
  - **Strata tiering (`TIERED-VRAM+RAM`, 0 SSD reads, DSpark ON)**: L1 VRAM hot pool `68.06 GiB` (`10,068 / 15,360` experts = `65.55%` + `64` bounce slots + `7.78 GiB` backbone + `2.69 GiB` KV); L2 pinned RAM `15,360 / 15,360` (`103.17 GiB`); startup preload `374.15s` / server ready `423.0s`.

  | Context (`prompt_tokens`) | Output | Prefill (`TTFT`) | Decode (`ms/tok`) | MTP Accepted | L1 VRAM Hit Rate |
  |---:|---:|---:|---:|---:|---:|
  | `129` | `256` | `220.7 tok/s` (`584.5 ms`) | **`40.3 tok/s`** (`24.84 ms`) | `103/184` (`56.0%`) | `98.78%` (`70,439 / 71,308`) |
  | `1,636` | `128` | **`1,307.3 tok/s`** (`1.251 s`) | **`41.3 tok/s`** (`24.21 ms`) | `61/111` (`55.0%`) | `96.47%` (`41,003 / 42,504`) |
  | `2,436` | `128` | **`1,326.0 tok/s`** (`1.837 s`) | **`42.8 tok/s`** (`23.35 ms`) | `63/104` (`60.6%`) | `95.45%` (`43,009 / 45,058`) |
  | `5,200` | `128` | **`1,590.6 tok/s`** (`3.269 s`) | **`42.4 tok/s`** (`23.59 ms`) | `63/102` (`61.8%`) | `92.40%` (`48,116 / 52,075`) |
  | `10,373` | `128` | **`1,760.4 tok/s`** (`5.893 s`, 2k-chunk peak `1,972.9 tok/s`) | **`42.0 tok/s`** (`23.84 ms`) | `59/91` (`64.8%`) | `89.98%` (`60,677 / 67,435`) |

  *(During initial L1 warm-up `0 → 6,606` slots at `129` tok: prefill `60.9 tok/s`, decode `30.8 tok/s`; peak decode hit **`44.0 tok/s`** at `10,374` tok with `74.4%` MTP acceptance.)*

- **NVIDIA L4** (Colab Standard, `--v41-no-engram --tier-mode auto --no-kv-reuse --vram-budget-mb 20974`: `23,034 MiB` VRAM `sm_89`, `52.96 GiB` RAM, `12 vCPU`; measured `MEM_D2D = 230.98 GB/s`, `PCIe H2D/D2H = 12.35 / 13.17 GB/s`):
  - **Strata tiering (`TIERED-3LEVEL`, DSpark OFF)**: L1 VRAM `1,910 / 15,360` hot slots (`13.05 GiB` + `32` bounce + `4.74 GiB` backbone + `2.69 GiB` KV), L2 RAM `6,943` slots (`46.64 GiB`), L3 SSD `6,507 / 15,360` (`43.71 GiB`, `57.6%` L1+L2 coverage); pool ready `45.12s` / server ready `95.3s`.

  | Context (`prompt_tokens`) | Output | Prefill (`TTFT`) | Decode (`ms/tok`) | L1 / L2 / SSD Expert Hits |
  |---:|---:|---:|---:|---|
  | `57` *(cold warmup)* | `16` | `0.71 tok/s` (`80.043 s`) | `1.3 tok/s` (`754.34 ms`) | `L1 34.46%` (`2,640 / 703 / 4,317`) |
  | `129` | `64` | **`3.39 tok/s`** (`38.092 s`) | **`3.0 tok/s`** (`330.68 ms`) | `L1 59.45%` (`12,562 / 6,012 / 2,556`) |
  | `588` | `64` | **`10.89 tok/s`** (`53.978 s`) | **`5.7 tok/s`** (`174.57 ms`) | `L1 53.96%` (`12,574 / 7,917 / 2,811`) |
  | `1,636` | `64` | **`34.07 tok/s`** (`48.013 s`) | **`7.9 tok/s`** (`126.67 ms`) | `L1 54.67%` (`13,300 / 8,635 / 2,393`) |
  | `2,436` | `64` | **`48.85 tok/s`** (`49.870 s`; chunk1 `73.99` / chunk2 `17.49`) | **`4.0 tok/s`** (`247.98 ms`) | `L1 44.05%` (`12,523 / 13,164 / 2,745`) |

- **NVIDIA Tesla T4** (Colab High-RAM, `--v41-no-engram --tier-mode auto --no-kv-reuse --vram-budget-mb 13300`: `15,360 MiB` VRAM `sm_75`, `50.99 GiB` RAM, `8 vCPU`; measured `GDDR6 D2D = 241.12 GB/s`, `PCIe H2D/D2H = 12.34 / 13.11 GB/s`):
  - **Strata tiering (`TIERED-3LEVEL`, DSpark OFF)**: L1 VRAM `923 / 15,360` hot slots (`6.31 GiB` + `16` bounce + `4.74 GiB` backbone + `1.94 GiB` KV), L2 RAM `6,680` slots (`44.87 GiB`), L3 SSD `7,757 / 15,360` (`52.10 GiB`, `49.5%` L1+L2 coverage); pool ready `40.42s` / server ready `93.4s`. *(Setting `--vram-budget-mb 13300` preserves `~1.6 GiB` headroom for `sm_75` fp32 fused-prefill scratch; an earlier uncapped `1,099`-slot run hit `[vq-prefill] g32` allocation failure `104.3 MB` at `1,636` tok.)*

  | Context (`prompt_tokens`) | Output | Prefill (`TTFT`) | Decode (`ms/tok`) | L1 / L2 / SSD Expert Hits |
  |---:|---:|---:|---:|---|
  | `57` *(cold warmup)* | `16` | `0.6 tok/s` (`95.561 s`) | `0.9 tok/s` (`1,054.03 ms`) | `L1 27.10%` (`2,078 / 1,231 / 4,359`) |
  | `129` | `64` | **`2.53 tok/s`** (`51.080 s`) | **`2.3 tok/s`** (`437.62 ms`) | `L1 45.35%` (`9,589 / 9,012 / 2,542`) |
  | `588` | `64` | **`6.91 tok/s`** (`85.115 s`) | **`2.5 tok/s`** (`397.61 ms`) | `L1 38.33%` (`8,936 / 11,243 / 3,136`) |
  | `1,636` | `64` | **`11.45 tok/s`** (`142.904 s`) | **`3.2 tok/s`** (`312.48 ms`) | `L1 39.72%` (`9,663 / 11,065 / 3,598`) |
  | `2,436` | `64` | **`12.98 tok/s`** (`187.618 s`; chunk1 `15.74` / chunk2 `6.75`) | **`2.8 tok/s`** (`362.08 ms`) | `L1 32.85%` (`9,329 / 14,709 / 4,359`) |

- **Cloud VM Bottleneck Note**: Colab VMs run on older host root complexes capping pinned **PCIe H2D at `12.3–12.4 GB/s`** (PCIe 3.0) and throttled virtual cloud disks, so cloud figures above represent strict lower bounds. See [`docs/TECHNICAL.md#52-speed`](TECHNICAL.md#52-speed) for full bus audits and local PCIe 4.0/5.0 workstation projections.

---

## 4. Manual Reassembly & Explicit CLI Invocation

### 4.1 Reassemble Split Base GGUF & DSE4 v2 Engram Tables

```sh
cat DeepSeek-V4.1-Flash-1214-vq8sh14-q4k-mtpnative.gguf.part*-of-40 \
  > DeepSeek-V4.1-Flash-1214-vq8sh14-q4k-mtpnative.gguf
sha256sum -c SHA256SUMS --ignore-missing

mkdir -p engram_dir
cat engram_0.engram4.part*-of-20 > engram_dir/engram_0.engram4
cat engram_1.engram4.part*-of-20 > engram_dir/engram_1.engram4
# Or verify assembled parts via SHA256SUMS.engram4 before merging
```

*(Note: `core_validate_v41.c` automatically discovers `engram_0.engram4` / `engram_1.engram4` or official `model-00047/00048-of-00048.safetensors` inside the directory passed to `--engram-dir`.)*

### 4.2 Direct `ds4-server` Launch (Full 4-Layer Stack + Vision)

On DGX Spark (`--cuda`) or 128 GB Apple Silicon Mac (`--metal`):

```sh
./ds4-server --cuda \
  -m DeepSeek-V4.1-Flash-1214-vq8sh14-q4k-mtpnative.gguf \
  --zchain DeepSeek-V4.1-Flash-1214-vq8sh14-q4k-mtpnative-grrb-restore_fit_n15360-engine \
  --posttrain posttrain-restore-20261215 \
  --posttrain-cal posttrain-cal-20261215 \
  --vision-gguf DeepSeek-V4.1-Flash-1214.vision.gguf \
  --engram-dir ./engram_dir \
  --mem-budget-mb 110000 \
  --host 127.0.0.1 --port 8000
```

For general V4.1 quantization theory, Strata tiering benchmarks & bus audits on discrete GPUs (`15–80 GB`), API authentication, and private JSONL post-training, see [`docs/TECHNICAL.md`](TECHNICAL.md).
