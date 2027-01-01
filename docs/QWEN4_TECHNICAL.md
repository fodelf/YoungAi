# YoungAi — Qwen4-35B-A3B-1bit Technical Details

**English** · [中文](QWEN4_TECHNICAL.zh-CN.md) · [Back to README](../README.md) · [GitHub (`qianwen-data`)](https://github.com/fodelf/YoungAi/tree/qianwen-data) · [Hugging Face (`v2-base`)](https://huggingface.co/wenzhouwu/Qwen4-35B-A3B-1bit-VQ-Uncensored-GGUF/tree/main/v2-base) · [ModelScope (`v2-base`)](https://modelscope.cn/models/wuwuwenzhou/Qwen4-35B-A3B-1bit-VQ-GGUF/files)

This document holds the full architecture breakdown of the Gate-1 equal-weight base and single-file `Q4RS` v3.1 sidecar, exact byte & SHA-256 ledger, DGX Spark / NVIDIA L4 / Apple M4 throughput tables, complete 8-dataset open-source KLD/`same-top`/`p99` breakdown, 20-quant multi-provider 128K reasoning table, runtime flags, and reproduction commands.

## 1. Equal-Weight Gate-1 Quantization + Single-File `Q4RS` v3.1 Plug-In

- **Gate-1 Equal-Weight Immutable Base (`①`, `22.69 GB` incl. MTP, exact `+0 MB` growth)**: Compresses all 40 layers and 256 routed experts uniformly without sacrificing tail domains:
  - **Routed MoE (`DQVL v4` · `lloyd_ls_optnc`)**: At identical byte size (`12,133,591,328` bytes, `+0` B growth), upgrades all 40 layers × 256 experts with **Lloyd-Max codebook refinement + per-row least-squares optimal scaling + optimal codebook allocation**, driving bare 8-dataset Mean KLD down to **`0.1858`** and bare `same-top` up to **`86.84%`**.
  - **Dense Skeleton (`q4_K`)**: Attention (QSA) / linear-attention (GDN) projections, shared experts, embeddings, and `lm_head` remain intact `q4_K`; norms/routers/SSM params stay in F32/BF16.
  - **Native Quantized MTP (`mtp.0`, `+0.31 GB`, ON by default)**: Embedded directly inside the single `.gguf` (`DQVL v4` `nc=1024 dim=4` experts + `q4_K` projections) with adaptive confidence gating (`K=2, p≥0.65`), CUDA Graph verify/draft capture, and ping-pong GDN rollback.
  - **PLE Lookup Table (`DSE4 v3`)**: 20.48B n-gram parameters packed with `IQ4_NL` (`block=128`, `66 B/row`, `0.99584` cosine similarity). The dynamic tier planner (`ds4_tier_plan_solve`) automatically streams the `10.56 GB` PLE table directly from SSD (`F_NOCACHE` / `O_DIRECT`) on 16 GB unified-memory hosts and maps it into RAM when capacity permits.
- **Single-File `Q4RS` v3.1 Restoration Sidecar (`②`, `38.31 MB` `FP4x32`)**: Leaves the quantized base (`①`) and intact `q4_K` Attention + Shared-MLP backbones immutable on disk; consolidates 5 complementary continuous restoration modules into ONE single `.q4rs.bin` file (`v2-base/Qwen4-35B-A3B-1bit-q4rs-v31.q4rs.bin`, auto-discovered locally as `Qwen4-35B-A3B-1bit-restore.q4rs.bin`), executing inside a full `1,211`-node CUDA Graph (`1,021` PDL edges, `0` fallbacks) and native Apple Silicon Metal kernels:
  1. **Non-uniform MoE low-rank amplifiers (`q4_opt`)**: Allocates rank by layer error density (`L0–9 K=64`, `L10–17 K=128`, `L18–35 K=224`, `L36–39 K=128`).
  2. **Input-dependent routed modulation `S[256][K]`**: `T[t,k] *= 1 + Σ_j rw[t,j] · S[sel[t,j], k]` (`S rms = 0.0495`), modulating low-rank bases dynamically per active routed experts.
  3. **40-layer per-expert `W_down` row gains `gr[256][2048]`**: Jointly trained end-to-end (`wd=0.5`, `lr=2.5e-3`, clamp `[0.65, 1.45]`, `gr-1 rms = 0.0335`).
  4. **40-layer Attention / GDN output LoRA (`4096 → 96 → 2048`)**: Restores contextual attention/GDN mixing outputs across all 40 layers.
  5. **Final exit residual `exit_amp` (`dg[2048]` + LoRA `K=128`)**: Applied directly before `lm_head` (`xn = xn*(1+dg) + (xn·B_eᵀ)·A_e`) to sharpen full-vocabulary logit boundaries.
  - **Training Objective & 6-Module Ablation**: Trained end-to-end on `3,809` multi-domain sequences (`4.55M` unique tokens, `maxlen=4096`) with **40-layer `RTK1` `Router-KL` (`w=0.20`) + `KL/JSD` (`rb_jsd=0.10`) + `Top-1 Margin` (`0.25, p1=0.15, gap=0.80`) + decision/hesitation weighting (`dec_boost=2.0`, `hesit_kl=1.5`)**. Controlled 6-module ablation verified all 5 continuous modules improve both held-out KLD and `same-top`, whereas explicit discrete router residual `rt_amp` (`1.57 MB`) overfit unseen expert routing (`-0.47 pp`) and was cleanly stripped while retaining smooth 40-layer `Router-KL` supervision.

## 2. Exact Byte & SHA-256 Ledger

All sizes below use standard decimal **`GB` (`10⁹` bytes) / `MB` (`10⁶` bytes)** matching Hugging Face, ModelScope, and Unsloth.

| Component / Configuration | Exact Bytes | Size (GB / MB) | Structure & SHA-256 Verification |
|---|---:|---:|---|
| HF Checkpoint (`safetensors`, 33 shards incl. vision) | `113,646,722,552` | `113.65 GB` | Original BF16 weights + 128 PLE shards |
| HF Text Reference (`fp-ref` + BF16 PLE) | `111,053,902,400` | `111.05 GB` | `70.09 GB` text backbone/MoE + `40.96 GB` PLE |
| **`①` Gate-1 Quantized Model (`v2-base/Qwen4-35B-A3B-1bit.gguf`, incl. MTP)** | `12,133,591,328` | **`12.13 GB`** | `975` tensors: `DQVL v4 (lloyd_ls_optnc)` + `q4_K` + native MTP (`+0.31 GB`); SHA-256: `123f00b6b20009cdc409c9d116990f062f4010e6178ca0da4086f2e66591c337` |
| **`①` PLE Table (`Qwen4-35B-A3B-ple-iq4nl128.engram4`)** | `10,560,236,576` | **`10.56 GB`** | `DSE4 v3` `IQ4_NL blk=128` (`20.48B` params, `66 B/row`) |
| **`②` Single-File `Q4RS` v3.1 Sidecar (`v2-base/Qwen4-35B-A3B-1bit-q4rs-v31.q4rs.bin`)** | `38,307,816` | **`38.31 MB`** | `Q4RS v2 FP4x32` (MoE amp + `S` + `gr` + Attn LoRA + `exit_amp`); SHA-256: `c09291183e0b9001638f5137e9ba3e98c3fe21fa4a0b7d1453c37a12592e4a0c` |
| **Total 1-bit Text Deployed (`① + ②`)** | **`22,732,135,720`** | **`22.73 GB`** | **`4.89×`** vs FP text weights (**`11.87 GB`** excl. PLE & MTP) |
| **`⑤` Dynamic Vision Sidecar (`Qwen4-35B-A3B-1bit.vision.gguf`)** | `893,975,008` | **`0.89 GB`** | `333` tensors (`27`-block BF16 ViT + F32 norms/biases; `mmap`-only zero idle residency) |
| **Full Multimodal Stack (`① + ② + ⑤`)** | **`23,626,110,728`** | **`23.63 GB`** | **`4.81×`** vs full HF checkpoint (`113.65 GB`) |

- **Memory Residency Split**: The `12.13 GB` `.gguf` payload (`9.69 GB` routed VQ experts + `2.14 GB` dense backbone/embed/head/HC + `0.31 GB` MTP) + `38.31 MB` `Q4RS` v3.1 sidecar fits inside a 16 GB Mac's `12.71 GB` Metal working set, while the `10.56 GB` PLE table streams directly from SSD under `F_NOCACHE`.

## 3. Complete Inference Speed Benchmarks

### DGX Spark (`NVIDIA GB10`, 128 GB Unified Memory, CUDA `sm_121`)

- **`Q4RS` v3.1 Official 128K Thinking Mode Throughput (All 782 Runs)**: Gate-1 base + `38.31 MB` `Q4RS` v3.1 + native MTP `k=2` CUDA Graph (`1,211` nodes / `1,021` PDL edges / `0` unsupported / `13.77 ms` GPU step) + exact 2-pass `T_K` `top_k/top_p` CUDA fast sampling:
  - **`AIME25` (`30/30`, avg `22,515` tok)**: sustained **`97.9 tok/s`**
  - **`MATH-500 Level 5` (`134/134`, avg `4,041` tok)**: sustained **`99.6 tok/s`**
  - **`GPQA Diamond` (`198/198`, avg `18,703` tok)**: sustained **`94.1 tok/s`**
  - **`MMLU-Pro` (`420/420`, avg `4,072` tok)**: sustained **`95.0 tok/s`**
- **Greedy Decode & Prefill Benchmarks (`--cuda --temp 0 -n 256`, default MTP `K=2, p≥0.65` vs `--no-dspark`)**:

| Stack | Prompt | Load (`12.13 GB` / `11.83 GB`) | Prefill (MTP / `--no-dspark`) | Decode (`--no-dspark`) | Decode (Default MTP ON) | MTP Accept & Round Breakdown |
|---|---:|---:|---:|---:|---:|---|
| **With Sidecars** | `48 tok` | `4.822 s` / `4.697 s` | `244.0` / `298.6 tok/s` | `64.56 tok/s` (`4.0 s`) | **`84.34 tok/s`** (`+30.6%`, `3.0 s`) | `0.97/2` · `23.4 ms` (`3.2d+20.1v+0.1r`) |
| **With Sidecars** | `512 tok` | `4.804 s` / `4.724 s` | `1,279.4` / `1,691.5 tok/s` | `68.67 tok/s` (`3.7 s`) | **`89.24 tok/s`** (`+30.0%`, `2.9 s`) | `0.98/2` · `22.2 ms` (`2.9d+19.2v+0.1r`) |
| **With Sidecars** | `2,048 tok` | `4.722 s` / `4.721 s` | `1,713.5` / **`2,490.3 tok/s`** | `62.73 tok/s` (`4.1 s`) | **`103.00 tok/s`** (`+64.2%`, `2.5 s`) | `1.59/2` · `24.9 ms` (`3.8d+21.0v+0.1r`) |
| **Bare (`①` only)** | `48 tok` | `4.688 s` / `4.717 s` | `241.6` / `300.3 tok/s` | `65.99 tok/s` (`3.9 s`) | **`76.96 tok/s`** (`+16.6%`, `3.3 s`) | `0.90/2` · `24.6 ms` (`3.2d+21.3v+0.1r`) |
| **Bare (`①` only)** | `2,048 tok` | `4.773 s` / `4.638 s` | `1,733.6` / **`2,554.4 tok/s`** | `67.57 tok/s` (`3.8 s`) | **`109.37 tok/s`** (`+61.9%`, `2.3 s`) | `1.63/2` · `23.9 ms` (`3.8d+20.1v+0.0r`) |

### NVIDIA L4 (`24 GB` VRAM · `56 GB` Host RAM · CUDA `sm_89`)

Measured under discrete `VRAM-FULL` residency (`12.13 GB` 100% resident in L4 VRAM, `0.00 GB` host-mapped, `14.51 GB` peak VRAM, `10.56 GB` PLE in host RAM, `0 swaps`, `--temp 0 -n 256`):

| Stack | Prompt | Load (`12.13 GB` / `11.83 GB`) | Prefill (MTP / `--no-dspark`) | Decode (`--no-dspark`) | Decode (Default MTP ON) | MTP Accept & Round Breakdown |
|---|---:|---:|---:|---:|---:|---|
| **With Sidecars** | `48 tok` | `7.463 s` / `7.292 s` | `242.0` / `256.5 tok/s` | `62.78 tok/s` (`4.1 s`) | **`77.71 tok/s`** (`+23.8%`, `3.3 s`) | `0.92/2` · `24.8 ms` (`3.3d+21.4v+0.1r`) |
| **With Sidecars** | `512 tok` | `7.483 s` / `7.261 s` | `1,455.1` / `1,923.0 tok/s` | `61.02 tok/s` (`4.2 s`) | **`75.88 tok/s`** (`+24.4%`, `3.4 s`) | `0.84/2` · `24.2 ms` (`3.0d+21.1v+0.1r`) |
| **With Sidecars** | `2,048 tok` (`code`) | `7.382 s` / `7.247 s` | `1,943.8` / **`2,761.5 tok/s`** | `57.20 tok/s` (`4.5 s`) | **`92.84 tok/s`** (`+62.3%`, `2.8 s`) | `1.60/2` · `27.9 ms` (`4.1d+23.7v+0.1r`) |
| **With Sidecars** | `2,048 tok` (`zh`) | `7.503 s` / `7.248 s` | `1,929.7` / **`2,729.7 tok/s`** | `57.43 tok/s` (`4.5 s`) | **`90.76 tok/s`** (`+58.0%`, `2.8 s`) | `1.38/2` · `26.1 ms` (`3.4d+22.6v+0.1r`) |
| **Bare (`①` only)** | `48 tok` | `7.455 s` / `7.265 s` | `241.3` / `255.7 tok/s` | `63.97 tok/s` (`4.0 s`) | **`75.81 tok/s`** (`+18.5%`, `3.4 s`) | `0.84/2` · `24.3 ms` (`3.2d+20.9v+0.1r`) |
| **Bare (`①` only)** | `2,048 tok` (`code`) | `7.555 s` / `7.245 s` | `1,955.0` / **`2,796.7 tok/s`** | `58.21 tok/s` (`4.4 s`) | **`96.48 tok/s`** (`+65.7%`, `2.7 s`) | `1.66/2` · `27.4 ms` (`4.1d+23.2v+0.1r`) |

### Apple M4 (`16 GB` Unified Memory, `120 GB/s`, Native Metal)

Measured under dynamic `UNIFIED-FULL` + `F_NOCACHE` SSD PLE streaming (`--temp 0 -n 128`, **`0 swaps`** across all runs); the Metal backend includes full native forward kernels for `Q4RS` v3.1 (`amp_route S`, `gr`, `attn_amp`, `exit_amp`):

| Stack | Prompt | Prefill (MTP / `--no-dspark`) | Decode (`--no-dspark`) | Decode (Default MTP ON) | MTP Accept & Round Breakdown | Peak Footprint (`--no-dspark` / MTP) |
|---|---:|---:|---:|---:|---:|---:|
| **With Sidecars** | `48 tok` | `17.4` / `3.5* tok/s` (`2.8 s`) | `25.69 tok/s` (`5.0 s`) | **`34.35 tok/s`** (`+33.7%`, `3.7 s`) | `1.52/2` · `73.6 ms` (`9.5d+62.9v+1.2r`) | `433.4` / `522.4 MB` (`0 swaps`) |
| **With Sidecars** | `512 tok` | `113.3` / `126.2 tok/s` | **`27.00 tok/s`** (`4.7 s`) | `23.03 tok/s` (`5.6 s`) | `0.64/2` · `71.6 ms` (`6.7d+61.3v+3.7r`) | `559.6` / `633.0 MB` (`0 swaps`) |
| **With Sidecars** | `2,048 tok` | **`141.5`** / `122.9 tok/s` | `24.99 tok/s` (`5.1 s`) | **`28.53 tok/s`** (`+14.2%`, `4.5 s`) | `1.46/2` · `85.2 ms` (`16.2d+67.4v+1.7r`) | `591.3` / `670.6 MB` (`0 swaps`) |
| **Bare (`①` only)** | `512 tok` | `137.6` / **`163.8 tok/s`** | **`28.20 tok/s`** (`4.5 s`) | `23.00 tok/s` (`5.6 s`) | `0.70/2` · `74.5 ms` (`8.8d+61.4v+4.3r`) | `469.0` / `541.2 MB` (`0 swaps`) |
| **Zero-Flag Default** | `45 tok` (`temp 1.0`, `-n 256`) | `27.6 tok/s` (`1.6 s`) | — | **`30.84 tok/s`** (`4.3 s`, `133 tok`) | `0.74/2` · `55.9 ms` (`4.9d+50.1v+1.0r`) | `532.8 MB` (`0 swaps`) |

### Dynamic Vision Benchmarks (`Qwen4-ViT`, Zero-Residency Sidecar)

With `Qwen4-35B-A3B-1bit.vision.gguf` (`0.89 GB` / `894 MB`) placed beside the base GGUF, no startup flag is required: `ds4` / `ds4-server` opens it via `mmap` with zero GPU residency on startup or text-only prompts, streams the 27 ViT blocks + 3D interleaved M-RoPE (`[11, 11, 10]`) on demand, then frees GPU buffers and drops page cache immediately:

| Platform | Golden ViT Parity (vs HF `Qwen4MoeVisionModel` BF16) | 1-Image E2E (ViT / Prefill / Decode, MTP ON) | 2-Image Shared-Pass E2E | Text-Only Parity & Residency Check |
|---|---|---|---|---|
| **NVIDIA L4 (CUDA `sm_89`)** | `mean cos 0.999442` · `min 0.959240` (`max_abs 0.07031`) | `1.67 s` ViT · `631.9 t/s` prefill · **`75.83 t/s`** decode (`1.09/2`) | `2.03 s` ViT · `721.4 t/s` prefill · **`71.55 t/s`** decode (`0.91/2`) | **0-byte diff** vs `--vision-gguf off` · `12.13 GB` VRAM-FULL unchanged |
| **Apple M4 (`16 GB`, Metal)** | `mean cos 0.999435` · `min 0.955495` (`max_abs 0.05859`) | `28.81 s` ViT · `26.1 t/s` prefill · **`29.82 t/s`** decode (`0.97/2`) | `40.80 s` ViT · `36.3 t/s` prefill · **`23.78 t/s`** decode (`0.93/2`) | **0-byte diff** vs `--vision-gguf off` · `2.18 GB` wired unchanged |

## 4. Multi-Provider Open-Source Benchmarks: 6-Panel Charts, 128K Official Reasoning & `KLD / same-top`

### 4.1 Rendered Multi-Provider Charts

![Qwen4-35B-A3B Multi-Provider 6-Panel Comparison](img/qwen4_6panel_comparison.png)

![Qwen4-35B-A3B Open-Source KLD and same-top Comparison](img/qwen4_os_kld_sametop.png)

### 4.2 Official 128K Reasoning Suite (Gate-1 + `Q4RS` v3.1, 4-Bit PLE) vs. All 6 Providers

Evaluated on **DGX Spark (`young-server`, Gate-1 `v2-base` + `Q4RS` v3.1 `38.31 MB`, `11.87 GB` excl. PLE+MTP / `22.73 GB` total text with `10.56 GB` 4-bit `IQ4_NL` PLE)** under Qwen4 official Thinking Mode (`reasoning_effort=xhigh`, `temperature=1.0`, `top_p=0.95`, `top_k=20`, `min_p=0.0`, `presence_penalty=0.0`, `repetition_penalty=1.0`, `max_tokens=131072`, native MTP `k=2` ON, single-pass `pass@1`). Summary JSON archived in [`quant/scripts/qwen4_eval/open_source_kld/summary_official_128k.json`](../quant/scripts/qwen4_eval/open_source_kld/summary_official_128k.json):

| Benchmark (`128K` Official Thinking Mode) | Dataset / Split | Correct / Total | Accuracy | Closed | `pred=None` | Avg Tokens | Sustained Speed |
|---|---|---:|---:|---:|---:|---:|---:|
| **`AIME25`** | `opencompass/AIME2025` (`30/30`) | `27 / 30` | **`90.00%`** | `100.0%` | `0` | `22,515` | **`97.9 tok/s`** |
| **`MATH-500 Level 5`** | `HuggingFaceH4/MATH-500` (`level == 5`, `134/134`) | `129 / 134` *(raw `126/134`)* | **`96.27%`** *(raw `94.03%`)* | `100.0%` | `0` | `4,041` | **`99.6 tok/s`** |
| **`GPQA Diamond`** | `fingertap/GPQA-Diamond` (`198/198`) | `166 / 198` | **`83.84%`** | `100.0%` | `0` | `18,703` | **`94.1 tok/s`** |
| **`MMLU-Pro`** | `TIGER-Lab/MMLU-Pro` (`420` stratified: `30/cat × 14`, `seed=42`) | `340 / 420` | **`80.95%`** | `100.0%` | `0` | `4,072` | **`95.0 tok/s`** |
| **4-Benchmark Reasoning Avg** | **All 4 Benchmarks (`782` runs)** | — | **`87.77%`** *(raw `87.21%`)* | **`100.0%`** | **`0`** | — | **`94.1–99.6 tok/s`** |

- **`MATH-500 Level 5` Audit Note**: Manual inspection of all 8 automated misses confirmed 3 exact mathematical formatting false negatives (`3 < \lambda \le 4` vs `(3,4]`, `\{-2, 1-\sqrt5, 1+\sqrt5\}` vs `\{1\pm\sqrt5, -2\}`, and `\begin{pmatrix}\dfrac{1}{5}\\[6pt]-\dfrac{18}{5}\end{pmatrix}` vs `\begin{pmatrix}1/5\\-18/5\end{pmatrix}`), raising audited accuracy from `126/134 (94.03%)` to **`129/134 (96.27%)`** and 4-bench Reasoning Avg from `87.21%` to **`87.77%`**.
- **`MMLU-Pro` 128K Official Thinking Mode Per-Category Breakdown (`340 / 420 = 80.95%`, `30` items/category)**:

| Category | Correct / Total | Accuracy | Category | Correct / Total | Accuracy |
|---|---:|---:|---|---:|---:|
| `biology` | `28 / 30` | **`93.33%`** | `engineering` | `25 / 30` | **`83.33%`** |
| `business` | `28 / 30` | **`93.33%`** | `philosophy` | `25 / 30` | **`83.33%`** |
| `computer science` | `27 / 30` | **`90.00%`** | `other` | `23 / 30` | **`76.67%`** |
| `economics` | `27 / 30` | **`90.00%`** | `health` | `22 / 30` | **`73.33%`** |
| `math` | `27 / 30` | **`90.00%`** | `history` | `20 / 30` | **`66.67%`** |
| `physics` | `27 / 30` | **`90.00%`** | `psychology` | `20 / 30` | **`66.67%`** |
| `chemistry` | `25 / 30` | **`83.33%`** | `law` | `16 / 30` | **`53.33%`** |

#### Complete 20-Quant Multi-Provider Reasoning Table

*Competitor curves are exact published figures from [Unsloth Dynamic 3.5 Qwen4-35B-A3B benchmarks](https://unsloth.ai/docs/models/qwen4) (all competitors ran with **unquantized `40.96 GB` BF16 Engram** → `~53–81 GB` total runtime and `avg@16/8/4/2`, whereas YoungAi ran on real `10.56 GB` 4-bit `IQ4_NL` PLE → **`22.73 GB`** total text and `pass@1`).*

| Provider | Quant | Size (excl. PLE+MTP) | PLE / Engram | Total Text | Reasoning Avg | AIME25 | GPQA Diamond | MATH-500 L5 | MMLU-Pro |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|
| **Official** | **FP8 Baseline** | `~35 GB` | `40.96 GB` BF16 | `~76 GB` | **`93.48%`** | `100.00%` | `88.89%` | `99.25%` | `85.79%` |
| **YoungAi** | **`1-bit` (Gate-1 + `Q4RS` v3.1)** | **`11.87 GB`** | **`10.56 GB` 4-bit** | **`22.73 GB`** | **`87.77%`** *(raw `87.21%`)* | **`90.00%`** | **`83.84%`** | **`96.27%`** *(raw `94.03%`)* | **`80.95%`** |
| Unsloth Un3.5 | `UD-IQ2_XS` | `12.5 GB` | `40.96 GB` BF16 | `~53.5 GB` | `91.13%` | `94.79%` | `85.86%` | `98.51%` | `85.37%` |
| Unsloth Un3.5 | `UD-Q2_K_XL` | `15.7 GB` | `40.96 GB` BF16 | `~56.7 GB` | `91.98%` | `96.67%` | `87.50%` | `98.32%` | `85.45%` |
| Unsloth Un3.5 | `UD-IQ3_XXS` | `16.8 GB` | `40.96 GB` BF16 | `~57.8 GB` | `90.88%` | `94.17%` | `86.05%` | `97.39%` | `85.91%` |
| Unsloth Un3.5 | `UD-IQ3_S` | `17.9 GB` | `40.96 GB` BF16 | `~58.9 GB` | `91.31%` | `94.58%` | `86.93%` | `98.32%` | `85.41%` |
| Unsloth Un3.5 | `UD-Q3_K_XL` | `18.9 GB` | `40.96 GB` BF16 | `~59.9 GB` | `91.14%` | `95.21%` | `85.61%` | `97.76%` | `85.99%` |
| Unsloth Un3.5 | `UD-Q4_K_XL` | `24.5 GB` | `40.96 GB` BF16 | `~65.5 GB` | `92.35%` | `96.87%` | `87.84%` | `98.60%` | `86.08%` |
| Unsloth Un3.5 | `UD-Q6_K` | `28.3 GB` | `40.96 GB` BF16 | `~69.3 GB` | `92.42%` | `96.97%` | `87.93%` | `98.64%` | `86.12%` |
| Unsloth Un3.5 | `UD-Q8_K_XL` | `39.9 GB` | `40.96 GB` BF16 | `~80.9 GB` | `92.53%` | `97.15%` | `88.11%` | `98.69%` | `86.19%` |
| GSQ-RCO | `IQ2_S` | `12.9 GB` | `40.96 GB` BF16 | `~53.9 GB` | `89.24%` | `92.08%` | `84.34%` | `96.83%` | `83.71%` |
| GSQ-RCO | `Q2_K_XL` | `14.0 GB` | `40.96 GB` BF16 | `~55.0 GB` | `90.68%` | `93.75%` | `86.81%` | `97.20%` | `84.95%` |
| GSQ-RCO | `IQ3_XXS` | `15.1 GB` | `40.96 GB` BF16 | `~56.1 GB` | `90.20%` | `93.54%` | `85.16%` | `97.01%` | `85.08%` |
| GSQ-RCO | `IQ3_S` | `16.1 GB` | `40.96 GB` BF16 | `~57.1 GB` | `90.91%` | `93.96%` | `87.06%` | `97.57%` | `85.04%` |
| GSQ-RCO | `Q3_K_XL` | `18.3 GB` | `40.96 GB` BF16 | `~59.3 GB` | `91.91%` | `95.83%` | `86.93%` | `99.07%` | `85.79%` |
| GSQ-RCO | `Q4_K_S` | `20.4 GB` | `40.96 GB` BF16 | `~61.4 GB` | `91.71%` | `96.25%` | `87.25%` | `97.76%` | `85.58%` |
| Atom | `AD-IQ1` | `14.6 GB` | `40.96 GB` BF16 | `~55.6 GB` | `91.32%` | `96.88%` | `86.87%` | `97.57%` | `83.96%` |
| Atom | `AD-IQ2` | `17.5 GB` | `40.96 GB` BF16 | `~58.5 GB` | `90.97%` | `94.79%` | `86.30%` | `97.39%` | `85.41%` |
| Atom | `AD-25.49GB` | `19.7 GB` | `40.96 GB` BF16 | `~60.7 GB` | `91.97%` | `95.83%` | `87.82%` | `98.51%` | `85.74%` |
| Exl3 | `exl3-2.65` | `12.7 GB` | `40.96 GB` BF16 | `~53.7 GB` | `90.67%` | `94.58%` | `86.24%` | `97.39%` | `84.46%` |
| Exl3 | `exl3-3.65` | `17.0 GB` | `40.96 GB` BF16 | `~58.0 GB` | `91.46%` | `95.62%` | `86.55%` | `97.76%` | `85.91%` |

### 4.3 Open-Source `KLD` & `same-top` Evaluation (`32,768` Tokens Across 8 Canonical Datasets)

Evaluated directly against **HF `Qwen4-35B-A3B` BF16 (`fp-ref`)** using the identical 4-bit `IQ4_NL` PLE table on both reference and quantized models (matching Unsloth's KLD protocol), across **8 public Hugging Face open-source datasets** (`4,096` contiguous tokens per dataset, `32,768` tokens total; scripts & manifest in [`quant/scripts/qwen4_eval/open_source_kld/`](../quant/scripts/qwen4_eval/open_source_kld/)):

| Open-Source Dataset (`4,096` tok each) | Domain | Teacher `H` (nats) | Gate-1 Bare (`12.13 GB`) `KLD / same-top / p99` | **Gate-1 + `Q4RS` v3.1 (`+38.31 MB`)** | `same-top` Δ |
|---|---|---:|---:|---:|---:|
| **`Salesforce/wikitext`** (`wikitext-2-raw-v1 test`) | EN Wiki | `1.474` | `0.2922 / 77.83% / 3.049` | **`0.2080 / 81.76% / 1.922`** | **`+3.93 pp`** |
| **`codeparrot/codeparrot-clean-valid`** | Real GitHub Python | `0.605` | `0.1116 / 92.50% / 1.937` | **`0.0869 / 93.41% / 1.458`** | **`+0.91 pp`** |
| **`bigcode/humanevalpack`** (`py/cpp/rs/go/js test`) | 5-Lang Code | `0.104` | `0.0748 / 96.75% / 1.935` | **`0.0638 / 97.22% / 1.580`** | **`+0.47 pp`** |
| **`wikimedia/wikipedia`** (`20231101.zh`) | ZH Wiki | `2.075` | `0.4046 / 71.80% / 3.058` | **`0.3044 / 75.98% / 2.337`** | **`+4.18 pp`** |
| **`clue/clue`** (`c3 test`) | ZH Reading (SC) | `0.552` | `0.1077 / 91.67% / 1.429` | **`0.0867 / 92.48% / 1.113`** | **`+0.81 pp`** |
| **`ceval/ceval-exam`** (`7` subjects `val`) | ZH Knowledge (SC) | `0.457` | `0.1569 / 91.04% / 2.391` | **`0.1256 / 91.92% / 1.848`** | **`+0.88 pp`** |
| **`HuggingFaceH4/MATH-500`** (`test`) | Math Reasoning | `0.417` | `0.1599 / 90.16% / 2.483` | **`0.1105 / 91.41% / 1.557`** | **`+1.25 pp`** |
| **`HuggingFaceH4/ultrachat_200k`** (`test_sft`) | Multi-Turn Chat | `1.156` | `0.1788 / 82.93% / 1.902` | **`0.1368 / 85.74% / 1.638`** | **`+2.81 pp`** |
| **8-Dataset Macro Mean (`32,768` tok)** | **All 8 Domains** | **`0.855`** | **`0.1858 / 86.84% / 2.273`** | **`0.1403 / 88.74% / 1.682`** (`-24.5%` KLD) | **`+1.90 pp`** |

### Cross-Provider Reference Comparison (Decimal `GB`, Shared 4-Bit `IQ4_NL` PLE / Engram)

Unsloth figures come from [Unsloth's official Qwen4-35B-A3B benchmark table](https://unsloth.ai/docs/models/qwen4) (11 open-source datasets, HF GGUF shard + `11.52 GB` `IQ4_NL` engram):

| Model (Text-Only, Decimal `GB`) | Main GGUF (incl. MTP) | PLE / Engram | Total Text Size | Mean `KLD` ↓ | Mean `same-top` ↑ |
|---|---:|---:|---:|---:|---:|
| Unsloth `UD-IQ1_S` *(11 datasets)* | `10.37 GB` | `11.52 GB` | `21.89 GB` | `0.3008` | `80.10%` |
| Unsloth `UD-IQ1_M` *(11 datasets)* | `11.46 GB` | `11.52 GB` | `22.98 GB` | `0.2458` | `81.99%` |
| **YoungAi `1-bit` Gate-1 Bare** *(8 datasets)* | `12.13 GB` | `10.56 GB` | `22.69 GB` | `0.1858` | `86.84%` |
| **YoungAi `1-bit` Gate-1 + `Q4RS` v3.1** *(8 datasets)* | **`12.13 GB` + `38.31 MB`** | **`10.56 GB`** | **`22.73 GB`** | **`0.1403`** | **`88.74%`** |
| Unsloth `UD-IQ2_XXS` *(11 datasets)* | `12.40 GB` | `11.52 GB` | `23.92 GB` | `0.1935` | `84.00%` |
| Unsloth `UD-IQ2_XS` *(11 datasets)* | `13.00 GB` | `11.52 GB` | `24.52 GB` | `0.1616` | `85.42%` |
| Unsloth `UD-IQ2_S` *(11 datasets)* | `14.00 GB` | `11.52 GB` | `25.50 GB` | `0.1312` | `86.80%` |
| Unsloth `UD-IQ2_M` *(11 datasets)* | `15.10 GB` | `11.52 GB` | `26.60 GB` | `0.1084` | `88.00%` |
| Unsloth `UD-Q2_K_XL` *(11 datasets)* | `16.20 GB` | `11.52 GB` | `27.70 GB` | `0.0928` | `88.98%` |
| Unsloth `UD-IQ3_XXS` *(11 datasets)* | `17.20 GB` | `11.52 GB` | `28.70 GB` | `0.0760` | `89.96%` |
| Unsloth `UD-IQ3_S` *(11 datasets)* | `18.30 GB` | `11.52 GB` | `29.80 GB` | `0.0664` | `90.66%` |
| Unsloth `UD-Q3_K_XL` *(11 datasets)* | `19.40 GB` | `11.52 GB` | `30.90 GB` | `0.0569` | `91.39%` |
| Unsloth `UD-Q4_K_XL` *(11 datasets)* | `24.70 GB` | `11.52 GB` | `36.20 GB` | `0.0375` | `93.20%` |

## 5. Deployment, Official Defaults & Reproduction

### 5.1 Official Qwen4 Default Configuration (Engine, `/v1/models` & Clients)

When loading `Qwen4-35B-A3B` (leaving DeepSeek V4.1 defaults completely isolated), `young-server`, `young-cli`, `client/model/model_llm.c`, and the Web UI apply Qwen4's official defaults automatically:

| Category | Setting | Default Value | Notes |
|---|---|---|---|
| **Thinking Mode Sampling** | `temperature`, `top_p`, `top_k`, `min_p`, `presence_penalty`, `repetition_penalty` | `1.0`, `0.95`, `20`, `0.0`, `0.0`, `1.0` | `reasoning_effort="xhigh"` maps to `DS4_THINK_MAX`; fast exact 2-pass `T_K` CUDA sampler + MTP `k=2` Graph |
| **Adequate Output Length** | `reasoning_max_tokens` / `final_max_tokens` / combined default | `262,144` / `131,072` / `393,216` | Enforced independently within `1M` context when `max_tokens` is omitted |
| **Long Video Preprocessor** | `longest_edge`, `shortest_edge`, `fps`, `do_sample_frames`, `num_frames` | `469762048` (`224k` tok), `4096`, `2`, `true`, `-1` | Exposed in `/v1/models` (`default_video_preprocessor`); `young-server` natively decodes text + static `image_url` via `Qwen4-ViT` |

### 5.2 Installer Scripts, Auto-Discovery & Runtime Flags

- **Installer scripts (`client/packaging/qwen4_install.sh` & `qwen4_install.ps1`)**: Point directly to `v2-base/Qwen4-35B-A3B-1bit.gguf` and `v2-base/Qwen4-35B-A3B-1bit-q4rs-v31.q4rs.bin` on both Hugging Face and ModelScope, installing locally as `Qwen4-35B-A3B-1bit.gguf` + `Qwen4-35B-A3B-1bit-restore.q4rs.bin`, verifying `Q4RS` v3.1 SHA-256 on every run, and upgrading legacy v1 bases automatically.
- **Zero-flag auto-discovery**: Launching `./build/bin/young-cli` or `./build/bin/young-server -m Qwen4-35B-A3B-1bit.gguf` automatically mounts sibling `Qwen4-35B-A3B-1bit-restore.q4rs.bin`, `Qwen4-35B-A3B-ple-iq4nl128.engram4`, and `Qwen4-35B-A3B-1bit.vision.gguf` on both CUDA and Apple Metal.
- **Override flags**:
  - `--zchain FILE|off`: Explicitly mount a `.q4rs.bin` sidecar file (or `--zchain off` to run the bare Gate-1 base).
  - `--zchain-scale S`: Scale the restoration delta (`Q4RS` v3.1 runs at `1.0` with zero overshoot).
  - `--no-dspark` / `--dspark-verify K`: Disable native MTP or override verify draft length `K`.

### 5.3 Build & Evaluation Scripts

```sh
# 1. Build engine & quantization toolchain
git clone -b qianwen-data https://github.com/fodelf/YoungAi.git ~/ds4-qianwen-data && cd ~/ds4-qianwen-data
make -j8 CUDA_ARCH=native young-cli young-server quant   # Linux CUDA / DGX Spark
make -j8 young-cli young-server                          # macOS Apple Silicon (Metal)

# 2. Reproduce 8-dataset open-source KLD & same-top (Bare Gate-1 vs Q4RS v3.1)
bash quant/scripts/qwen4_eval/open_source_kld/run_eval_os_kld.sh

# 3. Launch local OpenAI / Anthropic compatible server (Gate-1 + Q4RS v3.1)
bash quant/scripts/qwen4_eval/start_qwen4_server.sh
```

Engine license: [`LICENSE`](../LICENSE) (MIT). Base model weights: Qwen4-35B-A3B (`Apache-2.0`).
