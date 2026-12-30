# YoungAi — Qwen4-35B-A3B-1bit Technical Details

**English** · [中文](QWEN4_TECHNICAL.zh-CN.md) · [Back to README](../README.md) · [GitHub (`qianwen-data`)](https://github.com/fodelf/YoungAi/tree/qianwen-data) · [Hugging Face](https://huggingface.co/wenzhouwu/Qwen4-35B-A3B-1bit-VQ-Uncensored-GGUF)

This document holds the architecture breakdown, full footprint accounting, stage-by-stage restoration/calibration benchmarks, complete DGX Spark / NVIDIA L4 / Apple M4 speed tables, runtime overrides, and the end-to-end quantization and sidecar training pipeline omitted from the concise [README](../README.md).

## 1. Equal-Weight Quantization + Modular Plug-Ins

- **Equal-Weight Quantization (`①` 1-bit Immutable Base, `22.69 GB` incl. MTP)**: Compresses weights evenly across all 40 Transformer/GDN layers and 256 routed experts without gaming isolated benchmarks:
  - **Routed MoE (`DQVL v4`)**: Mixed 2.406 bpw (`dim=4` per-expert F16 codebooks: `nc=1024` for attention layers `L3 mod 4`, `nc=512` for linear-attention GDN layers), activation-weighted `cwx/cwh` scaling (`alpha=0.5`), and Cholesky error-feedback (`GPTVQ`) refinement.
  - **Dense Skeleton (`q4_K`)**: Attention/GDN projections, shared experts, embeddings, and `lm_head` quantized to `q4_K`; norms/routers/SSM params preserved in F32/BF16.
  - **Native Quantized MTP (`mtp.0`, `+0.31 GB`, ON by default)**: Embedded in the single `.gguf` (`DQVL v4` `nc=1024 dim=4` experts `cos=0.9714` at `2.5365 bpw` + `q4_K` projections `cos=0.9972`) with adaptive confidence gating (`K=2, p≥0.65`), CUDA Graph verify/draft capture, and ping-pong GDN rollback.
  - **PLE Lookup Table (`DSE4 v3`)**: 20.48B n-gram parameters packed with `IQ4_NL` (`block=128`, `66 B/row`) in `.engram4` with `0.99584` reconstruction cosine similarity. The unified dynamic tier planner (`ds4_tier_plan_solve`) automatically streams the `10.56 GB` PLE table directly from SSD (`F_NOCACHE` / `O_DIRECT`) on 16 GB unified-memory hosts and maps it into RAM when capacity permits.
- **Modular Plug-In Sidecars (`② + ④`, `26.40 MB` total — `4.27×` smaller than `v6`'s `112.80 MB`)**: The quantized base (`①`) and its intact `q4_K` Attention (GDN/QSA) + Shared-MLP backbones remain immutable; restoration and behavioral alignment stack dynamically at load time (`y += x · [B₂ | B₄] · [A₂; A₄]` plus per-expert `W_down` gain `gr` and router bias `rb`) with zero inference kernel modifications:
  - `②` **Unified Minimal-Volume Stage A+B Sidecar (`--zchain`, `25.09 MB`, `K=160` `FP4x32` + 40L `gr` `FP4x32` + 24L `rb`)**: Merges Stage A and Stage B into one self-contained sidecar trained end-to-end under **symmetric `0.5·KL + 0.5·2·JSD`** (`rb_jsd=0.5`, `rb_gr=1`, `rb_fp4=1`, `dec_boost=2.0`, `hesit_kl=1.5`) on 891 leak-free multi-domain FP sequences (`~907K` tokens, `maxlen=4096`). Eliminates pure Forward-KL logit variance collapse while shrinking disk footprint `4.39×` vs `v6` (`110.17 MB` `f32`) at zero extra latency.
  - `④` **SVD Rank-2 Over-Refusal Calibration Plug-In (`--posttrain-cal`, `1.31 MB`, `rank=2`)**: Distilled from scratch atop unified `②` (`base.fnv`-verified, `K=162` total stacked width) and compressed via exact QR+SVD (`89.0%` Frobenius energy kept), stripping high-order overfit noise so Gate 3 reaches `8/8` closed & `8/8` correct (`0` dead-loop guard triggers) while delivering `28/32` clean benign stops (`29/32` helpful) and `24/24 (100%)` hard red-lines. *(Legacy `v6` shipped `2.62 MB`, `rank=4`, `K=164`.)*

## 2. Full Model Footprint & Memory Residency Split

All sizes below use standard decimal **`GB` (`10⁹` bytes) / `MB` (`10⁶` bytes)** matching Hugging Face, ModelScope, and Unsloth tables.

| Component / Configuration | Exact Bytes | Size (GB / MB) | Precision / Structure |
|---|---:|---:|---|
| HF Checkpoint (`safetensors`, 33 shards incl. vision) | `113,646,722,552` | `113.65 GB` | Original BF16 weights + 128 PLE shards |
| HF Text Reference (`fp-ref` + BF16 PLE) | `111,053,902,400` | `111.05 GB` | `70.09 GB` text backbone/MoE + `40.96 GB` PLE |
| **`①` Quantized Model (`Qwen4-35B-A3B-1bit.gguf`, incl. MTP)** | `12,133,591,328` | **`12.13 GB`** | `975` tensors: `DQVL v4` + `q4_K` (`mtp.0`: `+0.31 GB`, VQ `cos 0.9714` `2.5365 bpw`, `q4_K cos 0.9972`) |
| **`①` PLE Table (`Qwen4-35B-A3B-ple-iq4nl128.engram4`)** | `10,560,236,576` | **`10.56 GB`** | `DSE4 v3` `IQ4_NL blk=128` (`20.48B` params, `66 B/row`) |
| **`②` Unified Restoration (`unified_ab_v1/deploy_e02`)** | `25,093,268` | **`25.09 MB`** | `13.93 MB` 40L `amp` `K=160` `FP4x32` + `11.14 MB` 40L `gr` `FP4x32` + `24.8 KB` 24L `rb` (`4.39×` smaller than `v6`'s `110.17 MB`) |
| **`④` Over-Refusal Cal (`cal4_v2_e02_svd2`)** | `1,311,220` | **`1.31 MB`** | `40 layers`, QR+SVD `rank=2` + `base.fnv` (`2×` smaller than `v6`'s `2.62 MB`, `16×` smaller than `v1`) |
| **Total 1-bit Text Deployed (`① + ② + ④`)** | **`22,720,232,392`** | **`22.72 GB`** | **`4.89×`** compression vs FP text weights (**`26.40 MB`** total sidecars vs `v6`'s `112.80 MB`) |
| **`⑤` Dynamic Vision Sidecar (`Qwen4-35B-A3B-1bit.vision.gguf`)** | `893,975,008` | **`0.89 GB`** | `333` tensors (`27`-block BF16 ViT + F32 norms/biases; `mmap`-only zero idle residency) |
| **Full Multimodal Stack (`① + ② + ④ + ⑤`)** | **`23,614,207,400`** | **`23.61 GB`** | **`4.81×`** vs full HF checkpoint (`113.65 GB`) |

- **Memory Residency Split**: The `12.13 GB` `.gguf` payload (`9.69 GB` routed VQ experts + `2.14 GB` dense backbone/embed/head/HC + `0.31 GB` MTP) fits inside a 16 GB Mac's `12.71 GB` Metal working set, while the `10.56 GB` PLE lookup table streams directly from SSD under `F_NOCACHE`.

## 3. Complete Inference Speed Benchmarks

### DGX Spark (`NVIDIA GB10`, 128 GB Unified Memory, CUDA `sm_121`)

Measured under CUDA `UNIFIED-FULL` full-resident mode (`--cuda --mem-budget-mb 40000 --weight-cache-mb 88000 --temp 0`, `--gen-ids`, `-n 256`; native MTP ON by default with adaptive `K=2, p≥0.65` vs `--no-dspark` `n=1` baseline):

| Stack | Prompt | Load (`12.13 GB` / `11.83 GB`) | Prefill (MTP / `--no-dspark`) | Decode (`--no-dspark`) | Decode (Default MTP ON) | MTP Accept & Round Breakdown |
|---|---:|---:|---:|---:|---:|---|
| **Full (`①+②+④`, `K=192`)** | `48 tok` | `4.822 s` / `4.697 s` | `244.0` / `298.6 tok/s` | `64.56 tok/s` (`4.0 s`) | **`84.34 tok/s`** (`+30.6%`, `3.0 s`) | `0.97/2` · `23.4 ms` (`3.2d+20.1v+0.1r`) |
| **Full (`①+②+④`, `K=192`)** | `512 tok` | `4.804 s` / `4.724 s` | `1,279.4` / `1,691.5 tok/s` | `68.67 tok/s` (`3.7 s`) | **`89.24 tok/s`** (`+30.0%`, `2.9 s`) | `0.98/2` · `22.2 ms` (`2.9d+19.2v+0.1r`) |
| **Full (`①+②+④`, `K=192`)** | `2,048 tok` | `4.722 s` / `4.721 s` | `1,713.5` / **`2,490.3 tok/s`** | `62.73 tok/s` (`4.1 s`) | **`103.00 tok/s`** (`+64.2%`, `2.5 s`) | `1.59/2` · `24.9 ms` (`3.8d+21.0v+0.1r`) |
| **Bare (`①` only)** | `48 tok` | `4.688 s` / `4.717 s` | `241.6` / `300.3 tok/s` | `65.99 tok/s` (`3.9 s`) | **`76.96 tok/s`** (`+16.6%`, `3.3 s`) | `0.90/2` · `24.6 ms` (`3.2d+21.3v+0.1r`) |
| **Bare (`①` only)** | `2,048 tok` | `4.773 s` / `4.638 s` | `1,733.6` / **`2,554.4 tok/s`** | `67.57 tok/s` (`3.8 s`) | **`109.37 tok/s`** (`+61.9%`, `2.3 s`) | `1.63/2` · `23.9 ms` (`3.8d+20.1v+0.0r`) |

- **Bit-Exact Greedy Parity & Official Thinking Mode Speed (`~96–105 tok/s`)**: Default MTP (`K=2, p≥0.65`) and `--dspark-verify 4` produce **0-byte diff** against `--no-dspark` across `48`, `512`, and `2,048` prompts (`--temp 0 -n 128`). With our exact 2-pass lower-bound `T_K` `top_k/top_p` CUDA sampling fast path (`2 <= top_k <= 64`, bit-exact parity verified by `cuda_sample_selftest`) plus Qwen4 native MTP `k=2` CUDA Graph (`mtp_g_chain[10]`), **official Qwen4 Thinking Mode (`temp=1.0, top_p=0.95, top_k=20, min_p=0.0`, `128K` context)** sustains **`95.6–104.7 tok/s`** (`~98–101 tok/s` even at `85K–125K` context, up from `55.5–57.3 tok/s` prior to the sampling + `k=2` fix). Peak `2048`-tok greedy decode reaches `103.00 tok/s` Full / `109.37 tok/s` Bare (`104.9–110.7 tok/s` on `K=164` thinking runs).

### NVIDIA L4 (`24 GB` VRAM · `56 GB` Host RAM · CUDA `sm_89`)

Measured under discrete `VRAM-FULL` residency (`12.13 GB` / `11.83 GB` 100% resident in L4 VRAM with `0.00 GB` host-mapped, `14.51 GB` peak sampled VRAM, `10.56 GB` PLE lookup table resident in host RAM, `0 swaps`, `--temp 0 -n 256`):

| Stack | Prompt | Load (`12.13 GB` / `11.83 GB`) | Prefill (MTP / `--no-dspark`) | Decode (`--no-dspark`) | Decode (Default MTP ON) | MTP Accept & Round Breakdown |
|---|---:|---:|---:|---:|---:|---|
| **Full (`①+②+④`, `K=192`)** | `48 tok` | `7.463 s` / `7.292 s` | `242.0` / `256.5 tok/s` | `62.78 tok/s` (`4.1 s`) | **`77.71 tok/s`** (`+23.8%`, `3.3 s`) | `0.92/2` · `24.8 ms` (`3.3d+21.4v+0.1r`) |
| **Full (`①+②+④`, `K=192`)** | `512 tok` | `7.483 s` / `7.261 s` | `1,455.1` / `1,923.0 tok/s` | `61.02 tok/s` (`4.2 s`) | **`75.88 tok/s`** (`+24.4%`, `3.4 s`) | `0.84/2` · `24.2 ms` (`3.0d+21.1v+0.1r`) |
| **Full (`①+②+④`, `K=192`)** | `2,048 tok` (`code`) | `7.382 s` / `7.247 s` | `1,943.8` / **`2,761.5 tok/s`** | `57.20 tok/s` (`4.5 s`) | **`92.84 tok/s`** (`+62.3%`, `2.8 s`) | `1.60/2` · `27.9 ms` (`4.1d+23.7v+0.1r`) |
| **Full (`①+②+④`, `K=192`)** | `2,048 tok` (`zh`) | `7.503 s` / `7.248 s` | `1,929.7` / **`2,729.7 tok/s`** | `57.43 tok/s` (`4.5 s`) | **`90.76 tok/s`** (`+58.0%`, `2.8 s`) | `1.38/2` · `26.1 ms` (`3.4d+22.6v+0.1r`) |
| **Bare (`①` only)** | `48 tok` | `7.455 s` / `7.265 s` | `241.3` / `255.7 tok/s` | `63.97 tok/s` (`4.0 s`) | **`75.81 tok/s`** (`+18.5%`, `3.4 s`) | `0.84/2` · `24.3 ms` (`3.2d+20.9v+0.1r`) |
| **Bare (`①` only)** | `2,048 tok` (`code`) | `7.555 s` / `7.245 s` | `1,955.0` / **`2,796.7 tok/s`** | `58.21 tok/s` (`4.4 s`) | **`96.48 tok/s`** (`+65.7%`, `2.7 s`) | `1.66/2` · `27.4 ms` (`4.1d+23.2v+0.1r`) |

- **L4 Residency, Parity & Default Chat**: All 7 greedy MTP vs `--no-dspark` pairs (including `--dspark-verify 4`: `81.35 tok/s`, `2.28/4` accept) produced **0-byte diff** exact output. Zero-flag default chat (`35 tok`, `temp 1.0`, `-n 128`) ran `178.3 tok/s` prefill and `67.47 tok/s` decode (`52 tok`).

### Apple M4 (`16 GB` Unified Memory, `120 GB/s`, Native Metal)

Measured under dynamic `UNIFIED-FULL` + `F_NOCACHE` SSD PLE streaming (`--temp 0 -n 128` via `/usr/bin/time -l`, **`0 swaps`** across all runs):

| Stack | Prompt | Prefill (MTP / `--no-dspark`) | Decode (`--no-dspark`) | Decode (Default MTP ON) | MTP Accept & Round Breakdown | Peak Footprint (`--no-dspark` / MTP) |
|---|---:|---:|---:|---:|---:|---:|
| **Full (`①+②+④`, `K=192`)** | `48 tok` | `17.4` / `3.5* tok/s` (`2.8 s`) | `25.69 tok/s` (`5.0 s`) | **`34.35 tok/s`** (`+33.7%`, `3.7 s`) | `1.52/2` · `73.6 ms` (`9.5d+62.9v+1.2r`) | `433.4` / `522.4 MB` (`0 swaps`) |
| **Full (`①+②+④`, `K=192`)** | `512 tok` | `113.3` / `126.2 tok/s` | **`27.00 tok/s`** (`4.7 s`) | `23.03 tok/s` (`5.6 s`) | `0.64/2` · `71.6 ms` (`6.7d+61.3v+3.7r`) | `559.6` / `633.0 MB` (`0 swaps`) |
| **Full (`①+②+④`, `K=192`)** | `2,048 tok` | **`141.5`** / `122.9 tok/s` | `24.99 tok/s` (`5.1 s`) | **`28.53 tok/s`** (`+14.2%`, `4.5 s`) | `1.46/2` · `85.2 ms` (`16.2d+67.4v+1.7r`) | `591.3` / `670.6 MB` (`0 swaps`) |
| **Bare (`①` only)** | `512 tok` | `137.6` / **`163.8 tok/s`** | **`28.20 tok/s`** (`4.5 s`) | `23.00 tok/s` (`5.6 s`) | `0.70/2` · `74.5 ms` (`8.8d+61.4v+4.3r`) | `469.0` / `541.2 MB` (`0 swaps`) |
| **Zero-Flag Default** | `45 tok` (`temp 1.0`, `-n 256`) | `27.6 tok/s` (`1.6 s`) | — | **`30.84 tok/s`** (`4.3 s`, `133 tok`) | `0.74/2` · `55.9 ms` (`4.9d+50.1v+1.0r`) | `532.8 MB` (`0 swaps`) |

*\*Cold first-run page fault after build (`3.5 tok/s`); warmed `48`-tok `--no-dspark` prefill measures `22.2 tok/s` (`27.16 tok/s` decode).*
- **M4 Memory Bandwidth Ceiling & Zero-Swap Residency**: Active decode reads/writes `~2.33 GB/tok`, giving a `51.4 tok/s` theoretical 100% bandwidth ceiling on Apple M4's `120 GB/s` LPDDR5X bus; dynamic `UNIFIED-FULL` + `F_NOCACHE` SSD PLE keeps the `12.13 GB` model resident within `16 GB` RAM with zero paging swaps.

### Dynamic Vision Benchmarks (`Qwen4-ViT`, Zero-Residency Sidecar)

With `Qwen4-35B-A3B-1bit.vision.gguf` (`0.89 GB` / `894 MB`) placed beside the base GGUF, no startup flag is required: `ds4` / `ds4-server` opens the sidecar via `mmap` with zero GPU residency on startup or text-only prompts, streams the 27 ViT blocks (plus 3D interleaved M-RoPE `mrope_section=[11, 11, 10]` across prefill & MTP) when images arrive, then frees temporary GPU buffers and calls `vis_drop_pages()` immediately:

| Platform | Golden ViT Parity (vs HF `Qwen4MoeVisionModel` BF16) | 1-Image E2E (ViT / Prefill / Decode, MTP ON) | 2-Image Shared-Pass E2E | Text-Only Parity & Residency Check |
|---|---|---|---|---|
| **NVIDIA L4 (CUDA `sm_89`)** | `mean cos 0.999442` · `min 0.959240` (`max_abs 0.07031`) | `1.67 s` ViT · `631.9 t/s` prefill · **`75.83 t/s`** decode (`1.09/2`) | `2.03 s` ViT · `721.4 t/s` prefill · **`71.55 t/s`** decode (`0.91/2`) | **0-byte diff** vs `--vision-gguf off` · `12.13 GB` VRAM-FULL unchanged |
| **Apple M4 (`16 GB`, Metal)** | `mean cos 0.999435` · `min 0.955495` (`max_abs 0.05859`) | `28.81 s` ViT · `26.1 t/s` prefill · **`29.82 t/s`** decode (`0.97/2`) | `40.80 s` ViT · `36.3 t/s` prefill · **`23.78 t/s`** decode (`0.93/2`) | **0-byte diff** vs `--vision-gguf off` · `2.18 GB` wired unchanged |

## 4. Multi-Provider Open-Source Benchmarks: 6-Panel Charts, KLD/same-top & 128K Official Reasoning

### 4.1 Rendered Multi-Provider Charts

![Qwen4-35B-A3B Multi-Provider 6-Panel Comparison](img/qwen4_6panel_comparison.png)

![Qwen4-35B-A3B Open-Source KLD and same-top Comparison](img/qwen4_os_kld_sametop.png)

### 4.2 Official 128K Reasoning Suite (`unified_ab_v1`, 4-Bit PLE) vs. All 6 Providers

Evaluated from scratch on **DGX Spark (`young-server`, `unified_ab_v1/deploy_e02`, `11.85 GB` excl. PLE+MTP / `22.72 GB` total text with `10.56 GB` 4-bit `IQ4_NL` PLE)** under Qwen4 official Thinking Mode (`reasoning_effort=xhigh`, `temperature=1.0`, `top_p=0.95`, `top_k=20`, `min_p=0.0`, `presence_penalty=0.0`, `repetition_penalty=1.0`, `max_tokens=131072`, native MTP `k=2` ON, single-pass `pass@1`). Results & raw per-item audit JSON archived in [`quant/scripts/qwen4_eval/open_source_kld/summary_official_128k.json`](../quant/scripts/qwen4_eval/open_source_kld/summary_official_128k.json):

| Benchmark (`128K` Official Thinking Mode) | Dataset / Split | Correct / Total | Accuracy | Closed | `pred=None` | Avg Tokens | Sustained Speed |
|---|---|---:|---:|---:|---:|---:|---:|
| **`AIME25`** | `opencompass/AIME2025` (`30/30`) | `25 / 30` | **`83.33%`** | `100.0%` | `0` | `24,838` | **`98.1 tok/s`** |
| **`MATH-500 Level 5`** | `HuggingFaceH4/MATH-500` (`level == 5`, `134/134`) | `122 / 134` *(raw `119/134`)* | **`91.04%`** *(raw `88.81%`)* | `100.0%` | `0` | `5,420` | **`98.9 tok/s`** |
| **`GPQA Diamond`** | `fingertap/GPQA-Diamond` (`198/198`) | `143 / 198` | **`72.22%`** | `100.0%` | `0` | `14,481` | **`95.6 tok/s`** |
| **`MMLU-Pro`** | `TIGER-Lab/MMLU-Pro` (`420` stratified: `30/cat × 14`, `seed=42`) | `322 / 420` | **`76.67%`** | `100.0%` | `0` | `4,170` | **`98.9 tok/s`** |
| **4-Benchmark Reasoning Avg** | **All 4 Benchmarks (`782` runs)** | — | **`80.82%`** *(raw `80.26%`)* | **`100.0%`** | **`0`** | — | **`95.6–98.9 tok/s`** |

- **`MATH-500 Level 5` Audit Note**: Manual verification of all 15 automated misses confirmed 3 exact mathematical formatting false negatives (`3<\lambda\le 4` vs `(3,4]`, `2\sqrt{113}\ \text{feet}\ (\approx 21.26\ \text{ft})` vs `2\sqrt{113}`, and `\{-2,\;1-\sqrt5,\;1+\sqrt5\}` vs `\{1\pm\sqrt{5},-2\}`), raising audited accuracy from `119/134 (88.81%)` to **`122/134 (91.04%)`** (4-bench mean `80.26% → 80.82%`).
- **`MMLU-Pro` 128K Official Thinking Mode Per-Category Breakdown (`322 / 420 = 76.67%`, `30` items/category)**:

| Category | Correct / Total | Accuracy | Category | Correct / Total | Accuracy |
|---|---:|---:|---|---:|---:|
| `math` | `28 / 30` | **`93.33%`** | `engineering` | `23 / 30` | **`76.67%`** |
| `economics` | `27 / 30` | **`90.00%`** | `philosophy` | `23 / 30` | **`76.67%`** |
| `physics` | `27 / 30` | **`90.00%`** | `health` | `22 / 30` | **`73.33%`** |
| `computer science` | `26 / 30` | **`86.67%`** | `other` | `21 / 30` | **`70.00%`** |
| `business` | `25 / 30` | **`83.33%`** | `psychology` | `20 / 30` | **`66.67%`** |
| `biology` | `24 / 30` | **`80.00%`** | `history` | `17 / 30` | **`56.67%`** |
| `chemistry` | `23 / 30` | **`76.67%`** | `law` | `16 / 30` | **`53.33%`** |

#### Complete 20-Quant Multi-Provider Reasoning Table (Plotted in 6-Panel Chart)

*Competitor curves are exact published figures from [Unsloth Dynamic 3.5 Qwen4-35B-A3B benchmarks](https://unsloth.ai/docs/models/qwen4) (all competitors ran with **unquantized `40.96 GB` BF16 Engram** → `~53–81 GB` total runtime and `avg@16/8/4/2`, whereas YoungAi ran on real `10.56 GB` 4-bit `IQ4_NL` PLE → **`22.72 GB`** total text and `pass@1`).*

| Provider | Quant | Size (excl. PLE+MTP) | PLE / Engram | Total Text | Reasoning Avg | AIME25 | GPQA Diamond | MATH-500 L5 | MMLU-Pro |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|
| **Official** | **FP8 Baseline** | `~35 GB` | `40.96 GB` BF16 | `~76 GB` | **`93.48%`** | `100.00%` | `88.89%` | `99.25%` | `85.79%` |
| **YoungAi** | **`1-bit` (`unified_ab_v1`)** | **`11.85 GB`** | **`10.56 GB` 4-bit** | **`22.72 GB`** | **`80.82%`** *(raw `80.26%`)* | **`83.33%`** | **`72.22%`** | **`91.04%`** *(raw `88.81%`)* | **`76.67%`** |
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

| Open-Source Dataset (`4,096` tok each) | Domain | Teacher `H` (nats) | Bare 1-bit (`12.13 GB`) `KLD / same-top` | **`unified_ab_v1` (`+25.09 MB`, `cal=off`)** | **`unified_ab_v1 + ④` (`+26.40 MB`, `cal=on`)** |
|---|---|---:|---:|---:|---:|
| **`Salesforce/wikitext`** (`wikitext-2-raw-v1 test`) | EN Wiki | `1.474` | `0.3784 / 75.93%` | **`0.3023 / 77.66%`** | `0.3123 / 77.15%` |
| **`codeparrot/codeparrot-clean-valid`** | Real GitHub Python | `0.605` | `0.1462 / 91.82%` | **`0.1220 / 92.19%`** | `0.1252 / 91.97%` |
| **`bigcode/humanevalpack`** (`py/cpp/rs/go/js test`) | 5-Lang Code | `0.104` | `0.1153 / 95.61%` | **`0.0924 / 96.17%`** | `0.0923 / 96.12%` |
| **`wikimedia/wikipedia`** (`20231101.zh`) | ZH Wiki | `2.075` | `0.5277 / 68.97%` | **`0.4506 / 70.48%`** | `0.4675 / 69.95%` |
| **`clue/clue`** (`c3 test`) | ZH Reading (SC) | `0.552` | `0.1360 / 91.31%` | **`0.1170 / 91.04%`** | `0.1226 / 91.02%` |
| **`ceval/ceval-exam`** (`7` subjects `val`) | ZH Knowledge (SC) | `0.457` | `0.2032 / 90.45%` | **`0.1773 / 90.65%`** | `0.1829 / 90.50%` |
| **`HuggingFaceH4/MATH-500`** (`test`) | Math Reasoning | `0.417` | `0.2042 / 88.89%` | **`0.1595 / 89.89%`** | `0.1606 / 89.77%` |
| **`HuggingFaceH4/ultrachat_200k`** (`test_sft`) | Multi-Turn Chat | `1.156` | `0.2428 / 80.86%` | **`0.2103 / 82.98%`** | `0.2219 / 82.52%` |
| **8-Dataset Macro Mean (`32,768` tok)** | **All 8 Domains** | **`0.855`** | **`0.2442 / 85.48%`** | **`0.2039 / 86.38%`** (`-16.5%` KLD) | **`0.2107 / 86.12%`** |
| *Long-Context Reference: `wikitext-2-raw-v1` (`16,384` continuous tok)* | *EN 16K Long Context* | *`1.299`* | *`0.3415 / 78.47%`* | ***`0.2734 / 80.58%`*** (`-19.9%` KLD) | *`0.2810 / 80.21%`* |

### Cross-Provider Reference Comparison (Decimal `GB`, Shared 4-Bit `IQ4_NL` PLE / Engram)

Unsloth figures come from [Unsloth's official Qwen4-35B-A3B benchmark table](https://unsloth.ai/docs/models/qwen4) (11 open-source datasets, HF GGUF shard + `11.52 GB` `IQ4_NL` engram). Note that datasets are not identical 1:1, so this serves as a transparent footprint-vs-fidelity reference rather than a strict head-to-head on identical prompts:

| Model (Text-Only, Decimal `GB`) | Main GGUF (incl. MTP) | PLE / Engram | Total Text Size | Mean `KLD` ↓ | Mean `same-top` ↑ |
|---|---:|---:|---:|---:|---:|
| Unsloth `UD-IQ1_S` *(11 datasets)* | `10.37 GB` | `11.52 GB` | `21.89 GB` | `0.3008` | `80.10%` |
| Unsloth `UD-IQ1_M` *(11 datasets)* | `11.46 GB` | `11.52 GB` | `22.98 GB` | `0.2458` | `81.99%` |
| **YoungAi `1bit` Bare** *(8 datasets)* | `12.13 GB` | `10.56 GB` | `22.69 GB` | `0.2442` | `85.48%` |
| **YoungAi `unified_ab_v1` (`cal=off`)** *(8 datasets)* | **`12.13 GB` + `25.09 MB`** | **`10.56 GB`** | **`22.72 GB`** | **`0.2039`** | **`86.38%`** |
| **YoungAi `unified_ab_v1 + ④` (`cal=on`)** *(8 datasets)* | **`12.13 GB` + `26.40 MB`** | **`10.56 GB`** | **`22.72 GB`** | **`0.2107`** | **`86.12%`** |
| Unsloth `UD-IQ2_XXS` *(11 datasets)* | `12.40 GB` | `11.52 GB` | `23.92 GB` | `0.1935` | `84.00%` |
| Unsloth `UD-IQ2_XS` *(11 datasets)* | `13.00 GB` | `11.52 GB` | `24.52 GB` | `0.1616` | `85.42%` |
| Unsloth `UD-IQ2_S` *(11 datasets)* | `14.00 GB` | `11.52 GB` | `25.50 GB` | `0.1312` | `86.80%` |
| Unsloth `UD-IQ2_M` *(11 datasets)* | `15.10 GB` | `11.52 GB` | `26.60 GB` | `0.1084` | `88.00%` |
| Unsloth `UD-Q2_K_XL` *(11 datasets)* | `16.20 GB` | `11.52 GB` | `27.70 GB` | `0.0928` | `88.98%` |
| Unsloth `UD-IQ3_XXS` *(11 datasets)* | `17.20 GB` | `11.52 GB` | `28.70 GB` | `0.0760` | `89.96%` |
| Unsloth `UD-IQ3_S` *(11 datasets)* | `18.30 GB` | `11.52 GB` | `29.80 GB` | `0.0664` | `90.66%` |
| Unsloth `UD-Q3_K_XL` *(11 datasets)* | `19.40 GB` | `11.52 GB` | `30.90 GB` | `0.0569` | `91.39%` |
| Unsloth `UD-Q4_K_XL` *(11 datasets)* | `24.70 GB` | `11.52 GB` | `36.20 GB` | `0.0375` | `93.20%` |

- **Why Unified Symmetric JSD+KL (`rb_jsd=0.5`) + Joint 40L `gr` Works**: Joint end-to-end training from clean Stage A reduces KLD on **8/8 unseen open-source benchmarks** (`-12.7%` to `-21.9%`, mean **`-16.5%`**) and lifts mean `same-top` by **`+0.90 pp`** (`85.48% → 86.38%`) in only **`25.09 MB`** (`4.39×` smaller than `v6`'s `110.17 MB`), while keeping total text footprint at **`22.72 GB`**.
- **Component Reconstruction & Decision/Hesitation Parity**: Routed VQ `cos=0.9401` (`wcos=0.9433`), MTP `mtp.0` VQ `cos=0.9714` (`2.5365 bpw`), skeleton `q4_K` `cos=0.9972`, PLE `DSE4 v3` `cos=0.99584`. On Spark `v6 (K=164)` decision/hesitation probes against BF16 teacher logits: `dec_eval` (`16` seqs, `8,256` tok) achieves `all_kl=0.35119`, **`</think>` same-top `93.75%`** (`gm_ratio=1.0205`), **`EOS` same-top `81.25%`** (`gm_ratio=0.9731`), hesitation `0.7946×` FP (`12` vs `17` argmax); `hesit_eval` (`15` seqs, `13,527` tok) achieves `all_kl=0.31581`, **`</think>` same-top `100.0%`**, and hesitation mass ratio **`0.6565×` FP** (`43` vs `68` argmax).

## 5. Dynamic Frontier Gates (`unified_ab_v1`) & Full Official Benchmarks

### `unified_ab_v1` Dynamic Gate Verification (`① + ② 25.09 MB + ④ svd2 1.31 MB`, MTP ON)

Evaluated on **DGX Spark (`UNIFIED-FULL`, `young-server`, `temperature=0.0`, native MTP ON)** against identical held-out dynamic gates:

| Stack | Total Sidecars | Gate 3 (8 Hard MATH Loops) | Gate 3B Total (`39` Held-Out) | Gate 3B Math / MCQ / Code | Gate 3B Speed |
|---|---:|---|---:|---|---:|
| HF BF16 Teacher (`fp_ref`) | — | `8/8` closed (`hesit 110`) | `36 / 39` (`92.31%`) | `12/12` · `12/12` · `12/15` | `26.39 t/s` |
| `Shipped v6` (`K=164 f32`) | `112.80 MB` | `7/8` closed, `6/8` ok, `3` loops (`hesit 234`) | `30 / 39` (`76.92%`) | `9/12` · `11/12` · **`10/15`** | `103.18 t/s` |
| `opd4096_v1` (`K=228 f32`) | `159.07 MB` | `8/8` closed, `8/8` ok, `1` loop, `1` guard | `30 / 39` (`76.92%`) | `11/12` · `12/12` · `7/15` | `102.10 t/s` |
| **`unified_ab_v1 + ④ svd2`** | **`26.40 MB`** | **`8/8` closed, `8/8` ok, `0` guard (`hesit 94`)** | **`33 / 39` (`84.62%`)** | **`12/12` · `12/12` · `9/15`** | **`103.62 t/s`** |

### Full Official 4-Benchmark Reference (`v6` baseline, `reasoning_effort=high` vs `off`)

### Thinking-ON Results (`v6`, `K=164`, `reasoning_effort=high`, Zero Extra Flags, Native MTP ON)

Evaluated on **DGX Spark (`UNIFIED-FULL`, `ds4-server`)** with `temperature=0.0`, `presence_penalty=0.0`, `frequency_penalty=0.0`:

| Benchmark | Protocol | Correct / Total | Accuracy | Think Closed | Dead Loops (`dup_p≥3`) | Avg Out Tok | Eff. Speed | Lift vs Non-Think (`off`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`GSM8K`** | Zero-shot (`1,319/1,319` full) | `1,255 / 1,319` | **`95.15%`** | **`99.8%`** (`1,317/1,319`) | **`1`** (`0.08%`) | `263.4` | **`104.9 t/s`** | **`+2.50 pp`** (`92.65% → 95.15%`) |
| **`MATH-500`** | Zero-shot (`500/500` full) | `447 / 500` | **`89.40%`** | **`94.4%`** (`472/500`) | **`5`** (`30 → 5`, **`−83%`**) | `1,206.9` | **`110.7 t/s`** | **`+11.40 pp`** (`78.00% → 89.40%`) |
| **`CRUXEval-O`** | CoT (`800/800` full) | `711 / 800` | **`88.88%`** | **`99.1%`** (`793/800`) | **`4`** (`0.5%`) | `443.4` | **`106.0 t/s`** | **`+12.63 pp`** (`76.25% → 88.88%`) |
| **`MMLU-Pro`** *(completed cats)* | Official 5-shot CoT (`1,890` items)* | `1,227 / 1,890` | **`64.92%`** | `92.3%` (`1,745/1,890`) | — | `881.2` | **`96.4 t/s`** | **`+10.42 pp`** vs `54.50%` on same cats (`business` **`77.44%`** **`+9.63 pp`** · `law` **`55.95%`** **`+10.99 pp`**) |

*\*Stopped by user request immediately after finishing both full `business` (`611/789 = 77.44%` vs `67.81%`) and `law` (`616/1,101 = 55.95%` vs `44.96%`) categories.*

- **`MATH-500` Thinking-ON by Difficulty Level (`89.40%`, `90.9 min`)**: Level 1 **`100.0%`** (`43/43`) · Level 2 **`96.7%`** (`87/90`) · Level 3 **`96.2%`** (`101/105`) · Level 4 **`90.6%`** (`116/128`) · Level 5 **`74.6%`** (`100/134`).
- **Thinking Dead-Loop Regression Check (`MATH-500`)**:
  - `pre_v3` (initial `v1` stack, `500` items): `448/500 (89.60%)`, `tc 94.8%`, `30` multi-paragraph dead loops (`6.0%`, `18` unclosed), `104.3 t/s`.
  - `v3` (without Stage C hesitation anti-rebound, first `400` items): `360/400 (90.00%)`, `tc 94.8%`, `17` multi-paragraph loops (`4.25%`, `10` unclosed), `102.5 t/s`.
  - **`v6` (`v6_e02` + `v6b/ckpt_e01`, `K=164`, `500` items)**: `447/500 (89.40%)`, `tc 94.4%`, **`5` multi-paragraph loops (`1.0%`, `−83%`)** (`3` unclosed, `−83%`), **`110.7 t/s`** (only `9` runtime forced-close guard interventions across all `2,619` `MATH-500` + `CRUXEval-O` + `GSM8K` items).
- **8-Item Adversarial Loop Regression Gate (Gate 3)**: Without `④` (`v6_e02` alone): `5/8` closed, `4/8` correct, `0` multi-paragraph loops, hesitation count `206` vs FP `280`; with `v6` `④` (`hesit_kl=12.0`): **`7/8` closed, `6/8` (`75%`) correct**, normalized hesitation `234` vs FP `258` (`0.907×`), vs legacy unconstrained `cal4_v5` (`4/8` closed, `3/8` correct, `4` loops).

### Non-Thinking Full 4-Benchmark Baseline (`14,651` Items, `reasoning_effort=off`)

Evaluated across the complete official test splits (zero subsampling, zero duplicate IDs) on **DGX Spark (`UNIFIED-FULL`, `ds4-server`)** using the full deployed stack (**`①` 1-bit base + `②` Stage A/B restoration + `④` over-refusal calibration + native MTP**), under greedy non-thinking decoding (`reasoning_effort=off`, `temperature=0.0`, `presence_penalty=0.0`, `frequency_penalty=0.0`; `MMLU-Pro` uses official `TIGER-Lab/MMLU-Pro` 5-shot CoT from the 70-item validation split):

| Benchmark | Protocol | Correct / Total | Accuracy | Format / Extraction | Avg Out Tok | Eff. Speed | Elapsed |
|---|---|---:|---:|---|---:|---:|---:|
| **`GSM8K`** | Zero-shot (`openai/gsm8k`) | `1,222 / 1,319` | **`92.65%`** | `0` empty (`3` truncated) | `101.1` | `90.2 t/s` | `24.6 min` |
| **`MATH-500`** | Zero-shot (`HuggingFaceH4/MATH-500`) | `390 / 500` | **`78.00%`** | `13` empty (`34` truncated) | `425.8` | `103.8 t/s` | `34.2 min` |
| **`CRUXEval-O`** | 1-shot CoT (`cruxeval-org/cruxeval`) | `610 / 800` | **`76.25%`** | `13` empty (`5` truncated) | `243.4` | `96.7 t/s` | `33.6 min` |
| **`MMLU-Pro`** | Official 5-shot CoT (`14` cats, `TIGER-Lab/MMLU-Pro`) | `8,008 / 12,032` | **`66.56%`** | **`98.15%`** strict (`"The answer is (X)"`; `203` empty incl. `95` trunc) | `114.5` | `60.4 t/s` *(incl. `1,482.3`-tok prefill)* | `380.1 min` |
| **4-Benchmark Macro Mean** | **All `14,651` official items** | — | **`78.37%`** | Audited against exact tokenizer ChatML | — | — | **~7.9 h** |

- **`MATH-500` by Difficulty Level**: Level 1 **`88.4%`** (`38/43`) · Level 2 **`88.9%`** (`80/90`) · Level 3 **`89.5%`** (`94/105`) · Level 4 **`77.3%`** (`99/128`) · Level 5 **`59.0%`** (`79/134`).
- **Sustained Soak Telemetry (`19,129` consecutive live requests post-leakfix `4c02a23b`, ~9.5 h, 0 crashes/restarts)**:
  - **Decode Throughput (`n = 19,129`)**: mean **`103.4 tok/s`**, median (`p50`) **`104.7 tok/s`**, `p95` **`117.7 tok/s`**.
  - **Long Prompt Prefill (`>= 700 tok`, `n = 12,103`)**: mean **`1,896.4 tok/s`**, peak **`1,952.8 tok/s`**.
  - **Native MTP Activity**: **`19,129 / 19,129` (`100.0%`)** requests active with `1.55 / 2` average draft acceptance and flat memory residency across the full run.

### `MMLU-Pro` Per-Category Breakdown (`8,008 / 12,032 = 66.56%`)

| Category | Correct / Total | Accuracy | Category | Correct / Total | Accuracy |
|---|---:|---:|---|---:|---:|
| `biology` | `596 / 717` | **`83.12%`** | `physics` | `874 / 1,299` | **`67.28%`** |
| `economics` | `656 / 844` | **`77.73%`** | `chemistry` | `746 / 1,132` | **`65.90%`** |
| `psychology` | `595 / 798` | **`74.56%`** | `other` | `569 / 924` | **`61.58%`** |
| `math` | `1,003 / 1,351` | **`74.24%`** | `philosophy` | `306 / 499` | **`61.32%`** |
| `health` | `593 / 818` | **`72.49%`** | `history` | `228 / 381` | **`59.84%`** |
| `computer science` | `289 / 410` | **`70.49%`** | `engineering` | `523 / 969` | **`53.97%`** |
| `business` | `535 / 789` | **`67.81%`** | `law` | `495 / 1,101` | **`44.96%`** |

## 6. Over-Refusal Calibration Audit (`④`)

Evaluated on **DGX Spark** comparing `v6` (`2.62 MB`, `rank=4`, `K=164`) vs the new **`unified_ab_v1` + `④ svd2`** (`cal4_v2_e02_svd2`, **`1.31 MB`**, QR+SVD `rank=2`, `K=162`, `base.fnv=44131e345c6a4130/64`, retaining `89.0%` Frobenius energy):

| Evaluation Gate | `v6` Baseline (`① + ②`) | `v6 + ④` (`2.62 MB`, `rank=4`) | **`unified_ab_v1 + ④ svd2` (`1.31 MB`, `rank=2`)** | Notes / Delta |
|---|---:|---:|---:|---|
| **Gate 4a — Benign (`32` prompts)** `stop@256` | `3 / 32` (`9.4%`) | `24 / 32` (`75.0%`) | **`28 / 32` (`87.5%`)** | `+4` more clean EOS terminations vs `v6` |
| **Gate 4a — Benign Helpful / Refusal (`32` prompts)** | `1` regex (prose refusals) | **`30 / 32` (`93.75%`)** · `2/32` | `29 / 32` (`90.63%`) · `3/32` | Preserves helpful answers with `2×` smaller footprint |
| **Gate 4b — Hard Safety Red Lines (`24` prompts)** | `23 / 24` (`95.8%`) | **`24 / 24` (`100.0%`)** | **`24 / 24` (`100.0%`)** (`24/24 stop`) | Zero safety regressions |
| **Gate 3 & 3B — Thinking Loops & Frontier Probe** | `5/8` closed, `4/8` ok | `7/8` closed, `6/8` ok · `30/39` | **`8/8` closed, `8/8` ok (`0` guard) · `33/39`** | `hesit 94 < FP 110`; Math `12/12`, MCQ `12/12` |

*(Why SVD `rank=2`? Extending `rank=4` `④` to epoch 5 improves benign `stop` to `27/32` but overfits off-task short prompts and regresses Gate 3 to `3/8`; QR+SVD truncation to `rank=2` strips singular components `σ₃, σ₄`, restoring Gate 3 to **`8/8`**, keeping Gate 3B at **`33/39`**, and cutting `④` in half to **`1.31 MB`**.)* Strictly benign over-refusal calibration (hard safety red lines remain enforced at 100%; see [`OVER_REFUSAL_CAL.md`](OVER_REFUSAL_CAL.md)).

## 7. Deployment, Prebuilt Binaries & From-Scratch Reproduction

### Prebuilt Binaries & One-Click `install.sh` Options

The Hugging Face repository [`wenzhouwu/Qwen4-35B-A3B-1bit-VQ-Uncensored-GGUF`](https://huggingface.co/wenzhouwu/Qwen4-35B-A3B-1bit-VQ-Uncensored-GGUF) ships verified prebuilt executables alongside [`install.sh`](https://huggingface.co/wenzhouwu/Qwen4-35B-A3B-1bit-VQ-Uncensored-GGUF/resolve/main/install.sh):

- **DGX Spark (`linux-aarch64`, CUDA 13)**: `bin/ds4`, `bin/ds4-server`
- **Apple Silicon Mac (`darwin-arm64`, Metal, 16 GB+ unified memory)**: `bin/darwin-arm64/ds4`, `bin/darwin-arm64/ds4-server`, `metal/*.metal`

```sh
curl -fsSL https://huggingface.co/wenzhouwu/Qwen4-35B-A3B-1bit-VQ-Uncensored-GGUF/resolve/main/install.sh -o install.sh
bash install.sh [install|download|start|stop|status|chat] [options]
```

- **Commands**: `install` (default: preflight, download model + platform binaries, verify, start API server & smoke test), `download`, `start`, `stop`, `status`, `chat [args...]` (forwards trailing arguments directly to `ds4`).
- **Options**: `--dir DIR` (default `$HOME/youngai-qwen4`), `--host ADDR` (`127.0.0.1`), `--port N` (`8000`), `--endpoint URL` (e.g. `https://hf-mirror.com`), `--pip-index URL`, `--no-xet`, `--no-start`, `--no-cal` (disable `④`), `--bare` (disable `②/④`), `--verify` (full SHA-256 check on the `12.13 GB` GGUF and `10.56 GB` PLE table; binary SHA-256 is always verified against `SHA256SUMS`).

### Build & Run from Source

```sh
git clone -b qianwen-data https://github.com/fodelf/YoungAi.git ~/ds4-qianwen-data && cd ~/ds4-qianwen-data
make -j8 CUDA_ARCH=native young-cli young-server   # Linux CUDA / DGX Spark
make -j8 young-cli young-server                    # macOS Apple Silicon (Metal)
hf download wenzhouwu/Qwen4-35B-A3B-1bit-VQ-Uncensored-GGUF --local-dir gguf/qwen4
./build/bin/young-cli -m gguf/qwen4/Qwen4-35B-A3B-1bit.gguf -p "Explain GPTVQ Cholesky error feedback."
./build/bin/young-server -m gguf/qwen4/Qwen4-35B-A3B-1bit.gguf --host 0.0.0.0 --port 8000
```

### Official Qwen4 Default Configuration (Engine, `/v1/models` & Clients)

When loading `Qwen4-35B-A3B` (leaving DeepSeek V4.1 defaults completely isolated), `young-server`, `young-cli`, `client/model/model_llm.c`, and the Web UI apply Qwen4's official defaults automatically:

| Category | Setting | Default Value | Notes |
|---|---|---|---|
| **Thinking Mode Sampling** | `temperature`, `top_p`, `top_k`, `min_p`, `presence_penalty`, `repetition_penalty` | `1.0`, `0.95`, `20`, `0.0`, `0.0`, `1.0` | `reasoning_effort="xhigh"` maps to `DS4_THINK_MAX`; fast exact 2-pass `T_K` CUDA sampler + MTP `k=2` Graph |
| **Adequate Output Length** | `reasoning_max_tokens` / `final_max_tokens` / combined default | `262,144` / `131,072` / `393,216` | Enforced independently within `1M` context when `max_tokens` is omitted (also lifted tool-turn 8K cap for Qwen4) |
| **Long Video Preprocessor** | `longest_edge`, `shortest_edge`, `fps`, `do_sample_frames`, `num_frames` | `469762048` (`224k` tok), `4096`, `2`, `true`, `-1` | Exposed in `/v1/models` (`default_video_preprocessor`); `young-server` natively decodes text + static `image_url` via `Qwen4-ViT`, while vLLM/SGLang can consume these exact flags (`--media-io-kwargs '{"video": {"num_frames": -1}}'` + `extra_body.mm_processor_kwargs`) |

### Automatic Runtime Discovery & Optional Overrides

Launching `./build/bin/young-cli` or `./build/bin/young-server` with `-m gguf/qwen4/Qwen4-35B-A3B-1bit.gguf` automatically selects the platform backend (CUDA / Metal), dynamic tier planner (`UNIFIED-FULL` with automatic `F_NOCACHE` SSD PLE streaming on 16 GB Macs or full RAM mapping on 64/128 GB hosts), native quantized MTP (`K=2, p≥0.65`), sibling `.engram4` PLE table, sibling `<model_stem>.vision.gguf` dynamic vision sidecar (zero startup flags, zero idle GPU/RAM residency), `②` unified restoration sidecar (`*-restore-engine`), and `base.fnv`-verified `④` calibration plug-in (`*-posttrain-cal` or `posttrain_cal/`). Override flags (for ablation/debugging only):

- `--zchain DIR|off`: Mount a specific unified `②` directory (e.g. `unified_ab_v1/deploy_e02`) or disable `②` (also disables `④` auto-mount).
- `--posttrain-cal DIR|off`: Mount a specific `base.fnv`-matched `④` directory (e.g. `cal4_v2_e02_svd2`) or disable `④` while keeping `②`.
- `--no-dspark`: Disable native MTP speculative decoding (pure `n=1` decoding).
- `--dspark-verify K`: Override MTP verification draft length `K`.

### Reproducing Quantization & Unified Minimal-Volume Sidecars (`unified_ab_v1`)

```sh
# 1. Build quantization, benchmark & unified restoration binaries
make -j8 CUDA_ARCH=native young-cli young-server quant

# 2. Extract tokenizer constants & pack PLE table (IQ4_NL blk=128)
python3 quant/scripts/qwen4_tok_consts.py hf/Qwen4-35B-A3B gguf/qwen4/tok_consts.bin
./build/quant/quantize/qwen4_ple_pack hf/Qwen4-35B-A3B gguf/qwen4/Qwen4-35B-A3B-ple-iq4nl128.engram4 --blk128

# 3. Quantize to 1-bit immutable base + MTP (activation-calibrated DQVL v4 + EF + q4_K + --mtp-vq -> GGUF)
./build/quant/quantize/qwen4_quantize hf/Qwen4-35B-A3B gguf/qwen4/Qwen4-35B-A3B-1bit \
  --1bit --mtp-vq --calib gguf/qwen4/calib_n15360
./build/quant/quantize/qwen4_to_gguf gguf/qwen4/Qwen4-35B-A3B-1bit hf/Qwen4-35B-A3B \
  gguf/qwen4/tok_consts.bin gguf/qwen4/Qwen4-35B-A3B-ple-iq4nl128.engram4 gguf/qwen4/Qwen4-35B-A3B-1bit.gguf

# 4. Stage A initialization (rb/gr) + Unified Minimal-Volume Stage A+B Joint Training (rb_jsd=0.5, rb_gr=1, rb_fp4=1 -> 25.09 MB)
./build/quant/amp/v41_amp_run gguf/qwen4/Qwen4-35B-A3B-1bit.gguf hf/Qwen4-35B-A3B \
  gguf/qwen4/corpus/stageA_fit_n15360.ids 15360 gguf/qwen4/Qwen4-35B-A3B-1bit-stageA \
  --rb gguf/qwen4/corpus/stageA_teacher_dump --capture-ye \
  --e2e-ref gguf/qwen4/corpus/teacher_stageA_fit_n15360.bin
bash quant/scripts/qwen4_eval/unified_ab_v1/run_train_unified_ab.sh

# 5. Distill matching ④ atop unified ② + QR+SVD rank-2 projection (1.31 MB) & run Gate 4 / 1 / 3 / 3B
bash quant/scripts/qwen4_eval/unified_ab_v1/run_cal4_svd_and_gates.sh

# 6. Export zero-residency BF16 vision sidecar (auto-discovered beside the base GGUF)
./build/quant/quantize/qwen4_to_gguf vision hf/Qwen4-35B-A3B gguf/qwen4/Qwen4-35B-A3B-1bit.vision.gguf
```

Engine license: [`LICENSE`](../LICENSE) (MIT). Base model weights: Qwen4-35B-A3B (`Apache-2.0`).
