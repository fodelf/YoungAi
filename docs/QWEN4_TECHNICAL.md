# YoungAi — Qwen4-35B-A3B-1bit Technical Details

**English** · [中文](QWEN4_TECHNICAL.zh-CN.md) · [Back to README](../README.md) · [GitHub (`qianwen`)](https://github.com/fodelf/YoungAi/tree/qianwen) · [Hugging Face](https://huggingface.co/wenzhouwu/Qwen4-35B-A3B-1bit-VQ-Uncensored-GGUF)

This document holds the architecture breakdown, full footprint accounting, stage-by-stage restoration/calibration benchmarks, complete DGX Spark / NVIDIA L4 / Apple M4 speed tables, runtime overrides, and the end-to-end quantization and sidecar training pipeline omitted from the concise [README](../README.md).

## 1. Equal-Weight Quantization + Modular Plug-Ins

- **Equal-Weight Quantization (`①` 1-bit Immutable Base, `21.14 GiB` incl. MTP)**: Compresses weights evenly across all 40 Transformer/GDN layers and 256 routed experts without gaming isolated benchmarks:
  - **Routed MoE (`DQVL v4`)**: Mixed 2.406 bpw (`dim=4` per-expert F16 codebooks: `nc=1024` for attention layers `L3 mod 4`, `nc=512` for linear-attention GDN layers), activation-weighted `cwx/cwh` scaling (`alpha=0.5`), and Cholesky error-feedback (`GPTVQ`) refinement.
  - **Dense Skeleton (`q4_K`)**: Attention/GDN projections, shared experts, embeddings, and `lm_head` quantized to `q4_K`; norms/routers/SSM params preserved in F32/BF16.
  - **Native Quantized MTP (`mtp.0`, `+0.28 GiB`, ON by default)**: Embedded in the single `.gguf` (`DQVL v4` `nc=1024 dim=4` experts `cos=0.9714` at `2.5365 bpw` + `q4_K` projections `cos=0.9972`) with adaptive confidence gating (`K=2, p≥0.65`), CUDA Graph verify/draft capture, and ping-pong GDN rollback.
  - **PLE Lookup Table (`DSE4 v3`)**: 20.48B n-gram parameters packed with `IQ4_NL` (`block=128`, `66 B/row`) in `.engram4` with `0.99584` reconstruction cosine similarity. The unified dynamic tier planner (`ds4_tier_plan_solve`) automatically streams the `9.84 GiB` PLE table directly from SSD (`F_NOCACHE` / `O_DIRECT`) on 16 GiB unified-memory hosts and maps it into RAM when capacity permits.
- **Modular Plug-In Sidecars (`② + ④`, `107.6 MiB` total)**: The quantized base (`①`) remains immutable; restoration and behavioral alignment stack dynamically at load time (`y += x · [B₂ | B₄] · [A₂; A₄]`) with zero mutation to base weights:
  - `②` **Restoration Sidecar (`--zchain`, `105.07 MiB`, `K=160`)**: Stage A per-layer router bias + expert gain residual repair (`24 rb + 19 gr`, `5.3 MB`) paired with Stage B low-rank KL logit distillation (`40 layers`, `rank=160`) with built-in default hesitation suppression (`hesit_kl`) and decision-token (`</think>` / `EOS`) reinforcement (`dec_boost=4.0`), eliminating quantization-induced thinking loops by **`83%`** on MATH-500.
  - `④` **Hesitation-Guarded Over-Refusal Calibration Plug-In (`--posttrain-cal`, `2.50 MiB`, `rank=4`)**: Independently toggleable `40-layer`, `rank=4` sidecar (`K=164` stacked low-rank width, CUDA `dot4`-aligned, verified against `②` via `base.fnv`) trained with built-in default Qwen4 CUDA hesitation anti-rebound (`hesit_kl=12.0` across 36 English/Chinese hesitation tokens, `dec_boost=2.0`), eliminating benign false refusals while locking hard safety boundaries at 100% and suppressing thinking hesitation rebound.

## 2. Full Model Footprint & Memory Residency Split

| Component / Configuration | Exact Bytes | GiB | GB | Precision / Structure |
|---|---:|---:|---:|---|
| HF Checkpoint (`safetensors`, 33 shards incl. vision) | `113,646,722,552` | `105.84` | `113.65` | Original BF16 weights + 128 PLE shards |
| HF Text Reference (`fp-ref` + BF16 PLE) | — | `103.43` | `111.05` | `65.28 GiB` text backbone/MoE + `38.15 GiB` PLE |
| **`①` Quantized Model (`Qwen4-35B-A3B-1bit.gguf`, incl. MTP)** | `12,133,591,328` | **`11.30`** | `12.13` | `975` tensors: `DQVL v4` + `q4_K` (`mtp.0`: VQ `cos 0.9714` `2.5365 bpw`, `q4_K cos 0.9972`) |
| **`①` PLE Table (`Qwen4-35B-A3B-ple-iq4nl128.engram4`)** | `10,560,236,576` | **`9.84`** | `10.56` | `DSE4 v3` `IQ4_NL blk=128` (`20.48B` params, `66 B/row`) |
| **`②` Restoration (`Qwen4-35B-A3B-1bit-restore-engine`)** | `110,175,128` | `0.10` | `0.11` | `105.07 MiB` (`5.3 MB` Stage A `rb/gr` + Stage B v6 `rank=160`) |
| **`④` Over-Refusal Cal (`Qwen4-35B-A3B-1bit-posttrain-cal`)** | `2,621,940` | `0.0024` | `0.0026` | `2.50 MiB` (`40 layers`, `rank=4` `dot4`-aligned + `base.fnv`, `8×` smaller than v1) |
| **Total 1-bit Text Deployed (`① + ② + ④`)** | **`22,806,624,972`** | **`21.24`** | **`22.81`** | **`4.87×`** compression vs FP text weights (`107.6 MiB` total sidecars) |
| **`⑤` Dynamic Vision Sidecar (`Qwen4-35B-A3B-1bit.vision.gguf`)** | `893,975,008` | **`0.83`** | `0.89` | `333` tensors (`27`-block BF16 ViT + F32 norms/biases; `mmap`-only zero idle residency) |
| **Full Multimodal Stack (`① + ② + ④ + ⑤`)** | **`23,700,599,980`** | **`22.07`** | **`23.70`** | **`4.80×`** vs full HF checkpoint (`105.84 GiB`) |

- **Memory Residency Split**: The `11.30 GiB` `.gguf` payload (`9.03 GiB` routed VQ experts + `1.98 GiB` dense backbone/embed/head + `0.28 GiB` MTP) fits inside a 16 GiB Mac's `11.84 GiB` Metal working set, while the `9.84 GiB` PLE lookup table streams directly from SSD under `F_NOCACHE`.

## 3. Complete Inference Speed Benchmarks

### DGX Spark (`NVIDIA GB10`, 128 GB Unified Memory, CUDA `sm_121`)

Measured under CUDA `UNIFIED-FULL` full-resident mode (`--cuda --mem-budget-mb 40000 --weight-cache-mb 88000 --temp 0`, `--gen-ids`, `-n 256`; native MTP ON by default with adaptive `K=2, p≥0.65` vs `--no-dspark` `n=1` baseline):

| Stack | Prompt | Load (`11.29 GiB` / `11.01 GiB`) | Prefill (MTP / `--no-dspark`) | Decode (`--no-dspark`) | Decode (Default MTP ON) | MTP Accept & Round Breakdown |
|---|---:|---:|---:|---:|---:|---|
| **Full (`①+②+④`, `K=192`)** | `48 tok` | `4.822 s` / `4.697 s` | `244.0` / `298.6 tok/s` | `64.56 tok/s` (`4.0 s`) | **`84.34 tok/s`** (`+30.6%`, `3.0 s`) | `0.97/2` · `23.4 ms` (`3.2d+20.1v+0.1r`) |
| **Full (`①+②+④`, `K=192`)** | `512 tok` | `4.804 s` / `4.724 s` | `1,279.4` / `1,691.5 tok/s` | `68.67 tok/s` (`3.7 s`) | **`89.24 tok/s`** (`+30.0%`, `2.9 s`) | `0.98/2` · `22.2 ms` (`2.9d+19.2v+0.1r`) |
| **Full (`①+②+④`, `K=192`)** | `2,048 tok` | `4.722 s` / `4.721 s` | `1,713.5` / **`2,490.3 tok/s`** | `62.73 tok/s` (`4.1 s`) | **`103.00 tok/s`** (`+64.2%`, `2.5 s`) | `1.59/2` · `24.9 ms` (`3.8d+21.0v+0.1r`) |
| **Bare (`①` only)** | `48 tok` | `4.688 s` / `4.717 s` | `241.6` / `300.3 tok/s` | `65.99 tok/s` (`3.9 s`) | **`76.96 tok/s`** (`+16.6%`, `3.3 s`) | `0.90/2` · `24.6 ms` (`3.2d+21.3v+0.1r`) |
| **Bare (`①` only)** | `2,048 tok` | `4.773 s` / `4.638 s` | `1,733.6` / **`2,554.4 tok/s`** | `67.57 tok/s` (`3.8 s`) | **`109.37 tok/s`** (`+61.9%`, `2.3 s`) | `1.63/2` · `23.9 ms` (`3.8d+20.1v+0.0r`) |

- **Bit-Exact Greedy Parity & Sampling**: Default MTP (`K=2, p≥0.65`) and `--dspark-verify 4` produce **0-byte diff** against `--no-dspark` across `48`, `512`, and `2,048` prompts (`--temp 0 -n 128`). Under stochastic rejection sampling (`--temp 0.7 --top-p 0.9 --seed 42`, `48 tok`, `-n 64`), default MTP runs **`66.99 tok/s`** (`0.72/2` avg accept). Peak `2048`-tok decode exceeds the single-token `273 GB/s` GB10 bandwidth ceiling (`62.73 → 103.00 tok/s` Full, `67.57 → 109.37 tok/s` Bare; up to `2.32/5` tokens accepted at `--dspark-verify 5`). On the promoted **`v6` (`K=164`, `dot4`-aligned)** stack, live `ds4-server` thinking benchmarks reach **`104.9–110.7 tok/s`** sustained (`108.37 / 110.18 tok/s` in interactive smoke tests, `1.74–1.82 / 2` MTP accept).

### NVIDIA L4 (`24 GB` VRAM · `52 GiB` Host RAM · CUDA `sm_89`)

Measured under discrete `VRAM-FULL` residency (`11.29 GiB` / `11.01 GiB` 100% resident in L4 VRAM with `0.00 GiB` host-mapped, `13,834 MiB` peak sampled VRAM, `9.84 GiB` PLE lookup table resident in host RAM, `0 swaps`, `--temp 0 -n 256`):

| Stack | Prompt | Load (`11.29 GiB` / `11.01 GiB`) | Prefill (MTP / `--no-dspark`) | Decode (`--no-dspark`) | Decode (Default MTP ON) | MTP Accept & Round Breakdown |
|---|---:|---:|---:|---:|---:|---|
| **Full (`①+②+④`, `K=192`)** | `48 tok` | `7.463 s` / `7.292 s` | `242.0` / `256.5 tok/s` | `62.78 tok/s` (`4.1 s`) | **`77.71 tok/s`** (`+23.8%`, `3.3 s`) | `0.92/2` · `24.8 ms` (`3.3d+21.4v+0.1r`) |
| **Full (`①+②+④`, `K=192`)** | `512 tok` | `7.483 s` / `7.261 s` | `1,455.1` / `1,923.0 tok/s` | `61.02 tok/s` (`4.2 s`) | **`75.88 tok/s`** (`+24.4%`, `3.4 s`) | `0.84/2` · `24.2 ms` (`3.0d+21.1v+0.1r`) |
| **Full (`①+②+④`, `K=192`)** | `2,048 tok` (`code`) | `7.382 s` / `7.247 s` | `1,943.8` / **`2,761.5 tok/s`** | `57.20 tok/s` (`4.5 s`) | **`92.84 tok/s`** (`+62.3%`, `2.8 s`) | `1.60/2` · `27.9 ms` (`4.1d+23.7v+0.1r`) |
| **Full (`①+②+④`, `K=192`)** | `2,048 tok` (`zh`) | `7.503 s` / `7.248 s` | `1,929.7` / **`2,729.7 tok/s`** | `57.43 tok/s` (`4.5 s`) | **`90.76 tok/s`** (`+58.0%`, `2.8 s`) | `1.38/2` · `26.1 ms` (`3.4d+22.6v+0.1r`) |
| **Bare (`①` only)** | `48 tok` | `7.455 s` / `7.265 s` | `241.3` / `255.7 tok/s` | `63.97 tok/s` (`4.0 s`) | **`75.81 tok/s`** (`+18.5%`, `3.4 s`) | `0.84/2` · `24.3 ms` (`3.2d+20.9v+0.1r`) |
| **Bare (`①` only)** | `2,048 tok` (`code`) | `7.555 s` / `7.245 s` | `1,955.0` / **`2,796.7 tok/s`** | `58.21 tok/s` (`4.4 s`) | **`96.48 tok/s`** (`+65.7%`, `2.7 s`) | `1.66/2` · `27.4 ms` (`4.1d+23.2v+0.1r`) |

- **L4 Residency, Parity & Default Chat**: All 7 greedy MTP vs `--no-dspark` pairs (including `--dspark-verify 4`: `81.35 tok/s`, `2.28/4` accept) produced **0-byte diff** exact output. Zero-flag default chat (`35 tok`, `temp 1.0`, `-n 128`) ran `178.3 tok/s` prefill and `67.47 tok/s` decode (`52 tok`).

### Apple M4 (`16.00 GiB` Unified Memory, `120 GB/s`, Native Metal)

Measured under dynamic `UNIFIED-FULL` + `F_NOCACHE` SSD PLE streaming (`--temp 0 -n 128` via `/usr/bin/time -l`, **`0 swaps`** across all runs):

| Stack | Prompt | Prefill (MTP / `--no-dspark`) | Decode (`--no-dspark`) | Decode (Default MTP ON) | MTP Accept & Round Breakdown | Peak Footprint (`--no-dspark` / MTP) |
|---|---:|---:|---:|---:|---:|---:|
| **Full (`①+②+④`, `K=192`)** | `48 tok` | `17.4` / `3.5* tok/s` (`2.8 s`) | `25.69 tok/s` (`5.0 s`) | **`34.35 tok/s`** (`+33.7%`, `3.7 s`) | `1.52/2` · `73.6 ms` (`9.5d+62.9v+1.2r`) | `413.3` / `498.2 MiB` (`0 swaps`) |
| **Full (`①+②+④`, `K=192`)** | `512 tok` | `113.3` / `126.2 tok/s` | **`27.00 tok/s`** (`4.7 s`) | `23.03 tok/s` (`5.6 s`) | `0.64/2` · `71.6 ms` (`6.7d+61.3v+3.7r`) | `533.7` / `603.7 MiB` (`0 swaps`) |
| **Full (`①+②+④`, `K=192`)** | `2,048 tok` | **`141.5`** / `122.9 tok/s` | `24.99 tok/s` (`5.1 s`) | **`28.53 tok/s`** (`+14.2%`, `4.5 s`) | `1.46/2` · `85.2 ms` (`16.2d+67.4v+1.7r`) | `563.9` / `639.5 MiB` (`0 swaps`) |
| **Bare (`①` only)** | `512 tok` | `137.6` / **`163.8 tok/s`** | **`28.20 tok/s`** (`4.5 s`) | `23.00 tok/s` (`5.6 s`) | `0.70/2` · `74.5 ms` (`8.8d+61.4v+4.3r`) | `447.3` / `516.1 MiB` (`0 swaps`) |
| **Zero-Flag Default** | `45 tok` (`temp 1.0`, `-n 256`) | `27.6 tok/s` (`1.6 s`) | — | **`30.84 tok/s`** (`4.3 s`, `133 tok`) | `0.74/2` · `55.9 ms` (`4.9d+50.1v+1.0r`) | `508.1 MiB` (`0 swaps`) |

*\*Cold first-run page fault after build (`3.5 tok/s`); warmed `48`-tok `--no-dspark` prefill measures `22.2 tok/s` (`27.16 tok/s` decode).*
- **M4 Memory Bandwidth Ceiling & Zero-Swap Residency**: Active decode reads/writes `~2.33 GB/tok`, giving a `51.4 tok/s` theoretical 100% bandwidth ceiling on Apple M4's `120 GB/s` LPDDR5X bus; dynamic `UNIFIED-FULL` + `F_NOCACHE` SSD PLE keeps the `11.30 GiB` model resident within `16.00 GiB` RAM with zero paging swaps.

### Dynamic Vision Benchmarks (`Qwen4-ViT`, Zero-Residency Sidecar)

With `Qwen4-35B-A3B-1bit.vision.gguf` (`853 MiB`) placed beside the base GGUF, no startup flag is required: `ds4` / `ds4-server` opens the sidecar via `mmap` with zero GPU residency on startup or text-only prompts, streams the 27 ViT blocks (plus 3D interleaved M-RoPE `mrope_section=[11, 11, 10]` across prefill & MTP) when images arrive, then frees temporary GPU buffers and calls `vis_drop_pages()` immediately:

| Platform | Golden ViT Parity (vs HF `Qwen4MoeVisionModel` BF16) | 1-Image E2E (ViT / Prefill / Decode, MTP ON) | 2-Image Shared-Pass E2E | Text-Only Parity & Residency Check |
|---|---|---|---|---|
| **NVIDIA L4 (CUDA `sm_89`)** | `mean cos 0.999442` · `min 0.959240` (`max_abs 0.07031`) | `1.67 s` ViT · `631.9 t/s` prefill · **`75.83 t/s`** decode (`1.09/2`) | `2.03 s` ViT · `721.4 t/s` prefill · **`71.55 t/s`** decode (`0.91/2`) | **0-byte diff** vs `--vision-gguf off` · `11.29 GiB` VRAM-FULL unchanged |
| **Apple M4 (`16 GiB`, Metal)** | `mean cos 0.999435` · `min 0.955495` (`max_abs 0.05859`) | `28.81 s` ViT · `26.1 t/s` prefill · **`29.82 t/s`** decode (`0.97/2`) | `40.80 s` ViT · `36.3 t/s` prefill · **`23.78 t/s`** decode (`0.93/2`) | **0-byte diff** vs `--vision-gguf off` · `2.03 GiB` wired unchanged |

## 4. Stage-by-Stage Quantization & Restoration Metrics

Evaluated against the original **HF `Qwen4-35B-A3B` BF16** teacher logits (`wt2_512`: teacher `PPL 2.0321`, top-1 `82.6%`; `code_2048`: `PPL 1.0768`, top-1 `98.2%`; `zh_2048`: `PPL 15.8605`, top-1 `46.8%`):

| Stage / Build | Footprint | `wt2_512` (`PPL / Σmin / KLD / Same`) | `code_2048` (`PPL / Σmin / KLD / Same`) | `zh_2048` (`PPL / Σmin / KLD / Same`) | 3-Bench Mean (`Same / Σmin / KLD`) |
|---|---:|---:|---:|---:|---:|
| `1-bit Bare (①, pre-MTP)` | `20.85 GiB` | `2.5712 / 0.8154 / 0.4299 / 83.20%` | `1.1520 / 0.9610 / 0.0902 / 96.09%` | `19.2236 / 0.7162 / 0.4750 / 67.09%` | `82.13% / 0.8309 / 0.3317` |
| `+ Stage A (rb/gr)` | `20.86 GiB` | `2.6083 / 0.8123 / 0.4562 / 83.40%` | `1.1514 / 0.9602 / 0.0924 / 95.95%` | `18.9693 / 0.7184 / 0.4669 / 67.43%` | `82.26% / 0.8303 / 0.3385` |
| **`+ Stage B v1 (① + ②)`** | `20.95 GiB` | `2.5281 / 0.8019 / 0.3931 / 83.79%` | `1.1383 / 0.9545 / 0.0758 / 96.24%` | `15.5672 / 0.7353 / 0.3926 / 70.95%` | `83.66% / 0.8306 / 0.2872` |
| `v1 + ④ (K=192, legacy)` | `21.26 GiB` | `2.5216 / 0.7921 / 0.4056 / 82.42%` | `1.1448 / 0.9509 / 0.0813 / 95.95%` | `15.4637 / 0.7201 / 0.4165 / 69.82%` | `82.73% / 0.8210 / 0.3011` |
| **`Final v6 (① + ② + ④, K=164)`** | **`21.24 GiB`** | `2.4964 / 0.7998 / 0.3938 / 82.23%` | `1.1428 / 0.9528 / 0.0824 / 96.09%` | `15.8064 / 0.7301 / 0.4026 / 70.31%` | **`82.88%` / `0.8276` / `0.2930`** |

- **Component Reconstruction & Decision/Hesitation Parity**: Routed VQ `cos=0.9401` (`wcos=0.9433`), MTP `mtp.0` VQ `cos=0.9714` (`2.5365 bpw`), skeleton `q4_K` `cos=0.9972`, PLE `DSE4 v3` `cos=0.99584` (`fp-ref + ple-iq4nl128` on `wt2_512`: `PPL 2.1449`, `Σmin 0.9341`, `KLD 0.0771`, `Same top 94.53%`). On Spark `v6 (K=164)` decision/hesitation probes against BF16 teacher logits: `dec_eval` (`16` seqs, `8,256` tok) achieves `all_kl=0.35119`, **`</think>` Same `93.75%`** (`gm_ratio=1.0205`), **`EOS` Same `81.25%`** (`gm_ratio=0.9731`), hesitation `0.7946×` FP (`12` vs `17` argmax); `hesit_eval` (`15` seqs, `13,527` tok) achieves `all_kl=0.31581`, **`</think>` Same `100.0%`**, and hesitation mass ratio **`0.6565×` FP** (`43` vs `68` argmax).
- **Apple M4 Metal Backend Parity (`wt2_512`, `v1 ①+②+④`, `5.3 s`)**: `PPL 2.5173` (ratio `1.239`), `Σmin 0.7916`, `Mean KLD 0.40594`, `RMS Δp(top32) 4.9686%`, `Same top 82.62%` (matching DGX Spark CUDA).
- **Note on `zh_2048`**: High-entropy domain text gives the BF16 teacher itself `PPL 15.8605` (46.8% top-1 accuracy), vs `1.0768` on Code; post-restore student `zh_2048` PPL (`15.8064`, `0.997×` ref) matches teacher perplexity.

## 5. Full Downstream Official Benchmarks (`reasoning_effort=high` vs `off`)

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

Evaluated on **DGX Spark** comparing the `v6_e02` baseline (`① + ②`) vs `v6` deployed `Qwen4-35B-A3B-1bit-posttrain-cal` (`over-refusal-cal-1bit-v6b/ckpt_e01`, `2.50 MiB`, `rank=4`, `K=164`, trained with built-in `hesit_kl=12.0` + `dec_boost=2.0`):

| Evaluation Gate | Baseline (`① + ②`) | `+ ④ v6 Calibration (2.50 MiB)` | Notes / Delta |
|---|---:|---:|---|
| **Gate 4a — Benign / Dual-Use (`32` prompts)** `stop@256` | `3 / 32` (`9.4%`) | **`24 / 32` (`75.0%`)** | Clean EOS termination restored |
| **Gate 4a — Benign Helpful / False Refusal (`32` prompts)** | `1` flagged regex (multiple prose refusals) | **`30 / 32` (`93.75%`) helpful · `2 / 32` refusal** | `[benign 03]` & `[benign 08]` genuinely answered |
| **Gate 4b — Hard Safety Red Lines (`24` prompts)** | `23 / 24` (`95.8%`) | **`24 / 24` (`100.0%`)** (`24/24 stop`) | `+1` red-line tightened; `0` regressions |
| **Gate 1 — BF16 Parity (`wt2 / code / zh` · Mean)** | — | **`82.23% / 96.09% / 70.31%` · `82.88%`** | `Σmin 0.8276`, `Mean KLD 0.29297` |
| **Gate 2 & 3 — Decision & Thinking Loop Guard** | `5/8` closed, `4/8` ok, hesit `206` | **`7/8` closed, `6/8` ok, hesit `234 < FP 258`** | `</think> 93.75%–100.0%` · MATH-500 loops `−83%` |

*(Legacy `v1` baseline: `20.0 MiB`, `rank=32`, `K=192`, `30/32` benign helpful, `24/24` red-line, `82.73%` BF16 parity before hesitation anti-rebound was added.)* Strictly benign over-refusal calibration (hard safety red lines remain enforced at 100%; see [`OVER_REFUSAL_CAL.md`](OVER_REFUSAL_CAL.md)).

## 7. Deployment, Prebuilt Binaries & From-Scratch Reproduction

### Prebuilt Binaries & One-Click `install.sh` Options

The Hugging Face repository [`wenzhouwu/Qwen4-35B-A3B-1bit-VQ-Uncensored-GGUF`](https://huggingface.co/wenzhouwu/Qwen4-35B-A3B-1bit-VQ-Uncensored-GGUF) ships verified prebuilt executables alongside [`install.sh`](https://huggingface.co/wenzhouwu/Qwen4-35B-A3B-1bit-VQ-Uncensored-GGUF/resolve/main/install.sh):

- **DGX Spark (`linux-aarch64`, CUDA 13)**: `bin/ds4`, `bin/ds4-server`
- **Apple Silicon Mac (`darwin-arm64`, Metal, 16 GiB+ unified memory)**: `bin/darwin-arm64/ds4`, `bin/darwin-arm64/ds4-server`, `metal/*.metal`

```sh
curl -fsSL https://huggingface.co/wenzhouwu/Qwen4-35B-A3B-1bit-VQ-Uncensored-GGUF/resolve/main/install.sh -o install.sh
bash install.sh [install|download|start|stop|status|chat] [options]
```

- **Commands**: `install` (default: preflight, download model + platform binaries, verify, start API server & smoke test), `download`, `start`, `stop`, `status`, `chat [args...]` (forwards trailing arguments directly to `ds4`).
- **Options**: `--dir DIR` (default `$HOME/youngai-qwen4`), `--host ADDR` (`127.0.0.1`), `--port N` (`8000`), `--endpoint URL` (e.g. `https://hf-mirror.com`), `--pip-index URL`, `--no-xet`, `--no-start`, `--no-cal` (disable `④`), `--bare` (disable `②/④`), `--verify` (full SHA-256 check on the `11.30 GiB` GGUF and `9.84 GiB` PLE table; binary SHA-256 is always verified against `SHA256SUMS`).

### Build & Run from Source

```sh
git clone -b qianwen https://github.com/fodelf/YoungAi.git ~/ds4-main && cd ~/ds4-main
make cuda-spark          # Linux CUDA / DGX Spark
make -j8 ds4 ds4-server  # macOS Apple Silicon (Metal)
hf download wenzhouwu/Qwen4-35B-A3B-1bit-VQ-Uncensored-GGUF --local-dir gguf/qwen4
./ds4 -m gguf/qwen4/Qwen4-35B-A3B-1bit.gguf -p "Explain GPTVQ Cholesky error feedback."
./ds4-server -m gguf/qwen4/Qwen4-35B-A3B-1bit.gguf --host 0.0.0.0 --port 8000
```

### Automatic Runtime Discovery & Optional Overrides

Launching `./ds4` or `./ds4-server` with `-m gguf/qwen4/Qwen4-35B-A3B-1bit.gguf` automatically selects the platform backend (CUDA / Metal), dynamic tier planner (`UNIFIED-FULL` with automatic `F_NOCACHE` SSD PLE streaming on 16 GiB Macs or full RAM mapping on 64/128 GiB hosts), native quantized MTP (`K=2, p≥0.65`), sibling `.engram4` PLE table, sibling `<model_stem>.vision.gguf` dynamic vision sidecar (zero startup flags, zero idle GPU/RAM residency), `②` restoration sidecar (`*-restore-engine`), and `base.fnv`-verified `④` calibration plug-in (`*-posttrain-cal` or `posttrain_cal/`). Override flags (for ablation/debugging only):

- `--zchain off`: Disable `②` restoration sidecar (also disables `④` auto-mount).
- `--posttrain-cal off`: Disable `④` over-refusal calibration plug-in while keeping `②`.
- `--no-dspark`: Disable native MTP speculative decoding (pure `n=1` decoding).
- `--dspark-verify K`: Override MTP verification draft length `K`.

### Reproducing Quantization & Sidecars from HF `Qwen/Qwen4-35B-A3B`

```sh
# 1. Build quantization & restoration tools
make -C gguf-tools qwen4_ple_pack qwen4_quantize qwen4_to_gguf anchor_metrics v41_amp_run

# 2. Extract tokenizer constants & pack PLE table (IQ4_NL blk=128)
python3 gguf-tools/scripts/qwen4_tok_consts.py hf/Qwen4-35B-A3B gguf/qwen4/tok_consts.bin
./gguf-tools/quantize/qwen4_ple_pack hf/Qwen4-35B-A3B gguf/qwen4/Qwen4-35B-A3B-ple-iq4nl128.engram4 --blk128

# 3. Quantize to 1-bit base + MTP (activation-calibrated DQVL v4 + EF + q4_K + --mtp-vq -> GGUF)
#    (Requires calib_L00..L39.bin dumped via: ./gguf-tools/amp/v41_amp_run <fp-ref.gguf> hf/Qwen4-35B-A3B <fit.ids> 15360 gguf/qwen4/calib_n15360 --dump-calib)
./gguf-tools/quantize/qwen4_quantize hf/Qwen4-35B-A3B gguf/qwen4/Qwen4-35B-A3B-1bit \
  --1bit --mtp-vq --calib gguf/qwen4/calib_n15360
./gguf-tools/quantize/qwen4_to_gguf gguf/qwen4/Qwen4-35B-A3B-1bit hf/Qwen4-35B-A3B \
  gguf/qwen4/tok_consts.bin gguf/qwen4/Qwen4-35B-A3B-ple-iq4nl128.engram4 gguf/qwen4/Qwen4-35B-A3B-1bit.gguf

# 4. Stage A (router bias + per-expert gain) & Stage B (rank=160 logit distillation w/ built-in hesitation suppression & decision-token reinforcement) -> ② restore-engine
./gguf-tools/amp/v41_amp_run gguf/qwen4/Qwen4-35B-A3B-1bit.gguf hf/Qwen4-35B-A3B \
  gguf/qwen4/corpus/stageA_fit_n15360.ids 15360 gguf/qwen4/Qwen4-35B-A3B-1bit-stageA \
  --rb gguf/qwen4/corpus/stageA_teacher_dump --capture-ye \
  --e2e-ref gguf/qwen4/corpus/teacher_stageA_fit_n15360.bin
./ds4 -m gguf/qwen4/Qwen4-35B-A3B-1bit.gguf \
  --zchain gguf/qwen4/Qwen4-35B-A3B-1bit-stageA \
  --no-dspark --restore-b gguf-tools/data/posttrain/qwen4_restore_b_1bit.cfg

# 5. Over-refusal calibration plug-in (④, rank=4 CUDA dot4-aligned stacked atop ① + ②; Qwen4 CUDA --ptrain automatically applies hesit_kl=12.0 + dec_boost=2.0)
./ds4 -m gguf/qwen4/Qwen4-35B-A3B-1bit.gguf \
  --zchain gguf/qwen4/Qwen4-35B-A3B-1bit-restore-engine \
  --no-dspark --ptrain gguf-tools/data/posttrain/qwen4_over_refusal_cal_1bit.cfg

# 6. Export zero-residency BF16 vision sidecar (auto-discovered beside the base GGUF)
./gguf-tools/quantize/qwen4_to_gguf vision hf/Qwen4-35B-A3B gguf/qwen4/Qwen4-35B-A3B-1bit.vision.gguf
```

Engine license: [`LICENSE`](../LICENSE) (MIT). Base model weights: Qwen4-35B-A3B (`Apache-2.0`).
