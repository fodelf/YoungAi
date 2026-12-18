# Qwen4-35B-A3B 1-bit `qianwen` Branch & Stage B `v3`–`v7c` Archive

**Date**: 2026-12-14  
**Branch**: `qianwen` (base engine commit: `ec2a3717`)  
**Archived scripts**: [`gguf-tools/scripts/qwen4_eval/`](../../gguf-tools/scripts/qwen4_eval/)

This archive snapshots the complete reproducible evaluation harness, zero-leakage data generation scripts, confidence-gated hybrid `.ptf1` builders, and Stage B `v3`–`v7c` training/gate scripts developed on the `qianwen` branch. Formal weights in `/home/fodelf/ds4-main/gguf/qwen4/` remain on the verified `v6` stack (`K=160` + `cal4 rank=4`, `K_total=164`).

---

## 1. Directory Layout (`gguf-tools/scripts/qwen4_eval/`)

- Top-level harness & server launchers:
  - `run_eval.py`, `prep_qwen4_eval_data.py`, `run_all.sh`, `run_think*.sh`, `start_qwen4*_server.sh`
  - `results_summary/`: saved `summary.md` reports for `off` (`results`), `v1` (`results_think_pre_stageB_v3`), `v3` (`results_think_v3`), and `v6` (`results_think_v6`)
- `stageB_v3/` – `stageB_v6/`:
  - `stageB_v3/audit_ptf1.py`, `stageB_v4/gate2_hesit_eval.py`, `stageB_v4/run_gate3_v4.py`, `stageB_v6/` (`v6` Stage B + `cal4v6b_e01` training & Gate 4 scripts)
- `stageB_v7/`:
  - **`v7a` (`K=252` pure BF16-FP backbone)**: `v7_common.py`, `v7_gen_{code_math,mcq,extra}.py`, `collect_{student,fp}_v7.py`, `build_v7_data.py`, `audit_v7_leak.py`, `run_step3_ptf1_v7.sh`, `run_train_v7a.sh`
  - **`v7b` (`K=252 -> 284` EWC + synthetic Beyond-FP pack)**: `v7b_gen_beyond_{code,math,mcq}.py`, `v7b_build_pack.py`, `v7b_blend_ptf1.py`, `run_step3_v7b_ptf1.sh`, `run_train_v7b.sh`
  - **`v7c` (`K=252 -> 284` EWC + natural BF16-FP hint-distilled Beyond-FP pack)**: `v7c_gen_natural_traces.py`, `v7c_blend_ptf1.py`, `run_step1_v7c_gen.sh`, `run_step2_v7c_ptf1.sh`, `run_train_v7c.sh`
  - **Verification & gating**: `run_gates_1_2_v7.sh`, `run_gate3_v7.sh`, `run_gate3b_v7.{py,sh}`, `run_gate4_v7.{py,sh}`, `run_gate5_check.sh`, `run_train_cal4_v7.sh`, `check_v7_mcnemar.py`

---

## 2. Verified Experiment Log (`v1` -> `v6` -> `v7a` -> `v7b` -> `v7c`)

### Shipped Formal `v6` 4-Benchmark Baseline (`thinking=high`, MTP ON)
- **MATH-500**: `447/500` (**`89.40%`**)
- **CRUXEval-O**: `711/800` (**`88.88%`**)
- **GSM8K**: `1255/1319` (**`95.15%`**)
- **MMLU-Pro (`n=1890`)**: `business 611/789 (77.44%)` + `law 616/1101 (55.95%)` = **`64.92%`**
- **Gate 3B (39 unseen Beyond-FP frontier probes)**: `30/39` (**`76.92%`**; `code 10/15, math 9/12, mcq 11/12, hesit=27, 103.18 t/s`)

### Stage B `v7` Progression (All `cal=off` except `v6_shipped` / `fp_ref`)

| Arm | `K` | Gate 1 `wt2` (PPL / KLD / `Σmin` / Same) | Gate 1 `code` (`Σmin` / Same) | Gate 1 `zh` (`Σmin` / Same) | Gate 3 (8 hard loops) | Gate 3B (39 unseen Beyond-FP) |
|---|---:|---|---|---|---|---|
| `v1` (`old_v2`) | 160 | `2.5035 / 0.39246 / 0.8037 / 83.59%` | `0.9542 / 96.34%` | `0.7346 / 71.09%` | — | — |
| `v6_e02` (`cal=off`) | 160 | `2.4839 / 0.38421 / 0.8035 / 82.03%` | `0.9549 / 96.24%` | `0.7361 / 70.61%` | `5/8 cl, 4/8 ok` (`cal=on: 7/8 cl, 6/8 ok`) | `30/39 (76.92%)` *(cal=on)* |
| `v7a_e01` (pure FP) | 252 | `2.5434 / 0.38547 / 0.8021 / 83.20%` | `0.9538 / 96.39%` | `0.7372 / 71.24%` | **`6/8 cl, 5/8 ok`** (`hes=65`) | `31/39 (79.49%)` (`code 8/15, math 11/12, mcq 12/12`) |
| `v7b_e01` (synth ep1) | 284 | `2.5486 / 0.38596 / 0.8030 / 83.40%` | `0.9554 / 96.09%` | `0.7379 / 71.19%` | `5/8 cl, 4/8 ok` (`hes=133`) | `33/39 (84.62%)` (`code 10/15, math 12/12, mcq 11/12`) |
| `v7b_e02` (synth ep2) | 284 | `2.5017 / 0.37274 / 0.8089 / 83.40%` | `0.9565 / 96.39%` | `0.7394 / 71.68%` | `7/8 cl, 3/8 ok` *(template overfit)* | `31/39 (79.49%)` *(solved FP-miss `PB01`, 10/15 template hits)* |
| **`v7c_e02` (natural ep2)** | **284** | **`2.4863 / 0.36854 / 0.8094 / 83.20%`** | **`0.9579 / 96.44%`** | **`0.7403 / 71.88%`** | *(pending resume)* | *(pending resume)* |
| `BF16 FP` (`fp_ref`) | ref | ref | ref | ref | ref | `36/39 (92.31%)` (`code 12/15, math 12/12, mcq 12/12, 26.39 t/s`) |

### Key Diagnostic Finding (`v7b` -> `v7c`)
- `v7b`'s architecture (`K=252 -> 284` rank expansion + decoupled EWC `rb_anchor=20` + `lr=2e-5` + 769 pure FP replay) improved Gate 1/2 across the board, but hand-written synthetic Beyond-FP traces (`60–120` tok with fixed openings) plus aggressive `alpha=0.85` blending on `51.6%` of tokens caused `10/15` Gate 3B code prompts in `v7b_e02` to collapse into rushed 1-paragraph template mode.
- `v7c` replaced those synthetic texts with **`236/246` natural BF16-FP self-distilled oracle-verified traces** (`code 91, math 74, mcq 71`, `0` 12g/16g overlap against all test/val/eval/judge/probe sets, `AUDIT_V7_LEAK_PASS`) and surgical blending (**`92.32%` pure BF16-FP `alpha=0.0`**, only `5.68%` at `alpha=0.30`, `1.55%` at `alpha=0.60`, `0.45%` decision nudge).
- Training `v7c` completed both epochs (`train_kl: 0.13318 -> 0.11026 -> 0.09894`; `decision kl: 0.07373 -> 0.05348 -> 0.04520`) and set new all-time highs on `v7c_e02` Gate 1 (`wt2 Σmin 0.8094 / KLD 0.36854`, `code Σmin 0.9579 / 96.44%`, `zh Σmin 0.7403 / 71.88%`).

---

## 3. Exact Resume Point on Spark (`ssh spark`)

All `v7c` weights and datasets are saved intact under `/home/fodelf/qwen4_eval/stageB_v7/`:
- Assembled Stage B `②` checkpoints (84 files each): `v7c_e01`, `v7c_e02`
- Raw checkpoints + Fisher: `run_v7c/ckpt_e01`, `run_v7c/ckpt_e02`
- Zero-leakage training dataset + PTF1: `stageB_v7c_train.jsonl` (`1,005` rows), `stageB_v7c_train_top64.ptf1`

To resume later without re-training `v7c`:
1. Finish Gates 1 & 2 on `v7c_e02` (interrupted at Gate 2A) and run Gate 3 + Gate 3B on `v7c_e01` and `v7c_e02` (`cal=off`) to pick `V7_BEST`.
2. Train `④ cal4` (`run_train_cal4_v7.sh <V7_BEST>`) and verify Gates 1–5 (`cal=on`; ensure `run_gate5_check.sh` also symlinks `Qwen4-35B-A3B-ple-iq4nl128.engram4` into `$STG`).
3. Run full benchmarks (`run_think_v7.sh <V7_BEST> <CAL4_BEST> math500`, `check_v7_mcnemar.py`, then `cruxeval,gsm8k` and `mmlu_pro` with `--limit 1890`).
4. Before formally promoting `K=284 + cal4 = 288`, update `src/core/core_qwen4_auto.c:266` (`192ull -> 296ull`) and rebuild Mac (`make`) + Spark (`make CUDA_ARCH=native`).
