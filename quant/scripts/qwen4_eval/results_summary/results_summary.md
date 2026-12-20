# Qwen4-35B-A3B-1bit Full Evaluation Summary

Updated: `2026-12-11 06:27:34` · Overall: **14651 / 14651**

Config: Base (`①`) + Stage A+B (`②`) + Over-Refusal Cal (`④`) + Native MTP · `reasoning_effort=off`, `temp=0.0`, `presence_penalty=0.0` · MMLU-Pro: 5-shot CoT

| Benchmark | Done / Total | Correct | Accuracy (%) | Avg Out Tok | Eff. Speed | ETA |
|---|---:|---:|---:|---:|---:|---:|
| `math500` | 500 / 500 | 390 | **78.00%** | 425.8 | 103.8 t/s | 0.0 m |
| `cruxeval` | 800 / 800 | 610 | **76.25%** | 243.4 | 96.7 t/s | 0.0 m |
| `gsm8k` | 1319 / 1319 | 1222 | **92.65%** | 101.1 | 90.2 t/s | 0.0 m |
| `mmlu_pro` | 12032 / 12032 | 8008 | **66.56%** | 114.5 | 60.4 t/s | 0.0 m |

## MMLU-Pro Per-Category Breakdown

| Category | Correct / Done | Accuracy (%) |
|---|---:|---:|
| biology | 596 / 717 | 83.12% |
| business | 535 / 789 | 67.81% |
| chemistry | 746 / 1132 | 65.90% |
| computer science | 289 / 410 | 70.49% |
| economics | 656 / 844 | 77.73% |
| engineering | 523 / 969 | 53.97% |
| health | 593 / 818 | 72.49% |
| history | 228 / 381 | 59.84% |
| law | 495 / 1101 | 44.96% |
| math | 1003 / 1351 | 74.24% |
| other | 569 / 924 | 61.58% |
| philosophy | 306 / 499 | 61.32% |
| physics | 874 / 1299 | 67.28% |
| psychology | 595 / 798 | 74.56% |
