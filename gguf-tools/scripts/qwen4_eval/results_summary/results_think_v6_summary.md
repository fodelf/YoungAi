# Qwen4-35B-A3B-1bit Full Evaluation Summary

Updated: `2026-12-12 15:37:13` · Overall: **4509 / 14651**

Config: Base (`①`) + Stage A+B (`②`) + Over-Refusal Cal (`④`) + Native MTP · `reasoning_effort=high`, `temp=0.0`, `presence_penalty=0.0`

| Benchmark | Done / Total | Correct | Accuracy (%) | Think Closed | Avg Out Tok | Eff. Speed | ETA |
|---|---:|---:|---:|---:|---:|---:|---:|
| `math500` | 500 / 500 | 447 | **89.40%** | 472/500 (94.4%) | 1206.9 | 110.7 t/s | 0.0 m |
| `cruxeval` | 800 / 800 | 711 | **88.88%** | 793/800 (99.1%) | 443.4 | 106.0 t/s | 0.0 m |
| `gsm8k` | 1319 / 1319 | 1255 | **95.15%** | 1317/1319 (99.8%) | 263.4 | 104.9 t/s | 0.0 m |
| `mmlu_pro` | 1890 / 12032 | 1227 | **64.92%** | 1745/1890 (92.3%) | 881.2 | 96.4 t/s | 1545.6 m |

## MMLU-Pro Per-Category Breakdown

| Category | Correct / Done | Accuracy (%) |
|---|---:|---:|
| business | 611 / 789 | 77.44% |
| law | 616 / 1101 | 55.95% |
