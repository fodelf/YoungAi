#!/usr/bin/env bash
set -euo pipefail
V4=/home/fodelf/qwen4_eval/stageB_v4
V3=/home/fodelf/qwen4_eval/stageB_v3
AMP=/home/fodelf/ds4-main/gguf-tools/amp/v41_amp_run
FP_GGUF=/home/fodelf/ds4-main/gguf/qwen4/Qwen4-35B-A3B-fp-ref.gguf
HF_DIR=/home/fodelf/ds4-main/hf/Qwen4-35B-A3B
PY=/home/fodelf/qwen4env/bin/python3

echo "=== Generating stageB_v4_hesit_eval_fp_top64.ptf1 ==="
"$AMP" "$FP_GGUF" "$HF_DIR" /dev/null 0 /tmp/ptf1_v4_ev \
    --engram-dir "$HF_DIR" \
    --make-ptf1 "$V4/stageB_v4_hesit_eval.seqs" "$V4/stageB_v4_hesit_eval_fp_top64.ptf1" 64

echo "=== Generating stageB_v4_train_fp_top64.ptf1 ==="
"$AMP" "$FP_GGUF" "$HF_DIR" /dev/null 0 /tmp/ptf1_v4_tr \
    --engram-dir "$HF_DIR" \
    --make-ptf1 "$V4/stageB_v4_train.seqs" "$V4/stageB_v4_train_fp_top64.ptf1" 64

echo "=== Auditing eval PTF1 ==="
"$PY" "$V3/audit_ptf1.py" --mode audit \
    --ptf1 "$V4/stageB_v4_hesit_eval_fp_top64.ptf1" \
    --jsonl "$V4/stageB_v4_hesit_eval.jsonl"

echo "=== Auditing train PTF1 ==="
"$PY" "$V3/audit_ptf1.py" --mode audit \
    --ptf1 "$V4/stageB_v4_train_fp_top64.ptf1" \
    --jsonl "$V4/stageB_v4_train.jsonl" \
    --min-think-end-p 0.3 \
    --prune-out "$V4/stageB_v4_train_clean.jsonl"

echo "PTF1_DONE"
