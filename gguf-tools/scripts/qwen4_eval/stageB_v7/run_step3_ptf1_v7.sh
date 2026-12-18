#!/usr/bin/env bash
set -euo pipefail
V7=/home/fodelf/qwen4_eval/stageB_v7
V3=/home/fodelf/qwen4_eval/stageB_v3
PY=/home/fodelf/qwen4env/bin/python3
BIN=/home/fodelf/qwen4_eval/bin/ds4
AMP=/home/fodelf/ds4-main/gguf-tools/amp/v41_amp_run
BASE1=/home/fodelf/ds4-main/gguf/qwen4/Qwen4-35B-A3B-1bit.gguf
FP_GGUF=/home/fodelf/ds4-main/gguf/qwen4/Qwen4-35B-A3B-fp-ref.gguf
HF_DIR=/home/fodelf/ds4-main/hf/Qwen4-35B-A3B

echo "=== 1. Prepare stageB_v7_train.jsonl & v7_new_only.jsonl ==="
PYTHONPATH="$V7" "$PY" "$V7/build_v7_data.py" --mode prepare

echo "=== 2. Dump .seqs for v7_new_only.jsonl ==="
rm -rf "$V7/dump_tmp" /tmp/ptf1_v7_new
mkdir -p "$V7/dump_tmp"
"$BIN" --cuda -m "$BASE1" --zchain off --posttrain-cal off --no-dspark \
    --ptrain "$V7/dump_v7_new.cfg"

echo "=== 3. Score v7_new_only.seqs with BF16 FP teacher (top-64) ==="
"$AMP" "$FP_GGUF" "$HF_DIR" /dev/null 0 /tmp/ptf1_v7_new \
    --engram-dir "$HF_DIR" \
    --make-ptf1 "$V7/v7_new_only.seqs" "$V7/v7_new_only_fp_top64.ptf1" 64
rm -rf /tmp/ptf1_v7_new

echo "=== 4. Merge PTF1 -> stageB_v7_train_fp_top64.ptf1 ==="
PYTHONPATH="$V7" "$PY" "$V7/build_v7_data.py" --mode merge

echo "=== 5. Audit PTF1 & Prune low-conf </think> (<0.3) ==="
"$PY" "$V3/audit_ptf1.py" --mode audit \
    --ptf1 "$V7/stageB_v7_train_fp_top64.ptf1" \
    --jsonl "$V7/stageB_v7_train.jsonl" \
    --min-think-end-p 0.3 \
    --prune-out "$V7/stageB_v7_train_clean.jsonl"

echo "=== 6. Hard Zero-Leakage Audit (12-gram & 16-gram) ==="
PYTHONPATH="$V7" "$PY" "$V7/audit_v7_leak.py" "$V7/stageB_v7_train_clean.jsonl"
echo "STEP3_PTF1_DONE"
