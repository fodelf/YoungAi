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

echo "=== 1. Dump .seqs for v7b_beyond_train.jsonl ==="
rm -rf "$V7/dump_v7b_tmp" /tmp/ptf1_v7b_beyond
mkdir -p "$V7/dump_v7b_tmp"
"$BIN" --cuda -m "$BASE1" --zchain off --posttrain-cal off --no-dspark \
    --ptrain "$V7/dump_v7b_beyond.cfg"

echo "=== 2. Score v7b_beyond.seqs with BF16 FP teacher (top-64) ==="
"$AMP" "$FP_GGUF" "$HF_DIR" /dev/null 0 /tmp/ptf1_v7b_beyond \
    --engram-dir "$HF_DIR" \
    --make-ptf1 "$V7/v7b_beyond.seqs" "$V7/v7b_beyond_raw_fp_top64.ptf1" 64
rm -rf /tmp/ptf1_v7b_beyond

echo "=== 3. Blend Confidence-Gated Hybrid Verified-Truth PTF1 ==="
PYTHONPATH="$V7" "$PY" "$V7/v7b_blend_ptf1.py" --mode blend

echo "=== 4. Merge v7a (769 pure FP) + v7b_beyond (246 hybrid) ==="
PYTHONPATH="$V7" "$PY" "$V7/v7b_blend_ptf1.py" --mode merge

echo "=== 5. Audit merged PTF1 & Hard Zero-Leakage ==="
"$PY" "$V3/audit_ptf1.py" --mode audit \
    --ptf1 "$V7/stageB_v7b_train_top64.ptf1" \
    --jsonl "$V7/stageB_v7b_train.jsonl" \
    --min-think-end-p 0.3 \
    --prune-out /tmp/v7b_prune_unused.jsonl
rm -f /tmp/v7b_prune_unused.jsonl

PYTHONPATH="$V7" "$PY" "$V7/audit_v7_leak.py" "$V7/stageB_v7b_train.jsonl"
echo "STEP3_V7B_PTF1_DONE"
