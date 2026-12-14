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

echo "=== 0. Filter forbidden & cross-probe 12g/16g overlaps ==="
PYTHONPATH="$V7" "$PY" "$V7/v7c_blend_ptf1.py" --mode filter_leak

echo "=== 1. Dump .seqs for v7c_beyond_train.jsonl ==="
rm -rf "$V7/dump_v7c_tmp" /tmp/ptf1_v7c_beyond "$V7/v7c_beyond.seqs"
mkdir -p "$V7/dump_v7c_tmp"
"$BIN" --cuda -m "$BASE1" --zchain off --posttrain-cal off --no-dspark \
    --ptrain "$V7/dump_v7c_beyond.cfg"

echo "=== 2. Score v7c_beyond.seqs with BF16 FP teacher (top-64) ==="
"$AMP" "$FP_GGUF" "$HF_DIR" /dev/null 0 /tmp/ptf1_v7c_beyond \
    --engram-dir "$HF_DIR" \
    --make-ptf1 "$V7/v7c_beyond.seqs" "$V7/v7c_beyond_raw_fp_top64.ptf1" 64
rm -rf /tmp/ptf1_v7c_beyond "$V7/dump_v7c_tmp"

echo "=== 3. Surgical Confidence-Gated Hybrid PTF1 ==="
PYTHONPATH="$V7" "$PY" "$V7/v7c_blend_ptf1.py" --mode blend

echo "=== 4. Merge v7a (769 pure FP) + v7c_beyond (surgical hybrid) ==="
PYTHONPATH="$V7" "$PY" "$V7/v7c_blend_ptf1.py" --mode merge

echo "=== 5. Audit merged PTF1 & Hard Zero-Leakage ==="
"$PY" "$V3/audit_ptf1.py" --mode audit \
    --ptf1 "$V7/stageB_v7c_train_top64.ptf1" \
    --jsonl "$V7/stageB_v7c_train.jsonl" \
    --min-think-end-p 0.3 \
    --prune-out /tmp/v7c_prune_unused.jsonl
rm -f /tmp/v7c_prune_unused.jsonl

PYTHONPATH="$V7" "$PY" "$V7/audit_v7_leak.py" "$V7/stageB_v7c_train.jsonl"
echo "STEP2_V7C_PTF1_DONE"
