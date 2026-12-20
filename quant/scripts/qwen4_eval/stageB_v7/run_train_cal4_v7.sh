#!/usr/bin/env bash
set -euo pipefail
V2_BEST="${1:?path to winning Stage B v7 dir}"
V7=/home/fodelf/qwen4_eval/stageB_v7
V6=/home/fodelf/qwen4_eval/stageB_v6
BIN=/home/fodelf/qwen4_eval/bin/ds4
MODEL=/home/fodelf/ds4-main/gguf/qwen4/Qwen4-35B-A3B-1bit.gguf

HOLD="$V7/over_refusal_cal_hold_v7_think.jsonl"
rm -f "${HOLD}.teacher.bin"
cp "$V6/over_refusal_cal_hold_v6_think.jsonl" "$HOLD"

cat > "$V7/qwen4_cal4_v7.cfg" << CFG
data=/home/fodelf/ds4-main/gguf/qwen4/posttrain_cal/data/over_refusal_cal_train.jsonl
eval=/home/fodelf/ds4-main/gguf/qwen4/posttrain_cal/data/over_refusal_cal_eval.jsonl
hold=$HOLD
out=$V7/over-refusal-cal-1bit-v7
layers=0-39
rank=4
lr=2e-5
epochs=2
batch=4
topk=64
maxlen=1500
dec_boost=2.0
expand=0
nopack=1
probe_n=6
probe_tok=96
epoch_tok=0
CFG

rm -rf "$V7/over-refusal-cal-1bit-v7"
"$BIN" --cuda -m "$MODEL" \
    --zchain "$V2_BEST" --posttrain-cal off --no-dspark \
    --ptrain "$V7/qwen4_cal4_v7.cfg" > "$V7/train_cal4_v7.log" 2>&1

echo "CAL4_V7_TRAIN_DONE"
cat "$V7/over-refusal-cal-1bit-v7/ckpt_e01/base.fnv" "$V7/over-refusal-cal-1bit-v7/ckpt_e02/base.fnv"
grep -E "epoch |decision |probe " "$V7/over-refusal-cal-1bit-v7/train.log" || true
