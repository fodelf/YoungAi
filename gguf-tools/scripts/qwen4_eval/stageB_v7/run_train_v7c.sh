#!/usr/bin/env bash
set -euo pipefail
V7A_CKPT="${1:-/home/fodelf/qwen4_eval/stageB_v7/run_v7a/ckpt_e01}"
V7=/home/fodelf/qwen4_eval/stageB_v7
STAGEA=/home/fodelf/ds4-main/gguf/qwen4/Qwen4-35B-A3B-1bit-stageA
BIN=/home/fodelf/qwen4_eval/bin/ds4
MODEL=/home/fodelf/ds4-main/gguf/qwen4/Qwen4-35B-A3B-1bit.gguf

cat > "$V7/qwen4_restore_b_v7c.cfg" << CFG
data=$V7/stageB_v7c_train.jsonl
teacher=fp:$V7/stageB_v7c_train_top64.ptf1
out=$V7/run_v7c
rb_init=$V7A_CKPT
rb_anchor=20
layers=0-39
rank=284
lr=2e-5
epochs=2
batch=4
topk=64
maxlen=1536
margin=0.25
margin_p1=0.5
margin_gap=0.5
expand=0
nopack=1
CFG

rm -rf "$V7/run_v7c" "$V7/v7c_e01" "$V7/v7c_e02" "$V7/gates_1_2_v7c.log"
"$BIN" --cuda -m "$MODEL" \
    --zchain "$STAGEA" --posttrain-cal off --no-dspark \
    --restore-b "$V7/qwen4_restore_b_v7c.cfg" > "$V7/train_v7c.log" 2>&1

for ep in e01 e02; do
    dst="$V7/v7c_${ep}"
    mkdir -p "$dst"
    cp "$STAGEA"/gr_L*.bin "$STAGEA"/rb_L*.bin "$dst/"
    cp "$V7/run_v7c/ckpt_${ep}"/amp_L*.bin "$V7/run_v7c/ckpt_${ep}/base.fnv" "$dst/"
    nfiles=$(ls "$dst" | wc -l)
    echo "Assembled $dst: $nfiles files"
    [ "$nfiles" -eq 84 ] || { echo "Expected 84 files in $dst, got $nfiles"; exit 1; }
    bash "$V7/run_gates_1_2_v7.sh" "v7c_${ep}" "$dst" off gates_1_2_v7c.log
done
echo "TRAIN_AND_GATES12_V7C_DONE"
