#!/usr/bin/env bash
set -euo pipefail
V7A_CKPT="${1:?path to winning v7a ckpt e.g. /home/fodelf/qwen4_eval/stageB_v7/run_v7a/ckpt_e02}"
V7=/home/fodelf/qwen4_eval/stageB_v7
STAGEA=/home/fodelf/ds4-main/gguf/qwen4/Qwen4-35B-A3B-1bit-stageA
BIN=/home/fodelf/qwen4_eval/bin/ds4
MODEL=/home/fodelf/ds4-main/gguf/qwen4/Qwen4-35B-A3B-1bit.gguf

cat > "$V7/qwen4_restore_b_v7b.cfg" << CFG
data=$V7/stageB_v7b_train.jsonl
teacher=fp:$V7/stageB_v7b_train_top64.ptf1
out=$V7/run_v7b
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

rm -rf "$V7/run_v7b" "$V7/v7b_e01" "$V7/v7b_e02" "$V7/gates_1_2_v7b.log"
"$BIN" --cuda -m "$MODEL" \
    --zchain "$STAGEA" --posttrain-cal off --no-dspark \
    --restore-b "$V7/qwen4_restore_b_v7b.cfg" > "$V7/train_v7b.log" 2>&1

for ep in e01 e02; do
    dst="$V7/v7b_${ep}"
    mkdir -p "$dst"
    cp "$STAGEA"/gr_L*.bin "$STAGEA"/rb_L*.bin "$dst/"
    cp "$V7/run_v7b/ckpt_${ep}"/amp_L*.bin "$V7/run_v7b/ckpt_${ep}/base.fnv" "$dst/"
    nfiles=$(ls "$dst" | wc -l)
    echo "Assembled $dst: $nfiles files"
    [ "$nfiles" -eq 84 ] || { echo "Expected 84 files in $dst, got $nfiles"; exit 1; }
    bash "$V7/run_gates_1_2_v7.sh" "v7b_${ep}" "$dst" off gates_1_2_v7b.log
done
echo "TRAIN_AND_GATES12_V7B_DONE"
