#!/usr/bin/env bash
set -euo pipefail
V7=/home/fodelf/qwen4_eval/stageB_v7
STAGEA=/home/fodelf/ds4-main/gguf/qwen4/Qwen4-35B-A3B-1bit-stageA
BIN=/home/fodelf/qwen4_eval/bin/ds4
MODEL=/home/fodelf/ds4-main/gguf/qwen4/Qwen4-35B-A3B-1bit.gguf

rm -rf "$V7/run_v7a" "$V7/v7a_e01" "$V7/v7a_e02"
"$BIN" --cuda -m "$MODEL" \
    --zchain "$STAGEA" --posttrain-cal off --no-dspark \
    --restore-b "$V7/qwen4_restore_b_v7a.cfg" > "$V7/train_v7a.log" 2>&1

for ep in e01 e02; do
    dst="$V7/v7a_${ep}"
    mkdir -p "$dst"
    cp "$STAGEA"/gr_L*.bin "$STAGEA"/rb_L*.bin "$dst/"
    cp "$V7/run_v7a/ckpt_${ep}"/amp_L*.bin "$V7/run_v7a/ckpt_${ep}/base.fnv" "$dst/"
    nfiles=$(ls "$dst" | wc -l)
    echo "Assembled $dst: $nfiles files"
    [ "$nfiles" -eq 84 ] || { echo "Expected 84 files in $dst, got $nfiles"; exit 1; }
done
echo "TRAIN_V7A_DONE"
