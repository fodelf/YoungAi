#!/usr/bin/env bash
set -euo pipefail
V6=/home/fodelf/qwen4_eval/stageB_v6
STAGEA=/home/fodelf/ds4-main/gguf/qwen4/Qwen4-35B-A3B-1bit-stageA
BIN=/home/fodelf/qwen4_eval/bin/ds4
MODEL=/home/fodelf/ds4-main/gguf/qwen4/Qwen4-35B-A3B-1bit.gguf

rm -rf "$V6/run_v6" "$V6/v6_e01" "$V6/v6_e02"
"$BIN" --cuda -m "$MODEL" \
    --zchain "$STAGEA" --posttrain-cal off --no-dspark \
    --restore-b "$V6/qwen4_restore_b_v6.cfg" > "$V6/train_v6.log" 2>&1

for ep in e01 e02; do
    dst="$V6/v6_${ep}"
    mkdir -p "$dst"
    cp "$STAGEA"/gr_L*.bin "$STAGEA"/rb_L*.bin "$dst/"
    cp "$V6/run_v6/ckpt_${ep}"/amp_L*.bin "$V6/run_v6/ckpt_${ep}/base.fnv" "$dst/"
    nfiles=$(ls "$dst" | wc -l)
    echo "Assembled $dst: $nfiles files"
    [ "$nfiles" -eq 84 ] || { echo "Expected 84 files in $dst, got $nfiles"; exit 1; }
done
echo "TRAIN_V6_DONE"
