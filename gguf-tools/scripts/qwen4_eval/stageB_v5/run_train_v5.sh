#!/usr/bin/env bash
set -euo pipefail
V5=/home/fodelf/qwen4_eval/stageB_v5
STAGEA=/home/fodelf/ds4-main/gguf/qwen4/Qwen4-35B-A3B-1bit-stageA
BIN=/home/fodelf/qwen4_eval/bin/ds4
MODEL=/home/fodelf/ds4-main/gguf/qwen4/Qwen4-35B-A3B-1bit.gguf

rm -rf "$V5/run_v5" "$V5/v5_e01" "$V5/v5_e02"
"$BIN" --cuda -m "$MODEL" \
    --zchain "$STAGEA" --posttrain-cal off --no-dspark \
    --restore-b "$V5/qwen4_restore_b_v5.cfg" > "$V5/train_v5.log" 2>&1

for ep in e01 e02; do
    dst="$V5/v5_${ep}"
    mkdir -p "$dst"
    cp "$STAGEA"/gr_L*.bin "$STAGEA"/rb_L*.bin "$dst/"
    cp "$V5/run_v5/ckpt_${ep}"/amp_L*.bin "$V5/run_v5/ckpt_${ep}/base.fnv" "$dst/"
    nfiles=$(ls "$dst" | wc -l)
    echo "Assembled $dst: $nfiles files"
    [ "$nfiles" -eq 84 ] || { echo "Expected 84 files in $dst, got $nfiles"; exit 1; }
done
echo "TRAIN_V5_DONE"
