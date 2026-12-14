#!/usr/bin/env bash
set -euo pipefail
V4=/home/fodelf/qwen4_eval/stageB_v4
STAGEA=/home/fodelf/ds4-main/gguf/qwen4/Qwen4-35B-A3B-1bit-stageA
BIN=/home/fodelf/qwen4_eval/bin/ds4
MODEL=/home/fodelf/ds4-main/gguf/qwen4/Qwen4-35B-A3B-1bit.gguf

rm -rf "$V4/run_v4" "$V4/v4_e01" "$V4/v4_e02"
"$BIN" --cuda -m "$MODEL" \
    --zchain "$STAGEA" --posttrain-cal off \
    --restore-b "$V4/qwen4_restore_b_v4.cfg" > "$V4/train_v4.log" 2>&1

for ep in e01 e02; do
    dst="$V4/v4_${ep}"
    mkdir -p "$dst"
    cp "$STAGEA"/gr_L*.bin "$STAGEA"/rb_L*.bin "$dst/"
    cp "$V4/run_v4/ckpt_${ep}"/amp_L*.bin "$V4/run_v4/ckpt_${ep}/base.fnv" "$dst/"
    echo "Assembled $dst: $(ls "$dst" | wc -l) files"
done
echo "TRAIN_V4_DONE"
