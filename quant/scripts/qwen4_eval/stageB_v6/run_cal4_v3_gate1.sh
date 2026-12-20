#!/usr/bin/env bash
set -euo pipefail

BIN=/home/fodelf/qwen4_eval/bin/ds4
MODEL=/home/fodelf/ds4-main/gguf/qwen4/Qwen4-35B-A3B-1bit.gguf
CORPUS=/home/fodelf/ds4-main/gguf/qwen4/corpus
AM=/home/fodelf/ds4-main/build/quant/bench/anchor_metrics
V6=/home/fodelf/qwen4_eval/stageB_v6
Z2="$V6/v6_e02"
LOG="$V6/cal4_v3_gate1.log"
: > "$LOG"

ARMS=(
    "v6_e02_plus_cal4v3_e01:$V6/over-refusal-cal-1bit-v3/ckpt_e01"
    "v6_e02_plus_cal4v3_e02:$V6/over-refusal-cal-1bit-v3/ckpt_e02"
)

for spec in "${ARMS[@]}"; do
    IFS=: read -r name cal <<< "$spec"
    echo "=== GATE 1: $name ($Z2 + $cal) ===" | tee -a "$LOG"
    for jspec in \
        "wt2:$CORPUS/judge_wt2_512.ids:$CORPUS/teacher_judge_wt2.bin" \
        "code:$CORPUS/judge_code_2048.ids:$CORPUS/teacher_judge_code.bin" \
        "zh:$CORPUS/judge_zh_2048.ids:$CORPUS/teacher_judge_zh.bin"; do
        IFS=: read -r jname ids ref <<< "$jspec"
        td=$(mktemp -d /tmp/c4g_XXXXXX)
        "$BIN" --cuda -m "$MODEL" --zchain "$Z2" --posttrain-cal "$cal" --no-dspark \
            --score-ids "$ids" --score-out "$td/stu.bin" > "$td/score.log" 2>&1
        if [ "$jname" = "wt2" ]; then
            grep -E "反修|放大器|校准|外挂|侧车|锚" "$td/score.log" | sed "s/^/[$name] /" | tee -a "$LOG" || true
        fi
        echo "  --- [$jname] ---" | tee -a "$LOG"
        "$AM" --ref-raw "$ref" --ids "$ids" --student "$td/stu.bin" 2>&1 | tee -a "$LOG"
        rm -rf "$td"
    done
done
echo "CAL4_V3_GATE1_DONE" | tee -a "$LOG"
