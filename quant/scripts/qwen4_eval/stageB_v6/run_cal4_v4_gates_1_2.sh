#!/usr/bin/env bash
set -euo pipefail

BIN=/home/fodelf/qwen4_eval/bin/ds4
MODEL=/home/fodelf/ds4-main/gguf/qwen4/Qwen4-35B-A3B-1bit.gguf
CORPUS=/home/fodelf/ds4-main/gguf/qwen4/corpus
AM=/home/fodelf/ds4-main/build/quant/bench/anchor_metrics
V3=/home/fodelf/qwen4_eval/stageB_v3
V4=/home/fodelf/qwen4_eval/stageB_v4
V6=/home/fodelf/qwen4_eval/stageB_v6
PY=/home/fodelf/qwen4env/bin/python3
Z2="$V6/v6_e02"
LOG="$V6/cal4_v4_gates_1_2.log"
: > "$LOG"

for ep in e01 e02 e03; do
    CAL="$V6/over-refusal-cal-1bit-v4/ckpt_${ep}"
    echo "=== GATE 1: v6_e02_cal4v4_${ep} ($Z2 + $CAL) ===" | tee -a "$LOG"
    for jspec in \
        "wt2:$CORPUS/judge_wt2_512.ids:$CORPUS/teacher_judge_wt2.bin" \
        "code:$CORPUS/judge_code_2048.ids:$CORPUS/teacher_judge_code.bin" \
        "zh:$CORPUS/judge_zh_2048.ids:$CORPUS/teacher_judge_zh.bin"; do
        IFS=: read -r jname ids ref <<< "$jspec"
        td=$(mktemp -d /tmp/c4v4_XXXXXX)
        "$BIN" --cuda -m "$MODEL" --zchain "$Z2" --posttrain-cal "$CAL" --no-dspark \
            --score-ids "$ids" --score-out "$td/stu.bin" > "$td/score.log" 2>&1
        if [ "$jname" = "wt2" ]; then
            grep -E "反修|放大器|校准|外挂|侧车" "$td/score.log" | sed "s/^/[cal4v4_${ep}] /" | tee -a "$LOG" || true
        fi
        echo "  --- [$jname] ---" | tee -a "$LOG"
        "$AM" --ref-raw "$ref" --ids "$ids" --student "$td/stu.bin" 2>&1 | tee -a "$LOG"
        rm -rf "$td"
    done

    echo "=== GATE 2A: v6_e02_cal4v4_${ep}_dec ===" | tee -a "$LOG"
    "$PY" "$V4/gate2_hesit_eval.py" \
        --ptf1 "$V3/stageB_v3_dec_eval_fp_top64.ptf1" \
        --jsonl "$V3/stageB_v3_dec_eval.jsonl" \
        --ds4-bin "$BIN" --model "$MODEL" \
        --zchain "$Z2" --cal "$CAL" --arm-name "v6_e02_cal4v4_${ep}_dec" 2>&1 | tee -a "$LOG"

    echo "=== GATE 2B: v6_e02_cal4v4_${ep}_hesit ===" | tee -a "$LOG"
    "$PY" "$V4/gate2_hesit_eval.py" \
        --ptf1 "$V4/stageB_v4_hesit_eval_fp_top64.ptf1" \
        --jsonl "$V4/stageB_v4_hesit_eval.jsonl" \
        --ds4-bin "$BIN" --model "$MODEL" \
        --zchain "$Z2" --cal "$CAL" --arm-name "v6_e02_cal4v4_${ep}_hesit" 2>&1 | tee -a "$LOG"
done
echo "CAL4_V4_GATES_1_2_DONE" | tee -a "$LOG"
