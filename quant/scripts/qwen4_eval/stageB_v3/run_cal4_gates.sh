#!/usr/bin/env bash
set -euo pipefail

BIN=/home/fodelf/qwen4_eval/bin/ds4
MODEL=/home/fodelf/ds4-main/gguf/qwen4/Qwen4-35B-A3B-1bit.gguf
CORPUS=/home/fodelf/ds4-main/gguf/qwen4/corpus
AM=/home/fodelf/ds4-main/build/quant/bench/anchor_metrics
V3=/home/fodelf/qwen4_eval/stageB_v3
Z2="$V3/Qwen4-35B-A3B-1bit-restore-engine-v3"
PY=/home/fodelf/qwen4env/bin/python3
LOG="$V3/cal4_gates_1_2.log"
: > "$LOG"

ARMS=(
    "v3_plus_old4:/home/fodelf/ds4-main/gguf/qwen4/posttrain_cal/over-refusal-cal-1bit-v1/ckpt_e01"
    "v3_plus_cal4v2_e01:$V3/over-refusal-cal-1bit-v2/ckpt_e01"
    "v3_plus_cal4v2_e02:$V3/over-refusal-cal-1bit-v2/ckpt_e02"
)

for spec in "${ARMS[@]}"; do
    IFS=: read -r name cal <<< "$spec"
    echo "=== GATE 1: $name (②_best + $cal) ===" | tee -a "$LOG"
    for jspec in \
        "wt2:$CORPUS/judge_wt2_512.ids:$CORPUS/teacher_judge_wt2.bin" \
        "code:$CORPUS/judge_code_2048.ids:$CORPUS/teacher_judge_code.bin" \
        "zh:$CORPUS/judge_zh_2048.ids:$CORPUS/teacher_judge_zh.bin"; do
        IFS=: read -r jname ids ref <<< "$jspec"
        td=$(mktemp -d /tmp/c4g_XXXXXX)
        "$BIN" --cuda -m "$MODEL" --zchain "$Z2" --posttrain-cal "$cal" --no-dspark \
            --score-ids "$ids" --score-out "$td/stu.bin" > "$td/score.log" 2>&1
        if [ "$jname" = "wt2" ]; then
            grep -E "反修|放大器|校准|外挂|侧车" "$td/score.log" | sed "s/^/[$name] /" | tee -a "$LOG" || true
        fi
        echo "  --- [$jname] ---" | tee -a "$LOG"
        "$AM" --ref-raw "$ref" --ids "$ids" --student "$td/stu.bin" 2>&1 | tee -a "$LOG"
        rm -rf "$td"
    done
done

echo "" | tee -a "$LOG"
echo "=== GATE 2: v3+old4 vs v3+cal4_v2_e01 vs v3+cal4_v2_e02 ===" | tee -a "$LOG"
for spec in "${ARMS[@]}"; do
    IFS=: read -r name cal <<< "$spec"
    "$PY" "$V3/audit_ptf1.py" --mode gate2 \
        --ptf1 "$V3/stageB_v3_dec_eval_fp_top64.ptf1" \
        --jsonl "$V3/stageB_v3_dec_eval.jsonl" \
        --ds4-bin "$BIN" --model "$MODEL" \
        --zchain "$Z2" --cal "$cal" --arm-name "$name" | tee -a "$LOG"
done
echo "CAL4_GATES_DONE" | tee -a "$LOG"
