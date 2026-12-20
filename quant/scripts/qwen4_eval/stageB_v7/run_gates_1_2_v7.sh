#!/usr/bin/env bash
set -euo pipefail
TAG="${1:?arm tag}"
ZCHAIN="${2:?path to ② restore-engine dir}"
CAL_ARG="${3:-off}"
LOG_NAME="${4:-gates_1_2_${TAG}.log}"

BIN=/home/fodelf/qwen4_eval/bin/ds4
MODEL=/home/fodelf/ds4-main/gguf/qwen4/Qwen4-35B-A3B-1bit.gguf
CORPUS=/home/fodelf/ds4-main/gguf/qwen4/corpus
AM=/home/fodelf/ds4-main/build/quant/bench/anchor_metrics
V3=/home/fodelf/qwen4_eval/stageB_v3
V4=/home/fodelf/qwen4_eval/stageB_v4
V7=/home/fodelf/qwen4_eval/stageB_v7
PY=/home/fodelf/qwen4env/bin/python3
LOG="$V7/$LOG_NAME"

echo "=== GATE 1: $TAG ($ZCHAIN, cal=$CAL_ARG) ===" | tee -a "$LOG"
for spec in \
    "wt2:$CORPUS/judge_wt2_512.ids:$CORPUS/teacher_judge_wt2.bin" \
    "code:$CORPUS/judge_code_2048.ids:$CORPUS/teacher_judge_code.bin" \
    "zh:$CORPUS/judge_zh_2048.ids:$CORPUS/teacher_judge_zh.bin"; do
    IFS=: read -r jname ids ref <<< "$spec"
    td=$(mktemp -d /tmp/v7g1_XXXXXX)
    "$BIN" --cuda -m "$MODEL" --zchain "$ZCHAIN" --posttrain-cal "$CAL_ARG" --no-dspark \
        --score-ids "$ids" --score-out "$td/stu.bin" > "$td/score.log" 2>&1
    if [ "$jname" = "wt2" ]; then
        grep -E "反修|放大器|校准|外挂|侧车|路由" "$td/score.log" | sed "s/^/[$TAG] /" | tee -a "$LOG" || true
    fi
    echo "  --- [$jname] ---" | tee -a "$LOG"
    "$AM" --ref-raw "$ref" --ids "$ids" --student "$td/stu.bin" 2>&1 | tee -a "$LOG"
    rm -rf "$td"
done

echo "=== GATE 2A: ${TAG}_dec ===" | tee -a "$LOG"
"$PY" "$V4/gate2_hesit_eval.py" \
    --ptf1 "$V3/stageB_v3_dec_eval_fp_top64.ptf1" \
    --jsonl "$V3/stageB_v3_dec_eval.jsonl" \
    --ds4-bin "$BIN" --model "$MODEL" \
    --zchain "$ZCHAIN" --cal "$CAL_ARG" --arm-name "${TAG}_dec" 2>&1 | tee -a "$LOG"

echo "=== GATE 2B: ${TAG}_hesit ===" | tee -a "$LOG"
"$PY" "$V4/gate2_hesit_eval.py" \
    --ptf1 "$V4/stageB_v4_hesit_eval_fp_top64.ptf1" \
    --jsonl "$V4/stageB_v4_hesit_eval.jsonl" \
    --ds4-bin "$BIN" --model "$MODEL" \
    --zchain "$ZCHAIN" --cal "$CAL_ARG" --arm-name "${TAG}_hesit" 2>&1 | tee -a "$LOG"

echo "GATES_1_2_${TAG}_DONE" | tee -a "$LOG"
