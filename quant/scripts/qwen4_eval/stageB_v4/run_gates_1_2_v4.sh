#!/usr/bin/env bash
set -euo pipefail
BIN=/home/fodelf/qwen4_eval/bin/ds4
MODEL=/home/fodelf/ds4-main/gguf/qwen4/Qwen4-35B-A3B-1bit.gguf
CORPUS=/home/fodelf/ds4-main/gguf/qwen4/corpus
AM=/home/fodelf/ds4-main/build/quant/bench/anchor_metrics
V3=/home/fodelf/qwen4_eval/stageB_v3
V4=/home/fodelf/qwen4_eval/stageB_v4
PY=/home/fodelf/qwen4env/bin/python3
LOG="$V4/gates_1_2_v4.log"
: > "$LOG"

for name in v4_e01 v4_e02; do
    zchain="$V4/$name"
    echo "=== GATE 1: $name ($zchain, cal=off) ===" | tee -a "$LOG"
    for spec in \
        "wt2:$CORPUS/judge_wt2_512.ids:$CORPUS/teacher_judge_wt2.bin" \
        "code:$CORPUS/judge_code_2048.ids:$CORPUS/teacher_judge_code.bin" \
        "zh:$CORPUS/judge_zh_2048.ids:$CORPUS/teacher_judge_zh.bin"; do
        IFS=: read -r jname ids ref <<< "$spec"
        td=$(mktemp -d /tmp/v4g1_XXXXXX)
        "$BIN" --cuda -m "$MODEL" --zchain "$zchain" --posttrain-cal off --no-dspark \
            --score-ids "$ids" --score-out "$td/stu.bin" > "$td/score.log" 2>&1
        if [ "$jname" = "wt2" ]; then
            grep -E "反修|放大器|侧车|路由" "$td/score.log" | sed "s/^/[$name] /" | tee -a "$LOG" || true
        fi
        echo "  --- [$jname] ---" | tee -a "$LOG"
        "$AM" --ref-raw "$ref" --ids "$ids" --student "$td/stu.bin" 2>&1 | tee -a "$LOG"
        rm -rf "$td"
    done
done

OLD_V2=/home/fodelf/ds4-main/gguf/qwen4/Qwen4-35B-A3B-1bit-restore-engine
V3_BEST="$V3/Qwen4-35B-A3B-1bit-restore-engine-v3"

echo "" | tee -a "$LOG"
echo "=== GATE 2A: stageB_v3_dec_eval (cal=off) ===" | tee -a "$LOG"
for spec in "old_v2:$OLD_V2" "v3:$V3_BEST" "v4_e01:$V4/v4_e01" "v4_e02:$V4/v4_e02"; do
    IFS=: read -r name zc <<< "$spec"
    "$PY" "$V4/gate2_hesit_eval.py" \
        --ptf1 "$V3/stageB_v3_dec_eval_fp_top64.ptf1" \
        --jsonl "$V3/stageB_v3_dec_eval.jsonl" \
        --ds4-bin "$BIN" --model "$MODEL" \
        --zchain "$zc" --cal off --arm-name "${name}_dec" | tee -a "$LOG"
done

echo "" | tee -a "$LOG"
echo "=== GATE 2B: stageB_v4_hesit_eval (cal=off) ===" | tee -a "$LOG"
for spec in "old_v2:$OLD_V2" "v3:$V3_BEST" "v4_e01:$V4/v4_e01" "v4_e02:$V4/v4_e02"; do
    IFS=: read -r name zc <<< "$spec"
    "$PY" "$V4/gate2_hesit_eval.py" \
        --ptf1 "$V4/stageB_v4_hesit_eval_fp_top64.ptf1" \
        --jsonl "$V4/stageB_v4_hesit_eval.jsonl" \
        --ds4-bin "$BIN" --model "$MODEL" \
        --zchain "$zc" --cal off --arm-name "${name}_hesit" | tee -a "$LOG"
done
echo "GATES_1_2_V4_DONE" | tee -a "$LOG"
