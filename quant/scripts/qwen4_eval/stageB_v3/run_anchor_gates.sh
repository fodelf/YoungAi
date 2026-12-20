#!/usr/bin/env bash
set -euo pipefail
BIN=/home/fodelf/qwen4_eval/bin/ds4
MODEL=/home/fodelf/ds4-main/gguf/qwen4/Qwen4-35B-A3B-1bit.gguf
CORPUS=/home/fodelf/ds4-main/gguf/qwen4/corpus
AM=/home/fodelf/ds4-main/build/quant/bench/anchor_metrics
V3=/home/fodelf/qwen4_eval/stageB_v3
PY=/home/fodelf/qwen4env/bin/python3
LOG="$V3/anchor_gates_1_2.log"
: > "$LOG"

for name in anchor_e01 anchor_e02; do
    zchain="$V3/$name"
    echo "=== GATE 1: $name ($zchain, cal=off) ===" | tee -a "$LOG"
    for spec in \
        "wt2:$CORPUS/judge_wt2_512.ids:$CORPUS/teacher_judge_wt2.bin" \
        "code:$CORPUS/judge_code_2048.ids:$CORPUS/teacher_judge_code.bin" \
        "zh:$CORPUS/judge_zh_2048.ids:$CORPUS/teacher_judge_zh.bin"; do
        IFS=: read -r jname ids ref <<< "$spec"
        td=$(mktemp -d /tmp/ag1_XXXXXX)
        "$BIN" --cuda -m "$MODEL" --zchain "$zchain" --posttrain-cal off --no-dspark \
            --score-ids "$ids" --score-out "$td/stu.bin" > "$td/score.log" 2>&1
        if [ "$jname" = "wt2" ]; then
            grep -E "反修|放大器|侧车" "$td/score.log" | sed "s/^/[$name] /" | tee -a "$LOG" || true
        fi
        echo "  --- [$jname] ---" | tee -a "$LOG"
        "$AM" --ref-raw "$ref" --ids "$ids" --student "$td/stu.bin" 2>&1 | tee -a "$LOG"
        rm -rf "$td"
    done
done

echo "" | tee -a "$LOG"
echo "=== GATE 2: anchor_e01 & anchor_e02 (cal=off) ===" | tee -a "$LOG"
for name in anchor_e01 anchor_e02; do
    "$PY" "$V3/audit_ptf1.py" --mode gate2 \
        --ptf1 "$V3/stageB_v3_dec_eval_fp_top64.ptf1" \
        --jsonl "$V3/stageB_v3_dec_eval.jsonl" \
        --ds4-bin "$BIN" --model "$MODEL" \
        --zchain "$V3/$name" --cal off --arm-name "$name" | tee -a "$LOG"
done
echo "ANCHOR_GATES_DONE" | tee -a "$LOG"
