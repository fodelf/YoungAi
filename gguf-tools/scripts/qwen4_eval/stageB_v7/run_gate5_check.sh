#!/usr/bin/env bash
set -euo pipefail
V7_BEST="${1:?winning Stage B v7 dir}"
CAL4_BEST="${2:?winning cal4 v7 dir}"
STG=/tmp/qwen4_v7_gate5_staging
V7=/home/fodelf/qwen4_eval/stageB_v7
LOG="$V7/gate5_v7.log"
SRV_LOG="$V7/gate5_v7_srv.log"
SRV_PID=""

cleanup() {
    if [ -n "$SRV_PID" ] && kill -0 "$SRV_PID" 2>/dev/null; then
        kill -TERM "$SRV_PID" 2>/dev/null || true
        for _ in $(seq 1 30); do kill -0 "$SRV_PID" 2>/dev/null || break; sleep 1; done
        kill -0 "$SRV_PID" 2>/dev/null && kill -KILL "$SRV_PID" 2>/dev/null || true
    fi
    rm -rf "$STG"
}
trap cleanup EXIT

rm -rf "$STG"
mkdir -p "$STG"
ln -s /home/fodelf/ds4-main/gguf/qwen4/Qwen4-35B-A3B-1bit.gguf "$STG/Qwen4-35B-A3B-1bit.gguf"
ln -s /home/fodelf/ds4-main/gguf/qwen4/Qwen4-35B-A3B-1bit.vision.gguf "$STG/Qwen4-35B-A3B-1bit.vision.gguf"
if [ -e /home/fodelf/ds4-main/gguf/qwen4/Qwen4-35B-A3B-1bit.ple ]; then
    ln -s /home/fodelf/ds4-main/gguf/qwen4/Qwen4-35B-A3B-1bit.ple "$STG/Qwen4-35B-A3B-1bit.ple"
fi
for d in /home/fodelf/ds4-main/gguf/qwen4/Qwen4-35B-A3B-1bit*.ple*; do
    [ -e "$d" ] && [ ! -e "$STG/$(basename "$d")" ] && ln -s "$d" "$STG/$(basename "$d")"
done
ln -s "$V7_BEST" "$STG/Qwen4-35B-A3B-1bit-restore-engine"
ln -s "$CAL4_BEST" "$STG/Qwen4-35B-A3B-1bit-posttrain-cal"

: > "$LOG"
: > "$SRV_LOG"

# ZERO extra CLI flags (exact auto-mount test!)
/home/fodelf/qwen4_eval/bin/ds4-server \
    -m "$STG/Qwen4-35B-A3B-1bit.gguf" \
    --host 127.0.0.1 --port 18199 >"$SRV_LOG" 2>&1 </dev/null &
SRV_PID=$!

for _ in $(seq 1 180); do
    code=$(curl -s -o /dev/null -w "%{http_code}" --max-time 2 http://127.0.0.1:18199/v1/models || true)
    [ "$code" = "200" ] && break
    kill -0 "$SRV_PID" 2>/dev/null || { tail -n 50 "$SRV_LOG" | tee -a "$LOG"; exit 1; }
    sleep 1
done

curl -fsS -m 120 http://127.0.0.1:18199/v1/completions \
    -H "Content-Type: application/json" \
    -d '{"prompt":"<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n<|im_start|>user\nWhat is 19 * 21?<|im_end|>\n<|im_start|>assistant\n<think>","raw":true,"temperature":0.0,"max_tokens":256,"stop":["<|im_end|>"],"stream":false}' \
    | tee -a "$LOG"
echo "" >> "$LOG"

sleep 1
grep -E "视觉侧车自动挂载|反修|校准|投机塔|UNIFIED|ple|PLE" "$SRV_LOG" | tee -a "$LOG" || true
for pat in \
    "Qwen4-35B-A3B-1bit-restore-engine" \
    "Qwen4-35B-A3B-1bit-posttrain-cal" \
    "视觉侧车自动挂载" \
    "投机塔 ON"; do
    grep -q "$pat" "$SRV_LOG" || { echo "MISSING AUTO-MOUNT PATTERN: $pat" | tee -a "$LOG"; exit 1; }
done
echo "GATE5_ZERO_FLAG_PASS" | tee -a "$LOG"
