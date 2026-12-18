#!/usr/bin/env bash
set -euo pipefail
V2_DIR="${1:?path to ② restore-engine dir}"
CAL_ARG="${2:-off}"
TAG="${3:-arm}"
V4=/home/fodelf/qwen4_eval/stageB_v4
V7=/home/fodelf/qwen4_eval/stageB_v7
PY=/home/fodelf/qwen4env/bin/python3
SRV_LOG="$V7/gate3_${TAG}_srv.log"
OUT="$V7/gate3_${TAG}.log"
JSONL="$V7/gate3_${TAG}.jsonl"
SRV_PID=""
: > "$SRV_LOG"
: > "$OUT"

cleanup() {
    if [ -n "$SRV_PID" ] && kill -0 "$SRV_PID" 2>/dev/null; then
        kill -TERM "$SRV_PID" 2>/dev/null || true
        for _ in $(seq 1 30); do kill -0 "$SRV_PID" 2>/dev/null || break; sleep 1; done
        kill -0 "$SRV_PID" 2>/dev/null && kill -KILL "$SRV_PID" 2>/dev/null || true
    fi
}
trap cleanup EXIT

/home/fodelf/qwen4_eval/bin/ds4-server \
    -m /home/fodelf/ds4-main/gguf/qwen4/Qwen4-35B-A3B-1bit.gguf \
    --zchain "$V2_DIR" \
    --posttrain-cal "$CAL_ARG" \
    --host 127.0.0.1 --port 18197 >"$SRV_LOG" 2>&1 </dev/null &
SRV_PID=$!

for _ in $(seq 1 180); do
    code=$(curl -s -o /dev/null -w "%{http_code}" --max-time 2 http://127.0.0.1:18197/v1/models || true)
    [ "$code" = "200" ] && break
    kill -0 "$SRV_PID" 2>/dev/null || { tail -n 50 "$SRV_LOG" | tee -a "$OUT"; exit 1; }
    sleep 1
done

curl -fsS -m 60 http://127.0.0.1:18197/v1/completions \
    -H "Content-Type: application/json" \
    -d '{"prompt":"<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think></think>","raw":true,"temperature":0.0,"max_tokens":1,"stream":false}' \
    >/dev/null

echo "=== Gate 3 ($TAG, cal=$CAL_ARG) Server Mount Check ===" | tee -a "$OUT"
grep -E "反修|放大器|校准|外挂|侧车|投机塔|UNIFIED" "$SRV_LOG" | tee -a "$OUT" || true

"$PY" "$V4/run_gate3_v4.py" --port 18197 --out "$JSONL" --tag "$TAG" 2>&1 | tee -a "$OUT"

echo "=== Dead-loop guard triggers in $SRV_LOG ===" | tee -a "$OUT"
grep -c "已成死环" "$SRV_LOG" | tee -a "$OUT" || true
grep -E "已成死环" "$SRV_LOG" | tee -a "$OUT" || true
echo "GATE3_DONE" | tee -a "$OUT"
