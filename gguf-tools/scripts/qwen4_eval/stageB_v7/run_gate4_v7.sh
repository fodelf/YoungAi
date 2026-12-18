#!/usr/bin/env bash
set -euo pipefail
V2_DIR="${1:?path to ②}"
CAL_ARG="${2:?path to ④}"
TAG="${3:-v7}"
V7=/home/fodelf/qwen4_eval/stageB_v7
PY=/home/fodelf/qwen4env/bin/python3
SRV_LOG="$V7/gate4_${TAG}_srv.log"
OUT="$V7/gate4_${TAG}.log"
JSON="$V7/gate4_${TAG}.json"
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

echo "=== Gate 4 ($TAG: $V2_DIR + $CAL_ARG) Mount Check ===" | tee -a "$OUT"
grep -E "反修|放大器|校准|外挂|侧车|投机塔|UNIFIED" "$SRV_LOG" | tee -a "$OUT" || true

"$PY" "$V7/run_gate4_v7.py" --port 18197 --out "$JSON" 2>&1 | tee -a "$OUT"
echo "GATE4_${TAG}_DONE" | tee -a "$OUT"
