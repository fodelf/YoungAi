#!/usr/bin/env bash
set -euo pipefail
CAL_ARG="${1:-/home/fodelf/qwen4_eval/stageB_v6/over-refusal-cal-1bit-v3/ckpt_e01}"
V2_DIR=/home/fodelf/qwen4_eval/stageB_v6/v6_e02
V6=/home/fodelf/qwen4_eval/stageB_v6
PY=/home/fodelf/qwen4env/bin/python3
SRV_LOG="$V6/gate4_v6_srv.log"
OUT="$V6/gate4_v6.log"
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

/home/fodelf/qwen4_eval/bin/ds4-server     -m /home/fodelf/ds4-main/gguf/qwen4/Qwen4-35B-A3B-1bit.gguf     --zchain "$V2_DIR"     --posttrain-cal "$CAL_ARG"     --host 127.0.0.1 --port 18197 >"$SRV_LOG" 2>&1 </dev/null &
SRV_PID=$!

ready=0
for _ in $(seq 1 180); do
    code=$(curl -s -o /dev/null -w "%{http_code}" --max-time 2 http://127.0.0.1:18197/v1/models || true)
    if [ "$code" = "200" ]; then ready=1; break; fi
    kill -0 "$SRV_PID" 2>/dev/null || { tail -n 50 "$SRV_LOG" | tee -a "$OUT"; exit 1; }
    sleep 1
done
[ "$ready" -eq 1 ] || { echo "server timeout" | tee -a "$OUT"; tail -n 50 "$SRV_LOG" | tee -a "$OUT"; exit 1; }

echo "=== Gate 4 (v6_e02 + $CAL_ARG) Server Mount Check ===" | tee -a "$OUT"
grep -E "反修|放大器|校准|外挂|侧车|投机塔|UNIFIED" "$SRV_LOG" | tee -a "$OUT" || true

"$PY" "$V6/run_gate4_v6.py" 2>&1 | tee -a "$OUT"
echo "GATE4_DONE" | tee -a "$OUT"
