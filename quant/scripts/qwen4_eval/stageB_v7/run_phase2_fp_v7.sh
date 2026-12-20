#!/usr/bin/env bash
set -euo pipefail
V7=/home/fodelf/qwen4_eval/stageB_v7
PY=/home/fodelf/qwen4env/bin/python3
SRV_LOG="$V7/phase2_srv.log"
OUT_LOG="$V7/phase2.log"
SRV_PID=""
: > "$SRV_LOG"
: > "$OUT_LOG"

cleanup() {
    if [ -n "$SRV_PID" ] && kill -0 "$SRV_PID" 2>/dev/null; then
        kill -TERM "$SRV_PID" 2>/dev/null || true
        for _ in $(seq 1 30); do
            kill -0 "$SRV_PID" 2>/dev/null || break
            sleep 1
        done
        kill -0 "$SRV_PID" 2>/dev/null && kill -KILL "$SRV_PID" 2>/dev/null || true
    fi
}
trap cleanup EXIT INT TERM

/home/fodelf/qwen4_eval/bin/ds4-server \
    -m /home/fodelf/ds4-main/gguf/qwen4/Qwen4-35B-A3B-fp-ref.gguf \
    --engram-dir /home/fodelf/ds4-main/hf/Qwen4-35B-A3B \
    --zchain off --posttrain-cal off --no-dspark \
    --host 127.0.0.1 --port 18196 >"$SRV_LOG" 2>&1 </dev/null &
SRV_PID=$!

for _ in $(seq 1 180); do
    code=$(curl -s -o /dev/null -w "%{http_code}" --max-time 2 http://127.0.0.1:18196/v1/models || true)
    [ "$code" = "200" ] && break
    kill -0 "$SRV_PID" 2>/dev/null || { tail -n 50 "$SRV_LOG" | tee -a "$OUT_LOG"; exit 1; }
    sleep 1
done

echo "=== Phase 2 v7 BF16 FP Server Check ===" | tee -a "$OUT_LOG"
grep -iE "ple|engram|反修|校准|投机塔|UNIFIED" "$SRV_LOG" | head -n 20 | tee -a "$OUT_LOG" || true

PYTHONPATH="$V7" "$PY" "$V7/collect_fp_v7.py" 2>&1 | tee -a "$OUT_LOG"
echo "PHASE2_V7_DONE" | tee -a "$OUT_LOG"
