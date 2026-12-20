#!/usr/bin/env bash
set -euo pipefail
V3=/home/fodelf/qwen4_eval/stageB_v3
PY=/home/fodelf/qwen4env/bin/python3
LOG="$V3/step3_fp_srv.log"
OUT="$V3/step3_fp.log"
: > "$LOG"
: > "$OUT"

cleanup() {
    pkill -TERM -x ds4-server 2>/dev/null || true
    for _ in $(seq 1 30); do
        if ! pgrep -x ds4-server >/dev/null 2>&1; then break; fi
        sleep 1
    done
    pkill -KILL -x ds4-server 2>/dev/null || true
}
trap cleanup EXIT

nohup setsid /home/fodelf/qwen4_eval/bin/ds4-server \
    -m /home/fodelf/ds4-main/gguf/qwen4/Qwen4-35B-A3B-fp-ref.gguf \
    --engram-dir /home/fodelf/ds4-main/hf/Qwen4-35B-A3B \
    --zchain off --posttrain-cal off --no-dspark \
    --host 127.0.0.1 --port 8089 </dev/null >"$LOG" 2>&1 &
SRV_PID=$!

for i in $(seq 1 180); do
    code=$(curl -s -o /dev/null -w "%{http_code}" --max-time 2 http://127.0.0.1:8089/v1/models || true)
    if [ "$code" = "200" ]; then break; fi
    if ! kill -0 "$SRV_PID" 2>/dev/null; then
        tail -n 60 "$LOG" | tee -a "$OUT"
        exit 1
    fi
    sleep 1
done

echo "=== FP Server mount check ===" | tee -a "$OUT"
grep -iE "ple|engram|反修|校准|投机塔|UNIFIED" "$LOG" | head -n 20 | tee -a "$OUT" || true

"$PY" "$V3/forensic_fp_rollout.py" 2>&1 | tee -a "$OUT"

echo "=== FP Server dead-loop log check ===" | tee -a "$OUT"
grep -E "已成死环|反修|校准" "$LOG" | tee -a "$OUT" || true
echo "STEP3_DONE" | tee -a "$OUT"
