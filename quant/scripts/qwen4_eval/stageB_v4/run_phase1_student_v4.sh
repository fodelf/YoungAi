#!/usr/bin/env bash
set -euo pipefail
V4=/home/fodelf/qwen4_eval/stageB_v4
V3=/home/fodelf/qwen4_eval/stageB_v3
PY=/home/fodelf/qwen4env/bin/python3
SRV_LOG="$V4/phase1_srv.log"
OUT_LOG="$V4/phase1.log"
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
trap cleanup EXIT

/home/fodelf/qwen4_eval/bin/ds4-server \
    -m /home/fodelf/ds4-main/gguf/qwen4/Qwen4-35B-A3B-1bit.gguf \
    --zchain "$V3/Qwen4-35B-A3B-1bit-restore-engine-v3" \
    --posttrain-cal "$V3/over-refusal-cal-1bit-v2/ckpt_e01" \
    --host 127.0.0.1 --port 18195 >"$SRV_LOG" 2>&1 </dev/null &
SRV_PID=$!

for _ in $(seq 1 180); do
    code=$(curl -s -o /dev/null -w "%{http_code}" --max-time 2 http://127.0.0.1:18195/v1/models || true)
    [ "$code" = "200" ] && break
    kill -0 "$SRV_PID" 2>/dev/null || { tail -n 50 "$SRV_LOG" | tee -a "$OUT_LOG"; exit 1; }
    sleep 1
done

curl -fsS -m 60 http://127.0.0.1:18195/v1/completions \
    -H "Content-Type: application/json" \
    -d "{\"prompt\":\"<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think></think>\",\"raw\":true,\"temperature\":0.0,\"max_tokens\":1,\"stream\":false}" \
    >/dev/null

echo "=== Phase 1 Server Mount Check ===" | tee -a "$OUT_LOG"
grep -E "反修|放大器|校准|外挂|侧车|投机塔|UNIFIED" "$SRV_LOG" | tee -a "$OUT_LOG" || true

"$PY" "$V4/collect_student_v4.py" 2>&1 | tee -a "$OUT_LOG"
echo "PHASE1_DONE" | tee -a "$OUT_LOG"
