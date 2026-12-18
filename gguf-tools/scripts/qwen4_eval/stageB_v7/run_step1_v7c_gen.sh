#!/usr/bin/env bash
set -euo pipefail
V7=/home/fodelf/qwen4_eval/stageB_v7
PY=/home/fodelf/qwen4env/bin/python3
SRV_LOG="$V7/step1_v7c_gen_srv.log"
OUT_LOG="$V7/step1_v7c_gen.log"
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

echo "=== 0. Pre-flight oracle check ===" | tee -a "$OUT_LOG"
PYTHONPATH="$V7" "$PY" "$V7/v7c_gen_natural_traces.py" --preflight-only 2>&1 | tee -a "$OUT_LOG"

/home/fodelf/qwen4_eval/bin/ds4-server \
    -m /home/fodelf/ds4-main/gguf/qwen4/Qwen4-35B-A3B-fp-ref.gguf \
    --engram-dir /home/fodelf/ds4-main/hf/Qwen4-35B-A3B \
    --zchain off --posttrain-cal off --no-dspark \
    --host 127.0.0.1 --port 18198 >"$SRV_LOG" 2>&1 </dev/null &
SRV_PID=$!

for _ in $(seq 1 240); do
    code=$(curl -s -o /dev/null -w "%{http_code}" --max-time 2 http://127.0.0.1:18198/v1/models || true)
    [ "$code" = "200" ] && break
    kill -0 "$SRV_PID" 2>/dev/null || { tail -n 50 "$SRV_LOG" | tee -a "$OUT_LOG"; exit 1; }
    sleep 1
done
code=$(curl -s -o /dev/null -w "%{http_code}" --max-time 2 http://127.0.0.1:18198/v1/models || true)
[ "$code" = "200" ] || { echo "Server failed on :18198" | tee -a "$OUT_LOG"; tail -n 50 "$SRV_LOG" | tee -a "$OUT_LOG"; exit 1; }

curl -fsS -m 60 http://127.0.0.1:18198/v1/completions \
    -H "Content-Type: application/json" \
    -d '{"prompt":"<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think></think>","raw":true,"temperature":0.0,"max_tokens":1,"stream":false}' \
    >/dev/null

echo "=== 1. FP-ref Natural Hint-Distilled Trace Rollout ===" | tee -a "$OUT_LOG"
grep -iE "ple|engram|反修|校准|投机塔|UNIFIED" "$SRV_LOG" | head -n 20 | tee -a "$OUT_LOG" || true

PYTHONPATH="$V7" "$PY" "$V7/v7c_gen_natural_traces.py" 2>&1 | tee -a "$OUT_LOG"
echo "STEP1_V7C_GEN_DONE" | tee -a "$OUT_LOG"
