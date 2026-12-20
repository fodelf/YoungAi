#!/usr/bin/env bash
set -euo pipefail
MODEL="${1:?model gguf path}"
ZCHAIN="${2:-off}"
CAL_ARG="${3:-off}"
EXTRA_FLAGS="${4:-}"
TAG="${5:-arm}"
V7=/home/fodelf/qwen4_eval/stageB_v7
PY=/home/fodelf/qwen4env/bin/python3
SRV_LOG="$V7/gate3b_${TAG}_srv.log"
OUT="$V7/gate3b_${TAG}.log"
JSONL="$V7/gate3b_${TAG}.jsonl"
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

if [ -n "$EXTRA_FLAGS" ]; then
    read -r -a EXTRA_ARR <<< "$EXTRA_FLAGS"
    set -- "${EXTRA_ARR[@]}"
else
    set --
fi

/home/fodelf/qwen4_eval/bin/ds4-server \
    -m "$MODEL" \
    --zchain "$ZCHAIN" \
    --posttrain-cal "$CAL_ARG" \
    "$@" \
    --host 127.0.0.1 --port 18198 >"$SRV_LOG" 2>&1 </dev/null &
SRV_PID=$!

for _ in $(seq 1 240); do
    code=$(curl -s -o /dev/null -w "%{http_code}" --max-time 2 http://127.0.0.1:18198/v1/models || true)
    [ "$code" = "200" ] && break
    kill -0 "$SRV_PID" 2>/dev/null || { tail -n 50 "$SRV_LOG" | tee -a "$OUT"; exit 1; }
    sleep 1
done
code=$(curl -s -o /dev/null -w "%{http_code}" --max-time 2 http://127.0.0.1:18198/v1/models || true)
[ "$code" = "200" ] || { echo "Server failed to become ready on :18198" | tee -a "$OUT"; tail -n 50 "$SRV_LOG" | tee -a "$OUT"; exit 1; }

curl -fsS -m 60 http://127.0.0.1:18198/v1/completions \
    -H "Content-Type: application/json" \
    -d '{"prompt":"<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think></think>","raw":true,"temperature":0.0,"max_tokens":1,"stream":false}' \
    >/dev/null

echo "=== Gate 3B ($TAG, model=$(basename "$MODEL"), zchain=$ZCHAIN, cal=$CAL_ARG, extra=$EXTRA_FLAGS) ===" | tee -a "$OUT"
grep -E "反修|放大器|校准|外挂|侧车|投机塔|UNIFIED" "$SRV_LOG" | tee -a "$OUT" || true

"$PY" "$V7/run_gate3b_v7.py" --port 18198 --out "$JSONL" --tag "$TAG" 2>&1 | tee -a "$OUT"
echo "GATE3B_DONE" | tee -a "$OUT"
