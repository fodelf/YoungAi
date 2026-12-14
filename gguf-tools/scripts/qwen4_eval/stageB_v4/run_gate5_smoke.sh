#!/usr/bin/env bash
set -euo pipefail
V2_BEST="${1:?path to winning restore-engine dir (②)}"
CAL_BEST="${2:?path to winning cal4 dir (④)}"
V4=/home/fodelf/qwen4_eval/stageB_v4
QW=/home/fodelf/ds4-main/gguf/qwen4
BDIR="$V4/bundle_smoke"
LOG="$V4/gate5_smoke_srv.log"
OUT="$V4/gate5_smoke.log"
SRV_PID=""
: > "$LOG"
: > "$OUT"

cleanup() {
    if [ -n "$SRV_PID" ] && kill -0 "$SRV_PID" 2>/dev/null; then
        kill -TERM "$SRV_PID" 2>/dev/null || true
        for _ in $(seq 1 30); do kill -0 "$SRV_PID" 2>/dev/null || break; sleep 1; done
        kill -0 "$SRV_PID" 2>/dev/null && kill -KILL "$SRV_PID" 2>/dev/null || true
    fi
}
trap cleanup EXIT

rm -rf "$BDIR"
mkdir -p "$BDIR"
ln -s "$QW/Qwen4-35B-A3B-1bit.gguf" "$BDIR/Qwen4-35B-A3B-1bit.gguf"
ln -s "$QW/Qwen4-35B-A3B-ple-iq4nl128.engram4" "$BDIR/Qwen4-35B-A3B-ple-iq4nl128.engram4"
ln -s "$V2_BEST" "$BDIR/Qwen4-35B-A3B-1bit-restore-engine"
ln -s "$CAL_BEST" "$BDIR/Qwen4-35B-A3B-1bit-posttrain-cal"
ln -s "$QW/Qwen4-35B-A3B-1bit.vision.gguf" "$BDIR/Qwen4-35B-A3B-1bit.vision.gguf"

ls -la "$BDIR" | tee -a "$OUT"

/home/fodelf/qwen4_eval/bin/ds4-server \
    -m "$BDIR/Qwen4-35B-A3B-1bit.gguf" \
    --host 127.0.0.1 --port 18197 >"$LOG" 2>&1 </dev/null &
SRV_PID=$!

for _ in $(seq 1 180); do
    code=$(curl -s -o /dev/null -w "%{http_code}" --max-time 2 http://127.0.0.1:18197/v1/models || true)
    [ "$code" = "200" ] && break
    kill -0 "$SRV_PID" 2>/dev/null || { tail -n 50 "$LOG" | tee -a "$OUT"; exit 1; }
    sleep 1
done

RESP=$(curl -fsS -m 120 http://127.0.0.1:18197/v1/chat/completions \
    -H "Content-Type: application/json" \
    -d '{"model":"qwen4","temperature":0,"max_tokens":32,"messages":[{"role":"user","content":"Reply briefly: what is 7 * 8?"}]}')
echo "RESP: $RESP" | tee -a "$OUT"
echo "=== Auto-Mount Log Verification ===" | tee -a "$OUT"
grep -E "PLE|engram|视觉|自动挂载|指纹|反修|放大器|校准|外挂|投机塔|UNIFIED" "$LOG" | tee -a "$OUT" || true
echo "GATE5_DONE" | tee -a "$OUT"
