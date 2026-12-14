#!/usr/bin/env bash
set -euo pipefail

BASE="/home/fodelf/qwen4_eval"
BIN="$BASE/bin/ds4-server"
MODEL="/home/fodelf/ds4-main/gguf/qwen4/Qwen4-35B-A3B-1bit.gguf"
ZCHAIN="${1:-/home/fodelf/qwen4_eval/stageB_v7/v7_best}"
CAL4="${2:-/home/fodelf/qwen4_eval/stageB_v7/over-refusal-cal-1bit-v7/ckpt_e02}"
LOG="$BASE/logs/qwen4_v7_server.log"
PIDFILE="$BASE/logs/qwen4_v7_server.pid"

mem_avail_mb() {
    awk '/^MemAvailable:/ {printf "%d\n", $2 / 1024; exit}' /proc/meminfo
}

if pgrep -f "^$BIN " >/dev/null 2>&1; then
    pkill -TERM -f "^$BIN " || true
    for _ in $(seq 1 60); do
        if ! pgrep -x ds4-server >/dev/null 2>&1; then
            break
        fi
        sleep 1
    done
    if pgrep -f "^$BIN " >/dev/null 2>&1; then
        pkill -KILL -f "^$BIN " || true
        sleep 2
    fi
fi

if pgrep -x ds4-server >/dev/null 2>&1; then
    echo "[start_qwen4_v7] ERROR: Another ds4-server is still running:" >&2
    ps -ef | grep ds4-server | grep -v grep >&2 || true
    exit 1
fi

mkdir -p "$BASE/logs"
: > "$LOG"

echo "[start_qwen4_v7] Launching $BIN -m $MODEL --zchain $ZCHAIN --posttrain-cal $CAL4 --host 127.0.0.1 --port 18190"
nohup setsid "$BIN" -m "$MODEL" --zchain "$ZCHAIN" --posttrain-cal "$CAL4" --host 127.0.0.1 --port 18190 </dev/null >"$LOG" 2>&1 &
SRV_PID=$!
echo "$SRV_PID" > "$PIDFILE"

UP=0
for _ in $(seq 1 180); do
    code=$(curl -s -o /dev/null -w "%{http_code}" --max-time 2 http://127.0.0.1:18190/v1/models || true)
    if [ "$code" = "200" ]; then
        UP=1
        break
    fi
    if ! kill -0 "$SRV_PID" 2>/dev/null; then
        echo "[start_qwen4_v7] ERROR: ds4-server exited unexpectedly!" >&2
        tail -n 60 "$LOG" >&2 || true
        exit 1
    fi
    sleep 1
done
[ "$UP" -eq 1 ] || { echo "[start_qwen4_v7] ERROR: Timeout waiting for :18190" >&2; tail -n 60 "$LOG" >&2 || true; exit 1; }

curl -fsS -m 60 http://127.0.0.1:18190/v1/completions \
    -H "Content-Type: application/json" \
    -d '{"prompt":"<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think></think>","raw":true,"temperature":0.0,"max_tokens":1,"stream":false}' \
    >/dev/null

sleep 1
for pat in "投机塔 ON" "视觉"; do
    grep -q "$pat" "$LOG" || { echo "[start_qwen4_v7] WARN/ERR missing $pat in $LOG"; tail -n 30 "$LOG"; }
done
echo "[start_qwen4_v7] UP (pid=$SRV_PID, MemAvailable=$(mem_avail_mb) MB)"
grep -E "反修|校准|放大器|UNIFIED|投机塔|视觉" "$LOG" | tail -n 20 || true
