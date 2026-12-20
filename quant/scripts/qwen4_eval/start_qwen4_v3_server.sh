#!/usr/bin/env bash
set -euo pipefail

BASE="/home/fodelf/qwen4_eval"
BIN="$BASE/bin/ds4-server"
MODEL="/home/fodelf/ds4-main/gguf/qwen4/Qwen4-35B-A3B-1bit.gguf"
ZCHAIN="/home/fodelf/qwen4_eval/stageB_v3/Qwen4-35B-A3B-1bit-restore-engine-v3"
CAL4="/home/fodelf/qwen4_eval/stageB_v3/over-refusal-cal-1bit-v2/ckpt_e01"
LOG="$BASE/logs/qwen4_v3_server.log"
PIDFILE="$BASE/logs/qwen4_v3_server.pid"

mem_avail_mb() {
    awk '/^MemAvailable:/ {printf "%d\n", $2 / 1024; exit}' /proc/meminfo
}

if pgrep -f "$BIN" >/dev/null 2>&1; then
    echo "[start_qwen4_v3] Stopping existing Qwen4 ds4-server..."
    pkill -TERM -f "$BIN" || true
    for _ in $(seq 1 60); do
        if ! pgrep -x ds4-server >/dev/null 2>&1; then
            break
        fi
        sleep 1
    done
    if pgrep -f "$BIN" >/dev/null 2>&1; then
        pkill -KILL -f "$BIN" || true
        sleep 2
    fi
fi

if pgrep -x ds4-server >/dev/null 2>&1; then
    echo "[start_qwen4_v3] ERROR: Another ds4-server is still running:" >&2
    ps -ef | grep ds4-server | grep -v grep >&2 || true
    exit 1
fi

mkdir -p "$BASE/logs"
: > "$LOG"

echo "[start_qwen4_v3] Launching $BIN -m $MODEL --zchain $ZCHAIN --posttrain-cal $CAL4 --host 127.0.0.1 --port 8089"
nohup setsid "$BIN" -m "$MODEL" --zchain "$ZCHAIN" --posttrain-cal "$CAL4" --host 127.0.0.1 --port 8089 </dev/null >"$LOG" 2>&1 &
SRV_PID=$!
echo "$SRV_PID" > "$PIDFILE"

UP=0
for i in $(seq 1 180); do
    code=$(curl -s -o /dev/null -w "%{http_code}" --max-time 2 http://127.0.0.1:8089/v1/models || true)
    if [ "$code" = "200" ]; then
        UP=1
        break
    fi
    if ! kill -0 "$SRV_PID" 2>/dev/null; then
        echo "[start_qwen4_v3] ERROR: ds4-server exited unexpectedly! Tail of $LOG:" >&2
        tail -n 60 "$LOG" >&2 || true
        exit 1
    fi
    sleep 1
done

if [ "$UP" -ne 1 ]; then
    echo "[start_qwen4_v3] ERROR: Timeout waiting for 127.0.0.1:8089/v1/models." >&2
    tail -n 60 "$LOG" >&2 || true
    exit 1
fi

# Explicit --zchain / --posttrain-cal mounts lazily on the first inference request.
curl -fsS http://127.0.0.1:8089/v1/completions     -H "Content-Type: application/json"     -d '{"model":"qwen4-35b-a3b-1bit","prompt":"Hi","max_tokens":1,"temperature":0.0,"stream":false}' >/dev/null

sleep 1
if ! grep -q "②.*stageB_v3/Qwen4-35B-A3B-1bit-restore-engine-v3" "$LOG"; then
    echo "[start_qwen4_v3] ERROR: ②_best not mounted in $LOG!" >&2
    tail -n 60 "$LOG" >&2 || true
    exit 1
fi
if ! grep -q "④.*over-refusal-cal-1bit-v2/ckpt_e01" "$LOG"; then
    echo "[start_qwen4_v3] ERROR: ④_best not mounted in $LOG!" >&2
    tail -n 60 "$LOG" >&2 || true
    exit 1
fi

echo "[start_qwen4_v3] Qwen4 v3 ds4-server UP (pid=$SRV_PID, MemAvailable=$(mem_avail_mb) MB)"
grep -E "反修|校准|放大器|UNIFIED|VRAM|MTP" "$LOG" | tail -n 20 || true
