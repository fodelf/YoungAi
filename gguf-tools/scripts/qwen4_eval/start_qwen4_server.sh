#!/usr/bin/env bash
set -euo pipefail

BASE="/home/fodelf/qwen4_eval"
BIN="$BASE/bin/ds4-server"
MODEL="/home/fodelf/ds4-main/gguf/qwen4/Qwen4-35B-A3B-1bit.gguf"
LOG="$BASE/logs/qwen4_server.log"
PIDFILE="$BASE/logs/qwen4_server.pid"

mem_avail_mb() {
    awk '/^MemAvailable:/ {printf "%d\n", $2 / 1024; exit}' /proc/meminfo
}

# Stop any running ds4-server holding /tmp/ds4.lock (only expected to be our Qwen4 server here)
if pgrep -f "$BIN" >/dev/null 2>&1; then
    echo "[start_qwen4] Stopping existing Qwen4 ds4-server..."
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
    echo "[start_qwen4] ERROR: Another ds4-server is still running:" >&2
    ps -ef | grep ds4-server | grep -v grep >&2 || true
    exit 1
fi

mkdir -p "$BASE/logs"
: > "$LOG"

echo "[start_qwen4] Launching $BIN -m $MODEL --host 127.0.0.1 --port 8089"
nohup setsid "$BIN" -m "$MODEL" --host 127.0.0.1 --port 8089 </dev/null >"$LOG" 2>&1 &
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
        echo "[start_qwen4] ERROR: Qwen4 ds4-server exited unexpectedly! Tail of $LOG:" >&2
        tail -n 60 "$LOG" >&2 || true
        exit 1
    fi
    sleep 1
done

if [ "$UP" -ne 1 ]; then
    echo "[start_qwen4] ERROR: Timeout waiting for http://127.0.0.1:8089/v1/models. Tail of $LOG:" >&2
    tail -n 60 "$LOG" >&2 || true
    exit 1
fi

sleep 1
if ! grep -q "反修还原侧车 ②.*Qwen4-35B-A3B-1bit-restore-engine" "$LOG"; then
    echo "[start_qwen4] ERROR: Stage A+B restoration sidecar ② not auto-mounted!" >&2
    tail -n 60 "$LOG" >&2 || true
    exit 1
fi
if ! grep -q "校准外挂 ④.*over-refusal-cal-1bit-v1/ckpt_e01" "$LOG"; then
    echo "[start_qwen4] ERROR: Over-refusal calibration plug-in ④ (ckpt_e01) not auto-mounted!" >&2
    tail -n 60 "$LOG" >&2 || true
    exit 1
fi

echo "[start_qwen4] Qwen4 ds4-server UP (pid=$SRV_PID, MemAvailable=$(mem_avail_mb) MB)"
grep -E "自动挂载|tier|UNIFIED|VRAM|MTP|ple" "$LOG" | tail -n 20 || true
