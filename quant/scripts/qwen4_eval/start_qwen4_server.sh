#!/usr/bin/env bash
# Launch young-server with Gate-1 v2-base + Q4RS v3.1 single-file restoration sidecar.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="${REPO:-$(cd "$SCRIPT_DIR/../../.." && pwd)}"
BASE="${BASE:-/home/fodelf/qwen4_eval}"
BIN="${BIN:-$REPO/build/bin/young-server}"
MODEL="${MODEL:-/home/fodelf/qwen4_data_exp/gate1_base/qwen4_1bit_lloyd_ls_optnc.gguf}"
Q4RS="${Q4RS:-/home/fodelf/qwen4_data_exp/q4rs_v3/run_v31/ckpt_e01.q4rs.bin}"
ENGRAM_DIR="${ENGRAM_DIR:-/home/fodelf/ds4-main/gguf/qwen4}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8089}"
LOG="${LOG:-$BASE/logs/qwen4_server.log}"
PIDFILE="${PIDFILE:-$BASE/logs/qwen4_server.pid}"

mem_avail_mb() {
    awk '/^MemAvailable:/ {printf "%d\n", $2 / 1024; exit}' /proc/meminfo
}

if pgrep -f "$BIN.*--port $PORT" >/dev/null 2>&1; then
    echo "[start_qwen4] Stopping existing Qwen4 server on port $PORT..."
    pkill -TERM -f "$BIN.*--port $PORT" || true
    for _ in $(seq 1 60); do
        if ! pgrep -f "$BIN.*--port $PORT" >/dev/null 2>&1; then
            break
        fi
        sleep 1
    done
    if pgrep -f "$BIN.*--port $PORT" >/dev/null 2>&1; then
        pkill -KILL -f "$BIN.*--port $PORT" || true
        sleep 2
    fi
fi

mkdir -p "$(dirname "$LOG")"
: > "$LOG"

echo "[start_qwen4] Launching $BIN -m $MODEL --engram-dir $ENGRAM_DIR --zchain $Q4RS --posttrain-cal off --host $HOST --port $PORT"
nohup setsid "$BIN" -m "$MODEL" --engram-dir "$ENGRAM_DIR" --zchain "$Q4RS" --posttrain-cal off --host "$HOST" --port "$PORT" </dev/null >"$LOG" 2>&1 &
SRV_PID=$!
echo "$SRV_PID" > "$PIDFILE"

UP=0
for i in $(seq 1 180); do
    code=$(curl -s -o /dev/null -w "%{http_code}" --max-time 2 "http://$HOST:$PORT/v1/models" || true)
    if [ "$code" = "200" ]; then
        UP=1
        break
    fi
    if ! kill -0 "$SRV_PID" 2>/dev/null; then
        echo "[start_qwen4] ERROR: young-server exited unexpectedly! Tail of $LOG:" >&2
        tail -n 60 "$LOG" >&2 || true
        exit 1
    fi
    sleep 1
done

if [ "$UP" -ne 1 ]; then
    echo "[start_qwen4] ERROR: Timeout waiting for http://$HOST:$PORT/v1/models. Tail of $LOG:" >&2
    tail -n 60 "$LOG" >&2 || true
    exit 1
fi

curl -fsS "http://$HOST:$PORT/v1/completions" \
    -H "Content-Type: application/json" \
    -d '{"model":"qwen4","prompt":"Hi","max_tokens":1,"temperature":0.0,"stream":false}' >/dev/null

sleep 1
if ! grep -q "Q4RS" "$LOG"; then
    echo "[start_qwen4] ERROR: Q4RS v3.1 sidecar not mounted in $LOG!" >&2
    tail -n 60 "$LOG" >&2 || true
    exit 1
fi

echo "[start_qwen4] Qwen4 Gate-1 + Q4RS v3.1 server UP (pid=$SRV_PID, MemAvailable=$(mem_avail_mb) MB)"
grep -E "Q4RS|自动挂载|tier|UNIFIED|VRAM|MTP|ple" "$LOG" | tail -n 20 || true
