#!/usr/bin/env bash
set -euo pipefail

ZCHAIN="${1:?winning Stage B v7 dir}"
CAL4="${2:?winning cal4 v7 dir}"
BENCHES="${3:-math500}"
BASE="/home/fodelf/qwen4_eval"
PY="/home/fodelf/qwen4env/bin/python3"
PIDFILE="$BASE/logs/qwen4_v7_server.pid"
EVAL_PID=""

cleanup_v7_server() {
    local rc=$?
    trap - EXIT INT TERM
    if [ -n "${EVAL_PID:-}" ] && kill -0 "$EVAL_PID" 2>/dev/null; then
        kill -TERM "$EVAL_PID" 2>/dev/null || true
        for _ in $(seq 1 15); do kill -0 "$EVAL_PID" 2>/dev/null || break; sleep 1; done
        kill -0 "$EVAL_PID" 2>/dev/null && kill -KILL "$EVAL_PID" 2>/dev/null || true
    fi
    if [ -f "$PIDFILE" ]; then
        local spid
        spid=$(cat "$PIDFILE" 2>/dev/null || true)
        if [ -n "$spid" ] && kill -0 "$spid" 2>/dev/null; then
            kill -TERM "$spid" 2>/dev/null || true
            for _ in $(seq 1 30); do kill -0 "$spid" 2>/dev/null || break; sleep 1; done
            kill -0 "$spid" 2>/dev/null && kill -KILL "$spid" 2>/dev/null || true
        fi
    fi
    pkill -TERM -f "^/home/fodelf/qwen4_eval/bin/ds4-server .*--port 18190" 2>/dev/null || true
    echo "[run_think_v7] Stopped v7 server (exit_code=$rc)"
}
trap cleanup_v7_server EXIT INT TERM

bash "$BASE/start_qwen4_v7_server.sh" "$ZCHAIN" "$CAL4"

"$PY" "$BASE/run_eval.py" \
    --url http://127.0.0.1:18190 \
    --data-dir "$BASE/data" \
    --results-dir "$BASE/results_think_v7" \
    --log-file "$BASE/logs/eval_think_v7.log" \
    --reasoning-effort high \
    --benchmarks "$BENCHES" \
    --restart-cmd "bash $BASE/start_qwen4_v7_server.sh $ZCHAIN $CAL4" \
    --server-pid-file "$PIDFILE" &
EVAL_PID=$!
EVAL_RC=0
wait "$EVAL_PID" || EVAL_RC=$?
EVAL_PID=""
echo "[run_think_v7] Exited with code $EVAL_RC"
exit "$EVAL_RC"
