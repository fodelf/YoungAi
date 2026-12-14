#!/usr/bin/env bash
set -euo pipefail

BASE="/home/fodelf/qwen4_eval"
PY="/home/fodelf/qwen4env/bin/python3"
PIDFILE="$BASE/logs/qwen4_v6_server.pid"
EVAL_PID=""

cleanup_qwen4_server() {
    local rc=$?
    trap - EXIT INT TERM
    if [ -n "${EVAL_PID:-}" ] && kill -0 "$EVAL_PID" 2>/dev/null; then
        kill -TERM "$EVAL_PID" 2>/dev/null || true
        for _ in $(seq 1 15); do
            kill -0 "$EVAL_PID" 2>/dev/null || break
            sleep 1
        done
        kill -0 "$EVAL_PID" 2>/dev/null && kill -KILL "$EVAL_PID" 2>/dev/null || true
    fi
    if [ -f "$PIDFILE" ]; then
        local spid
        spid=$(cat "$PIDFILE" 2>/dev/null || true)
        if [ -n "$spid" ] && kill -0 "$spid" 2>/dev/null; then
            kill -TERM "$spid" 2>/dev/null || true
            for _ in $(seq 1 30); do
                kill -0 "$spid" 2>/dev/null || break
                sleep 1
            done
            kill -0 "$spid" 2>/dev/null && kill -KILL "$spid" 2>/dev/null || true
        fi
    fi
    pkill -TERM -f "^/home/fodelf/ds4-main/ds4-server .*--port 8089" 2>/dev/null || true
    echo "[run_think_v6] Qwen4 server stopped (exit_code=$rc); DeepSeek :8001 left untouched as requested."
}
trap cleanup_qwen4_server EXIT INT TERM

code=$(curl -s -o /dev/null -w "%{http_code}" --max-time 2 http://127.0.0.1:8089/v1/models || true)
if [ "$code" != "200" ]; then
    bash "$BASE/start_qwen4_v6_server.sh"
fi

"$PY" "$BASE/run_eval.py" \
    --url http://127.0.0.1:8089 \
    --data-dir "$BASE/data" \
    --results-dir "$BASE/results_think_v6" \
    --log-file "$BASE/logs/eval_think_v6.log" \
    --reasoning-effort high \
    --benchmarks math500,cruxeval,gsm8k,mmlu_pro \
    --restart-cmd "bash $BASE/start_qwen4_v6_server.sh" \
    --server-pid-file "$PIDFILE" &
EVAL_PID=$!
EVAL_RC=0
wait "$EVAL_PID" || EVAL_RC=$?
EVAL_PID=""
echo "[run_think_v6] Evaluation exited with code $EVAL_RC"
exit "$EVAL_RC"
