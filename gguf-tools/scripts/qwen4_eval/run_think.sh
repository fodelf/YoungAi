#!/usr/bin/env bash
set -euo pipefail

BASE="/home/fodelf/qwen4_eval"
PY="/home/fodelf/qwen4env/bin/python3"
CMD_JSON="$BASE/orig_server_cmdline.json"
CMD_TXT="$BASE/orig_server_cmdline.txt"
EVAL_PID=""
RESTORED=0

mem_avail_mb() {
    awk '/^MemAvailable:/ {printf "%d\n", $2 / 1024; exit}' /proc/meminfo
}

stop_all_ds4_server() {
    local min_avail_mb="${1:-95000}"
    if pgrep -x ds4-server >/dev/null 2>&1; then
        echo "[run_think] Sending SIGTERM to ds4-server..."
        pkill -TERM -x ds4-server || true
        for _ in $(seq 1 60); do
            if ! pgrep -x ds4-server >/dev/null 2>&1; then
                break
            fi
            sleep 1
        done
        if pgrep -x ds4-server >/dev/null 2>&1; then
            echo "[run_think] Sending SIGKILL to stuck ds4-server..."
            pkill -KILL -x ds4-server || true
            for _ in $(seq 1 60); do
                if ! pgrep -x ds4-server >/dev/null 2>&1; then
                    break
                fi
                sleep 1
            done
        fi
    fi
    for _ in $(seq 1 30); do
        local av
        av=$(mem_avail_mb)
        if [ "$av" -ge "$min_avail_mb" ]; then
            echo "[run_think] ds4-server stopped; MemAvailable=${av} MB (>= ${min_avail_mb} MB)"
            return 0
        fi
        sleep 1
    done
    echo "[run_think] WARN: MemAvailable=$(mem_avail_mb) MB < ${min_avail_mb} MB after stopping ds4-server"
}

restore_orig_server() {
    local rc=$?
    if [ "$RESTORED" -eq 1 ]; then
        return
    fi
    RESTORED=1
    trap - EXIT INT TERM

    echo "[run_think] Restoring original DeepSeek-V4.1-Flash-1017 server (exit_code=$rc)..."
    if [ -n "${EVAL_PID:-}" ] && kill -0 "$EVAL_PID" 2>/dev/null; then
        kill -TERM "$EVAL_PID" 2>/dev/null || true
        for _ in $(seq 1 15); do
            if ! kill -0 "$EVAL_PID" 2>/dev/null; then
                break
            fi
            sleep 1
        done
        kill -KILL "$EVAL_PID" 2>/dev/null || true
    fi

    stop_all_ds4_server 100000

    if [ ! -f "$CMD_JSON" ]; then
        echo "[run_think] ERROR: $CMD_JSON not found; cannot restore original server!" >&2
        exit 1
    fi

    "$PY" - "$CMD_JSON" <<'PYEOF'
import datetime as dt
import json
import os
import subprocess
import sys
from pathlib import Path

cmd_json = Path(sys.argv[1])
argv = json.loads(cmd_json.read_text(encoding="utf-8"))
ts = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
trace_dir = Path("/home/fodelf/ds4-main/gguf/v41/night/trace")
trace_dir.mkdir(parents=True, exist_ok=True)
trace_path = str(trace_dir / f"serve_{ts}.txt")
(trace_dir / "current").write_text(trace_path + "\n", encoding="utf-8")

new_argv = list(argv)
for i, a in enumerate(new_argv):
    if a == "--trace" and i + 1 < len(new_argv):
        new_argv[i + 1] = trace_path
        break

os.chdir("/home/fodelf/ds4-main")
log_path = Path("/home/fodelf/ds4-main/gguf/v41/night/restore_server.log")
with log_path.open("wb") as lf:
    proc = subprocess.Popen(
        new_argv,
        cwd="/home/fodelf/ds4-main",
        stdin=subprocess.DEVNULL,
        stdout=lf,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
print(f"[restore] Spawned original ds4-server pid={proc.pid} trace={trace_path}")
PYEOF

    local up=0
    for _ in $(seq 1 60); do
        local code
        code=$(curl -s -o /dev/null -w "%{http_code}" --max-time 3 http://127.0.0.1:8001/v1/models || true)
        if [ "$code" = "200" ]; then
            up=1
            break
        fi
        sleep 5
    done
    if [ "$up" -eq 1 ]; then
        echo "[run_think] Original DeepSeek-V4.1-Flash-1017 server RESTORED and healthy on 127.0.0.1:8001"
    else
        echo "[run_think] ERROR: Timeout waiting for http://127.0.0.1:8001/v1/models after restore!" >&2
    fi
}

QWEN4_BIN="$BASE/bin/ds4-server"
QWEN4_LOG="$BASE/logs/qwen4_server.log"

qwen4_warm_and_ready() {
    [ -f "$CMD_JSON" ] || return 1
    pgrep -f "$QWEN4_BIN" >/dev/null 2>&1 || return 1
    local code
    code=$(curl -s -o /dev/null -w "%{http_code}" --max-time 3 http://127.0.0.1:8089/v1/models || true)
    [ "$code" = "200" ] || return 1
    [ -f "$QWEN4_LOG" ] || return 1
    grep -q "反修还原侧车 ②.*Qwen4-35B-A3B-1bit-restore-engine" "$QWEN4_LOG" || return 1
    grep -q "校准外挂 ④.*over-refusal-cal-1bit-v1/ckpt_e01" "$QWEN4_LOG" || return 1
    return 0
}

if qwen4_warm_and_ready; then
    echo "[run_think] Reusing healthy warm Qwen4 server on 127.0.0.1:8089 (② + ④ verified)"
    trap restore_orig_server EXIT INT TERM
else
    if [ ! -f "$CMD_JSON" ]; then
        "$PY" - "$CMD_JSON" "$CMD_TXT" <<'PYEOF'
import json
import subprocess
import sys
from pathlib import Path

cmd_json = Path(sys.argv[1])
cmd_txt = Path(sys.argv[2])
pids = subprocess.check_output(["pgrep", "-x", "ds4-server"], text=True).split()
chosen = None
for pid in pids:
    raw = Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\x00")
    argv = [x.decode("utf-8") for x in raw if x]
    if any("DeepSeek-V4.1-Flash-1017" in a for a in argv):
        chosen = argv
        break
if not chosen:
    raise SystemExit("ERROR: DeepSeek-V4.1-Flash-1017 ds4-server not found in /proc!")
cmd_json.write_text(json.dumps(chosen, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
cmd_txt.write_text(" ".join(chosen) + "\n", encoding="utf-8")
print(f"[capture] Saved DeepSeek cmdline ({len(chosen)} args) to {cmd_json}")
PYEOF
    fi

    stop_all_ds4_server 95000
    sleep 3
    if pgrep -x ds4-server >/dev/null 2>&1; then
        echo "[run_think] ERROR: ds4-server unexpectedly restarted while stopped!" >&2
        exit 1
    fi

    trap restore_orig_server EXIT INT TERM
    bash "$BASE/start_qwen4_server.sh"
fi

# 2-request thinking + Qwen4 ChatML + MTP smoke gate
"$PY" - <<'PYEOF'
import json
import time
import requests

# Smoke 1: POST /v1/completions with raw=True + think=True + reasoning_effort="high"
prompt = (
    "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n"
    "<|im_start|>user\nWhat is 17 * 23 + 9?\n\n"
    "Please reason step by step, and put your final answer within \\boxed{}.<|im_end|>\n"
    "<|im_start|>assistant\n<think>"
)
r1 = requests.post(
    "http://127.0.0.1:8089/v1/completions",
    json={
        "model": "qwen4-35b-a3b-1bit",
        "prompt": prompt,
        "raw": True,
        "think": True,
        "reasoning_effort": "high",
        "max_tokens": 1024,
        "temperature": 0.0,
        "top_p": 1.0,
        "top_k": 0,
        "presence_penalty": 0.0,
        "frequency_penalty": 0.0,
        "stop": ["<|im_end|>", "<|endoftext|>"],
        "stream": False,
    },
    timeout=180,
)
assert r1.status_code == 200, f"Smoke 1 HTTP {r1.status_code}: {r1.text}"
j1 = r1.json()
txt1 = j1["choices"][0]["text"]
print("[smoke-1 /v1/completions] usage:", j1.get("usage"), "len:", len(txt1))
assert "</think>" in txt1, f"Smoke 1 missing </think>: {txt1[-200:]!r}"
body1 = txt1.split("</think>")[-1]
assert "400" in body1, f"Smoke 1 body missing 400: {body1!r}"

# Smoke 2: POST /v1/chat/completions (verifies Qwen4 ChatML fix in ds4-server)
r2 = requests.post(
    "http://127.0.0.1:8089/v1/chat/completions",
    json={
        "model": "qwen4-35b-a3b-1bit",
        "reasoning_effort": "high",
        "max_tokens": 1024,
        "temperature": 0.0,
        "top_p": 1.0,
        "top_k": 0,
        "presence_penalty": 0.0,
        "frequency_penalty": 0.0,
        "messages": [{"role": "user", "content": "What is 17 * 23 + 9?"}],
        "stream": False,
    },
    timeout=180,
)
assert r2.status_code == 200, f"Smoke 2 HTTP {r2.status_code}: {r2.text}"
j2 = r2.json()
msg2 = j2["choices"][0]["message"]
rc2 = msg2.get("reasoning_content") or ""
c2 = msg2.get("content") or ""
print("[smoke-2 /v1/chat/completions] usage:", j2.get("usage"), "rc_len:", len(rc2), "content:", repr(c2[-120:]))
assert len(rc2.strip()) > 0, f"Smoke 2 empty reasoning_content: {msg2!r}"
assert "400" in c2, f"Smoke 2 content missing 400: {c2!r}"

time.sleep(1)
log = open("/home/fodelf/qwen4_eval/logs/qwen4_server.log", "r", encoding="utf-8", errors="replace").read()
assert "[v41] DSpark:" in log and "(MTP)" in log, "MTP log ([v41] DSpark: ... (MTP)) missing!"
for line in log.splitlines():
    if "DSpark:" in line or "decode" in line or "prefill" in line:
        print("[smoke-log]", line)
PYEOF

# Run 3 pure reasoning benchmarks with high thinking -> results_think/
"$PY" "$BASE/run_eval.py" \
    --url http://127.0.0.1:8089 \
    --data-dir "$BASE/data" \
    --results-dir "$BASE/results_think" \
    --log-file "$BASE/logs/eval_think.log" \
    --reasoning-effort high \
    --benchmarks math500,cruxeval,gsm8k \
    --restart-cmd "bash $BASE/start_qwen4_server.sh" &
EVAL_PID=$!
EVAL_RC=0
wait "$EVAL_PID" || EVAL_RC=$?
EVAL_PID=""
echo "[run_think] Evaluation exited with code $EVAL_RC"
exit "$EVAL_RC"
