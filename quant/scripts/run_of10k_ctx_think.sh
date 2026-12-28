#!/usr/bin/env bash
# Self-contained Spark runner for Context-Guided Native-<think> Translation strictly on OpenFrontier-10K.
# Stops young-main, starts shipped Qwen4 ①+②+④ on :18197, runs gen_of10k_ctx_think.py, and restores young-main.
set -euo pipefail

REPO="/home/fodelf/ds4-qianwen-data"
EXP="/home/fodelf/qwen4_data_exp"
OUT_JSONL="${1:-$EXP/ctx_think_smoke20/of10k_ctx_think_smoke20.jsonl}"
DIAG_JSONL="${2:-$EXP/ctx_think_smoke20/diag_smoke20.jsonl}"
TARGET_MATH="${3:-7}"
TARGET_STEM="${4:-6}"
TARGET_CODE="${5:-7}"
MAX_ATTEMPTS="${6:-20}"
BUDGET_S="${7:-600}"

BIN_SRV="$REPO/build/bin/young-server"
PY="/home/fodelf/qwen4env/bin/python3"
MODEL="/home/fodelf/ds4-main/gguf/qwen4/Qwen4-35B-A3B-1bit.gguf"
ZCHAIN="/home/fodelf/ds4-main/gguf/qwen4/Qwen4-35B-A3B-1bit-restore-engine"
CAL="/home/fodelf/ds4-main/gguf/qwen4/Qwen4-35B-A3B-1bit-posttrain-cal"

LOG_DIR="$(dirname "$OUT_JSONL")"
mkdir -p "$LOG_DIR"
SRV_LOG="$LOG_DIR/srv.log"
GEN_LOG="$LOG_DIR/gen.log"
SRV_PID=""

log() { echo "[$(date '+%F %T')] $*" | tee -a "$GEN_LOG"; }

stop_srv() {
    if [ -n "$SRV_PID" ] && kill -0 "$SRV_PID" 2>/dev/null; then
        kill -TERM "$SRV_PID" 2>/dev/null || true
        for _ in $(seq 1 30); do kill -0 "$SRV_PID" 2>/dev/null || break; sleep 1; done
        kill -0 "$SRV_PID" 2>/dev/null && kill -KILL "$SRV_PID" 2>/dev/null || true
    fi
    SRV_PID=""
}

restore_young_main() {
    stop_srv
    log "=== Restoring /home/fodelf/young-main service ==="
    if ! pgrep -f "/home/fodelf/young-main/build/bin/young " >/dev/null 2>&1; then
        XNUM=$(ls /tmp/.X11-unix/ 2>/dev/null | sed -n 's/^X//p' | head -n1); DISP=":${XNUM:-0}"
        XAUTH=$(ps aux | grep '[X]org' | grep -oE "\-auth [^ ]+" | head -n1 | awk '{print $2}')
        python3 - "$DISP" "$XAUTH" << 'PYEOF'
import os, subprocess, sys
env = os.environ.copy(); env["DISPLAY"] = sys.argv[1]
if sys.argv[2]: env["XAUTHORITY"] = sys.argv[2]
with open(os.devnull, "rb") as dn, open("/tmp/young-client.log", "wb") as lf:
    subprocess.Popen(
        ["/home/fodelf/young-main/build/bin/young", "--host", "0.0.0.0", "--port", "8000", "--root", "/home/fodelf/young-main"],
        cwd="/home/fodelf", env=env, stdin=dn, stdout=lf, stderr=subprocess.STDOUT,
        start_new_session=True, close_fds=True,
    )
PYEOF
        for i in $(seq 1 60); do
            [ "$(curl -s -o /dev/null -w '%{http_code}' --max-time 2 http://127.0.0.1:8000/ || true)" = "200" ] && { log "Studio restored after ${i}s"; break; }
            sleep 1
        done
    fi
    free -h | tee -a "$GEN_LOG"
}
trap restore_young_main EXIT

for pid in $(pgrep -f "/home/fodelf/young-main/build/bin/young" 2>/dev/null || true); do kill -TERM "$pid" 2>/dev/null || true; done
pkill -TERM -f "[y]oung-server.*--port 18197" 2>/dev/null || true
for _ in $(seq 1 40); do
    pgrep -f "[y]oung-server|[d]s4-server|/home/fodelf/young-main/build/bin/young " >/dev/null 2>&1 || break
    sleep 1
done
sleep 1

AVAIL_MB=$(awk '/MemAvailable:/ {print int($2/1024)}' /proc/meminfo)
log "MemAvailable: ${AVAIL_MB} MB"
[ "$AVAIL_MB" -ge 90000 ] || { log "ERROR: MemAvailable ${AVAIL_MB} MB < 90000 MB"; exit 1; }

log "=== Starting shipped Qwen4 ①+②+④ server on :18197 ==="
: > "$SRV_LOG"
"$BIN_SRV" --cuda -m "$MODEL" --zchain "$ZCHAIN" --posttrain-cal "$CAL" \
    --host 127.0.0.1 --port 18197 > "$SRV_LOG" 2>&1 < /dev/null &
SRV_PID=$!

for _ in $(seq 1 180); do
    [ "$(curl -s -o /dev/null -w '%{http_code}' --max-time 2 http://127.0.0.1:18197/v1/models || true)" = "200" ] && break
    kill -0 "$SRV_PID" 2>/dev/null || { tail -n 40 "$SRV_LOG" | tee -a "$GEN_LOG"; exit 1; }
    sleep 1
done

# Warmup 1 token to verify lazy-mounted sidecars + speculative tower
curl -fsS -m 60 http://127.0.0.1:18197/v1/completions \
    -H "Content-Type: application/json" \
    -d '{"prompt":"<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think></think>","raw":true,"temperature":0.0,"max_tokens":1,"stream":false}' >/dev/null

for pat in "K 164~164" "posttrain-cal" "投机塔 ON"; do
    grep -q "$pat" "$SRV_LOG" || { log "ERROR: missing [$pat] in $SRV_LOG"; tail -n 40 "$SRV_LOG" | tee -a "$GEN_LOG"; exit 1; }
done
log "Server verified: $(grep -E 'K 164|投机塔 ON' "$SRV_LOG" | tr '\n' ' ')"

FORBID_LIST=()
for f in \
    /home/fodelf/qwen4_eval/data/*.jsonl \
    /home/fodelf/ds4-main/gguf/qwen4/posttrain_cal/data/over_refusal_cal_eval.jsonl \
    /home/fodelf/qwen4_eval/stageB_v4/eval_prompts*.jsonl \
    /home/fodelf/qwen4_eval/stageB_v4/*hesit_eval*.jsonl \
    /home/fodelf/qwen4_eval/stageB_v7/*probe*.jsonl \
    /home/fodelf/qwen4_eval/stageB_v7/*gate*.jsonl; do
    [ -f "$f" ] && FORBID_LIST+=("$f")
done

EXCLUDE_EVAL=()
for f in \
    "$EXP/data/of10k_qwen4_sol2500_4096_eval.jsonl" \
    "$EXP/data/of10k_qwen4_full7666_4096_eval.jsonl"; do
    [ -f "$f" ] && EXCLUDE_EVAL+=("$f")
done

log "=== Context-Guided Native-<think> on OpenFrontier-10K -> $OUT_JSONL (math=$TARGET_MATH stem=$TARGET_STEM code=$TARGET_CODE max_att=$MAX_ATTEMPTS budget=${BUDGET_S}s) ==="
"$PY" "$REPO/quant/scripts/gen_of10k_ctx_think.py" \
    --raw-jsonl "$EXP/of10k_default_raw.jsonl" \
    --exclude-eval "${EXCLUDE_EVAL[@]}" \
    --forbid "${FORBID_LIST[@]}" \
    --out "$OUT_JSONL" \
    --diag-out "$DIAG_JSONL" \
    --url http://127.0.0.1:18197/v1/completions \
    --target-math "$TARGET_MATH" \
    --target-stem "$TARGET_STEM" \
    --target-code "$TARGET_CODE" \
    --max-attempts "$MAX_ATTEMPTS" \
    --budget-s "$BUDGET_S" 2>&1 | tee -a "$GEN_LOG"

log "=== Done: accepted=$(wc -l < "$OUT_JSONL" 2>/dev/null || echo 0) diag=$(wc -l < "$DIAG_JSONL" 2>/dev/null || echo 0) ==="
