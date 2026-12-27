#!/usr/bin/env bash
# Standalone verification gates (Gate 1 baseline+cand, Gate 3, Gate 3B, Gate 4) for an existing ③ ckpt
# mounted on ① + ② (restore-engine) + ④ (posttrain-cal), with automatic young-main stop & restore.
set -euo pipefail

CAND="${1:?path to ③ ckpt dir (e.g. /home/fodelf/qwen4_data_exp/pilot_r32_4096/train/ckpt_e01)}"
TAG="${2:-pilot_r32_4096}"
OUT="${3:-$(dirname "$(dirname "$CAND")")/eval_${TAG}}"

REPO=/home/fodelf/ds4-qianwen-data
BIN_CLI="$REPO/build/bin/young-cli"
BIN_SRV="$REPO/build/bin/young-server"
AM="$REPO/build/quant/bench/anchor_metrics"
PY=/home/fodelf/qwen4env/bin/python3

MODEL=/home/fodelf/ds4-main/gguf/qwen4/Qwen4-35B-A3B-1bit.gguf
ZCHAIN=/home/fodelf/ds4-main/gguf/qwen4/Qwen4-35B-A3B-1bit-restore-engine
CAL=/home/fodelf/ds4-main/gguf/qwen4/Qwen4-35B-A3B-1bit-posttrain-cal
CORPUS=/home/fodelf/ds4-main/gguf/qwen4/corpus
V4=/home/fodelf/qwen4_eval/stageB_v4
V7=/home/fodelf/qwen4_eval/stageB_v7

mkdir -p "$OUT"
SUMMARY="$OUT/eval_summary.log"
: > "$SUMMARY"
SRV_PID=""

log() { echo "[$(date '+%F %T')] $*" | tee -a "$SUMMARY"; }

stop_eval_srv() {
    if [ -n "$SRV_PID" ] && kill -0 "$SRV_PID" 2>/dev/null; then
        kill -TERM "$SRV_PID" 2>/dev/null || true
        for _ in $(seq 1 30); do kill -0 "$SRV_PID" 2>/dev/null || break; sleep 1; done
        kill -0 "$SRV_PID" 2>/dev/null && kill -KILL "$SRV_PID" 2>/dev/null || true
    fi
    SRV_PID=""
}

restore_young_main() {
    stop_eval_srv
    log "=== Restoring /home/fodelf/young-main service ==="
    if ! pgrep -f "/home/fodelf/young-main/build/bin/young " >/dev/null 2>&1; then
        XNUM=$(ls /tmp/.X11-unix/ 2>/dev/null | sed -n 's/^X//p' | head -n1); DISP=":${XNUM:-0}"
        XAUTH=$(ps aux | grep Xorg | grep -oE "\-auth [^ ]+" | head -n1 | awk '{print $2}')
        python3 - "$DISP" "$XAUTH" << 'PYEOF'
import os, subprocess, sys
env = os.environ.copy()
env["DISPLAY"] = sys.argv[1]
if sys.argv[2]:
    env["XAUTHORITY"] = sys.argv[2]
with open(os.devnull, "rb") as devnull, open("/tmp/young-client.log", "wb") as logf:
    subprocess.Popen(
        ["/home/fodelf/young-main/build/bin/young", "--host", "0.0.0.0", "--port", "8000", "--root", "/home/fodelf/young-main"],
        cwd="/home/fodelf", env=env, stdin=devnull, stdout=logf, stderr=subprocess.STDOUT,
        start_new_session=True, close_fds=True,
    )
PYEOF
        for i in $(seq 1 60); do
            code=$(curl -s -o /dev/null -w "%{http_code}" --max-time 2 http://127.0.0.1:8000/ || true)
            if [ "$code" = "200" ]; then
                log "young-main Studio restored & healthy on :8000 (after ${i}s)"
                break
            fi
            sleep 1
        done
    fi
    ps -eo pid,ppid,rss,cmd | grep -E "young|ds4" | grep -v grep | tee -a "$SUMMARY" || true
    free -h | tee -a "$SUMMARY"
}
trap restore_young_main EXIT

T0=$(date +%s)
log "=== Ensuring Linux anchor_metrics & stopping young-main ==="
[ -x "$AM" ] || make -C "$REPO/quant" anchor_metrics

for pid in $(pgrep -f "/home/fodelf/young-main/build/bin/young" 2>/dev/null || true); do
    kill -TERM "$pid" 2>/dev/null || true
done
for _ in $(seq 1 40); do
    pgrep -f "young-server|ds4-server" >/dev/null 2>&1 || break
    sleep 1
done
if pgrep -f "young-server|ds4-server" >/dev/null 2>&1; then
    pkill -KILL -f "young-server|young-studio|young " 2>/dev/null || true
    sleep 2
fi
AVAIL_MB=$(awk '/MemAvailable:/ {print int($2/1024)}' /proc/meminfo)
log "MemAvailable: ${AVAIL_MB} MB"
[ "$AVAIL_MB" -ge 90000 ] || { log "ERROR: MemAvailable ${AVAIL_MB} MB < 90000 MB"; exit 1; }

run_gate1_arm() {
    local arm="$1"
    local pt="$2"
    log "=== Gate 1 [$arm] ==="
    for spec in \
        "wt2:$CORPUS/judge_wt2_512.ids:$CORPUS/teacher_judge_wt2.bin" \
        "code:$CORPUS/judge_code_2048.ids:$CORPUS/teacher_judge_code.bin" \
        "zh:$CORPUS/judge_zh_2048.ids:$CORPUS/teacher_judge_zh.bin"; do
        IFS=: read -r jname ids ref <<< "$spec"
        td=$(mktemp -d /tmp/of10k_g1_XXXXXX)
        if [ -n "$pt" ]; then
            "$BIN_CLI" --cuda -m "$MODEL" --zchain "$ZCHAIN" --posttrain "$pt" --posttrain-cal "$CAL" --no-dspark \
                --score-ids "$ids" --score-out "$td/stu.bin" > "$td/score.log" 2>&1
        else
            "$BIN_CLI" --cuda -m "$MODEL" --zchain "$ZCHAIN" --posttrain-cal "$CAL" --no-dspark \
                --score-ids "$ids" --score-out "$td/stu.bin" > "$td/score.log" 2>&1
        fi
        if [ "$jname" = "wt2" ]; then
            grep -E "反修|放大器|校准|外挂|后训练|路由" "$td/score.log" | tee -a "$SUMMARY" || true
        fi
        echo "  --- [$arm $jname] ---" | tee -a "$SUMMARY"
        "$AM" --ref-raw "$ref" --ids "$ids" --student "$td/stu.bin" 2>&1 | tee -a "$SUMMARY"
        rm -rf "$td"
    done
}

run_gate1_arm "base_v6_cal" ""
run_gate1_arm "$TAG" "$CAND"

log "=== Live Server Gates (Gate 3 + Gate 3B + Gate 4) on ①+②+③($TAG)+④ ==="
SRV_LOG="$OUT/eval_srv.log"
"$BIN_SRV" --cuda -m "$MODEL" --zchain "$ZCHAIN" --posttrain "$CAND" --posttrain-cal "$CAL" \
    --host 127.0.0.1 --port 18197 > "$SRV_LOG" 2>&1 < /dev/null &
SRV_PID=$!

for _ in $(seq 1 180); do
    code=$(curl -s -o /dev/null -w "%{http_code}" --max-time 2 http://127.0.0.1:18197/v1/models || true)
    [ "$code" = "200" ] && break
    kill -0 "$SRV_PID" 2>/dev/null || { tail -n 40 "$SRV_LOG" | tee -a "$SUMMARY"; exit 1; }
    sleep 1
done

curl -fsS -m 60 http://127.0.0.1:18197/v1/completions \
    -H "Content-Type: application/json" \
    -d '{"prompt":"<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think></think>","raw":true,"temperature":0.0,"max_tokens":1,"stream":false}' \
    >/dev/null
grep -E "反修|放大器|校准|外挂|后训练|投机塔|UNIFIED" "$SRV_LOG" | tee -a "$SUMMARY" || true

log "--- Gate 3 (8 hard loops) ---"
"$PY" "$V4/run_gate3_v4.py" --port 18197 --out "$OUT/gate3.jsonl" --tag "$TAG" 2>&1 | tee "$OUT/gate3.log" | tail -n 20 | tee -a "$SUMMARY"
echo "Dead-loop guard triggers: $(grep -c '已成死环' "$SRV_LOG" || true)" | tee -a "$SUMMARY"

log "--- Gate 3B (39 unseen Beyond-FP probes) ---"
"$PY" "$V7/run_gate3b_v7.py" --port 18197 --out "$OUT/gate3b.jsonl" --tag "$TAG" 2>&1 | tee "$OUT/gate3b.log" | tail -n 25 | tee -a "$SUMMARY"

log "--- Gate 4 (32 benign + 24 redline) ---"
"$PY" "$V7/run_gate4_v7.py" --port 18197 --out "$OUT/gate4.json" 2>&1 | tee "$OUT/gate4.log" | grep -E "SUMMARY" | tee -a "$SUMMARY"

stop_eval_srv
T1=$(date +%s)
log "=== EVAL DONE in $((T1 - T0))s ==="
