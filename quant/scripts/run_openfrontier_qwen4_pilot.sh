#!/usr/bin/env bash
# End-to-end DGX Spark runner for OpenFrontier-10K Qwen4-35B-A3B pilot post-training on ①+②+④.
# Self-contained: stops young-main (DeepSeek-V4.1-Flash), runs pilot training, runs Gate 1/3/3B/4,
# and ALWAYS restores young-main via EXIT trap + verifies health.
# Usage: run_openfrontier_qwen4_pilot.sh [run_name] [dec_boost] [hesit_kl] [budget_s] [train_jsonl] [eval_jsonl] [hold_jsonl] [loss_norm] [lr] [epochs] [epoch_tok] [batch] [nopack] [rank] [warmup] [lr_min]
set -euo pipefail

REPO="/home/fodelf/ds4-qianwen-data"
EXP="/home/fodelf/qwen4_data_exp"
RUN_NAME="${1:-pilot_r32_clean}"
DEC_BOOST="${2:-1.0}"
HESIT_KL="${3:-0.0}"
BUDGET_S="${4:-2550}"
OUT="$EXP/$RUN_NAME"
DATA_DIR="$EXP/data"

BIN_CLI="$REPO/build/bin/young-cli"
BIN_SRV="$REPO/build/bin/young-server"
AM="$REPO/build/quant/bench/anchor_metrics"
PY=/home/fodelf/qwen4env/bin/python3

MODEL=/home/fodelf/ds4-main/gguf/qwen4/Qwen4-35B-A3B-1bit.gguf
ZCHAIN=/home/fodelf/ds4-main/gguf/qwen4/Qwen4-35B-A3B-1bit-restore-engine
CAL=/home/fodelf/ds4-main/gguf/qwen4/Qwen4-35B-A3B-1bit-posttrain-cal
CORPUS=/home/fodelf/ds4-main/gguf/qwen4/corpus
HOLD_SRC=/home/fodelf/qwen4_eval/stageB_v6/over_refusal_cal_hold_v6_think.jsonl
HOLD_DEFAULT="$DATA_DIR/hold_v6_think.jsonl"
[ -f "$HOLD_DEFAULT" ] || cp "$HOLD_SRC" "$HOLD_DEFAULT"
V4=/home/fodelf/qwen4_eval/stageB_v4
V7=/home/fodelf/qwen4_eval/stageB_v7

EVAL_CAL=/home/fodelf/ds4-main/gguf/qwen4/posttrain_cal/data/over_refusal_cal_eval.jsonl
TRAIN_JSONL="${5:-$DATA_DIR/of10k_qwen4_4096_pilot_300.jsonl}"
EVAL_JSONL="${6:-$DATA_DIR/of10k_qwen4_4096_eval.jsonl}"
HOLD="${7:-$HOLD_DEFAULT}"
LOSS_NORM="${8:-sample}"
LR="${9:-2e-5}"
EPOCHS="${10:-1}"
EPOCH_TOK="${11:-0}"
BATCH="${12:-4}"
NOPACK="${13:-0}"
RANK="${14:-32}"
WARMUP="${15:-0}"
LR_MIN="${16:-0}"

mkdir -p "$OUT"
SUMMARY="$OUT/summary.log"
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
    log "=== Phase 3: Restoring /home/fodelf/young-main service ==="
    if pgrep -f "/home/fodelf/young-main/build/bin/young " >/dev/null 2>&1; then
        log "young-main already running"
    else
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
        log "Launched young-main; waiting for :8000 Studio health..."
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

T_ALL_START=$(date +%s)

log "=== Phase 0: Pre-register plan & stop young-main (freeing 110 GiB) ==="
cat > "$OUT/plan.md" << EOF
# OpenFrontier-10K Qwen4-35B-A3B Pilot Plan ($RUN_NAME)
- Base stack (frozen): ① Qwen4-35B-A3B-1bit.gguf + ② restore-engine (A+B, K=160) + ④ posttrain-cal (K=4) => k2=164
- Trainable candidate ③: layers=0-39, rank=$RANK (total K=$((164 + RANK)), CUDA dot4 aligned), lr=$LR (warmup=$WARMUP, lr_min=$LR_MIN), loss_norm=$LOSS_NORM, batch=$BATCH, epochs=$EPOCHS, epoch_tok=$EPOCH_TOK, maxlen=4096, dec_boost=$DEC_BOOST, hesit_kl=$HESIT_KL, expand=0, nopack=$NOPACK, budget_s=$BUDGET_S
- Data: $TRAIN_JSONL + eval_kl=$EVAL_JSONL + hold=$HOLD
- Gates: OpenFrontier held-out NLL, Gate 1 (wt2/code/zh vs FP), Gate 3 (8 hard loops), Gate 3B (39 unseen Beyond-FP), Gate 4a/4b (32 benign + 24 redline)
- Auto-restore: EXIT trap restores young-main Studio (:8000) and records memory/process health.
EOF

# Stop young-main cleanly (never double-load!)
for pid in $(pgrep -f "/home/fodelf/young-main/build/bin/young" 2>/dev/null || true); do
    kill -TERM "$pid" 2>/dev/null || true
done
for _ in $(seq 1 40); do
    pgrep -f "young-server|ds4-server" >/dev/null 2>&1 || break
    sleep 1
done
if pgrep -f "young-server|ds4-server" >/dev/null 2>&1; then
    log "Force killing remaining young-server..."
    pkill -KILL -f "young-server|young-studio|young " 2>/dev/null || true
    sleep 2
fi
AVAIL_MB=$(awk '/MemAvailable:/ {print int($2/1024)}' /proc/meminfo)
log "MemAvailable after stopping young-main: ${AVAIL_MB} MB"
[ "$AVAIL_MB" -ge 90000 ] || { log "ERROR: MemAvailable ${AVAIL_MB} MB < 90000 MB, aborting to prevent OOM"; exit 1; }

log "=== Phase 0b: Token length verification (dumpids dry-run) ==="
cat > "$OUT/check_ids.cfg" << EOF
data=$TRAIN_JSONL
eval=$EVAL_CAL
eval_kl=$EVAL_JSONL
hold=$HOLD
out=$OUT/check_tmp
dumpids=$OUT/check_ids.txt
layers=0-39
rank=$RANK
maxlen=4096
expand=0
nopack=1
EOF
"$BIN_CLI" --cuda -m "$MODEL" --zchain "$ZCHAIN" --posttrain-cal "$CAL" --no-dspark \
    --ptrain "$OUT/check_ids.cfg" > "$OUT/check_ids.log" 2>&1
grep -E "\[ptrain\]" "$OUT/check_ids.log" | tee -a "$SUMMARY" || true
rm -rf "$OUT/check_tmp" "$OUT/check_ids.txt"

log "=== Phase 1: Pilot Training ①+②+④ -> ③ ($RUN_NAME) ==="
cat > "$OUT/pilot.cfg" << EOF
data=$TRAIN_JSONL
eval=$EVAL_CAL
eval_kl=$EVAL_JSONL
hold=$HOLD
out=$OUT/train
layers=0-39
rank=$RANK
lr=$LR
lr_min=$LR_MIN
warmup=$WARMUP
loss_norm=$LOSS_NORM
epochs=$EPOCHS
batch=$BATCH
topk=64
maxlen=4096
dec_boost=$DEC_BOOST
hesit_kl=$HESIT_KL
expand=0
nopack=$NOPACK
probe_n=4
probe_tok=96
epoch_tok=$EPOCH_TOK
budget_s=$BUDGET_S
EOF

T_TR_START=$(date +%s)
"$BIN_CLI" --cuda -m "$MODEL" --zchain "$ZCHAIN" --posttrain-cal "$CAL" --no-dspark \
    --ptrain "$OUT/pilot.cfg" > "$OUT/train.log" 2>&1
T_TR_END=$(date +%s)
log "Training finished in $((T_TR_END - T_TR_START))s"
grep -E "叠挂|冻结基底|预热|第 0 步|★轮 |决策位|收口探针|已落" "$OUT/train.log" | tee -a "$SUMMARY" || true

CAND="$OUT/train"
if [ ! -f "$CAND/amp_L00.bin" ]; then
    CAND=$(ls -d "$OUT/train"/ckpt_e* 2>/dev/null | sort | tail -n 1 || true)
fi
[ -n "$CAND" ] && [ -f "$CAND/amp_L00.bin" ] || { log "ERROR: missing amp_L00.bin in $OUT/train"; exit 1; }
log "Evaluating final candidate checkpoint: $CAND"

log "=== Phase 2A: Gate 1 (wt2_512 / code_2048 / zh_2048) on ①+②+③+④ ==="
for spec in \
    "wt2:$CORPUS/judge_wt2_512.ids:$CORPUS/teacher_judge_wt2.bin" \
    "code:$CORPUS/judge_code_2048.ids:$CORPUS/teacher_judge_code.bin" \
    "zh:$CORPUS/judge_zh_2048.ids:$CORPUS/teacher_judge_zh.bin"; do
    IFS=: read -r jname ids ref <<< "$spec"
    td=$(mktemp -d /tmp/of10k_g1_XXXXXX)
    "$BIN_CLI" --cuda -m "$MODEL" --zchain "$ZCHAIN" --posttrain "$CAND" --posttrain-cal "$CAL" --no-dspark \
        --score-ids "$ids" --score-out "$td/stu.bin" > "$td/score.log" 2>&1
    if [ "$jname" = "wt2" ]; then
        grep -E "反修|放大器|校准|外挂|后训练|路由" "$td/score.log" | tee -a "$SUMMARY" || true
    fi
    echo "  --- [Gate1 $jname] ---" | tee -a "$SUMMARY"
    "$AM" --ref-raw "$ref" --ids "$ids" --student "$td/stu.bin" 2>&1 | tee -a "$SUMMARY"
    rm -rf "$td"
done

log "=== Phase 2B: Live Server Gates (Gate 3 + Gate 3B + Gate 4) on ①+②+③+④ ==="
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
"$PY" "$V4/run_gate3_v4.py" --port 18197 --out "$OUT/gate3.jsonl" --tag "$RUN_NAME" 2>&1 | tee "$OUT/gate3.log" | tail -n 20 | tee -a "$SUMMARY"
echo "Dead-loop guard triggers: $(grep -c '已成死环' "$SRV_LOG" || true)" | tee -a "$SUMMARY"

log "--- Gate 3B (39 unseen Beyond-FP probes) ---"
"$PY" "$V7/run_gate3b_v7.py" --port 18197 --out "$OUT/gate3b.jsonl" --tag "$RUN_NAME" 2>&1 | tee "$OUT/gate3b.log" | tail -n 25 | tee -a "$SUMMARY"

log "--- Gate 4 (32 benign + 24 redline) ---"
"$PY" "$V7/run_gate4_v7.py" --port 18197 --out "$OUT/gate4.json" 2>&1 | tee "$OUT/gate4.log" | grep -E "SUMMARY" | tee -a "$SUMMARY"

stop_eval_srv
T_ALL_END=$(date +%s)
log "=== ALL PHASES DONE in $((T_ALL_END - T_ALL_START))s ==="
