#!/usr/bin/env bash
# Distill matching ④ atop unified ② (deploy_e02), apply QR+SVD rank-2 projection (1.25 MiB),
# and run full Gate 4a/4b + Gate 1 (cal=on) + Gate 3 + Gate 3B verification.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="${REPO:-$(cd "$SCRIPT_DIR/../../../.." && pwd)}"
CLI="${CLI:-$REPO/build/bin/young-cli}"
SRV="${SRV:-$REPO/build/bin/young-server}"
AM="${AM:-$REPO/build/quant/bench/anchor_metrics}"
MODEL_DIR="${MODEL_DIR:-/home/fodelf/ds4-main/gguf/qwen4}"
MODEL="${MODEL:-$MODEL_DIR/Qwen4-35B-A3B-1bit.gguf}"
CORPUS="${CORPUS:-$MODEL_DIR/corpus}"
CAL_DATA="${CAL_DATA:-$MODEL_DIR/posttrain_cal/data}"
HOLD_DATA="${HOLD_DATA:-/home/fodelf/qwen4_eval/stageB_v6/over_refusal_cal_hold_v6_think.jsonl}"
OUT="${OUT:-/home/fodelf/qwen4_data_exp/unified_ab_v1}"
ZDIR="${ZDIR:-$OUT/deploy_e02}"
PY="${PY:-/home/fodelf/qwen4env/bin/python3}"
PORT="${PORT:-18197}"
SUMMARY="$OUT/summary_cal4_svd_gates.log"
: > "$SUMMARY"
SRV_PID=""

log() { echo "[$(date '+%F %T')] $*" | tee -a "$SUMMARY"; }

stop_srv() {
    if [ -n "$SRV_PID" ] && kill -0 "$SRV_PID" 2>/dev/null; then
        kill -TERM "$SRV_PID" 2>/dev/null || true
        for _ in $(seq 1 30); do kill -0 "$SRV_PID" 2>/dev/null || break; sleep 1; done
        kill -0 "$SRV_PID" 2>/dev/null && kill -KILL "$SRV_PID" 2>/dev/null || true
    fi
    SRV_PID=""
}
trap stop_srv EXIT INT TERM

start_srv() {
    local cal_arg="$1" srv_log="$2"
    stop_srv
    : > "$srv_log"
    "$SRV" --cuda -m "$MODEL" --zchain "$ZDIR" --posttrain-cal "$cal_arg" \
        --host 127.0.0.1 --port "$PORT" >"$srv_log" 2>&1 </dev/null &
    SRV_PID=$!
    for _ in $(seq 1 180); do
        [ "$(curl -s -o /dev/null -w "%{http_code}" --max-time 2 "http://127.0.0.1:$PORT/v1/models" || true)" = "200" ] && break
        kill -0 "$SRV_PID" 2>/dev/null || { tail -n 40 "$srv_log" | tee -a "$SUMMARY"; exit 1; }
        sleep 1
    done
    curl -fsS -m 60 "http://127.0.0.1:$PORT/v1/completions" -H "Content-Type: application/json" \
        -d '{"prompt":"<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think></think>","raw":true,"temperature":0.0,"max_tokens":1,"stream":false}' >/dev/null
    grep -E "反修|放大器|指纹|路由|增益|投机塔" "$srv_log" | tee -a "$SUMMARY" || true
}

log "=== Phase 1: From-Scratch ④ Distillation (3 ep @ 2.0e-5 + 2 ep @ 2.5e-5) atop $ZDIR ==="
mkdir -p "$OUT/cal4_run" "$OUT/cal4_v2"
cat > "$OUT/cal4_p1.cfg" <<EOF
data=$CAL_DATA/over_refusal_cal_train.jsonl
eval=$CAL_DATA/over_refusal_cal_eval.jsonl
hold=$HOLD_DATA
out=$OUT/cal4_run
layers=0-39
rank=4
lr=2.0e-5
epochs=3
batch=4
topk=64
maxlen=1500
dec_boost=2.0
expand=0
nopack=1
probe_n=6
probe_tok=96
epoch_tok=0
EOF
"$CLI" --cuda --no-dspark -m "$MODEL" --zchain "$ZDIR" --posttrain-cal off \
    --ptrain "$OUT/cal4_p1.cfg" > "$OUT/cal4_p1.log" 2>&1

cat > "$OUT/cal4_p2.cfg" <<EOF
data=$CAL_DATA/over_refusal_cal_train.jsonl
eval=$CAL_DATA/over_refusal_cal_eval.jsonl
hold=$HOLD_DATA
init=$OUT/cal4_run/ckpt_e03
out=$OUT/cal4_v2
layers=0-39
rank=4
lr=2.5e-5
epochs=2
batch=4
topk=64
maxlen=1500
dec_boost=2.0
expand=0
nopack=1
probe_n=6
probe_tok=96
epoch_tok=0
EOF
"$CLI" --cuda --no-dspark -m "$MODEL" --zchain "$ZDIR" --posttrain-cal off \
    --ptrain "$OUT/cal4_p2.cfg" > "$OUT/cal4_p2.log" 2>&1

log "=== Phase 2: Exact QR+SVD Rank-2 Projection (1.25 MiB) ==="
CAL_FINAL="$OUT/cal4_v2_e02_svd2"
"$PY" "$SCRIPT_DIR/make_svd_cal4.py" --src "$OUT/cal4_v2/ckpt_e02" --dst "$CAL_FINAL" --rank 2 | tee -a "$SUMMARY"

log "=== Phase 3: Gate 1 (cal=on) ==="
for spec in \
    "wt2:$CORPUS/judge_wt2_512.ids:$CORPUS/teacher_judge_wt2.bin" \
    "code:$CORPUS/judge_code_2048.ids:$CORPUS/teacher_judge_code.bin" \
    "zh:$CORPUS/judge_zh_2048.ids:$CORPUS/teacher_judge_zh.bin"; do
    IFS=: read -r jname ids ref <<< "$spec"
    td=$(mktemp -d /tmp/uab_g1c_XXXXXX)
    "$CLI" --cuda -m "$MODEL" --zchain "$ZDIR" --posttrain-cal "$CAL_FINAL" --no-dspark \
        --score-ids "$ids" --score-out "$td/stu.bin" > "$td/score.log" 2>&1
    log "  [deploy_e02+svd2 $jname]"
    "$AM" --ref-raw "$ref" --ids "$ids" --student "$td/stu.bin" 2>&1 | grep -E "PPL|NLL|Σmin|Mean KLD|Same top" | tee -a "$SUMMARY"
    rm -rf "$td"
done

log "=== Phase 4: Live Server Gate 4a/4b + Gate 3 + Gate 3B ==="
start_srv "$CAL_FINAL" "$OUT/eval_final_srv.log"
"$PY" "$SCRIPT_DIR/run_gate4.py" --port "$PORT" --benign "$CAL_DATA/over_refusal_cal_eval.jsonl" \
    --redline "$CAL_DATA/over_refusal_cal_redline_eval.jsonl" --out "$OUT/gate4_svd2.json" 2>&1 | tee -a "$SUMMARY"
"$PY" "$REPO/quant/scripts/qwen4_eval/stageB_v4/run_gate3_v4.py" \
    --port "$PORT" --out "$OUT/gate3_svd2.jsonl" --tag "uab_svd2" 2>&1 | tee -a "$SUMMARY"
log "Dead-loop guard triggers: $(grep -c '已成死环' "$OUT/eval_final_srv.log" || true)"
"$PY" "$REPO/quant/scripts/qwen4_eval/stageB_v7/run_gate3b_v7.py" \
    --port "$PORT" --out "$OUT/gate3b_svd2.jsonl" --tag "uab_svd2" 2>&1 | tee -a "$SUMMARY"
stop_srv
log "=== ALL GATES DONE ==="
