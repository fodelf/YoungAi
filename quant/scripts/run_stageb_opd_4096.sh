#!/usr/bin/env bash
# End-to-end Spark runner for Stage B v8 (OPD-4096):
#   1. Blind On-Policy rollouts from shipped ①+② restore-engine on leak-free OpenFrontier-10K prompts.
#   2. Score every position with BF16 FP teacher (Qwen4-35B-A3B-fp-ref.gguf --make-ptf1, chunked up to 4096).
#   3. Merge with 769 pure-FP stageB_v7 anchors + zero-leak audit.
#   4. Train --restore-b (maxlen=4096, K=160->224, rb_anchor=20, cosine LR, hesit_kl=0, dec_boost=1, frozen backbone).
#   5. Assemble 84-file restore-engine candidates (e01/e02) and run Gate 1 (vs shipped), Gate 3, Gate 3B, Gate 4.
# Always stops young-main before GPU work and restores :8000 Studio via EXIT trap.
set -euo pipefail

REPO="/home/fodelf/ds4-qianwen-data"
EXP="/home/fodelf/qwen4_data_exp"
RUN_NAME="${1:-stageb_opd4096_v1}"
ROLL_BUDGET_S="${2:-1800}"
OUT="$EXP/$RUN_NAME"

BIN_CLI="$REPO/build/bin/young-cli"
BIN_SRV="$REPO/build/bin/young-server"
AMP_BIN="$REPO/build/quant/amp/v41_amp_run"
AM="$REPO/build/quant/bench/anchor_metrics"
PY="/home/fodelf/qwen4env/bin/python3"

MODEL="/home/fodelf/ds4-main/gguf/qwen4/Qwen4-35B-A3B-1bit.gguf"
FP_GGUF="/home/fodelf/ds4-main/gguf/qwen4/Qwen4-35B-A3B-fp-ref.gguf"
ENGRAM="/home/fodelf/ds4-main/gguf/qwen4/Qwen4-35B-A3B-ple-iq4nl128.engram4"
STAGEA="/home/fodelf/ds4-main/gguf/qwen4/Qwen4-35B-A3B-1bit-stageA"
SHIPPED_Z="/home/fodelf/ds4-main/gguf/qwen4/Qwen4-35B-A3B-1bit-restore-engine"
RB_INIT="/home/fodelf/qwen4_eval/stageB_v6/run_v6/ckpt_e02"
CAL="/home/fodelf/ds4-main/gguf/qwen4/Qwen4-35B-A3B-1bit-posttrain-cal"
CORPUS="/home/fodelf/ds4-main/gguf/qwen4/corpus"
V4="/home/fodelf/qwen4_eval/stageB_v4"
V7="/home/fodelf/qwen4_eval/stageB_v7"

mkdir -p "$OUT"
SUMMARY="$OUT/summary.log"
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
    free -h | tee -a "$SUMMARY"
}
trap restore_young_main EXIT

for pid in $(pgrep -f "/home/fodelf/young-main/build/bin/young" 2>/dev/null || true); do kill -TERM "$pid" 2>/dev/null || true; done
pkill -TERM -f "[y]oung-server.*18197" 2>/dev/null || true
for _ in $(seq 1 40); do
    pgrep -f "[y]oung-server|[d]s4-server|/home/fodelf/young-main/build/bin/young " >/dev/null 2>&1 || break
    sleep 1
done
sleep 1

AVAIL_MB=$(awk '/MemAvailable:/ {print int($2/1024)}' /proc/meminfo)
log "MemAvailable: ${AVAIL_MB} MB"
[ "$AVAIL_MB" -ge 90000 ] || { log "ERROR: MemAvailable ${AVAIL_MB} MB < 90000 MB"; exit 1; }

FORBID_LIST=()
for f in \
    /home/fodelf/qwen4_eval/data/*.jsonl \
    /home/fodelf/ds4-main/gguf/qwen4/posttrain_cal/data/over_refusal_cal_eval.jsonl \
    "$V4"/eval_prompts*.jsonl \
    "$V4"/*hesit_eval*.jsonl \
    "$V7"/*probe*.jsonl \
    "$V7"/*gate*.jsonl; do
    [ -f "$f" ] && FORBID_LIST+=("$f")
done

ROLL_JSONL="$OUT/opd_rollouts.jsonl"
ROLL_DIAG="$OUT/opd_rollouts_diag.jsonl"

log "=== Phase 1: Blind 1-bit student (①+②) On-Policy Rollouts (budget=${ROLL_BUDGET_S}s) ==="
SRV_LOG="$OUT/roll_srv.log"
: > "$SRV_LOG"
"$BIN_SRV" --cuda -m "$MODEL" --zchain "$SHIPPED_Z" --posttrain-cal off \
    --host 127.0.0.1 --port 18197 > "$SRV_LOG" 2>&1 < /dev/null &
SRV_PID=$!
for _ in $(seq 1 180); do
    [ "$(curl -s -o /dev/null -w '%{http_code}' --max-time 2 http://127.0.0.1:18197/v1/models || true)" = "200" ] && break
    kill -0 "$SRV_PID" 2>/dev/null || { tail -n 40 "$SRV_LOG" | tee -a "$SUMMARY"; exit 1; }
    sleep 1
done
curl -fsS -m 60 http://127.0.0.1:18197/v1/completions \
    -H "Content-Type: application/json" \
    -d '{"prompt":"<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think></think>","raw":true,"temperature":0.0,"max_tokens":1,"stream":false}' >/dev/null
grep -E "K 160|投机塔 ON" "$SRV_LOG" | tee -a "$SUMMARY" || true

PYTHONPATH="$REPO/quant/scripts" "$PY" "$REPO/quant/scripts/gen_stageb_opd_rollouts.py" \
    --raw-jsonl "$EXP/of10k_default_raw.jsonl" \
    --forbid "${FORBID_LIST[@]}" \
    --out "$ROLL_JSONL" \
    --diag-out "$ROLL_DIAG" \
    --url http://127.0.0.1:18197/v1/completions \
    --target-math 80 --target-stem 65 --target-code 65 --target-general 30 \
    --max-tokens 3200 --maxlen 3960 --budget-s "$ROLL_BUDGET_S" 2>&1 | tee -a "$SUMMARY"
stop_srv
sleep 2

log "=== Phase 2: Dump .seqs + Score OPD-4096 rollouts with BF16 FP teacher (--make-ptf1) ==="
ROLL_PTRAIN="$OUT/opd_rollouts_ptrain.jsonl"
"$PY" -c '
import json, sys
with open(sys.argv[1], encoding="utf-8") as fi, open(sys.argv[2], "w", encoding="utf-8") as fo:
    for ln in fi:
        if not ln.strip(): continue
        r = json.loads(ln)
        fo.write(json.dumps({"prefix": r["prefix"], "text": r["text"]}, ensure_ascii=False) + "\n")
' "$ROLL_JSONL" "$ROLL_PTRAIN"

cat > "$OUT/dump_opd.cfg" << CFG
data=$ROLL_PTRAIN
out=$OUT/dump_tmp
dumpids=$OUT/opd_rollouts.seqs
layers=0-39
rank=160
maxlen=4096
expand=0
nopack=1
CFG
rm -rf "$OUT/dump_tmp" "$OUT/opd_rollouts.seqs"
"$BIN_CLI" --cuda -m "$MODEL" --zchain off --posttrain-cal off --no-dspark \
    --ptrain "$OUT/dump_opd.cfg" > "$OUT/dump_opd.log" 2>&1
grep -E "\[ptrain\]" "$OUT/dump_opd.log" | tee -a "$SUMMARY" || true
rm -rf "$OUT/dump_tmp"

T_FP0=$(date +%s)
"$AMP_BIN" "$FP_GGUF" "$ENGRAM" /dev/null 0 "$OUT/fp_tmp" \
    --engram-dir "$ENGRAM" \
    --make-ptf1 "$OUT/opd_rollouts.seqs" "$OUT/opd_rollouts_fp_top64.ptf1" 64 2>&1 | tee "$OUT/make_ptf1.log" | tail -n 25 | tee -a "$SUMMARY"
rm -rf "$OUT/fp_tmp"
log "FP --make-ptf1 finished in $(($(date +%s) - T_FP0))s"

PYTHONPATH="$REPO/quant/scripts" "$PY" "$REPO/quant/scripts/merge_stageb_ptf1.py" \
    --opd-jsonl "$ROLL_JSONL" \
    --opd-ptf1 "$OUT/opd_rollouts_fp_top64.ptf1" \
    --anchor-jsonl "$V7/stageB_v7_train_clean.jsonl" \
    --anchor-ptf1 "$V7/stageB_v7_train_fp_top64.ptf1" \
    --opd-repeat 1 \
    --forbid "${FORBID_LIST[@]}" \
    --out-jsonl "$OUT/stageb_opd4096_train.jsonl" \
    --out-ptf1 "$OUT/stageb_opd4096_train_fp_top64.ptf1" 2>&1 | tee -a "$SUMMARY"

log "=== Phase 3: --restore-b OPD-4096 Training (K 160->224, rb_anchor=20, hesit_kl=0, dec_boost=1) ==="
cat > "$OUT/restore_b.cfg" << CFG
data=$OUT/stageb_opd4096_train.jsonl
teacher=fp:$OUT/stageb_opd4096_train_fp_top64.ptf1
out=$OUT/run_rb
rb_init=$RB_INIT
rb_anchor=20
layers=0-39
rank=224
lr=2.5e-5
lr_min=3.0e-6
warmup=30
epochs=2
batch=4
topk=64
maxlen=4096
dec_boost=1.0
hesit_kl=0.0
margin=0.0
expand=0
nopack=1
CFG
rm -rf "$OUT/run_rb"
T_RB0=$(date +%s)
"$BIN_CLI" --cuda -m "$MODEL" --zchain "$STAGEA" --posttrain-cal off --no-dspark \
    --restore-b "$OUT/restore_b.cfg" > "$OUT/train_rb.log" 2>&1
log "--restore-b finished in $(($(date +%s) - T_RB0))s"
grep -E "起点|锚|预热|第 0 步|轮 [0-9]+ 末|决策位|已落|抗犹豫" "$OUT/train_rb.log" | tee -a "$SUMMARY" || true

log "=== Phase 4: Assemble 84-file restore-engine (e01/e02) & Run Gate 1 vs Shipped ==="
run_gate1() {
    local tag="$1" zdir="$2"
    log "--- Gate 1 [$tag] (cal=off) ---"
    for spec in \
        "wt2:$CORPUS/judge_wt2_512.ids:$CORPUS/teacher_judge_wt2.bin" \
        "code:$CORPUS/judge_code_2048.ids:$CORPUS/teacher_judge_code.bin" \
        "zh:$CORPUS/judge_zh_2048.ids:$CORPUS/teacher_judge_zh.bin"; do
        IFS=: read -r jname ids ref <<< "$spec"
        td=$(mktemp -d /tmp/opd_g1_XXXXXX)
        "$BIN_CLI" --cuda -m "$MODEL" --zchain "$zdir" --posttrain-cal off --no-dspark \
            --score-ids "$ids" --score-out "$td/stu.bin" > "$td/score.log" 2>&1
        echo "  [$tag $jname]" | tee -a "$SUMMARY"
        "$AM" --ref-raw "$ref" --ids "$ids" --student "$td/stu.bin" 2>&1 | grep -E "平均 NLL\(学生\)|分布还原率|Mean KLD|Same top" | tee -a "$SUMMARY"
        rm -rf "$td"
    done
}

run_gate1 "shipped_v6_K160" "$SHIPPED_Z"

for ep in e01 e02; do
    [ -d "$OUT/run_rb/ckpt_${ep}" ] || continue
    dst="$OUT/restore_${ep}"
    rm -rf "$dst" && mkdir -p "$dst"
    cp "$STAGEA"/gr_L*.bin "$STAGEA"/rb_L*.bin "$dst/"
    cp "$OUT/run_rb/ckpt_${ep}"/amp_L*.bin "$OUT/run_rb/ckpt_${ep}/base.fnv" "$dst/"
    log "Assembled $dst ($(ls "$dst" | wc -l) files)"
    run_gate1 "${RUN_NAME}_${ep}" "$dst"
done

BEST_Z="$OUT/restore_e02"
[ -d "$BEST_Z" ] || BEST_Z="$OUT/restore_e01"

log "=== Phase 5: Live Server Gates (Gate 3 / 3B / 4) on ① + ②_new($BEST_Z) + ④_cal ==="
SRV_LOG="$OUT/eval_srv.log"
: > "$SRV_LOG"
"$BIN_SRV" --cuda -m "$MODEL" --zchain "$BEST_Z" --posttrain-cal "$CAL" \
    --host 127.0.0.1 --port 18197 > "$SRV_LOG" 2>&1 < /dev/null &
SRV_PID=$!
for _ in $(seq 1 180); do
    [ "$(curl -s -o /dev/null -w '%{http_code}' --max-time 2 http://127.0.0.1:18197/v1/models || true)" = "200" ] && break
    kill -0 "$SRV_PID" 2>/dev/null || { tail -n 40 "$SRV_LOG" | tee -a "$SUMMARY"; exit 1; }
    sleep 1
done
curl -fsS -m 60 http://127.0.0.1:18197/v1/completions \
    -H "Content-Type: application/json" \
    -d '{"prompt":"<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think></think>","raw":true,"temperature":0.0,"max_tokens":1,"stream":false}' >/dev/null
grep -E "放大器|posttrain-cal|投机塔" "$SRV_LOG" | tee -a "$SUMMARY" || true

"$PY" "$V4/run_gate3_v4.py" --port 18197 --out "$OUT/gate3.jsonl" --tag "$RUN_NAME" 2>&1 | tee "$OUT/gate3.log" | tail -n 15 | tee -a "$SUMMARY"
echo "Dead-loop guard triggers: $(grep -c '已成死环' "$SRV_LOG" || true)" | tee -a "$SUMMARY"
"$PY" "$V7/run_gate3b_v7.py" --port 18197 --out "$OUT/gate3b.jsonl" --tag "$RUN_NAME" 2>&1 | tee "$OUT/gate3b.log" | tail -n 20 | tee -a "$SUMMARY"
"$PY" "$V7/run_gate4_v7.py" --port 18197 --out "$OUT/gate4.json" 2>&1 | tee "$OUT/gate4.log" | grep -E "SUMMARY" | tee -a "$SUMMARY"
stop_srv
log "=== ALL STAGE B OPD-4096 PHASES DONE ==="
