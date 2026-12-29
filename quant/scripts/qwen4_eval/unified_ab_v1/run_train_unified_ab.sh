#!/usr/bin/env bash
# Train unified minimal-volume Stage A+B restoration sidecar (23.93 MiB) and run Gate 1 parity audit.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="${REPO:-$(cd "$SCRIPT_DIR/../../../.." && pwd)}"
CLI="${CLI:-$REPO/build/bin/young-cli}"
AM="${AM:-$REPO/build/quant/bench/anchor_metrics}"
MODEL_DIR="${MODEL_DIR:-/home/fodelf/ds4-main/gguf/qwen4}"
MODEL="${MODEL:-$MODEL_DIR/Qwen4-35B-A3B-1bit.gguf}"
STAGEA="${STAGEA:-$MODEL_DIR/Qwen4-35B-A3B-1bit-stageA}"
CORPUS="${CORPUS:-$MODEL_DIR/corpus}"
DATA="${DATA:-/home/fodelf/qwen4_data_exp/stageb_opd4096_v1/stageb_opd4096_train.jsonl}"
PTF1="${PTF1:-/home/fodelf/qwen4_data_exp/stageb_opd4096_v1/stageb_opd4096_train_fp_top64.ptf1}"
OUT="${OUT:-/home/fodelf/qwen4_data_exp/unified_ab_v1}"
PY="${PY:-python3}"
RUN_GRADCHECK="${RUN_GRADCHECK:-1}"

mkdir -p "$OUT/run"
SUMMARY="$OUT/summary_train_g1.log"
: > "$SUMMARY"
log() { echo "[$(date '+%F %T')] $*" | tee -a "$SUMMARY"; }

cat > "$OUT/unified_ab.cfg" <<EOF
data=$DATA
teacher=fp:$PTF1
out=$OUT/run
layers=0-39
rank=160
topk=64
maxlen=4096
batch=4
epochs=2
lr=1.5e-4
lr_min=1.5e-5
warmup=20
clip=1.0
rb_jsd=0.5
rb_gr=1
rb_gr_lr=2.0e-3
rb_gr_wd=5.0
rb_gr_lo=0.5
rb_gr_hi=1.6
rb_fp4=1
dec_boost=2.0
hesit_kl=1.5
margin=0.0
expand=0
nopack=1
EOF

if [ "$RUN_GRADCHECK" = "1" ]; then
    log "=== Phase 0: Finite-Difference gradcheck=2 (rb_jsd=0.5 + 40L rb_gr=1) ==="
    mkdir -p "$OUT/gradcheck_out"
    sed -e "s|^out=.*|out=$OUT/gradcheck_out|" -e 's|^epochs=.*|epochs=1|' "$OUT/unified_ab.cfg" > "$OUT/gradcheck.cfg"
    echo "gradcheck=2" >> "$OUT/gradcheck.cfg"
    "$CLI" --cuda --no-dspark -m "$MODEL" --zchain "$STAGEA" \
        --restore-b "$OUT/gradcheck.cfg" 2>&1 | tee "$OUT/gradcheck.log" | grep "梯度检查" | tee -a "$SUMMARY"
fi

log "=== Phase 1: Joint Minimal-Volume A+B Training (40L amp K=160 fp4x32 + 40L gr fp4x32 + 24L rb) ==="
"$CLI" --cuda --no-dspark -m "$MODEL" --zchain "$STAGEA" \
    --restore-b "$OUT/unified_ab.cfg" > "$OUT/train.log" 2>&1
grep -E "预热|轮 .* 末|决策位|落盘统一|★" "$OUT/train.log" | tee -a "$SUMMARY" || true

log "=== Phase 2: Assemble Clean Deployable Sidecars (deploy_e01 / deploy_e02, ~23.93 MiB) ==="
for ep in e01 e02; do
    src="$OUT/run/ckpt_${ep}"
    dst="$OUT/deploy_${ep}"
    rm -rf "$dst" && mkdir -p "$dst"
    cp "$src"/amp_L*.bin "$src"/gr_L*.bin "$src"/base.fnv "$dst"/
    cp "$src"/rb_L*.bin "$dst"/ 2>/dev/null || true
    log "deploy_${ep}: size=$(du -sh "$dst" | awk '{print $1}') fnv=$(cat "$dst/base.fnv")"
done

log "=== Phase 3: Gate 1 BF16 Parity & Variance Audit (cal=off) ==="
for ep in e01 e02; do
    zdir="$OUT/deploy_${ep}"
    log "--- GATE 1: deploy_${ep} ($zdir) ---"
    for spec in \
        "wt2:$CORPUS/judge_wt2_512.ids:$CORPUS/teacher_judge_wt2.bin" \
        "code:$CORPUS/judge_code_2048.ids:$CORPUS/teacher_judge_code.bin" \
        "zh:$CORPUS/judge_zh_2048.ids:$CORPUS/teacher_judge_zh.bin"; do
        IFS=: read -r jname ids ref <<< "$spec"
        td=$(mktemp -d /tmp/uab_g1_XXXXXX)
        "$CLI" --cuda -m "$MODEL" --zchain "$zdir" --posttrain-cal off --no-dspark \
            --score-ids "$ids" --score-out "$td/stu.bin" > "$td/score.log" 2>&1
        log "  [${ep} ${jname}]"
        "$AM" --ref-raw "$ref" --ids "$ids" --student "$td/stu.bin" 2>&1 | tee -a "$SUMMARY"
        rm -rf "$td"
    done
done
log "=== UNIFIED_AB_V1 TRAIN + GATE 1 DONE ==="
