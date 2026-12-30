#!/usr/bin/env bash
# Evaluate Qwen4-35B-A3B-1bit (bare / unified_ab_v1 cal=off / cal=on) against BF16 fp-ref
# (both using the identical IQ4_NL PLE table, matching Unsloth's KLD protocol) across 8 canonical
# open-source Hugging Face datasets (4,096 tokens each = 32,768 tokens total) + 16K WikiText-2.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="${REPO:-$(cd "$SCRIPT_DIR/../../../.." && pwd)}"
BIN="${BIN:-$REPO/build/bin/young-cli}"
MODEL_DIR="${MODEL_DIR:-/home/fodelf/ds4-main/gguf/qwen4}"
FP="${FP:-$MODEL_DIR/Qwen4-35B-A3B-fp-ref.gguf}"
Q1="${Q1:-$MODEL_DIR/Qwen4-35B-A3B-1bit.gguf}"
ZDIR="${ZDIR:-/home/fodelf/qwen4_data_exp/unified_ab_v1/deploy_e02}"
CDIR="${CDIR:-/home/fodelf/qwen4_data_exp/unified_ab_v1/cal4_v2_e02_svd2}"
DIR="${DIR:-/home/fodelf/qwen4_data_exp/os_kld_bench}"
PY="${PY:-/home/fodelf/qwen4env/bin/python3}"
LOG="$DIR/summary.log"
RES_JSONL="$DIR/results.jsonl"

mkdir -p "$DIR"
: > "$LOG"
: > "$RES_JSONL"
log() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }

BENCHES=(wikitext2_en code_github_py code_humanevalpack wiki_zh zh_clue_c3 zh_ceval math500_test chat_ultrachat)

run_one() {
    local b="$1" ids="$2"
    local td
    td=$(mktemp -d /tmp/os_kld_tmp_XXXXXX)
    log "--- [$b] Scoring FP-ref (BF16 + IQ4_NL PLE) ---"
    "$BIN" --cuda --no-dspark --v41-chunk 512 --engram-dir "$MODEL_DIR" -m "$FP" \
        --zchain off --posttrain-cal off --score-ids "$ids" --score-out "$td/ref.bin" > "$td/fp.log" 2>&1
    grep "PPL(" "$td/fp.log" | tee -a "$LOG" || true

    for arm in bare_1bit unified_ab_caloff unified_ab_calon; do
        if [ "$arm" = "bare_1bit" ]; then
            args=(--zchain off --posttrain-cal off)
        elif [ "$arm" = "unified_ab_caloff" ]; then
            args=(--zchain "$ZDIR" --posttrain-cal off)
        else
            args=(--zchain "$ZDIR" --posttrain-cal "$CDIR")
        fi
        "$BIN" --cuda --no-dspark --v41-chunk 512 --engram-dir "$MODEL_DIR" -m "$Q1" "${args[@]}" \
            --score-ids "$ids" --score-out "$td/stu.bin" > "$td/${arm}.log" 2>&1
        m=$("$PY" "$SCRIPT_DIR/eval_metrics.py" "$td/ref.bin" "$td/stu.bin")
        echo "{\"bench\":\"$b\",\"arm\":\"$arm\",\"metrics\":$m}" >> "$RES_JSONL"
        log "  [$b | $arm] $m"
        rm -f "$td/stu.bin"
    done
    rm -rf "$td"
}

for b in "${BENCHES[@]}"; do
    run_one "$b" "$DIR/${b}.ids"
done

if [ -f "$DIR/wikitext2_16k.ids" ]; then
    run_one "wikitext2_16k" "$DIR/wikitext2_16k.ids" || log "  [wikitext2_16k] skipped"
fi

log "=== ALL OPEN-SOURCE KLD & SAME-TOP EVALUATIONS COMPLETE ==="
