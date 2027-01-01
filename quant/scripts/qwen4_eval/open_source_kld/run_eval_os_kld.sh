#!/usr/bin/env bash
# Evaluate Qwen4-35B-A3B-1bit Gate-1 v2-base (bare & Q4RS v3.1 single-file sidecar) against BF16 fp-ref
# (both using the identical IQ4_NL PLE table, matching Unsloth's KLD protocol) across 8 canonical
# open-source Hugging Face datasets (4,096 tokens each = 32,768 tokens total).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="${REPO:-$(cd "$SCRIPT_DIR/../../../.." && pwd)}"
BIN="${BIN:-$REPO/build/bin/young-cli}"
MODEL_DIR="${MODEL_DIR:-/home/fodelf/ds4-main/gguf/qwen4}"
FP="${FP:-$MODEL_DIR/Qwen4-35B-A3B-fp-ref.gguf}"
Q1="${Q1:-/home/fodelf/qwen4_data_exp/gate1_base/qwen4_1bit_lloyd_ls_optnc.gguf}"
Q4RS="${Q4RS:-/home/fodelf/qwen4_data_exp/q4rs_v3/run_v31/ckpt_e01.q4rs.bin}"
SCALE="${SCALE:-1.0}"
DIR="${DIR:-/home/fodelf/qwen4_data_exp/os_kld_bench}"
PY="${PY:-/home/fodelf/qwen4env/bin/python3}"
LOG="$DIR/summary_q4rs_v31.log"
RES_JSONL="$DIR/results_q4rs_v31.jsonl"

mkdir -p "$DIR/ref_cache"
: > "$LOG"
: > "$RES_JSONL"
log() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }

BENCHES=(wikitext2_en code_github_py code_humanevalpack wiki_zh zh_clue_c3 zh_ceval math500_test chat_ultrachat)

run_one() {
    local b="$1" ids="$2"
    local td ref_bin="$DIR/ref_cache/${b}.bin"
    td=$(mktemp -d /tmp/os_kld_tmp_XXXXXX)
    if [ ! -f "$ref_bin" ]; then
        log "--- [$b] Scoring FP-ref (BF16 + IQ4_NL PLE) ---"
        "$BIN" --cuda --no-dspark --v41-chunk 512 --engram-dir "$MODEL_DIR" -m "$FP" \
            --zchain off --posttrain-cal off --score-ids "$ids" --score-out "$ref_bin" > "$td/fp.log" 2>&1
        grep "PPL(" "$td/fp.log" | tee -a "$LOG" || true
    fi

    for arm in bare_gate1 q4rs_v31; do
        if [ "$arm" = "bare_gate1" ]; then
            args=(--zchain off --posttrain-cal off)
        else
            args=(--zchain "$Q4RS" --zchain-scale "$SCALE" --posttrain-cal off)
        fi
        "$BIN" --cuda --no-dspark --v41-chunk 512 --engram-dir "$MODEL_DIR" -m "$Q1" "${args[@]}" \
            --score-ids "$ids" --score-out "$td/stu.bin" > "$td/${arm}.log" 2>&1
        m=$("$PY" "$SCRIPT_DIR/eval_metrics.py" "$ref_bin" "$td/stu.bin")
        echo "{\"bench\":\"$b\",\"arm\":\"$arm\",\"metrics\":$m}" >> "$RES_JSONL"
        log "  [$b | $arm] $m"
        rm -f "$td/stu.bin"
    done
    rm -rf "$td"
}

for b in "${BENCHES[@]}"; do
    run_one "$b" "$DIR/${b}.ids"
done

log "=== ALL OPEN-SOURCE KLD & SAME-TOP EVALUATIONS COMPLETE ==="
