#!/usr/bin/env bash
# Launch or inspect Colab GPU streaming IQ4_NL DSE4v2 Engram quantization + HF upload.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
COLAB_BIN="${COLAB_BIN:-$(command -v colab || echo "$HOME/.local/bin/colab")}"

SOURCE_REPO=""
TARGET_REPO=""
SESSION="engram_pub"
GPU="T4"
HIGH_MEM=1
MODE="all"
N_PARTS=20
SHARDS="0:1:model-00047-of-00048.safetensors,1:14:model-00048-of-00048.safetensors"
ACTION="run"

usage() {
    cat <<'EOF'
Usage: colab_engram_launch.sh [OPTIONS]

Provision/reuse a Colab GPU session, upload Engram CUDA+C parity helpers, and launch
streaming official HF FP8 -> IQ4_NL DSE4v2 pack -> HF split upload + SHA256SUMS.engram4.

Required (for run):
  --source-repo REPO      Official HF repo (e.g. deepseek-ai/DeepSeek-V4.1-Flash-1214)
  --target-repo REPO      Destination HF GGUF repo

Options:
  --session NAME          Colab session name (default: engram_pub)
  --gpu TYPE              GPU type: T4, L4, A100, H100 (default: T4)
  --no-high-mem           Do not pass --high-mem to colab new
  --mode MODE             all | gate0 | part1 (default: all)
  --n-parts N             Parts per Engram shard (default: 20)
  --shards SPEC           <ei>:<layer>:<filename>,... override
  --status                Check /tmp/engram_pipeline.log and disk on --session
  --stop                  Stop Colab --session cleanly
  -h, --help              Show this help and exit
EOF
}

while [ $# -gt 0 ]; do
    case "$1" in
        --source-repo) SOURCE_REPO="$2"; shift 2 ;;
        --target-repo) TARGET_REPO="$2"; shift 2 ;;
        --session) SESSION="$2"; shift 2 ;;
        --gpu) GPU="$2"; shift 2 ;;
        --no-high-mem) HIGH_MEM=0; shift ;;
        --mode) MODE="$2"; shift 2 ;;
        --n-parts) N_PARTS="$2"; shift 2 ;;
        --shards) SHARDS="$2"; shift 2 ;;
        --status) ACTION="status"; shift ;;
        --stop) ACTION="stop"; shift ;;
        -h|--help) usage; exit 0 ;;
        *) echo "Unknown option: $1" >&2; usage >&2; exit 2 ;;
    esac
done

[ -x "$COLAB_BIN" ] || { echo "Error: colab CLI not found at $COLAB_BIN" >&2; exit 1; }

if [ "$ACTION" = "stop" ]; then
    "$COLAB_BIN" stop -s "$SESSION"
    exit 0
fi

if [ "$ACTION" = "status" ]; then
    "$COLAB_BIN" ssh -s "$SESSION" -- "pgrep -af colab_engram_worker.py || true; echo '---'; df -h / | tail -1; echo '---'; tail -n 30 /tmp/engram_pipeline.log 2>/dev/null || echo 'no log yet'"
    exit 0
fi

[ -n "$SOURCE_REPO" ] && [ -n "$TARGET_REPO" ] || { echo "Error: --source-repo and --target-repo are required" >&2; usage >&2; exit 2; }
TOKEN_FILE="$HOME/.cache/huggingface/token"
[ -s "$TOKEN_FILE" ] || { echo "Error: HF token not found at $TOKEN_FILE (run huggingface-cli login first)" >&2; exit 1; }

if ! "$COLAB_BIN" sessions 2>/dev/null | grep -qF "[$SESSION]"; then
    ARGS=(new -s "$SESSION" --gpu "$GPU")
    [ "$HIGH_MEM" = 1 ] && ARGS+=(--high-mem)
    "$COLAB_BIN" "${ARGS[@]}"
fi

"$COLAB_BIN" upload -s "$SESSION" "$SCRIPT_DIR/engram_q2_cuda.cu" /tmp/engram_q2_cuda.cu
"$COLAB_BIN" upload -s "$SESSION" "$SCRIPT_DIR/ref_check.c" /tmp/ref_check.c
"$COLAB_BIN" upload -s "$SESSION" "$SCRIPT_DIR/colab_engram_worker.py" /tmp/colab_engram_worker.py
"$COLAB_BIN" upload -s "$SESSION" "$TOKEN_FILE" /tmp/hf_token_upload

TMP_INC="/tmp/engram_inc_$$.tar.gz"
trap 'rm -f "$TMP_INC"' EXIT
COPYFILE_DISABLE=1 tar -czf "$TMP_INC" -C "$REPO_ROOT/src/common" ds4_engram4.h ds4_fp8.h ds4_float.h
"$COLAB_BIN" upload -s "$SESSION" "$TMP_INC" /tmp/engram_inc.tar.gz

"$COLAB_BIN" ssh -s "$SESSION" -- bash -s "$SOURCE_REPO" "$TARGET_REPO" "$N_PARTS" "$MODE" "$SHARDS" <<'EOF'
set -euo pipefail
SRC_REPO="$1"
DST_REPO="$2"
N_PARTS="$3"
MODE="$4"
SHARDS="$5"

mkdir -p "$HOME/.cache/huggingface" /tmp/inc
mv /tmp/hf_token_upload "$HOME/.cache/huggingface/token"
chmod 600 "$HOME/.cache/huggingface/token"
tar -xzf /tmp/engram_inc.tar.gz -C /tmp/inc
rm -f /tmp/engram_inc.tar.gz

setsid nohup python3 -u /tmp/colab_engram_worker.py \
    --source-repo "$SRC_REPO" \
    --target-repo "$DST_REPO" \
    --n-parts "$N_PARTS" \
    --mode "$MODE" \
    --shards "$SHARDS" \
    > /tmp/engram_pipeline.log 2>&1 < /dev/null &
sleep 3
pgrep -af colab_engram_worker.py
tail -n 20 /tmp/engram_pipeline.log
EOF
