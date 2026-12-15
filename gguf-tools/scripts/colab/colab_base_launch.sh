#!/usr/bin/env bash
# Launch or inspect Colab GPU 3-stage parallel base quantization -> FIFO GGUF split -> HF upload.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
COLAB_BIN="${COLAB_BIN:-$(command -v colab || echo "$HOME/.local/bin/colab")}"

SOURCE_REPO=""
TARGET_REPO=""
SPARK_HOST="spark"
SPARK_HF_DIR=""
SPARK_QDIR=""
SPARK_GGUF=""
SPARK_CONSTS_DIR=""
SHA256SUMS=""
SESSION="quant_pub"
GPU="T4"
HIGH_MEM=1
N_PARTS=40
QUANT_ARGS="--skel q4k --mtp-vq --vq-nc 4096 --vq-nc-layers 0:14=8192 --vq-shared-cb --vq-cb-fp8"
GATE0_ONLY=0
ACTION="run"

usage() {
    cat <<'EOF'
Usage: colab_base_launch.sh [OPTIONS]

Bundle minimal C/CUDA sources + Spark safetensors headers/consts, compile v41_quantize and
streaming v41_to_gguf_stream on a Colab GPU VM, and run Download || Quantize || Pack+Verify+Upload+Delete.

Required (for run):
  --source-repo REPO        Official HF repo (e.g. deepseek-ai/DeepSeek-V4.1-Flash-1214)
  --target-repo REPO        Destination HF GGUF repo
  --spark-hf-dir DIR        Exact HF directory path on Spark (recreated for Engram realpath KV)
  --spark-qdir DIR          Spark quantized safetensors directory (model-layer*.safetensors + model-common)
  --spark-gguf FILE         Spark output GGUF path (provides exact size + filename)
  --sha256sums FILE         Local SHA256SUMS path containing base GGUF + all N parts

Options:
  --spark-host HOST         SSH host for Spark (default: spark)
  --spark-consts-dir DIR    Spark dir with engram_consts.bin & tokenizer_consts.bin (default: <dirname(spark-qdir)>/consts)
  --session NAME            Colab session name (default: quant_pub)
  --gpu TYPE                GPU type: T4, L4, A100, H100 (default: T4)
  --no-high-mem             Do not pass --high-mem to colab new
  --n-parts N               Split parts count (default: 40)
  --quant-args STR          v41_quantize recipe flags
  --gate0-only              Run L00 bit-identity check only and exit
  --status                  Inspect /tmp/pipeline.log, /tmp/v41_to_gguf_stream.log, and disk on --session
  --stop                    Stop Colab --session cleanly
  -h, --help                Show this help and exit
EOF
}

while [ $# -gt 0 ]; do
    case "$1" in
        --source-repo) SOURCE_REPO="$2"; shift 2 ;;
        --target-repo) TARGET_REPO="$2"; shift 2 ;;
        --spark-host) SPARK_HOST="$2"; shift 2 ;;
        --spark-hf-dir) SPARK_HF_DIR="$2"; shift 2 ;;
        --spark-qdir) SPARK_QDIR="$2"; shift 2 ;;
        --spark-gguf) SPARK_GGUF="$2"; shift 2 ;;
        --spark-consts-dir) SPARK_CONSTS_DIR="$2"; shift 2 ;;
        --sha256sums) SHA256SUMS="$2"; shift 2 ;;
        --session) SESSION="$2"; shift 2 ;;
        --gpu) GPU="$2"; shift 2 ;;
        --no-high-mem) HIGH_MEM=0; shift ;;
        --n-parts) N_PARTS="$2"; shift 2 ;;
        --quant-args) QUANT_ARGS="$2"; shift 2 ;;
        --gate0-only) GATE0_ONLY=1; shift ;;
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
    "$COLAB_BIN" ssh -s "$SESSION" -- "pgrep -af 'colab_base_worker|v41_quantize|v41_to_gguf' || true; echo '---'; df -h / | tail -1; echo '---'; ls /tmp/qdone 2>/dev/null | wc -l; tail -n 25 /tmp/pipeline.log 2>/dev/null || echo 'no log yet'; echo '--- stream ---'; tail -n 10 /tmp/v41_to_gguf_stream.log 2>/dev/null || true"
    exit 0
fi

[ -n "$SOURCE_REPO" ] && [ -n "$TARGET_REPO" ] && [ -n "$SPARK_HF_DIR" ] && [ -n "$SPARK_QDIR" ] && [ -n "$SPARK_GGUF" ] && [ -n "$SHA256SUMS" ] || {
    echo "Error: missing required arguments" >&2; usage >&2; exit 2
}
[ -s "$SHA256SUMS" ] || { echo "Error: SHA256SUMS not found: $SHA256SUMS" >&2; exit 1; }
TOKEN_FILE="$HOME/.cache/huggingface/token"
[ -s "$TOKEN_FILE" ] || { echo "Error: HF token not found at $TOKEN_FILE" >&2; exit 1; }

[ -n "$SPARK_CONSTS_DIR" ] || SPARK_CONSTS_DIR="$(dirname "$SPARK_QDIR")/consts"
BASE_NAME="$(basename "$SPARK_GGUF")"

WORK_TMP="$(mktemp -d /tmp/colab_base_stage.XXXXXX)"
trap 'rm -rf "$WORK_TMP"' EXIT

echo "[1/5] Packaging minimal C/CUDA quantizer sources..."
COPYFILE_DISABLE=1 tar -czf "$WORK_TMP/colab_quant_src.tar.gz" -C "$REPO_ROOT" \
    --exclude='*.o' --exclude='*.so' --exclude='*.a' --exclude='*.dylib' --exclude='.DS_Store' --exclude='._*' \
    --exclude='gguf-tools/quantize/v41_quantize' --exclude='gguf-tools/quantize/v41_to_gguf' \
    --exclude='gguf-tools/quantize/v41_nc_alloc' --exclude='gguf-tools/quantize/dump_gguf_meta' \
    --exclude='gguf-tools/quantize/deepseek4-quantize*' --exclude='gguf-tools/quantize/vq_merge_v4' \
    --exclude='gguf-tools/quantize/go2b_parity' --exclude='gguf-tools/quantize/vq2q2k_probe' --exclude='gguf-tools/quantize/vq_em' \
    vq_fmt.h src/common gguf-tools/Makefile gguf-tools/quantize

echo "[2/5] Extracting Spark safetensors headers, consts, and reference hashes from $SPARK_HOST..."
SPARK_META_OUT=$(ssh "$SPARK_HOST" bash -s -- "$SPARK_HF_DIR" "$SPARK_QDIR" "$SPARK_GGUF" "$SPARK_CONSTS_DIR" <<'EOF'
set -euo pipefail
HF="$1"; QDIR="$2"; GGUF="$3"; CONSTS="$4"
TOT_BYTES=$(stat -c %s "$GGUF")
EXP_L00=$(sha256sum "$QDIR/model-layer00.safetensors" | awk '{print $1}')
EXP_L14=$( [ -f "$QDIR/model-layer14.safetensors" ] && sha256sum "$QDIR/model-layer14.safetensors" | awk '{print $1}' || echo "" )
EXP_COMMON=$(sha256sum "$QDIR/model-common.safetensors" | awk '{print $1}')
echo "META:$TOT_BYTES:$EXP_L00:$EXP_L14:$EXP_COMMON"

STAGE=$(mktemp -d /tmp/colab_meta_stage.XXXXXX)
QHDR=$(mktemp -d /tmp/colab_qhdr_stage.XXXXXX)
trap 'rm -rf "$STAGE" "$QHDR"' EXIT

mkdir -p "$STAGE/headers" "$STAGE/consts" "$STAGE/hf_meta/inference"
cp -f "$CONSTS/engram_consts.bin" "$CONSTS/tokenizer_consts.bin" "$STAGE/consts/"
cp -f "$HF/config.json" "$HF/tokenizer.json" "$HF/model.safetensors.index.json" "$STAGE/hf_meta/"
cp -f "$HF/inference/config.json" "$STAGE/hf_meta/inference/"

python3 - "$HF" "$STAGE" "$QDIR" "$QHDR" <<'PY'
import glob, json, os, struct, sys
hf, stage, qdir, qhdr = sys.argv[1:5]
sizes = {}
for p in sorted(glob.glob(os.path.join(hf, "*.safetensors"))):
    fn = os.path.basename(p)
    sizes[fn] = os.path.getsize(p)
    with open(p, "rb") as fi, open(os.path.join(stage, "headers", fn), "wb") as fo:
        hb = fi.read(8); hl = struct.unpack("<Q", hb)[0]
        fo.write(hb); fo.write(fi.read(hl))
with open(os.path.join(stage, "shard_sizes.json"), "w") as f:
    json.dump(sizes, f, indent=2)

for p in sorted(glob.glob(os.path.join(qdir, "model-layer*.safetensors")) + glob.glob(os.path.join(qdir, "model-common.safetensors"))):
    fn = os.path.basename(p)
    with open(p, "rb") as fi, open(os.path.join(qhdr, fn), "wb") as fo:
        hb = fi.read(8); hl = struct.unpack("<Q", hb)[0]
        fo.write(hb); fo.write(fi.read(hl))
PY

tar -czf /tmp/colab_quant_meta_pull.tar.gz -C "$STAGE" .
tar -czf /tmp/colab_qout_headers_pull.tar.gz -C "$QHDR" .
EOF
)

META_LINE=$(printf '%s\n' "$SPARK_META_OUT" | grep '^META:' | tail -n 1)
IFS=: read -r _ TOT_BYTES EXP_L00 EXP_L14 EXP_COMMON <<<"$META_LINE"
[ -n "$TOT_BYTES" ] && [ -n "$EXP_L00" ] && [ -n "$EXP_COMMON" ] || { echo "Error reading Spark metadata" >&2; exit 1; }
echo "  GGUF=$BASE_NAME ($TOT_BYTES B) L00=${EXP_L00:0:12}.. common=${EXP_COMMON:0:12}.."

scp "$SPARK_HOST:/tmp/colab_quant_meta_pull.tar.gz" "$WORK_TMP/colab_quant_meta.tar.gz"
scp "$SPARK_HOST:/tmp/colab_qout_headers_pull.tar.gz" "$WORK_TMP/colab_qout_headers.tar.gz"
ssh "$SPARK_HOST" 'rm -f /tmp/colab_quant_meta_pull.tar.gz /tmp/colab_qout_headers_pull.tar.gz'

echo "[3/5] Provisioning/checking Colab session '$SESSION' ($GPU)..."
if ! "$COLAB_BIN" sessions 2>/dev/null | grep -qF "[$SESSION]"; then
    ARGS=(new -s "$SESSION" --gpu "$GPU")
    [ "$HIGH_MEM" = 1 ] && ARGS+=(--high-mem)
    "$COLAB_BIN" "${ARGS[@]}"
fi

"$COLAB_BIN" upload -s "$SESSION" "$WORK_TMP/colab_quant_src.tar.gz" /tmp/colab_quant_src.tar.gz
"$COLAB_BIN" upload -s "$SESSION" "$WORK_TMP/colab_quant_meta.tar.gz" /tmp/colab_quant_meta.tar.gz
"$COLAB_BIN" upload -s "$SESSION" "$WORK_TMP/colab_qout_headers.tar.gz" /tmp/colab_qout_headers.tar.gz
"$COLAB_BIN" upload -s "$SESSION" "$SHA256SUMS" /tmp/SHA256SUMS
"$COLAB_BIN" upload -s "$SESSION" "$SCRIPT_DIR/colab_base_worker.py" /tmp/colab_base_worker.py
"$COLAB_BIN" upload -s "$SESSION" "$TOKEN_FILE" /tmp/hf_token_upload

echo "[4/5] Building v41_quantize + Colab-only v41_to_gguf_stream..."
"$COLAB_BIN" ssh -s "$SESSION" -- bash -s "$SPARK_HF_DIR" <<'EOF'
set -euo pipefail
HF_DIR="$1"
FREE_KB=$(df -k / | awk 'NR==2{print $4}')
[ "$FREE_KB" -ge 157286400 ] || { echo "Error: need >= 150 GiB free on /, got $((FREE_KB/1048576)) GiB" >&2; exit 1; }

mkdir -p "$HOME/.cache/huggingface"
mv /tmp/hf_token_upload "$HOME/.cache/huggingface/token"
chmod 600 "$HOME/.cache/huggingface/token"

rm -rf /tmp/ds4-src /tmp/ds4-src-stream /tmp/meta_tmp /tmp/hf_headers /tmp/consts /tmp/qout
mkdir -p /tmp/ds4-src /tmp/meta_tmp /tmp/hf_headers /tmp/consts /tmp/qout "$HF_DIR/inference"

tar -xzf /tmp/colab_quant_src.tar.gz -C /tmp/ds4-src
tar -xzf /tmp/colab_quant_meta.tar.gz -C /tmp/meta_tmp
mv /tmp/meta_tmp/consts/* /tmp/consts/
cp /tmp/meta_tmp/hf_meta/config.json /tmp/meta_tmp/hf_meta/tokenizer.json /tmp/meta_tmp/hf_meta/model.safetensors.index.json "$HF_DIR/"
cp /tmp/meta_tmp/hf_meta/inference/config.json "$HF_DIR/inference/"
cp /tmp/meta_tmp/headers/* /tmp/hf_headers/
cp /tmp/meta_tmp/headers/* "$HF_DIR/"
mv /tmp/meta_tmp/shard_sizes.json /tmp/shard_sizes.json
rm -rf /tmp/meta_tmp /tmp/colab_quant_src.tar.gz /tmp/colab_quant_meta.tar.gz

for f in config.json inference tokenizer.json; do
    ln -sfn "$HF_DIR/$f" "/tmp/qout/$f"
done

make -C /tmp/ds4-src/gguf-tools clean
make -C /tmp/ds4-src/gguf-tools -j"$(nproc)" v41_quantize v41_to_gguf

cp -a /tmp/ds4-src /tmp/ds4-src-stream
python3 - <<'PY'
p1 = "/tmp/ds4-src-stream/src/common/ds4_st41.h"
s1 = open(p1, "r").read()
if "#include <time.h>" not in s1:
    s1 = s1.replace("#include <unistd.h>", "#include <unistd.h>\n#include <time.h>", 1)
t1 = "    if (!sh->map) {\n        int fd = open(sh->path, O_RDONLY);"
r1 = """    if (!sh->map) {
        if (!strncmp(sh->path, "/tmp/qstream/model-layer", 24) || !strncmp(sh->path, "/tmp/qstream/model-common", 25)) {
            char rdy[4300];
            snprintf(rdy, sizeof rdy, "/tmp/qready/%s", sh->file);
            struct timespec ts = {0, 200000000L};
            while (access(rdy, F_OK) != 0) nanosleep(&ts, NULL);
        }
        int fd = open(sh->path, O_RDONLY);"""
assert t1 in s1
open(p1, "w").write(s1.replace(t1, r1, 1))

p2 = "/tmp/ds4-src-stream/gguf-tools/quantize/v41_to_gguf_vq3.inc.c"
s2 = open(p2, "r").read()
t2 = "static void plan_vqblob_v3(const char *pre, int L, int nexp, const char *gname) {\n    const vq3_cb cbi = vq3_probe(pre, nexp);"
r2 = """static vq3_cb vq3_probe_header_only(const char *pre) {
    vq3_cb r; memset(&r, 0, sizeof r);
    char n[192]; snprintf(n, sizeof n, "%s.ffn.experts.0.vq.cb", pre);
    const v41_st_ent *cb0 = need_in(n, 0);
    r.nc = (int)cb0->shape[0]; r.dim = (int)cb0->shape[1];
    r.shared = 1; r.fp8 = 1; r.cb_bytes = (uint64_t)r.nc * r.dim;
    return r;
}

static void plan_vqblob_v3(const char *pre, int L, int nexp, const char *gname) {
    const vq3_cb cbi = vq3_probe_header_only(pre);"""
assert t2 in s2
open(p2, "w").write(s2.replace(t2, r2, 1))

p3 = "/tmp/ds4-src-stream/gguf-tools/quantize/v41_to_gguf.c"
s3 = open(p3, "r").read()
if "#include <unistd.h>" not in s3:
    s3 = s3.replace("#include <math.h>", "#include <math.h>\n#include <unistd.h>", 1)
t3 = '        if (j->kind == J_VQBLOB || j->kind == J_VQBLOB3) { fprintf(stderr, "[L%02d] 专家 blob %.3f GB, 累计 %.2f GB\\n", j->layer, (double)n / 1e9, (double)g_out_bytes / 1e9); fflush(stderr); }'
r3 = t3 + """
        if (j->kind == J_VQBLOB3 && j->layer > 0 && !strncmp(j->src, "layers.", 7)) {
            char prev_fn[64];
            snprintf(prev_fn, sizeof prev_fn, "model-layer%02d.safetensors", j->layer - 1);
            for (int k = 0; k < S.nsh; k++) {
                if (!strcmp(S.sh[k].file, prev_fn)) {
                    if (S.sh[k].map) v41_st_release_shard(&S.sh[k]);
                    unlink(S.sh[k].path);
                    fprintf(stderr, "[stream] unlinked %s\\n", prev_fn);
                    fflush(stderr);
                    break;
                }
            }
        }"""
assert t3 in s3
open(p3, "w").write(s3.replace(t3, r3, 1))
PY
make -C /tmp/ds4-src-stream/gguf-tools v41_to_gguf
EOF

echo "[5/5] Launching colab_base_worker.py on '$SESSION'..."
"$COLAB_BIN" ssh -s "$SESSION" -- bash -s "$SOURCE_REPO" "$TARGET_REPO" "$BASE_NAME" "$SPARK_HF_DIR" "$N_PARTS" "$TOT_BYTES" "$QUANT_ARGS" "$EXP_L00" "$EXP_L14" "$EXP_COMMON" "$GATE0_ONLY" <<'EOF'
set -euo pipefail
G0_FLAG=""
[ "${11}" = "1" ] && G0_FLAG="--gate0-only"
setsid nohup python3 -u /tmp/colab_base_worker.py \
    --source-repo "$1" \
    --target-repo "$2" \
    --base-name "$3" \
    --hf-dir "$4" \
    --n-parts "$5" \
    --total-bytes "$6" \
    --quant-args "$7" \
    --exp-l00 "$8" \
    --exp-l14 "$9" \
    --exp-common "${10}" \
    $G0_FLAG \
    > /tmp/pipeline.log 2>&1 < /dev/null &
sleep 3
pgrep -af colab_base_worker.py
tail -n 20 /tmp/pipeline.log
EOF
