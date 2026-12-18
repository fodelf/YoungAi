#!/usr/bin/env bash
# install.sh — one-click installer and launcher for DeepSeek-V4.1-Flash-1214-1bit-VQ-Uncensored-GGUF
# (NVIDIA DGX Spark CUDA 13 & 128 GB Apple Silicon macOS Metal).
set -uo pipefail

REPO="wenzhouwu/DeepSeek-V4.1-Flash-1214-1bit-VQ-Uncensored-GGUF"
MS_REPO="wuwuwenzhou/DeepSeek-V4.1-Flash-1214-1bit-VQ-GGUF"
USE_MS=0
BASE_REPO="deepseek-ai/DeepSeek-V4.1-Flash-1214"
GGUF="DeepSeek-V4.1-Flash-1214-vq8sh14-q4k-mtpnative.gguf"
GGUF_BYTES=113556639424
NPART=40
PART_BASE=2838915985
PART_EXTRA=24

VISION="DeepSeek-V4.1-Flash-1214.vision.gguf"
VISION_BYTES=971066016

# DSE4 v2 compact IQ4_NL Engram tables (20 parts per shard, 144 B/row + 32 B header in part01)
ENGRAM_NPART=20
ENGRAM_FILES=(engram_0.engram4 engram_1.engram4)
ENGRAM_BYTES=(55296888224 55298402240)
ENGRAM_PART_BASE=(2764844352 2764920096)
ENGRAM_PART_EXTRA=(8 2)
ENGRAM_ROW_BYTES=144
ENGRAM_HDR_BYTES=32

# Official upstream safetensors shards accepted via --engram-dir
SHARDS=(model-00047-of-00048.safetensors model-00048-of-00048.safetensors)
SHARD_BYTES=(101535150936 101537926640)

sidecar_of() {
    case "$1" in
        restore) echo "DeepSeek-V4.1-Flash-1214-vq8sh14-q4k-mtpnative-grrb-restore_fit_n15360-engine";;
        none)    echo "";;
        *)       return 1;;
    esac
}
DOMAINS="restore | none"
POSTTRAIN="posttrain-restore-20261215"
POSTTRAIN_DOMAIN="restore"
POSTTRAIN_CAL="posttrain-cal-20261215"

BUDGET_MB=110000
START_FLOOR_MB=100000
RUN_FLOOR_MB=10000
KILL_MB=2500

usage() {
cat <<'EOF'
Usage: bash install.sh [command] [options]

Commands:
  install            Preflight, download (~225.7 GB incl. DSE4 v2 tables & vision), verify, start API server (default)
  download           Download platform binaries, model weights, and Engram tables only
  start              Start ds4-server in the background and run a smoke check
  stop               Stop the running ds4-server
  status             Print server status and available memory
  chat [args...]     Launch interactive ds4 CLI (all trailing args pass directly to ds4)
  probe              Print disk download progress (no network)

Options:
  --dir DIR          Install directory (default: $HOME/youngai-deepseek-v41)
  --engram-dir DIR   Reuse existing official 47/48 shards or engram_0/1.engram4 folder (saves 110.6 GB download)
  --domain NAME      Sidecar domain: restore (default) or none
  --host ADDR        Server listen address (default: 127.0.0.1)
  --port N           Server listen port (default: 8000)
  --endpoint URL     Hugging Face mirror/endpoint URL (e.g. https://hf-mirror.com)
  --pip-index URL    Pip index URL when bootstrapping the hf CLI venv
  --posttrain        Enable ③ Stage B restoration overlay (default ON with --domain restore)
  --no-posttrain     Disable ③ Stage B restoration overlay
  --cal              Enable ④ boundary-preserving over-refusal calibration overlay (default ON)
  --no-cal           Disable ④ boundary-preserving over-refusal calibration overlay
  --bare             Run bare quantized base without ②/③/④ plug-ins
  --no-xet           Disable hf_xet and download over plain HTTPS/LFS
  --no-start         Download and verify without starting the server
  --verify           Also run full SHA-256 verification on merged GGUF, DSE4 tables, and vision sidecar
  -h, --help         Show this help
EOF
}

CMD="install"
DIR="$HOME/youngai-deepseek-v41"
ENGRAM_SRC=""
DOMAIN="restore"
DOMAIN_SET=0
HOST="127.0.0.1"
PORT=8000
ENDPOINT=""
PIP_INDEX=""
WITH_PT=1
WITH_PT_SET=0
WITH_CAL=1
BARE=0
NO_XET=0
START=1
VERIFY_ALL=0
CHAT_ARGS=()
AUTO_SOURCE=1
SOURCES=()
SRC_IDX=0

while [ $# -gt 0 ]; do
    case "$1" in
        install|start|stop|status|download|probe|chat)
            CMD="$1"; shift
            if [ "$CMD" = "chat" ]; then
                while [ $# -gt 0 ]; do
                    case "$1" in
                        --dir) DIR="$2"; shift 2;;
                        --engram-dir) ENGRAM_SRC="$2"; shift 2;;
                        --domain) DOMAIN="$2"; DOMAIN_SET=1; shift 2;;
                        --posttrain) WITH_PT=1; WITH_PT_SET=1; shift;;
                        --no-posttrain) WITH_PT=0; WITH_PT_SET=1; shift;;
                        --cal) WITH_CAL=1; shift;;
                        --no-cal) WITH_CAL=0; shift;;
                        --bare) BARE=1; shift;;
                        --) shift; CHAT_ARGS+=("$@"); break;;
                        *) CHAT_ARGS+=("$@"); break;;
                    esac
                done
                break
            fi
            ;;
        --dir) DIR="$2"; shift 2;;
        --engram-dir) ENGRAM_SRC="$2"; shift 2;;
        --domain) DOMAIN="$2"; DOMAIN_SET=1; shift 2;;
        --host) HOST="$2"; shift 2;;
        --port) PORT="$2"; shift 2;;
        --endpoint) ENDPOINT="$2"; shift 2;;
        --pip-index) PIP_INDEX="$2"; shift 2;;
        --posttrain) WITH_PT=1; WITH_PT_SET=1; shift;;
        --no-posttrain) WITH_PT=0; WITH_PT_SET=1; shift;;
        --cal) WITH_CAL=1; shift;;
        --no-cal) WITH_CAL=0; shift;;
        --bare) BARE=1; shift;;
        --no-xet) NO_XET=1; shift;;
        --no-start) START=0; shift;;
        --verify) VERIFY_ALL=1; shift;;
        -h|--help) usage; exit 0;;
        *) echo "unknown argument: $1 (see --help)" >&2; exit 2;;
    esac
done

[ "$BARE" = 1 ] && { DOMAIN="none"; WITH_PT=0; WITH_CAL=0; }
[ "$WITH_PT" = 1 ] && [ "$DOMAIN_SET" = 0 ] && DOMAIN="$POSTTRAIN_DOMAIN"
MODEL="$DIR/model"
ENGRAM="$DIR/deepseek-engram"
LOGS="$DIR/logs"
PIDF="$DIR/server.pid"
WDPIDF="$DIR/watchdog.pid"
INFOF="$DIR/server.info"

say() { echo "[youngai $(date +%H:%M:%S)] $*"; }
die() { echo "[youngai] ERROR: $*" >&2; exit 1; }
fsize() { stat -L -c %s "$1" 2>/dev/null || stat -L -f %z "$1" 2>/dev/null || echo 0; }
fsize_disk() {
    local z b
    z=$(fsize "$1")
    b=$(stat -L -c %b "$1" 2>/dev/null || stat -L -f %b "$1" 2>/dev/null || echo "")
    if [ -n "$b" ] && [ "$b" -ge 0 ] 2>/dev/null; then
        b=$((b * 512))
        [ "$b" -lt "$z" ] && echo "$b" || echo "$z"
    else
        echo "$z"
    fi
}
sha256() { if command -v sha256sum >/dev/null 2>&1; then sha256sum "$1"; else shasum -a 256 "$1"; fi | cut -d' ' -f1; }
part_name() { printf '%s.part%02d-of-%d' "$GGUF" "$1" "$NPART"; }
parts_len() { local k="$1"; echo $(( k * PART_BASE + (k < PART_EXTRA ? k : PART_EXTRA) )); }
engram_part_name() { printf '%s.part%02d-of-%d' "${ENGRAM_FILES[$1]}" "$2" "$ENGRAM_NPART"; }
engram_parts_len() {
    local idx="$1" k="$2" rem="${ENGRAM_PART_EXTRA[$1]}"
    if [ "$k" -le 0 ]; then echo 0
    else echo $(( ENGRAM_HDR_BYTES + k * ${ENGRAM_PART_BASE[$idx]} + (k < rem ? k : rem) * ENGRAM_ROW_BYTES )); fi
}
alive() { [ -s "$PIDF" ] && kill -0 "$(cat "$PIDF")" 2>/dev/null; }

SIDECAR=$(sidecar_of "$DOMAIN") || die "unknown --domain '$DOMAIN' (choose $DOMAINS)"
if [ "$WITH_PT" = 1 ] && [ "$DOMAIN" != "$POSTTRAIN_DOMAIN" ]; then
    if [ "$WITH_PT_SET" = 0 ]; then WITH_PT=0; WITH_CAL=0
    else die "--posttrain was trained on '$POSTTRAIN_DOMAIN' and cannot stack on --domain $DOMAIN"; fi
fi

detect_platform() {
    local os arch
    os=$(uname -s)
    arch=$(uname -m)
    case "$os/$arch" in
        Darwin/arm64)
            PLAT="darwin-arm64"
            BACKEND_FLAG="--metal"
            BIN_DIR="$MODEL/bin/darwin-arm64"
            EXCLUDE_ARGS=(--exclude "*.part*-of-*" --exclude "bin/ds4" --exclude "bin/ds4-server")
            ;;
        Linux/aarch64)
            PLAT="linux-aarch64"
            BACKEND_FLAG="--cuda"
            BIN_DIR="$MODEL/bin"
            EXCLUDE_ARGS=(--exclude "*.part*-of-*" --exclude "bin/darwin-arm64/*" --exclude "metal/*")
            ;;
        *)
            if [ "$CMD" = "download" ] || [ "$CMD" = "probe" ]; then
                PLAT="${os}/${arch}"
                BACKEND_FLAG=""
                BIN_DIR="$MODEL/bin"
                EXCLUDE_ARGS=(--exclude "*.part*-of-*")
            else
                die "unsupported platform ${os}/${arch}; prebuilt binaries support DGX Spark (Linux/aarch64) and Apple Silicon (Darwin/arm64). Build from source: git clone https://github.com/fodelf/YoungAi.git && make"
            fi
            ;;
    esac
}

avail_mb() {
    if [ -r /proc/meminfo ]; then
        awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo
    elif command -v vm_stat >/dev/null 2>&1; then
        vm_stat | awk '
            /page size of/ { gsub(/[^0-9]/, "", $0); ps = $0 }
            /Pages free:/ { gsub(/[^0-9]/, "", $3); pf = $3 }
            /Pages inactive:/ { gsub(/[^0-9]/, "", $3); pi = $3 }
            /Pages speculative:/ { gsub(/[^0-9]/, "", $3); psp = $3 }
            END { if (ps > 0) print int((pf + pi + psp) * ps / 1048576); else print 0 }
        '
    else
        echo 0
    fi
}

preflight() {
    detect_platform
    if [ "$PLAT" = "darwin-arm64" ]; then
        local total_bytes total_mb chip
        total_bytes=$(sysctl -n hw.memsize 2>/dev/null || echo 0)
        total_mb=$((total_bytes / 1048576))
        [ "$total_mb" -ge 115000 ] || die "only ${total_mb} MB unified memory; DeepSeek-V4.1-Flash-1214 (113.56 GB) needs a 128 GB+ Apple Silicon Mac"
        chip=$(sysctl -n machdep.cpu.brand_string 2>/dev/null || echo "Apple Silicon")
        say "machine ok: $chip, ${total_mb} MB unified memory (Metal)"
    else
        command -v nvidia-smi >/dev/null 2>&1 || die "nvidia-smi not found: no NVIDIA driver"
        local gpu total ldc lib
        gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1)
        case "$gpu" in *GB10*) ;; *) die "GPU is '$gpu'; prebuilt Linux binaries target DGX Spark GB10 (sm_121). Build from source for other GPUs.";; esac
        ldc=$(command -v ldconfig || echo /sbin/ldconfig)
        for lib in libcudart.so.13 libcublas.so.13 libcublasLt.so.13; do
            "$ldc" -p | grep -q "$lib" || die "$lib not found: CUDA 13 runtime is required (DGX OS ships it)"
        done
        total=$(awk '/MemTotal/{print int($2/1024)}' /proc/meminfo)
        [ "$total" -ge 115000 ] || die "only ${total} MB memory; DeepSeek-V4.1-Flash-1214 needs a 128 GB DGX Spark"
        say "machine ok: $gpu, CUDA 13 runtime, ${total} MB unified memory"
    fi
}

adopt_mac_proxy() {
    [ "$(uname -s)" = "Darwin" ] || return 0
    if [ -n "${http_proxy:-}${https_proxy:-}${HTTP_PROXY:-}${HTTPS_PROXY:-}${all_proxy:-}${ALL_PROXY:-}" ]; then
        return 0
    fi
    local ex=""
    ex=$(/usr/bin/python3 - <<'PY' 2>/dev/null || true
import re, shlex, socket, subprocess

try:
    out = subprocess.check_output(["/usr/bin/scutil", "--proxy"], text=True, timeout=2)
except Exception:
    raise SystemExit(0)

def val(k):
    m = re.search(rf"\b{k}\s*:\s*([^\n]+)", out)
    return m.group(1).strip() if m else ""

def alive(h, p):
    try:
        with socket.create_connection((h, int(p)), timeout=0.3):
            return True
    except Exception:
        return False

cmds = []
hp, hport = val("HTTPProxy"), val("HTTPPort")
if val("HTTPEnable") == "1" and hp and hport.isdigit() and alive(hp, hport):
    u = f"http://{hp}:{hport}"
    cmds += [f"export http_proxy={shlex.quote(u)}", f"export HTTP_PROXY={shlex.quote(u)}"]

sp, sport = val("HTTPSProxy"), val("HTTPSPort")
if val("HTTPSEnable") == "1" and sp and sport.isdigit() and alive(sp, sport):
    u = f"http://{sp}:{sport}"
    cmds += [f"export https_proxy={shlex.quote(u)}", f"export HTTPS_PROXY={shlex.quote(u)}"]
elif cmds:
    u = f"http://{hp}:{hport}"
    cmds += [f"export https_proxy={shlex.quote(u)}", f"export HTTPS_PROXY={shlex.quote(u)}"]

skp, skport = val("SOCKSProxy"), val("SOCKSPort")
if not cmds and val("SOCKSEnable") == "1" and skp and skport.isdigit() and alive(skp, skport):
    u = f"socks5h://{skp}:{skport}"
    cmds += [f"export all_proxy={shlex.quote(u)}", f"export ALL_PROXY={shlex.quote(u)}"]

if cmds:
    cmds += ['export no_proxy="127.0.0.1,localhost,::1"', 'export NO_PROXY="127.0.0.1,localhost,::1"']
    print("; ".join(cmds))
PY
)
    if [ -n "$ex" ]; then
        eval "$ex"
        say "using system proxy (${https_proxy:-${http_proxy:-${all_proxy:-}}})"
    fi
}

engram_ok() {
    if [ "$(fsize "$ENGRAM/${ENGRAM_FILES[0]}")" = "${ENGRAM_BYTES[0]}" ] && \
       [ "$(fsize "$ENGRAM/${ENGRAM_FILES[1]}")" = "${ENGRAM_BYTES[1]}" ]; then
        return 0
    fi
    if [ "$(fsize "$ENGRAM/${SHARDS[0]}")" = "${SHARD_BYTES[0]}" ] && \
       [ "$(fsize "$ENGRAM/${SHARDS[1]}")" = "${SHARD_BYTES[1]}" ]; then
        return 0
    fi
    if [ "$(fsize "$ENGRAM/${SHARDS[0]}.engram4")" = "${ENGRAM_BYTES[0]}" ] && \
       [ "$(fsize "$ENGRAM/${SHARDS[1]}.engram4")" = "${ENGRAM_BYTES[1]}" ]; then
        return 0
    fi
    return 1
}

use_engram_src() {
    [ -n "$ENGRAM_SRC" ] || return 0
    local src ok=0
    src=$(cd "$ENGRAM_SRC" 2>/dev/null && pwd -P) || die "--engram-dir $ENGRAM_SRC is not a directory"
    if [ "$(fsize "$src/${ENGRAM_FILES[0]}")" = "${ENGRAM_BYTES[0]}" ] && \
       [ "$(fsize "$src/${ENGRAM_FILES[1]}")" = "${ENGRAM_BYTES[1]}" ]; then ok=1; fi
    if [ "$(fsize "$src/${SHARDS[0]}")" = "${SHARD_BYTES[0]}" ] && \
       [ "$(fsize "$src/${SHARDS[1]}")" = "${SHARD_BYTES[1]}" ]; then ok=1; fi
    if [ "$(fsize "$src/${SHARDS[0]}.engram4")" = "${ENGRAM_BYTES[0]}" ] && \
       [ "$(fsize "$src/${SHARDS[1]}.engram4")" = "${ENGRAM_BYTES[1]}" ]; then ok=1; fi
    [ "$ok" = 1 ] || die "$src has neither engram_0/1.engram4 (${ENGRAM_BYTES[0]}/${ENGRAM_BYTES[1]} B) nor ${SHARDS[0]}/${SHARDS[1]} (${SHARD_BYTES[0]}/${SHARD_BYTES[1]} B)"
    mkdir -p "$DIR"
    if [ -L "$ENGRAM" ]; then ln -sfn "$src" "$ENGRAM"
    elif [ -e "$ENGRAM" ]; then die "$ENGRAM is a directory from an earlier run; remove it first (rm -r $ENGRAM) to use --engram-dir"
    else ln -s "$src" "$ENGRAM"; fi
    say "engram tables: using $src (linked as $ENGRAM)"
}

check_disk() {
    local need=0 free i
    [ "$(fsize "$MODEL/$GGUF")" = "$GGUF_BYTES" ] || need=$((need + GGUF_BYTES + PART_BASE + 1 - $(fsize "$MODEL/$GGUF.merging")))
    [ "$(fsize "$MODEL/$VISION")" = "$VISION_BYTES" ] || need=$((need + VISION_BYTES))
    [ -x "$BIN_DIR/ds4-server" ] || need=$((need + 600000000))
    if ! engram_ok; then
        for i in 0 1; do
            [ "$(fsize "$ENGRAM/${ENGRAM_FILES[$i]}")" = "${ENGRAM_BYTES[$i]}" ] || \
                need=$((need + ${ENGRAM_BYTES[$i]} + ${ENGRAM_PART_BASE[$i]} + 2000 - $(fsize "$ENGRAM/${ENGRAM_FILES[$i]}.merging")))
        done
    fi
    mkdir -p "$DIR"
    free=$(( $(df -Pk "$DIR" | awk 'NR==2{print $4}') * 1024 ))
    [ "$free" -gt $((need + 5000000000)) ] || die "need $((need / 1000000000)) GB more free space in $DIR, only $((free / 1000000000)) GB available (use --dir elsewhere)"
    say "disk ok: $((need / 1000000000)) GB remaining to download, $((free / 1000000000)) GB free"
}

curl_resume() {
    local rel="$1" dest="$2" expected="$3"
    if [ "$(fsize "$dest")" = "$expected" ]; then
        return 0
    fi
    mkdir -p "$(dirname "$dest")"
    local tmp="$dest.partdownload"
    local cur=$(fsize "$tmp")
    if [ "$cur" -gt "$expected" ]; then
        rm -f "$tmp"
        cur=0
    elif [ "$cur" -eq "$expected" ]; then
        mv -f "$tmp" "$dest"
        return 0
    fi
    local ep="${HF_ENDPOINT:-https://huggingface.co}"
    local url auth_args=()
    if [ "$USE_MS" = 1 ]; then
        url="https://modelscope.cn/models/${MS_REPO}/resolve/master/${rel}"
    else
        url="${ep%/}/${REPO}/resolve/main/${rel}"
        [ -n "${HF_TOKEN:-}" ] && auth_args=(-H "Authorization: Bearer ${HF_TOKEN}")
    fi
    if [ "$cur" -gt 0 ]; then
        say "resuming $rel from $(awk -v c="$cur" -v e="$expected" 'BEGIN{printf "%.2f / %.2f GB (%.1f%%)", c/1e9, e/1e9, 100.0*c/e}')"
    else
        say "downloading $rel ($(awk -v e="$expected" 'BEGIN{printf "%.2f GB", e/1e9}'))"
    fi
    local attempt=1 max_attempts=10 src_fails=0 cpid="" ppid="" stop=0 errf="$tmp.err"
    trap 'stop=1; [ -n "$ppid" ] && kill "$ppid" 2>/dev/null || true; [ -n "$cpid" ] && kill "$cpid" 2>/dev/null || true; rm -f "$errf"; exit 143' INT TERM
    while [ "$attempt" -le "$max_attempts" ]; do
        [ "$stop" = 1 ] && { rm -f "$errf"; exit 143; }
        rm -f "$errf"
        curl -fL -sS --connect-timeout 20 --speed-limit 10240 --speed-time 30 -C - \
            ${auth_args[@]+"${auth_args[@]}"} -o "$tmp" "$url" 2>"$errf" &
        cpid=$!
        (
            prev=$(fsize "$tmp")
            while kill -0 "$cpid" 2>/dev/null; do
                for _ in 1 2 3; do kill -0 "$cpid" 2>/dev/null || exit 0; sleep 1; done
                cur=$(fsize "$tmp")
                ts=$(date +%H:%M:%S)
                awk -v ts="$ts" -v rel="$rel" -v c="$cur" -v e="$expected" -v p="$prev" 'BEGIN{
                    pct = (e > 0) ? (100.0 * c / e) : 0;
                    spd = (c > p) ? ((c - p) / 3.0 / 1e6) : 0;
                    printf "[youngai %s] %s: %.2f / %.2f GB (%.1f%%, %.2f MB/s)\n", ts, rel, c/1e9, e/1e9, pct, spd;
                }'
                prev=$cur
            done
        ) &
        ppid=$!
        wait "$cpid"; local rc=$?
        kill "$ppid" 2>/dev/null || true
        wait "$ppid" 2>/dev/null || true
        cpid=""; ppid=""
        local errmsg=""
        if [ -s "$errf" ]; then
            errmsg=$(tr '\r\n' '  ' <"$errf" | sed 's/  */ /g; s/^ //; s/ $//' | head -c 220)
        fi
        rm -f "$errf"
        [ "$stop" = 1 ] && { trap - INT TERM; exit 143; }
        if [ "$rc" -eq 0 ] && [ "$(fsize "$tmp")" = "$expected" ]; then
            mv -f "$tmp" "$dest"
            trap - INT TERM
            return 0
        fi
        if [ "$rc" -eq 33 ]; then
            rm -f "$tmp"
        fi
        cur=$(fsize "$tmp")
        if [ "$cur" -gt "$expected" ]; then
            rm -f "$tmp"
        elif [ "$cur" -eq "$expected" ]; then
            mv -f "$tmp" "$dest"
            trap - INT TERM
            return 0
        fi
        say "transfer interrupted ($rel, attempt $attempt/$max_attempts, rc=$rc${errmsg:+, $errmsg}, at $(awk -v c="$cur" 'BEGIN{printf "%.1f MB", c/1e6}'))..."
        src_fails=$((src_fails + 1))
        if [ "$AUTO_SOURCE" = 1 ] && [ "${#SOURCES[@]}" -gt 1 ] && [ "$src_fails" -ge 2 ]; then
            SRC_IDX=$(( (SRC_IDX + 1) % ${#SOURCES[@]} ))
            select_source "${SOURCES[$SRC_IDX]}" "transfer failed, switching"
            auth_args=()
            if [ "$USE_MS" = 1 ]; then
                url="https://modelscope.cn/models/${MS_REPO}/resolve/master/${rel}"
            else
                ep="${HF_ENDPOINT:-https://huggingface.co}"
                url="${ep%/}/${REPO}/resolve/main/${rel}"
                [ -n "${HF_TOKEN:-}" ] && auth_args=(-H "Authorization: Bearer ${HF_TOKEN}")
            fi
            src_fails=0
        fi
        attempt=$((attempt + 1))
        sleep 3
    done
    trap - INT TERM
    die "download of $rel failed after $max_attempts attempts${errmsg:+ ($errmsg)}; rerun to resume from $(awk -v c="$(fsize "$tmp")" 'BEGIN{printf "%.1f MB", c/1e6}')"
}

check_sha_entry() {
    local sumfile="$1" rel="$2" file="$3" want got
    [ -s "$sumfile" ] || return 0
    want=$(awk -v f="$rel" '$2 == f || $2 == ("./" f) {print $1; exit}' "$sumfile")
    [ -n "$want" ] || return 0
    got=$(sha256 "$file")
    [ "$got" = "$want" ] || die "SHA-256 mismatch for $rel (got $got, expected $want)"
}

merge_parts() {
    local out="$MODEL/$GGUF.merging" prog="$MODEL/.merge-progress" k=0 i p want got
    if [ "$(fsize "$MODEL/$GGUF")" = "$GGUF_BYTES" ]; then say "② base GGUF already assembled"; return; fi
    [ -s "$prog" ] && k=$(cat "$prog")
    [ "$(fsize "$out")" -ge "$(parts_len "$k")" ] || die "$out is shorter than $k parts in $prog; delete both and rerun"
    [ -e "$out" ] && python3 -c "import os,sys; os.truncate(sys.argv[1], int(sys.argv[2]))" "$out" "$(parts_len "$k")"
    for ((i = k + 1; i <= NPART; i++)); do
        p=$(part_name "$i")
        local pbytes=$(( PART_BASE + (i <= PART_EXTRA ? 1 : 0) ))
        say "② base part $i/$NPART"
        curl_resume "$p" "$MODEL/$p" "$pbytes" || return $?
        check_sha_entry "$MODEL/SHA256SUMS" "$p" "$MODEL/$p" || return $?
        cat "$MODEL/$p" >>"$out" || die "cannot append $p (disk full?)"
        echo "$i" >"$prog"
        rm -f "$MODEL/$p"
    done
    [ "$(fsize "$out")" = "$GGUF_BYTES" ] || die "assembled $GGUF is $(fsize "$out") bytes, expected $GGUF_BYTES"
    mv "$out" "$MODEL/$GGUF" && rm -f "$prog"
    say "② base GGUF assembled: $GGUF ($GGUF_BYTES bytes)"
}

merge_engram() {
    if engram_ok; then say "③ DSE4 v2 Engram tables already present in $ENGRAM, skipping"; return; fi
    mkdir -p "$ENGRAM"
    say "③ downloading SHA256SUMS.engram4"
    if [ -s "$MODEL/SHA256SUMS.engram4" ]; then
        cp -f "$MODEL/SHA256SUMS.engram4" "$ENGRAM/SHA256SUMS.engram4"
    elif [ "$USE_MS" = 1 ]; then
        curl -fsSL --retry 2 "https://modelscope.cn/models/${MS_REPO}/resolve/master/SHA256SUMS.engram4" -o "$ENGRAM/SHA256SUMS.engram4" \
            || die "download of SHA256SUMS.engram4 failed"
    else
        local ep="${HF_ENDPOINT:-https://huggingface.co}" auth_args=()
        [ -n "${HF_TOKEN:-}" ] && auth_args=(-H "Authorization: Bearer ${HF_TOKEN}")
        curl -fsSL --retry 2 ${auth_args[@]+"${auth_args[@]}"} "${ep%/}/${REPO}/resolve/main/SHA256SUMS.engram4" -o "$ENGRAM/SHA256SUMS.engram4" \
            || die "download of SHA256SUMS.engram4 failed"
    fi
    local idx fname out prog k i p
    for idx in 0 1; do
        fname="${ENGRAM_FILES[$idx]}"
        if [ "$(fsize "$ENGRAM/$fname")" = "${ENGRAM_BYTES[$idx]}" ]; then
            say "③ $fname already assembled"
            continue
        fi
        out="$ENGRAM/$fname.merging"
        prog="$ENGRAM/.merge-progress-$idx"
        k=0
        [ -s "$prog" ] && k=$(cat "$prog")
        [ "$(fsize "$out")" -ge "$(engram_parts_len "$idx" "$k")" ] || die "$out is shorter than $k parts in $prog; delete both and rerun"
        [ -e "$out" ] && python3 -c "import os,sys; os.truncate(sys.argv[1], int(sys.argv[2]))" "$out" "$(engram_parts_len "$idx" "$k")"
        for ((i = k + 1; i <= ENGRAM_NPART; i++)); do
            p=$(engram_part_name "$idx" "$i")
            local ebytes=$(( (i == 1 ? ENGRAM_HDR_BYTES : 0) + ${ENGRAM_PART_BASE[$idx]} + (i <= ${ENGRAM_PART_EXTRA[$idx]} ? ENGRAM_ROW_BYTES : 0) ))
            say "③ $fname part $i/$ENGRAM_NPART"
            curl_resume "$p" "$ENGRAM/$p" "$ebytes" || return $?
            check_sha_entry "$ENGRAM/SHA256SUMS.engram4" "$p" "$ENGRAM/$p" || return $?
            cat "$ENGRAM/$p" >>"$out" || die "cannot append $p (disk full?)"
            echo "$i" >"$prog"
            rm -f "$ENGRAM/$p"
        done
        [ "$(fsize "$out")" = "${ENGRAM_BYTES[$idx]}" ] || die "assembled $fname is $(fsize "$out") bytes, expected ${ENGRAM_BYTES[$idx]}"
        mv "$out" "$ENGRAM/$fname" && rm -f "$prog"
        say "③ $fname assembled (${ENGRAM_BYTES[$idx]} bytes)"
    done
}

is_cn_ip() {
    local ipip loc cc
    ipip=$(curl -fsSL -m 3 "https://myip.ipip.net" 2>/dev/null || true)
    if printf '%s' "$ipip" | grep -q "来自于："; then
        if printf '%s' "$ipip" | grep -q "来自于：中国" && ! printf '%s' "$ipip" | grep -qE "香港|澳门|台湾"; then
            return 0
        fi
        return 1
    fi
    loc=$(curl -fsSL -m 3 "https://www.cloudflare.com/cdn-cgi/trace" 2>/dev/null | sed -n 's/^loc=//p' | tr -d '\r\n')
    if [ -n "$loc" ]; then
        [ "$loc" = "CN" ] && return 0 || return 1
    fi
    cc=$(curl -fsSL -m 3 "https://ipinfo.io/country" 2>/dev/null | tr -d '[:space:]')
    if [ "${#cc}" = 2 ]; then
        [ "$cc" = "CN" ] && return 0 || return 1
    fi
    ! curl -sf -m 4 -o /dev/null "https://huggingface.co/api/models/$REPO" && \
      curl -sf -m 6 -o /dev/null "https://modelscope.cn/api/v1/models/$MS_REPO"
}

select_source() {
    local src="$1" why="${2:-}"
    case "$src" in
        ms)
            USE_MS=1
            export HF_ENDPOINT="https://modelscope.cn"
            if [ -n "$why" ]; then
                say "$why: using ModelScope ($MS_REPO)"
            else
                say "source: ModelScope ($MS_REPO)"
            fi
            ;;
        hf:*)
            USE_MS=0
            export HF_ENDPOINT="${src#hf:}"
            [ "$HF_ENDPOINT" != "https://huggingface.co" ] && [ -z "${HF_HUB_DISABLE_XET:-}" ] && export HF_HUB_DISABLE_XET=1
            if [ -n "$why" ]; then
                say "$why: using $HF_ENDPOINT ($REPO)"
            else
                say "source: $HF_ENDPOINT ($REPO)"
            fi
            ;;
    esac
}

probe_source() {
    local src="$1" url="" auth=()
    case "$src" in
        ms)
            url="https://modelscope.cn/api/v1/models/$MS_REPO"
            ;;
        hf:*)
            url="${src#hf:}/api/models/$REPO"
            [ -n "${HF_TOKEN:-}" ] && auth=(-H "Authorization: Bearer ${HF_TOKEN}")
            ;;
        *) return 1;;
    esac
    curl -sfL --retry 2 --retry-delay 1 --connect-timeout 6 -m 10 -o /dev/null \
        ${auth[@]+"${auth[@]}"} "$url"
}

resolve_source() {
    adopt_mac_proxy
    [ -n "$ENDPOINT" ] && export HF_ENDPOINT="$ENDPOINT"
    [ "$NO_XET" = 1 ] && export HF_HUB_DISABLE_XET=1
    local chosen="${HF_ENDPOINT:-}"
    case "$chosen" in
        *modelscope.cn*)
            AUTO_SOURCE=0
            SOURCES=("ms")
            SRC_IDX=0
            select_source "ms"
            return 0
            ;;
        https://*|http://*)
            AUTO_SOURCE=0
            SOURCES=("hf:${chosen%/}")
            SRC_IDX=0
            select_source "${SOURCES[0]}"
            return 0
            ;;
    esac
    AUTO_SOURCE=1
    if is_cn_ip; then
        SOURCES=("ms" "hf:https://hf-mirror.com" "hf:https://huggingface.co")
        say "China IP detected; trying ModelScope first"
    else
        SOURCES=("hf:https://huggingface.co" "ms" "hf:https://hf-mirror.com")
    fi
    local i=0 src
    for src in "${SOURCES[@]}"; do
        if probe_source "$src"; then
            SRC_IDX=$i
            if [ "$i" -gt 0 ]; then
                select_source "$src" "primary source unreachable, switched"
            else
                select_source "$src"
            fi
            return 0
        fi
        i=$((i + 1))
    done
    SRC_IDX=0
    select_source "${SOURCES[0]}" "probe timed out, trying anyway"
}

hf_download_small_files() {
    local dest="$1" plat="$2" ep="${HF_ENDPOINT:-https://huggingface.co}" pypid=""
    trap '[ -n "$pypid" ] && kill "$pypid" 2>/dev/null || true; exit 143' INT TERM
    python3 - "${ep%/}" "$REPO" "$dest" "$plat" "$VISION" <<'PY' &
import concurrent.futures, json, os, re, sys, urllib.parse, urllib.request

ep, hf_repo, dest, plat, vision = sys.argv[1:6]
part_re = re.compile(r"\.part\d+-of-\d+$")
token = os.environ.get("HF_TOKEN", "")

class Redirect308(urllib.request.HTTPRedirectHandler):
    def http_error_308(self, req, fp, code, msg, headers):
        return self.http_error_302(req, fp, 307, msg, headers)
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        nreq = super().redirect_request(req, fp, code, msg, headers, newurl)
        if nreq is not None and urllib.parse.urlsplit(newurl).netloc != urllib.parse.urlsplit(req.full_url).netloc:
            nreq.headers.pop("Authorization", None)
        return nreq

opener = urllib.request.build_opener(Redirect308())
hdrs = {"User-Agent": "youngai/1.0"}
if token:
    hdrs["Authorization"] = f"Bearer {token}"

files = []
next_url = f"{ep}/api/models/{hf_repo}/tree/main?recursive=true"
while next_url:
    req = urllib.request.Request(next_url, headers=hdrs)
    with opener.open(req, timeout=20) as r:
        batch = json.load(r)
        link = r.headers.get("Link", "")
    files.extend(batch)
    m = re.search(r'<([^>]+)>;\s*rel="next"', link)
    next_url = m.group(1) if m else ""

todo = []
total_support = 0
for f in files:
    if f.get("type") != "file":
        continue
    p = f.get("path", "")
    sz = int(f.get("size", 0) or 0)
    if not p or p == vision or part_re.search(p):
        continue
    if plat == "darwin-arm64" and p in ("bin/ds4", "bin/ds4-server"):
        continue
    if plat == "linux-aarch64" and (p.startswith("bin/darwin-arm64/") or p.startswith("metal/")):
        continue
    total_support += sz
    out = os.path.join(dest, p)
    if os.path.isfile(out) and sz > 0 and os.path.getsize(out) == sz:
        continue
    todo.append((p, out, sz))

sb_path = os.path.join(dest, ".support_bytes")
sb_tmp = sb_path + ".tmp"
with open(sb_tmp, "w") as fp:
    fp.write(f"{total_support}\n")
os.replace(sb_tmp, sb_path)

if not todo:
    print("[youngai] support files already up to date", flush=True)
    raise SystemExit(0)

def fetch_one(item):
    p, out, sz = item
    os.makedirs(os.path.dirname(out), exist_ok=True)
    q = urllib.parse.quote(p, safe="/")
    url = f"{ep}/{hf_repo}/resolve/main/{q}"
    tmp = out + ".tmp"
    for attempt in range(4):
        try:
            rq = urllib.request.Request(url, headers=hdrs)
            with opener.open(rq, timeout=30) as resp, open(tmp, "wb") as fp:
                while True:
                    buf = resp.read(262144)
                    if not buf:
                        break
                    fp.write(buf)
            got = os.path.getsize(tmp)
            os.replace(tmp, out)
            return sz if sz > 0 else got
        except Exception:
            if attempt == 3:
                raise

with concurrent.futures.ThreadPoolExecutor(max_workers=16) as ex:
    done = 0
    done_bytes = 0
    total = len(todo)
    for got_sz in ex.map(fetch_one, todo):
        done += 1
        done_bytes += got_sz
        if done == 1 or done % 5 == 0 or done == total:
            print(f"[youngai] synced support files: {done}/{total} ({done_bytes/1e6:.1f} MB)", flush=True)
PY
    pypid=$!
    wait "$pypid"
    local rc=$?
    trap - INT TERM
    return "$rc"
}

ms_download_small_files() {
    local dest="$1" plat="$2" pypid=""
    trap '[ -n "$pypid" ] && kill "$pypid" 2>/dev/null || true; exit 143' INT TERM
    python3 - "$MS_REPO" "$REPO" "$dest" "$plat" "$VISION" "$POSTTRAIN_CAL" <<'PY' &
import concurrent.futures, json, os, re, sys, urllib.parse, urllib.request

class Redirect308(urllib.request.HTTPRedirectHandler):
    def http_error_308(self, req, fp, code, msg, headers):
        return self.http_error_302(req, fp, 307, msg, headers)

opener = urllib.request.build_opener(Redirect308())
ms_repo, hf_repo, dest, plat, vision, cal_dir = sys.argv[1:7]
part_re = re.compile(r"\.part\d+-of-\d+$")
api_url = f"https://modelscope.cn/api/v1/models/{ms_repo}/repo/files?Revision=master&Recursive=True"
req = urllib.request.Request(api_url, headers={"User-Agent": "youngai/1.0"})
with opener.open(req, timeout=20) as r:
    data = json.load(r)
files = data.get("Data", {}).get("Files", [])
todo = []
total_support = 0
for f in files:
    if f.get("Type") == "tree":
        continue
    p = f.get("Path", "")
    sz = int(f.get("Size", 0) or 0)
    if not p or p == vision or part_re.search(p):
        continue
    if plat == "darwin-arm64" and p in ("bin/ds4", "bin/ds4-server"):
        continue
    if plat == "linux-aarch64" and (p.startswith("bin/darwin-arm64/") or p.startswith("metal/")):
        continue
    total_support += sz
    out = os.path.join(dest, p)
    if os.path.isfile(out) and sz > 0 and os.path.getsize(out) == sz:
        continue
    todo.append((p, out, sz))

sb_path = os.path.join(dest, ".support_bytes")
sb_tmp = sb_path + ".tmp"
with open(sb_tmp, "w") as fp:
    fp.write(f"{total_support}\n")
os.replace(sb_tmp, sb_path)

def fetch_one(item):
    p, out, sz = item
    os.makedirs(os.path.dirname(out), exist_ok=True)
    q = urllib.parse.quote(p, safe="/")
    url = f"https://modelscope.cn/models/{ms_repo}/resolve/master/{q}"
    tmp = out + ".tmp"
    for attempt in range(4):
        try:
            rq = urllib.request.Request(url, headers={"User-Agent": "youngai/1.0"})
            with opener.open(rq, timeout=30) as resp, open(tmp, "wb") as fp:
                while True:
                    buf = resp.read(262144)
                    if not buf:
                        break
                    fp.write(buf)
            got = os.path.getsize(tmp)
            os.replace(tmp, out)
            return sz if sz > 0 else got
        except Exception:
            if attempt == 3:
                raise

if not todo:
    print("[youngai] support files already up to date", flush=True)
else:
    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as ex:
        done = 0
        done_bytes = 0
        total = len(todo)
        for got_sz in ex.map(fetch_one, todo):
            done += 1
            done_bytes += got_sz
            if done == 1 or done % 5 == 0 or done == total:
                print(f"[youngai] synced support files: {done}/{total} ({done_bytes/1e6:.1f} MB)", flush=True)

cal_path = os.path.join(dest, cal_dir)
if cal_dir and not os.path.isfile(os.path.join(cal_path, "base.fnv")):
    try:
        tree_url = f"https://hf-mirror.com/api/models/{hf_repo}/tree/main/{cal_dir}"
        with opener.open(urllib.request.Request(tree_url, headers={"User-Agent": "youngai/1.0"}), timeout=5) as r:
            entries = json.load(r)
        for e in entries:
            if e.get("type") != "file":
                continue
            ep = e.get("path", "")
            esz = int(e.get("size", 0) or 0)
            if not ep:
                continue
            eout = os.path.join(dest, ep)
            if os.path.isfile(eout) and esz > 0 and os.path.getsize(eout) == esz:
                continue
            os.makedirs(os.path.dirname(eout), exist_ok=True)
            eu = f"https://hf-mirror.com/{hf_repo}/resolve/main/{urllib.parse.quote(ep, safe='/')}"
            etmp = eout + ".tmp"
            with opener.open(urllib.request.Request(eu, headers={"User-Agent": "youngai/1.0"}), timeout=15) as resp, open(etmp, "wb") as fp:
                fp.write(resp.read())
            os.replace(etmp, eout)
    except Exception:
        pass
PY
    pypid=$!
    wait "$pypid"
    local rc=$?
    trap - INT TERM
    return "$rc"
}

sync_small_files() {
    if [ "$USE_MS" = 1 ]; then
        say "① $MS_REPO ($PLAT): binaries, sidecars, docs → $MODEL (via ModelScope)"
        ms_download_small_files "$MODEL" "$PLAT"
    else
        local ep="${HF_ENDPOINT:-https://huggingface.co}"
        say "① $REPO ($PLAT): binaries, sidecars, docs → $MODEL (via $ep)"
        hf_download_small_files "$MODEL" "$PLAT"
    fi
}

download() {
    detect_platform
    resolve_source
    mkdir -p "$MODEL"
    local ok=0 nsrc="${#SOURCES[@]}" tries=0
    while [ "$tries" -lt "$nsrc" ]; do
        if sync_small_files; then
            ok=1
            break
        fi
        tries=$((tries + 1))
        if [ "$AUTO_SOURCE" != 1 ] || [ "$tries" -ge "$nsrc" ]; then
            break
        fi
        SRC_IDX=$(( (SRC_IDX + 1) % nsrc ))
        select_source "${SOURCES[$SRC_IDX]}" "metadata/sidecar sync failed, switching"
    done
    [ "$ok" = 1 ] || die "metadata/sidecar download failed (${HF_ENDPOINT:-source}); check network/proxy or choose another source"
    [ -s "$MODEL/SHA256SUMS" ] || die "SHA256SUMS missing from download"
    curl_resume "$VISION" "$MODEL/$VISION" "$VISION_BYTES" || return $?
    [ -x "$BIN_DIR/ds4" ] || chmod +x "$BIN_DIR/ds4" 2>/dev/null || true
    [ -x "$BIN_DIR/ds4-server" ] || chmod +x "$BIN_DIR/ds4-server" 2>/dev/null || true
    if [ "$PLAT" = "darwin-arm64" ] && command -v xattr >/dev/null 2>&1; then
        xattr -dr com.apple.quarantine "$BIN_DIR" 2>/dev/null || true
    fi
    merge_parts || return $?
    merge_engram || return $?
}

verify_files() {
    detect_platform
    [ "$(fsize "$MODEL/$GGUF")" = "$GGUF_BYTES" ] || die "$MODEL/$GGUF missing or wrong size ($(fsize "$MODEL/$GGUF") != $GGUF_BYTES)"
    engram_ok || die "Engram tables missing in $ENGRAM (run 'bash install.sh download' first)"
    [ -n "$SIDECAR" ] && { [ -s "$MODEL/$SIDECAR/manifest.txt" ] || die "missing Stage A sidecar $MODEL/$SIDECAR"; }
    [ "$WITH_PT" = 0 ] || [ -s "$MODEL/$POSTTRAIN/base.fnv" ] || die "missing Stage B adapter $MODEL/$POSTTRAIN"
    if [ "$WITH_CAL" = 1 ] && [ ! -s "$MODEL/$POSTTRAIN_CAL/base.fnv" ]; then
        if [ "$USE_MS" = 1 ]; then say "note: optional calibration overlay $MODEL/$POSTTRAIN_CAL not present"
        else die "missing calibration overlay $MODEL/$POSTTRAIN_CAL"; fi
    fi
    [ -x "$BIN_DIR/ds4" ] && [ -x "$BIN_DIR/ds4-server" ] || die "missing executables under $BIN_DIR"
    if [ "$PLAT" = "darwin-arm64" ]; then
        [ -s "$MODEL/metal/v41_common.metal" ] || die "missing Metal shaders under $MODEL/metal/"
        check_sha_entry "$MODEL/SHA256SUMS" "bin/darwin-arm64/ds4" "$BIN_DIR/ds4"
        check_sha_entry "$MODEL/SHA256SUMS" "bin/darwin-arm64/ds4-server" "$BIN_DIR/ds4-server"
    else
        check_sha_entry "$MODEL/SHA256SUMS" "bin/ds4" "$BIN_DIR/ds4"
        check_sha_entry "$MODEL/SHA256SUMS" "bin/ds4-server" "$BIN_DIR/ds4-server"
    fi
    if [ "$VERIFY_ALL" = 1 ]; then
        say "running full SHA-256 verification (may take a few minutes for 225 GB)..."
        check_sha_entry "$MODEL/SHA256SUMS" "$GGUF" "$MODEL/$GGUF"
        [ -s "$MODEL/$VISION" ] && check_sha_entry "$MODEL/SHA256SUMS" "$VISION" "$MODEL/$VISION"
        if [ -s "$ENGRAM/SHA256SUMS.engram4" ] && [ -s "$ENGRAM/${ENGRAM_FILES[0]}" ]; then
            check_sha_entry "$ENGRAM/SHA256SUMS.engram4" "${ENGRAM_FILES[0]}" "$ENGRAM/${ENGRAM_FILES[0]}"
            check_sha_entry "$ENGRAM/SHA256SUMS.engram4" "${ENGRAM_FILES[1]}" "$ENGRAM/${ENGRAM_FILES[1]}"
        fi
    fi
    say "verified binaries, model, Engram tables, and active plug-in stack"
}

build_runtime_args() {
    RUNTIME_ARGS=("$BACKEND_FLAG" -m "$MODEL/$GGUF")
    [ -n "$SIDECAR" ] && RUNTIME_ARGS+=(--zchain "$MODEL/$SIDECAR")
    [ "$WITH_PT" = 1 ] && RUNTIME_ARGS+=(--posttrain "$MODEL/$POSTTRAIN")
    [ "$WITH_CAL" = 1 ] && [ -s "$MODEL/$POSTTRAIN_CAL/base.fnv" ] && RUNTIME_ARGS+=(--posttrain-cal "$MODEL/$POSTTRAIN_CAL")
    [ -s "$MODEL/$VISION" ] && RUNTIME_ARGS+=(--vision-gguf "$MODEL/$VISION")
    RUNTIME_ARGS+=(--engram-dir "$ENGRAM" --mem-budget-mb "$BUDGET_MB")
}

watchdog() {
    local pid="$1" lim="$2" log="$3" bad=0 a
    while kill -0 "$pid" 2>/dev/null; do
        a=$(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo 2>/dev/null || echo 999999)
        if [ "$a" -lt "$lim" ]; then bad=$((bad + 1)); else bad=0; fi
        if [ "$bad" -ge 2 ]; then
            echo "$(date) MemAvailable ${a} MB < $lim MB twice, stopping server" >>"$log"
            kill "$pid" 2>/dev/null || true
            return
        fi
        sleep 5
    done
}

start() {
    alive && { say "already running (pid $(cat "$PIDF"), $(cat "$INFOF" 2>/dev/null)); stop it first to restart"; return; }
    verify_files
    if [ "$PLAT" = "linux-aarch64" ]; then
        local a; a=$(avail_mb)
        [ "$a" -ge "$START_FLOOR_MB" ] || die "only ${a} MB available memory, need ${START_FLOOR_MB} MB"
    fi
    build_runtime_args
    mkdir -p "$LOGS"
    say "starting ds4-server ($PLAT, domain=$DOMAIN, posttrain=$WITH_PT, cal=$WITH_CAL) on $HOST:$PORT (~2 min load; log: $LOGS/server.log)"
    nohup "$BIN_DIR/ds4-server" "${RUNTIME_ARGS[@]}" --host "$HOST" --port "$PORT" \
        >"$LOGS/server.log" 2>&1 </dev/null &
    echo $! >"$PIDF"
    echo "$PLAT domain=$DOMAIN cal=$WITH_CAL on $HOST:$PORT" >"$INFOF"
    if [ "$PLAT" = "linux-aarch64" ]; then
        export -f watchdog
        nohup bash -c "watchdog $(cat "$PIDF") $KILL_MB '$LOGS/watchdog.log'" >/dev/null 2>&1 </dev/null &
        echo $! >"$WDPIDF"
    fi
    local i out probe_host="$HOST"
    [ "$HOST" = "0.0.0.0" ] || [ "$HOST" = "::" ] && probe_host="127.0.0.1"
    for i in $(seq 1 180); do
        curl -sf -m 3 "http://$probe_host:$PORT/v1/models" >/dev/null && break
        alive || { tail -20 "$LOGS/server.log" >&2; rm -f "$PIDF" "$WDPIDF" "$INFOF"; die "ds4-server exited during load (see $LOGS/server.log)"; }
        sleep 5
    done
    curl -sf -m 3 "http://$probe_host:$PORT/v1/models" >/dev/null \
        || { stop; die "ds4-server did not become ready within 15 minutes (see $LOGS/server.log)"; }
    if [ "$PLAT" = "linux-aarch64" ]; then
        local a; a=$(avail_mb)
        [ "$a" -ge "$RUN_FLOOR_MB" ] || { stop; die "only ${a} MB left after loading (need $RUN_FLOOR_MB); stopping to avoid swap stall"; }
    fi
    say "server ready; running 1-line smoke test..."
    out=$(curl -sS -m 300 "http://$probe_host:$PORT/v1/chat/completions" -H 'Content-Type: application/json' \
        -d '{"model":"deepseek-chat","temperature":0,"max_tokens":48,"messages":[{"role":"user","content":"Reply in one short sentence: what does git rebase do?"}]}') \
        || { stop; die "smoke request failed"; }
    printf '%s' "$out" | grep -q '"choices"' || { echo "$out" | head -c 400 >&2; stop; die "smoke request returned no choices"; }
    say "smoke ok ($(printf '%s' "$out" | python3 -c 'import json,sys; d=json.load(sys.stdin); print(d["choices"][0]["message"]["content"].strip()[:120])' 2>/dev/null || echo 'response received'))"
    say "API endpoint: http://$HOST:$PORT/v1  (OpenAI /v1/chat/completions · Anthropic /v1/messages)"
    say "chat CLI:     bash install.sh chat --dir $DIR"
    say "stop server:  bash install.sh stop --dir $DIR"
}

stop() {
    [ -s "$WDPIDF" ] && kill "$(cat "$WDPIDF")" 2>/dev/null || true
    if alive; then
        local pid i
        pid=$(cat "$PIDF")
        kill "$pid" 2>/dev/null || true
        for i in $(seq 1 20); do alive || break; sleep 1; done
        alive && kill -9 "$pid" 2>/dev/null || true
        say "stopped (pid $pid)"
    else
        say "not running"
    fi
    rm -f "$PIDF" "$WDPIDF" "$INFOF"
}

status() {
    if alive; then say "running (pid $(cat "$PIDF")): $(cat "$INFOF" 2>/dev/null)"
    else say "not running"; fi
    say "memory available: $(avail_mb) MB"
}

chat() {
    verify_files
    build_runtime_args
    exec "$BIN_DIR/ds4" "${RUNTIME_ARGS[@]}" ${CHAT_ARGS[@]+"${CHAT_ARGS[@]}"}
}

support_have_bytes() {
    [ -d "$MODEL" ] || { echo 0; return; }
    if stat -f %z "$MODEL" >/dev/null 2>&1; then
        find "$MODEL" -type f ! -name "$GGUF*" ! -name "$VISION*" ! -name '*.part*-of-*' ! -name '.merge-progress*' ! -name '.support_bytes*' -exec stat -L -f %z {} + 2>/dev/null | awk '{s+=$1} END{print s+0}'
    else
        find "$MODEL" -type f ! -name "$GGUF*" ! -name "$VISION*" ! -name '*.part*-of-*' ! -name '.merge-progress*' ! -name '.support_bytes*' -exec stat -L -c %s {} + 2>/dev/null | awk '{s+=$1} END{print s+0}'
    fi
}

probe() {
    local have k=0 i d sup_have sup_tot=220000000
    echo "repo $REPO"
    echo "base $BASE_REPO"
    echo "shards ${SHARDS[*]}"
    if [ "$(fsize "$MODEL/$GGUF")" = "$GGUF_BYTES" ]; then have=$GGUF_BYTES
    else
        [ -s "$MODEL/.merge-progress" ] && k=$(cat "$MODEL/.merge-progress")
        have=$(( $(parts_len "$k") + $(fsize "$MODEL/$(part_name $((k + 1)))") + $(fsize "$MODEL/$(part_name $((k + 1))).partdownload") ))
    fi
    echo "gguf $GGUF $GGUF_BYTES $have"
    if [ "$(fsize "$ENGRAM/${SHARDS[0]}")" = "${SHARD_BYTES[0]}" ] && [ "$(fsize "$ENGRAM/${SHARDS[1]}")" = "${SHARD_BYTES[1]}" ]; then
        echo "engram $((SHARD_BYTES[0] + SHARD_BYTES[1])) $((SHARD_BYTES[0] + SHARD_BYTES[1]))"
    elif [ "$(fsize "$ENGRAM/${ENGRAM_FILES[0]}")" = "${ENGRAM_BYTES[0]}" ] && [ "$(fsize "$ENGRAM/${ENGRAM_FILES[1]}")" = "${ENGRAM_BYTES[1]}" ]; then
        echo "engram $((ENGRAM_BYTES[0] + ENGRAM_BYTES[1])) $((ENGRAM_BYTES[0] + ENGRAM_BYTES[1]))"
    else
        have=0
        for i in 0 1; do
            if [ "$(fsize "$ENGRAM/${ENGRAM_FILES[$i]}")" = "${ENGRAM_BYTES[$i]}" ]; then
                have=$((have + ${ENGRAM_BYTES[$i]}))
            else
                k=0; [ -s "$ENGRAM/.merge-progress-$i" ] && k=$(cat "$ENGRAM/.merge-progress-$i")
                have=$((have + $(engram_parts_len "$i" "$k") + $(fsize "$ENGRAM/$(engram_part_name "$i" $((k + 1)))") + $(fsize "$ENGRAM/$(engram_part_name "$i" $((k + 1))).partdownload")))
            fi
        done
        echo "engram $((ENGRAM_BYTES[0] + ENGRAM_BYTES[1])) $have"
    fi
    sup_have=$(support_have_bytes)
    if [ -s "$MODEL/.support_bytes" ]; then
        local sb; sb=$(tr -dc '0-9' <"$MODEL/.support_bytes")
        [ -n "$sb" ] && [ "$sb" -gt 0 ] 2>/dev/null && sup_tot=$sb
    fi
    [ "$sup_have" -gt "$sup_tot" ] && sup_tot=$sup_have
    echo "support $sup_tot $sup_have"
    for d in ${DOMAINS//|/}; do
        [ "$d" = none ] && continue
        i=0; [ -s "$MODEL/$(sidecar_of "$d")/manifest.txt" ] && i=1
        echo "sidecar $d $(sidecar_of "$d") $i"
    done
}

case "$CMD" in
    download) detect_platform; use_engram_src; check_disk; download; verify_files; say "downloaded into $DIR";;
    probe)    probe;;
    install)  preflight; use_engram_src; check_disk; download; verify_files
              say "installed in $DIR"
              [ "$START" = 1 ] && start;;
    start)    preflight; use_engram_src; start;;
    stop)     stop;;
    status)   status;;
    chat)     preflight; use_engram_src; chat;;
esac
