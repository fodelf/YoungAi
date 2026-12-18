#!/usr/bin/env bash
# install.sh — one-click installer and launcher for Qwen4-35B-A3B-1bit
# (Apple Silicon macOS Metal & NVIDIA DGX Spark CUDA 13).
set -uo pipefail

REPO="wenzhouwu/Qwen4-35B-A3B-1bit-VQ-Uncensored-GGUF"
BASE_REPO="Qwen/Qwen4-35B-A3B"
GGUF="Qwen4-35B-A3B-1bit.gguf"
GGUF_BYTES=12133591328
PLE="Qwen4-35B-A3B-ple-iq4nl128.engram4"
PLE_BYTES=10560236576
VIS="Qwen4-35B-A3B-1bit.vision.gguf"
VIS_BYTES=893975008
RS_DIR="Qwen4-35B-A3B-1bit-restore-engine"
CAL_DIR="Qwen4-35B-A3B-1bit-posttrain-cal"

usage() {
cat <<'EOF'
Usage: bash install.sh [command] [options]

Commands:
  install            Preflight, download (~22.1 GiB incl. vision sidecar & binaries), verify, start API server (default)
  download           Download platform binaries and model weights only
  start              Start ds4-server in the background and run a smoke check
  stop               Stop the running ds4-server
  status             Print server status and available memory
  chat [args...]     Launch interactive ds4 CLI (all trailing args pass directly to ds4)
  probe              Print disk download progress (no network)

Options:
  --dir DIR          Install directory (default: $HOME/youngai-qwen4)
  --host ADDR        Server listen address (default: 127.0.0.1)
  --port N           Server listen port (default: 8000)
  --endpoint URL     Hugging Face mirror/endpoint URL (e.g. https://hf-mirror.com)
  --pip-index URL    Pip index URL when bootstrapping the hf CLI venv
  --no-xet           Disable hf_xet and download over plain HTTPS/LFS
  --no-start         Download and verify without starting the server
  --no-cal           Disable ④ over-refusal calibration plug-in (--posttrain-cal off)
  --bare             Run bare quantized base without ②/④ plug-ins (--zchain off)
  --verify           Also run full SHA-256 check on GGUF, PLE table, and vision sidecar
  -h, --help         Show this help
EOF
}

CMD="install"
DIR="$HOME/youngai-qwen4"
HOST="127.0.0.1"
PORT=8000
ENDPOINT=""
PIP_INDEX=""
NO_XET=0
START=1
WITH_CAL=1
BARE=0
VERIFY_ALL=0
CHAT_ARGS=()

while [ $# -gt 0 ]; do
    case "$1" in
        install|start|stop|status|download|probe|chat)
            CMD="$1"; shift
            if [ "$CMD" = "chat" ]; then
                while [ $# -gt 0 ]; do
                    case "$1" in
                        --dir) DIR="$2"; shift 2;;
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
        --host) HOST="$2"; shift 2;;
        --port) PORT="$2"; shift 2;;
        --endpoint) ENDPOINT="$2"; shift 2;;
        --pip-index) PIP_INDEX="$2"; shift 2;;
        --no-xet) NO_XET=1; shift;;
        --no-start) START=0; shift;;
        --no-cal) WITH_CAL=0; shift;;
        --bare) BARE=1; shift;;
        --verify) VERIFY_ALL=1; shift;;
        -h|--help) usage; exit 0;;
        *) echo "unknown argument: $1 (see --help)" >&2; exit 2;;
    esac
done

MODEL="$DIR/model"
LOGS="$DIR/logs"
PIDF="$DIR/server.pid"
INFOF="$DIR/server.info"
EXTRA_FLAGS=()
[ "$BARE" = 1 ] && EXTRA_FLAGS+=(--zchain off)
[ "$BARE" = 0 ] && [ "$WITH_CAL" = 0 ] && EXTRA_FLAGS+=(--posttrain-cal off)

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
alive() { [ -s "$PIDF" ] && kill -0 "$(cat "$PIDF")" 2>/dev/null; }

detect_platform() {
    local os arch
    os=$(uname -s)
    arch=$(uname -m)
    case "$os/$arch" in
        Darwin/arm64)
            PLAT="darwin-arm64"
            BIN_DIR="$MODEL/bin/darwin-arm64"
            EXCLUDE_ARGS=(--exclude "bin/ds4" --exclude "bin/ds4-server")
            ;;
        Linux/aarch64)
            PLAT="linux-aarch64"
            BIN_DIR="$MODEL/bin"
            EXCLUDE_ARGS=(--exclude "bin/darwin-arm64/*")
            ;;
        *)
            if [ "$CMD" = "download" ] || [ "$CMD" = "probe" ]; then
                PLAT="${os}/${arch}"
                BIN_DIR="$MODEL/bin"
                EXCLUDE_ARGS=()
            else
                die "unsupported platform ${os}/${arch}; prebuilt binaries support macOS Apple Silicon (Darwin/arm64) and DGX Spark (Linux/aarch64). Build from source: git clone https://github.com/fodelf/YoungAi.git && make"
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
        [ "$total_mb" -ge 15000 ] || die "only ${total_mb} MB unified memory; Qwen4-35B-A3B-1bit needs >= 16 GiB Apple Silicon"
        chip=$(sysctl -n machdep.cpu.brand_string 2>/dev/null || echo "Apple Silicon")
        say "machine ok: $chip, ${total_mb} MB unified memory (Metal + SSD PLE)"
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
        [ "$total" -ge 24000 ] || die "only ${total} MB system memory; >= 24 GB required"
        say "machine ok: $gpu, CUDA 13 runtime, ${total} MB unified memory"
    fi
}

ensure_hf() {
    if command -v hf >/dev/null 2>&1; then HF=hf; return; fi
    HF="$DIR/.hfenv/bin/hf"
    [ -x "$HF" ] && return
    say "installing Hugging Face CLI into $DIR/.hfenv"
    mkdir -p "$DIR"
    python3 -m venv "$DIR/.hfenv" || die "python3 venv failed (install python3-venv if missing)"
    "$DIR/.hfenv/bin/pip" install -q ${PIP_INDEX:+-i "$PIP_INDEX"} -U "huggingface_hub[hf_xet]" \
        || die "pip install huggingface_hub failed (try --pip-index https://pypi.tuna.tsinghua.edu.cn/simple)"
}

check_disk() {
    local need=0 free
    [ "$(fsize "$MODEL/$GGUF")" = "$GGUF_BYTES" ] || need=$((need + GGUF_BYTES))
    [ "$(fsize "$MODEL/$PLE")" = "$PLE_BYTES" ] || need=$((need + PLE_BYTES))
    [ "$(fsize "$MODEL/$VIS")" = "$VIS_BYTES" ] || need=$((need + VIS_BYTES))
    [ -x "$BIN_DIR/ds4-server" ] || need=$((need + 250000000))
    mkdir -p "$DIR"
    free=$(( $(df -Pk "$DIR" | awk 'NR==2{print $4}') * 1024 ))
    [ "$free" -gt $((need + 1000000000)) ] || die "need $((need / 1000000000)) GB more free space in $DIR, only $((free / 1000000000)) GB available (use --dir elsewhere)"
    say "disk ok: $((need / 1000000000)) GB remaining to download, $((free / 1000000000)) GB free"
}

download() {
    detect_platform
    [ -n "$ENDPOINT" ] && export HF_ENDPOINT="$ENDPOINT"
    [ "$NO_XET" = 1 ] && export HF_HUB_DISABLE_XET=1
    mkdir -p "$MODEL"
    if [ -z "$ENDPOINT" ] && [ -z "${HF_ENDPOINT:-}" ]; then
        if ! curl -sf -m 6 -o /dev/null "https://huggingface.co/api/models/$REPO" && \
           curl -sf -m 10 -o /dev/null "https://hf-mirror.com/api/models/$REPO"; then
            export HF_ENDPOINT="https://hf-mirror.com"
            say "huggingface.co unreachable, auto-switching to https://hf-mirror.com"
        fi
    fi
    local ep="${HF_ENDPOINT:-https://huggingface.co}"
    if [ "$ep" != "https://huggingface.co" ] && [ -z "${HF_HUB_DISABLE_XET:-}" ]; then
        export HF_HUB_DISABLE_XET=1
    fi
    curl -sf -m 15 -o /dev/null "$ep/api/models/$REPO" \
        || die "cannot reach $ep within 15s (network/proxy issue? try --endpoint https://hf-mirror.com)"
    export PYTHONUNBUFFERED=1 HF_HUB_DISABLE_PROGRESS_BARS=0 TQDM_POSITION=-1 TQDM_MININTERVAL=2
    say "downloading $REPO ($PLAT) → $MODEL (sidecars & binaries)"
    "$HF" download "$REPO" --local-dir "$MODEL" "${EXCLUDE_ARGS[@]}" --exclude "$GGUF" --exclude "$PLE" --exclude "$VIS" \
        || die "download failed; run the same command again to resume"
    [ -s "$MODEL/SHA256SUMS" ] || die "SHA256SUMS missing from download"
    curl_resume "$GGUF" "$MODEL/$GGUF" "$GGUF_BYTES"
    curl_resume "$PLE" "$MODEL/$PLE" "$PLE_BYTES"
    curl_resume "$VIS" "$MODEL/$VIS" "$VIS_BYTES"
    chmod +x "$BIN_DIR/ds4" "$BIN_DIR/ds4-server"
    if [ "$PLAT" = "darwin-arm64" ] && command -v xattr >/dev/null 2>&1; then
        xattr -dr com.apple.quarantine "$BIN_DIR" 2>/dev/null || true
    fi
}

curl_resume() {
    local rel="$1" dest="$2" expected="$3"
    if [ "$(fsize "$dest")" = "$expected" ]; then
        say "$rel already present ($(awk -v b="$expected" 'BEGIN{printf "%.2f GB", b/1e9}'))"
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
    local url="${ep%/}/${REPO}/resolve/main/${rel}"
    local auth_args=()
    [ -n "${HF_TOKEN:-}" ] && auth_args=(-H "Authorization: Bearer ${HF_TOKEN}")
    if [ "$cur" -gt 0 ]; then
        say "resuming $rel from $(awk -v c="$cur" -v e="$expected" 'BEGIN{printf "%.2f / %.2f GB (%.1f%%)", c/1e9, e/1e9, 100.0*c/e}')"
    else
        say "downloading $rel ($(awk -v e="$expected" 'BEGIN{printf "%.2f GB", e/1e9}'))"
    fi
    local attempt=1 cpid="" ppid="" stop=0
    trap 'stop=1; [ -n "$ppid" ] && kill "$ppid" 2>/dev/null || true; [ -n "$cpid" ] && kill "$cpid" 2>/dev/null || true; trap - INT TERM; return 143 2>/dev/null || exit 143' INT TERM
    while [ "$attempt" -le 8 ]; do
        [ "$stop" = 1 ] && { trap - INT TERM; return 143; }
        curl -fL -sS --connect-timeout 20 --speed-limit 10240 --speed-time 30 -C - \
            ${auth_args[@]+"${auth_args[@]}"} -o "$tmp" "$url" &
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
        [ "$stop" = 1 ] && { trap - INT TERM; return 143; }
        if [ "$rc" -eq 0 ] && [ "$(fsize "$tmp")" = "$expected" ]; then
            mv -f "$tmp" "$dest"
            trap - INT TERM
            say "completed $rel ($(awk -v e="$expected" 'BEGIN{printf "%.2f GB", e/1e9}'))"
            return 0
        fi
        cur=$(fsize "$tmp")
        if [ "$cur" -gt "$expected" ]; then
            rm -f "$tmp"
        elif [ "$cur" -eq "$expected" ]; then
            mv -f "$tmp" "$dest"
            trap - INT TERM
            return 0
        fi
        say "transfer interrupted ($rel, retry $attempt/8 from $(awk -v c="$cur" 'BEGIN{printf "%.1f MB", c/1e6}'))..."
        attempt=$((attempt + 1))
        sleep 3
    done
    trap - INT TERM
    die "download of $rel failed after 8 attempts; rerun to resume from $(awk -v c="$(fsize "$tmp")" 'BEGIN{printf "%.1f MB", c/1e6}')"
}

check_sha_entry() {
    local rel="$1" file="$2" want got
    [ -s "$MODEL/SHA256SUMS" ] || return 0
    want=$(awk -v f="$rel" '$2 == f {print $1}' "$MODEL/SHA256SUMS")
    [ -n "$want" ] || return 0
    got=$(sha256 "$file")
    [ "$got" = "$want" ] || die "SHA-256 mismatch for $rel (got $got, expected $want)"
}

verify_files() {
    detect_platform
    [ "$(fsize "$MODEL/$GGUF")" = "$GGUF_BYTES" ] || die "$MODEL/$GGUF missing or wrong size ($(fsize "$MODEL/$GGUF") != $GGUF_BYTES)"
    [ "$(fsize "$MODEL/$PLE")" = "$PLE_BYTES" ] || die "$MODEL/$PLE missing or wrong size ($(fsize "$MODEL/$PLE") != $PLE_BYTES)"
    [ "$(fsize "$MODEL/$VIS")" = "$VIS_BYTES" ] || die "$MODEL/$VIS missing or wrong size ($(fsize "$MODEL/$VIS") != $VIS_BYTES)"
    [ -d "$MODEL/$RS_DIR" ] && ls "$MODEL/$RS_DIR"/gr_L*.bin >/dev/null 2>&1 || die "missing restoration sidecar $MODEL/$RS_DIR"
    [ -d "$MODEL/$CAL_DIR" ] || say "note: optional calibration overlay $MODEL/$CAL_DIR not found"
    [ -x "$BIN_DIR/ds4" ] && [ -x "$BIN_DIR/ds4-server" ] || die "missing executables under $BIN_DIR"
    if [ "$PLAT" = "darwin-arm64" ]; then
        [ -s "$MODEL/metal/qwen4.metal" ] && [ -s "$MODEL/metal/qwen4_vision.metal" ] || die "missing Metal kernels under $MODEL/metal/"
        check_sha_entry "bin/darwin-arm64/ds4" "$BIN_DIR/ds4"
        check_sha_entry "bin/darwin-arm64/ds4-server" "$BIN_DIR/ds4-server"
    else
        check_sha_entry "bin/ds4" "$BIN_DIR/ds4"
        check_sha_entry "bin/ds4-server" "$BIN_DIR/ds4-server"
    fi
    if [ "$VERIFY_ALL" = 1 ]; then
        say "verifying full SHA-256 for GGUF, PLE, and vision sidecar (may take ~35s)..."
        check_sha_entry "$GGUF" "$MODEL/$GGUF"
        check_sha_entry "$PLE" "$MODEL/$PLE"
        check_sha_entry "$VIS" "$MODEL/$VIS"
    fi
    say "verified binaries, model, PLE table, vision sidecar, and plug-in sidecars"
}

start() {
    alive && { say "already running (pid $(cat "$PIDF"), $(cat "$INFOF" 2>/dev/null)); stop it first to restart"; return; }
    verify_files
    mkdir -p "$LOGS"
    say "starting ds4-server ($PLAT) on $HOST:$PORT (log: $LOGS/server.log)"
    nohup "$BIN_DIR/ds4-server" -m "$MODEL/$GGUF" ${EXTRA_FLAGS[@]+"${EXTRA_FLAGS[@]}"} --host "$HOST" --port "$PORT" \
        >"$LOGS/server.log" 2>&1 </dev/null &
    echo $! >"$PIDF"
    echo "$PLAT on $HOST:$PORT" >"$INFOF"
    local i out probe_host="$HOST"
    [ "$HOST" = "0.0.0.0" ] || [ "$HOST" = "::" ] && probe_host="127.0.0.1"
    for i in $(seq 1 90); do
        curl -sf -m 3 "http://$probe_host:$PORT/v1/models" >/dev/null && break
        alive || { tail -20 "$LOGS/server.log" >&2; rm -f "$PIDF" "$INFOF"; die "ds4-server exited during startup (see $LOGS/server.log)"; }
        sleep 2
    done
    curl -sf -m 3 "http://$probe_host:$PORT/v1/models" >/dev/null \
        || { stop; die "ds4-server did not become ready within 180s (see $LOGS/server.log)"; }
    say "server ready; running 1-line smoke test..."
    out=$(curl -sS -m 120 "http://$probe_host:$PORT/v1/chat/completions" -H 'Content-Type: application/json' \
        -d '{"model":"qwen4","temperature":0,"max_tokens":32,"messages":[{"role":"user","content":"Reply in one short sentence: what is 2+2?"}]}') \
        || { stop; die "smoke request failed"; }
    printf '%s' "$out" | grep -q '"choices"' || { echo "$out" | head -c 400 >&2; stop; die "smoke request returned no choices"; }
    say "smoke ok ($(printf '%s' "$out" | python3 -c 'import json,sys; d=json.load(sys.stdin); print(d["choices"][0]["message"]["content"].strip()[:120])' 2>/dev/null || echo 'response received'))"
    say "API endpoint: http://$HOST:$PORT/v1  (OpenAI /v1/chat/completions · Anthropic /v1/messages)"
    say "chat CLI:     bash install.sh chat --dir $DIR"
    say "stop server:  bash install.sh stop --dir $DIR"
}

stop() {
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
    rm -f "$PIDF" "$INFOF"
}

status() {
    if alive; then
        say "running (pid $(cat "$PIDF")): $(cat "$INFOF" 2>/dev/null)"
    else
        say "not running"
    fi
    say "memory available: $(avail_mb) MB"
}

chat() {
    verify_files
    exec "$BIN_DIR/ds4" -m "$MODEL/$GGUF" ${EXTRA_FLAGS[@]+"${EXTRA_FLAGS[@]}"} ${CHAT_ARGS[@]+"${CHAT_ARGS[@]}"}
}

incomplete_bytes() {
    [ -d "$1" ] || { echo 0; return; }
    find "$1" \( -name '*._____temp' -o -name '*.tmp' -o -name '*.incomplete' \) -type f 2>/dev/null | while read -r f; do fsize_disk "$f"; done | awk '{s += $1} END {print s + 0}'
}

probe() {
    local inc g_have p_have v_have sc_have=0 add
    echo "repo $REPO"
    echo "base $BASE_REPO"
    inc=$(incomplete_bytes "$MODEL")
    if [ "$(fsize "$MODEL/$GGUF")" = "$GGUF_BYTES" ]; then g_have=$GGUF_BYTES
    else g_have=$(fsize "$MODEL/$GGUF.partdownload"); fi
    if [ "$(fsize "$MODEL/$PLE")" = "$PLE_BYTES" ]; then p_have=$PLE_BYTES
    else p_have=$(fsize "$MODEL/$PLE.partdownload"); fi
    if [ "$(fsize "$MODEL/$VIS")" = "$VIS_BYTES" ]; then v_have=$VIS_BYTES
    else v_have=$(fsize "$MODEL/$VIS.partdownload"); fi
    if [ "$inc" -gt 0 ] && [ "$g_have" -lt "$GGUF_BYTES" ]; then
        add=$((GGUF_BYTES - g_have)); [ "$inc" -lt "$add" ] && add=$inc
        g_have=$((g_have + add)); inc=$((inc - add))
    fi
    if [ "$inc" -gt 0 ] && [ "$p_have" -lt "$PLE_BYTES" ]; then
        add=$((PLE_BYTES - p_have)); [ "$inc" -lt "$add" ] && add=$inc
        p_have=$((p_have + add)); inc=$((inc - add))
    fi
    if [ "$inc" -gt 0 ] && [ "$v_have" -lt "$VIS_BYTES" ]; then
        add=$((VIS_BYTES - v_have)); [ "$inc" -lt "$add" ] && add=$inc
        v_have=$((v_have + add)); inc=$((inc - add))
    fi
    [ "$g_have" -gt "$GGUF_BYTES" ] && g_have=$GGUF_BYTES
    [ "$p_have" -gt "$PLE_BYTES" ] && p_have=$PLE_BYTES
    [ "$v_have" -gt "$VIS_BYTES" ] && v_have=$VIS_BYTES
    echo "gguf $GGUF $GGUF_BYTES $g_have"
    echo "engram $PLE_BYTES $p_have"
    echo "vision $VIS $VIS_BYTES $v_have"
    [ -d "$MODEL/$RS_DIR" ] && ls "$MODEL/$RS_DIR"/gr_L*.bin >/dev/null 2>&1 && sc_have=1
    echo "sidecar restore $RS_DIR $sc_have"
}

case "$CMD" in
    download) detect_platform; ensure_hf; check_disk; download; verify_files; say "downloaded into $DIR";;
    probe)    probe;;
    install)  preflight; ensure_hf; check_disk; download; verify_files
              say "installed in $DIR"
              [ "$START" = 1 ] && start;;
    start)    preflight; start;;
    stop)     stop;;
    status)   status;;
    chat)     preflight; chat;;
esac
