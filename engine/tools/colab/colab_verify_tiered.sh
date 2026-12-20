#!/usr/bin/env bash
# colab_verify_tiered.sh — Google Colab / Linux CUDA 一键验证 Strata 三级动态分层加载(VRAM + RAM + SSD)
#
# 用法:
#   bash engine/tools/colab/colab_verify_tiered.sh                 # 默认: 全套 DP 单测 + Mini V4.1 四模态逐字节对拍 + Server /metrics 验证(T4/L4/A100 通用, ~2 分钟)
#   bash engine/tools/colab/colab_verify_tiered.sh --full-model    # 进阶: 追加流式下载拼接 113.6 GB YoungAi-DeepSeek-V4.1-Flash-1017 真模型并实测推理(需 L4 High-RAM + >=122G 空闲盘)
#   bash engine/tools/colab/colab_verify_tiered.sh --full-model /content/model_dir

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

RUN_FULL=0
FORCE_REBUILD=0
FULL_DIR="/content/ds4_v41_full"
while [[ $# -gt 0 ]]; do
    case "$1" in
        --rebuild)
            FORCE_REBUILD=1
            shift
            ;;
        --full-model)
            RUN_FULL=1
            if [[ $# -gt 1 && "${2:-}" != --* ]]; then
                FULL_DIR="$2"
                shift 2
            else
                shift
            fi
            ;;
        *)
            echo "Unknown option: $1" >&2
            exit 2
            ;;
    esac
done

echo "=================================================================="
echo "[1/5] 硬件环境探测 (GPU / 内存 / 磁盘 / CUDA)"
echo "=================================================================="
nvidia-smi --query-gpu=name,compute_cap,memory.total,memory.free --format=csv
free -h || head -n 5 /proc/meminfo
df -h .
if command -v nvcc >/dev/null 2>&1; then
    nvcc --version | tail -n 4
else
    echo "nvcc: not installed (OK when using prebuilt binaries)"
fi

echo ""
echo "=================================================================="
if [[ "$FORCE_REBUILD" -eq 0 && -x ./build/bin/young-cli && -x ./build/bin/young-server && -x ./build/tests/young_test && -x ./build/tools/engram_pack_fp4 && -x ./build/tools/gen_mini_v41_gguf ]]; then
    echo "[2/5] 检测到预构建 CUDA 二进制，跳过编译直接运行!"
    echo "=================================================================="
else
    echo "[2/5] 编译 CUDA 引擎、测试套件与辅助工具 (CUDA_ARCH=native)"
    echo "=================================================================="
    NPROC="$(nproc 2>/dev/null || echo 4)"
    make -j"$NPROC" young-cli young-server build/tests/young_test engram-pack-fp4 gen-mini-v41 CUDA_ARCH=native
fi

echo ""
echo "=================================================================="
echo "[3/5] 门禁 1: 运行二维动态规划器(Spark 128G / 24G+128G / 24G+64G+250G / Colab L4)与 DSE4 单测"
echo "=================================================================="
./build/tests/young_test --tier-plan --engine-units --server

echo ""
echo "=================================================================="
echo "[4/5] 门禁 2: Mini V4.1 真核四模态逐字节对拍 (全常驻 vs 双层零读盘 vs 三层 SSD 直读 vs DSE4 紧凑 Engram)"
echo "=================================================================="
WORK_DIR="$(mktemp -d /tmp/ds4_colab_tier.XXXXXX)"
trap 'rm -rf "$WORK_DIR"' EXIT

./build/tools/gen_mini_v41_gguf "$WORK_DIR"
mkdir -p "$WORK_DIR/eng4"
./build/tools/engram_pack_fp4 "$WORK_DIR/engram_0.safetensors" 4096 1052672 4096 256 "$WORK_DIR/eng4/engram_0.engram4"
./build/tools/engram_pack_fp4 "$WORK_DIR/engram_1.safetensors" 4096 1052672 4096 256 "$WORK_DIR/eng4/engram_1.engram4"

PROMPT="DeepSeek V4.1 Strata three-tier dynamic programming cache verification across prefill and decode steps!"

echo "--- (A) 全显存常驻基线 (--tier-mode resident, 对标 Spark / 大显存快路) ---"
./build/bin/young-cli -m "$WORK_DIR/mini_v41.gguf" --engram-dir "$WORK_DIR" \
    --tier-mode resident -p "$PROMPT" --temp 0 -n 32 > "$WORK_DIR/out_resident.txt"

echo "--- (B) 显存 + 内存双层模式 (内存充足 ⇒ SSD 层数=0, 零盘读) ---"
./build/bin/young-cli -m "$WORK_DIR/mini_v41.gguf" --engram-dir "$WORK_DIR" \
    --tier-mode tiered --vram-budget-mb 256 --ram-budget-mb 512 --expert-cache-mb 6 \
    -p "$PROMPT" --temp 0 -n 32 > "$WORK_DIR/out_2tier_ram.txt" 2> "$WORK_DIR/err_2tier.log"
grep -E "\[分层规划\]|\[tier\]" "$WORK_DIR/err_2tier.log" || true
if ! grep -q "TIERED-VRAM+RAM" "$WORK_DIR/err_2tier.log"; then
    echo "FAIL: 内存充足时未命中 TIERED-VRAM+RAM 零读盘规划!" >&2
    cat "$WORK_DIR/err_2tier.log" >&2
    exit 1
fi

echo "--- (C) 显存 + 内存 + SSD 三层按需直读 (触发预填多子批周转 + Clock-LFU 淘汰 + O_DIRECT/pread) ---"
./build/bin/young-cli -m "$WORK_DIR/mini_v41.gguf" --engram-dir "$WORK_DIR" \
    --tier-mode tiered --vram-budget-mb 256 --ram-budget-mb 16 --expert-cache-mb 4 \
    -p "$PROMPT" --temp 0 -n 32 > "$WORK_DIR/out_3tier_ssd.txt" 2> "$WORK_DIR/err_3tier.log"
grep -E "\[分层规划\]|\[tier\]" "$WORK_DIR/err_3tier.log" || true
if ! grep -q "TIERED-3LEVEL" "$WORK_DIR/err_3tier.log"; then
    echo "FAIL: 低内存预算下未命中 TIERED-3LEVEL 三层规划!" >&2
    cat "$WORK_DIR/err_3tier.log" >&2
    exit 1
fi

echo "--- (D) 三层按需直读 + DSE4 紧凑 FP4 Engram (.engram4 自动发现与无损查表展开) ---"
./build/bin/young-cli -m "$WORK_DIR/mini_v41.gguf" --engram-dir "$WORK_DIR/eng4" \
    --tier-mode tiered --vram-budget-mb 256 --ram-budget-mb 16 --expert-cache-mb 4 \
    -p "$PROMPT" --temp 0 -n 32 > "$WORK_DIR/out_3tier_dse4.txt" 2> "$WORK_DIR/err_dse4.log"
grep -E "自动命中紧凑 FP4|\[分层规划\]" "$WORK_DIR/err_dse4.log" || true

cmp -s "$WORK_DIR/out_resident.txt" "$WORK_DIR/out_2tier_ram.txt" || { echo "FAIL: Resident vs 2-Tier(VRAM+RAM) 输出不一致!" >&2; exit 1; }
cmp -s "$WORK_DIR/out_resident.txt" "$WORK_DIR/out_3tier_ssd.txt" || { echo "FAIL: Resident vs 3-Tier(VRAM+RAM+SSD) 输出不一致!" >&2; exit 1; }
cmp -s "$WORK_DIR/out_resident.txt" "$WORK_DIR/out_3tier_dse4.txt" || { echo "FAIL: Resident vs 3-Tier+DSE4 输出不一致!" >&2; exit 1; }
echo "PASS: 四种驻留模态输出 100% 逐字节全等 (cmp 0-diff)!"

echo "--- (E) ds4-server /v1/chat/completions 与 /metrics 实时分层命中率遥测验证 ---"
PORT=18089
./build/bin/young-server -m "$WORK_DIR/mini_v41.gguf" --engram-dir "$WORK_DIR/eng4" \
    --tier-mode tiered --vram-budget-mb 256 --ram-budget-mb 16 --expert-cache-mb 4 \
    --host 127.0.0.1 --port "$PORT" > "$WORK_DIR/srv.log" 2>&1 &
SRV_PID=$!
cleanup_srv() { kill "$SRV_PID" 2>/dev/null || true; wait "$SRV_PID" 2>/dev/null || true; }
trap 'cleanup_srv; rm -rf "$WORK_DIR"' EXIT

for _ in $(seq 1 30); do
    if curl -fsS "http://127.0.0.1:$PORT/health" >/dev/null 2>&1 || curl -fsS "http://127.0.0.1:$PORT/metrics" >/dev/null 2>&1; then
        break
    fi
    sleep 0.5
done

curl -fsS "http://127.0.0.1:$PORT/v1/chat/completions" \
    -H "Content-Type: application/json" \
    -d '{"model":"ds4","messages":[{"role":"user","content":"Hello tiered cache"}],"temperature":0,"max_tokens":12}' \
    > "$WORK_DIR/chat_resp.json"
METRICS_JSON="$(curl -fsS "http://127.0.0.1:$PORT/metrics")"
echo "Server /metrics 摘要: $METRICS_JSON" | head -c 320; echo ""
cleanup_srv
trap 'rm -rf "$WORK_DIR"' EXIT
echo "PASS: ds4-server 三层加载在线推理与遥测接口验证通过!"

if [[ "$RUN_FULL" -eq 0 ]]; then
    echo ""
    echo "=================================================================="
    echo "[5/5] 全部自动化验证通过! (如需在 L4 High-RAM 上流式拉取 113.6G 真模型实测, 请加 --full-model)"
    echo "=================================================================="
    exit 0
fi

echo ""
echo "=================================================================="
echo "[5/5] 进阶实测: 流式拉取并运行 113.6 GB wenzhouwu/YoungAi-DeepSeek-V4.1-Flash-1017 真模型"
echo "=================================================================="
mkdir -p "$FULL_DIR"
AVAIL_KB="$(df -Pk "$FULL_DIR" | awk 'NR==2 {print $4}')"
AVAIL_GB=$((AVAIL_KB / 1024 / 1024))
MODEL_GGUF="$FULL_DIR/ds4v41.gguf"

if [[ ! -f "$MODEL_GGUF" ]]; then
    if [[ "$AVAIL_GB" -lt 122 ]]; then
        echo "ERROR: 目标目录 $FULL_DIR 可用空间仅 ${AVAIL_GB} GiB (< 122 GiB), 装不下 113.6 GB GGUF + 单分片缓冲。" >&2
        exit 1
    fi
    HF_BASE="${HF_ENDPOINT:-https://huggingface.co}/wenzhouwu/YoungAi-DeepSeek-V4.1-Flash-1017/resolve/main"
    PART_TMP="$FULL_DIR/shard.part"
    : > "$MODEL_GGUF.building"
    for idx in $(seq -w 1 40); do
        SHARD="DeepSeek-V4.1-Flash-1017-vq8sh14-q4k-mtpnative.gguf.part${idx}-of-40"
        echo "[流式拼装 $idx/40] 下载 $SHARD (峰值额外占盘仅 2.84 GB)..."
        curl -fL --retry 5 --retry-delay 3 -o "$PART_TMP" "$HF_BASE/$SHARD"
        cat "$PART_TMP" >> "$MODEL_GGUF.building"
        rm -f "$PART_TMP"
    done
    mv "$MODEL_GGUF.building" "$MODEL_GGUF"
fi

ls -lh "$MODEL_GGUF"

echo "--- 启动自动硬件探测动态规划 (--tier-mode auto --v41-no-engram) ---"
./build/bin/young-cli -m "$MODEL_GGUF" --v41-no-engram --tier-mode auto \
    -p "请用三句话简明解释：为什么按专家粒度的显存-内存-SSD三级缓存能让百亿总参数的MoE大模型在24G显存机器上高效运行？" \
    --temp 0 -n 64
