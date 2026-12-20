#!/bin/bash
# phone_fetch_rootfs.sh — 把云手机的 Android 根文件系统(redroid 镜像的那一层)从 Docker Hub 拉到 gguf/phone/, 不装 docker(10-13)。
#
# 怎么用:  client/sandbox/scripts/phone_fetch_rootfs.sh            # 在能上 Docker Hub 的机器上跑(spark 直连/经 mihomo 都到不了 registry, 10-13 实测; Mac 可以)
#          client/sandbox/scripts/phone_fetch_rootfs.sh push       # 拉完顺手 scp 到 spark:~/ds4-main/gguf/phone/
# 产物:    gguf/phone/layer.tar.gz   (镜像唯一的一层, 640 MB gzip; sha256 与清单里的 digest 对过才落盘)
#          gguf/phone/image.json     (镜像配置: 入口是 "/init qemu=1 androidboot.hardware=redroid", 运行时照它拼参数)
#          gguf/phone/manifest.json  (arm64 清单, 留作溯源)
# 之后:    spark 上 sudo client/sandbox/scripts/phone_prepare_linux.sh 把这一层解进 gguf/phone/rootfs/(要 root: 文件属主/能力 xattr 必须原样)。
# 为什么走 registry 协议而不 docker pull: 用户 10-13 定"安装 docker 我就不允许"; 一层 tar 本来就是 registry 上的一个 blob, curl 就够。
# 出错会怎样: 没网/被墙 → 第一步拿 token 就卡住(默认 60 s 超时报错); sha256 对不上 → 删掉重拉, 不留半截文件。
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT="$ROOT/gguf/phone"
PUSH=0
for arg in "$@"; do
    if [ "$arg" = "push" ]; then PUSH=1
    elif [ -n "$arg" ]; then OUT="$arg"; fi
done
IMAGE="redroid/redroid"
TAG="13.0.0_64only-latest"   # 13: 新内核没有 ashmem(5.18 起删), 镜像要 ≥12 才能靠 memfd; 64only 省一份 32 位 zygote
case "$(uname -m)" in
    aarch64|arm64) ARCH="arm64" ;;
    x86_64|amd64)  ARCH="amd64" ;;
    *) ARCH="arm64" ;;
esac
mkdir -p "$OUT" || exit 1

sha256_file() {
    if command -v sha256sum >/dev/null 2>&1; then sha256sum "$1" | cut -d' ' -f1
    else shasum -a 256 "$1" | cut -d' ' -f1; fi
}

jexpr() {
    local py="$1" jqf="$2"
    if command -v python3 >/dev/null 2>&1; then
        python3 -c "import json,sys; d=json.load(sys.stdin); $py"
    else
        jq -r "$jqf"
    fi
}

pick_registry() {
    local try_regs=("https://registry-1.docker.io" "https://docker.m.daocloud.io")
    for base in "${try_regs[@]}"; do
        if [ "$base" = "https://registry-1.docker.io" ]; then
            TOK="$(curl -sf -m 20 "https://auth.docker.io/token?service=registry.docker.io&scope=repository:$IMAGE:pull" 2>/dev/null | jexpr 'print(d.get("token",""))' '.token' 2>/dev/null || true)"
            if [ -n "$TOK" ] && [ "$TOK" != "null" ]; then
                REG="$base/v2/$IMAGE"
                H="Authorization: Bearer $TOK"
                return 0
            fi
        else
            local hdr realm svc
            hdr="$(curl -sI -m 15 "$base/v2/" 2>/dev/null | grep -i '^www-authenticate:' || true)"
            realm="$(echo "$hdr" | sed -nE 's/.*realm="([^"]+)".*/\1/p')"
            svc="$(echo "$hdr" | sed -nE 's/.*service="([^"]+)".*/\1/p')"
            if [ -n "$realm" ]; then
                TOK="$(curl -sf -m 20 "${realm}?service=${svc}&scope=repository:$IMAGE:pull" 2>/dev/null | jexpr 'print(d.get("token",""))' '.token' 2>/dev/null || true)"
                if [ -n "$TOK" ] && [ "$TOK" != "null" ]; then
                    REG="$base/v2/$IMAGE"
                    H="Authorization: Bearer $TOK"
                    return 0
                fi
            elif curl -sf -m 15 "$base/v2/$IMAGE/manifests/$TAG" >/dev/null 2>&1; then
                REG="$base/v2/$IMAGE"
                H="X-Mirror: 1"
                return 0
            fi
        fi
    done
    return 1
}

REG=""
H=""
pick_registry || { echo "拿不到云手机镜像源的 pull token(网络不通?)"; exit 1; }

# 多架构索引 → 本架构的清单 → 配置 + 层
IDX="$(curl -sfL -m 60 -H "$H" -H "Accept: application/vnd.oci.image.index.v1+json, application/vnd.docker.distribution.manifest.list.v2+json" "$REG/manifests/$TAG")" || { echo "拿不到镜像索引"; exit 1; }
MDIG="$(printf '%s' "$IDX" | jexpr "print(next((m['digest'] for m in d.get('manifests',[]) if m.get('platform',{}).get('architecture')=='$ARCH' and m.get('platform',{}).get('os')=='linux'),''))" ".manifests[] | select(.platform.architecture==\"$ARCH\" and .platform.os==\"linux\") | .digest")"
[ -n "$MDIG" ] || { echo "索引里没有 $ARCH"; exit 1; }
curl -sfL -m 60 -H "$H" -H "Accept: application/vnd.oci.image.manifest.v1+json, application/vnd.docker.distribution.manifest.v2+json" "$REG/manifests/$MDIG" > "$OUT/manifest.json" || { echo "拿不到清单"; exit 1; }
NL="$(jexpr 'print(len(d.get("layers",[])))' '.layers | length' < "$OUT/manifest.json")"
[ "$NL" = 1 ] || { echo "镜像有 $NL 层, 本脚本只处理 1 层的 redroid"; exit 1; }
CDIG="$(jexpr 'print(d["config"]["digest"])' '.config.digest' < "$OUT/manifest.json")"
LDIG="$(jexpr 'print(d["layers"][0]["digest"])' '.layers[0].digest' < "$OUT/manifest.json")"
LSZ="$(jexpr 'print(d["layers"][0]["size"])' '.layers[0].size' < "$OUT/manifest.json")"
curl -sfL -m 60 -H "$H" "$REG/blobs/$CDIG" > "$OUT/image.json" || { echo "拿不到镜像配置"; exit 1; }
echo "入口: $(jexpr 'import json as j; print(j.dumps(d.get("config",{}).get("Entrypoint")))' '.config.Entrypoint' < "$OUT/image.json")"

# 层: 已有且 sha256 对得上就不重拉
want="${LDIG#sha256:}"
have() { [ -f "$OUT/layer.tar.gz" ] && [ "$(sha256_file "$OUT/layer.tar.gz")" = "$want" ]; }
if have; then echo "layer.tar.gz 已在且校验通过"; else
    echo "下载云手机镜像 $LDIG ($((LSZ / 1048576)) MB) …"
    curl -fL -C - -m 3600 -H "$H" --progress-bar "$REG/blobs/$LDIG" -o "$OUT/layer.tar.gz.part" || \
        curl -fL -m 3600 -H "$H" --progress-bar "$REG/blobs/$LDIG" -o "$OUT/layer.tar.gz.part" || \
        { rm -f "$OUT/layer.tar.gz.part"; echo "下载失败"; exit 1; }
    mv "$OUT/layer.tar.gz.part" "$OUT/layer.tar.gz"
    have || { rm -f "$OUT/layer.tar.gz"; echo "sha256 对不上, 已删, 重跑"; exit 1; }
    echo "校验通过"
fi
echo "$LDIG" > "$OUT/layer.sha256"
ls -l "$OUT"

if [ "$PUSH" = 1 ]; then
    ssh spark 'mkdir -p ~/ds4-main/gguf/phone' && scp "$OUT/layer.tar.gz" "$OUT/layer.sha256" "$OUT/image.json" "$OUT/manifest.json" spark:ds4-main/gguf/phone/ && echo "已传到 spark:~/ds4-main/gguf/phone/"
fi
