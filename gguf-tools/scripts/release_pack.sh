#!/bin/bash
# release_pack.sh — 打 GitHub Release 的便携包 (young-<os>-<arch>-<date>.tar.gz)。
#
# 用法: bash gguf-tools/scripts/release_pack.sh [--with-teacher] [输出目录, 默认 <仓库>/dist]
set -euo pipefail
WITH_TEACHER=0
[ "${1:-}" = "--with-teacher" ] && { WITH_TEACHER=1; shift; }
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"; cd "$ROOT"
OUT="${1:-$ROOT/dist}"
mkdir -p "$OUT"
NAME="young-$(uname -s | tr '[:upper:]' '[:lower:]')-$(uname -m)-$(date +%Y%m%d)"

FILES=(ds4-server ds4-train young ds4
       web/*.html web/*.jpg web/*.png web/*.ico web/manifest.webmanifest web/sw.js
       LICENSE LICENSE-DeepSeek README.md README.zh-CN.md
       gguf-tools/scripts/hf_install.sh gguf-tools/scripts/qwen4_install.sh skills)
[ -e ds4-seg ] && FILES+=(ds4-seg)
[ "$(uname -s)" = Darwin ] && FILES+=(metal/*.metal)
for opt in gguf-tools/bench/anchor_metrics gguf-tools/data/posttrain/hold.jsonl gguf/go-onebit/g7/wt2.ids; do
    [ -e "$opt" ] && FILES+=("$opt")
done
if [ "$WITH_TEACHER" = 1 ]; then
    BASE=$(sed -n 's/^BASE_REPO="[^/]*\/\([^"]*\)".*/\1/p' gguf-tools/scripts/hf_install.sh || true)
    TEACHER="gguf/v41judge/teacher_g7_wt2_n512_${BASE}.bin"
    [ -n "$BASE" ] && [ -s "$TEACHER" ] || { echo "缺教师锚 $TEACHER"; exit 1; }
    FILES+=("$TEACHER")
fi

for f in "${FILES[@]}"; do
    [ -e "$f" ] || { echo "缺 $f (请先编译对应平台二进制)"; exit 1; }
done
if command -v ldd >/dev/null; then
    bins=(ds4-server ds4-train young ds4)
    [ -e ds4-seg ] && bins+=(ds4-seg)
    miss=$(ldd "${bins[@]}" | grep "not found" || true)
    [ -z "$miss" ] || { echo "缺动态库:"; echo "$miss"; exit 1; }
fi

STAGE="$OUT/$NAME"
rm -rf "$STAGE"; mkdir -p "$STAGE"
for f in "${FILES[@]}"; do mkdir -p "$STAGE/$(dirname "$f")"; cp -a "$f" "$STAGE/$f"; done
tar -C "$OUT" -czf "$OUT/$NAME.tar.gz" "$NAME"
if command -v sha256sum >/dev/null; then (cd "$OUT" && sha256sum "$NAME.tar.gz" > "$NAME.tar.gz.sha256")
else (cd "$OUT" && shasum -a 256 "$NAME.tar.gz" > "$NAME.tar.gz.sha256"); fi
rm -rf "$STAGE"
echo "包: $OUT/$NAME.tar.gz ($(du -h "$OUT/$NAME.tar.gz" | cut -f1))"
echo "校验: $(cat "$OUT/$NAME.tar.gz.sha256")"
