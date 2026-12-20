#!/usr/bin/env bash
# pack_linux_deb.sh — 打包 Linux 原生可直接安装分发的 YoungAi-<ver>-linux-<arch>.deb (装到 /opt/young + /usr/bin/young + 菜单图标)。
# 用法: bash client/packaging/pack_linux_deb.sh <ver> [arm64|amd64] [out_dir]
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"; cd "$ROOT"
BIN="$ROOT/build/bin"

VER="${1:-$(git describe --tags --abbrev=0 2>/dev/null || echo v0.6.0)}"
ARCH="${2:-}"
if [ -z "$ARCH" ]; then
    case "$(uname -m)" in
        aarch64|arm64) ARCH="arm64" ;;
        x86_64|amd64)  ARCH="amd64" ;;
        *) echo "不支持的架构: $(uname -m)" >&2; exit 1 ;;
    esac
fi
OUT="${3:-$ROOT/dist}"
mkdir -p "$OUT"

DEB_VER="${VER#v}"
DEB_NAME="YoungAi-${VER}-linux-${ARCH}.deb"
DEB_PATH="$OUT/$DEB_NAME"
WORK="$(mktemp -d "/tmp/young_deb_${ARCH}_XXXXXX")"
trap 'rm -rf "$WORK"' EXIT

REQ_BINS=(young young-studio)
OPT_BINS=(young-server young-cli young-seg young-phone)
for bin in "${REQ_BINS[@]}"; do
    [ -x "$BIN/$bin" ] || { echo "缺少可执行文件: $BIN/$bin" >&2; exit 1; }
done
PKG_BINS=("$BIN/young" "$BIN/young-studio")
for bin in "${OPT_BINS[@]}"; do
    [ -x "$BIN/$bin" ] && PKG_BINS+=("$BIN/$bin")
done
if command -v ldd >/dev/null; then
    miss="$(ldd "${PKG_BINS[@]}" 2>/dev/null | grep "not found" || true)"
    [ -z "$miss" ] || { echo "缺少动态库:"; echo "$miss"; exit 1; }
fi

STAGE="$WORK/pkg"
OPT="$STAGE/opt/young"
mkdir -p "$STAGE/DEBIAN" "$OPT/web" "$OPT/scripts" \
         "$STAGE/usr/bin" "$STAGE/usr/share/applications" \
         "$STAGE/usr/share/icons/hicolor/512x512/apps" \
         "$STAGE/usr/share/icons/hicolor/192x192/apps"

for bin in "${PKG_BINS[@]}"; do
    bn="$(basename "$bin")"
    cp "$bin" "$OPT/$bn"
    chmod 0755 "$OPT/$bn"
    command -v strip >/dev/null && strip --strip-debug "$OPT/$bn" 2>/dev/null || true
done

cp client/web/*.html client/web/*.jpg client/web/*.png client/web/manifest.webmanifest client/web/sw.js "$OPT/web/"
cp -R client/skills "$OPT/skills"
cp client/packaging/hf_install.sh client/packaging/qwen4_install.sh "$OPT/scripts/"
chmod 0755 "$OPT/scripts/hf_install.sh" "$OPT/scripts/qwen4_install.sh"
for s in phone_fetch_rootfs.sh phone_prepare_linux.sh; do
    [ -f "client/sandbox/scripts/$s" ] && cp "client/sandbox/scripts/$s" "$OPT/scripts/" && chmod 0755 "$OPT/scripts/$s"
done
cp LICENSE LICENSE-DeepSeek "$OPT/"

ln -s /opt/young/young "$STAGE/usr/bin/young"
cp client/web/icon-512.png "$STAGE/usr/share/icons/hicolor/512x512/apps/young.png"
cp client/web/icon-192.png "$STAGE/usr/share/icons/hicolor/192x192/apps/young.png"

cat > "$STAGE/usr/share/applications/young.desktop" <<'DESK'
[Desktop Entry]
Version=1.0
Type=Application
Name=YoungAi
GenericName=Local AI Workbench
Comment=YoungAi 本地工作台 (Local AI Workbench)
Exec=/opt/young/young
Path=/opt/young
Icon=young
Terminal=false
Categories=Utility;Development;
StartupNotify=true
StartupWMClass=youngai
DESK

ISIZE="$(du -sk "$STAGE/opt" "$STAGE/usr" | awk '{s+=$1} END {print s+0}')"
cat > "$STAGE/DEBIAN/control" <<CTL
Package: young
Version: ${DEB_VER}
Section: utils
Priority: optional
Architecture: ${ARCH}
Depends: libc6, libgtk-3-0 | libgtk-3-0t64, libwebkit2gtk-4.1-0 | libwebkit2gtk-4.0-37
Installed-Size: ${ISIZE}
Maintainer: YoungAi <https://github.com/fodelf/YoungAi>
Description: YoungAi desktop client and local AI workbench
 Self-contained desktop client bundling Young WebView UI, ds4-train workbench
 server, ds4-server inference engine, and ds4 tooling.
CTL

cat > "$STAGE/DEBIAN/postinst" <<'POST'
#!/bin/sh
set -e
command -v update-desktop-database >/dev/null 2>&1 && update-desktop-database -q /usr/share/applications || true
command -v gtk-update-icon-cache >/dev/null 2>&1 && gtk-update-icon-cache -q -t -f /usr/share/icons/hicolor || true
exit 0
POST
cat > "$STAGE/DEBIAN/postrm" <<'POSTRM'
#!/bin/sh
set -e
command -v update-desktop-database >/dev/null 2>&1 && update-desktop-database -q /usr/share/applications || true
command -v gtk-update-icon-cache >/dev/null 2>&1 && gtk-update-icon-cache -q -t -f /usr/share/icons/hicolor || true
exit 0
POSTRM
chmod 0755 "$STAGE/DEBIAN/postinst" "$STAGE/DEBIAN/postrm"

rm -f "$DEB_PATH"
dpkg-deb --root-owner-group --build "$STAGE" "$DEB_PATH" >/dev/null
echo "Built Linux DEB: $DEB_PATH ($(du -h "$DEB_PATH" | cut -f1))"
