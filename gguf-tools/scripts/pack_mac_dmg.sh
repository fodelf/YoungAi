#!/usr/bin/env bash
# pack_mac_dmg.sh — 打包 macOS 原生可直接安装分发的 YoungAi-<ver>-macos-<arch>.dmg (内含签名 YoungAi.app + /Applications 快捷方式)。
# 用法: bash gguf-tools/scripts/pack_mac_dmg.sh <ver> [arm64|x64] [out_dir]
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"; cd "$ROOT"

VER="${1:-$(git describe --tags --abbrev=0 2>/dev/null || echo v0.6.0)}"
ARCH="${2:-$(uname -m)}"
[ "$ARCH" = "x86_64" ] && ARCH="x64"
OUT="${3:-$ROOT/dist}"
mkdir -p "$OUT"

BVER="${VER#v}"
BUNDLE_VER="${BVER%%-*}"
DMG_NAME="YoungAi-${VER}-macos-${ARCH}.dmg"
DMG_PATH="$OUT/$DMG_NAME"
WORK="$(mktemp -d "/tmp/young_dmg_${ARCH}_XXXXXX")"
trap 'rm -rf "$WORK"' EXIT

for bin in young ds4-train ds4-server ds4; do
    [ -x "$bin" ] || { echo "缺少可执行文件: $bin" >&2; exit 1; }
done
EXP_LIPO="$ARCH"
[ "$ARCH" = "x64" ] && EXP_LIPO="x86_64"
ACTUAL_LIPO="$(lipo -archs young 2>/dev/null || true)"
if [[ " $ACTUAL_LIPO " != *" $EXP_LIPO "* ]]; then
    echo "架构不匹配: young 是 '$ACTUAL_LIPO', 期望 '$EXP_LIPO'" >&2
    exit 1
fi

ICON_MASTER="$WORK/icon_1024.png"
if command -v swift >/dev/null 2>&1 && swift - web/icon-512.png "$ICON_MASTER" >/dev/null 2>&1 <<'SWIFT'
import AppKit

let srcPath = CommandLine.arguments[1]
let dstPath = CommandLine.arguments[2]
guard let src = NSImage(contentsOfFile: srcPath),
      let rep = NSBitmapImageRep(
        bitmapDataPlanes: nil, pixelsWide: 1024, pixelsHigh: 1024,
        bitsPerSample: 8, samplesPerPixel: 4, hasAlpha: true, isPlanar: false,
        colorSpaceName: .calibratedRGB, bytesPerRow: 0, bitsPerPixel: 0)
else { exit(1) }

NSGraphicsContext.saveGraphicsState()
NSGraphicsContext.current = NSGraphicsContext(bitmapImageRep: rep)
NSColor.clear.setFill()
NSRect(x: 0, y: 0, width: 1024, height: 1024).fill()

let cardRect = NSRect(x: 100, y: 100, width: 824, height: 824)
let path = NSBezierPath(roundedRect: cardRect, xRadius: 185, yRadius: 185)
NSGraphicsContext.saveGraphicsState()
let sh = NSShadow()
sh.shadowOffset = NSSize(width: 0, height: -10)
sh.shadowBlurRadius = 18
sh.shadowColor = NSColor(white: 0, alpha: 0.18)
sh.set()
NSColor.white.setFill()
path.fill()
NSGraphicsContext.restoreGraphicsState()

path.addClip()
src.draw(in: NSRect(x: 124, y: 124, width: 776, height: 776),
         from: .zero, operation: .sourceOver, fraction: 1.0)
NSGraphicsContext.restoreGraphicsState()

guard let png = rep.representation(using: .png, properties: [:]) else { exit(1) }
try png.write(to: URL(fileURLWithPath: dstPath))
SWIFT
then :; else
    ICON_MASTER="web/icon-512.png"
fi

ICONSET="$WORK/AppIcon.iconset"
mkdir -p "$ICONSET"
for s in 16 32 128 256 512; do
    sips -z "$s" "$s" "$ICON_MASTER" --out "$ICONSET/icon_${s}x${s}.png" >/dev/null
    d=$((s * 2))
    sips -z "$d" "$d" "$ICON_MASTER" --out "$ICONSET/icon_${s}x${s}@2x.png" >/dev/null
done
iconutil -c icns "$ICONSET" -o "$WORK/AppIcon.icns"

DMG_STAGE="$WORK/dmg"
APP="$DMG_STAGE/YoungAi.app"
MACOS="$APP/Contents/MacOS"
RES="$APP/Contents/Resources"
mkdir -p "$MACOS" "$RES/web" "$RES/gguf-tools/scripts"

cp young "$MACOS/young"
cp ds4-train ds4-server ds4 "$RES/"
if [ -x ds4-seg ] && [[ " $(lipo -archs ds4-seg 2>/dev/null || true) " == *" $EXP_LIPO "* ]]; then
    cp ds4-seg "$RES/"
    chmod +x "$RES/ds4-seg"
fi
chmod +x "$MACOS/young" "$RES/ds4-train" "$RES/ds4-server" "$RES/ds4"
strip -x "$MACOS/young" "$RES/ds4-train" "$RES/ds4-server" "$RES/ds4" 2>/dev/null || true
[ -x "$RES/ds4-seg" ] && strip -x "$RES/ds4-seg" 2>/dev/null || true

cp "$WORK/AppIcon.icns" "$RES/AppIcon.icns"
cp web/*.html web/*.jpg web/*.png web/manifest.webmanifest web/sw.js "$RES/web/"
cp -R skills "$RES/"
find "$RES/skills" -name '.DS_Store' -delete
if compgen -G "metal/*.metal" >/dev/null; then
    mkdir -p "$RES/metal"
    cp metal/*.metal "$RES/metal/"
fi
cp gguf-tools/scripts/hf_install.sh gguf-tools/scripts/qwen4_install.sh "$RES/gguf-tools/scripts/"
chmod +x "$RES/gguf-tools/scripts/hf_install.sh" "$RES/gguf-tools/scripts/qwen4_install.sh"
cp LICENSE LICENSE-DeepSeek "$RES/"

cat > "$APP/Contents/Info.plist" <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>CFBundleDevelopmentRegion</key>
    <string>zh_CN</string>
    <key>CFBundleDisplayName</key>
    <string>YoungAi</string>
    <key>CFBundleExecutable</key>
    <string>young</string>
    <key>CFBundleIconFile</key>
    <string>AppIcon</string>
    <key>CFBundleIdentifier</key>
    <string>ai.young.desktop</string>
    <key>CFBundleInfoDictionaryVersion</key>
    <string>6.0</string>
    <key>CFBundleName</key>
    <string>YoungAi</string>
    <key>CFBundlePackageType</key>
    <string>APPL</string>
    <key>CFBundleShortVersionString</key>
    <string>${BVER}</string>
    <key>CFBundleVersion</key>
    <string>${BUNDLE_VER}</string>
    <key>LSMinimumSystemVersion</key>
    <string>13.0</string>
    <key>NSHighResolutionCapable</key>
    <true/>
    <key>NSAppTransportSecurity</key>
    <dict>
        <key>NSAllowsLocalNetworking</key>
        <true/>
        <key>NSAllowsArbitraryLoads</key>
        <true/>
    </dict>
</dict>
</plist>
PLIST

codesign --force --deep --sign - "$APP"
codesign --verify --deep --strict "$APP"
ln -s /Applications "$DMG_STAGE/Applications"

rm -f "$DMG_PATH"
hdiutil create -volname "YoungAi" -srcfolder "$DMG_STAGE" -ov -format UDZO "$DMG_PATH" >/dev/null
hdiutil verify "$DMG_PATH" >/dev/null
echo "Built macOS DMG: $DMG_PATH ($(du -h "$DMG_PATH" | cut -f1))"
