#!/usr/bin/env bash
# pack_mac_dmg.sh — 打包 macOS 原生可直接安装分发的 YoungAi-<ver>-macos-<arch>.dmg (内含签名 YoungAi.app + /Applications 快捷方式)。
# 用法: bash client/packaging/pack_mac_dmg.sh <ver> [arm64|x64] [out_dir] [sign_id]
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"; cd "$ROOT"
BIN="$ROOT/build/bin"

VER="${1:-$(git describe --tags --abbrev=0 2>/dev/null || echo v0.6.0)}"
ARCH="${2:-$(uname -m)}"
[ "$ARCH" = "x86_64" ] && ARCH="x64"
OUT="${3:-$ROOT/dist}"
SIGN_ID="${4:-}"
mkdir -p "$OUT"

BVER="${VER#v}"
BUNDLE_VER="${BVER%%-*}"
DMG_NAME="YoungAi-${VER}-macos-${ARCH}.dmg"
DMG_PATH="$OUT/$DMG_NAME"
WORK="$(mktemp -d "/tmp/young_dmg_${ARCH}_XXXXXX")"
trap 'rm -rf "$WORK"' EXIT

for bin in young young-studio young-server young-cli; do
    [ -x "$BIN/$bin" ] || { echo "缺少可执行文件: $BIN/$bin" >&2; exit 1; }
done
EXP_LIPO="$ARCH"
[ "$ARCH" = "x64" ] && EXP_LIPO="x86_64"
ACTUAL_LIPO="$(lipo -archs "$BIN/young" 2>/dev/null || true)"
if [[ " $ACTUAL_LIPO " != *" $EXP_LIPO "* ]]; then
    echo "架构不匹配: young 是 '$ACTUAL_LIPO', 期望 '$EXP_LIPO'" >&2
    exit 1
fi
for bin in young young-studio young-server young-cli young-skydive-hud young-seg; do
    [ -x "$BIN/$bin" ] || continue
    [[ " $(lipo -archs "$BIN/$bin" 2>/dev/null || true) " == *" $EXP_LIPO "* ]] || continue
    MINOS="$(otool -l "$BIN/$bin" 2>/dev/null | awk '/LC_BUILD_VERSION/{f=1} f && /minos/{print $2; exit}')"
    MINOS_MAJ="${MINOS%%.*}"
    if [ -n "$MINOS_MAJ" ] && [ "$MINOS_MAJ" -gt 13 ] 2>/dev/null; then
        echo "macOS 最低系统版本不兼容: $BIN/$bin minos=$MINOS (要求 <= 13.0，请使用 -mmacosx-version-min=13.0 重新编译)" >&2
        exit 1
    fi
done

ICON_MASTER="$WORK/icon_1024.png"
if command -v swift >/dev/null 2>&1 && swift - client/web/icon-512.png "$ICON_MASTER" >/dev/null 2>&1 <<'SWIFT'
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
NSColor.white.setFill()
path.fill()

NSGraphicsContext.saveGraphicsState()
path.addClip()
src.draw(in: NSRect(x: 140, y: 140, width: 744, height: 744),
         from: .zero, operation: .sourceOver, fraction: 1.0)
NSGraphicsContext.restoreGraphicsState()

NSColor(white: 0, alpha: 0.08).setStroke()
path.lineWidth = 2.0
path.stroke()
NSGraphicsContext.restoreGraphicsState()

guard let png = rep.representation(using: .png, properties: [:]) else { exit(1) }
try png.write(to: URL(fileURLWithPath: dstPath))
SWIFT
then :; else
    ICON_MASTER="client/web/icon-512.png"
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
mkdir -p "$MACOS" "$RES/web" "$RES/scripts"

cp "$BIN/young" "$MACOS/young"
cp "$BIN/young-studio" "$BIN/young-server" "$BIN/young-cli" "$RES/"
if [ -x "$BIN/young-seg" ] && [[ " $(lipo -archs "$BIN/young-seg" 2>/dev/null || true) " == *" $EXP_LIPO "* ]]; then
    cp "$BIN/young-seg" "$RES/"
    chmod +x "$RES/young-seg"
fi
if [ -x "$BIN/young-skydive-hud" ] && [[ " $(lipo -archs "$BIN/young-skydive-hud" 2>/dev/null || true) " == *" $EXP_LIPO "* ]]; then
    cp "$BIN/young-skydive-hud" "$RES/"
    chmod +x "$RES/young-skydive-hud"
fi
chmod +x "$MACOS/young" "$RES/young-studio" "$RES/young-server" "$RES/young-cli"
strip -x "$MACOS/young" "$RES/young-studio" "$RES/young-server" "$RES/young-cli" 2>/dev/null || true
[ -x "$RES/young-seg" ] && strip -x "$RES/young-seg" 2>/dev/null || true
[ -x "$RES/young-skydive-hud" ] && strip -x "$RES/young-skydive-hud" 2>/dev/null || true

cp "$WORK/AppIcon.icns" "$RES/AppIcon.icns"
cp client/web/*.html client/web/*.jpg client/web/*.png client/web/manifest.webmanifest client/web/sw.js "$RES/web/"
cp -R client/skills "$RES/skills"
find "$RES/skills" -name '.DS_Store' -delete
if compgen -G "engine/metal/shaders/*.metal" >/dev/null; then
    mkdir -p "$RES/metal"
    cp engine/metal/shaders/*.metal "$RES/metal/"
fi
cp client/packaging/hf_install.sh client/packaging/qwen4_install.sh "$RES/scripts/"
chmod +x "$RES/scripts/hf_install.sh" "$RES/scripts/qwen4_install.sh"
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
    <key>NSMicrophoneUsageDescription</key>
    <string>YoungAi 需要访问麦克风以进行本地离线语音识别和 Skydive 语音操控。</string>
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

# 自动选择代码签名身份(正式 Developer ID → Apple Development → ad-hoc "-")
SIGN_LABEL="ad-hoc (-)"
SIGN_FLAGS=()
if [ -z "$SIGN_ID" ] && command -v security >/dev/null 2>&1; then
    IDS="$(security find-identity -v -p codesigning 2>/dev/null || true)"
    pick_id() {
        local pat="$1"
        local line
        line="$(printf '%s\n' "$IDS" | grep -m1 -E "$pat" || true)"
        if [ -n "$line" ]; then
            SIGN_ID="$(printf '%s\n' "$line" | awk '{print $2}')"
            SIGN_LABEL="$(printf '%s\n' "$line" | sed -E 's/.*"([^"]+)".*/\1/')"
            return 0
        fi
        return 1
    }
    if pick_id '"Developer ID Application:'; then
        SIGN_FLAGS=(--options runtime --timestamp)
    elif pick_id '"Apple Development:'; then
        :
    else
        SIGN_ID="-"
    fi
elif [ -n "$SIGN_ID" ]; then
    SIGN_LABEL="$SIGN_ID"
    [[ "$SIGN_ID" == Developer\ ID\ Application:* ]] && SIGN_FLAGS=(--options runtime --timestamp)
else
    SIGN_ID="-"
fi

echo "Signing YoungAi.app with: $SIGN_LABEL"
ENT_FLAGS=()
if [[ " ${SIGN_FLAGS[*]:-} " == *"--options runtime"* ]]; then
    ENT_PLIST="$DMG_STAGE/.entitlements.plist"
    cat > "$ENT_PLIST" <<'ENT'
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict><key>com.apple.security.device.audio-input</key><true/></dict></plist>
ENT
    ENT_FLAGS=(--entitlements "$ENT_PLIST")
fi
for bin in "$RES/young-studio" "$RES/young-server" "$RES/young-cli" "$RES/young-seg" "$RES/young-skydive-hud"; do
    [ -x "$bin" ] && codesign --force "${SIGN_FLAGS[@]+"${SIGN_FLAGS[@]}"}" "${ENT_FLAGS[@]+"${ENT_FLAGS[@]}"}" --sign "$SIGN_ID" "$bin"
done
codesign --force "${SIGN_FLAGS[@]+"${SIGN_FLAGS[@]}"}" "${ENT_FLAGS[@]+"${ENT_FLAGS[@]}"}" --sign "$SIGN_ID" "$APP"
rm -f "$DMG_STAGE/.entitlements.plist"
codesign --verify --deep --strict "$APP"
ln -s /Applications "$DMG_STAGE/Applications"

rm -f "$DMG_PATH"
hdiutil create -volname "YoungAi" -srcfolder "$DMG_STAGE" -ov -format UDZO "$DMG_PATH" >/dev/null
hdiutil verify "$DMG_PATH" >/dev/null
echo "Built macOS DMG: $DMG_PATH ($(du -h "$DMG_PATH" | cut -f1))"
