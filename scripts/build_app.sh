#!/usr/bin/env bash
# Builds WaveLab in release mode and wraps it in a macOS app bundle.
# Usage: scripts/build_app.sh [output directory, default: build]
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT_DIR"
OUT_DIR="${1:-$ROOT_DIR/build}"

swift build -c release
BIN_DIR="$(swift build -c release --show-bin-path)"

APP_DIR="$OUT_DIR/WaveLab.app"
rm -rf "$APP_DIR"
mkdir -p "$APP_DIR/Contents/MacOS" "$APP_DIR/Contents/Resources"
cp "$BIN_DIR/WaveLabApp" "$APP_DIR/Contents/MacOS/WaveLabApp"

# SwiftPM resource bundles (shaders, math fonts) are looked up in Resources.
for bundle in "$BIN_DIR"/*.bundle; do
    [ -d "$bundle" ] && cp -R "$bundle" "$APP_DIR/Contents/Resources/"
done

cat > "$APP_DIR/Contents/Info.plist" << 'PLIST'
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>CFBundleDevelopmentRegion</key>
    <string>en</string>
    <key>CFBundleExecutable</key>
    <string>WaveLabApp</string>
    <key>CFBundleIdentifier</key>
    <string>io.github.yorkwestenhaver.wavelab</string>
    <key>CFBundleInfoDictionaryVersion</key>
    <string>6.0</string>
    <key>CFBundleName</key>
    <string>WaveLab</string>
    <key>CFBundleDisplayName</key>
    <string>WaveLab</string>
    <key>CFBundlePackageType</key>
    <string>APPL</string>
    <key>CFBundleShortVersionString</key>
    <string>2.0</string>
    <key>CFBundleVersion</key>
    <string>2</string>
    <key>LSMinimumSystemVersion</key>
    <string>15.0</string>
    <key>NSHighResolutionCapable</key>
    <true/>
</dict>
</plist>
PLIST

# Ad hoc signature, so the bundle is internally consistent on this machine.
codesign --force --deep --sign - "$APP_DIR" >/dev/null 2>&1 || echo "warning: could not sign the bundle"

echo "Built $APP_DIR"
