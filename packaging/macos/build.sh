#!/usr/bin/env bash
# Builds Otari Runner.app and an unsigned .dmg for Apple silicon. Needs Xcode's command line tools
# (swiftc, iconutil, hdiutil) and uv. The app bundles the `otari` CLI from cli/, frozen with
# PyInstaller, so it needs no Python on the Mac it runs on.
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
OUT="${OUT:-$HERE/build}"
APP="$OUT/Otari Runner.app"

rm -rf "$OUT"
mkdir -p "$OUT"

echo "==> Freezing the otari CLI"
uv venv --quiet --python 3.13 "$OUT/venv"
uv pip install --quiet --python "$OUT/venv/bin/python" "$ROOT/cli" "pyinstaller>=6.11"
"$OUT/venv/bin/pyinstaller" --noconfirm --clean --log-level WARN --onedir --name otari \
  --distpath "$OUT/dist" --workpath "$OUT/work" --specpath "$OUT" \
  --collect-submodules otari_agent --collect-data otari_agent \
  "$HERE/otari_entry.py"
VERSION="$("$OUT/dist/otari/otari" --version | awk '{print $NF}')"
SHORT_VERSION="$(printf '%s' "$VERSION" | sed -E 's/^([0-9]+(\.[0-9]+){0,2}).*/\1/')"

echo "==> Building Otari Runner $VERSION"
mkdir -p "$APP/Contents/MacOS" "$APP/Contents/Resources"
swiftc -parse-as-library -O -target arm64-apple-macos14.0 "$HERE"/Sources/*.swift -o "$APP/Contents/MacOS/OtariRunner"
sed "s/__VERSION__/$SHORT_VERSION/g" "$HERE/Info.plist" > "$APP/Contents/Info.plist"
cp -R "$OUT/dist/otari" "$APP/Contents/Resources/otari"
cp "$ROOT/web/public/favicon.svg" "$APP/Contents/Resources/MenuBarIcon.svg"

echo "==> Drawing the icon"
swiftc -O "$HERE/make_icon.swift" -o "$OUT/make_icon"
"$OUT/make_icon" "$ROOT/web/public/pwa/icon-512.png" "$OUT/AppIcon.iconset"
iconutil -c icns "$OUT/AppIcon.iconset" -o "$APP/Contents/Resources/AppIcon.icns"

echo "==> Signing ad hoc"
# Not a Developer ID signature: Gatekeeper still asks before the first launch of a downloaded copy.
codesign --force --deep --sign - "$APP"

echo "==> Making the disk image"
mkdir -p "$OUT/dmg"
cp -R "$APP" "$OUT/dmg/"
ln -s /Applications "$OUT/dmg/Applications"
DMG="$OUT/OtariRunner-$SHORT_VERSION-arm64.dmg"
hdiutil create -quiet -volname "Otari Runner" -srcfolder "$OUT/dmg" -ov -format UDZO "$DMG"
echo "$DMG"
