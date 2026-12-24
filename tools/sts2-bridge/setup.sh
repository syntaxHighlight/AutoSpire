#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
DEFAULT_GAME_DIR="$HOME/Library/Application Support/Steam/steamapps/common/Slay the Spire 2/SlayTheSpire2.app/Contents/Resources/data_sts2_macos_arm64"
GAME_DIR="${1:-$DEFAULT_GAME_DIR}"

if [ ! -f "$GAME_DIR/sts2.dll" ]; then
  echo "Error: sts2.dll not found in: $GAME_DIR" >&2
  echo "Usage: $0 /path/to/data_sts2_*" >&2
  exit 1
fi

LIB_DIR="$SCRIPT_DIR/lib"
mkdir -p -- "$LIB_DIR"

REQUIRED_DLLS=(
  sts2.dll
  0Harmony.dll
)

OPTIONAL_DLLS=(
  SmartFormat.dll
  SmartFormat.ZString.dll
  Sentry.dll
  Sentry.Godot.dll
  Steamworks.NET.dll
  MonoMod.Backports.dll
  MonoMod.ILHelpers.dll
  System.IO.Hashing.dll
)

for dll in "${REQUIRED_DLLS[@]}"; do
  if [ ! -f "$GAME_DIR/$dll" ]; then
    echo "Error: required DLL not found in $GAME_DIR: $dll" >&2
    exit 1
  fi
  cp -f -- "$GAME_DIR/$dll" "$LIB_DIR/$dll"
done

for dll in "${OPTIONAL_DLLS[@]}"; do
  if [ -f "$GAME_DIR/$dll" ]; then
    cp -f -- "$GAME_DIR/$dll" "$LIB_DIR/$dll"
  fi
done

echo "Copied STS2 managed DLLs to $LIB_DIR"
