#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PUBLIC_DIR="$ROOT/deploy/dashboard-worker/public"

UI_DIR="$ROOT/src/autospire/training/dashboard_ui"

mkdir -p "$PUBLIC_DIR"
rm -rf "$PUBLIC_DIR/assets"
cp "$UI_DIR/index.html" "$PUBLIC_DIR/index.html"
cp -R "$UI_DIR/assets" "$PUBLIC_DIR/assets"
cp "$ROOT/configs/dashboard.json" "$PUBLIC_DIR/dashboard-config.json"
echo "Synced dashboard_ui/ & configs/dashboard.json -> deploy/dashboard-worker/public/"
