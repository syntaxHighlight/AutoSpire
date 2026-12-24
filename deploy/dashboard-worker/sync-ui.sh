#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PUBLIC_DIR="$ROOT/deploy/dashboard-worker/public"

mkdir -p "$PUBLIC_DIR"
rm -rf "$PUBLIC_DIR/netron"
cp "$ROOT/src/autospire/training/dashboard_ui.html" "$PUBLIC_DIR/index.html"
cp "$ROOT/configs/dashboard.json" "$PUBLIC_DIR/dashboard-config.json"
echo "Synced dashboard_ui.html & configs/dashboard.json -> deploy/dashboard-worker/public/"
