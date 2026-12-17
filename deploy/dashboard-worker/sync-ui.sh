#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
mkdir -p "$ROOT/deploy/dashboard-worker/public"
cp "$ROOT/src/autospire/training/dashboard_ui.html" "$ROOT/deploy/dashboard-worker/public/index.html"
echo "Synced dashboard_ui.html -> deploy/dashboard-worker/public/index.html"
