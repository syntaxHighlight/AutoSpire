#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PUBLIC_DIR="$ROOT/deploy/dashboard-worker/public"
NETRON_DIR="$PUBLIC_DIR/netron"

mkdir -p "$PUBLIC_DIR" "$NETRON_DIR"
cp "$ROOT/src/autospire/training/dashboard_ui.html" "$PUBLIC_DIR/index.html"
cp "$ROOT/configs/dashboard.json" "$PUBLIC_DIR/dashboard-config.json"

copy_netron() {
  "$@" - "$NETRON_DIR" <<'PY'
import pathlib, shutil, sys
import netron

dst = pathlib.Path(sys.argv[1])
src = pathlib.Path(netron.__file__).parent
files = (
    "index.html", "index.js", "grapher.css", "favicon.ico", "icon.png",
    "view.js", "json.js", "xml.js", "protobuf.js", "hdf5.js", "grapher.js", "browser.js",
    "base.js", "text.js", "flatbuffers.js", "flexbuffers.js", "zip.js", "tar.js", "python.js",
)
for name in files:
    src_file = src / name
    if not src_file.is_file():
        raise FileNotFoundError(f"Missing Netron static asset: {src_file}")
    shutil.copy2(src_file, dst / name)
print(f"Synced {len(files)} Netron static assets -> {dst}")
PY
}

if [[ -n "${NETRON_PYTHON:-}" ]]; then
  copy_netron "$NETRON_PYTHON"
elif [[ -x "$ROOT/.venv/bin/python" ]] && "$ROOT/.venv/bin/python" -c "import netron" 2>/dev/null; then
  copy_netron "$ROOT/.venv/bin/python"
elif command -v uv >/dev/null 2>&1; then
  copy_netron uv run --no-project --with netron==9.3.8 python
elif command -v python3 >/dev/null 2>&1 && python3 -c "import netron" 2>/dev/null; then
  copy_netron python3
else
  echo "ERROR: Could not locate netron==9.3.8 (install uv or set NETRON_PYTHON)." >&2
  exit 1
fi

echo "Synced dashboard_ui.html, configs/dashboard.json & netron -> deploy/dashboard-worker/public/"
