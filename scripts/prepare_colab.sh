#!/usr/bin/env bash
# Prepare the pinned training environment on the machine doing the work.
set -euo pipefail
if [[ $# != 1 || ! $1 =~ ^(local|cpu|cuda)$ ]]; then
    echo 'Usage: bash scripts/prepare_colab.sh local|cpu|cuda' >&2
    exit 2
fi
cd "$(dirname "${BASH_SOURCE[0]}")/.."
# shellcheck source=scripts/env_defaults.sh
source scripts/env_defaults.sh
mode=$1
runtime="$PWD/.local/runtime"
mkdir -p "$runtime"
unset VIRTUAL_ENV
export UV_PROJECT_ENVIRONMENT="$PWD/.venv"
python_spec=$(cat .python-version)
cache=""

if [[ $mode != local ]]; then
    export UV_PYTHON_INSTALL_DIR="$runtime/python"
    export PATH="$runtime/uv:$PATH"
    if [[ -d /content/drive/MyDrive ]]; then
        cache=/content/drive/MyDrive/AutoSpire/colab-cache
    fi
    cache=${AUTOSPIRE_COLAB_CACHE-$cache}
    if [[ -n $cache ]]; then mkdir -p "$cache"; fi
    if [[ $mode == cuda ]]; then
        autospire_require_sm80
    fi
    # The base VM may ship an older uv that does not know this Python build.
    if ! command -v uv >/dev/null || { [[ ! -x .venv/bin/python ]] &&
        ! uv python list --only-downloads "$python_spec" 2>/dev/null | grep -q 'cpython-'; }; then
        curl --proto '=https' -fsSL https://astral.sh/uv/install.sh | UV_UNMANAGED_INSTALL="$runtime/uv" sh
    fi
    {
        autospire_write_runtime_env "$mode"
        printf 'export UV_PYTHON_INSTALL_DIR=%q PATH=%q:"$PATH"\n' "$UV_PYTHON_INSTALL_DIR" "$runtime/uv"
    } > "$runtime/colab-env.sh"
fi

# The Drive cache is optional. Only publish complete archives, once per key.
restore() {
    [[ -n $cache ]] || return 1
    local base="$cache/$1"
    if [[ -f $base.tar.zst ]] && command -v zstd >/dev/null; then
        echo "[prepare] Restoring $base.tar.zst"
        zstd -dc "$base.tar.zst" | tar -xf -
    elif [[ -f $base.tar.gz ]]; then
        echo "[prepare] Restoring $base.tar.gz"
        tar -xzf "$base.tar.gz"
    else
        return 1
    fi
}

publish() {
    local key=$1 ext=gz
    local -a compressor=(gzip -1)
    shift
    [[ -n $cache && ! -e "$cache/$key.tar.zst" && ! -e "$cache/$key.tar.gz" ]] || return 0
    if command -v zstd >/dev/null; then compressor=(zstd -q -T0 -3); ext=zst; fi
    local pending="$cache/.$key.$$.tmp"
    echo "[prepare] Caching $key"
    if ! tar -cf - "$@" | "${compressor[@]}" > "$pending" || ! mv "$pending" "$cache/$key.tar.$ext"; then
        rm -f "$pending"
        echo "[prepare] Could not publish $key" >&2
    fi
}

if [[ -n $cache ]]; then
    env_key=$(python3 - <<'PY'
import hashlib, platform
from pathlib import Path
h = hashlib.sha256(repr((Path.cwd(), platform.machine(), platform.libc_ver())).encode())
for path in (".python-version", "pyproject.toml", "uv.lock"):
    h.update(Path(path).read_bytes())
print("env-" + h.hexdigest()[:16])
PY
)
    if [[ ! -e .venv ]]; then restore "$env_key" || true; fi
fi
# uv checks the installed environment against the lock, including restored VMs.
uv sync --project . --locked --inexact --no-dev --python "$python_spec"
if [[ -n $cache && -d $runtime/python ]]; then
    .venv/bin/python -c 'import autospire, torch'
    publish "$env_key" .venv .local/runtime/python
fi

sim=vendor/spire-sim
release="$sim/target/campaign/release"
native_key=$(.venv/bin/python "$sim/tools/build_campaign.py" --print-native-key)
stamp="$release/.autospire-native-hash"
if [[ ! -f $stamp || $(cat "$stamp") != "$native_key" ]]; then
    if restore "$native_key"; then
        echo "$native_key" > "$stamp"
    elif [[ ! -d $sim/target/campaign-upstream/.git ]]; then
        restore spire-upstream || true
    fi
fi
env -u PYTHON_GIL .venv/bin/python "$sim/tools/build_campaign.py" \
    --ensure-native --python "$PWD/.venv/bin/python" --runtime-dir "$runtime"
if [[ -n $cache ]]; then
    if [[ -L "$release/_spire_native.so" ]]; then
        publish "$native_key" "$release/$(readlink "$release/_spire_native.so")" "$release/_spire_native.so"
    elif [[ -f "$release/_spire_native.so" ]]; then
        publish "$native_key" "$release/_spire_native.so"
    fi
    if [[ -d $sim/target/campaign-upstream/.git ]]; then publish spire-upstream "$sim/target/campaign-upstream"; fi
fi

if [[ $mode == cuda ]]; then
    autospire_cuda_bf16_preflight .venv/bin/python cuda 0
fi
