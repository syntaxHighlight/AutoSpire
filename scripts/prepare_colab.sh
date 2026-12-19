#!/usr/bin/env bash
# Prepare the pinned training environment on the machine doing the work.
set -euo pipefail
if [[ $# != 1 || ! $1 =~ ^(local|cpu|cuda)$ ]]; then
    echo 'Usage: bash scripts/prepare_colab.sh local|cpu|cuda' >&2
    exit 2
fi
cd "$(dirname "${BASH_SOURCE[0]}")/.."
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
    if [[ $mode == cuda ]] && ! nvidia-smi --query-gpu=compute_cap --format=csv,noheader |
        awk '$1 + 0 >= 8 { ready = 1 } END { exit !ready }'; then
        echo 'CUDA training requires native BF16 support (SM 8.0 or newer).' >&2
        exit 1
    fi
    # The base VM may ship an older uv that does not know this Python build.
    if ! command -v uv >/dev/null || { [[ ! -x .venv/bin/python ]] &&
        ! uv python list --only-downloads "$python_spec" 2>/dev/null | grep -q 'cpython-'; }; then
        curl --proto '=https' -fsSL https://astral.sh/uv/install.sh | UV_UNMANAGED_INSTALL="$runtime/uv" sh
    fi
    printf 'export AUTOSPIRE_DEVICE=%q PYTHON_GIL=0 TRITON_DEFAULT_FP_FUSION=1\nexport UV_PYTHON_INSTALL_DIR=%q PATH=%q:"$PATH"\n' \
        "$mode" "$UV_PYTHON_INSTALL_DIR" "$runtime/uv" > "$runtime/colab-env.sh"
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
verify_native() {
    [[ -e "$release/_spire_native.so" ]] &&
        .venv/bin/python -c 'from autospire.engine.native_ext import load_native_extension; load_native_extension()'
}

download_prebuilt_native() {
    [[ "${AUTOSPIRE_NO_PREBUILT:-0}" != "1" ]] || return 1
    [[ "$(uname -s)" == "Linux" && "$(uname -m)" == "x86_64" ]] || return 1
    .venv/bin/python - <<'PY' || return 1
import platform, sys
lib, ver = platform.libc_ver()
parts = tuple(int(x) for x in ver.split(".")[:2]) if ver else (0, 0)
sys.exit(0 if lib == "glibc" and parts >= (2, 35) else 1)
PY
    local base="${AUTOSPIRE_NATIVE_RELEASE_URL:-https://github.com/syntaxHighlight/AutoSpire/releases/download/native-prebuilt}"
    local key
    key=$(.venv/bin/python "$sim/tools/build_campaign.py" --print-portable-key) || return 1
    local tmp
    tmp=$(mktemp -d)
    trap 'rm -rf "$tmp"' RETURN
    echo "[prepare] Checking prebuilt native extension: ${key}.tar.gz"
    curl -fsSL "${base}/${key}.tar.gz" -o "$tmp/${key}.tar.gz" || return 1
    curl -fsSL "${base}/${key}.tar.gz.sha256" -o "$tmp/${key}.tar.gz.sha256" || return 1
    (cd "$tmp" && sha256sum -c "${key}.tar.gz.sha256" >/dev/null) || return 1
    mkdir -p "$release"
    tar -xzf "$tmp/${key}.tar.gz" -C "$release"
    verify_native
}

if [[ -f $stamp && $(cat "$stamp") == "$native_key" ]] && verify_native; then
    echo "[prepare] Reusing $native_key"
elif restore "$native_key" && verify_native; then
    echo "$native_key" > "$stamp"
elif download_prebuilt_native; then
    echo "[prepare] Installed prebuilt native extension"
    echo "$native_key" > "$stamp"
else
    for tool in git patch cc; do
        command -v "$tool" >/dev/null || { echo "Missing build tool: $tool" >&2; exit 1; }
    done
    if ! command -v cargo >/dev/null; then
        export CARGO_HOME="$runtime/cargo" RUSTUP_HOME="$runtime/rustup"
        export PATH="$CARGO_HOME/bin:$PATH"
        if ! command -v cargo >/dev/null; then
            curl --proto '=https' -fsSL https://sh.rustup.rs | sh -s -- -y --no-modify-path --profile minimal --default-toolchain stable
        fi
    fi
    if [[ ! -d $sim/target/campaign-upstream/.git ]]; then restore spire-upstream || true; fi
    env -u PYTHON_GIL .venv/bin/python "$sim/tools/build_campaign.py" --python "$PWD/.venv/bin/python"
    verify_native
    echo "$native_key" > "$stamp"
fi
if [[ -n $cache ]]; then
    publish "$native_key" "$release/$(readlink "$release/_spire_native.so")" "$release/_spire_native.so"
    if [[ -d $sim/target/campaign-upstream/.git ]]; then publish spire-upstream "$sim/target/campaign-upstream"; fi
fi

if [[ $mode == cuda ]]; then
    AUTOSPIRE_DEVICE=cuda .venv/bin/python - <<'PY'
import torch
from autospire.runtime import require_free_threaded_runtime
require_free_threaded_runtime()
x = torch.ones((32, 32), dtype=torch.bfloat16, device="cuda")
_ = (x @ x)[torch.tensor([0, 1], device="cuda")]
torch.cuda.synchronize()
print("CUDA BF16 preflight passed:", torch.cuda.get_device_name(0))
PY
fi
