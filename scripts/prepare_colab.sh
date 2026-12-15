#!/usr/bin/env bash
set -euo pipefail

usage() {
    printf 'Usage: bash scripts/prepare_colab.sh {cpu|cuda} [--with-dev] [--cache-dir DIR | --no-cache]\n' >&2
    exit 2
}

[[ $# -ge 1 ]] || usage
mode=$1
shift
[[ $mode == cpu || $mode == cuda ]] || usage

with_dev=0
cache_dir="${AUTOSPIRE_COLAB_CACHE:-}"
no_cache=0

while [[ $# -gt 0 ]]; do
    case "$1" in
        --with-dev)
            with_dev=1
            shift
            ;;
        --cache-dir)
            [[ $# -ge 2 ]] || usage
            cache_dir=$2
            shift 2
            ;;
        --no-cache)
            no_cache=1
            shift
            ;;
        -h|--help)
            usage
            ;;
        *)
            usage
            ;;
    esac
done

cd "$(dirname "${BASH_SOURCE[0]}")/.."
runtime="$PWD/.local/runtime"
export CARGO_HOME="${CARGO_HOME:-$HOME/.cargo}"
export RUSTUP_HOME="${RUSTUP_HOME:-$HOME/.rustup}"
export UV_PYTHON_INSTALL_DIR="$runtime/python"
export PATH="$CARGO_HOME/bin:$runtime/uv:$PATH"
mkdir -p "$runtime"

if [[ $no_cache -eq 1 ]]; then
    cache_dir=""
elif [[ -z $cache_dir && -d /content/drive/MyDrive && -w /content/drive/MyDrive ]]; then
    cache_dir="/content/drive/MyDrive/AutoSpire/colab-cache"
fi

if [[ -n $cache_dir ]]; then
    mkdir -p "$cache_dir"
fi

printf 'export PYTHON_GIL=0\nexport TRITON_DEFAULT_FP_FUSION=1\nexport UV_PYTHON_INSTALL_DIR=%q\nexport PATH=%q:%q:"$PATH"\n' \
    "$UV_PYTHON_INSTALL_DIR" "$CARGO_HOME/bin" "$runtime/uv" > "$runtime/colab-env.sh"
if [[ $mode == cpu ]]; then
    printf 'export AUTOSPIRE_DEVICE=cpu\n' >> "$runtime/colab-env.sh"
fi
source "$runtime/colab-env.sh"

if [[ $mode == cuda ]]; then
    if ! nvidia-smi --query-gpu=compute_cap --format=csv,noheader | awk '$1 + 0 >= 8 { ready = 1 } END { exit !ready }'; then
        printf 'CUDA training requires an NVIDIA GPU with native BF16 support (SM 8.0 or newer).\n' >&2
        exit 1
    fi
fi

# Helpers for Drive cache archives (prefer zstd for fast multi-core compress/extract, fallback to gzip).
extract_cache_archive() {
    local base=$1
    if [[ -f "${base}.tar.zst" ]] && command -v zstd >/dev/null 2>&1; then
        printf '[prepare] Restoring cache %s\n' "${base}.tar.zst"
        tar -I 'zstd -d -T0' -xf "${base}.tar.zst" -C "$PWD"
        return 0
    fi
    if [[ -f "${base}.tar.gz" ]]; then
        printf '[prepare] Restoring cache %s\n' "${base}.tar.gz"
        tar -xzf "${base}.tar.gz" -C "$PWD"
        return 0
    fi
    return 1
}

publish_cache_archive() {
    local base=$1
    shift
    if [[ -f "${base}.tar.zst" || -f "${base}.tar.gz" ]]; then
        return 0
    fi
    local ext="tar.gz"
    local compressor="gzip -1"
    if command -v zstd >/dev/null 2>&1; then
        ext="tar.zst"
        compressor="zstd -T0 -3"
    elif command -v pigz >/dev/null 2>&1; then
        compressor="pigz -1"
    fi
    local target="${base}.${ext}"
    local tmp
    tmp="$(dirname "$base")/.$(basename "$base").tmp.$$.${ext}"
    printf '[prepare] Publishing cache %s (%s)...\n' "$target" "$compressor"
    local t0=$SECONDS
    if tar -I "$compressor" -cf "$tmp" -C "$PWD" "$@"; then
        mv -f "$tmp" "$target"
        printf '[prepare] Published %s (%s in %ds)\n' "$target" "$(du -h "$target" | awk '{print $1}')" "$((SECONDS - t0))"
    else
        rm -f "$tmp"
        printf '[prepare] Warning: failed to write cache %s\n' "$target" >&2
    fi
}

hash_string() {
    if command -v sha256sum >/dev/null 2>&1; then
        sha256sum | awk '{print $1}'
    else
        shasum -a 256 | awk '{print $1}'
    fi
}

arch_tag="$(uname -s)-$(uname -m)"
libc_tag="$({ ldd --version 2>&1 || true; } | head -n 1)"
env_hash=$({
    printf 'v1\0%s\0%s\0%s\0%s\0%s\0' "$PWD" "$arch_tag" "$libc_tag" "$mode" "$with_dev"
    cat .python-version pyproject.toml uv.lock
} | hash_string | cut -c1-16)
env_stamp="$PWD/.venv/.autospire-env-hash"

ensure_uv() {
    local python_spec
    python_spec=$(cat .python-version)
    if ! command -v uv >/dev/null 2>&1; then
        curl --fail --silent --show-error --location https://astral.sh/uv/install.sh |
            UV_INSTALL_DIR="$runtime/uv" UV_UNMANAGED_INSTALL="$runtime/uv" sh
    fi
    if [[ ! -x "$PWD/.venv/bin/python" ]] && (
        ! uv python find "$python_spec" >/dev/null 2>&1 &&
        ! uv python list --only-downloads "$python_spec" 2>/dev/null | grep -q 'cpython-'
    ); then
        curl --fail --silent --show-error --location https://astral.sh/uv/install.sh |
            UV_INSTALL_DIR="$runtime/uv" UV_UNMANAGED_INSTALL="$runtime/uv" sh
    fi
}

verify_venv() {
    [[ -x "$PWD/.venv/bin/python" ]] || return 1
    "$PWD/.venv/bin/python" -c "import torch, autospire" >/dev/null 2>&1 || return 1
    if [[ $with_dev -eq 1 ]]; then
        "$PWD/.venv/bin/python" -c "import pytest" >/dev/null 2>&1 || return 1
    fi
    return 0
}

env_ready=0
if [[ -f "$env_stamp" && "$(cat "$env_stamp")" == "$env_hash" ]] && verify_venv; then
    ensure_uv
    printf '[prepare] Local .venv matches %s; skipping uv sync\n' "$env_hash"
    env_ready=1
elif [[ -n $cache_dir ]]; then
    env_cache_base="$cache_dir/env-${arch_tag}-${mode}-dev${with_dev}-${env_hash}"
    if extract_cache_archive "$env_cache_base" && verify_venv; then
        ensure_uv
        printf '%s\n' "$env_hash" > "$env_stamp"
        printf '[prepare] Restored .venv from Drive cache (%s)\n' "$env_hash"
        env_ready=1
    elif [[ -f "${env_cache_base}.tar.zst" || -f "${env_cache_base}.tar.gz" ]]; then
        printf '[prepare] Warning: cached .venv failed verification; rebuilding cleanly\n' >&2
        rm -rf "$PWD/.venv"
    fi
fi

if [[ $env_ready -eq 0 ]]; then
    ensure_uv
    python_spec=$(cat .python-version)
    if [[ $with_dev -eq 1 ]]; then
        uv sync --locked --group dev --python "$python_spec"
    else
        uv sync --locked --no-dev --python "$python_spec"
    fi
    printf '%s\n' "$env_hash" > "$env_stamp"
fi

if [[ -n $cache_dir ]]; then
    env_cache_base="$cache_dir/env-${arch_tag}-${mode}-dev${with_dev}-${env_hash}"
    env_paths=(".venv" ".local/runtime/python")
    if [[ -d "$runtime/uv" ]]; then
        env_paths+=(".local/runtime/uv")
    fi
    publish_cache_archive "$env_cache_base" "${env_paths[@]}"
fi

# Compute deterministic hash of Rust simulator sources + Python ABI for native extension caching.
native_hash=$("$PWD/.venv/bin/python" - <<'PY'
import hashlib
import platform
import sys
from pathlib import Path

root = Path.cwd()
h = hashlib.sha256()
h.update(f"v1|{sys.platform}|{platform.machine()}|{platform.libc_ver()}|{sys.version_info[:2]}".encode())
h.update((root / ".python-version").read_bytes())
sim = root / "vendor" / "spire-sim"
for sub in ("tools", "campaign", "spire_native", "versions"):
    base = sim / sub
    if not base.exists():
        continue
    for path in sorted(p for p in base.rglob("*") if p.is_file()):
        if "__pycache__" in path.parts or path.name.startswith("._") or path.suffix == ".pyc":
            continue
        rel = path.relative_to(sim).as_posix()
        h.update(rel.encode() + b"\0" + path.read_bytes() + b"\0")
print(h.hexdigest()[:16])
PY
)

lib_name="libspire_native.so"
if [[ $(uname -s) == Darwin ]]; then
    lib_name="libspire_native.dylib"
fi
release_dir="vendor/spire-sim/target/campaign/release"
native_stamp="$PWD/$release_dir/.autospire-native-hash"

verify_native() {
    [[ -f "$PWD/$release_dir/$lib_name" && -e "$PWD/$release_dir/_spire_native.so" ]] || return 1
    uv run --no-sync python -c "from autospire.engine.native_ext import load_native_extension; load_native_extension()"
}

native_ready=0
if [[ -f "$native_stamp" && "$(cat "$native_stamp")" == "$native_hash" ]] && verify_native >/dev/null 2>&1; then
    printf '[prepare] Local %s matches %s; skipping Rust build\n' "$lib_name" "$native_hash"
    native_ready=1
elif [[ -n $cache_dir ]]; then
    native_cache_base="$cache_dir/spire-native-${arch_tag}-${native_hash}"
    if extract_cache_archive "$native_cache_base" && verify_native >/dev/null 2>&1; then
        printf '%s\n' "$native_hash" > "$native_stamp"
        printf '[prepare] Restored %s from Drive cache (%s); skipped Rust compile\n' "$lib_name" "$native_hash"
        native_ready=1
    elif [[ -f "${native_cache_base}.tar.zst" || -f "${native_cache_base}.tar.gz" ]]; then
        printf '[prepare] Warning: cached %s failed verification; rebuilding from source\n' "$lib_name" >&2
        rm -f "$PWD/$release_dir/$lib_name" "$PWD/$release_dir/_spire_native.so" "$native_stamp"
    fi
fi

if [[ $native_ready -eq 0 ]]; then
    if ! command -v cargo >/dev/null 2>&1; then
        curl --proto '=https' --tlsv1.2 --fail --silent --show-error https://sh.rustup.rs |
            sh -s -- -y --profile minimal --default-toolchain stable
        export PATH="$CARGO_HOME/bin:$PATH"
    fi
    if [[ -n $cache_dir && ! -d "$PWD/vendor/spire-sim/target/campaign-upstream/.git" ]]; then
        extract_cache_archive "$cache_dir/spire-upstream" || true
    fi
    PYO3_PYTHON="$PWD/.venv/bin/python" env -u PYTHON_GIL "$PWD/.venv/bin/python" vendor/spire-sim/tools/build_campaign.py
    verify_native
    printf '%s\n' "$native_hash" > "$native_stamp"
fi

if [[ -n $cache_dir ]]; then
    publish_cache_archive "$cache_dir/spire-native-${arch_tag}-${native_hash}" \
        "$release_dir/$lib_name" "$release_dir/_spire_native.so"
    if [[ -d "$PWD/vendor/spire-sim/target/campaign-upstream/.git" ]]; then
        publish_cache_archive "$cache_dir/spire-upstream" "vendor/spire-sim/target/campaign-upstream"
    fi
fi

uv run --no-sync autospire model-info
if [[ $mode == cuda ]]; then
    uv run --no-sync python - <<'PY'
import torch

from autospire.runtime import require_free_threaded_runtime
from kernels.torch_device import cuda_active

require_free_threaded_runtime()
if not cuda_active():
    raise RuntimeError("PyTorch did not select a CUDA GPU")
value = torch.ones((32, 32), dtype=torch.bfloat16, device="cuda")
_ = (value @ value)[torch.tensor([0, 1], device="cuda")]
torch.cuda.synchronize()
print(f"PyTorch CUDA BF16 preflight passed on {torch.cuda.get_device_name(0)}")
PY
fi
