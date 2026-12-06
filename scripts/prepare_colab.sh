#!/usr/bin/env bash
set -euo pipefail

usage() {
    printf 'Usage: bash scripts/prepare_colab.sh {cpu|cuda} /path/to/game-dlls\n' >&2
    exit 2
}

[[ $# == 2 ]] || usage
mode=$1
game_dir=$(realpath "$2")
[[ $mode == cpu || $mode == cuda ]] || usage
[[ -f "$game_dir/sts2.dll" ]] || { printf 'Missing original sts2.dll in %s\n' "$game_dir" >&2; exit 1; }
if [[ $(uname -m) == x86_64 && $(file -b "$game_dir/sts2.dll") == *Aarch64* ]]; then
    printf 'This Colab VM is x86-64. Supply the original sts2.dll from the matching Linux x86-64 Steam depot.\n' >&2
    exit 1
fi

cd "$(dirname "${BASH_SOURCE[0]}")/.."
runtime="$PWD/.local/runtime"
export DOTNET_CLI_HOME="$runtime/dotnet-home"
export NUGET_PACKAGES="$PWD/.local/cache/nuget"
export CARGO_HOME="$runtime/cargo"
export RUSTUP_HOME="$runtime/rustup"
export PATH="$runtime/dotnet:$CARGO_HOME/bin:$PATH"
mkdir -p "$runtime" "$NUGET_PACKAGES"

# .NET 9 cannot walk up from Colab's cgroup mount root. Give GC the memory
# limit directly so startup does not use that probe.
memory_bytes=$(( $(getconf _PHYS_PAGES) * $(getconf PAGE_SIZE) ))
for memory_file in /var/colab/cgroup/jupyter-children/memory.max /sys/fs/cgroup/memory.max; do
    [[ -r $memory_file ]] || continue
    read -r limit < "$memory_file"
    if [[ $limit != max ]] && (( limit < memory_bytes )); then
        memory_bytes=$limit
    fi
done
printf 'export DOTNET_GCTotalPhysicalMemory=0x%x\nexport DOTNET_ROLL_FORWARD=LatestPatch\nexport PATH=%q:"$PATH"\n' \
    "$memory_bytes" "$runtime/uv" > "$runtime/colab-env.sh"
source "$runtime/colab-env.sh"

extras=()
if [[ $mode == cuda ]]; then
    if ! nvidia-smi --query-gpu=compute_cap --format=csv,noheader | awk '$1 + 0 >= 8 { ready = 1 } END { exit !ready }'; then
        printf 'CUDA training requires an NVIDIA GPU with native BF16 support (SM 8.0 or newer).\n' >&2
        exit 1
    fi
    extras+=(--extra cuda)
    export MLX_ENABLE_TF32=0
fi

if [[ ! -x "$runtime/dotnet/dotnet" ]] || ! dotnet --list-sdks | grep -q '^9\.0\.321 '; then
    curl --fail --silent --show-error --location https://dot.net/v1/dotnet-install.sh |
        bash -s -- --version 9.0.321 --install-dir "$runtime/dotnet" --no-path
fi
if [[ ! -x "$CARGO_HOME/bin/cargo" ]]; then
    curl --fail --silent --show-error --location https://sh.rustup.rs |
        sh -s -- -y --profile minimal --default-toolchain 1.95.0 --no-modify-path
fi
if [[ ! -x "$runtime/uv/uv" ]]; then
    curl --fail --silent --show-error --location https://astral.sh/uv/0.13.13/install.sh |
        UV_INSTALL_DIR="$runtime/uv" UV_UNMANAGED_INSTALL="$runtime/uv" sh
fi

bash vendor/sts2-cli/setup.sh "$game_dir"
uv sync --locked --no-dev --python "$(cat .python-version)" "${extras[@]}"
uv run --no-sync autospire model-info
if [[ $mode == cuda ]]; then
    uv run --no-sync python - <<'PY'
from mlx import core as mx

from autospire.runtime import require_free_threaded_runtime
from kernels.mlx_device import cuda_active

require_free_threaded_runtime()
if not cuda_active():
    raise RuntimeError("MLX did not select a CUDA GPU")
value = mx.ones((32, 32), dtype=mx.bfloat16)
mx.eval(mx.take(value @ value, mx.array([0, 1]), axis=0))
print("MLX CUDA BF16 and NVRTC preflight passed")
PY
fi
