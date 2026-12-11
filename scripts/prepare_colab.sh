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
if [[ $(uname -m) == x86_64 ]]; then
    if ! python3 - "$game_dir/sts2.dll" <<'PY'
import sys

with open(sys.argv[1], "rb") as stream:
    data = stream.read(4096)
if data[:2] == b"MZ" and len(data) >= 64:
    pe = int.from_bytes(data[60:64], "little")
    if data[pe:pe + 4] == b"PE\0\0" and int.from_bytes(data[pe + 4:pe + 6], "little") == 0xAA64:
        sys.exit(1)
PY
    then
        printf 'This Colab VM is x86-64. Supply the original sts2.dll from the matching Linux x86-64 Steam depot.\n' >&2
        exit 1
    fi
fi

cd "$(dirname "${BASH_SOURCE[0]}")/.."
runtime="$PWD/.local/runtime"
export DOTNET_CLI_HOME="$runtime/dotnet-home"
export NUGET_PACKAGES="$PWD/.local/cache/nuget"
export PATH="$runtime/dotnet:$runtime/uv:$PATH"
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
printf 'export DOTNET_GCTotalPhysicalMemory=0x%x\nexport DOTNET_ROLL_FORWARD=LatestPatch\nexport PYTHON_GIL=0\nexport TRITON_DEFAULT_FP_FUSION=1\nexport PATH=%q:%q:"$PATH"\n' \
    "$memory_bytes" "$runtime/dotnet" "$runtime/uv" > "$runtime/colab-env.sh"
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

if ! command -v dotnet >/dev/null 2>&1 || ! dotnet --list-sdks 2>/dev/null | grep -q '^9\.0\.'; then
    curl --fail --silent --show-error --location https://dot.net/v1/dotnet-install.sh |
        bash -s -- --channel 9.0 --install-dir "$runtime/dotnet" --no-path
fi
python_spec=$(cat .python-version)
if ! command -v uv >/dev/null 2>&1 || (
    ! uv python find "$python_spec" >/dev/null 2>&1 &&
    ! uv python list --only-downloads "$python_spec" 2>/dev/null | grep -q 'cpython-'
); then
    curl --fail --silent --show-error --location https://astral.sh/uv/install.sh |
        UV_INSTALL_DIR="$runtime/uv" UV_UNMANAGED_INSTALL="$runtime/uv" sh
fi

bash vendor/sts2-cli/setup.sh "$game_dir"
uv sync --locked --no-dev --python "$python_spec"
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
