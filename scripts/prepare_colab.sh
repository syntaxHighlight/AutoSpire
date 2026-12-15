#!/usr/bin/env bash
set -euo pipefail

usage() {
    printf 'Usage: bash scripts/prepare_colab.sh {cpu|cuda}\n' >&2
    exit 2
}

[[ $# == 1 ]] || usage
mode=$1
[[ $mode == cpu || $mode == cuda ]] || usage

cd "$(dirname "${BASH_SOURCE[0]}")/.."
runtime="$PWD/.local/runtime"
export CARGO_HOME="${CARGO_HOME:-$HOME/.cargo}"
export RUSTUP_HOME="${RUSTUP_HOME:-$HOME/.rustup}"
export PATH="$CARGO_HOME/bin:$runtime/uv:$PATH"
mkdir -p "$runtime"

printf 'export PYTHON_GIL=0\nexport TRITON_DEFAULT_FP_FUSION=1\nexport PATH=%q:%q:"$PATH"\n' \
    "$CARGO_HOME/bin" "$runtime/uv" > "$runtime/colab-env.sh"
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

if ! command -v cargo >/dev/null 2>&1; then
    curl --proto '=https' --tlsv1.2 --fail --silent --show-error https://sh.rustup.rs |
        sh -s -- -y --profile minimal --default-toolchain stable
    export PATH="$CARGO_HOME/bin:$PATH"
fi

python_spec=$(cat .python-version)
if ! command -v uv >/dev/null 2>&1 || (
    ! uv python find "$python_spec" >/dev/null 2>&1 &&
    ! uv python list --only-downloads "$python_spec" 2>/dev/null | grep -q 'cpython-'
); then
    curl --fail --silent --show-error --location https://astral.sh/uv/install.sh |
        UV_INSTALL_DIR="$runtime/uv" UV_UNMANAGED_INSTALL="$runtime/uv" sh
fi

uv sync --locked --no-dev --python "$python_spec"
PYO3_PYTHON="$PWD/.venv/bin/python" env -u PYTHON_GIL "$PWD/.venv/bin/python" vendor/spire-sim/tools/build_campaign.py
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
