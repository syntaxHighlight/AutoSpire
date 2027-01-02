#!/usr/bin/env bash
# Shared runtime environment defaults, compatibility versions, and CUDA SM>=8.0 / BF16 preflight helpers.
# Sourced by scripts/prepare_colab.sh and scripts/bootstrap.sh (after repo checkout).

TORCH_CU126_VERSION="${TORCH_CU126_VERSION:-2.14.1}"

autospire_write_runtime_env() {
    local device=$1
    printf 'export AUTOSPIRE_DEVICE=%q PYTHON_GIL=0 TRITON_DEFAULT_FP_FUSION=1\n' "$device"
    printf 'export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True\n'
}

autospire_require_sm80() {
    if ! nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null |
        awk '$1 + 0 >= 8 { ready = 1 } END { exit !ready }'; then
        echo 'CUDA training requires native BF16 support (SM 8.0 or newer).' >&2
        return 1
    fi
}

autospire_cuda_bf16_preflight() {
    local python_bin=$1
    local device=${2:-cuda}
    local check_native=${3:-0}
    AUTOSPIRE_DEVICE="$device" PYTHON_GIL=0 "$python_bin" - "$check_native" <<'PY'
import os, sys, torch
from autospire.runtime import require_free_threaded_runtime

require_free_threaded_runtime()
if sys.argv[1] == "1":
    from autospire.engine.native import load_native_extension
    load_native_extension()
dev = os.environ.get("AUTOSPIRE_DEVICE", "cpu")
if dev == "cuda":
    x = torch.ones((32, 32), dtype=torch.bfloat16, device="cuda")
    _ = (x @ x)[torch.tensor([0, 1], device="cuda")]
    torch.cuda.synchronize()
    print("[preflight] GPU OK:", torch.cuda.get_device_name(0), torch.__version__, torch.version.cuda)
else:
    print("[preflight] CPU OK:", torch.__version__)
PY
}
