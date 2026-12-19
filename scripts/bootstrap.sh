#!/usr/bin/env bash
# One-command GPU server bootstrap, container updater, and .env initializer for AutoSpire.
# Usage:
#   curl -fsSL https://raw.githubusercontent.com/syntaxHighlight/AutoSpire/main/scripts/bootstrap.sh | bash
#   bash scripts/bootstrap.sh [--dir PATH] [--ref REF] [--cuda auto|cu132|cu126|cpu] [--update] [--init-env] [--no-prebuilt]
set -euo pipefail

REPO_URL="${AUTOSPIRE_REPO_URL:-https://github.com/syntaxHighlight/AutoSpire.git}"
RELEASE_BASE="${AUTOSPIRE_NATIVE_RELEASE_URL:-https://github.com/syntaxHighlight/AutoSpire/releases/download/native-prebuilt}"
TORCH_CU126_VERSION="${TORCH_CU126_VERSION:-2.14.1}"

TARGET_DIR=""
REF="main"
CUDA_MODE="auto"
DO_UPDATE=0
DO_INIT_ENV=0
NO_PREBUILT="${AUTOSPIRE_NO_PREBUILT:-0}"
SKIP_PREFLIGHT=0

usage() {
    cat <<'EOF'
AutoSpire 服务器一键安装与环境引导脚本

用法:
  bash scripts/bootstrap.sh [选项]
  curl -fsSL https://raw.githubusercontent.com/syntaxHighlight/AutoSpire/main/scripts/bootstrap.sh | bash -s -- [选项]

选项:
  --dir PATH                 安装或目标仓库目录（默认：当前仓库根，或 /root/autodl-tmp/AutoSpire，或 ./AutoSpire）
  --ref REF                  Git 分支、标签或提交（默认：main）
  --repo URL                 仓库地址（默认：https://github.com/syntaxHighlight/AutoSpire.git）
  --cuda auto|cu132|cu126|cpu
                             CUDA 选择模式（默认：auto，按 nvidia-smi 自动识别驱动版本与 BF16 能力）
  --update                   就地更新已有安装（兼容 Git 仓库与无 .git 的 Docker 容器）
  --init-env                 交互式或从当前环境变量安全写入 chmod 600 的 .env 后退出（可与其他参数组合）
  --no-prebuilt              跳过 GitHub Release 预编译原生库下载，强制本地编译
  --skip-preflight           跳过末尾 GPU / 原生扩展 / 存储连通性体检
  -h, --help                 显示本帮助
EOF
}

ONLY_INIT_ENV=0
ARG_COUNT=$#
while [[ $# -gt 0 ]]; do
    case "$1" in
        --dir) TARGET_DIR=$2; shift 2 ;;
        --ref) REF=$2; shift 2 ;;
        --repo) REPO_URL=$2; shift 2 ;;
        --cuda) CUDA_MODE=$2; shift 2 ;;
        --update) DO_UPDATE=1; shift ;;
        --init-env) DO_INIT_ENV=1; shift ;;
        --no-prebuilt) NO_PREBUILT=1; shift ;;
        --skip-preflight) SKIP_PREFLIGHT=1; shift ;;
        -h|--help) usage; exit 0 ;;
        *) echo "Unknown option: $1" >&2; usage >&2; exit 2 ;;
    esac
done

if [[ $DO_INIT_ENV -eq 1 && $DO_UPDATE -eq 0 && $ARG_COUNT -le 3 && $CUDA_MODE == auto ]]; then
    ONLY_INIT_ENV=1
fi

is_autospire_dir() {
    local d=$1
    [[ -f "$d/pyproject.toml" ]] && grep -q '^name = "autospire"' "$d/pyproject.toml"
}

if [[ -z $TARGET_DIR ]]; then
    if is_autospire_dir "$PWD"; then
        TARGET_DIR="$PWD"
    elif [[ -d /root/autodl-tmp && -w /root/autodl-tmp ]]; then
        TARGET_DIR="/root/autodl-tmp/AutoSpire"
    else
        TARGET_DIR="$PWD/AutoSpire"
    fi
fi

init_env_file() {
    local dir=$1
    local env_file="$dir/.env"
    mkdir -p "$dir"
    local storage="${AUTOSPIRE_STORAGE:-}"
    local endpoint="${AUTOSPIRE_S3_ENDPOINT:-}"
    local key_id="${AUTOSPIRE_S3_ACCESS_KEY_ID:-}"
    local secret="${AUTOSPIRE_S3_SECRET_ACCESS_KEY:-}"
    local region="${AUTOSPIRE_S3_REGION:-auto}"

    local tty_in="/dev/stdin"
    if [[ ! -t 0 && -r /dev/tty ]]; then
        tty_in="/dev/tty"
    fi

    if [[ -z $storage ]]; then
        if [[ -t 0 || -r /dev/tty ]]; then
            read -r -p "AUTOSPIRE_STORAGE (例如 s3://autospire): " storage < "$tty_in"
        fi
    fi
    if [[ -z $endpoint ]]; then
        if [[ -t 0 || -r /dev/tty ]]; then
            read -r -p "AUTOSPIRE_S3_ENDPOINT (例如 https://<account>.r2.cloudflarestorage.com): " endpoint < "$tty_in"
        fi
    fi
    if [[ -z $key_id ]]; then
        if [[ -t 0 || -r /dev/tty ]]; then
            read -r -p "AUTOSPIRE_S3_ACCESS_KEY_ID: " key_id < "$tty_in"
        fi
    fi
    if [[ -z $secret ]]; then
        if [[ -t 0 || -r /dev/tty ]]; then
            read -rs -p "AUTOSPIRE_S3_SECRET_ACCESS_KEY (隐藏输入): " secret < "$tty_in"
            echo >&2
        fi
    fi

    if [[ -z $storage || -z $endpoint || -z $key_id || -z $secret ]]; then
        echo "[bootstrap] Missing required S3/R2 env values; .env not written." >&2
        return 1
    fi

    local tmp
    tmp=$(mktemp "$dir/.env.tmp.XXXXXX")
    chmod 600 "$tmp"
    {
        printf 'AUTOSPIRE_STORAGE=%s\n' "$storage"
        printf 'AUTOSPIRE_S3_ENDPOINT=%s\n' "$endpoint"
        printf 'AUTOSPIRE_S3_ACCESS_KEY_ID=%s\n' "$key_id"
        printf 'AUTOSPIRE_S3_SECRET_ACCESS_KEY=%s\n' "$secret"
        if [[ -n $region && $region != auto ]]; then
            printf 'AUTOSPIRE_S3_REGION=%s\n' "$region"
        fi
    } > "$tmp"
    mv "$tmp" "$env_file"
    chmod 600 "$env_file"
    echo "[bootstrap] Wrote $env_file (chmod 600)"
}

if [[ $ONLY_INIT_ENV -eq 1 ]]; then
    init_env_file "$TARGET_DIR"
    exit 0
fi

detect_cuda_mode() {
    if [[ $CUDA_MODE != auto ]]; then
        echo "$CUDA_MODE"
        return 0
    fi
    if ! command -v nvidia-smi >/dev/null 2>&1; then
        echo "cpu"
        return 0
    fi
    if ! nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null |
        awk '$1 + 0 >= 8 { ready = 1 } END { exit !ready }'; then
        echo "[bootstrap] Detected GPU does not support native BF16 (compute capability < 8.0)." >&2
        exit 1
    fi
    local cuda_ver
    cuda_ver=$(nvidia-smi 2>/dev/null | sed -n 's/.*CUDA Version: \([0-9][0-9]*\.[0-9][0-9]*\).*/\1/p' | head -n 1)
    if [[ -z $cuda_ver ]]; then
        echo "cu132"
        return 0
    fi
    if awk -v v="$cuda_ver" 'BEGIN { exit !(v + 0 >= 13.0) }'; then
        echo "cu132"
    elif awk -v v="$cuda_ver" 'BEGIN { exit !(v + 0 >= 12.6) }'; then
        echo "cu126"
    else
        echo "[bootstrap] Unsupported host CUDA driver version: ${cuda_ver} (need >= 12.6)." >&2
        exit 1
    fi
}

RESOLVED_CUDA=$(detect_cuda_mode)
echo "[bootstrap] Target: $TARGET_DIR | Ref: $REF | Mode: $RESOLVED_CUDA"

# Redirect large caches to data disk when available (e.g. AutoDL /root/autodl-tmp).
CACHE_ROOT="${AUTOSPIRE_CACHE_ROOT:-}"
if [[ -z $CACHE_ROOT && -d /root/autodl-tmp && -w /root/autodl-tmp ]]; then
    CACHE_ROOT="/root/autodl-tmp/autospire-cache"
fi
if [[ -n $CACHE_ROOT ]]; then
    mkdir -p "$CACHE_ROOT/uv" "$CACHE_ROOT/triton" "$CACHE_ROOT/inductor"
    export UV_CACHE_DIR="${UV_CACHE_DIR:-$CACHE_ROOT/uv}"
    export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-$CACHE_ROOT/triton}"
    export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-$CACHE_ROOT/inductor}"
fi

# Ensure uv is available.
if ! command -v uv >/dev/null 2>&1; then
    echo "[bootstrap] Installing uv..."
    curl --proto '=https' -fsSL https://astral.sh/uv/install.sh | sh
    export PATH="$HOME/.local/bin:$PATH"
fi

# Clone or update repository (supports both git clones and Docker containers without .git).
sync_from_tarball() {
    local dest=$1
    local ref=$2
    local repo_base="${REPO_URL%.git}"
    local tar_url="${repo_base}/archive/${ref}.tar.gz"
    local tmp
    tmp=$(mktemp -d)
    trap 'rm -rf "$tmp"' RETURN
    echo "[bootstrap] Downloading source archive: $tar_url"
    curl -fsSL "$tar_url" -o "$tmp/src.tar.gz"
    tar -xzf "$tmp/src.tar.gz" -C "$tmp"
    local extracted
    extracted=$(find "$tmp" -mindepth 1 -maxdepth 1 -type d | head -n 1)
    if [[ -z $extracted ]]; then
        echo "[bootstrap] Failed to extract source archive." >&2
        exit 1
    fi
    for item in src configs scripts .python-version pyproject.toml uv.lock; do
        if [[ -e "$extracted/$item" ]]; then
            rm -rf "$dest/$item"
            cp -a "$extracted/$item" "$dest/$item"
        fi
    done
    mkdir -p "$dest/data/static"
    if [[ -f "$extracted/data/static/v114-mechanisms.json" ]]; then
        cp -a "$extracted/data/static/v114-mechanisms.json" "$dest/data/static/v114-mechanisms.json"
    fi
    for sub in tools campaign spire_native versions; do
        if [[ -e "$extracted/vendor/spire-sim/$sub" ]]; then
            mkdir -p "$dest/vendor/spire-sim"
            rm -rf "$dest/vendor/spire-sim/$sub"
            cp -a "$extracted/vendor/spire-sim/$sub" "$dest/vendor/spire-sim/$sub"
        fi
    done
}

if [[ ! -d "$TARGET_DIR" ]]; then
    mkdir -p "$(dirname "$TARGET_DIR")"
    echo "[bootstrap] Cloning $REPO_URL ($REF) -> $TARGET_DIR"
    git clone --branch "$REF" --single-branch "$REPO_URL" "$TARGET_DIR" 2>/dev/null || {
        git clone "$REPO_URL" "$TARGET_DIR"
        git -C "$TARGET_DIR" checkout "$REF"
    }
elif [[ $DO_UPDATE -eq 1 ]]; then
    if [[ -d "$TARGET_DIR/.git" ]]; then
        if [[ -n $(git -C "$TARGET_DIR" status --porcelain) ]]; then
            echo "[bootstrap] Working tree in $TARGET_DIR is dirty; commit or stash changes before --update." >&2
            exit 1
        fi
        echo "[bootstrap] Updating git checkout to $REF..."
        git -C "$TARGET_DIR" fetch origin "$REF"
        git -C "$TARGET_DIR" checkout "$REF"
        git -C "$TARGET_DIR" pull --ff-only origin "$REF" 2>/dev/null || true
    else
        sync_from_tarball "$TARGET_DIR" "$REF"
    fi
fi

cd "$TARGET_DIR"
mkdir -p .local/runtime
unset VIRTUAL_ENV
export UV_PROJECT_ENVIRONMENT="$PWD/.venv"
python_spec=$(cat .python-version)

echo "[bootstrap] Syncing Python dependencies ($python_spec)..."
uv sync --project . --locked --inexact --no-dev --python "$python_spec"

if [[ $RESOLVED_CUDA == cu126 ]]; then
    echo "[bootstrap] Installing CUDA 12.6 PyTorch compatibility build (torch==${TORCH_CU126_VERSION})..."
    uv pip install --python .venv/bin/python --index-url https://download.pytorch.org/whl/cu126 "torch==${TORCH_CU126_VERSION}"
fi

# Verify or obtain native Rust extension.
sim="vendor/spire-sim"
release="$sim/target/campaign/release"
verify_native() {
    [[ -e "$release/_spire_native.so" ]] &&
        .venv/bin/python -c 'from autospire.engine.native_ext import load_native_extension; load_native_extension()' >/dev/null 2>&1
}

download_prebuilt_native() {
    [[ "$NO_PREBUILT" != "1" ]] || return 1
    [[ "$(uname -s)" == "Linux" && "$(uname -m)" == "x86_64" ]] || return 1
    .venv/bin/python - <<'PY' || return 1
import platform, sys
lib, ver = platform.libc_ver()
parts = tuple(int(x) for x in ver.split(".")[:2]) if ver else (0, 0)
sys.exit(0 if lib == "glibc" and parts >= (2, 35) else 1)
PY
    local key
    key=$(.venv/bin/python "$sim/tools/build_campaign.py" --print-portable-key) || return 1
    local tmp
    tmp=$(mktemp -d)
    trap 'rm -rf "$tmp"' RETURN
    echo "[bootstrap] Checking prebuilt native extension: ${key}.tar.gz"
    curl -fsSL "${RELEASE_BASE}/${key}.tar.gz" -o "$tmp/${key}.tar.gz" || return 1
    curl -fsSL "${RELEASE_BASE}/${key}.tar.gz.sha256" -o "$tmp/${key}.tar.gz.sha256" || return 1
    (cd "$tmp" && sha256sum -c "${key}.tar.gz.sha256" >/dev/null) || return 1
    mkdir -p "$release"
    tar -xzf "$tmp/${key}.tar.gz" -C "$release"
    verify_native
}

native_key=$(.venv/bin/python "$sim/tools/build_campaign.py" --print-native-key)
stamp="$release/.autospire-native-hash"

if [[ -f $stamp && $(cat "$stamp") == "$native_key" ]] && verify_native; then
    echo "[bootstrap] Reusing native extension ($native_key)"
elif [[ $DO_UPDATE -eq 1 && ! -f $stamp ]] && verify_native && [[ ! -d "$sim/target/campaign-build" ]]; then
    echo "[bootstrap] Reusing container native extension"
elif download_prebuilt_native; then
    echo "$native_key" > "$stamp"
    echo "[bootstrap] Installed prebuilt native extension"
else
    echo "[bootstrap] Prebuilt native extension unavailable; building locally..."
    if ! command -v cargo >/dev/null 2>&1; then
        export CARGO_HOME="$PWD/.local/runtime/cargo"
        export RUSTUP_HOME="$PWD/.local/runtime/rustup"
        export PATH="$CARGO_HOME/bin:$PATH"
        if ! command -v cargo >/dev/null 2>&1; then
            curl --proto '=https' -fsSL https://sh.rustup.rs | sh -s -- -y --no-modify-path --profile minimal --default-toolchain stable
        fi
    fi
    env -u PYTHON_GIL .venv/bin/python "$sim/tools/build_campaign.py" --python "$PWD/.venv/bin/python"
    verify_native
    echo "$native_key" > "$stamp"
fi

if [[ $DO_INIT_ENV -eq 1 ]]; then
    init_env_file "$PWD"
fi

# Write shell environment helper.
device="cuda"
if [[ $RESOLVED_CUDA == cpu ]]; then
    device="cpu"
fi
env_sh="$PWD/.local/runtime/env.sh"
{
    printf 'export PATH=%q:"$PATH"\n' "$PWD/.venv/bin"
    printf 'export AUTOSPIRE_DEVICE=%q PYTHON_GIL=0 TRITON_DEFAULT_FP_FUSION=1\n' "$device"
    printf 'export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True\n'
    if [[ -n ${UV_CACHE_DIR:-} ]]; then printf 'export UV_CACHE_DIR=%q\n' "$UV_CACHE_DIR"; fi
    if [[ -n ${TRITON_CACHE_DIR:-} ]]; then printf 'export TRITON_CACHE_DIR=%q\n' "$TRITON_CACHE_DIR"; fi
    if [[ -n ${TORCHINDUCTOR_CACHE_DIR:-} ]]; then printf 'export TORCHINDUCTOR_CACHE_DIR=%q\n' "$TORCHINDUCTOR_CACHE_DIR"; fi
} > "$env_sh"

if [[ $SKIP_PREFLIGHT -eq 0 ]]; then
    echo "[bootstrap] Running preflight checks..."
    AUTOSPIRE_DEVICE="$device" .venv/bin/python - <<'PY'
import os, torch
from autospire.runtime import require_free_threaded_runtime
from autospire.engine.native_ext import load_native_extension

require_free_threaded_runtime()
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
    if [[ -f "$PWD/.env" || -n ${AUTOSPIRE_STORAGE:-} ]]; then
        .venv/bin/autospire storage ls || echo "[bootstrap] Warning: storage check failed (verify .env credentials)." >&2
    fi
fi

cat <<EOF

[bootstrap] AutoSpire ready in $PWD
Next steps:
  source "$env_sh"
  # If .env is not configured yet:
  bash scripts/bootstrap.sh --init-env
  # Start training in tmux:
  tmux new -s train 'source "$env_sh" && autospire train R1'
EOF
