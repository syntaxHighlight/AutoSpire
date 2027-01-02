#!/usr/bin/env bash
# One-command GPU server bootstrap, container updater, and .env initializer for AutoSpire.
# Usage:
#   curl -fsSL https://raw.githubusercontent.com/syntaxHighlight/AutoSpire/main/scripts/bootstrap.sh | bash
#   bash scripts/bootstrap.sh [--dir PATH] [--ref REF] [--cuda auto|cu132|cu126|cpu] [--update] [--init-env] [--no-prebuilt]
set -euo pipefail

REPO_URL="${AUTOSPIRE_REPO_URL:-https://github.com/syntaxHighlight/AutoSpire.git}"
RELEASE_BASE="${AUTOSPIRE_NATIVE_RELEASE_URL:-https://github.com/syntaxHighlight/AutoSpire/releases/download/native-prebuilt}"
# Defaulted by scripts/env_defaults.sh after repo checkout unless overridden by caller env.
TORCH_CU126_VERSION="${TORCH_CU126_VERSION:-}"

TARGET_DIR=""
REF="main"
CUDA_MODE="auto"
DO_UPDATE=0
DO_INIT_ENV=0
NO_PREBUILT="${AUTOSPIRE_NO_PREBUILT:-0}"
SKIP_PREFLIGHT=0
MIRROR_MODE="${AUTOSPIRE_MIRROR:-}"
GH_PROXY="${AUTOSPIRE_GH_PROXY:-}"
PYTHON_MIRROR="${AUTOSPIRE_PYTHON_MIRROR:-}"
PYTORCH_CU126_INDEX="${AUTOSPIRE_PYTORCH_CU126_INDEX:-https://download.pytorch.org/whl/cu126}"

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
  --mirror [cn|tuna|aliyun|URL]
                             启用国内或自定义 PyPI / Python / PyTorch / Rust 镜像（等价于 AUTOSPIRE_MIRROR；缺省值 cn）
  --gh-proxy URL             为 GitHub 仓库与预编译 Release 下载加镜像前缀（例如 https://gh-proxy.org/）
  --update                   就地更新已有安装（Git 工作树按快进更新；无 .git 容器需具备安装身份标记）
  --init-env                 交互式或从当前环境变量安全写入 chmod 600 的 .env 后退出（可与其他参数组合）
  --no-prebuilt              跳过 GitHub Release 预编译原生库下载，强制本地编译
  --skip-preflight           跳过末尾 GPU / 原生扩展 / 存储连通性体检
  -h, --help                 显示本帮助
EOF
}

configure_mirrors() {
    if [[ -n $MIRROR_MODE ]]; then
        case "$MIRROR_MODE" in
            cn|tuna)
                export UV_DEFAULT_INDEX="${UV_DEFAULT_INDEX:-https://pypi.tuna.tsinghua.edu.cn/simple}"
                PYTHON_MIRROR="${PYTHON_MIRROR:-https://mirror.nju.edu.cn/github-release/astral-sh/python-build-standalone}"
                PYTORCH_CU126_INDEX="${AUTOSPIRE_PYTORCH_CU126_INDEX:-https://mirrors.nju.edu.cn/pytorch/whl/cu126}"
                export RUSTUP_DIST_SERVER="${RUSTUP_DIST_SERVER:-https://mirrors.tuna.tsinghua.edu.cn/rustup}"
                export RUSTUP_UPDATE_ROOT="${RUSTUP_UPDATE_ROOT:-https://mirrors.tuna.tsinghua.edu.cn/rustup/rustup}"
                export CARGO_REGISTRIES_CRATES_IO_PROTOCOL="${CARGO_REGISTRIES_CRATES_IO_PROTOCOL:-sparse}"
                export CARGO_REGISTRIES_TUNA_INDEX="${CARGO_REGISTRIES_TUNA_INDEX:-sparse+https://mirrors.tuna.tsinghua.edu.cn/crates.io-index/}"
                export CARGO_SOURCE_CRATES_IO_REPLACE_WITH="${CARGO_SOURCE_CRATES_IO_REPLACE_WITH:-tuna}"
                ;;
            aliyun)
                export UV_DEFAULT_INDEX="${UV_DEFAULT_INDEX:-https://mirrors.aliyun.com/pypi/simple}"
                PYTHON_MIRROR="${PYTHON_MIRROR:-https://mirror.nju.edu.cn/github-release/astral-sh/python-build-standalone}"
                PYTORCH_CU126_INDEX="${AUTOSPIRE_PYTORCH_CU126_INDEX:-https://mirrors.aliyun.com/pytorch-wheels/cu126/}"
                export RUSTUP_DIST_SERVER="${RUSTUP_DIST_SERVER:-https://mirrors.tuna.tsinghua.edu.cn/rustup}"
                export RUSTUP_UPDATE_ROOT="${RUSTUP_UPDATE_ROOT:-https://mirrors.tuna.tsinghua.edu.cn/rustup/rustup}"
                export CARGO_REGISTRIES_CRATES_IO_PROTOCOL="${CARGO_REGISTRIES_CRATES_IO_PROTOCOL:-sparse}"
                export CARGO_REGISTRIES_TUNA_INDEX="${CARGO_REGISTRIES_TUNA_INDEX:-sparse+https://mirrors.tuna.tsinghua.edu.cn/crates.io-index/}"
                export CARGO_SOURCE_CRATES_IO_REPLACE_WITH="${CARGO_SOURCE_CRATES_IO_REPLACE_WITH:-tuna}"
                ;;
            http://*|https://*)
                export UV_DEFAULT_INDEX="$MIRROR_MODE"
                ;;
            *)
                echo "[bootstrap] Unsupported --mirror value: $MIRROR_MODE (use cn, tuna, aliyun, or an http(s) PyPI index URL)" >&2
                exit 2
                ;;
        esac
        if [[ -n $PYTHON_MIRROR ]]; then
            export UV_PYTHON_INSTALL_MIRROR="$PYTHON_MIRROR"
        fi
    fi

    if [[ -n $GH_PROXY ]]; then
        GH_PROXY="${GH_PROXY%/}/"
    fi
}

gh_url() {
    local url=$1
    if [[ -n $GH_PROXY && $url == https://github.com/* ]]; then
        printf '%s%s' "$GH_PROXY" "$url"
    else
        printf '%s' "$url"
    fi
}

is_autospire_dir() {
    local d=$1
    [[ -f "$d/pyproject.toml" ]] && grep -q '^name = "autospire"' "$d/pyproject.toml"
}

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

# Clone or update repository (supports git clones/worktrees and marked non-git container installs).
canonical_dir() {
    (cd "$1" && pwd -P)
}

is_git_worktree_root() {
    local d=$1
    command -v git >/dev/null 2>&1 || return 1
    local toplevel
    toplevel=$(git -C "$d" rev-parse --show-toplevel 2>/dev/null) || return 1
    [[ -n $toplevel ]] && [[ "$(canonical_dir "$d")" == "$(canonical_dir "$toplevel")" ]]
}

is_container_install_dir() {
    local d=$1
    is_autospire_dir "$d" || return 1
    [[ ! -e "$d/.git" ]] || return 1
    [[ -f "$d/.autospire-container" && ! -L "$d/.autospire-container" ]]
}

update_git_worktree() {
    local dir=$1
    local ref=$2
    local status_out
    status_out=$(git -C "$dir" status --porcelain --untracked-files=normal)
    if [[ -n $status_out ]]; then
        echo "[bootstrap] Working tree in $dir is dirty; commit or stash changes before --update." >&2
        return 1
    fi
    echo "[bootstrap] Updating git checkout to $ref..."
    git -C "$dir" fetch origin "$ref"
    if git -C "$dir" show-ref --verify --quiet "refs/heads/$ref"; then
        if ! git -C "$dir" merge-base --is-ancestor "refs/heads/$ref" FETCH_HEAD; then
            echo "[bootstrap] Cannot fast-forward branch '$ref' in $dir to origin/$ref; aborting without modifying files." >&2
            return 1
        fi
        git -C "$dir" checkout "$ref"
        git -C "$dir" merge --ff-only FETCH_HEAD
    elif git -C "$dir" show-ref --verify --quiet "refs/remotes/origin/$ref" \
        && [[ "$(git -C "$dir" rev-parse "refs/remotes/origin/$ref")" == "$(git -C "$dir" rev-parse FETCH_HEAD)" ]]; then
        git -C "$dir" checkout --track "origin/$ref"
    else
        git -C "$dir" checkout --detach FETCH_HEAD
    fi
}

sync_from_tarball() {
    local dest=$1
    local ref=$2
    local repo_base="${REPO_URL%.git}"
    local tar_url="${repo_base}/archive/${ref}.tar.gz"
    local tmp
    tmp=$(mktemp -d)
    echo "[bootstrap] Downloading source archive: $tar_url"
    if ! curl -fsSL "$tar_url" -o "$tmp/src.tar.gz"; then
        rm -rf "$tmp"
        return 1
    fi
    if ! tar -xzf "$tmp/src.tar.gz" -C "$tmp"; then
        rm -rf "$tmp"
        return 1
    fi
    local extracted
    extracted=$(find "$tmp" -mindepth 1 -maxdepth 1 -type d | head -n 1)
    if [[ -z $extracted ]] || ! is_autospire_dir "$extracted"; then
        echo "[bootstrap] Failed to extract valid AutoSpire source archive." >&2
        rm -rf "$tmp"
        return 1
    fi
    for item in src configs scripts .python-version pyproject.toml uv.lock; do
        if [[ -e "$extracted/$item" ]]; then
            rm -rf "$dest/$item"
            cp -a "$extracted/$item" "$dest/$item"
        fi
    done
    if [[ -d "$extracted/data/static" ]]; then
        mkdir -p "$dest/data"
        rm -rf "$dest/data/static"
        cp -a "$extracted/data/static" "$dest/data/static"
    fi
    for sub in tools campaign spire_native versions; do
        if [[ -e "$extracted/vendor/spire-sim/$sub" ]]; then
            mkdir -p "$dest/vendor/spire-sim"
            rm -rf "$dest/vendor/spire-sim/$sub"
            cp -a "$extracted/vendor/spire-sim/$sub" "$dest/vendor/spire-sim/$sub"
        fi
    done
    rm -rf "$tmp"
}

update_existing_install() {
    local dir=$1
    local ref=$2
    if is_git_worktree_root "$dir"; then
        update_git_worktree "$dir" "$ref"
    elif [[ -e "$dir/.git" ]]; then
        echo "[bootstrap] $dir contains .git metadata but is not a valid Git worktree root; refusing to overwrite." >&2
        return 1
    elif command -v git >/dev/null 2>&1 && [[ "$(git -C "$dir" rev-parse --is-inside-work-tree 2>/dev/null || true)" == "true" ]]; then
        echo "[bootstrap] $dir is inside a Git working tree, not its root; pass the worktree root via --dir." >&2
        return 1
    elif is_container_install_dir "$dir"; then
        sync_from_tarball "$dir" "$ref"
    else
        echo "[bootstrap] $dir is neither a Git worktree root nor a marked container installation; refusing to overwrite." >&2
        echo "[bootstrap] For container-managed installs without .git, create $dir/.autospire-container to opt into tarball updates." >&2
        return 1
    fi
}

main() {
    local only_init_env=0
    local has_other_flags=0
    while [[ $# -gt 0 ]]; do
        case "$1" in
            --dir) TARGET_DIR=$2; shift 2 ;;
            --ref) REF=$2; has_other_flags=1; shift 2 ;;
            --repo) REPO_URL=$2; has_other_flags=1; shift 2 ;;
            --cuda) CUDA_MODE=$2; has_other_flags=1; shift 2 ;;
            --mirror)
                has_other_flags=1
                if [[ $# -ge 2 && $2 != -* ]]; then
                    MIRROR_MODE=$2
                    shift 2
                else
                    MIRROR_MODE="cn"
                    shift
                fi
                ;;
            --mirror=*) MIRROR_MODE=${1#*=}; has_other_flags=1; shift ;;
            --gh-proxy) GH_PROXY=$2; has_other_flags=1; shift 2 ;;
            --gh-proxy=*) GH_PROXY=${1#*=}; has_other_flags=1; shift ;;
            --update) DO_UPDATE=1; has_other_flags=1; shift ;;
            --init-env) DO_INIT_ENV=1; shift ;;
            --no-prebuilt) NO_PREBUILT=1; has_other_flags=1; shift ;;
            --skip-preflight) SKIP_PREFLIGHT=1; has_other_flags=1; shift ;;
            -h|--help) usage; exit 0 ;;
            *) echo "Unknown option: $1" >&2; usage >&2; exit 2 ;;
        esac
    done

    configure_mirrors
    REPO_URL=$(gh_url "$REPO_URL")
    RELEASE_BASE=$(gh_url "$RELEASE_BASE")

    if [[ $DO_INIT_ENV -eq 1 && $has_other_flags -eq 0 ]]; then
        only_init_env=1
    fi

    if [[ -z $TARGET_DIR ]]; then
        if is_autospire_dir "$PWD"; then
            TARGET_DIR="$PWD"
        elif [[ -d /root/autodl-tmp && -w /root/autodl-tmp ]]; then
            TARGET_DIR="/root/autodl-tmp/AutoSpire"
        else
            TARGET_DIR="$PWD/AutoSpire"
        fi
    fi

    if [[ $only_init_env -eq 1 ]]; then
        init_env_file "$TARGET_DIR"
        exit 0
    fi

    local resolved_cuda
    resolved_cuda=$(detect_cuda_mode)
    echo "[bootstrap] Target: $TARGET_DIR | Ref: $REF | Mode: $resolved_cuda"

    # Redirect large caches to data disk when available (e.g. AutoDL /root/autodl-tmp).
    local cache_root="${AUTOSPIRE_CACHE_ROOT:-}"
    if [[ -z $cache_root && -d /root/autodl-tmp && -w /root/autodl-tmp ]]; then
        cache_root="/root/autodl-tmp/autospire-cache"
    fi
    if [[ -n $cache_root ]]; then
        mkdir -p "$cache_root/uv" "$cache_root/triton" "$cache_root/inductor"
        export UV_CACHE_DIR="${UV_CACHE_DIR:-$cache_root/uv}"
        export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-$cache_root/triton}"
        export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-$cache_root/inductor}"
    fi

    # Ensure uv is available.
    if ! command -v uv >/dev/null 2>&1; then
        echo "[bootstrap] Installing uv..."
        if [[ -n ${UV_DEFAULT_INDEX:-} ]] && command -v python3 >/dev/null 2>&1 && python3 -m pip --version >/dev/null 2>&1; then
            python3 -m pip install --user -i "$UV_DEFAULT_INDEX" uv || curl --proto '=https' -fsSL https://astral.sh/uv/install.sh | sh
        else
            curl --proto '=https' -fsSL https://astral.sh/uv/install.sh | sh
        fi
        export PATH="$HOME/.local/bin:$PATH"
    fi

    if [[ ! -d "$TARGET_DIR" ]]; then
        mkdir -p "$(dirname "$TARGET_DIR")"
        echo "[bootstrap] Cloning $REPO_URL ($REF) -> $TARGET_DIR"
        git clone --branch "$REF" --single-branch "$REPO_URL" "$TARGET_DIR" 2>/dev/null || {
            git clone "$REPO_URL" "$TARGET_DIR"
            git -C "$TARGET_DIR" checkout "$REF"
        }
    elif [[ $DO_UPDATE -eq 1 ]]; then
        update_existing_install "$TARGET_DIR" "$REF"
    fi

    cd "$TARGET_DIR"
    # shellcheck source=scripts/env_defaults.sh
    source scripts/env_defaults.sh
    mkdir -p .local/runtime
    unset VIRTUAL_ENV
    export UV_PROJECT_ENVIRONMENT="$PWD/.venv"
    local python_spec
    python_spec=$(cat .python-version)

    echo "[bootstrap] Syncing Python dependencies ($python_spec)..."
    if [[ -n $PYTHON_MIRROR && ! -x .venv/bin/python ]]; then
        uv python install --mirror "$PYTHON_MIRROR" "$python_spec" || true
    fi
    if [[ -n ${UV_DEFAULT_INDEX:-} ]]; then
        uv venv --allow-existing --python "$python_spec" .venv
        local req_tmp
        req_tmp=$(mktemp)
        uv export --frozen --no-dev --no-emit-project --no-hashes -o "$req_tmp"
        uv pip install --python .venv/bin/python --default-index "$UV_DEFAULT_INDEX" -r "$req_tmp"
        rm -f "$req_tmp"
        uv pip install --python .venv/bin/python --no-deps -e .
    else
        uv sync --project . --locked --inexact --no-dev --python "$python_spec"
    fi

    if [[ $resolved_cuda == cu126 ]]; then
        echo "[bootstrap] Installing CUDA 12.6 PyTorch compatibility build (torch==${TORCH_CU126_VERSION})..."
        uv pip install --python .venv/bin/python --index-url "$PYTORCH_CU126_INDEX" "torch==${TORCH_CU126_VERSION}"
    fi

    # Verify or obtain native Rust extension.
    local ensure_args=(
        --ensure-native
        --python "$PWD/.venv/bin/python"
        --release-base "$RELEASE_BASE"
        --runtime-dir "$PWD/.local/runtime"
    )
    if [[ $NO_PREBUILT == 1 ]]; then ensure_args+=(--no-prebuilt); fi
    if [[ $DO_UPDATE -eq 1 ]]; then ensure_args+=(--allow-unstamped); fi
    env -u PYTHON_GIL .venv/bin/python vendor/spire-sim/tools/build_campaign.py "${ensure_args[@]}"

    if [[ $DO_INIT_ENV -eq 1 ]]; then
        init_env_file "$PWD"
    fi

    # Write shell environment helper.
    local device="cuda"
    if [[ $resolved_cuda == cpu ]]; then
        device="cpu"
    fi
    local env_sh="$PWD/.local/runtime/env.sh"
    {
        printf 'export PATH=%q:"$PATH"\n' "$PWD/.venv/bin"
        autospire_write_runtime_env "$device"
        if [[ -n ${UV_DEFAULT_INDEX:-} ]]; then printf 'export UV_DEFAULT_INDEX=%q\n' "$UV_DEFAULT_INDEX"; fi
        if [[ -n ${UV_CACHE_DIR:-} ]]; then printf 'export UV_CACHE_DIR=%q\n' "$UV_CACHE_DIR"; fi
        if [[ -n ${TRITON_CACHE_DIR:-} ]]; then printf 'export TRITON_CACHE_DIR=%q\n' "$TRITON_CACHE_DIR"; fi
        if [[ -n ${TORCHINDUCTOR_CACHE_DIR:-} ]]; then printf 'export TORCHINDUCTOR_CACHE_DIR=%q\n' "$TORCHINDUCTOR_CACHE_DIR"; fi
    } > "$env_sh"

    if [[ $SKIP_PREFLIGHT -eq 0 ]]; then
        echo "[bootstrap] Running preflight checks..."
        autospire_cuda_bf16_preflight .venv/bin/python "$device" 1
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
}

if [[ -z "${BASH_SOURCE[0]:-}" || "${BASH_SOURCE[0]}" == "$0" ]]; then
    main "$@"
fi
