# syntax=docker/dockerfile:1.7

ARG UBUNTU_VERSION=24.04
ARG TORCH_CUDA=cu132
ARG AUTOSPIRE_REVISION=unknown

FROM ubuntu:${UBUNTU_VERSION} AS builder

ARG TORCH_CUDA
ENV DEBIAN_FRONTEND=noninteractive \
    UV_PYTHON_INSTALL_DIR=/opt/python \
    UV_PROJECT_ENVIRONMENT=/workspace/AutoSpire/.venv \
    UV_LINK_MODE=copy \
    CARGO_HOME=/opt/cargo \
    RUSTUP_HOME=/opt/rustup \
    PATH="/opt/cargo/bin:/usr/local/bin:${PATH}"

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    ca-certificates \
    curl \
    git \
    patch \
    zlib1g-dev \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /usr/local/bin/

RUN curl --proto '=https' -fsSL https://sh.rustup.rs \
    | sh -s -- -y --no-modify-path --profile minimal --default-toolchain stable

WORKDIR /workspace/AutoSpire

# 1. Install pinned CPython 3.14t and third-party dependencies (cached across code edits).
COPY .python-version pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --project . --locked --no-dev --no-install-project --python "$(cat .python-version)"

# 2. Build the pinned Rust campaign simulator and free-threaded PyO3 extension.
COPY vendor/spire-sim/tools vendor/spire-sim/tools
COPY vendor/spire-sim/campaign vendor/spire-sim/campaign
COPY vendor/spire-sim/spire_native vendor/spire-sim/spire_native
COPY vendor/spire-sim/versions vendor/spire-sim/versions
RUN --mount=type=cache,target=/opt/cargo/registry \
    --mount=type=cache,target=/opt/cargo/git \
    env -u PYTHON_GIL .venv/bin/python vendor/spire-sim/tools/build_campaign.py \
      --python /workspace/AutoSpire/.venv/bin/python

# 3. Copy project source and install AutoSpire into .venv.
COPY src src
COPY configs configs
COPY scripts scripts
COPY launch.py ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --project . --locked --no-dev --python "$(cat .python-version)"

# Optional CUDA 12.6 fallback for hosts with drivers older than 580 (CUDA < 13.0).
RUN --mount=type=cache,target=/root/.cache/uv \
    if [ "${TORCH_CUDA}" = "cu126" ]; then \
      uv pip install --python .venv/bin/python --index-url https://download.pytorch.org/whl/cu126 torch==2.14.1; \
    elif [ "${TORCH_CUDA}" != "cu132" ]; then \
      echo "Unsupported TORCH_CUDA=${TORCH_CUDA} (expected cu132 or cu126)" >&2; \
      exit 1; \
    fi

# Keep only the compiled native extension artifact for the runtime stage.
RUN mkdir -p /opt/native \
    && cp -a vendor/spire-sim/target/campaign/release/libspire_native.so /opt/native/ \
    && cp -a vendor/spire-sim/target/campaign/release/_spire_native.so /opt/native/


FROM ubuntu:${UBUNTU_VERSION} AS runtime

ARG AUTOSPIRE_REVISION
ENV DEBIAN_FRONTEND=noninteractive \
    UV_PYTHON_INSTALL_DIR=/opt/python \
    UV_PROJECT_ENVIRONMENT=/workspace/AutoSpire/.venv \
    PATH="/workspace/AutoSpire/.venv/bin:/usr/local/bin:${PATH}" \
    AUTOSPIRE_DEVICE="cuda" \
    AUTOSPIRE_REVISION="${AUTOSPIRE_REVISION}" \
    PYTHON_GIL="0" \
    TRITON_DEFAULT_FP_FUSION="1" \
    OMP_NUM_THREADS="1" \
    MKL_NUM_THREADS="1" \
    PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

# gcc + libc6-dev are required by Triton JIT; openssh-server is required by AutoDL.
RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    curl \
    gcc \
    git \
    libc6-dev \
    openssh-server \
    tmux \
    zlib1g \
    && rm -rf /var/lib/apt/lists/* \
    && mkdir -p /var/run/sshd \
    && (grep -q '^PermitRootLogin' /etc/ssh/sshd_config \
        && sed -i 's/^PermitRootLogin.*/PermitRootLogin yes/' /etc/ssh/sshd_config \
        || echo 'PermitRootLogin yes' >> /etc/ssh/sshd_config) \
    && sed -i 's@session\s*required\s*pam_loginuid.so@session optional pam_loginuid.so@g' /etc/pam.d/sshd

COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /usr/local/bin/
COPY --from=rclone/rclone:latest /usr/local/bin/rclone /usr/local/bin/rclone
COPY --from=builder /opt/python /opt/python
COPY --from=builder /workspace/AutoSpire/.venv /workspace/AutoSpire/.venv
COPY --from=builder /workspace/AutoSpire/src /workspace/AutoSpire/src
COPY --from=builder /workspace/AutoSpire/configs /workspace/AutoSpire/configs
COPY --from=builder /workspace/AutoSpire/scripts /workspace/AutoSpire/scripts
COPY --from=builder /workspace/AutoSpire/launch.py /workspace/AutoSpire/pyproject.toml /workspace/AutoSpire/uv.lock /workspace/AutoSpire/.python-version /workspace/AutoSpire/
COPY --from=builder /opt/native/ /workspace/AutoSpire/vendor/spire-sim/target/campaign/release/

WORKDIR /workspace/AutoSpire

# Verify free-threaded CPython, PyTorch, and the PyO3 native extension at build time.
RUN python -c "import autospire, torch; \
from autospire.runtime import require_free_threaded_runtime; \
from autospire.engine.native_ext import load_native_extension; \
require_free_threaded_runtime(); \
load_native_extension(); \
print('AutoSpire image ready:', torch.__version__, 'cuda=', torch.version.cuda)"

EXPOSE 22
# Leave ENTRYPOINT unset so AutoDL and other GPU platforms can inject their startup hooks.
CMD ["/bin/bash"]
