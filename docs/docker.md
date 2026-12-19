# CUDA 容器镜像与 AutoDL 部署

仓库提供多阶段 [Dockerfile](../Dockerfile) 与 [GitHub Actions 构建工作流](../.github/workflows/docker.yml)，直接将锁定版本的 CPython 3.14t、PyTorch CUDA、Triton、Rust 原生模拟器（`_spire_native.so`）与源码打包为即用型 `linux/amd64` 镜像，推送到 GitHub Container Registry（GHCR）。

## 镜像版本与选择

| 镜像标签 | PyTorch / CUDA | 宿主机驱动要求 | 适用场景 |
|---|---|---|---|
| `ghcr.io/syntaxhighlight/autospire:cu132`（同 `:latest`） | PyTorch 2.15.0 / CUDA 13.2 | 驱动 `>= 580`（`nvidia-smi` 显示 CUDA `>= 13.0`） | 主线默认版本，通过 CUDA 13.x 次版本兼容支持 CUDA 13.0+ 宿主机 |
| `ghcr.io/syntaxhighlight/autospire:cu126` | PyTorch 2.14.1 / CUDA 12.6 | `nvidia-smi` 显示 CUDA `>= 12.6` | 兼容 AutoDL 等平台上驱动版本早于 580 的 CUDA 12.x 宿主机 |

- 推送到 `main` 且改动涉及 `Dockerfile`、依赖锁文件、`src/`、`configs/`、`scripts/`、`data/static/v114-mechanisms.json` 或 `vendor/spire-sim/` 时，工作流会自动构建并推送 `:cu132` 与 `:latest`。
- 需要 `:cu126` 时，在 GitHub 仓库的 **Actions → Build CUDA Docker Image → Run workflow** 中选择 `torch_cuda = cu126` 手动触发即可。
- 首次推送到 GHCR 后，如果希望 AutoDL 无需凭据直接拉取，可在 GitHub Packages 页面将该镜像的可见性设为 **Public**（或使用带 `read:packages` 权限的 PAT）。

## 在 AutoDL 上使用

镜像已按 AutoDL 规范预装并配置了 `openssh-server`、`gcc`/`libc6-dev`（Triton 运行时编译需要）与 `tmux`，且**未设置 `ENTRYPOINT`**，以便平台注入 SSH 和初始化脚本。

1. 在 AutoDL 控制台导入/使用自定义镜像 `ghcr.io/syntaxhighlight/autospire:cu132`（若目标卡宿主机仅支持 CUDA 12.x，改用 `:cu126`）。
2. 开机并通过 SSH 进入容器后，先确认 GPU 与原生 BF16 正常：

```sh
cd /workspace/AutoSpire
nvidia-smi
python -c "import torch; x = torch.ones((32, 32), dtype=torch.bfloat16, device='cuda'); _ = x @ x; torch.cuda.synchronize(); print('OK:', torch.cuda.get_device_name(0), torch.__version__, torch.version.cuda)"
```

3. **持久化目录放到数据盘 `/root/autodl-tmp`**（避免占满 30GB 系统盘），配合 `tmux` 运行基准与训练：

```sh
# 测整局训练稳态吞吐
autospire --storage /root/autodl-tmp/AutoSpire bench online autodl-route-b-01 \
  --rounds 10 --fixed-openings --gpu-telemetry

# 正式训练 / 续训 / 评估
tmux new -s train
autospire --storage /root/autodl-tmp/AutoSpire train R1
autospire --storage /root/autodl-tmp/AutoSpire resume R1
autospire --storage /root/autodl-tmp/AutoSpire eval R1 --count 32 --greedy
```

镜像内已预置 `AUTOSPIRE_DEVICE=cuda`、`PYTHON_GIL=0`、`TRITON_DEFAULT_FP_FUSION=1`、`OMP_NUM_THREADS=1`、`MKL_NUM_THREADS=1` 与 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`，可直接调用 `autospire`。

运行阶段保留原生库、版本快照、模拟器版本常量和审核后的机制表。构建时在 CPU 上打开采集会话并加载词表，验证 Python、PyO3 与词表所需文件。CUDA 核函数仍需在目标 GPU 上验证。

## 本地手工构建（可选）

在 Linux `x86_64` 主机上可直接构建：

```sh
docker build --build-arg TORCH_CUDA=cu132 -t autospire:cu132 .
# 或构建 CUDA 12.6 兼容版
docker build --build-arg TORCH_CUDA=cu126 -t autospire:cu126 .
```
