# CUDA 容器镜像与 AutoDL 部署

仓库提供多阶段 [Dockerfile](../Dockerfile) 与 [GitHub Actions 构建工作流](../.github/workflows/docker.yml)，直接将锁定版本的 CPython 3.14t、PyTorch CUDA、Triton、Rust 原生模拟器（`_spire_native.so`）与源码打包为即用型 `linux/amd64` 镜像，推送到 GitHub Container Registry（GHCR）。

## 镜像版本与选择

| 镜像标签 | PyTorch / CUDA | 宿主机驱动要求 | 适用场景 |
|---|---|---|---|
| `ghcr.io/syntaxhighlight/autospire:cu132`（同 `:latest`） | PyTorch 2.15.0 / CUDA 13.2 | 驱动 `>= 580`（`nvidia-smi` 显示 CUDA `>= 13.0`） | 主线默认版本，通过 CUDA 13.x 次版本兼容支持 CUDA 13.0+ 宿主机 |
| `ghcr.io/syntaxhighlight/autospire:cu126` | PyTorch 2.14.1 / CUDA 12.6 | `nvidia-smi` 显示 CUDA `>= 12.6` | 兼容 AutoDL 等平台上驱动版本早于 580 的 CUDA 12.x 宿主机 |

- 推送到 `main` 且改动涉及 `Dockerfile`、依赖锁文件、`src/`、`configs/`、`scripts/`、`data/static/v115-mechanisms.json` 或 `vendor/spire-sim/` 时，工作流会自动构建并推送 `:cu132` 与 `:latest`。
- 需要 `:cu126` 或同时双构时，在 GitHub 仓库的 **Actions → Build CUDA Docker Image → Run workflow** 中选择 `torch_cuda = cu126` 或 `both` 手动触发即可。
- [GHCR 定期清理工作流](../.github/workflows/cleanup-ghcr.yml)每周自动清理无标签悬空层与旧 SHA 镜像版本，默认保留 `latest`、`cu132`、`cu126` 及最近 5 个 SHA 版本。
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
autospire bench online autodl-route-b-01 --storage /root/autodl-tmp/AutoSpire \
  --rounds 10 --fixed-openings --gpu-telemetry

# 正式训练 / 续训 / 评估（加 --dashboard-storage s3://autospire 可在存本地检查点的同时实时推送 R2 在线面板）
tmux new -s train
autospire train R1 --storage /root/autodl-tmp/AutoSpire
autospire train R1 --storage /root/autodl-tmp/AutoSpire --dashboard-storage s3://autospire
autospire resume R1 --storage /root/autodl-tmp/AutoSpire
autospire eval R1 --storage /root/autodl-tmp/AutoSpire --count 32 --greedy
```

镜像内已预置 `AUTOSPIRE_DEVICE=cuda`、`PYTHON_GIL=0`、`TRITON_DEFAULT_FP_FUSION=1`、`OMP_NUM_THREADS=1`、`MKL_NUM_THREADS=1` 与 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`，可直接调用 `autospire`。

运行阶段保留原生库、版本快照、模拟器版本常量和审核后的机制表。构建时在 CPU 上打开采集会话并加载词表，验证 Python、PyO3 与词表所需文件。CUDA 核函数仍需在目标 GPU 上验证。

## 裸机 / 任意 Ubuntu GPU 服务器一键引导与容器内快速更新

对于不支持自定义镜像、或不想在刚租用的 GPU 机器上现装 Rust 编译模拟器的 Ubuntu 实例，可直接使用 [bootstrap.sh](../scripts/bootstrap.sh)：

```sh
# 新服务器一条命令安装（自动检测 CUDA 13/12.6、下载预编译 _spire_native.so、配置数据盘缓存并做 BF16 体检）
curl -fsSL https://raw.githubusercontent.com/syntaxHighlight/AutoSpire/main/scripts/bootstrap.sh | bash

# 国内服务器（如 AutoDL）启用清华/南大/阿里云镜像与 GitHub 代理前缀
bash scripts/bootstrap.sh --mirror cn --gh-proxy https://gh-proxy.org/

# 交互式安全写入 chmod 600 的 .env（R2/S3 凭据不进 shell 历史）
bash scripts/bootstrap.sh --init-env

# 在已有 AutoDL 容器（无 .git）或 Git 仓库内快速同步最新 main 代码，免重拉 8 GB 镜像
bash scripts/bootstrap.sh --update --mirror cn
```

- [预编译原生扩展工作流](../.github/workflows/native-release.yml)在 `vendor/spire-sim/**` 变动时于 `ubuntu-22.04`（glibc 2.35+）自动构建并发布 `linux/amd64` 扩展到滚动 Release `native-prebuilt`（保留最近 5 份）。`bootstrap.sh` 与 `prepare_colab.sh` 会按 `build_campaign.py --print-portable-key` 校验 SHA-256 后直接复用，未命中再回退本地编译。

## 本地手工构建（可选）

在 Linux `x86_64` 主机上可直接构建：

```sh
docker build --build-arg TORCH_CUDA=cu132 -t autospire:cu132 .
# 或构建 CUDA 12.6 兼容版
docker build --build-arg TORCH_CUDA=cu126 -t autospire:cu126 .
```
