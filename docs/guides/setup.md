# 准备本地环境

项目训练环境使用 Python 3.14.10 free-threaded，由 `.python-version` 固定。在项目根目录安装依赖：

```sh
uv sync --extra data-jit --extra inspect
```

`orjson` 的 free-threaded 源码构建开关已写入 `pyproject.toml`，无需每次手动设置。首次构建需要 Rust 工具链。不要用 `PYTHON_GIL=0` 强制掩盖不兼容扩展。

运行 CPU 测试不需要安装游戏。要运行回放和自主评估，还需完成以下准备：

1. 取得私有子仓库权限，执行 `git submodule update --init`。
2. 准备 build `24724944` 的隔离游戏副本，按子仓库 `setup.sh` 安装依赖；游戏 DLL 不随项目提供。
3. 安装 .NET 9，本机已验证版本为 9.0.20。.NET 10 会导致 Harmony 补丁失败，请勿使用。

构建并检查引擎：

```sh
dotnet build vendor/sts2-cli/src/Sts2Headless/Sts2Headless.csproj
export AUTOSPIRE_DOTNET="$PWD/.local/runtime/dotnet/dotnet"
export AUTOSPIRE_ENGINE="$PWD/vendor/sts2-cli"
uv run --project . python scripts/diagnostics/probe_engine.py \
  --engine vendor/sts2-cli --output .local/diagnostics/probe.jsonl
```

如果 PATH 中已有 .NET 9，可以省略 `AUTOSPIRE_DOTNET`。游戏 DLL、构建产物和 `.local/` 不提交到 Git。
运行时安装、源码迁移和 bundle 恢复的步骤见[本地引擎](../engine.md)。环境准备完成后，可继续[处理回放数据](replay.md)或[训练模型](training.md)。
