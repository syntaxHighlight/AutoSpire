# 准备本地环境

所有命令都在项目根运行。项目使用 Python 3.12：

```sh
uv sync --python 3.12
```

CPU 测试无需游戏。回放和自主评估还需要以下准备：

1. 取得私有子仓库权限，执行 `git submodule update --init`。
2. 准备 build `24724944` 的隔离游戏副本，按子仓库 `setup.sh` 安装依赖；游戏 DLL 不随项目提供。
3. 安装 .NET 9，本机验证版本为9.0.20。不要使用 .NET 10，它会导致 Harmony 补丁失败。

构建并检查引擎：

```sh
dotnet build vendor/sts2-cli/src/Sts2Headless/Sts2Headless.csproj
export AUTOSPIRE_DOTNET="$PWD/.local/runtime/dotnet/dotnet"
export AUTOSPIRE_ENGINE="$PWD/vendor/sts2-cli"
uv run --project . python scripts/diagnostics/probe_engine.py \
  --engine vendor/sts2-cli --output .local/diagnostics/probe.jsonl
```

若 .NET 9 已在 PATH 中，省略 `AUTOSPIRE_DOTNET`。游戏 DLL、构建产物和 `.local/` 不提交到 Git。
运行时安装、源码迁移和 bundle 恢复详见[本地引擎](../engine.md)。准备好后进入[回放数据处理](replay.md)或[训练](training.md)。
