# 本地引擎

AutoSpire 的 C# 引擎位于 [`vendor/sts2-cli`](../vendor/sts2-cli)。当前验证环境为 Steam public-beta build `24724944`（`v0.111.0+41cef1ea`）和 .NET 运行时 `9.0.20`。`vendor/sts2-cli/lib/` 使用隔离的游戏 DLL 副本。游戏二进制和构建产物留在本机。

## 构建与执行

新环境需要 .NET 9 SDK 和固定版本的游戏文件。运行 `vendor/sts2-cli/setup.sh /path/to/game/data` 准备隔离副本。可以用 dotnet-install 将 `9.0.20` 运行时安装到项目内，参数为 `--runtime dotnet --version 9.0.20 --install-dir "$PWD/.local/runtime/dotnet" --no-path`。

从主仓库根目录执行：

```sh
engine="$PWD/vendor/sts2-cli"
runtime="$PWD/.local/runtime/dotnet/dotnet"
export DOTNET_CLI_HOME="$PWD/.local/runtime/dotnet-home"
export NUGET_PACKAGES="$PWD/.local/cache/nuget"

dotnet build -c Release "$engine/src/Sts2Headless/Sts2Headless.csproj"
printf '%s\n' '{"cmd":"quit"}' | STS2_LIB="$engine/lib" \
  "$runtime" "$engine/src/Sts2Headless/bin/Release/net9.0/Sts2Headless.dll"
```

启动输出 `ready`，退出命令返回 `quit_result`。当前 CLI 使用 UTF-8 JSON 行。完整合法域、决策内引用和执行回执的重建契约见 [场景与动作规格](../specs/scene-action-schema-20261117/schema.md)。

## 原生检查

先构建引擎，再从子仓库运行分项检查。示例分别验证公开观察和自动结束回合时的稳定决策边界。

```sh
cd "$engine"
dotnet build -c Release tests/Observation.Checks/Observation.Checks.csproj
"$runtime" tests/Observation.Checks/bin/Release/net9.0/Observation.Checks.dll "$engine" public

dotnet build -c Release tests/Operations.Checks/Operations.Checks.csproj
"$runtime" tests/Operations.Checks/bin/Release/net9.0/Operations.Checks.dll "$engine" automatic_turn_selection
```

公开观察检查覆盖重复投影时的 live preview、RNG、HP 和能量。操作检查另有 `automatic_turn_death` 及 [选择顺序场景](../vendor/sts2-cli/docs/selection-order.md)。代表性场景的既有测量和 v4 当前缺口见 [重建证据](../reports/rebuild-evidence.md#公开接口覆盖与缺口)。

## 子模块迁移

[`.gitmodules`](../.gitmodules) 指向私有仓库 `syntaxHighlight/sts2-cli`。有访问权限且主仓库记录的 gitlink 已可从远端获取时，使用 `git submodule update --init vendor/sts2-cli`。本地提交可通过下面的 bundle 迁移。迁移前用 `git ls-tree HEAD vendor/sts2-cli` 核对 gitlink，再用 `git -C vendor/sts2-cli status --short --branch` 检查子模块工作树。

离线迁移先保存需要带走的修改，并核对主仓库 gitlink 与目标源码快照。Git bundle 包含选定分支的提交历史。未提交的改动需另行保存，游戏 DLL 通过本地游戏安装单独准备。用当前分支创建 bundle：

```sh
bundle=/absolute/path/sts2-cli.bundle
branch=$(git -C vendor/sts2-cli symbolic-ref --short HEAD)
git -C vendor/sts2-cli bundle create "$bundle" "refs/heads/$branch"
git -C vendor/sts2-cli bundle verify "$bundle"
```

在匹配主仓库 gitlink 的新工作区，用同一个 `bundle` 和 `branch` 值执行：

```sh
git submodule init
git clone -b "$branch" "$bundle" vendor/sts2-cli
git submodule absorbgitdirs vendor/sts2-cli
git submodule update --no-fetch vendor/sts2-cli
```
