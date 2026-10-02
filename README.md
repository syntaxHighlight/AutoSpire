# AutoSpire

《杀戮尖塔 2》玩家可知观察的实体编码与分步动作协议。设计见 [.scratch/tokenizer/spec.md](.scratch/tokenizer/spec.md)，实现任务见 [.scratch/tokenizer/issues](.scratch/tokenizer/issues)。

## 当前进度

任务 01–09 已完成：实体张量、分步合法动作、完整决策阶段代表性样本，以及约 32 万参数的稠密 Transformer 接入。CPU/MPS 前向、反向、保存加载及基准已验证，详见 [模型报告](docs/validation/model-08.md)。最终验证为 43 项测试全部通过（含真实引擎与 MPS），见 [最终审查](docs/validation/final-review.md)。[公开 replay 调查](docs/validation/replay-09.md)表明可支持部分局部选择监督，但不能直接构造完整战斗行为克隆数据；尚未训练通关策略。

## Python 开发环境

使用项目 uv.lock 固定依赖，Python 3.12：

```sh
uv sync --python 3.12
uv run --project . pytest tests/test_numbers.py tests/test_observation.py tests/test_tensors.py
uv run --project . mypy
uv run --project . ruff check src tests scripts
```

CPU 测试不需要安装游戏。测试夹具记录来源及游戏版本；游戏 DLL 不随项目提供。

## 本地真实环境

先阅读 [环境验证报告](docs/validation/environment-01.md)，准备固定版本的 sts2-cli 与游戏副本。应用项目的观察扩展后重新构建：

```sh
python3 scripts/patch_engine.py .local/wuhao21-sts2-cli-084d1aa
dotnet build .local/wuhao21-sts2-cli-084d1aa/src/Sts2Headless/Sts2Headless.csproj
export AUTOSPIRE_DOTNET="$PWD/.local/dotnet-runtime/dotnet"
python3 scripts/probe_environment.py \
  --engine .local/wuhao21-sts2-cli-084d1aa \
  --output .local/probe.jsonl
```

运行必须使用 .NET 9（本机验证版本 9.0.20）。可以通过微软 dotnet-install 脚本，将 `--runtime dotnet --version 9.0.20 --install-dir "$PWD/.local/dotnet-runtime" --no-path` 安装到项目内；已在 PATH 安装 .NET 9 时无需设置 `AUTOSPIRE_DOTNET`。禁止向 .NET 10 跨主版本滚动：上游 Harmony 在该环境补丁失败，卡包会自动选择。项目扩展会检查此条件并明确终止。

`.local/` 是未提交的运行支持与临时证据目录；构建依赖、第三方源码和游戏 DLL 保留于此。长期最小夹具在 tests/fixtures，结论在 docs/validation。清理时仅处理本任务创建且不再使用的产物。

## 当前协议限制

词表由明确观察语料与 `data/catalog-24724944.json` 的静态目录合并并冻结，随模型保存。目录覆盖注册模型 ID，动态事件选项等仍需语料；未知类别或关系明确报错。代表性验证不等于穷举所有机制。模型采用 PyTorch 与 Transformers 层栈，CPU/MPS 均支持；本机 batch=4 的极小模型实测 CPU 更快。
