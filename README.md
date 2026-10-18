# AutoSpire

《杀戮尖塔 2》玩家可知观察的实体编码与分步动作协议。设计见 [.scratch/tokenizer/spec.md](.scratch/tokenizer/spec.md)，实现任务见 [.scratch/tokenizer/issues](.scratch/tokenizer/issues)。

## 当前进度

当前只维护 Scene／Trace 动作监督模型与 v7 来源 → IR v5 → 原生独立复播流水线。
模型支持 Scene 分桶、共享权重循环、Trace 增量缓存和完整轨迹训练；规格及验证见
[模型架构](docs/model-architecture.md)与[Scene／Trace 验收](docs/validation/scene-trace.md)。
训练读取 `autospire-traces-v1` 清单，不再读取旧单步训练数据；尚未验证自主通关能力。
回放覆盖与已知限制见[回放说明](docs/replay.md)。

## Python 开发环境

使用项目 uv.lock 固定依赖，Python 3.12：

```sh
uv sync --python 3.12
uv run --project . pytest tests/game/protocol/test_numbers.py tests/game/protocol/test_observation.py tests/encoding/test_tensors.py
uv run --project . mypy
uv run --project . ruff check src tests scripts
```

CPU 测试不需要安装游戏。测试夹具记录来源及游戏版本；游戏 DLL 不随项目提供。

## 重放数据

唯一入口是 `python -m cli.replay`。默认配置为
[ir-victories.yaml](configs/replays/ir-victories.yaml)，当前固定 399 条 v7 胜利标签来源。
所有配置相对路径基于项目根；其他来源使用 `--manifest PATH`。
固定 40 条回归使用 [ir-regression.yaml](configs/replays/ir-regression.yaml)，当前验收目录为 `.local/data/replay/current`。
先从 `vendor/sts2-cli` 构建引擎；历史运行时已删除，保留证据说明见[清理记录](docs/validation/replay-runtime-cleanup.md)。

```sh
uv run --project . python -m cli.replay check
uv run --project . python -m cli.replay run --output .local/data/replay/new-run --workers 6 --no-reuse
uv run --project . python -m cli.replay status --output .local/data/replay/new-run
uv run --project . python -m cli.replay audit --output .local/data/replay/new-run --workers 6
```

`run` 构建并发布已执行 IR 包；`audit` 使用该批次固定的清单与运行时进行额外隔离复播，
不要求原始日志或旧成功基线，不限制集合条数。`--initial PATH` 可附带同来源的先前批次覆盖数。
`audit` 每条完成即更新 `regression.json`；失败时返回非零退出码并保留其余结果。

每批保留 `run.json`、`status.json`、`snapshots/` 和 `packages/`。
独立执行已有包使用 `replay --package PATH --engine PATH --dotnet PATH`，可加 `--records PATH`
保存实际复播记录。IR 不包含训练张量或动作 token；训练读取绑定来源、包和复播记录的轨迹清单。
版本、恢复和验证约束见[回放说明](docs/replay.md)。

## 本地真实环境

引擎源码由 `vendor/sts2-cli` submodule 管理，直接修改该仓库中的 C# 源码并创建子仓库提交；不再运行字符串替换安装器。先阅读 [本地引擎说明](docs/engine.md)，准备固定版本的游戏副本。新环境在子仓库内按其 `setup.sh` 准备本地游戏依赖，再从项目根构建：

```sh
dotnet build vendor/sts2-cli/src/Sts2Headless/Sts2Headless.csproj
export AUTOSPIRE_DOTNET="$PWD/.local/runtime/dotnet/dotnet"
export AUTOSPIRE_ENGINE="$PWD/vendor/sts2-cli"
uv run --project . python scripts/diagnostics/probe_engine.py \
  --engine vendor/sts2-cli \
  --output .local/diagnostics/probe.jsonl
```

运行必须使用 .NET 9（本机验证版本 9.0.20）。可以通过微软 dotnet-install 脚本，将 `--runtime dotnet --version 9.0.20 --install-dir "$PWD/.local/runtime/dotnet" --no-path` 安装到项目内；已在 PATH 安装 .NET 9 时无需设置 `AUTOSPIRE_DOTNET`。禁止向 .NET 10 跨主版本滚动：上游 Harmony 在该环境补丁失败，卡包会自动选择。项目扩展会检查此条件并明确终止。

`.gitmodules` 指向私有定制仓库；取得访问权限后可用 `git submodule update --init` 获取固定提交。未提交的本机修改仍需单独保存。迁移与本地 bundle 恢复方法见 [本地引擎说明](docs/engine.md)。

`.local/` 是未提交的运行支持与临时证据目录；子仓库的 `lib/`、构建输出也被忽略，游戏 DLL 不纳入任何 Git 提交。长期最小夹具在 tests/fixtures，结论在 docs/validation。文档只保留当前说明、最新验收及必要的模型基准证据；被新验收替代的阶段报告不继续堆积。

## 项目与辅助资源

| 路径 | 内容 |
| --- | --- |
| `src/` | 协议、模型、回放与训练实现 |
| `scripts/`、`configs/` | 日常工具与维护中的运行配置 |
| `experiments/` | 按主题整理的实验脚本，不作为日常入口 |
| `data/` | 运行所需的静态目录和回放配置 |
| `tests/fixtures/protocol/` | 观察、动作及游戏阶段的协议快照 |
| `tests/fixtures/replay/` | 回放回归片段及配套状态快照 |
| `docs/validation/` | 验证结论与复现说明 |
| `docs/validation/evidence/` | 报告引用的 JSON 指标、划分及指纹 |
| `.scratch/<feature>/` | 设计规范与本地 Markdown 任务 |
| `vendor/sts2-cli/` | 游戏引擎子仓库 |
| `.local/` | 本机运行支持、数据与实验产物 |

夹具用途及更新入口见 [协议验证](docs/validation/protocol.md)。
证据文件保留采集当时的路径、哈希和元数据，不随目录整理改写历史记录。

## 模块组织与依赖

`src` 按职责分包，命令入口不持有业务实现：

| 包 | 职责 |
| --- | --- |
| `game` | 引擎协议、玩家可知观察、合法动作与数值表示 |
| `encoding` | 观察的词表与张量编码 |
| `policy` | Scene／Trace 策略、动作契约与保存加载 |
| `replay` | 来源采集、IR 编译、原生复播及批次管理 |
| `training` | 轨迹准备、Scene／Trace 训练与检查点恢复 |
| `monitoring` | 指标、诊断、进度与终端呈现 |
| `cli` | 参数解析、资源装配和命令分派 |

模型依赖方向为 `training → policy → encoding → game`；回放通过 `game` 调用引擎，命令层负责装配。
监控可以读取模型与编码事实；回放和训练可以调用监控，训练通过回放的来源准入和包读取接口绑定数据。
策略产物读取不依赖训练入口，包内实现不导入 `scripts`。
导入方向由架构测试约束。

完整检查包括 `ruff check src tests scripts` 与测试套件；
基础表示、模型、监控和训练输入可单独通过严格类型检查。
来源解析、采集和部分协议实现尚未全部类型化，当前全量 `mypy` 仍会报告这些模块的错误。

`replay/source/` 负责来源准入与回执，`compilation/` 生成 IR，`playback/` 执行及验证，`jobs/` 管理批次和 worker。
`runtime.py` 管理代码身份，`snapshot.py` 管理冻结文件，`package.py` 负责包格式读写。

来源预处理集中解释回执归属；编译阶段负责有界搜索，执行器只消费确定的 IR。
原生引擎执行游戏规则和存档恢复；来源期望值不由 Python 游戏规则推算。
战斗身份映射归战斗模块，观察语义投影归独立模块；新管线不依赖已删除的旧转换器。
训练的 `data/` 负责轨迹准备，`trainer.py` 负责训练循环，`optimizers.py` 负责优化器和调度。
`scripts/train.py` 和 `scripts/replay.py` 是便于直接执行的薄入口，数据工具、诊断和基准分别位于 `scripts/data/`、`scripts/diagnostics/`、`scripts/benchmarks/`。

## 本地文件组织

`configs/train/scene-trace.yaml` 是维护中的模仿训练入口；Scene／Trace 示例见 `configs/train/scene-trace-loop.yaml`。
后续变体配置放在 `.local/experiments/`，每个变体指定独立输出目录。
已运行实验的实际参数以各输出目录内的 `resolved-config` 为准。

| `.local/` 路径 | 用途 |
| --- | --- |
| `runtime/` | .NET 9 运行时及 CLI 工作目录 |
| `cache/` | uv、NuGet 可再生成缓存 |
| `data/` | 原始回放与当前训练数据；manifest 已指向新位置 |
| `training/` | 当前轨迹训练输出及保留的历史实验 |
| `rl/` | 本地保留的历史强化学习实验与检查点 |
| `experiments/` | 本机实验及一次性迁移配置 |
| `archive/` | 已退出当前实验起点的旧配置、模型与看板记录 |
| `diagnostics/` | 必要验证结果与旧引擎差异补丁 |
| `secrets/` | 本地凭据，目录仅当前用户可访问 |

旧源码副本、准备仓库、bundle、临时探针和过期转换报告已删除。
旧引擎副本中独有的两份源码差异保存在 `diagnostics/legacy-engine.patch`，基于
`084d1aa`，已验证可还原。2026-10-06 重置实验起点时，旧模仿模型、迁移模型、
Trackio 数据及三份本地实验配置归档至 `.local/archive/2026-10-06-before-baseline/`。
训练数据、引擎、运行时与必要诊断材料继续保留；新基线从头训练。
历史运行报告中的原始路径仍作为来源记录保留。

## 脚本入口

日常训练使用 `python -m cli.train`。
训练与状态查看共用此入口。

| 子目录 | 保留工具 |
| --- | --- |
| `replay.ingestion.download` / `archive` | 候选下载与原始回放归档 |
| `cli.replay` | IR 编译、验证、复播与审计 |
| `scripts/data/` | 静态目录采集、编码审计和资源名称生成 |
| `scripts/diagnostics/` | 本地引擎检查 |
| `scripts/benchmarks/` | 当前回放构建与会话基准 |
| `experiments/` | 固定实验的复现脚本 |

固定 100 局下载器、V6 探针和六个旧场景采集脚本已退役。现有最小夹具及测试保留；
采集历史可通过 Git 查阅，需要新增场景时按当前协议构建受控回归输入。

## 当前协议限制

当前回放仅接受明确未修改环境的完整 v7 来源；v6 数据保留，但编译明确拒绝。
水晶球支持按来源领取结果构建原生合法点击路径，不要求还原原始点击顺序；
开局解锁状态猜测不在当前范围。水晶球求解也受共享次数、恢复及时间预算限制。
水晶球接入后的固定 40 条验收为 33 条完整胜利、7 条前缀、906 场战斗，隔离复播 40/40 通过，见[验收记录](docs/validation/replay-crystal-sphere.md)。
原始来源的胜利标签不等于原生回放胜利，隐藏证据不进入玩家观察。
详细限制和后续问题由 [05](.scratch/replay-rewrite/issues/05-victory-regression.md) 跟踪。

词表由协议固定类别/关系、训练观察与 `data/catalog-24724944.json` 的静态目录合并并冻结，随模型保存。目录包含注册模型、古代事件选项声明、事件页面和可见属性名称等；同一模型或事件选项在实体、候选和提示来源中[共享身份索引及 embedding](docs/validation/vocabulary.md)。未知类别或关系仍明确报错，训练默认不再过滤未覆盖类别。共享身份已更新 tensor schema，模型按当前架构保存和加载，不提供旧模型迁移。代表性验证不等于穷举所有机制。模型采用 PyTorch 与 Transformers 层栈，CPU/MPS 均支持；历史极小模型 batch=4 的本机实测 CPU 更快。


## 训练实验

使用 [Scene／Trace 配置](configs/train/scene-trace.yaml)，提供含 `trace-manifest.json` 的数据目录和独立输出目录：

```sh
uv run --project . python -u -m cli.train \
  --dataset /path/to/trace-dataset --output /path/to/new-experiment
```

`--batch-size` 为完整轨迹数，`--accumulation-steps` 控制每次更新累计的轨迹微批数。
支持 AdamW/Muon、学习率调度、TensorBoard 和完整更新后的检查点续训。
具体输入契约、资源边界及配置见[Scene／Trace 说明](docs/validation/scene-trace.md)。
命令行可覆盖 YAML；每次实验使用独立输出目录，`--resume latest` 从最近完整检查点继续。

```sh
uv run --project . python -m cli.train --status --output /path/to/experiment
```

状态查看不加载模型或启动引擎。旧单步模型、PPO/ActorCritic、旧模型迁移和 Trackio 入口已退役；
本地历史实验文件不受影响。当前没有强化学习训练入口。
