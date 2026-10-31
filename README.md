# AutoSpire

AutoSpire 从《杀戮尖塔 2》的玩家观察和示范动作训练游戏策略。观察使用实体编码，完整动作由多个动作 token 组成。设计见 [.scratch/tokenizer/spec.md](.scratch/tokenizer/spec.md)，实现任务见 [.scratch/tokenizer/issues](.scratch/tokenizer/issues)。

## 当前进度

当前维护 Scene／Trace 动作监督模型与 v7 来源 → IR v5 → 原生独立复播流水线。
模型采用分段 Scene、packed 指针去噪和共享权重循环，支持 Trace 增量缓存及完整轨迹训练；设计与验证范围见
[模型架构](docs/model-architecture.md)与[训练指南](docs/guides/training.md)。
训练读取预处理 SQL 索引与模型输入分片，也支持显式的 `autospire-traces-v1` 清单。正式训练质量、自主通关能力和长期编译增长尚未验证。
回放覆盖与已知限制见[回放说明](docs/guides/replay.md)。

## 使用指南

首次使用先[准备本地环境](docs/guides/setup.md)，再按需要处理数据或开始训练：

| 要做的事 | 文档 |
| --- | --- |
| 构建回放、查看结果、独立复播和审计 | [回放数据处理](docs/guides/replay.md) |
| 将 SQL IR 成果预处理成可直接训练的模型输入 | [训练数据预处理](docs/guides/preprocessing.md) |
| 配置模型、启动训练、恢复检查点、查看曲线和评估胜率 | [训练与评估](docs/guides/training.md) |

默认用 `python -m cli.data run` 连续完成 replay 和训练输入预处理，两阶段共用冻结引擎。中断后用 `python -m cli.data resume` 续跑，用 `python -m cli.data status` 查看状态。

## 项目与辅助资源

| 路径 | 内容 |
| --- | --- |
| `src/` | 协议、模型、回放与训练实现 |
| `scripts/`、`configs/` | 日常工具与维护中的运行配置 |
| `experiments/` | 按主题整理的实验脚本，不作为日常入口 |
| `data/` | 运行所需的静态目录和回放配置 |
| `tests/fixtures/protocol/` | 观察、动作及游戏阶段的协议快照 |
| `tests/fixtures/replay/` | 回放回归片段及配套状态快照 |
| `docs/guides/` | 环境准备、数据处理和训练操作指南 |
| `docs/validation/` | 验证结论与复现说明 |
| `docs/validation/evidence/` | 报告引用的 JSON 指标、划分及指纹 |
| `.scratch/<feature>/` | 设计规范与本地 Markdown 任务 |
| `vendor/sts2-cli/` | 游戏引擎子仓库 |
| `.local/` | 本机运行支持、数据与实验产物 |

夹具用途及更新入口见 [协议验证](docs/validation/protocol.md)。
证据文件保留采集当时的路径、哈希和元数据，不随目录整理改写历史记录。

## 模块组织与依赖

`src` 按职责分包，命令入口负责参数和装配：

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
战斗模块负责身份映射，独立模块负责观察语义投影；当前管线已移除旧转换器。
训练的 `data/` 负责轨迹准备，`flow_iql.py` 负责 BC、MC、IQL 训练循环，`optimizers.py` 负责优化器和调度。
`scripts/train.py` 和 `scripts/replay.py` 是便于直接执行的薄入口，数据工具、诊断和基准分别位于 `scripts/data/`、`scripts/diagnostics/`、`scripts/benchmarks/`。

## 本地文件组织

`configs/train/flow-iql.yaml` 是唯一维护的 MLX 训练入口；配置说明见[训练指南](docs/guides/training.md)。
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

日常训练与状态查看共用 `python -m cli.train`。

| 子目录 | 保留工具 |
| --- | --- |
| `replay.ingestion.download` / `archive` | 候选下载与原始回放归档 |
| `cli.data` | 同一冻结引擎下连续构建 replay 和预处理训练输入 |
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

词表合并协议固定类别/关系、训练观察与 `data/catalog-24724944.json` 的静态目录，冻结后随模型保存。目录包含注册模型、古代事件选项声明、事件页面和可见属性名称等；同一模型或事件选项在实体、候选和提示来源中[共享身份索引及 embedding](docs/validation/vocabulary.md)。未知类别或关系会报错，训练不再静默过滤未覆盖类别。共享身份已更新 tensor schema，旧模型需重新训练。现有验证覆盖代表性机制，未穷举全部机制。

模型在 Apple Silicon GPU 上使用 MLX 原生 GDN、分段 Scene attention 和 SDPA；CPU 用于数据处理和不执行 GDN 的诊断。

## 开始训练

按[训练指南](docs/guides/training.md)准备数据并设置输出目录后，运行：

```sh
uv run --project . python -m cli.train --config configs/train/flow-iql.yaml
```

同一入口支持参数分析、断点续训、状态查看、本地 Trackio 看板和自主评估。参数集中在 YAML 中，命令行参数可覆盖配置；启动前先检查数据、输出目录与引擎路径。

当前固定 MLX 0.32.4；GDN-2 与 MFA 的独立评估已暂缓。完整开发回归使用
`uv run --project . pytest`，原生 Metal 检查需要 Apple Silicon GPU。
首版资源记录见 [MLX 验收](docs/validation/mlx-resources.md)，当前 v4 的有界验证见[分段 Scene 与 packed Flow 验收](docs/validation/packed-scene-flow.md)。
