# AutoSpire

《杀戮尖塔 2》玩家可知观察的实体编码与分步动作协议。设计见 [.scratch/tokenizer/spec.md](.scratch/tokenizer/spec.md)，实现任务见 [.scratch/tokenizer/issues](.scratch/tokenizer/issues)。

## 当前进度

任务 01–09 已完成：实体张量、分步合法动作、完整决策阶段代表性样本，以及约 32 万参数的稠密 Transformer 接入。CPU/MPS 前向、反向、保存加载及基准已验证，详见 [模型报告](docs/validation/model.md)。已完成首次 bootstrap（见同一模型报告），尚未验证自主通关能力。

最新[决策样本提取](docs/validation/replay-decisions.md)基于 323 条来源：262 条轨迹提供 1,852 场已校验战斗，保留原有 40,092 个战斗样本，并新增 11,546 个非战斗样本，总计 51,638 个。新增样本中 7,795 个来自未完整重放轨迹的已校验前段。80 条完整重放（79 条死亡、1 条胜利）；本轮未训练模型。原 [100 条 V1 验收](docs/validation/replay-v1-100.md)保留为历史证据，不能代替最新数据统计。协议覆盖见 [协议验证](docs/validation/protocol.md)。

## Python 开发环境

使用项目 uv.lock 固定依赖，Python 3.12：

```sh
uv sync --python 3.12
uv run --project . pytest tests/game/test_numbers.py tests/game/test_observation.py tests/encoding/test_tensors.py
uv run --project . mypy
uv run --project . ruff check src tests scripts
```

CPU 测试不需要安装游戏。测试夹具记录来源及游戏版本；游戏 DLL 不随项目提供。

## 重放数据

统一入口是 `python -m autospire.cli.replay`，默认读取 [configs/replays/local.yaml](configs/replays/local.yaml)。
配置中的相对路径始终基于项目根目录，命令行同名参数覆盖 YAML。
默认配置使用本机已准备的 v0.111.0 引擎和 v6/v7 来源清单；在其它机器上需修改 `engine`、`dotnet` 和 `sources`。

```sh
# 只检查配置、引擎和全部来源哈希，不启动重放或创建输出
uv run --project . python -m autospire.cli.replay check

# 每个数据组内并行 4 条来源，单条总超时 240 秒
uv run --project . python -m autospire.cli.replay run --workers 4 --worker-timeout 240

# 运行中自动显示 Rich 实时进度；可单独重新生成报告
uv run --project . python -m autospire.cli.replay report

# 只处理 v7；数据组可用重复 --source 指定
uv run --project . python -m autospire.cli.replay run --source v7

# 新实验目录会固定当前版本的代码与引擎
uv run --project . python -m autospire.cli.replay run --output .local/data/replay-runs/experiment-2
```

`workers` 控制同时转换的路径数，数据组依次运行；`worker_timeout` 是一条来源普通重建与原生恢复的总时间预算。
`recovery: auto` 统一选择已验证的重建或原生恢复，`off` 使用普通重建；`reload_limit` 是统一恢复会话共享的恢复次数上限。
`search_limit`（命令行 `--search-limit`）默认 32，限制输入歧义搜索的额外完整重放次数及额外引擎启动次数，0 关闭重试；普通重建和原生恢复共享该预算。修改预算需要新的输出目录。

歧义搜索只处理已记录输入的实例歧义：先按来源字段与原生合法动作筛选同名牌、药水、奖励、购买或选项实例，再从相同起点独立重放候选。候选遇到首个来源矛盾即停止，尝试下一个；找到第一条保留既有已验证前缀、并通过校验到原始记录结尾的路径后立即接纳，不再枚举以证明唯一性。`input_search.status=feasible`、`policy=first_validated_path` 表示可行重建，不代表唯一还原。无解、执行异常或预算耗尽保留首次歧义前的已验证前缀；不拼接不同候选，也不重复导出多条候选。搜索不补造缺失输入，不用敌人、伤害或效果差异反推动作，不修改引擎状态迎合日志。每处候选最多 256 个，选牌组合枚举最多访问 4,096 个节点，超限明确停止；审计记录预算类型与首个前缀差异。
所有重试均检查已验证前缀是否保留，重载验证中的公共历史输入复用同一选择。引擎超时、协议故障等标记为 `execution_error`，不能作为排除候选的证据。
`include_noncombat` 控制非战斗样本，`reuse` 控制相同指纹结果的缓存复用。命令行也支持 `--no-reuse`、`--no-include-noncombat`。
v6 的 `allow_unknown_environment` 按数据组配置，候选标记和训练准入保持独立。

首次 `run` 在输出目录保存 `run.json`、固定的 `snapshot/` 与 `engine/`；各组样本及报告在 `datasets/<name>/`。
同目录续跑使用固定版本，允许调整并发、超时和缓存策略；改变来源、恢复或采样配置必须使用新输出目录。
`last-invocation.json` 记录最近一次实际配置。诊断命令通过 `python -m autospire.replay.execution.command` 和 `python -m autospire.replay.validation.report` 启动。
包布局对应运行目录 `format_version=2`；旧布局的运行目录会在启动前拒绝，请指定新的 `--output`。
运行时直接展示 Rich 进度条，优先显示完整记录局数、胜负结算局数和通关局数，并显示样本数、战斗数和耗时。
完整记录包含通过末尾状态与效果校验的非战斗退出记录；胜负结算仍要求原生 `game_over`，退出不计作胜利或死亡。
空记录、未完成战斗、尚未解决的重载边界不计入完整记录。更新代码或引擎后须用新的 `--output` 目录重跑；已有目录继续使用冻结快照。
子进程明细保存在各数据组的 `conversion.log`、`report.log`，失败时终端显示日志尾部。
`status` 命令保留为离线 JSON 查询入口。

## 本地真实环境

引擎源码由 `vendor/sts2-cli` submodule 管理，直接修改该仓库中的 C# 源码并创建子仓库提交；不再运行字符串替换安装器。先阅读 [本地引擎说明](docs/engine.md)，准备固定版本的游戏副本。新环境在子仓库内按其 `setup.sh` 准备本地游戏依赖，再从项目根构建：

```sh
dotnet build vendor/sts2-cli/src/Sts2Headless/Sts2Headless.csproj
export AUTOSPIRE_DOTNET="$PWD/.local/runtime/dotnet/dotnet"
export AUTOSPIRE_ENGINE="$PWD/vendor/sts2-cli"
uv run --project . python scripts/maintenance/probe_environment.py \
  --engine vendor/sts2-cli \
  --output .local/diagnostics/probe.jsonl
```

运行必须使用 .NET 9（本机验证版本 9.0.20）。可以通过微软 dotnet-install 脚本，将 `--runtime dotnet --version 9.0.20 --install-dir "$PWD/.local/runtime/dotnet" --no-path` 安装到项目内；已在 PATH 安装 .NET 9 时无需设置 `AUTOSPIRE_DOTNET`。禁止向 .NET 10 跨主版本滚动：上游 Harmony 在该环境补丁失败，卡包会自动选择。项目扩展会检查此条件并明确终止。

`.gitmodules` 指向私有定制仓库；取得访问权限后可用 `git submodule update --init` 获取固定提交。未提交的本机修改仍需单独保存。迁移与本地 bundle 恢复方法见 [本地引擎说明](docs/engine.md)。

`.local/` 是未提交的运行支持与临时证据目录；子仓库的 `lib/`、构建输出也被忽略，游戏 DLL 不纳入任何 Git 提交。长期最小夹具在 tests/fixtures，结论在 docs/validation。文档只保留当前说明、最新验收及必要的模型基准证据；被新验收替代的阶段报告不继续堆积。

## 项目与辅助资源

| 路径 | 内容 |
| --- | --- |
| `src/autospire/` | 协议、模型、回放与训练实现 |
| `scripts/`、`configs/` | 命令入口与维护中的训练配置 |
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

## Module 组织与依赖

`src/autospire` 按职责分包，命令入口不持有业务实现：

| 包 | 职责 |
| --- | --- |
| `game` | 引擎协议、玩家可知观察、合法动作与数值表示 |
| `encoding` | 观察的词表与张量编码 |
| `policy` | 策略模型、产物读取与词表迁移 |
| `replay` | 采集、验收、证据、恢复及回放执行 |
| `training` | 训练输入、模仿训练及强化学习 |
| `monitoring` | 指标、诊断、进度与终端呈现 |
| `cli` | 参数解析、资源装配和命令分派 |

依赖朝向为 `cli → replay/training → policy → encoding → game`。
监控可以读取模型与编码事实；回放和训练可以调用监控，但二者不互相依赖。
策略产物读取不依赖训练入口，包内实现不导入 `scripts`。
导入方向由架构测试约束。

完整检查包括 `ruff check src tests scripts` 与测试套件；
基础表示、模型、监控、训练输入和 PPO module 可单独通过严格类型检查。
动态回放和模仿训练实现尚未全部类型化，当前全量 `mypy` 仍会报告这些 module 的错误。

回放的 `ingestion`、`validation`、`evidence`、`recovery`、`execution` 分别集中其规则；
样本事务独占待定样本与已验证前缀，恢复会话统一来源顺序及恢复预算。
`execution.command` 装配批处理，`converter` 分派入口，`reconstruction` 独占普通重建，
`recovery_selection` 比较普通重建与统一原生恢复的完整结果；两种策略内部共用 `recovery.input_search` 的有限输入搜索，恢复执行器不回调整个转换入口。休息点的
输入触发归入 `rest_navigation`，实际选牌复用 `card_selection`。完整选项索引与卡牌身份匹配
只负责解析所选实例，共用一次选牌提交、历史消费及后处理。回放层直接提交原生动作 token，
不再将已知引用转成命令参数后反解；合法动作及 revision 由引擎客户端验证。卡牌历史的两个 tracker
分别持有自动出牌与回合末移牌的证据生命周期。`evidence.source_*` 解释来源语法，
`recovery.reward_branch` 持有原始奖励分支的输入及封口证明，恢复会话只消费该证明。
战斗开局校验与跨场景选牌分别归入 `combat_opening`、`card_selection`；
事件页基线、奖励窗口与弃药腾位凭据由专属对象持有，导航执行负责推进和提交。
回放片段通过 `DeckIdentity`、`ResourceLedger`、`InputSubmission` 分别管理永久牌组身份、
资源账本和输入提交状态；这些对象同时持有对应行为，不再作为片段的继承混入。
药水、效果药水、被动回合、被动 HP 与提前提交的手动出牌分别持有自己的待完成状态、
来源校验及完成流程。`execution.boundaries` 统一输入、片段结束、战斗提交、终局及恢复的校验组合，
持有证据消费与释放顺序；调用方只选择当前场景。外部恢复可丢弃旧战斗历史，仍必须拒绝未完成的输入。
`recovery.acceptance` 统一候选的前缀保护与完整性判断，搜索负责分支和预算，恢复选择负责比较收益；
来源 EOF 只代表已遍历当前记录，不冒充胜负结算，也不单独触发待定样本提交。
片段通过 `execution.segment_start` 的启动类型选择普通执行、恢复会话及会话内的奖励或战斗恢复。构造阶段检查来源、epoch 和客户端归属；启动信息与会话推进中的当前恢复 owner
分开管理，不再通过多组可空参数拼装执行模式。
战斗恢复使用 `PreRoomLifecycle` 管理捕获、入场、恢复尝试和 epoch，保留来源及引用隔离证明。连续奖励恢复和混合恢复共用 `RecoveryHandoff`，
奖励与外部战斗恢复共用不可变的 `SavedSourceSnapshotProof`；
v6 缺失药水遥测仍表示未知，v7 的完整槽位及遗物校验仍为必需。
模拟器执行游戏规则、原生奖励和存档恢复，并输出实际操作证据；转换器负责来源格式解释、
实例身份对应、证据消费和样本接受。旧记录器遗漏输入的识别属于来源适配，不能代替原生执行。
训练的 `data`、`imitation`、`rl` 分别持有数据准备和两种训练流程；
完整训练轮次的持久化先提交检查点，再更新指标镜像。
`scripts/train.py` 和 `scripts/replay.py` 是便于直接执行的薄入口，维护工具在 `scripts/maintenance`。

## 本地文件组织

`configs/train/muon.yaml` 和 `configs/rl/local.yaml` 是维护中的训练入口。
这两个配置组成新的基线起点：模仿训练输出供 PPO 显式加载，两阶段仍分别启动。
后续变体配置放在 `.local/experiments/`，每个变体指定独立输出目录。
已运行实验的实际参数以各输出目录内的 `resolved-config` 为准。

| `.local/` 路径 | 用途 |
| --- | --- |
| `runtime/` | .NET 9 运行时及 CLI 工作目录 |
| `cache/` | uv、NuGet 可再生成缓存 |
| `data/` | 原始回放与当前训练数据；manifest 已指向新位置 |
| `training/` | 新模仿基线 `imitation-baseline/`；`trackio/` 为新看板数据 |
| `rl/` | 强化学习实验与检查点 |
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

日常训练统一使用 `python -m autospire.cli.train --stage imitation|ppo`，两个阶段分别启动。
单独命令为 `autospire.cli.imitation`、`autospire.cli.rl` 和 `autospire.cli.report_rl`。

| 子目录 | 保留工具 |
| --- | --- |
| `autospire.replay.ingestion.download` / `archive` | 候选下载与原始回放归档 |
| `autospire.replay.execution.command` / `autospire.replay.validation.report` | 转换与验收报告 |
| `scripts/maintenance/` | 静态目录采集、环境检查、模型基准、导出、词表迁移 |

固定 100 局下载器、V6 探针和六个旧场景采集脚本已退役。现有最小夹具及测试保留；
采集历史可通过 Git 查阅，需要新增场景时按当前协议构建受控回归输入。

## 当前协议限制

当前保留普通重建与统一恢复会话；会话按来源顺序处理可证明的奖励和外部战斗恢复。旧的 interrupted-command-tail 战斗恢复及奖励后的独立进程内恢复执行器已退役，新转换可能较历史版本保留更短的已验证前缀。已有原始记录、样本和历史报告保留；[V1 验收](docs/validation/replay-v1-100.md)描述的是当时版本，不能代表当前覆盖率。底层转换命令统一使用 `--recovery auto|off` 和 `--reload-limit`，不再接受旧的多个恢复开关。不精确实例映射仅按存档点牌组的顺序及完整属性校验，不搜索排列或候选分支。水晶球操作恢复已停止投入；缺少揭格／工具输入时明确停止，只保留此前通过校验的完整战斗。

旧遗物奖励不再根据后续升级、删牌和加牌效果反推领取输入；未启动且缺少身份的遗物完成记录会明确停止。
没有 `end_turn` 记录的胜利尾段，也不再根据光球、能力或遗物效果补交结束回合；这可能减少 v6 和 v7 的终局覆盖。
致命手牌自伤也不再依据卡牌种类及死亡效果补交缺失的结束回合输入；相应的专属终局消费协议已删除，
原生取消操作的格式解析和普通明确输入后的死亡验证保留。
有明确输入、但效果回调早于动作记录的顺序适配仍保留。选牌仅对符合来源约束的原生合法实例进行有限搜索；已知来源身份不因后续校验失败而改选。

v6 战斗效果支持双向延迟对账：来源 `hit`、`power`、`move` 或原生记录先到时，保留证据，后续明确输入及来源记录到达后继续匹配。来源先到的待对齐记录不得跨回合；两边未对齐记录都不得用于提交战斗样本，也不得跨房间、恢复或记录结束边界。动作合法性、目标、选牌及专用效果窗口仍即时检查，不根据效果补造动作。一般效果保留顺序；仅同一原生输入内、相同施加者对已绑定的不同目标连续施加同种状态时允许来源换序，伤害、死亡、同目标及跨输入效果不放宽。数值和身份仍须完全匹配。

v6 多页事件保留每页结束时的原生状态与来源效果，到事件退出时统一核对金币／血量快照、药水库存、牌组、遗物及附魔。下一页不能用新状态覆盖前一页的证据；奖励身份、选牌完成和原生历史仍在推进前检查。审计中的 `validated_event_stages` 区分 `observed_at_sequence` 与 `checked_at_sequence`；`creature_evidence` 中的 `deferred_sequences`、`pending_source_sequences`、`deferred_native_cursors`、`reordered_sequences` 分别记录来源暂存、仍待对齐、原生暂存及换序匹配。

含控制台命令或缺少开局的日志整局排除，包括此前已验证片段。转换结果记录 `replay_eligibility_version=1`；训练入口拒绝未经筛选的旧样本。特定解锁配置可在全程校验通过后接受，但必须绑定原始日志哈希，记录为推断配置；同一源轨迹只导出一份样本。配置见 [replay-profiles-v1.json](data/replay-profiles-v1.json)。

下载与转换现接受 `v0.111.0` 的不同构建后缀，原始完整版本仍保留；列表标为该版本的已知 `0.1.0+41cef1ea4657c524aa50e870df009e56337e8c32` 写法也可作为候选。引擎仍固定为 build `24724944`，候选准入不代表跨构建重放已验证。转换器按 header 适配 replay v6/v7；缺少模组环境信息的来源仅能通过 `--allow-unknown-environment` 导出独立 v2 候选，现有训练入口仍拒绝自动加载。适配结果和限制见 [v6 第三轮迭代](docs/validation/replay-iteration-3.md)。下载筛选规则 v2 会在恢复时重新检查旧规则因版本拒绝的 v7 来源。

V1 不承诺所有公开日志都能恢复；环境不兼容、输入缺失和剩余适配差异见最新验收报告。完整胜利路径包含 [Architect 剧情对话归一化](docs/validation/replay-v1-100.md)，仍要求原生胜利结算通过。选牌取消权限和[特殊卡牌奖励](docs/validation/protocol.md)已改变观察／词表，旧模型需要迁移或重训。

词表由协议固定类别/关系、训练观察与 `data/catalog-24724944.json` 的静态目录合并并冻结，随模型保存。目录包含注册模型、古代事件选项声明、事件页面和可见属性名称等；同一模型或事件选项在实体、候选和提示来源中[共享身份索引及 embedding](docs/validation/vocabulary.md)。未知类别或关系仍明确报错，训练默认不再过滤未覆盖类别。共享身份已更新 tensor schema，旧 checkpoint 需要重训或显式迁移。代表性验证不等于穷举所有机制。模型采用 PyTorch 与 Transformers 层栈，CPU/MPS 均支持；历史极小模型 batch=4 的本机实测 CPU 更快。


## 训练实验

模型尺寸、Muon/AdamW、训练设备与日志由 [YAML 配置](configs/train/muon.yaml)管理：

起点为 d64、10 层编码器/2 层解码器，Muon、MPS、batch 64、6 epochs、seed 42。
默认启用编译；可用 `--no-compile` 关闭，或用 `--device cpu` 改为 CPU。
验证集按玩家/种子连通组划分 10%，当前数据对应训练 41,782 条、验证 9,856 条
（预检查前计数，连通组大小不同，因此样本比例不等于 10%）。输出目录是
`.local/training/imitation-baseline/`，首次启动不加 `--resume`。

```sh
uv run --project . python -u -m autospire.cli.train --stage imitation --config configs/train/muon.yaml
```

训练自动启动本地 Trackio 看板，浏览器打开 http://127.0.0.1:7860。
数据保存在 `.local/training/trackio/`；当前 YAML 关闭固定样本诊断，保留分项验证。
训练结束后可用 `TRACKIO_DIR="$PWD/.local/training/trackio" uv run --project . trackio show --project autospire --host 127.0.0.1` 独立查看历史结果。
命令行可覆盖 YAML；每次实验需使用独立输出目录。完整说明见
[训练配置与可视化](docs/validation/model.md#yaml-实验配置与训练可视化)。

## 强化学习

已提供全角色 A0 的 PPO + GAE 入口，支持多引擎并发采样、合批策略推理、共享编码器的价值头、
检查点恢复与独立分角色评估。上面的模仿训练完成后，显式启动 PPO：

```sh
uv run --project . python -u -m autospire.cli.train --stage ppo --config configs/rl/local.yaml
```

默认加载 `.local/training/imitation-baseline/model`，输出 `.local/rl/ppo-baseline/`。
先执行 10 轮，每轮 1,024 个完整游戏动作，8 个引擎，CPU；PPO minibatch 为 64。
休息点防循环、可见信息水晶球托管与编译开启。并发数可用 `--num-envs` 调整。
初始策略及第 10 轮各评估 25 局（每角色 5 局），用于检查流程和观察趋势，不能确认胜率提升。
需要确认效果时，新建输出目录并使用 `--eval-games-per-character 20`。
用相同配置及输出目录加 `--resume --rounds 110`，表示在第 10 轮后追加 100 轮。
目前已验证实现与真实引擎并发动作链路，尚未执行正式学习实验或证明胜率提升。
完整配置、测量、恢复和验收边界见[强化学习说明](docs/validation/rl.md)。

两个阶段都支持 `--config`、`--output`、`--device`、`--resume`；命令行覆盖阶段配置。
模仿训练的 `--resume` 默认选择最近检查点，也可指定路径；PPO 从输出目录中的完整检查点恢复。
用 `--stage imitation --help` 或 `--stage ppo --help` 查看各阶段参数。

终端共享阶段进度、耗时、可估算的剩余时间和学习指标表格。模仿训练显示损失与完整游戏动作
准确率；PPO 显示当前游戏位置、训练采样的平均推进楼层与胜率，以及独立评估对初始策略的变化。
没有完成局时显示“暂无结果”。看板另提供分角色楼层、胜率、评估区间、截断局数和 PPO 学习指标。

只读查看保存的实验状态：

```sh
uv run --project . python -m autospire.cli.train --stage imitation --status --output /path/to/imitation-run
uv run --project . python -m autospire.cli.train --stage ppo --status --output /path/to/ppo-run
```

状态查看不加载模型或启动引擎。PPO 的 `progress.json` 保存最近阶段快照与更新时间；
快照不代表进程仍然存活。训练采样与独立评估分别统计，不能用采样表现代替配对评估结论。
