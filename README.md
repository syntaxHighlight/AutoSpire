# AutoSpire

《杀戮尖塔 2》玩家可知观察的实体编码与分步动作协议。设计见 [.scratch/tokenizer/spec.md](.scratch/tokenizer/spec.md)，实现任务见 [.scratch/tokenizer/issues](.scratch/tokenizer/issues)。

## 当前进度

任务 01–09 已完成：实体张量、分步合法动作、完整决策阶段代表性样本，以及约 32 万参数的稠密 Transformer 接入。CPU/MPS 前向、反向、保存加载及基准已验证，详见 [模型报告](docs/validation/model.md)。已完成首次 bootstrap（见同一模型报告），尚未验证自主通关能力。

最新[决策样本提取](docs/validation/replay-decisions.md)基于 323 条来源：262 条轨迹提供 1,852 场已校验战斗，保留原有 40,092 个战斗样本，并新增 11,546 个非战斗样本，总计 51,638 个。新增样本中 7,795 个来自未完整重放轨迹的已校验前段。80 条完整重放（79 条死亡、1 条胜利）；本轮未训练模型。原 [100 条 V1 验收](docs/validation/replay-v1-100.md)保留为历史证据，不能代替最新数据统计。协议覆盖见 [协议验证](docs/validation/protocol.md)。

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

## 本地文件组织

`configs/train/muon.yaml` 和 `configs/rl/local.yaml` 是维护中的训练入口。
绑定本机模型、输出目录的实验配置放在 `.local/experiments/`，新实验从通用配置复制并指定独立输出目录。
已运行实验的实际参数以各输出目录内的 `resolved-config` 为准。

| `.local/` 路径 | 用途 |
| --- | --- |
| `runtime/` | .NET 9 运行时及 CLI 工作目录 |
| `cache/` | uv、NuGet 可再生成缓存 |
| `data/` | 原始回放与当前训练数据；manifest 已指向新位置 |
| `training/` | 模仿训练；`pretrained/` 为迁移模型，`trackio/` 为看板数据 |
| `rl/` | 强化学习实验与检查点 |
| `experiments/` | 本机实验及一次性迁移配置 |
| `diagnostics/` | 必要验证结果与旧引擎差异补丁 |
| `secrets/` | 本地凭据，目录仅当前用户可访问 |

旧源码副本、准备仓库、bundle、临时探针和过期转换报告已删除。
旧引擎副本中独有的两份源码差异保存在 `diagnostics/legacy-engine.patch`，基于
`084d1aa`，已验证可还原。模仿训练与 RL 实验输出路径保留；数据搬移仅更新
清单路径及模仿检查点的数据路径字段，不改变模型、优化器、随机状态或样本。
历史运行报告中的原始路径仍作为来源记录保留。

## 脚本入口

`scripts/` 根目录只保留日常训练与查看入口：`bootstrap_policy.py`、`train_rl.py`、`report_rl.py`。

| 子目录 | 保留工具 |
| --- | --- |
| `scripts/replays/` | 候选下载、转换、报告、编码审计 |
| `scripts/maintenance/` | 静态目录采集、环境检查、模型基准、导出、词表迁移 |

固定 100 局下载器、V6 探针和六个旧场景采集脚本已退役。现有最小夹具及测试保留；
采集历史可通过 Git 查阅，需要新增场景时按当前协议构建受控回归输入。

## 当前协议限制

支持进程内战斗重载、检查点一致的未完成事件重载，以及存档点牌组匹配，具体条件见 [V1 验收](docs/validation/replay-v1-100.md)。不精确实例映射仅按存档点牌组的顺序及完整属性校验，不搜索排列或候选分支。水晶球操作恢复已停止投入；缺少揭格／工具输入时明确停止，只保留此前通过校验的完整战斗。

含控制台命令或缺少开局的日志整局排除，包括此前已验证片段。转换结果记录 `replay_eligibility_version=1`；训练入口拒绝未经筛选的旧样本。特定解锁配置可在全程校验通过后接受，但必须绑定原始日志哈希，记录为推断配置；同一源轨迹只导出一份样本。配置见 [replay-profiles-v1.json](data/replay-profiles-v1.json)。

下载与转换现接受 `v0.111.0` 的不同构建后缀，原始完整版本仍保留；列表标为该版本的已知 `0.1.0+41cef1ea4657c524aa50e870df009e56337e8c32` 写法也可作为候选。引擎仍固定为 build `24724944`，候选准入不代表跨构建重放已验证。正式转换要求 replay v7；V6 实验入口已移除。下载筛选规则 v2 会在恢复时重新检查旧规则因版本拒绝的 v7 来源。

V1 不承诺所有公开日志都能恢复；环境不兼容、输入缺失和剩余适配差异见最新验收报告。完整胜利路径包含 [Architect 剧情对话归一化](docs/validation/replay-v1-100.md)，仍要求原生胜利结算通过。选牌取消权限和[特殊卡牌奖励](docs/validation/protocol.md)已改变观察／词表，旧模型需要迁移或重训。

词表由协议固定类别/关系、训练观察与 `data/catalog-24724944.json` 的静态目录合并并冻结，随模型保存。目录包含注册模型、古代事件选项声明、事件页面和可见属性名称等；同一模型或事件选项在实体、候选和提示来源中[共享身份索引及 embedding](docs/validation/vocabulary.md)。未知类别或关系仍明确报错，训练默认不再过滤未覆盖类别。共享身份已更新 tensor schema，旧 checkpoint 需要重训或显式迁移。代表性验证不等于穷举所有机制。模型采用 PyTorch 与 Transformers 层栈，CPU/MPS 均支持；历史极小模型 batch=4 的本机实测 CPU 更快。


## 训练实验

模型尺寸、Muon/AdamW、训练设备与日志由 [YAML 配置](configs/train/muon.yaml)管理：

```sh
uv run --project . python -u scripts/bootstrap_policy.py --config configs/train/muon.yaml
```

训练自动启动本地 Trackio 看板，浏览器打开 http://127.0.0.1:7860。
数据保存在 `.local/training/trackio/`；当前 YAML 已启用固定样本诊断和分项验证。
训练结束后可用 `TRACKIO_DIR="$PWD/.local/training/trackio" uv run --project . trackio show --project autospire --host 127.0.0.1` 独立查看历史结果。
命令行可覆盖 YAML；每次实验需使用独立输出目录。完整说明见
[训练配置与可视化](docs/validation/model.md#yaml-实验配置与训练可视化)。

## 强化学习

已提供全角色 A0 的 PPO + GAE 入口，支持多引擎并发采样、合批策略推理、共享编码器的价值头、
检查点恢复与独立分角色评估。准备正式模仿模型后运行：

```sh
uv run --project . python -u scripts/train_rl.py --config configs/rl/local.yaml \
  --model /absolute/path/to/imitation-artifact --output .local/rl/experiment-01
```

默认先执行 10 轮；每轮按完整游戏动作计数。并发数可用 `--num-envs` 调整。
用相同配置及输出目录加 `--resume --rounds 110`，表示在第 10 轮后追加 100 轮。
现有 d64/d256 产物仅用于测试，本入口不会自动选择它们。
目前已验证实现与真实引擎并发动作链路，尚未执行正式学习实验或证明胜率提升。
完整配置、测量、恢复和验收边界见[强化学习说明](docs/validation/rl.md)。
