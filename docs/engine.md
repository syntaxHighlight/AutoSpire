# 本地引擎

游戏固定为 Steam public-beta build `24724944`（`v0.111.0+41cef1ea`），执行运行时固定 .NET `9.0.20`。仅使用隔离的游戏副本，不修改 Steam 安装，不提交或分发游戏 DLL。早期 .NET 10 实验存在 Harmony 补丁失败，不能作为有效运行配置。

## 构建与执行

引擎唯一源码位于 `vendor/sts2-cli` submodule；不再维护 `integrations/sts2-cli` 副本或字符串替换安装器。先按子仓库 `setup.sh` 准备本地依赖，再从项目根执行：

```sh
DOTNET_CLI_HOME="$PWD/.local/runtime/dotnet-home" NUGET_PACKAGES="$PWD/.local/cache/nuget" \
  dotnet build vendor/sts2-cli/src/Sts2Headless/Sts2Headless.csproj
export AUTOSPIRE_DOTNET="$PWD/.local/runtime/dotnet/dotnet"
export AUTOSPIRE_ENGINE="$PWD/vendor/sts2-cli"
UV_CACHE_DIR=.local/cache/uv uv run --project . python scripts/maintenance/probe_environment.py \
  --engine vendor/sts2-cli --output .local/diagnostics/probe.jsonl
```

原游戏 DLL 的首次验证 SHA256 为 `9cb4f1ad8c9f284aa8fec3122ffd6d780bbf543d875c817abdd12ff63fbf12b4`；上游 setup 处理后的隔离副本为 `6e142d54e4abc39298b7f5df292905c4ef4c261d6b51afbde90e61f447c05711`。最新实际引擎与 DLL 指纹以 [V1 验收](validation/replay-v1-100.md) 为准；首次真实出牌证据保存在 `tests/fixtures/protocol/combat-roundtrip.json`。

## 源码边界

`RunSimulator.cs` 保留一局游戏的创建与命令协调。原生适配实现按职责组织：

| 目录 | 职责 |
| --- | --- |
| `Simulation` | 动作提交、决策点识别、选择与调试控制 |
| `Presentation` | 地图、战斗、事件、玩家和房间状态投影 |
| `Runtime` | 模型初始化、同步上下文与原生任务等待 |
| `Persistence` | 存档读取、保存及 schema 校验 |
| `Localization` | 文本读取与既有本地化兼容补丁 |

同步上下文、文本读取和存档 schema 校验使用独立类；仍需共享一局游戏状态的实现保留
`RunSimulator` partial，其公开调用方式不变。`AutoSpire*Evidence.cs` 集中原生证据捕获。

`autospire-observation-v2` 的 `autospire.state` 是 Python 观察与动作解析的共同决策快照。v2 缺失快照时明确失败，不回退混用 CLI 顶层字段；v1 历史夹具仍可读取。`AutoSpireOperations.cs` 统一等待决策、挂起操作、选择后续执行及错误传播，奖励、事件、商店通过原生游戏操作执行。

无头兼容层只补齐实际需要的方法签名和表现层调用，不重新实现游戏规则。已修复的 `Node.GetIndex(bool)`、`Callable.From<T>(Func<T>)` 行为由子仓库 `tests/GodotStubs.Smoke` 和主仓库 `tests/game/test_godot_compatibility.py` 约束。特殊卡牌奖励使用原生领取流程；读取私有 `_card` 字段的适配边界需要在升级游戏版本时重新验证。

Neutralize 已删除历史 `OnPlay` 替代补丁，使用原生 `AttackCommand` 执行伤害及 Weak。
当前表现层 stubs 已能支持该流程，无需额外规则补丁。
`tests/game/test_native_neutralize.py` 使用真实 .NET 9 验证普通与升级数值、攻击前后钩子、
命中次数修改、攻击历史和目标死亡；原生伤害监听器异常及空目标错误均正常传播。

回放职责分工：模拟器执行原生动作、资源变化和存档恢复，提供请求、实际写入与完成状态的证据。
转换器解释 v6/v7 来源格式、对应来源实例与原生实例、按顺序消费证据，并管理已验证前缀与恢复预算。
来源缺失输入的识别保留在转换器；它不能用显示数值或事件专用公式代替原生资源变化。

玩家治疗增加 `player_heal_history_version=1` / `player_heals`，最大生命变化增加
`player_max_hp_history_version=1` / `player_max_hp_changes`。独立的
`AutoSpirePlayerHealingEvidence.cs` 捕获原生 `HealInternal` 请求、直属 HP 写入游标及完成状态，
并记录真实 MaxHP 写入；满血治疗也保留请求。转换器据此核验休息治疗及事件治疗，
不再从选项显示值计算治疗量，也不再为 Byrdonis EAT 重建增血公式。
这些字段只属于 `replay_evidence`，不进入策略观察；相关转换和恢复需要重新构建的引擎。
休息治疗当前要求该次输入没有额外 MaxHP 写入；即使上限经过往返变化后恢复原值，也明确拒绝。
在增加对应来源流水消费者之前，不接受这类复合休息效果。

被阻止的自动出牌使用 `blocked_auto_history_version=2`。模拟器在真实 outer task 成功完成，
且直属牌堆写入与 helper 结果均核验后，追加完成凭据；原始阶段流水继续用于诊断。
转换器按完成凭据消费原有游标范围，不再重建固定五阶段或 Play→Discard 的内部执行规则。
pending、失败状态、flush／药水标记的捕获时点、来源实例映射仍须分别核验；稍后完成的任务
不能补证早先标记。此协议要求更新后的模拟器，旧版本流水不能作为新的完成证明。

回合末移牌使用 `turn_end_card_history_version=4`。模拟器在原生调用方取得实际 Resolve
任务结果后冻结 `operation_completed`，证明实际移牌或战斗结束取消；普通弃牌与虚无耗尽
均由原生执行。转换器消费完成凭据及其游标范围，保留来源身份、顺序和捕获时点校验，
不再推演固定五阶段、牌堆位置或表现层参数。`ending_cancelled` 只供来源结束校验，
仍阻止普通 flush 和 checkpoint 接受；旧版本证据不能冒充新完成凭据。

删牌奖励以 `card_removal` 暴露，沿用原生领取与选牌流程；新建词表包含此类别，已有冻结词表不会自动扩展。重放器按遗物奖励的选择开始记录提交动作，并用同房间的完成记录核对嵌套效果。卡包选择要求卡牌与升级等级完整匹配，适配层在恢复原生操作前记录选择证据。Amalgamator 与 PunchOff 的兼容补丁仅在测试运行时缺少游戏节点时省略屏幕震动，保留删牌、加牌、奖励和事件完成逻辑。这些行为由 `tests/replay/recovery/test_reward_recovery.py` 的真实引擎测试覆盖。

采集脚本记录实际提交、dirty 状态和源码哈希。`.local/`、子仓库 `lib/` 和构建输出不进入版本控制；长期最小测试输入位于 `tests/fixtures`。

2026-10-06：修复 Burst 重复施放 Survivor 时丢失第二次弃牌选择的问题。
选择完成的任务回调可同步创建下一个选择，因此必须先清理旧选择，再完成任务；取消选择复用相同逻辑。
此前会错误返回 combat_play，下一次出牌触发引擎内部 10 秒超时，提高 Python engine_timeout 无法修复。
`tests/replay/recovery/test_reward_recovery.py::test_burst_survivor_preserves_second_discard_selection`
覆盖两次弃牌及后续攻击，相关测试共 12 项通过。本地引擎已重新构建。

2026-10-06：补齐 Godot.Vector2I.One 的静态属性 ABI（值为 (1,1)），并完整接入
CrystalSphere 小游戏。仅补该属性仍会在 NCrystalSphereScreen.ShowScreen 空引用；
现在只替换显示层，工具及格子通过协议选择，原生 CellClicked、PlayMinigame、奖励同步器
继续负责揭格、诅咒、金币、药水、选牌和事件完成。强化学习可用可见信息控制器托管揭格；
付款分支和奖励领取仍由模型决定。

协议复用 event_choice / choose_option，choice context 为 EVENT.CRYSTAL_SPHERE:minigame，
kind 为 crystal_sphere_small / crystal_sphere_big。index=2*(y*11+x)+tool（Small=0，Big=1）。
242 个选择记录包含两种工具及全部格子的可见状态，只有未揭格合法；一次动作同时确定工具
和格子，避免工具切换空循环。隐藏格绝不读取 Item 或输出奖励类型，已揭格只输出可见奖励
类别及稀有度，不泄露隐藏布局、物品占地范围。两种付款分支及原生奖励/选牌续接均有真实测试。

新增 18 个目录类别值，不改变张量布局或动作符号。启用托管时网格不会送入模型，旧词表无需扩容；
仅直接用模型选格需要迁移。配置见 [强化学习说明](validation/rl.md#crystalsphere-托管)。
GodotStubs.Smoke 同时验证 One 属性签名和值；用本地 .NET 9 执行其编译产物。

2026-10-06：重放证据增加 `card_payment_version=1`，并在原生 BeforeCardPlayed
捕获每次出牌实际支付的能量和星星，供 v6 缺少能量遥测时独立核验。
这些字段仅位于 `replay_evidence`，不进入模型观察。旧引擎缺少能力时 v6 重放停止；
更新源码后需要重新构建。适配范围和验收见 [v6 第一轮迭代](validation/replay-iteration-1.md)。

2026-10-06：v6 第二轮增加 `hand_flush_version=1` 与 `card_departure_version=1`。
原生 AfterFlush 冻结 flushed/retained 身份、元数据及历史游标，弃牌/耗尽另有独立历史，
用于恢复旧记录器缺失的回合清理记录。接受边界必须消费完整证据，不能携带未核验离手
提交样本。新增字段仍仅用于 replay_evidence；源码更新后需重新构建。
验收见 [v6 第二轮迭代](validation/replay-iteration-2.md)。

## 本地源码迁移

定制源码已发布到私有仓库 [syntaxHighlight/sts2-cli](https://github.com/syntaxHighlight/sts2-cli)，
`.gitmodules` 指向该仓库，`autospire` 为默认分支，保留上游 Git 历史。
上游为公开仓库，GitHub 不支持将其原生 fork 设为私有，因此使用独立私有副本；
本地子仓库的 `upstream` 远端指向 `wuhao21/sts2-cli`，`origin` 指向私有副本。
取得私有仓库访问权限并配置 GitHub 认证后，新工作区可直接执行：

```sh
git submodule update --init vendor/sts2-cli
```

无法访问私有仓库时，仍可使用下方 bundle 方式迁移。
旧 bundle 和重复源码备份已删除；需要迁移时重新生成 bundle，以包含当前主仓库
gitlink 对应的提交。bundle 不包含未提交修改、游戏 DLL 或构建产物。

需要迁移时，先保存所需源码修改为本地提交，再生成并校验 bundle：

```sh
mkdir -p .local/diagnostics
git -C vendor/sts2-cli bundle create "$PWD/.local/diagnostics/sts2-cli-autospire.bundle" autospire
git -C vendor/sts2-cli bundle verify "$PWD/.local/diagnostics/sts2-cli-autospire.bundle"
```

在已取得匹配主仓库 gitlink、且 `vendor/sts2-cli` 尚不存在的新工作副本中，传入 bundle 后执行：

```sh
git submodule init
git clone -b autospire /absolute/path/sts2-cli-autospire.bundle vendor/sts2-cli
git submodule absorbgitdirs vendor/sts2-cli
git submodule update --no-fetch vendor/sts2-cli
```

游戏依赖和运行时仍需单独准备。当前验收不是仅凭一个 Git 提交即可复现的已发布发行版。

旧本地引擎副本中两份未提交源码的差异保存在 `.local/diagnostics/legacy-engine.patch`，
基于 `084d1aa`。该补丁仅作历史保留，不自动应用到当前引擎。

## 操作调度与运行时优化

操作等待使用版本化唤醒信号；同步上下文串行推进回调，并在回调线程上安装及恢复当前上下文。选牌请求先校验、取卡和解绑，再完成任务，连续选牌不会覆盖下一请求。来源元数据发布失败、原生动作异常及未完成操作均不能发布成功决策或释放生命周期。部分原生 idle/phase 状态没有完成通知，保留最多 25ms 的有界检查；原生吞掉内部取消原因时，外层仍未完成的操作明确超时。

协议响应先完整序列化为 UTF-8 JSON + LF，再与 stdout 日志共用锁写出并刷新；序列化失败不发布半帧。引擎自身使用 `LatestPatch`，与 Python 启动策略一致，只接受 .NET 9 补丁版本。

`System.Runtime.TieredCompilation.CallCountingDelayMs=0` 通过项目的 `RuntimeHostConfigurationOption` 写入构建后的 runtimeconfig，使用[官方运行时配置方式](https://learn.microsoft.com/en-us/dotnet/core/runtime-config/)。固定 .NET 9.0.20 的三轮同路径对照中，590 次完整命令的首局路径均值从 5.634s 降至 4.613s（18.1%），native 内存高水位从约 150.34MB 增至 162.57MB（8.1%）。此结果只覆盖该胜利路径，不证明同进程 JIT 稳态或整轮固定集合收益；UTF-8 写出的耗时差异在波动内。

调度与输出变更保留 JSON framing；后续自动推进使用 IR v4，引擎和运行配置身份也会变化。历史包继续使用绑定的冻结版本；候选包需按现有准入、来源证据及独立复播流程重新构建，不能绕过身份校验。本轮记录见 [02 操作调度](../.scratch/engine-optimization/issues/02-event-driven-operations.md) 和 [05 输出与运行时](../.scratch/engine-optimization/issues/05-output-and-runtime.md)。

## 自动推进与健康终局复用

ready 握手公布 `automatic_advance_version=1`。`advance` 请求携带 `version=1`、当前公开 revision
和 1–32 的 `max_steps`；过期版本、revision 或非法预算在执行前拒绝。政策只包括完整合法集合中
唯一的事件 PROCEED、地图节点、全部奖励处理后的离开动作；其他候选（含药水）保持外部决策。
每一步复用原生动作调度，真实发布观察和保存捕获；返回的顶层 automatic 回执区分已执行与父效果完成。
选择、未完成操作、空合法集合、终局、无进展及预算耗尽均有停止边界。私人回放证据仍不进入模型观察。

ready 同时公布 `run_reuse_version=1`。训练配置 `reuse_engine: true` 可让每条采样轨迹在健康终局后
发送 `start_run.reuse_completed_run=true`；默认关闭。原生核对真实终局、操作/选择/队列归属并清理旧 run，
再创建新实例。错误、超时、截断和恢复会话不能复用；失败退役进程，不能同种子重试伪装成功。
本轮只更新源码和隔离验证引擎，使用 vendor 默认路径前需按本页构建命令重建，不能依赖旧 DLL。
