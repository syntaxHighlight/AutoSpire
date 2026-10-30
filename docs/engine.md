# 本地引擎

游戏固定为 Steam public-beta build `24724944`（`v0.111.0+41cef1ea`），执行运行时固定 .NET `9.0.20`。仅使用隔离的游戏副本，不修改 Steam 安装，不提交或分发游戏 DLL。早期 .NET 10 实验存在 Harmony 补丁失败，不能作为有效运行配置。

## 构建与执行

可以用微软 dotnet-install 脚本将运行时安装到项目内，参数为
`--runtime dotnet --version 9.0.20 --install-dir "$PWD/.local/runtime/dotnet" --no-path`。
若 PATH 已有 .NET 9，无需设置 `AUTOSPIRE_DOTNET`。

回放私有能力 `replay_search_checkpoint_version=1` 提供 `capture_search_checkpoint` 与
`import_search_checkpoint`，目前只支持已完成且未执行入口后动作的普通战斗入口。
导入必须使用新进程中的相同完整初始化配置，并校验来源、前缀、执行身份及有效原生运行时。
快照保存原生隐藏状态、重构书签和可证明位置的对象引用；无法证明可恢复的位置返回正常未命中，
身份或内容损坏则报错。它不增加来源 reload 计数，也不代替普通来源恢复协议。
搜索专用加载会补回原生保存时省略的地图 `can_modify=false`，避免加载构造器默认 true
改变地图；原始存档摘要和普通来源加载保持原有行为。完整保存与恢复后后缀仍须通过等价校验。
该能力仅用于构建器内部，不能进入玩家场景观察或最终 IR 的执行依赖。

引擎唯一源码位于 `vendor/sts2-cli` submodule；不再维护 `integrations/sts2-cli` 副本或字符串替换安装器。先按子仓库 `setup.sh` 准备本地依赖，再从项目根执行：

```sh
DOTNET_CLI_HOME="$PWD/.local/runtime/dotnet-home" NUGET_PACKAGES="$PWD/.local/cache/nuget" \
  dotnet build vendor/sts2-cli/src/Sts2Headless/Sts2Headless.csproj
export AUTOSPIRE_DOTNET="$PWD/.local/runtime/dotnet/dotnet"
export AUTOSPIRE_ENGINE="$PWD/vendor/sts2-cli"
UV_CACHE_DIR=.local/cache/uv uv run --project . python scripts/diagnostics/probe_engine.py \
  --engine vendor/sts2-cli --output .local/diagnostics/probe.jsonl
```

原游戏 DLL 的首次验证 SHA256 为 `9cb4f1ad8c9f284aa8fec3122ffd6d780bbf543d875c817abdd12ff63fbf12b4`；上游 setup 处理后的隔离副本为 `6e142d54e4abc39298b7f5df292905c4ef4c261d6b51afbde90e61f447c05711`。最新实际引擎与 DLL 指纹以 各批次 `run.json` 与冻结引擎快照 为准；首次真实出牌证据保存在 `tests/fixtures/protocol/combat-roundtrip.json`。

## 源码边界

`RunSimulator.cs` 保留一局游戏的创建与命令协调。原生适配实现按职责组织：

| 目录 | 职责 |
| --- | --- |
| `Simulation` | 动作提交、决策点识别、选择与调试控制 |
| `Presentation` | 地图、战斗、事件、玩家和房间状态投影 |
| `Runtime` | 模型初始化、同步上下文与原生任务等待 |
| `Persistence` | 存档读取、保存及 schema 校验 |
| `Localization` | 文本读取与既有本地化兼容补丁 |
| `Headless` | 无界面适配统一安装入口；新增游戏/界面耦合适配放在 `Compatibility`，已有实现按需迁移 |

同步上下文、文本读取和存档 schema 校验使用独立类；仍需共享一局游戏状态的实现保留
`RunSimulator` partial，其公开调用方式不变。`AutoSpire*Evidence.cs` 集中原生证据捕获。

`autospire-observation-v2` 的 `state` 是 Python 观察与动作解析的共同决策快照。v2 缺失快照时明确失败，不回退混用 CLI 顶层字段；v1 历史夹具仍可读取。`AutoSpireOperations.cs` 统一等待决策、挂起操作、选择后续执行及错误传播，奖励、事件、商店通过原生游戏操作执行。

公开动作携带 `action_ir_schema: autospire-action-ir-v1`。每个合法动作的 `parameters`
明确引用角色；水晶球选项额外提供 `tool`（`small`／`big`）、`x`、`y`，与该选项的
原生命令一一对应。选牌约束使用 `parameter_role: selected` 并保留数量、取消条件和
顺序语义。模型使用这些结构参数，不再从场景附件中反推动作含义；场景中的可见属性
仍用于理解游戏状态。引擎 IR 不包含模型词表、PAD 或去噪位置。

动作语义与转换的职责见 [ADR 0017](adr/0017-public-action-ir.md)。旧训练数据通过
一次性离线迁移切换，生产加载不提供双格式兼容或专门的旧格式拒绝逻辑。

无头兼容层只补齐实际需要的方法签名和表现层调用，不重新实现游戏规则。已修复的 `Node.GetIndex(bool)`、`Callable.From<T>(Func<T>)` 行为由子仓库 `tests/GodotStubs.Smoke` 和主仓库 `tests/game/engine/test_godot_compatibility.py` 约束。特殊卡牌奖励使用原生领取流程；读取私有 `_card` 字段的适配边界需要在升级游戏版本时重新验证。

`Headless/HeadlessAdapters.cs` 统一安装表现、交互与游戏耦合适配。纯显示和显示等待可省略；玩家选择仍经现有 selector 与 `AutoSpireOperations` 挂起/恢复；节点判定或回调中的游戏效果必须单独核实，不能统一返回成功。Godot stubs 不承载商店、事件等游戏规则。

FOUL_POTION 在普通 `MerchantRoom` 中的可用性原先依赖商人界面节点，现由
`Headless/Compatibility/MerchantPotion.cs` 在无界面模式下补齐该判定。
原生 `NMerchantRoom.FoulPotionThrown` 仅包含音效、台词和震动，金币仍由原生
`OnUse` 发放，药水仍由原生动作消耗。`TargetedNoCreature` 传空生物目标，避免
被 `UsePotionAction` 的目标校验拒绝。假商人事件把游戏效果放在界面节点判断内，
本适配不放行该分支；仍需后续专门处理。代表原生场景见
`tests/game/engine/test_headless_merchant_potion.py`。

Neutralize 已删除历史 `OnPlay` 替代补丁，使用原生 `AttackCommand` 执行伤害及 Weak。
当前表现层 stubs 已能支持该流程，无需额外规则补丁。
`tests/game/engine/test_native_neutralize.py` 使用真实 .NET 9 验证普通与升级数值、攻击前后钩子、
命中次数修改、攻击历史和目标死亡；原生伤害监听器异常及空目标错误均正常传播。

回放职责分工：模拟器执行原生动作、资源变化和存档恢复，提供请求、实际写入与完成状态的证据。
转换器解释 v6/v7 来源格式、对应来源实例与原生实例、按顺序消费证据，并管理已验证前缀与恢复预算。
来源缺失输入的识别保留在转换器；它不能用显示数值或事件专用公式代替原生资源变化。

古代事件完成时，原生 `EventRoom.OnEventStateChanged` 会保存 `pre_finished_room`。
`AutoSpireFinishedEventCheckpoint.cs` 捕获这次真实保存，并在保存和底层写入任务成功后发布
`pre_finished_event` 书签。恢复加载原生已完成事件，保留已领取的遗物和资源，不重选奖励。
IR v4 的 `event` 恢复模式与入口、战斗奖励模式分别校验阶段及来源存档资源。
私人 `replay_evidence.combat_current_side` 用于确认自动结束回合后、轮数尚未增加时的敌方选择；
它不进入模型观察，也不会产生额外结束回合动作。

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

删牌奖励以 `card_removal` 暴露，沿用原生领取与选牌流程；新建词表包含此类别，已有冻结词表不会自动扩展。重放器按遗物奖励的选择开始记录提交动作，并用同房间的完成记录核对嵌套效果。卡包选择要求卡牌与升级等级完整匹配，适配层在恢复原生操作前记录选择证据。Amalgamator 与 PunchOff 的兼容补丁仅在测试运行时缺少游戏节点时省略屏幕震动，保留删牌、加牌、奖励和事件完成逻辑。这些行为由 `tests/replay/playback/native/test_reward_recovery.py` 的真实引擎测试覆盖。

采集脚本记录实际提交、dirty 状态和源码哈希。`.local/`、子仓库 `lib/` 和构建输出不进入版本控制；长期最小测试输入位于 `tests/fixtures`。

2026-10-06：修复 Burst 重复施放 Survivor 时丢失第二次弃牌选择的问题。
选择完成的任务回调可同步创建下一个选择，因此必须先清理旧选择，再完成任务；取消选择复用相同逻辑。
此前会错误返回 combat_play，下一次出牌触发引擎内部 10 秒超时，提高 Python engine_timeout 无法修复。
`tests/replay/playback/native/test_reward_recovery.py::test_burst_survivor_preserves_second_discard_selection`
覆盖两次弃牌及后续攻击，相关测试共 12 项通过。本地引擎已重新构建。

2026-10-06：补齐 Godot.Vector2I.One 的静态属性 ABI（值为 (1,1)），并完整接入
CrystalSphere 小游戏。仅补该属性仍会在 NCrystalSphereScreen.ShowScreen 空引用；
现在只替换显示层，工具及格子通过协议选择，原生 CellClicked、PlayMinigame、奖励同步器
继续负责揭格、诅咒、金币、药水、选牌和事件完成。当前回放构建器生成原生合法点击路径。

协议复用 event_choice / choose_option，choice context 为 EVENT.CRYSTAL_SPHERE:minigame，
kind 为 crystal_sphere_small / crystal_sphere_big。index=2*(y*11+x)+tool（Small=0，Big=1）。
242 个选择记录包含两种工具及全部格子的可见状态，只有未揭格合法；一次动作同时确定工具
和格子，避免工具切换空循环。隐藏格绝不读取 Item 或输出奖励类型，已揭格只输出可见奖励
类别及稀有度，不泄露隐藏布局、物品占地范围。两种付款分支及原生奖励/选牌续接均有真实测试。

2026-10-16：仅显式开启 `replay_evidence` 时增加 `crystal_sphere_version=1` 私有构建证据，
包含实际棋盘占地、静态稀有度及药水生成预测。预测只在 `Rng.ToSerializable()` 的副本上运行，
至多枚举三件药水的 15 个非空顺序，另含空序列；不写真实 RNG、不建立奖励或触发效果。
普通运行和玩家观察保持雾遮蔽。构建只将合法点击写入 IR，游戏效果仍经原生 `CellClicked` 和奖励同步器执行。

新增 18 个目录类别值，不改变张量布局或动作符号。旧强化学习揭格托管器已退役；当前原生协议和回放求解不依赖该控制器。
GodotStubs.Smoke 同时验证 One 属性签名和值；用本地 .NET 9 执行其编译产物。

历史 v6 逐效果对账已退出当前回放路径。原生观察、动作、选择和存档机制仍服务于
IR 回放、环境调试及训练运行；不能仅因删除旧 Python 转换器而删除这些共用能力。
当前回放契约见[回放参考](reference/replay.md)。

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
git -C vendor/sts2-cli bundle create "$PWD/.local/diagnostics/sts2-cli-bundle" autospire
git -C vendor/sts2-cli bundle verify "$PWD/.local/diagnostics/sts2-cli-bundle"
```

在已取得匹配主仓库 gitlink、且 `vendor/sts2-cli` 尚不存在的新工作副本中，传入 bundle 后执行：

```sh
git submodule init
git clone -b autospire /absolute/path/sts2-cli-bundle vendor/sts2-cli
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

## 确定 IR 执行通道

v5 IR 使用 `replay_action`（action、args）执行已选定命令，与普通动作共用 ExecuteAction。
回放会话的决策响应包含 `replay_operation`：executed、completed、finished_combats。
completed 来自原生操作、选择器、队列和同步上下文生命周期；finished_combats 统计成功完成的原生
EndCombatInternal 任务，构建器不能用来源 combat_end 替代它。恢复响应也提供完成状态。
明确拒绝带 replay_rejection；异常或传输错误不得被当作搜索候选不合法。
此通道不运行自动策略，既有 advance 和训练复用接口继续保留。

ready 握手中的 replay_execution_version=1 表示支持上述确定命令和完成回执。
旧引擎不能通过 Python 自动策略补齐此协议；需要按本文重新构建并固定引擎身份。
