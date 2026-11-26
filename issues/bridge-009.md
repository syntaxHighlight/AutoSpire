---
id: bridge-009
title: 清理失去用途的回执、奖励状态和重复地图计算
status: done
category: enhancement
triage: needs-triage
depends_on: []
---

草稿，关联[桥接规格](../specs/sts2-cli-bridge-20261118.md)。目标是在固定版本上减少没有消费者的工作，并保留原生调用、同步与发布语义。

- [x] 删除每个宝箱阶段组装的 `_lastTreasureReceipt`。历史 `a3ba0ee` 曾在观察中读它，`ee61633` 已无读端。分别验证原生普通奖励、额外奖励、遗物授予及失败传播仍生效，结算恰一次。移除仅写零／恒假的事件字段、无读端的水晶球字段清单。[宝箱状态](../vendor/sts2-cli/src/Sts2Headless/Presentation/RunSimulator.RoomState.cs) · [事件状态](../vendor/sts2-cli/src/Sts2Headless/Presentation/RunSimulator.EventState.cs)
- [x] 清理只写入 null 的 `_pendingCardReward` 及其旧状态、金币计数和永远到不了的卡奖生成支路。通过 CLI 从真实奖励页打开卡奖，`select_card_reward` 及可用时的 `skip_card_reward` 仍由现行选择器处理。在无待决奖励时不能错误推进。行为修复与本票共用 [003 的场景](bridge-003.md)。[旧卡奖实现](../vendor/sts2-cli/src/Sts2Headless/Simulation/RunSimulator.Rewards.cs) · [现行提交入口](../vendor/sts2-cli/src/Sts2Headless/AutoSpireOperations.cs)
- [x] 地图显示与动作域共享一次原生可达节点枚举，去掉先遍历子节点、随后又被覆写的候选。覆盖起点、普通分支、非邻接旅行和第二 Boss。同一节点在显示与提交中对应同一目的地。节点拓扑、已访和当前标记仍按实际状态更新。[旧候选](../vendor/sts2-cli/src/Sts2Headless/Presentation/RunSimulator.MapState.cs) · [发布时覆写](../vendor/sts2-cli/src/Sts2Headless/AutoSpireObservation.cs)
- [x] 清理无读取者的 `_turnStarted` 和 `_combatEnded` 标记，保留原生事件发出的 `OperationSignal.Pulse()`，用自动结束回合、真实选牌及回调失败验证稳定边界。在该 build 的 TestMode 下定点撤除旧 `PatchCmdWait` 后，两个原生重载传入 750 ms 均应立即完成，Vantom 用防御后能继续两个回合且正确扣费和结算敌方行动。保留输入等待、`Task.Yield` 和队列补丁各自的行为。[事件订阅](../vendor/sts2-cli/src/Sts2Headless/AutoSpireSimulatorLifetime.cs) · [旧等待补丁](../vendor/sts2-cli/src/Sts2Headless/Runtime/RunSimulator.Yield.cs)

实现时用读写引用、Harmony 注册或固定 DLL 的成员引用复核每项删除。无注册的本地化前缀、无调用的等待函数和多余 stub 重载可按同一原则核实。普通战斗计数发现多层稳定性检查。只有在能保留原生故障、待决奖励、选择发布和自动回合的情况下才可合并。没有单独测得的收益记为清理收益，不折算为吞吐。

静态目录、调试命令、进程复用和 `advance` 均有公开入口。原生存档校验供交互终端续档使用。Godot ABI 和无界面适配可能由游戏 DLL 或 JIT 引用。公开入口退役须先确认调用方。可复用[引擎检查](../docs/engine.md#原生检查)和[Godot ABI 检查](../vendor/sts2-cli/tests/GodotStubs.ConnectAbi/Program.cs)验证影响边界。

## 已验证的清理

档案开局、意图查阅和开场对白已按用途加入清单。当前工作树相对同一上游基点的差异按 26 个用途组逐路径核对。新增读出只在正常局内允许查阅时建立四册内容，并在后续决策复用。没有为维护图鉴缓存向原版添加 Harmony 补丁。路径有用途的判断与每条原生规则是否已被忠实读出分别由两份清单追踪。[逐路径归属](../specs/sts2-cli-fork-scope.mjs) · [原生条件](schema-011.md#暂停菜单可查的四册) · [局部查询成本](schema-015.md#图鉴查询和真实提交的联合短测)

`rg` 检查 fork 的 C# 源后，旧宝箱回执、只写 null 的卡奖、两个未被等待的事件对象和 CmdWait 补丁均无引用。奖励/嵌套与原生故障沿 [003](bridge-003.md) 和 [004](bridge-004.md) 的用例复核。保留两个事件订阅的 `OperationSignal.Pulse()`。两个 750 ms 原生等待在 TestMode 下同步完成；Vantom 的真实防御与两个敌方回合的 HP、能量和轮次均通过。自动回合选择与结束回合原生故障另有 [001](bridge-001.md)、[002](bridge-002.md) 的证据。[原生等待检查](../vendor/sts2-cli/tests/Operations.Checks/NativePresentationWaitChecks.cs)

同一构建的 `reward_treasure_extra` 核对普通金币、额外金币和遗物揭示顺序。CLI 领取与弃领用例核对遗物数量。`reward_treasure_fault` 在原生授予完成后令回调失败，确认桥接返回原错，遗物只获得一次，金币未变，房间仍为宝箱。重提领取、弃领、开箱或离场均返回同一故障。[原生宝箱检查](../vendor/sts2-cli/tests/Operations.Checks/NativeRewardChecks.cs) · [CLI 宝箱检查](../vendor/sts2-cli/tests/test_treasure.py)

地图发布使用相同的原生可达列表生成展示与动作域。定向原生 A10 的起点、普通岔路、Winged Boots 使非邻接 `(4,2)` 可选并实际提交，首 Boss 后再以公开坐标进入第二 Boss。[地图及历史检查](../vendor/sts2-cli/tests/Observation.Checks/NativePublicObservationChecks.cs)

## 上游开放 PR 对照

- #89 的卡牌、能力和怪物查询混合静态定义与反射字段，并直接发布抽牌堆实例顺序，以 `CanPlaySimple` 替代原生出牌校验。本分支继续使用已审计的静态目录、遮蔽策略及原生动作域。测试夹具需要的遗物授予沿用现有显式调试入口。 [固定提交](https://github.com/wuhao21/sts2-cli/commit/101640aca628319bae9c30b3d2f3bd2e637ac7ba)
- #104 的启动路径已在本分支具备。HTTP bridge 以自身位置确定工作目录，项目相对该目录，程序集从构建位置定位已复制的库，显式 `STS2_GAME_DIR` 继续作为依赖解析的后备目录。保留现有本地 ARM64 SDK 优先级，缺失时走 PATH。用异目录启动命令的六种替身组合和无 Steam 路径的实际引擎入口核对。 [固定提交](https://github.com/wuhao21/sts2-cli/commit/514a6d0b08a2fbc98931763fca883dd6c8ee8713)
- #105 的出牌结果由原生动作完成、取消和异常判定。选牌拒绝短选、超限、非法或重复索引，取消取决于原生许可。批处理按实际 v4 的连续候选索引提交原生下限。实跑 Feral 把 Claw 返还同一手牌位、双选事件拒绝非法输入后接受合法提交。结束回合的子选择有原生等候回归。 [固定提交](https://github.com/wuhao21/sts2-cli/commit/c30f3fb8bcde70faada1d92ebb8f1012755bf0f4) · [原生回合回归](../vendor/sts2-cli/tests/Operations.Checks/NativeAutomaticTurnChecks.cs)
- #106 的槽位索引已由本分支保持，售罄项退出合法域。每次购买都检查原生返回值。取消删牌会回到商店。原生明确发布药水禁止获取或空间不足时，购买动作返回商店并记录对应的失败反馈。其余未确认的执行按故障处理。`reward_shop_purchase` 核对货架、金币、失败原因及后继动作。 [固定提交](https://github.com/wuhao21/sts2-cli/commit/843f231a752c585dfe9288c42e12a3b18ad2ca62) · [原生购买回归](../vendor/sts2-cli/tests/Operations.Checks/NativeRewardChecks.cs)

### Fork 定制用途审计

子仓 `bf4336d`（文件树同上游 `084d1aa`）到 `ee61633` 共 81 个变动路径。下表按路径主责唯一归类，合计 81。`RunSimulator` 的拆分、测试项目文件和说明各占路径，不能把 81 当作独立玩法改动数。第二列写历史差异的用途；验收证据有各自的版本和范围。后续工作树修复见关联工单。

| 用途 | 路径数 | 入口、消费者与核实程度 |
|---|---:|---|
| Release 构建与隔离依赖 | 5 | `Directory.Build.props`、引擎项目、`setup.sh` 与 pytest 统一 Release；`.gitignore` 屏蔽本地依赖。MSBuild 实际求值为 `Configuration=Release, RollForward=LatestPatch`。JIT 调用计数延迟有 .NET 9.0.20 定向 A/B。[重建证据](../reports/rebuild-evidence.md) |
| 安装和回归文档 | 4 | README 的启动命令、修复样例的说明、兼容报告和选牌顺序契约分别供安装、诊断和测试复核。文字与历史测试结果有来源，本身不会产生每步运行成本。 |
| 交互入口和原生存档 | 4 | `launch.py`、`python/play.py` 消费 `write_continue_save` / `load_save`，结构版本校验保护原生 `.save`；当前已验证保存／拒绝和同决策继续。fork 同时删掉旧 `.json` 动作列表和 `play.py --load` 通路，仍有外部旧存档的使用者、需要何种迁移均无法由本仓确认。 |
| HTTP 与批量客户端 | 2 | `agent/sts2_bridge.py` 提供在线控制、可选紧凑输出和请求/响应日志；历史 HTTP `replay <logfile>` 被移除。`play_full_run.py` 从 Release DLL 启动，消费奖励和原生选牌约束。两者是公开脚本，使用频率和外部 replay 消费方未知。当前真实 RL 采集走 JSON 行；HTTP `--compact` 另有展示裁剪，不能与 `policy_wire` 合称一种传输。 |
| Godot 类型签名与回归 | 8 | 四个 stub 源与两个双文件检查项目匹配游戏程序集/JIT 的成员签名，细项见下文。测试检查 ABI 和隔离的最小行为；未对全部 Godot 成员运行全量 UI 验证。 |
| 启动分派和调试入口 | 3 | `Program.cs`、`RunSimulator.cs`、`Simulation/RunSimulator.Debug.cs` 管理新局、命令和调试夹具。`enter_room`、`set_player`、`set_draw_order` 有原生检查及 CLI 客户端调用；这些命令属于测试控制面，不能进入模型合法域。 |
| 可读观察、目录与场景展示 | 12 | v4 扩展、地图投影、两种查询目录、五类展示文件、本地化查找与运行适配供终端、schema 和局内查询。`autospire_catalog` 与 `autospire_static_catalog` 分别发布分类/ID 与固定定义及来源，当前存取验收可按身份读回。其文件同时承接上游展示实现；不能从文件存在推断每个字段都公开。地图缓存收益及公开性按 005–007、012、016 分项。 |
| 真实决策、选择和任务边界 | 11 | 覆盖 `AutoSpireOperations`、有序选牌上下文、原生动作和奖励入口、队列等待及同步信号。区分已经提交的动作、后继选择、失去连续性与拒绝；Mawler、嵌套选牌及故障测试覆盖实际信号路径。私有稳定等待例程和无读者标记已清理。 |
| 奖励、宝箱、Trial、水晶球 | 4 | 对应独立的游戏规则；正常奖励及子层可取弃，宝箱可跳过，Trial 可取消或弃局，工具与水晶球格联合路由，有针对性实际执行。`_lastTreasureReceipt` 等过期状态已删除。部分揭示外观另见 006，导出合法格域不能证明视觉读出完整。 |
| 原生结局、所有权与进程复用 | 3 | 挂钩原生结局并在清理后隔离下一局，确有 `start_run.reuse_completed_run` 协议和测试。终局、失败禁止复用和同种子新进程对照已验证；生产使用频率仍须部署观测。 |
| 无界面原生适配 | 8 | `InstallHeadlessAdapters`、运行初始化和四个专项补丁把特定原生 UI/VFX/声音节点、队列、选择器和商店/遗物奖励接入无界面运行。安装点和针对的原生方法可定位；Fake Merchant、原生续行、选牌与回合有实测。其余特效分支若未逐个撤补丁对照，只能证明目的和安装，独立必要性保持待验。已通过撤补丁实测删除固定 TestMode 中重复的 `PatchCmdWait`。 |
| 自动推进、线上投影与原子 JSON 行 | 3 | 在唯一可自动推进的分支合并往返，支持协商选择展示配置，通过完整 UTF-8 行输出；回执和公开帧受 CLI 客户端/读取器消费。零/多步、预算、真实后继和写失败不产生半帧均有对应检查。当前 v2 属本轮增量，`ee61633` 原始分母是 v1。 |
| 原生观察与动作检查 | 9 | `Observation.Checks` 和 `Operations.Checks` 的驱动、场景及项目文件，用于验证行为（选择顺序、真实奖励、自动回合及公开读出）；不会在每步 rollout 中启动检查程序。 |
| 输出和投影成本检查 | 5 | `Output.Checks` 和 `Projection.Checks` 的驱动、项目与说明用于验证编码边界和复现分配/局部耗时。不能把这些测量换算为所有局面的端到端收益。 |

**原生 ABI 核对。** 在 Steam arm64 原版和 fork patched `sts2.dll` 上，按完整成员名统计 IL 指令中的操作数，两个程序集对以下方法的命中数相同。

| 新增接口 | 每个程序集内的直接调用位置 |
|---|---:|
| `GodotObject.Connect(StringName,Callable,uint)` | 639 |
| `GodotObject.CallDeferred(StringName,Variant[])` | 14 |
| `Node.GetIndex(bool)` | 36 |
| `Callable.From<T>(Func<T>)` | 14 |
| `Vector2I.One.get` | 1 |
| `Mathf.Log(float)` | 1 |
| `CanvasItem.SetSelfModulate(Color)` | 1 |
| `CanvasItem.SetVisible(bool)` | 28 |

`Mathf.Log(double)` 在这两个游戏程序集未见直接调用，原版同 build 的 `GodotSharp.dll` 明确同时声明 `Log(float)` 与 `Log(double)`。保留已公开的 double 签名。既有 `Node.CallDeferred` 等 legacy 签名还可能由先前编译的客户端请求，不能据此撤去。成员引用证明可解析的 ABI 需求，单独的指令数不代表某种玩法的执行次数。

**已清理。** 009 已说明过期宝箱回执、旧卡奖分支、只有写入的状态、重复地图计算和多余等待补丁。另以当前源码、测试和显式 Harmony 注册核实 `LocPatches.GetFormattedTextPrefix`、`LocPatches.GetRawTextInstancePrefix` 和 `SpinWaitForCombatStable` 无读端/无注册；这三项皆随上游大文件拆分带入，本轮已删除。仍在安装的 `GetRawTextPrefix`、`GetLocStringPrefix`、`GetLocStringsWithPrefixPrefix` 与它们不同。

**结论。** 81 个路径均能解释主责。无法据此判定每个 patch 在全场景都是最小必需，或证明外部没人使用原先的 replay CLI、可选调试/复用接口或 Godot 公开重载。保留公开接口与有原生调用证据的适配；独立语义及性能结论只引用相应反例和测量。

在子仓根运行 `node ../../specs/sts2-cli-fork-scope.mjs` 即可逐路径重建分类。发现未归类或跨组路径时该检查会失败。[路径分类](../specs/sts2-cli-fork-scope.mjs)

2026-11-19 工作树相对同一上游基点共有 123 个变动路径，含未提交的源码和回归检查，每个路径均有唯一职责归属。原版 DLL 的选择与运行身份、地图历史纠错、Darv 的变形结果和滚石的采集标记都有对应入口与定向证据。启动后另独立列出 23 个 Harmony 注册族及其 102 个回调，便于对照哪些改动在运行时实际生效。[运行时来源](../specs/scene-action-schema-20261117/native-audit/runtime-patches/README.md)

加入地图任务和药水窗口的构建相对相同上游基点有 111 个变动路径，包含未提交的新实现和测试。在主仓运行 `node specs/sts2-cli-fork-scope.mjs --worktree` 即可从 Git 清单重建。新增生产职责覆盖动作客户端失败处理、离线晶球外观、途中披露及确定变形预览、操作参数、战斗与地图投影、执行确认和按需计时。定向检查验证了这些职责的调用入口与对应行为。原始 81 个路径的结论仍绑定历史基点。[披露与选择](schema-011.md) · [成本测量](schema-015.md)

进一步按真实安装和加载路径核对，旧 setup 搜索了固定原版中零个匹配的 YieldAwaiter 方法；删除这段空扫描时同一 .NET 环境的补丁产物逐字节一致。旧 setup 的另一处重写会改变回合末顺序。现行安装直接使用原版，免去生成、编译及运行临时 Cecil 补丁项目；运行时选牌及展示适配独立保留。该清理主要减少安装工作，训练局吞吐另有测量。 [程序集证据](../specs/scene-action-schema-20261117/native-audit/assembly-diff/README.md) · [实际加载与回合次序](../specs/scene-action-schema-20261117/native-audit/assembly-diff/queue-wait.md)

当前 fork 的作用域按原生对白与说话者、战斗牌公开引用及动作进度追加归属。调整、定向测试和来源依据可从逐路径清单回查。该清单核对路径是否有负责的功能族，每族仍需用运行行为和来源审计解释其用途。[工作区归属](../specs/sts2-cli-fork-scope.mjs) · [原生运行时补丁](../specs/scene-action-schema-20261117/native-audit/runtime-patches/README.md)

纳入普通商店查阅后的工作树相对上游共有 134 个差异路径，每个路径恰好归入一个用途组。最新加入的商店查阅以原生货位、可见门和售出撤回为依据，复用只读的普通数值变量，保留会写入颜色前缀的能量变量副本。[归属清单](../specs/sts2-cli-fork-scope.mjs) · [商店查阅与复制成本](../specs/scene-action-schema-20261117/native-audit/scene-closure/dynamic/README.md)

现行工作树对同一上游树有 141 个差异路径，各自归入 24 个用途组之一。新增的一组负责库存数值、能力的提示与徽标、事件按钮的文字与警示，其余新增测试归入原有回归组。用途和热路径成本分别记录。[逐路径归属](../specs/sts2-cli-fork-scope.mjs) · [事件与库存成本](../specs/scene-action-schema-20261117/native-audit/inspection/publication-cost/README.md)

本轮加入事件按钮查阅、完成页和两端修订校验后，工作树相对同一上游基点共有 145 个差异路径，仍各自归入 24 个用途组之一。可选计时在协议线程区分实际等待、战斗及地图展示和剩余命令处理。自动推进复用已发布命令，事件提示仍调用原生格式器。[逐路径归属](../specs/sts2-cli-fork-scope.mjs) · [等待实测](schema-015.md#协议线程的等待与基础展示) · [提示成本](../specs/scene-action-schema-20261117/native-audit/event-options/focus/README.md)

加入选牌顺序、提示及队列修复后的标准 Release `aab651d3…`，相对上游基树共有 175 条差异路径，分属 26 个用途组。独立初始化探针读到 24 个 Harmony 注册族、86 个实际目标、112 个回调；新加的 4 个回调都用于 Armaments 的选择队列。235 处源码锚点均可核对。2026-11-19 另以只读 `git ls-remote` 确认上游 main 仍是 `fec723a21741a1a33a4f54dc9b28c50df31d6e45`。[运行时实测及旧构建](../specs/scene-action-schema-20261117/native-audit/runtime-patches/README.md)

标准 Release `a69395ef…` 的 180 条差异路径均归入原有 26 个用途组。新增生命条与等待出牌信息、修复恢复帧的意图归属，均可追到对应的原版发布条件。零局初始化仍有 235 个源码锚点、24 个 Harmony 注册族、86 个目标、112 个回调，双向差为零。[原生注册](../specs/scene-action-schema-20261117/native-audit/runtime-patches/README.md) · [差异路径清单](../specs/sts2-cli-fork-scope.mjs)

Stone 的死亡分支修复新增一份原生检查。标准 Release `3a649c25…` 共 181 条差异路径、26 个用途组，零局复核的运行时注册与上述清单一致。[原生检查](../vendor/sts2-cli/tests/Operations.Checks/NativeStonePushChecks.cs)

标准 Release `c8ea74968e14f83c81ac0851247deaea5e820292d5d8a581a950bde74dbd4cf2` 的 187 条差异路径归入 26 个用途组。终局取徽章在现有 OnEnded 目标增加一个 postfix。零局实测 24 族、86 目标、113 回调，237 个源码锚点与运行清单完全相符。奖励已见时机、球的当前提示和死亡后保留的身体均能追到原生入口。[运行时挂点](../specs/scene-action-schema-20261117/native-audit/runtime-patches/README.md) · [两层结果](../specs/scene-action-schema-20261117/coverage.md#当前两层能各自确认什么)

标准 Release `9e4829c0…` 的 201 条差异路径分属既有的 26 个用途组。新增商店删牌适配落实原版无界面时缺失的成功通知，普通货架与 Parasol 自动删牌的测试覆盖原生结果。零局初始化的 251 个源码锚点、26 个 Harmony 注册族、89 个目标和 116 个回调已双向核对。[逐路径用途](../specs/sts2-cli-fork-scope.mjs) · [运行时注册](../specs/scene-action-schema-20261117/native-audit/runtime-patches/README.md)

标准 Release `7a5f22a1…` 的 203 条差异路径各归入既有 26 个用途组之一。新增两条是魔盒回执的原生适配与定向检查。它们分别保留玩家可查的真实变形结果，核对选择归属、实例差异及发现时点。零局初始化实测 27 个 Harmony 注册族、90 个目标和 117 个回调，256 个源码锚点与清单双向相符。[逐路径用途](../specs/sts2-cli-fork-scope.mjs) · [固定原版和运行时挂点](../specs/scene-action-schema-20261117/native-audit/runtime-patches/README.md)
