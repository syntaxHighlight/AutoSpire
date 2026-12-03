# 伤害修正调用与生命条警示

本文中的 `src/schema/` 和 `tests/schema/` 指向历史实现与用例，可从退役前的提交定位。 [历史证据与提交](../../../../../reports/rebuild-evidence.md#node-诊断与历史用例)

固定 Steam build `24724944`，原版程序集 MVID `57785517-0b16-42b9-8b36-bad6fb28384b`，SHA-256 `9cb4f1ad8c9f284aa8fec3122ffd6d780bbf543d875c817abdd12ff63fbf12b4`。范围为无运行 modifiers、调试注入和外部订阅的常规单人局。原版 IL、调用者、界面消费者及本地桥接源码相互核对。 [完整签名及偏移](sites.tsv)

## 同一原生 Hook 的七个调用点

`Hook.ModifyDamage` 折叠当前伤害加值、乘数和上限。它可能先读实际牌的附魔，按预览模式计算多个目标，也会返回修饰者名单。调用点如何使用返回值决定其意义。

| 编号 | 直接调用 | 消费者与公开边界 |
| --- | --- | --- |
| D01 | `CreatureCmd.Damage` 的状态机 | 实际命令使用本次目标、来源及属性。返回值进入原生损伤管线，之后还有格挡、受伤和死亡等计算及回调。最终执行与后继由原生负责，伤害修正中间值不能当作最终扣血。 |
| D02 | `Thrash.OnPlay` 的状态机 | 先实际攻击两次，再原生随机选一张手中攻击牌，从该牌取基础或计算伤害。此处按 `Move`、空目标及所选牌来源修正，结果累计进 Thrash 的本次战斗牌面，随后消耗所选牌。此前的抽样候选和用于累计的中间值不从该调用直接形成观察。已公开的变化从实际牌面及适用的原生效果读出。 |
| D03 | `PoisonPower.CalculateTotalDamageNextTurn` | 计算当前场景的彩色生命条与数字标签提示，两个直接消费者都是 `NHealthBar`。原版实际中毒伤害沿 `Trigger → CreatureCmd.Damage` 逐次执行，计算值不会进入该路径。 |
| D04 | `AttackIntent.GetSingleDamage` | 使用当前意图的伤害委托、实际攻击者与相应目标，供每击标签、悬停和图标档位。数值属于当前意图。 [意图读出](../../intent-readout/README.md) |
| D05 | `DamageVar.UpdateCardPreview` | 以牌的基础变量、拥有者生物、当前目标及是否允许全局修饰构造牌面试算。本函数会设置所持变量的 `PreviewValue`，适用时也会设置 `EnchantedValue`。 |
| D06 | `CalculatedDamageVar.UpdateCardPreview` | 先按模型的 `Calculate(target)` 取量。全局修饰分支将拥有者或 Osty 用作来源，试算结果进入同一张牌的显示变量。 |
| D07 | `OstyDamageVar.UpdateCardPreview` | 取基础变量，以当前拥有者的 Osty 为来源，可回退到拥有者生物的战斗状态。结果同样写进牌面预览变量。 |

D05–D07 的公开对象是实际显示的牌面和当步允许的目标预览。调用名或变量存在不能证明该变量被当前文字使用。试算时应使用已证可读的牌和变量副本，避免直接刷新持有牌。位于同一 Hook 下的展示、实际损伤和牌状态变更保留各自的证据边界。 [牌面与原生预览归属](../../card-previews/direct/README.md) · [原生 Hook 派发表](../../rule-ledger/activation/sites.tsv)

## 原版生命条的适用条件

- `NCreature._Ready` 读取怪物的 `IsHealthBarVisible`，`ToggleIsInteractable` 据此控制状态显示，并受调试隐藏开关约束。只有当步允许玩家读取的、实际可见的生命条可作为证据。原版 `RefreshText` 在当前生命不大于零时给出死亡文字。其余情况先检查 `HpDisplay.ShowsNumbers()`，无数字时不走警示文字分支。`InfiniteWithNumbers` 保留数字并使用无限血的固定样式。`RefreshForeground` 对已死或无限生命也隐藏中毒和毁灭覆盖层。其他叠层的显示门单独核实。站点 H01–H09 定位这些决定所用的原生调用。
- 定义 `p` 为原版中毒计算值，缺 Poison 时为零。定义 `d` 为当前 `GetPowerAmount<DoomPower>()`。对活着、可见、有数字的有限生命条，`RefreshText` 在确有 Poison、`p > 0` 且 `p >= 当前生命` 时用 `76FF40` 的文字色。否则，确有 Doom、`d > 0` 且 `d >= 当前生命 - p` 时用 `FB8DFF`。两项同时满足时只显示前者。`RefreshForeground` 同样抑制已被致死中毒遮住的毁灭层。仍有非致死的独立彩色条段，条段宽度依原版尺寸和裁切规则，本专项只证明警示类别。
- 在已证窗口向模型提供 `lethal_cues` 的三个值 `[]`、`['poison']`、`['doom']`。未知或旧帧缺少证据时保留缺席。对无数字、无限、隐藏或已死亡等已有证据的场景依据各自状态处理。不得从警示补写生命、原始中毒计算值、修饰者或未来是否实际死亡。隐藏数值不能通过单独重算警示旁路进入观察。 [观察合同](../../../reference.md#5-场景与条目) · 观察读取（`src/schema/cli-observation.mjs#L540`）

## 玩家免费可查的 Peek 窗口

- `Discovery.OnPlay` 把实际抽出的牌交给 `FromChooseACardScreen`，在真正的本机界面分支打开 `NChooseACardSelectionScreen`。该屏幕使用共享背板，向 `NPeekButton` 注册横幅、候选牌、跳过按钮和查阅提示，只有活动战斗才启用 Peek。Peek 打开时隐藏这些控件，启用该屏的牌堆控件并禁用 Skip。`NPeekButton.SetPeeking` 调 `NOverlayStack.HideBackstop`，共享背板放行鼠标并淡到透明。关闭时恢复此前隐藏的控件及背板，选择任务始终挂起，回到原网格后仍可提交原有动作。这次查阅无需作出一次策略动作。P01–P06 定位原版路径。
- `FromCombatPile` 的专用网格沿用 `NCardGridSelectionScreen` 的共享背板和 Peek 目标注册。除网格、底栏以及本屏所列控件以外，当前生物状态显示仍在原有战斗场景。`FromHand`、经它转发的 `FromHandForDiscard` 和 `FromHandForUpgrade` 通过 `NPlayerHand.SelectCards` 打开手牌模式。其 Peek 隐藏手牌选择背板、升级预览、确认按钮、标题和已选牌容器，启用战斗控制器导航，保留生物状态显示。`NCombatRoom` 在叠层成为活跃屏幕时只禁用战斗输入控制，该路径不关闭 `NCreature` 的状态显示。P07–P14、P18 定位网格、手牌与控制路径。 [手牌选择](../../selectors/combat-hand/README.md) · [战斗牌堆选择](../../selectors/combat-pile/README.md)
- P15–P17 显示 Choices Paradox 可走活战斗里的 `FromSimpleGrid`，并与奖励网格共享上述基类。固定版常规单人的奖励网格来源在非战斗窗口，Scroll Boxes 的选包来源亦在战斗外。相同控件、`combat_in_progress` 或 `combat_pile_inspection` 单独作为证据都无法证明当前健康标签可读。仍需实际待选者、原生提供者、活跃房间和是否另有遮挡的证据。可查血条也不推出同一时点的意图 hover、全部牌堆查阅、继续出牌或其他操作权限。 [奖励网格和选包来源](../../selectors/reward-bundle/README.md)

## 计算的副作用和反例

- 原版中毒计算让生物自身作为 `target`，`dealer`、来源牌与 `CardPlay` 均为空，属性为 `Unblockable | Unpowered`，模式为 `None`。上限是 `min(Amount, 1 + 对侧存活生物的 Accelerant 层数合计)`。依次将当前 `Amount-i` 交给原生 Hook，累加 decimal 后转 int。它只读取稳定场景当步数据，不执行 `Damage`、`PowerCmd.Decrement`、模型后续回调或随机选择。D03 与 E04 定位调用及普通 Silent 的 Accelerant 实际来源。
- 此参数集避开附魔和多目标预览分支。原版加值、乘数与上限各重新枚举一次名单。对固定版三个虚槽的 38 个具体覆盖和默认实现核对可达分支。大多数在非 Powered Attack、空来源牌或空 dealer 时返回恒等值。`HardToKillPower` 与 `IntangiblePower` 仍按目标施加上限，仅取 `Owner` 和层数或常量。`MockRevivePower` 在测试实例为目标时还可读取其 `IsReviving`，该读取不改变状态。就已证稳定单人范围和所列参数，计算无游戏状态写入或 RNG 消耗。缺 Poison 时无需调用计算，有 Poison 时同一稳定观察内只需计算一次。该结论不覆盖动态外部订阅、任意注入实例、不同参数或直接刷新原生牌面变量。 [覆盖全集](../../intent-readout/attack-reuse.tsv) · [监听者名单](../../rule-ledger/activation/README.md)
- `LeadershipPower` 是固定 DLL 的例外。活跃且有拥有者时，其覆盖会在检查 Powered Attack 之前解引用空 dealer。这次按全模块的类型、方法与字段 IL 操作数检索该具体类型，只找到注册构造器的 `ldtoken`，没有原版直接施加、实例化或载入该类型的站点。注册和空参数例外以 E01–E03 保留。若调试或未证入口允许此实例，该项读出应保持缺席，避免把一次观察失败变成动作故障。
- 可重算的反例是可见有限生命为 5，Poison 3，Doom 2。原版显示毁灭颜色。若此时额外有一个对侧存活的 Accelerant 1，预测由 3 变为 `3+2=5`，显示中毒颜色并压过毁灭。移除 Accelerant、令目标带 Intangible 时只预测 1。单独比较毒层数、把两种警示并列、直接沿实际 `Trigger` 执行一次，都会偏离原版显示或改变状态。

## 桥接与证据层次

桥接对已完成的稳定战斗决策和已证明能 Peek 的稳定挂起选择发布 `autospire.health_bar_cues_source = native_health_bar_v1`。后者要求活动的本机单人战斗房、原生待选任务未完成、选择已经可发布且当前同步上下文已空闲。已核对的提供者是普通手牌、丢弃转发、手牌升级、Choose a Card、战斗牌堆和非奖励 `FromSimpleGrid`。不把 `FromSimpleGridForRewards`、选包、无证据来源或恢复出的诊断结果作为 Peek 证据。原生挂起任务仍等待当前选择。 [原生窗口门控与警示](../../../../../vendor/sts2-cli/src/Sts2Headless/AutoSpireHealthBarCues.cs) · [选择器的待选证据](../../../../../vendor/sts2-cli/src/Sts2Headless/Simulation/RunSimulator.CardSelector.cs)

分行发布的 `lethal_cues` 只归属当前有限数字血条，覆盖本地玩家、实际敌人和本玩家宠物。标记仅说明当前范围允许读出，单行缺证据仍保持缺席。模型端验证来源、窗口、生命条和实例行，其中可查的空数组明确表示无警示。读取不从 Power 徽标、旧镜像或整帧来源标记推算每一行。 [桥接发布](../../../../../vendor/sts2-cli/src/Sts2Headless/AutoSpireObservation.cs) · 观察读取（`src/schema/cli-observation.mjs#L540`）

早期生产者 `1b0b99fa15ce15ac6d08c17e1ee48ca8b0ca6a2c6a30a095b4f6c6a48a3b7c05` 的两种协议在 Discovery 前各有玩家与敌人的中毒警示。挂起选择时，敌人的数字标签条件与相关能力仍在，警示字段已缺席。修复后的生产者 `756755e2c660c8f285f0a5730050d8428644972a96ba863163a704bbd793c425` 在实际 Discovery、Armaments 与 Dredge 等待选择时均保留玩家与敌人警示。Choices Paradox 的原生开回合网格保留确定的空警示。同一场战斗中受控打开永久牌组网格时，外层 `source` 仍为 `CARD.DREDGE`，牌堆标为 `blocked`，健康来源和警示均不发布。健康标签可查的证据绑定实际挂起选择的提供者。

两代夹具从定向的原生短检查取得，同一原生状态分别走普通发布与紧凑编码。早期文件 SHA-256 为 `1861253d336471988bc9f7dd4be22d281f5eafad5da27e6d94f99b47f9afa5ce`，Peek 文件为 `571665f2f48baa80353e17fa4c65890cd64dce9ea1e3602b15f11f920430e4db`。历史 JS 用例通过 `AUTOSPIRE_HEALTH_BAR_CUES_FIXTURE` 和 `AUTOSPIRE_HEALTH_BAR_PEEK_CUES_FIXTURE` 读取这两份样本，8 项通过，包含两协议共享块冷读、模型历史入口的当前观察和同帧去掉警示后的合法域。旧帧无警示仍为缺席。该短测验证原生状态和桥接输出，Peek 遮挡本身的证明来自固定 DLL。 [旧夹具](../../../../../.local/bridge-20261118/native-observation/health-bar/before-peek.json) · [Peek 夹具](../../../../../.local/bridge-20261118/native-observation/health-bar/peek.json) · [原生短检查](../../../../../vendor/sts2-cli/tests/Operations.Checks/NativeHealthBarCueChecks.cs) · 两协议与归档检查（`tests/schema/lethal-health-cues.mjs`）

## 复核与开放事项

用[原版规则提取器](../../rule-ledger/extractor/Program.cs) 对固定 DLL 枚举直接 `call/callvirt`，按完整 `Hooks.Hook::ModifyDamage` 目标签名取调用者及偏移。当前主账与 D01–D07 的双向差应为空。对 `NHealthBar`、`NCreature`、`PoisonPower` 和 `LeadershipPower` 以 ILSpy `-il -t` 核对 H/E 站点及其分支。P01–P18 由 Cecil 沿表中的实际方法及状态机枚举同一固定 DLL 的 `call/callvirt`，控制条件另外按方法体复查。E01 的注册来源用 Cecil 遍历 `GetTypes()` 的方法体，检查类型操作数及方法、字段引用的完整签名。三组修正覆盖用[激活提取器](../../rule-ledger/activation/Program.cs) 复算，按 `ModifyDamageInternal` 的实际虚槽与[覆盖表](../../rule-ledger/activation/overrides.tsv)求差。

原生短检查也覆盖单项和组合警示、中毒优先、Intangible 限制、隐藏宠物、两种无限生命及 Leadership 异常守卫。每次读帧前后核对生命、能力、能量、牌及运行与玩家 RNG。两协议动作域相同，原生 forecast 调用数有独立断言。原版 GUI 的即时遮挡、图形条段的可分辨程度、实际未来扣血和触发间等待仍属独立证据范围。
