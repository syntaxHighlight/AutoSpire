# 原版预排牌会改变相同出牌意图的结算

本文中的 `src/schema/` 和 `tests/schema/` 指向历史实现与用例，可从退役前的提交定位。 [历史证据与提交](../../../../../reports/rebuild-evidence.md#node-诊断与历史用例)

固定 Steam build 24724944，原版 DLL SHA-256 `9cb4f1ad8c9f284aa8fec3122ffd6d780bbf543d875c817abdd12ff63fbf12b4`。在普通单人战斗中，预排下一张牌和等当前牌结算后再提交同一张牌，可以得到不同的稳定格挡、能量和手牌。下面的见证用原有起始牌，前一张牌的选牌结算会取消仍在等待的后一张。

## 单人见证

正常已解锁静默猎手，以 A0 进入战斗。结束或禁用原版教学弹窗，使用 Normal 动画速度。在本方可操作的回合，有至少两点能量，手上有原始 Survivor、Defend Silent 和另一张可弃牌，例如 Strike Silent。敌人存活，当前无改变格挡、牌费或手牌选择的其他效果。无需改牌、调试注入或定点目标。

| 输入 | 弃牌以后的稳定结果 |
| --- | --- |
| 提交 Survivor，在它加格挡的动画等待中预排 Defend Silent。出现弃牌选择后弃 Strike Silent，等待结算。 | Survivor 加 8 格挡并花 1 能量。Defend 的未执行请求被取消，牌还在实际手牌。 |
| 提交 Survivor，进行同一弃牌，等回到可出牌状态，再提交同一张 Defend Silent。 | Survivor 和 Defend 共加 13 格挡、花 2 能量。Defend 进入弃牌堆。 |

两条路径从零格挡、三个能量开始时，后继分别为 `Block=8, Energy=2` 与 `Block=13, Energy=1`。原始牌面和钩子检查可直接给出这个分歧。预排路径的稳定后继也可由串行策略在同一弃牌后不出 Defend 得到。这个见证反驳同一出牌意图在两种输入时点总会原样结算，未证明预排可抵达串行完全不可达的局面。

一个无需修改数据的可复核开局条件是 A0 常规单人静默猎手，首幕 Overgrowth，种子 `343150000014`，正常选择 Neow 的 Winged Boots，再走第一条相邻怪物节点。按固定原版 `EventModel` 的 NEOW 流、`Neow.GenerateInitialOptions` 池顺序及分支，用原版 `Rng` 与 `ListExtensions.UnstableShuffle` 定点重算，四种 Kaleidoscope/Scroll Boxes 可用性组合均出现 Winged Boots，负面候选为 Precarious Shears。Boots 不动牌组、能量、格挡或首手抽牌。按 `Silent.StartingDeck → Player.PopulateCombatState → CardPile.RandomizeOrderInternal` 的牌顺序，独立调用原版 `RunRngSet.Shuffle` 和同一个 shuffle，Ring of the Snake 的首抽七张为 Neutralize、Strike、Strike、Survivor、Defend、Strike、Strike。指定 seed 只是可重算见证，普通 release 在 Embark 自选 seed。原版 GUI 的实际输入捕获仍未执行。 [原版开局](../../run-generation/profile-start/README.md) · [队列 IL 成员](../queue-members.tsv)

## 为什么确实能排入，再取消

1. `NPlayerHand.CanPlayCards/AreCardActionsAllowed` 根据交互模式、本方行动权限和窥视状态守门。拖拽完成后原生 `NCardPlay.Cleanup` 释放拖拽对象，无需等上一动作或队列空闲。Survivor 进入实际 `OnPlay` 后先调用 `CreatureCmd.GainBlock`，加格挡后以 `Cmd.CustomScaledWait(0.1f, 0.25f)` 等待，再进入弃牌。普通速度对应 0.25 秒，Fast 对应 0.1 秒，Instant 可无此输入窗口。
2. `NCardPlay.TryPlayCard → CardModel.TryManualPlay` 在录入时用 `CanPlayTargeting` 检查当前费用、角色状态、`ShouldPlay` 和目标等。此时已付 Survivor 的 1，仍可付 Defend 的 1。`EnqueueManualPlay` 绑定实际战斗牌引用与目标，单人 `RequestEnqueue` 入本玩家队列。队列 UI 移的是 `NCard` 和手牌 holder，真正的 Defend 仍留在原生 Hand，尚未支付费用。
3. `Survivor.OnPlay → CardSelectCmd.FromHandForDiscard → FromHand` 为实际原版选择传 `CancelPlayCardActions`。同一玩家使用 `GameActionPlayerChoiceContext` 暂停队首，`ActionQueueSet.PauseActionForPlayerChoice` 取消并移除该玩家所有相应的 `WaitingForExecution` 牌动作。单人本地尚无提前收到的网络恢复编号。Defend 在冻结时尚未执行，取消只复位 UI，没有改变它的牌区或资源。此标志先于实际候选数量判断，所以候选足够时进行手选也不影响取消已发生的事实。
4. 队首暂停时，`GetReadyAction` 不取同一玩家后面的动作。选 Strike 后恢复 Survivor 结算，进入同一回合稳定决策。在不带取消标志的选择中，后续动作可以保留到恢复之后。若实际执行某个保留下来的 `PlayCardAction`，按引用重新解析战斗牌和目标，重验在手、`CanPlay` 与 `IsValidTarget`，成功后才付资源、执行效果。手中对象已经移除会直接退出。能量、目标或其他许可在等待期间改变也可导致重验失败。

复现取消时需要保留选择同步入口。`FromHand` 只在全局 `CardSelectCmd.Selector` 为空时声明原版暂停与取消。直接设置这个全局测试 selector 会绕过该路径。原版 GUI 使用同步入口，测试若注入输入应保留它，例如使用进入同步分支之后调用的本地 `LocalSelector`。

## 实际读取队列的规则

从同一 DLL 遍历方法体操作数，按声明类型等于 `ActionQueueSet`、`ActionQueueSynchronizer`、`ActionExecutor`、`NCardPlayQueue` 或 `PlayCardAction` 提取 514 条直接引用。其调用者中没有 `Cards`、`Powers`、`Potions`、`Relics`、`Monsters` 或 `Modifiers` 模型的直接引用。`ActionQueueSet.ActionEnqueued` 有三个直接订阅者，分别是 replay writer、多人意图控件和战斗出牌队列控件。目标记录 `NCombatRoom.LastTargetedCreature` 的读取集中在手柄指向和快捷选择。队列事件和 action ID 仍用于同步、恢复及记录；判定牌已经生效的原生 `History.CardPlayStarted` 位于成功付款后的 `OnPlayWrapper`。

录入前可虚调用的 `CardModel.OnEnqueuePlayVfx` 在该 DLL 中有基类和四个覆盖，分别为 Fan of Knives、Hellraiser、Inflame、Pyre。逐项核对覆盖只创建显示节点并执行 PowerUp 动画，真正挂相应 Power 仍在 `OnPlay`。在这组直接入口中未发现通过录入就改战斗 Power、付费或移牌的覆盖。

实际玩法读取者包括手牌子选择的暂停/取消以及 `CombatManager` 的回合末队列屏障。后者同时说明 Void Form 不是排入一张即可多打一张的反例：其内生 EndTurn 把同一同步队列切入 EndTurnPhaseOne，先取消所有待执行的普通战斗牌，再执行原版队列等待。已开始执行的父牌以及自动 Hook 有自己的顺序，等待本身不承诺让未执行的手动牌保留。 [原版回合末等待](../../assembly-diff/queue-wait.md)

这个直接引用检查没有穷尽反射、数据流跨类型别名、所有异步 Hook 的间接读写和所有 GUI 动画变体。现有证据足以区分两个相同意图的轨迹，也支持把纯稳定串行策略与可预排输入的策略作为不同配置。具体的队列动作契约、取消是否成为训练回执和队列独占稳定后继均未由此决定。

## 稳定串行决策中的 `visible_queue`

`visible_queue` 是普通战斗界面中仍在等待执行的公开牌面，按原版队列排列。当前执行的牌画面、仍在手中的牌、取消或离开时的动画残影各有自己的生命周期。原版 `combat_ui.tscn` 的 `PlayQueue` 默认可见，与 `PlayContainer` 是同级控件。激活中的战斗房在 `NCombatRoom.OnCombatSetUp → NCombatUi.Activate` 把战斗 UI 设为可见。此证据对应无 Peek、无覆盖的普通操作窗口。原版 `CombatManager.StartCombatInternal` 也可以插入教程，因此这里的结论限于普通操作窗口。 [观察契约](../../../reference.md)

| 原版入口或字段 | 固定 DLL 证据 |
| --- | --- |
| `NCardPlayQueue._Ready@0016`、`OnActionEnqueued@0054`、`OnLocalCardPlayed@00a0` | `_Ready` 订阅 `ActionQueueSet.ActionEnqueued`。本地入口只有该回调，在已收到原生 `PlayCardAction` 且牌仍实际位于 `Hand` 时，把 `NCard` 从手牌显示移至队列并追加 `_playQueue`。`NPlayerHand.StartCardPlay` 的 `_holdersAwaitingQueue` 只放拖拽中的手牌 holder。普通单人 `ActionQueueSynchronizer.RequestEnqueue` 同步提交给原生队列，发请求再等服务器是客户端分支。 |
| `NCardPlayQueue.UpdateCardBeforeExecution`、`NMultiplayerPlayerIntentHandler.BeforeActionReadyToResumeAfterPlayerChoice@00a3` | 前者按动作查找并刷新已有队列项，找不到时直接返回。`ReAddCardAfterPlayerChoice` 的唯一外部调用来自后者，`NMultiplayerPlayerIntentHandler.Create` 在普通单人和假多人返回 `null`。因此没有由手牌拖拽、执行更新或选择恢复另行添加普通单人队列项的入口。 |
| `CardPileCmd.MoveCardNodeToNewPileBeforeTween@004b`、`PlayCardAction.CancelAction@0044` | 实际执行的牌从 `_playQueue` 同步移除，移入 `PlayContainer` 或其他对应牌区，再播放移动动画。取消也先同步 `RemoveAt`。仍在手中的本地牌返还 holder。取消后仍附在原节点上的牌可继续播放固定 0.5 秒淡出，最后 `QueueFreeSafely`。队列语义在移除时已经改变，不能用节点子项、可见残影或 tween 未结束来计算等待牌张数。 |
| `NCombatUi.OnPeekButtonToggled@005a` 与 `@015d` | 开启 Peek 明确隐藏 `PlayQueue`，关闭时恢复。已开始执行的 `PlayContainer` 牌仍可移到 `CurrentCardMarker` 显示。选牌覆盖层及 Peek 中能查看实际牌堆或生物不证明此队列也可见。`NCreature.OnFocus` 在目标选择中改走瞄准，`ShowHoverTips` 还受 `Hand.InCardPlay` 与 `NHoverTipSet` 的遮挡条件影响。 |

Hologram 的原版单人分支会保留后排动作。`Hologram/<OnPlay>d__7::MoveNext@00c2` 先加格挡，再从弃牌堆选一张。至少两张候选时有真实选择。`CardSelectCmd/<FromCombatPile>d__20::MoveNext@00a2` 用 `PlayerChoiceOptions.None` 挂起队首，`@0393` 打开 `NCombatPileCardSelectScreen`。普通速度下，玩家可以在加格挡的动画等待中提交 Defend。开启选择时的 `NPlayerHand.CancelAllCardPlay` 只收回当前拖拽及尚未离开手牌控件的 holder。已经收到入队回调的 Defend 可留在 Hologram 之后，直到选择恢复并重新校验。此处依据固定原版分支与已有输入时间见证推导，未采集 Hologram 的 GUI 像素或实际输入轨迹。 [选择器 IL 成员](../../selectors/members.tsv)

CLI 一次处理一条请求。一次 `play_card` 至多提交一个实际 `PlayCardAction`，等待原生完成或真正的待答选择。策略在 `card_select` 可应答当前选择，没有原版实时预排的 `play_card` 入口。`WaitForActionExecutor` 可因选牌或奖励挂起而提前返回。`ActionQueueSet` 也会容纳尚未退出的父动作、用药或自动 Hook，因此未成功排空既不能证明可见队列中有牌，也不能拿 `PlayerCombatState.Play` 替代。`GetReadyAction` 还会跳过等待选择的队列并清理已取消的队首，不能作为无副作用的公开读取。 [串行出牌](../../../../../vendor/sts2-cli/src/Sts2Headless/Simulation/RunSimulator.CombatActions.cs) · [等待边界](../../../../../vendor/sts2-cli/src/Sts2Headless/Runtime/RunSimulator.Waiting.cs)

`ActionQueueSet.get_IsEmpty@0013` 只测试现有完成任务的 `IsCompleted`。`PopAction@01ac` 在当前动作失败时会把任务置为 faulted，队首之后仍可有动作。成功排空用 `BecameEmpty().IsCompletedSuccessfully`，该成员只返回现有任务或 `Task.CompletedTask`，读取为 O(1)，无枚举、无新任务。真正遍历玩家队列的工作已经由原生排队生命周期中的 `CheckIfQueuesEmpty` 完成。普通 headless 在启动时开启 `TestMode`，原版 `NCombatRoom.Create` 此时返回 `null`。桥接应以成功排空与当前稳定发布条件作证，不依赖 GUI 对象存在。 [初始化](../../../../../vendor/sts2-cli/src/Sts2Headless/Runtime/RunSimulator.Initialization.cs)

桥接在普通、未恢复、无 modifier 的单人稳定 `combat_play` 检查本方 Play 阶段和 `OperationCompleted()`，并要求 native executor 的 `FinishedExecutingActions()` 与 queue set 的 `BecameEmpty()` 都成功完成。普通和紧凑 wire 都只在权威块写 `autospire.visible_queue: []`，B 据此还原 `known([])`。原有缺字段帧、无法证明排空的帧以及所有挂起 `card_select` 保留 `not_provided`。B 拒绝非空列表、战斗选择中的列表以及顶层或兼容状态中的镜像。当前串行接口无非空发布依据，源证据未覆盖所有选牌遮挡组合和 GUI 残影像素。 [发布边界](../../../../../vendor/sts2-cli/src/Sts2Headless/AutoSpireObservation.cs) · 读回检查（`tests/schema/visible-queue.mjs`）

首次进入战斗时，`NCombatRulesFtue` 的翻页和关闭只更新教学记录与画面，关闭后仍是同一可操作回合。`NCanPlayCardsFtue` 在尝试结束仍可出牌的回合时提供可免费关闭的说明。`NCannotPlayCardFtue` 在仅因能量不足而出牌失败时打开；关闭说明与点击高亮的结束回合是两个独立入口，后者才提交 `EndPlayerTurnAction`。因此普通单人局在这些教学后的策略决策点仍可查看同一等待队列。即时教学弹窗的内容及遮挡另外归档。[开局教学的范围](../../run-generation/profile-start/README.md)
