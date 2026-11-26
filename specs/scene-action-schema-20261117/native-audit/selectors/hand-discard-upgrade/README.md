# 手牌丢弃与升级的专用选择

固定 Steam build `24724944` 的原版 DLL SHA-256 为 `9cb4f1ad8c9f284aa8fec3122ffd6d780bbf543d875c817abdd12ff63fbf12b4`，MVID 为 `57785517-0b16-42b9-8b36-bad6fb28384b`。`FromHandForDiscard` 有十个直接外部调用，`FromHandForUpgrade` 有一个。其中九处属于普通本地单人局，MockSkillCard 与 MockDiscardAndAddShivsPotion 属于测试范围。丢弃服务仅有一处向通用 `FromHand` 的内部转发，`System.Void Commands.CardSelectCmd/<FromHandForDiscard>d__29::MoveNext()@0052`。该行留在通用索引的 `explained-forwarding`，不重复进入外部分母。 [逐点表](sites.tsv) · [原版索引](../members.tsv) · [真实牌来源](../../run-generation/card-sources/models.tsv)

## 丢弃的真实筛选和提示

十处均在实际结算时使用目标玩家手中的对象，调用者不额外过滤。打出的牌已进入实际出牌流程。五张牌的后继分别是 Acrobatics 先抽 3／4 再弃一张，Dagger Throw 先攻击和请求抽一张再弃一张，Survivor 先获格挡再弃一张，Prepared 先按 1／2 抽牌再弃同样的请求数，以及 Hidden Daggers 先请求弃两张再生成基础两张 Shiv，升级版会升级这批生成牌。空结果不会还原前置效果，也不阻止仍然可执行的 Shiv 后继。Tools of the Trade 每次投入时叠一层，`ModifyHandDraw` 先增加本人开回合的抽牌请求数，其本人 `AfterPlayerTurnStart` 再请求弃当前层数。Gambling Chip 在持有者 `TurnNumber<=1` 的回合抽完牌后等待，Gambler’s Brew 则由实际战斗药水使用动作启动。

从 `FromHandForDiscard` 进入 `FromHand` 后，战斗结束或正在结束时强制空。空手也直接完成。定数请求且无需手动时，较少或仅达到请求数的候选自动返回实际手牌次序。其余进入普通 `NPlayerHand.SimpleSelect`。固定数目达到要求后可以 Confirm，用户可以先撤回个别选中再选。此次十个调用都无终止整个选择的普通 Close。Gambling Chip 与 Gambler’s Brew 的原生 `min=0,max=999999999` 让非空手牌窗口手动确认任意合法子集。确认空集会保留手牌，不抽牌。Gambler’s Brew 的 `OnUseWrapper` 在进入选择前已从持有人药槽移除实际药水，因此空确认不退瓶。没有候选的强制空与非空窗口的合法零张使用同一返回形状，只有后者属于决策。

`FromHandForDiscard` 先在 prefs 写 `ShouldGlowGold`，再转发。`NHandCardHolder.ShouldGlowGold` 优先调用此选择窗口的实际谓词。要达到金色提示条件，牌须满足 `IsSlyThisTurn`，且 `CanPlay(out reason, ...)` 成功或原因包含 `EnergyCostTooHigh` 或 `StarCostTooHigh`。资源位可与其他失败原因同时出现。实际渲染还要求可见的手牌 holder、有已初始化的牌节点、活战斗，并优先使用红色高亮。原版的红色由牌或附魔的 `ShouldGlowRed` 与持有者处于 Play 阶段决定。`CardCmd.DiscardAndDraw` 依据实际 Sly 状态收集待自动出牌项，之后还须通过 `AutoPlay` 路径。只知道 `sly_this_turn`，无法恢复金色提示条件。

普通弃牌标题来自 `card_selection.TO_DISCARD` 及当次 prefs 的人数。两种主动选零的调用使用各自的 `SelectionScreenPrompt`。实际弃牌请求沿 `FromHand` 的标题发布路径使用本次 prefs，普通英文与紧凑中文的定向实帧已核对。金色高亮及其来源见独立审计。 [手牌标题](../combat-hand/README.md#标题出现与再次查看) · [手牌选择高亮](highlights.md)

## 顺序与恢复

手牌原屏 `SelectCardInSimpleMode` 用 `List<CardModel>.Add`，`DeselectCard` 移走该实例，Confirm 克隆当前序列。提交次序和候选的原手牌顺序独立。Hidden Daggers、Prepared+、叠层 Tools of the Trade、Gambling Chip、Gambler’s Brew 可人工多选。其余四处普通调用最多一张，没有排列差。

`CardCmd.Discard` 调用 `DiscardAndDraw(..., 0)`。后者先按选择顺序逐张加入弃牌堆，记录实际 `CardDiscarded` 并逐张等待 `AfterCardDiscarded`，包括 Tingsha 和 Tough Bandages 这类状态修改。然后只在弃牌非空且请求抽牌时抽牌，再以原丢弃顺序调用 `AutoPlay(..., SlyDiscard)`。由 Sly 牌触发的后继必须继续真实队列、抽牌与 Hook。Gambling Chip 与 Gambler’s Brew 请求抽牌数等于实际提交张数。

可构造的普通例是 Hidden Daggers 在至少三张候选中选两张可区分的普通非 Sly 牌，且本次没有其他改弃牌堆的效果。当手中有 Strike、Defend 原实例时，能按任一顺序选这两张。`CardPileCmd.Add` 默认 Bottom，结果让这两张以相反顺序出现在真实弃牌堆尾部。原版 `NCardPileScreen.OnPileContentsChanged` 仅重排 Draw，对 Discard 按真实列表交 `NCardGrid` 的 Ascending 分支。因此返回可操作状态后，玩家可查见两种结果，顺序的证据不依赖某次固定 RNG。当前 A 为实际多选保留按索引提交的顺序，单选仍用原来的基数。

Gambling Chip 和 Tools of the Trade 都从实际持有者的 `AfterPlayerTurnStart` 恢复进原回合启动。该 Hook 位于首次或正常抽牌之后，`RunAutoPrePlayPhase` 等它完成。药水则恢复自己的 `UsePotionAction`。其他牌恢复原出牌动作。既有 Survivor 证据说明普通手牌入口须在候选计数前执行 `CancelPlayCardActions`，短路也须保留。当前 `PatchOwnedChoiceContext` 恢复自有 selector 下的 `FromHand` 门控，包含所有实际丢弃转发。 [原版队列与已有 Survivor 证据](../../rule-ledger/queue-timing/README.md) · [自有手牌选择上下文](../../../../../vendor/sts2-cli/src/Sts2Headless/AutoSpireChoiceContext.cs)

## Armaments 的升级和队列差异

Armaments 先获基础 5 格挡。基础版才进 `FromHandForUpgrade`，它只收实际手牌中 `IsUpgradable` 的战斗实例。结束战斗或零候选返回 null，唯一候选自动确认，两个以上才进入 `NPlayerHand.UpgradeSelect`。实际待选帧按原版 `gameplay_ui.CHOOSE_CARD_UPGRADE_HEADER` 发布标题。选择牌后能查看原牌和实际上下文中的升级预览，`NUpgradePreview` 用该实际牌的战斗 scope 克隆并升级，标记 `CardUpgradePreviewType.Combat`。换选或用预览的原牌退回属于同一窗口。过滤器在可见选择期间重验，候选耗尽时可强制结束。最终确认只升级一张实际战斗牌，不产生永久牌组的 `UpgradedCards`。Armaments+ 只走原手牌可升级实例的逐张升级，不开这一选择，也不触发这一选择的队列取消。`after_upgrade` 仍表示候选的升级牌面，本次实际窗口的用途由当步标题另行表达。

原版专用升级方法在候选数检查前执行 `SignalPlayerChoiceBegun(...CancelPlayCardActions)`，前提是原生全局 Selector 为空。原版 Armaments 在建选择前等待 `CreatureCmd.GainBlock`，同 Survivor 有正常速度的后排窗口。自有 selector 现在也在 `FromHandForUpgrade` 保留原版选择开始、队列取消和后续恢复的时序。即使只有一张候选自动升级，也先取消本次仍等待执行的出牌。

定向原生对照在 Armaments 开始执行时将合法 Defend 排入实际队列。修复前的 `4d63a338…` 在单候选情况下未暂停，排队出牌继续执行。修复后的 `560c4959…` 在零、一、两张候选时均只暂停一次并取消排队出牌。前两种自动恢复，两张候选等待实际提交后才恢复。故障注入保留此前已获 5 格挡，原选择未恢复，后续 CLI 动作也不能继续修改该局。普通挂起链和有序手牌多选专项同时通过。 [原生选择门控](../../../../../vendor/sts2-cli/src/Sts2Headless/AutoSpireChoiceContext.cs#L49) · [Armaments 队列专项](../../../../../vendor/sts2-cli/tests/Operations.Checks/NativeArmamentsChoiceQueueChecks.cs)

## 复算

在本目录比较原版索引中两种专用方法全部外部键。可用现有 NativeIndex 查询两种专用方法及 `CardSelectCmd.FromHand`，核对唯一专用内部转发，再用上级提取器的 IL 偏移交叉确认。逐点表含九条原版局内语义 `explained` 与两条 `out_of_scope`。队列见证使用受控的原生排队，实际 GUI 的手势时点、Peek 和过渡动画期间的交互仍未经实况验证。 [原版索引工具](../../model-index/NativeIndex.csproj) · [精确位置复算](../README.md#复算)

```sh
diff -u \
  <(awk -F '\t' '$1 == "site" && $3 ~ /"rule":"hand-(discard|upgrade)"/ { print $2 }' ../members.tsv | sort) \
  <(tail -n +2 sites.tsv | cut -f1 | sort)
```
