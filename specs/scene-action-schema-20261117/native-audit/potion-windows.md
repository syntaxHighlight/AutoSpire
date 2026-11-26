# 单人局内药水窗口

固定 Steam build 24724944，原版 DLL 的 SHA-256 为 `9cb4f1ad8c9f284aa8fec3122ffd6d780bbf543d875c817abdd12ff63fbf12b4`。本次静态核对原版输入、执行与调用它们的房间或战斗任务，复用已有选择器索引。以下“仍可操作”指玩家能够在另一选择尚未提交时实际改变状态。能够先把药水请求放入队列另行注明。[原版身份与工具](README.md) · [原版选择器](selectors/README.md)

## 从药带到执行

| 条件 | 固定原版行为 |
|---|---|
| 本地输入 | `NPotionContainer.Initialize/GrowPotionHolders` 取本地玩家，为其槽创建可操作的 holder。`NPotionShortcutButton.Hotkeys` 使用 `MegaInput.topPanel`，`OnPotionShortcutPressed` 在焦点位于选牌界面时聚焦第一个药槽。实际槽的释放事件走 `NPotionHolder.OnRelease/OpenPotionPopup`。空槽、已锁住的 holder 及 GameOver 不打开弹窗。 |
| 权限 | 新开弹窗时，槽已排队或持有人死亡会同时禁用使用和丢弃。活人还须有 `Player.CanUseOrRemovePotions`。Ranwid the Elder、Stone of All Time 和 The Future of Potions 在 `BeforeEventStarted` 关闭此权限，在 `OnEventFinished` 恢复。 |
| 使用 | `NPotionPopup._Ready/RefreshButtons` 对 `AnyTime` 开启使用。对 `CombatOnly` 要求仍在战、本方正在行动、持有人活着、未在原生选牌中且 `PlayerActionsDisabled` 为假。新开弹窗还检查药水的 `PassesCustomUsabilityCheck`。`Automatic` 新开弹窗禁用手动使用，例如 Fairy in a Bottle 由阻止死亡的 Hook 消耗。`None` 在该入口抛错。 |
| 选牌和 peek | `InACardSelectScreen` 精确检查 `NPlayerHand.IsInCardSelection` 或 `NOverlayStack.Peek() is ICardSelector`。网格选牌和 `NChooseACardSelectionScreen` 有此接口。普通卡奖与整包界面均没有。peek 隐藏指定控件和遮罩，手牌模式及顶层选择器身份继续存在；打开 peek 不会恢复普通战斗药的使用权限。 |
| 丢弃 | 新开弹窗中的丢弃无需通过 Usage、药水的自定义使用检查或选牌检查。可丢弃未用的 Fairy in a Bottle；玩家权限仍然适用。`NPotionPopup.OnDiscardButtonPressed` 锁住控件并排入 `DiscardPotionGameAction`。 |
| 目标 | `NPotionHolder.UsePotion/TargetNode` 为 AnyEnemy、TargetedNoCreature 或可投队友的药进入选目标。战斗中有 overlay/capstone 时 `ShouldCancelTargeting` 会取消这条选目标路径。单人 AnyPlayer 无需选择队友，`EnqueueManualUse` 在允许时把空目标转为自己。非生物商人目标由商人按钮提供，命令中的生物目标为空。全体效果按药水本身结算。 |
| 入队和结果 | `PotionModel.EnqueueManualUse` 通知 BeforeUse，写入 IsQueued，排入动作。使用和丢弃的 ActionType 都由入队时是否在战决定，战内为 CombatPlayPhaseOnly，战外为 NonCombat。使用在 `UsePotionAction.ExecuteAction` 重新按实际槽号取药并检验目标；丢弃在 `DiscardPotionGameAction.ExecuteAction` 重新取槽，空槽取消。两者的 ExecuteAction 均没有重新运行整套按钮权限。 |

这里描述单人、无过渡动画的稳定场景，以及刚打开的弹窗。原版后续 `RefreshButtons` 重新读取行动阶段和玩家权限，并未逐项重跑 `_Ready`；不能据此推导一个始终打开的旧弹窗在任意异步时点都与新开的弹窗相同。

## 哪些选择允许药水先结算

| 原版窗口及可复核路径 | 持药时能发生什么 |
|---|---|
| 休息点锻造。`RestSiteSynchronizer.ChooseLocalOption → ChooseOption → SmithRestSiteOption.OnSelect → CardSelectCmd.FromDeckForUpgrade` | 休息点任务等待选牌，没有占着本玩家的 GameAction 队首。持有 Fruit Juice 时能在选牌未确认时先饮用，最大生命依该药当前数值增加，药槽清空，锻造仍待选择。也可以先丢弃药水。Fruit Juice 在 SharedPotionPool，基础增量为 5。 |
| 商店删牌。`MerchantCardRemovalEntry.OnTryPurchase → OneOffSynchronizer.DoLocalMerchantCardRemoval → DoMerchantCardRemoval → FromDeckForRemoval` | 房间等待选择，选定后才扣金、删牌和增加服务次数。水果汁或合法丢弃可以先结算。Foul Potion 的商人投掷要额外检查 `GetFoulPotionMerchantTarget`，库存界面打开时原版不提供商人目标。 |
| 普通战后卡奖。`RewardsSetSynchronizer.SelectLocalReward → SelectRewardForPlayer → reward.SelectUnsynchronized → CardReward.OnSelect → NCardRewardSelectionScreen.OptionSelected` | 战斗已结束，领奖任务在等候本地选项，未占用 GameAction 队首。玩家已经看见卡奖内容，可以在原选择仍有效时使用水果汁或丢弃另一瓶。只有领奖列表能操作药水会省略这个知情决策点。 |
| 非战斗事件 Wood Carvings。`EventSynchronizer.ChooseOptionForEvent → EventOption.Chosen` 直接启动事件选项任务。该事件的附魔选项等待 `FromDeckForEnchantment`。 | 正常房间中可持有先前获得的药水，在授权槽与空闲队列上同样可先饮用水果汁或丢弃。三个显式关闭药带的事件另按权限处理。 |
| 战斗出牌或用药产生选择。例如 `AttackPotion.OnUse → FromChooseACardScreen`，以及出牌引起的手选。 | 父 GameAction 仍在本玩家队首，`ActionQueueSet.GetReadyAction` 遇到 GatheringPlayerChoice 会跳过此队列。即便可按丢弃或 AnyTime 使用，自己的下一动作也不能越过该选择立即结算。直接删除药水或提前更新生命值会制造原版没有的中间局面。 |
| Scroll Boxes 的 `AfterObtained → FromChooseABundleScreen` | 该选择自身不占 GameAction 队首。实际集齐的八个古神中仅 Neow.PositiveOptions 直接提供此 Ancient 遗物。基本角色继承空的 StartingPotions。其余七位古神与普通池均不发此遗物；从创建角色、取得礼物到选择整包、正常保存及恢复的顺序可推出，固定版自然局在此时药槽必空。受控持药夹具只验证结构行为。[完整取得链](run-generation/README.md#scroll-boxes-整包确认前的药水) |

这组差异足以用来验收稳定决策 RL，无需重建鼠标交互。给同一原生选牌分别置于房间等待和玩家队首等待时，合格的发布应区分当场可结算的动作与需延后执行的输入。验证房间侧动作时，可在原选择打开及喝药后分别观察槽、生命、选择源、候选与父任务，再提交原选择，检查只有一次药水和一次选择效果。

## 桥接与消费边界

发现时，fork 的 `AutoSpireObservation` 只在普通战斗以及列出的非战斗父场景产生药水合法行。`ExecuteCurrentAction` 在卡奖、手牌／网格等普通待选状态统一拒绝此类请求，水晶球有例外。`DoDiscardPotion` 直接调用 `PotionCmd.Discard`，若移除等待选择的拦截却不区分父任务是否占队首，会让战斗中的丢弃提前产生效果。消费端 `potionScenes` 也没有包含卡奖、卡片选择与整包选择。

房间任务的独立药水操作需要一并保留当前选择、其触发来源、候选实例和更新后的玩家状态。对老版本少发的合法行须按已有发布能力处理。原生普通商店的 Foul Potion 目标是可关闭库存后接触的商人；在不可绕过的删牌子窗口，不能套用普通商店的目标合并规则。休息或商店的复合命令即使继续作为可用快捷动作，若策略要根据已打开的子窗再决定用药，仍需有能停在该窗口的动作路径。[CLI 动作发布](../cli-publication-v4.md) · [动作归一化](../action-normalization.md)

## 来源与复验

用 ILSpy 的 `-t <完整类型名> <原版DLL>` 查对应方法。UI 类型分别在 `MegaCrit.Sts2.Core.Nodes.Potions`、`Nodes.Combat`、`Nodes.Screens.CardSelection` 下，执行类型在 `GameActions`、`GameActions.Multiplayer`，房间同步器在 `Multiplayer.Game`，具体药水在 `Models.Potions`。按方法名可以区分请求、选择和实际扣除。已有选择器的 210 个调用不必重采。[调用者索引](selectors/members.tsv)

在已固定目录摘要的游戏 PCK 中，本次按路径读取 3 个 TSCN 的 29,420 字节，分别核验目录 MD5。没有读取纹理或运行游戏。

| 路径 | 字节 | MD5 | 输入绑定 |
|---|---:|---|---|
| `scenes/run.tscn` | 9,298 | `25c501eeae003017256a3efbff87a11f` | TopBar 与 OverlayScreensContainer、MapScreen、CapstoneScreenContainer 同属 GlobalUi，在它们后绘制；稍后的预览控件对鼠标穿透。 |
| `scenes/ui/top_bar.tscn` | 19,347 | `838bafa404a2d875fb6f056d8920f7c2` | PotionContainer 有 PotionHolders，另实例化独立的 PotionShortcutButton。 |
| `scenes/potions/potion_shortcut_button.tscn` | 775 | `f49e35e616354e1da04a0c4fd7071793` | 根脚本为 NPotionShortcutButton，以 topPanel 快捷键进入药带。 |
