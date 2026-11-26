# 单人玩家动作许可

来源为 Steam build 24724944 的原版程序集 `sts2.dll.original`，SHA-256 为 `9cb4f1ad8c9f284aa8fec3122ffd6d780bbf543d875c817abdd12ff63fbf12b4`。范围是无运行 modifier、无第三方订阅的常规单人局。审核读取程序集元数据和方法体，复用固定原版提取结果。未启动游戏或展开 PCK。

[成员表](members.tsv) 从 [148 个 Hook 和 949 个候选覆盖](../rule-ledger/members.tsv) 提取 21 个当步许可、执行守门及相邻输入窗口入口。包含 26 个 IL 调用点、22 条模型虚调用关系、57 个具体覆盖。按虚调用的完整签名筛选，不能仅用方法名前缀，例如 `ModifyEnergyCostInCombat` 实际调用两个不同的 `TryModify*` 槽。 15 个直接许可入口连接 44 个覆盖，其余 13 个覆盖修改实际接收结果或输入窗口。每个覆盖的判定见 [conditions.tsv](conditions.tsv)。

`derive.mjs --all` 也逐项列出其余 127 个 Hook 和 854 个覆盖。它们在此专项范围外。比如奖励池生成、伤害后回调及抽牌内容可以改变后续可提交域，但本次不以此认定当步按钮是否接受输入。模型激活、全局触发、模型可见性仍以各自入口验证。Mock 项保持可枚举，未用测试型号证明常规可达。

余下布尔入口按调用阶段归因。`ShouldAllowAncient`、`ShouldForcePotionReward` 与 `TryModifyCardRewardOptions` 决定尚未发布的窗口或候选生成。`ShouldDraw`、`ShouldAfflict`、`ShouldClearBlock`、`ShouldDie`、`ShouldCreatureBeRemovedFromCombatAfterDeath`、`ShouldPowerBeRemovedOnDeath` 和 `ShouldGainStars` 参与原生效果。`ShouldFlush`、`ShouldEtherealTrigger` 与 `ShouldPlayerResetEnergy` 在自动回合结算使用。这里仅按其实际直接调用归类，后继效果覆盖仍由相应规则专项处理。

## 入口与归约

| Hook | 原生入口与当步影响 |
| --- | --- |
| `ShouldPlay` | `CardModel.CanPlay` 以 `AutoPlayType.None` 供手动提交和执行重验。`CardCmd.AutoPlay` 传入自己的类型并另管选目标。所有活跃监听者同意才允许，保留首个 veto。 |
| `ShouldAllowTargeting` | `NTargetManager.OnCreatureHovered` 只在通过时设置当前 hover 目标。与空目标、阵营和死亡门槛并用。全部同意，基类允许，本构建无覆盖。 |
| `ShouldAllowHitting` | `Creature.IsHittable` 和 `CanReceivePowers` 使用全部同意。目标管理器还可在已悬浮对象变得不可命中时取消。与 `IsValidTarget` 的阵营及存活判断有不同调用点。 |
| `ModifyEnergyCostInCombat` | `CardEnergyCost.GetWithModifiers` 先使用局部修正，再依序累计普通监听者，重新枚举监听者累计 Late。展开后的 `out` 值进入下一条，布尔返回值不负责选出单一修改者。固定成本由资源门槛和实际支付共同读取。 |
| `ModifyStarCost` | `CardModel.GetStarCostWithModifiers` 的顺序 `out` 归约。Hook 对负基准成本直接返回，不能用负数伪造可支付费用。 |
| `ShouldPayExcessEnergyCostWithStars` | `PlayerCombatState.HasEnoughResourcesFor` 和 `CardModel.SpendResources` 都询问是否允许不足能量以每点 2 星代付。任一监听者同意。基类拒绝，本构建无覆盖。 |
| `ModifyKeywordsInCombat` | `CardModel.GetKeywordsWithSources` 直接遍历原生战斗监听者并传同一个词集合。Hex 给自身 Hexed 牌添加 Ethereal，能进一步影响 Veilpiercer 的费率条件。这一 Hook 的返值不代替真实结果集。 |
| `ShouldAllowFreeTravel` | `MapTravel.GetTravelablePointsFrom` 任一许可使当前坐标下一层的非原始连边可达。剩余次数只在实际跨越有资格的非原始边后减少。决策保存实际可走坐标。 |
| `ShouldProceedToNextMapPoint` | `NRewardsScreen.TryEnableProceedButton`、`NMapScreen.SetTravelEnabled` 询问全部同意。基类允许，本构建无覆盖。普通奖励可处理与允许飞越地图是两个独立条件。 |
| `ShouldAllowMerchantCardRemoval` | `NMerchantCardRemoval.FillSlot` 失败即 `SetUsed`。唯一覆盖 Hoarder 属排除的运行 modifier，无此配置下的动态 veto。仍须核对货架状态、金币和可删候选。 |
| `ModifyMerchantPrice` | `MerchantEntry.Cost` 只在实际 MerchantRoom 调用。顺序累计 decimal，最后转 int，再以 `Cost <= Gold` 判支付。FakeMerchant 不能仅凭同 UI 用同一折扣。 |
| `ModifyRestSiteOptions` | `RestSiteOption.Generate` 单人以 Heal、Smith 起始，通过同一可变列表追加或移除选项。选项进入列表后，还要检查 `IsEnabled` 和实际选择器。 |
| `ShouldDisableRemainingRestSiteOptions` | `RestSiteSynchronizer.ChooseOption` 成功后询问全部同意。默认清空，Miniature Tent 的持有者保留其他项。仅从后继公开选项继续执行。 |
| `ShouldAllowSelectingMoreCardRewards` | `CardReward.OnSelect` 任一监听者同意允许多次选择。基类拒绝，本构建无覆盖。重掷和弃取属于独立 alternatives。 |
| `ModifyCardRewardAlternatives` | `CardRewardAlternative.Generate` 对可变结果表累计覆盖。Pael's Wing 会增加本玩家的 `SACRIFICE`，提交后结束并完成本奖励，可按累计次数推进到遗物效果。 |
| `ShouldAddToDeck` | `CardPileCmd.Add` 在实际永久牌入堆之前可以否决并报告首个阻止者。基类允许，本构建无覆盖。 |
| `ShouldProcurePotion` | `PotionCmd.TryToProcure` 在加入槽位和取得历史前，由所有运行与当前战斗监听者同意。可点击性、实际取得和失败回执依各调用者分别判定。 |
| `ShouldRefillMerchantEntry` | `MerchantEntry.OnTryPurchaseWrapper` 购买成功之后任一许可可补货。The Courier 决定的是下一个商品身份和未来的购买分支。 |
| `ShouldGenerateTreasure` | `OneOffSynchronizer.DoTreasureRoomRewards` 和 `TreasureRoomRelicSynchronizer.BeginRelicPicking` 两处都需全部同意。Silver Crucible 可抑制首个宝箱的奖励，决定后续取弃窗口。 |
| `ShouldStopCombatFromEnding` | `CombatManager.IsCombatEnding` 直接询问战斗监听者，任一许可即阻止结束。不能使用普通 Hook 屏蔽结束期的遍历，也不能从全部目标的当前 HP 推断已经终局。 |
| `ShouldTakeExtraTurn` | `CombatManager.SwitchFromPlayerToEnemySide` 对玩家询问任一许可，决定下一个实际输入窗口。玩家无需额外提交「领取额外回合」。 |

## 手动出牌许可的完整局部链

1. `NPlayerHand.CanPlayCards` 要求没有当前手牌拖放，`AreCardActionsAllowed` 验证操作未禁用、未 peek，且处于可接收输入的参与者轮次。单人排队时这一入口可能在先前命令尚未完成时开放，详见 [011-QUEUE-01](../rule-ledger/RULES.md)。
2. 目标界面按类型、阵营、存活和目标筛选约束选择。`CardModel.TryManualPlay → CanPlayTargeting → IsValidTarget + CanPlay` 守住提交；`PlayCardAction.ExecuteAction` 重新解析原生目标，要求牌仍在手上，再检查 `CanPlay`、`IsValidTarget`，通过后才 `SpendResources`。悬浮层与实际执行层使用的条件不同。
3. `CanPlay` 在没有战斗或 owner 战斗状态时返回假。其余条件合取 Unplayable 词、资源充足、AnyAlly 的存活盟友门槛、`Hook.ShouldPlay`，及卡自身的 `IsPlayable`。原因标记合并，首个 Hook veto 的模型不会解除另一条限制。非手动原生自动出牌用自己的检查，尤其 Enthralled 明确区分 AutoPlayType。
4. `ShouldPlay` 从 guard 过的战斗监听者枚举。正常战斗按友方再敌方主体遍历，先收各主体 Powers，然后非玩家的怪物模型。对活跃玩家收未熔毁遗物、非空药水槽、Orb、各战斗牌堆中的牌及附魔和 Affliction。最后加当前配置可用的 modifier、徽章、多人缩放模型和订阅者并按原生 Contains 检查存活成员。固定 unmodded 单人运行排除额外订阅和运行 modifier。枚举在已结束或正在结束且非开场时为空。因此牌或 Power 有定义身份并不表示该 veto 此刻激活。
5. 固定签名的全部七个覆盖已核对。Enthralled 与 Normality 只在监听牌位于手中时限同持有人的牌。Chains、Ringing、Smoggy 判对应 Affliction，Sloth 和 Velvet Choker 各用不同计数。Normality、Ringing 取同一玩家当回合的 `CardPlayStarted`。Sloth 在 `BeforeCardPlayed` 计数，Choker 在 `AfterCardPlayed` 计数。每一轮 Replay 若实际进入 `OnPlayWrapper` 的逐次循环，都根据该循环的原生阶段计数。
6. `IsPlayable` 走独立的卡牌虚方法。[独立守门索引](guard-index/members.tsv) 找到固定签名的全部三个覆盖。Clash 要求手牌全部是 Attack，Grand Finale 要求抽牌堆已空，High Five 要求 Osty 活着。这三个谓词和 ShouldPlay 彼此独立。原生 `CardModel.CanPlay` 已作为 fork 稳定战斗发布和提交的同一入口。任一许可不代表对所有当前目标都可执行。

源证据中的最小反例均为条件化推演。Normality 在手，已处理一次具有两次额外播放的牌，且三次均发生 `CardPlayStarted`。再出一张时即使当前资源够，次数 veto 仍为假。类似地，当 Enthralled 和足额 Normality 同时在手时，另一个 Enthralled 通过第一条，仍被第二条阻止。不能用某个模型允许来取代全部同意。

费用的组合反例可用同持有人的有效 Borrowed Time 和 Corruption。普通阶段把固定 Skill 的成本增加，Late 把它写回零。只从基础费用和单一监听者计算会漏掉当前零能量仍可提交的牌。反过来，默认 `ShouldPayExcessEnergyCostWithStars` 为假，不能把剩余星数当通用代付。X 金额在 `GetAmountToSpend` 取当前能量，真实已启动的次数还取执行状态。

## 另外五个实际守门属性

这五个声明共 36 个 IL 直接调用点与 10 个覆盖，由 [小型 Cecil 提取器](guard-index/Program.cs) 扫描。三个 `IsPlayable` 覆盖在上节逐条说明。原生还包含：

- `PotionModel.PassesCustomUsabilityCheck` 唯一覆盖为 Foul Potion。战斗中直接允许，非战斗时需要普通或假的商人目标节点且店面板关闭，其他房间失败。它与药水槽、可打开药水弹窗、持有者的 `CanUseOrRemovePotions`、`Usage`、选牌或双方阶段合取。原版 Popup 初始化会调用该属性，执行侧另解析槽位和目标。Fork 显式把关店面板视为可免费完成的查阅离开，`Headless/Compatibility/MerchantPotion.cs` 以当前商人房间及假商人还未开战的状态替代原生节点，并桥接同一原生效果。
- `RestSiteOption.IsEnabled` 的 Smith 需要至少一张可升级牌，Cook 需要至少两张可移除牌。Miniature Tent 只保留原生剩余条目，不能打开当前禁用的 Cook。
- `MerchantEntry.IsStocked` 的牌使用 `CreationResult != null`。药水和遗物用 `Model != null`，删牌服务用 `!Used`。`EnoughGold` 是非虚属性，使用本次实际价格。以真实商人原价 100 为例，Membership Card 和 The Courier 的默认组合把费用折算为 40，金币正好 40 可支付。FakeMerchant 的价格不会经过这个真实 MerchantRoom 专用 Hook。

## 确认的 fork 处置差异

Sozu 是 `ShouldProcurePotion` 的唯一覆盖，对自己的持有者返回假。普通原生商人允许点击在架按钮，`MerchantPotionEntry.OnTryPurchase` 先调用 `PotionCmd.TryToProcure`，遇 `NotAllowed` 通过 `PurchaseFailed(FailureForbidden)` 回传并以 `false, 0` 返回，未扣金，货品仍在。GUI 处理这次失败并展示提示。审核时 fork 以在架、金币充足和空槽发布购买，但 `ExecuteNoncombatAction` 把该原生假值转为 execution fault，关闭后续采集。这是可独立重现的边界。已经交由实现任务处理。

同一 veto 在奖励入口的后果不同。`PotionReward.OnSelect` 对 `TooFull` 保留选择，对 `NotAllowed` 把奖励标作已取并结束，仍不往槽内添加药水。不能因 Sozu 消掉原生所有药水奖励选择。对购入则一个最小输入为持有 Sozu、商店当前有药且金币及空槽均充足，提交后检查禁止提示、无扣金与可继续离开或购买其他货品。

原版目标管理器还会通过 `IsHittable` 取消悬浮目标。[敌人目标可达性核对](is-hittable.md) 追踪了同一程序集的复活标记与现生命全部直接写入。固定原版常规单人稳定决策中，已核对的 `ShouldAllowHitting` 条件不会在 fork 的存活及 `IsValidTarget` 判定之外额外缩减敌人候选。

## 复查

1. 按 [原版索引说明](../README.md) 生成基础 ledger，然后在仓库根运行 `node specs/scene-action-schema-20261117/native-audit/action-permissions/derive.mjs`，stdout 应逐字匹配这里的 [成员表](members.tsv)。全行索引增加 `--all`，用于核对两套完整分母。
2. 用本地 Mono.Cecil 0.11.6 构建 [Guards.csproj](guard-index/Guards.csproj) 并以同一原版 DLL 为唯一参数运行。stdout 应匹配 [属性成员](guard-index/members.tsv)。再添加 `--target-state` 应匹配 [目标状态调用表](target-state.tsv)。IL 偏移是各实际方法体或编译生成的 `MoveNext` 的局部偏移。
3. 对 [条件行](conditions.tsv) 以 `ilspycmd -t MegaCrit.Sts2.Core.<type> <原版DLL>` 读取对应覆盖与局部 helper。Hook 入口与构造的 guard 可按同法查阅 `Hook`、`CardModel`、`NPlayerHand`、`NTargetManager`、`PlayCardAction`、`PotionCmd` 和 `RestSiteSynchronizer`。有覆盖的成员仍以各自活跃条件解释，勿用结算后的未来状态重建当步许可。
