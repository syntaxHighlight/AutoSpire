# 三种常规药水与一个测试模型

固定 Steam build `24724944`。这一轮覆盖 66 个已注册具体药水中的 4 个，核对该组的 24 个覆写和实际结算状态机。药水 permission、已解锁目录、图鉴和公开奖励的共同机制沿用已有索引。 [逐身份判定](simple-members.tsv) · [声明、操作数和结算调用](simple-lifecycle.tsv) · [药水许可](README.md)

## 取得与持有

三种常规药水都在 `SharedPotionPool.GenerateAllPotions`，且不在 Potion1/Potion2 两个 epoch 的剔除名单中。实际角色、已揭示 epoch、调用方的排除集和该次 RNG 共同决定随机候选。Block 与 Energy 是 Common，Fruit Juice 是 Rare。原版工厂先按阈值 0.10 和 0.35 得到 Rare、Uncommon 或 Common，再从符合稀有度的选项里抽取，批次内移除已抽中的定义。持有或看过某药本身不要求再解锁它。

| 路线 | 固定版边界 |
| --- | --- |
| 常规胜利和商店 | 房间先按各自原生 `PotionRewardOdds` 决定是否有普通药水奖。实际 `PotionReward.Populate` 才用 Rewards RNG 生成具体药。普通商店用 Shops RNG 给货架填槽，真实商店支付、奖励取舍均对当前已公开的具体实例结算。 |
| 首局固定奖励 | `RewardsSet.TryGenerateTutorialRewards` 要求 `NumberOfRuns == 0`、`EpochUnlockCount() == 0`、Ironclad 与真实 CombatRoom。第一处 Elite 地图点的精英奖励固定 Block；第七个已记录过 Monster 房的点由 `GetTutorialMonsterRewards(index:6)` 固定 Energy。由档案和该局地图历史决定，界面 FTUE 开关不改变条件。CLI 复用 `RewardsSet.WithRewardsFromRoom`，所以正常 native_profile 不另滚这两个固定实例。 |
| 战内生成与其他发放 | Alchemize 走 `CreateRandomPotionInCombat` 并应用 `CanBeGeneratedInCombat`，排除 Fruit。Entropic Brew 战内也走 `CreateRandomPotionOutOfCombat`，能滚到 Fruit；其使用先腾出自身槽，再填开放槽并在 procurement 失败时停止。Delicate Frond 于开战前也用同一外部工厂。Alchemical Coffer、Phial Holster 分别增加药槽，并从该批次工厂按各自 slot 参数尝试入槽。 |
| 使用相同集合的旁路 | 水晶球实际兑换用 `GetPotionOptions` 后按格子的稀有度抽具体奖励，格子揭示不等于具体定义已选出。Wellspring 的 Bottle 和 Endless Conveyor 的 Suspicious Condiment 在选择执行时从相同两池直接按 Rewards RNG 取一项，不走工厂的稀有度骰。三种药在适用的候选中。 |
| 值、槽和存档 | 名单中的 canonical 用 `ToMutable` 取得实际瓶。持有者由成功入槽绑定。原生保存此对象用定义 ID 与实际槽位，读回由 `PotionOrDeprecated` 取定义后 `ToMutable`。该组无另外的序列化覆盖或倒计时。不要用定义 ID 推算当前动作地址，药水列表索引和实际槽可不同。 |

`PotionCmd.TryToProcure` 先问原生 Hook；唯一具体 veto 覆写为 Sozu。许可后才试真实槽，成功记选择、发 procurement Hook 并为本地档案标记发现。普通奖励 TooFull 保留奖励；Sozu 的 NotAllowed 则可消耗当前奖励行而不入槽。商店失败有单独前置和原生反馈。 [容量与 Sozu](../../potion-windows.md) · [CLI 原生结算入口](../../../../../vendor/sts2-cli/src/Sts2Headless/Simulation/RunSimulator.Rewards.cs)

## 使用、弃置及真实结果

三个模型的目标均为 `AnyPlayer`。单人实际目标是存活的持有人，发布的命令不带 `target_index`。已排队、持有人死亡、禁用 potion 权限和战斗选择的守门沿用 [原版 permission](README.md#稳定可执行的动作)。非战斗时 Block、Energy 仍可在许可窗口弃置，Fruit 可以用或弃。入队的 `UsePotionAction` 按真实槽和目标复验，`PotionModel.OnUseWrapper` 先消费该瓶，再通过所用模型的 `OnUse` 结算，并触发相应使用记录与 Hook。弃置走 `PotionCmd.Discard`，先记录再移除，最后发弃置 Hook。当前地图历史对经过的房记录 `potion_used`、`potion_discarded` 及实际数值事实。

| 定义与额外原版提示 | 原版数值与后继 |
| --- | --- |
| `POTION.BLOCK_POTION`，Block 通用提示 | `OnUse` 以 `BlockVar(12,Unpowered)` 和无 card source 调 `CreatureCmd.GainBlock`。正常稳定战斗立即结算 Block，经原生 Block Hook；Dexterity、Frail、Fasten 和 NoBlock 的 powered/card-source 门均不作用于这瓶。真实反例是牌 `SHADOWMELD` 施加的当前 ShadowmeldPower 对同一持有人仍按 `2^Amount` 乘算，JuggernautPower 又会在正 Block 后通过 CombatTargets RNG 伤害实际可命中敌人。因此当前 tooltip 的 12 是基础值，不能写成必加 12 或把随机敌人预先公开。可能由这次药水触发正常胜利/奖励。 |
| `POTION.ENERGY_POTION`，持有人能量图标和 Energy 通用提示 | `OnUse` 以 `EnergyVar(2).BaseValue` 调 `PlayerCmd.GainEnergy`。正数和未结束战斗时走原生 ModifyEnergyGain 与 after hook，然后加到真实当前能量；下一回合按共同能量规则。唯一固定版该虚槽覆盖 `NoEnergyGainPower` 对同一角色返回 0 并闪光。本次索引只找到该能力自身的注册出现，无已证普通施加入口；这一覆写可说明受控状态为什么消耗而不加能量，不能当作常规新局已证组合。 |
| `POTION.FRUIT_JUICE`，继承空附加提示 | `OnUse` 以 `MaxHpVar(5).BaseValue` 调 `CreatureCmd.GainMaxHp`。先设 MaxHp，按实际增量记历史，再治疗同一实际增量。常规基础 `+5` 通常令该玩家当前与最大 HP 各 `+5`；使用真实增量也保留上限、Healing Hook 和例如 Red Skull 阈值重新结算。该瓶本身不再请求选牌、不直接复活，也不耗战斗能量。 |

三个对象都复用 `OnUseWrapper` 的 `Before/AfterPotionUsed`。例如最后一瓶消耗或主动弃掉后，战斗中的 Belt Buckle 可以加 Dexterity；Reptile Trinket 在本人的战斗用药后可以加其 Power。两者的后果来自当前真实持有和 Hook 状态。上表的覆写与分支只回答这三个药本身及点名的相邻分支，不替代对全部复合状态的验证。 [现有监听者范围和执行顺序](../../rule-ledger/activation/README.md)

## 原版可查窗口与读出边界

- **稳定普通 MapRoom 的真实持有瓶。** `NPotionHolder.OnFocus` 在可聚焦且持有瓶时读 `Potion.Model.HoverTips`。若该瓶弹窗已显示则不另造 tooltip；`NPotionPopup._Ready` 自己先读同样提示，再按窗口和 Usage 变更动作按钮。这与是否能饮用独立。原版地图叠层仍保留 TopBar 槽。工作树现已在可选地图上发布实际持有瓶的附加提示。缺少进局前教程证明或处于恢复状态时保持未知。[当前地图检查](../../inspection/potion-hover/README.md#稳定地图上的药水栏)
- **普通售卖与奖励。** 待领瓶和普通商店在售瓶均从当步实际物件读取主说明及附加提示，满槽仍可查看。Lord’s Parasol 自动购物期间另有输入遮挡，其他持有瓶窗口及主说明的证明仍开放。[领取前查阅](../../rule-ledger/rewards/README.md) · [商店货架](../../inspection/shop-potion/README.md)
- **具体输入差。** Block 有独立 Block 规则提示，Energy 有实际持有人能量图标和独立规则提示；Fruit 无额外规则提示，但 compact 的 held primary 当前不等同于实物的原生标题与动态说明。原有库存的 `Block`、`Energy`、`MaxHp` 参数可作为已获实例观测。原生全目录、未见药水册遮蔽和只含固定数字的 JSON 并不替代具体窗口。

## 测试型号与中央接入

`POTION.MOCK_DISCARD_AND_ADD_SHIVS_POTION` 的唯一模型定义来源是 `MockPotionPool.GenerateAllPotions`，具体类型的其他操作数只属于注册及它自己的状态机。它是 `IsMock=true`、`None` 稀有度的 CombatOnly/Self 药水。若调试或导入已经把它放进药槽，原版 `OnUse` 从手牌按弃牌选择器要求两张，然后尝试创建两个 Shiv 到手牌；实际不足、溢出和弃牌联动继续由原生 selector 与发牌命令决定。普通五角色共用工厂没有以它为候选的首入点。Potion Lab 不展示 None，账户统计仍会通过 `ModelDb.AllPotions.Count` 计入它。按常规默认单人决策范围，该注册行可记 `out_of_scope`，保留调试、任意导入旧档和账户目录计数的边界。

对三个常规模型，进入实际槽、选择者、固有数值与后继均有逐项解释；当前原生可查窗口的缺项仍在上述范围。若总账中的 registered-model 要求完整的当前披露，先保持三个注册行未关闭，可单独接入这组已证明的 lifecycle。 [Mock 取得与账户边界](../../pool-roots/mock-operands/README.md#会被枚举的测试药水)

## 复算和复用证据

用 [同一个定向 extractor](README.md#重算与实帧证据) 执行 `simple-lifecycle` 并与 [固定 TSV](simple-lifecycle.tsv) 比较。声明包含各类型全部非构造覆写，列出的 effect 指向同步 getter 或 async `MoveNext` 的直接调用。具体类型操作数遍历方法、字段、类型和封闭泛型操作数，另外检查精确内部 ID 字面，能区分注册、池枚举和实际具名创建。factory 行仅用于定位此次四模型会经过的调用族。用 ILSpy `-t` 可复看正文，尤其 `RewardsSet`、`PotionFactory`、`SharedPotionPool`、`Potion1Epoch`、`Potion2Epoch`、`PotionModel`、`NPotionHolder`、`NPotionPopup`、`NMerchantPotion` 和 `PotionReward`。

| 沿用的定向数据 | 所证边界 |
| --- | --- |
| COOK 打开 picker 的原生样本 `autospire-cook-removal-order.open.json`，SHA-256 `a5638b7529c23f181f6117a2428abc5881c0857c8a7b3b6a4d8c7cdc82ee5636` | `opening[2]` 到 `opening[3]` 由绑定的 `use_potion {potion_index:0}` 得到，HP 40/80→45/85，真实选择器继续开放，槽移除。随后地图历史保留 Fruit 的使用，和料理同房汇总的 `max_hp_gained=10`、`hp_healed=10`。 |
| 原生地图库存样本 `autospire-inventory-values/fixture.json`，SHA-256 `5f968c00b950947150c108ce4f1f585d45c0ba3108ccda1537e40db0ed75686a` | `first` 真正 map_select 中的 Energy Potion 实例保留 Energy=2，已有消费端无 holder tooltip。 |
| 已有原生双模式持有提示样本 `autospire-held-potion-hover.aamwXN/{ordinary,compact}.json`，SHA-256 前缀 `b5ff376d3def`/`e1a24e9f11c5` | `textAndForge` 稳定 combat_play 同一实例关联一条已知文字提示，`combat` 显示 Fruit 附加集合明确为空。普通与紧凑都可冷读。 |

本轮重算了元数据并读回所列既有帧。Block 与 Energy 的原生结算走向由固定方法体核查，该轮没有新作组合实战捕获。
