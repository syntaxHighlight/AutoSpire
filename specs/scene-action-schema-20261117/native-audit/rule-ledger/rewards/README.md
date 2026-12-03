# 固定原版的战后奖励生成与领取

本文中的 `src/schema/` 和 `tests/schema/` 指向历史实现与用例，可从退役前的提交定位。 [历史证据与提交](../../../../../reports/rebuild-evidence.md#node-诊断与历史用例)

固定 Steam build 24724944，MVID `57785517-0b16-42b9-8b36-bad6fb28384b`，程序集 SHA-256 `9cb4f1ad8c9f284aa8fec3122ffd6d780bbf543d875c817abdd12ff63fbf12b4`。六个 Hook 共 8 个直接调用、24 个固定模型覆盖。Midas、Vintage 属于运行 modifier，保留范围外判定。其余行解释固定原版局部控制流。完整调用签名、IL 偏移和模型基类槽可用于主账核对。[成员表](members.tsv)

## 从生成到打开奖励页

1. `CombatRoom.OfferRoomEndRewards` 先为每个战斗玩家单独走 `RewardsCmd.GenerateForRoomEnd`。`WithRewardsFromRoom` 选择该房间来源，可能走首局铁卫教学的固定候选，也可能走战斗随机与额外奖励。最后一幕 Boss 的常规基础奖励为空，各遗物仍需要经过自身的房间／用完门槛。`ShouldGiveRewards` 为假的战斗可以直接走没有该奖励页的分支。多人生成作用于各自玩家，普通单人只走一个本机套装。[卡源和教学选项](../../run-generation/card-sources/README.md)
2. `RewardsSet.GenerateWithoutOffering` 先填充初始奖励，随后 `Hook.ModifyRewards` 对同一可变列表执行普通轮和 Late 轮。两轮各自重新遍历 `run.IterateHookListeners(null)`，Late 观察前轮的结果。返回 `true` 时记录模型实例。只填充新增且未填充的行，然后在当前 run 名单里用 `Contains` 找回实际改动者，等待 `AfterModifyingRewards`。最后按原生 `RewardsSetIndex` 排序并记为已生成。`Offer` 内的再次调用会命中同一实例的已生成门。自定义事件／遗物套装同样能经过生成，通常未提供 combat room，不能按战后规则套用来源。
3. 卡奖内部有两个原生生成入口。预置了候选且尚未重掷的 `CardReward.Populate` 直接跑 `TryModifyCardRewardOptions`。普通、重掷等工厂路径由 `CardFactory.CreateForReward` 先使用实际池、赔率和 RNG 生成选项并按 flags 处理升级，再由 `NoModifyHooks` 控制是否跑改写。普通和 Late 轮按当前 run 名单处理同一份 `CardCreationResult`。任一轮报告改动时，两个调用者均以 `RunSafely` 启动 `AfterModifyingCardRewardOptions`，生成函数本身同步返回。固定覆盖中 Silken Tress 和 Silver Crucible 的用完／计数写入在各自回调中同步发生。候选后来被放弃仍保留这些状态。返回 `true` 也可能是合格牌为零，如两者的 Late 分支。
4. 所有玩家的套装已经生成后，`OfferRoomEndRewards@013c` 逐套等待 `BeforeCombatRewardOffered`，再启动 `Offer`。目前唯一覆盖 Lasting Candy 仅在持有者套装里实际有卡奖时增加 `CombatRewardsSeen`。追加候选读取生成时的旧计数，在正奇数的旧值且有 `Encounter`、`IsCardReward`、`IsFromCombat` 时进入同选项池，先尝试避重再放宽，内部那次工厂调用禁用再改写。打开时更新计数，拾取或跳过都不会改变该次写入。Prayer Wheel 和 White Star 用缺少 `IsFromCombat` 的构造选项追加卡奖，不能因为是在战斗页上就给两份都追加糖果候选。
5. 发出套装时 `RewardsSet.Offer` 处理所有者存活条件和同步堆栈。普通 GUI 只给本机所有者打开页。实际见到的列表已经过生成、晚期改动和排序。并排或嵌套奖励分别由本次实际 `RewardsSet` 和当前房间归属负责。

### 会改变合法动作或后继的组合

- 同时持有 Prayer Wheel 与 Driftwood 的普通怪物房有两份各自可选择的卡奖。Driftwood 的 Late 轮给每个现存 `CardReward` 设 `CanReroll`，包括刚追加的一份。重掷写入旧候选的未选历史，清除当前套装条目的重掷权限，使用真正的 `RerollOptions` 和随机流再填充；另一份卡奖仍独立保留自己的权限。原版组合来源按已持有两遗物条件分析。[Prayer Wheel 和 Driftwood 原生见证](../RULES.md)
- 卡奖已生成后再领一项新遗物，可能改变尚未领取的候选。原生 `CardReward.OnRelicObtained` 对刚到手的实例直接调用两个卡奖改写虚槽，使用当前 `_cards` 和原 `Options`，报告改动时调用的是 `AfterModifyingRewards`。普通 `CardReward` 构造注册该事件，手工候选构造分支没有注册。结束选择或全组跳过会解绑。这里的副作用由当前原生对象负责，不能用最初候选或直接再跑工厂代替。例如按生成路径消费 Silken Tress 的回调在这条直接入口不会被调用。完整的不同领取顺序与组合资产仍须用给定奖励实物验证。
- Amethyst Aubergine、Black Star、Lava Rock、White Star、Wongo's Mystery Ticket 在房间和持有者条件允许时追加各自的金币／遗物／卡奖。Wongo 的 `GaveRelic` 在改写后即消耗，即便随后跳过。Lava Rock 的 `HasTriggered` 更早，在添加时写入。对一份已经公开的套装再次运行生成会多记计数或使用随机，故查看界面不能调用生成。三种蛋、Lava Lamp 和 Silver Crucible 会升级实际候选。Fresnel Lens、Glitter、Silken Tress 和 Wing Charm 会附魔实际候选，Wing Charm 使用 `RunState.Rng.Niche`。逐项条件、受影响牌型和调用顺序见成员表。[实际覆盖](members.tsv)

## 玩家选择与结算边界

| 玩家行为 | 原版动作和后继 |
| --- | --- |
| 在父页领若干独立条目 | `NRewardButton.GetReward → RewardsSetSynchronizer.SelectLocalReward → Reward.SelectUnsynchronized` 处理当前这一个实例。`OnSelect` 的 `true` 会进 `AfterRewardTaken`，等待结束后置 `SuccessfullySelected`。`false` 会回到父页并让按钮恢复。成功不自动跳过其他条目；剩余条目仍可用任何合法次序处理。原版同步栈在所有条目都成功时完成；战斗终端奖励页仍留有 Proceed，普通非终端页可以自动关闭。 |
| 打开一份卡奖选牌 | `CardReward.OnSelect` 使用当前结果，一次普通局选择一张后关闭该份卡奖。`ShouldAllowSelectingMoreCardRewards` 的原版缺省为 false，没有固定覆盖。移入永久牌组使用真正的 `CardPileCmd.Add` 结果，只为实际成功添加的牌写已选历史。从初始 `rewardComplete` 到牌进入牌组之间不应臆造获牌。下一份卡奖由父页的另一个条目启动。 |
| 卡奖 Skip、Reroll、其它真实 alternative | `Skip` 关闭卡奖并返回 `false`，父页仍可重新打开同一条目。`REROLL` 原地重新生成，返回新的候选和当前剩余备选。Pael's Wing 的 `SACRIFICE` 是另一个来源；`CardRewardAlternative.Generate` 仅能容纳两项。Skip、Reroll 与 Sacrifice 同时存在时原版会抛错，两遗物直接古神来源共用同一幕古神机会，常规单人同时持有的边界目前缺证。 |
| 离开奖励页 | 原版只对仍未成功的条目调用 `OnSkipped`，然后结束当前套装。卡奖为仍有的候选写未选记录。`DisallowSkipping` 阻挡相应父页离开。终端能去地图、继续第二 Boss、推进幕或回到需恢复的事件，应以真正 room 后继为准。CLI 沿 native Offer 时交给同步器，正常战斗后备套装对剩余对象执行同一跳过动作。 |
| 点击满槽药水 | 普通满槽仍能点击，从 `PotionReward.OnSelect` 得 `TooFull` 返回 `false`，保留该条并可以弃药后重试。CLI 当前省略这次无取得的点击。Sozu 在满槽判定前 `NotAllowed`，奖励返回 `true`、消耗该条，但没有入槽或获得历史。原版商店同一 Sozu 拒绝购买属于另一路径，恢复商品与金币。 |

`AfterRewardTaken` 在固定原版有一个调用点而无模型覆盖。Hook 本身仍会等待基类回调并发 `InvokeExecutionFinished`。原版直接事件订阅可以定位至 `NPlayerHand.AfterCardsSelected`，作用是选择界面收尾。套装成功、图鉴已见、库存真的增加和父页完成分别使用各自的原生写入，Sozu 的 true 是用掉奖励但未取得新药水的实证。联机广播、LinkedRewardSet 和非普通组合的完整后继未由本表闭合。[基类信号与订阅者](../default-hooks/README.md) · [Sozu、满槽及原生短验证](../../action-permissions/callers/README.md)

## 已见状态与现行桥接

打开本机父奖励页时，原版 `NRewardsScreen._Ready` 对实际行调用 `Reward.MarkContentAsSeen`，PotionReward 与 RelicReward 会写当前进度的已见集合。`CardReward.MarkContentAsSeen` 为空，未打开的候选牌仍未见。打开或重掷子页时，`NCardRewardSelectionScreen.RefreshOptions → NCard.Create → Model` 按真正显示的本机牌写进度，前提是牌绑定 run 或 combat 且 `LocalContext.IsMine`。档案已开启图鉴、当前暂停入口可达时，领取前就可以查阅。遗物册和药剂实验室仍依各自的档案解锁条件显示。跳过只处理奖励归属和未选历史，已见仍保留。[暂停菜单入口](../../compendium/entry/README.md)

CLI 在普通战后套装和原生 `Offer` 的共同父页入口调用实际奖励的 `MarkContentAsSeen`，在卡奖请求发布前按原版条件 `MarkCardAsSeen`。已见集合沿用原生幂等写入，重复 `get_state` 回读缓存。`get_compendium` 原先就按三个已见集合的实际变化更新版本。旧轨迹保持已有状态，未连接的预设牌、目录、尚未公开的候选和非本机奖励均没有资格写入。[父页](../../../../../vendor/sts2-cli/src/Sts2Headless/AutoSpireRewards.cs) · [卡奖发布](../../../../../vendor/sts2-cli/src/Sts2Headless/Simulation/RunSimulator.CardSelector.cs) · [短原生检查](../../../../../vendor/sts2-cli/tests/Operations.Checks/NativeRewardSeenChecks.cs)

`Operations.Checks reward_seen` 在同一短局用一击结束已注入的普通怪战，读取默认发布的实际图鉴。随后使用原生自定义 Offer 和紧凑投影，验证已见的药水不增重复发现、未打开的卡奖遮蔽、实际卡页和原生重掷各推进图鉴版本、跳过不恢复遮蔽、重复观察保持版本、非本机父页和候选不登记。正控从真实档案已解锁且未见的物品与牌中取值。`reward_potion_capacity` 和 `reward_take` 同时通过。没有启动或走完新整局。

`NCardRewardSelectionScreen` 还按当前 `CardCreationResult.ModifyingRelics` 播放遗物图标闪现，最后牌面保留实际改动。这张审计只证明闪现来源与稳定后继的区别。每种过场、图层或动画速度的图标可读性和新的途中披露范围仍缺证。

## 实际奖励行的来源与文字

固定程序集有 7 个 `Reward` 子类。逐个检查所有方法体，90 个直接构造点分别创建金币（13）、卡奖（24）、药水（22）、遗物（26）、特殊单卡（3）和删牌（2）。其中包含存档还原、教学与 modifier 的入口。第七类 `LinkedRewardSet` 没有构造调用，普通存档的 `Reward.FromSerializable` 也没有相应分支。它的构造器是唯一写入 `Reward.ParentRewardSet` 的位置；奖励节点的类型判断只能显示已经拿到的对象。固定单人局的这些生成及恢复入口均未产生关联奖励组。[构造与引用清单](sources.tsv)

六类实物按钮都经 `NRewardButton.Reload` 取当前 `Reward.Description.GetFormattedText()`。金币奖励由来源区分普通或偷回。特殊单卡分别来自 `TheLanternKey.Fight`、`SwipePower.BeforeDeath` 与存档还原。偷牌怪死亡时把遭遇的自定义说明附给已取回的实际牌，读档保留该来源；普通特殊奖励在渲染时取这张牌的当前标题，包括升级后缀。未打开的普通卡奖只显示按钮说明，获得什么牌仍由打开后的实际网格决定。两种协议均将按钮文字绑定到当前奖励行。缺少所需翻译或格式错误时，这一行仍有原本的领取动作，文字留为未知。[按钮发布](../../../../../vendor/sts2-cli/src/Sts2Headless/AutoSpireRewards.cs) · [短战斗验证](../../../../../vendor/sts2-cli/tests/Operations.Checks/NativeRewardRowTextChecks.cs) · 模型冷读（`tests/schema/reward-row-text.mjs`）

同一场偷牌怪短战斗产生两张外观相同的升级打击。普通模式分别显示添加打击与取回失牌，紧凑中文分别显示“将打击+加入你的牌组。”与“取回你被偷走的牌。”。相同实况另有 17 金币的偷回标签。修改缺失、空白或损坏的本地化项后，通用单卡文案、归还提示与合法动作分别核对。未揭开奖励候选的实例身份不进入父页。

## 卡奖父页的图标

`NRewardButton.Reload → Reward.CreateIcon → CardReward.IconPath` 在已生成的奖励套装建立按钮时选择纹理。固定 PCK 中三张图均为 128×128 的叠牌图形，灰色为 `standard`，蓝绿色为 `uncommon`，金色为 `rare`。按钮图形只表达这一外观变体。实际牌名、牌面、候选数量和顺序由打开后的卡奖子页显示。

原版 getter 先查 `Options.Source == Encounter` 且 `Options.RarityOdds == BossEncounter`，命中时直接取金色纹理。White Star 在精英战后的追加卡奖就使用此配置。其余入口以 `Options.TryGetSingleRarityInPool()` 判断原选项池是否只有一种稀有度，再按已有首张候选的稀有度选择金色或蓝绿色，其他情况取灰色。Glass Eye 分别给出两份普通、两份罕见和一份稀有选项池。Colorful Philosophers 在已有多个解锁角色池时并排给出三个不同稀有度的池。The Future of Potions 以已选药水筛稀有度和牌型，Crystal Sphere 的实际卡奖由对应稀有度筛选。手工指定候选的构造器将 `Options.CardPools` 留空，教学首 Boss 及手工稀有候选仍可显示灰色。[24 个卡奖构造点](sources.tsv)

单一稀有度分支枚举当前 `AllCards` 并执行已有筛选条件，沿用原生的池缓存。该分支会物化全池列表，有筛选时会再物化一个过滤后的列表。已审常规筛选只读牌池元数据。Getter 不会通过解锁规则重建候选，不调用卡牌工厂或发现写入，也不取用奖励 RNG 或 Crystal Sphere 提供的 RNG 覆盖。原生卡奖 `REROLL` 改写子页的候选，Skip 和领取相邻条目后原页保留尚存按钮。即使回到父页时直接重读 getter 会得到另一种颜色，尚存按钮仍保留建立时的纹理。

CLI 只在固定版、本机普通单人、已填充的父页卡奖上读取这个 getter，并按本次奖励页及奖励实例保留当时的图标。普通和紧凑协议都在相应行发布 `icon_variant`。旧帧、陌生的图标路径、读取失败和范围外来源均降级为 `not_provided`。读取失败的奖励仍可照常领取。联机、运行修饰器和关联奖励组尚未覆盖。[父页发布](../../../../../vendor/sts2-cli/src/Sts2Headless/AutoSpireRewards.cs) · 模型绑定（`src/schema/cli-observation.mjs`）

`Operations.Checks reward_card_icons` 用同一短局的原生 Glass Eye 页和定向自定义奖励验证颜色、重复读取、重掷后跳过、相邻领取及可选图标读取失败。双协议回读验证旧帧保留缺席，父页未提前发布卡牌候选。局部预热后各测 512 次 getter，Boss 分支平均约 0.021 µs 和 128 B，未筛选的普通分支约 0.367 µs 和 1,104 B，按稀有度筛选的分支约 1.194 µs 和 1,608 B。测量范围限于 getter。重复读取已有页未再执行筛选，也未推进随机流。原生专项通过 `AUTOSPIRE_CARD_REWARD_ICON_CAPTURE` 保存夹具，历史模型专项通过 `AUTOSPIRE_CARD_REWARD_ICON_FIXTURE` 冷读同一文件。[原生专项](../../../../../vendor/sts2-cli/tests/Operations.Checks/NativeCardRewardIconChecks.cs) · 模型冷读（`tests/schema/card-reward-icons.mjs`）

## 复算

用同一 `RuleSites.dll <固定原版 DLL> --reward-sources` 生成 TSV，按字节与 [sources.tsv](sources.tsv) 比较。该入口按实际继承、完整被调用方法和 IL 偏移记录奖励构造、关联类型检查、父组赋值和特殊文字来源。

用[规则提取器](../extractor/Program.cs)读取固定 DLL，并从 `hookCallers` 按六个完整方法名筛选，IL 转四位十六进制，与 `kind=caller` 的签名、偏移、目标逐行双向比对。用[虚槽覆盖表](../activation/overrides.tsv) 的 `hooks` 列筛选相同入口，与 `kind=override` 的签名和基类槽比对。结果按本页六个阶段依次为调用 `1/1/1/2/2/1` 和覆盖 `1/9/2/10/2/0`。完整 MVID 和 SHA-256 同本页。无需重跑完整游戏。[激活索引的复算命令](../activation/README.md#覆盖差异与复验)

## 领取之前查看实际药水

`NRewardButton.OnFocus` 取当前按钮的奖励实例，`PotionReward.ExtraHoverTips` 转交这瓶药水的原生主说明及附加条目。容量不足时仍可查看。CLI 在已呈现的本机单人常规父奖励页从实际瓶读取，保持入槽前的所有者状态，复用标题与分离的格式化变量。按原生顺序去重的提示随该奖励引用发布。恢复诊断帧只保留已确认的奖励与动作，后续正常页再提供查阅。密封卡奖没有药水提示或隐藏候选。

一次真实满槽奖励页同时提供两瓶同定义 Fire Potion，原生说明分别为 13 和 37 点伤害，另有 Cunning Potion 的 Shiv+ 和 Energy Potion 的本机能量图标。普通和紧凑模式都保留这些差别。损坏标题或正文时，仍能读回另一字段及有效的附加项。读取前后库存、已见和 RNG 相同。历史模型专项通过 `AUTOSPIRE_POTION_REWARD_HOVER_FIXTURE` 读回同一批帧，保存在 `.local/bridge-20261118/native-observation/potion-reward-hover/fixture.json`。[原生检查](../../../../../vendor/sts2-cli/tests/Operations.Checks/NativePotionRewardHoverChecks.cs) · 冷读模型输入（`tests/schema/reward-row-text.mjs`）
