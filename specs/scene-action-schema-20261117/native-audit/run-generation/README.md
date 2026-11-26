# 常规局的地图、房间与遭遇生成

核对对象为 Steam build `24724944`、原版单人常规局、无运行 modifiers、A0–A10。原版程序集 SHA-256 为 `9cb4f1ad8c9f284aa8fec3122ffd6d780bbf543d875c817abdd12ff63fbf12b4`，MVID 为 `57785517-0b16-42b9-8b36-bad6fb28384b`。这里记录从原版入口可达的候选及共同条件。按种子搜索到一个局面、某候选在每个档案中均可出现、候选身份何时为玩家所知，是三种独立判断。

[成员表](members.tsv)逐项登记 4 个幕定义、88 个遭遇、58 个普通或终章事件、8 个古神。遭遇的房间类型、弱怪标记与排重标签从实际 getter 读取；事件另登记原始幕池、解锁 epoch 和生效的 `IsAllowed` 实现。标记属于静态生成证据，游戏中由下述条件决定是否进入该候选。

## 从开局到地图

1. `StartRunLobby.BeginRunLocally` 用 seed 的 `act_selection` Rng 调用 `ActModel.GetRandomList`。幕位 0 选 Overgrowth 或 Underdocks，幕位 1、2 为 Hive、Glory。Underdocks 需要揭示 `UnderdocksEpoch`。单人已解锁但未在档案中发现的非默认幕优先，启动配置显式指定的 `Act1` 还能覆盖随机的首幕。标准局夹紧角色的可用进阶。现有 CLI 的 `legacy_default`、`standard_unlocked` 分别支持旧默认幕池和全解锁、全发现抽取。`native_profile` 另从初始档案取当前角色的解锁、进阶与发现。选幕和房间生成已对照原版；教学面板和最初的交互阻挡仍有缺口。 [CLI 新局入口](../../../../vendor/sts2-cli/src/Sts2Headless/RunSimulator.cs) · [开局证据](../../../../issues/schema-011.md)
2. `RunManager.GenerateRooms` 在地图进入前以 UpFront Rng 为本局各幕生成队列。后续每幕先分到尚未分配的共享古神随机子集，再从该幕本身已解锁古神与子集的并集中选一位。达成 `DarvEpoch` 后，唯一共享成员 Darv 最多分给一幕，也可能不分给任何一幕。两种首幕共用 Neow 与 `NeowEpoch`；Hive 的 Orobas 额外受 `OrobasEpoch` 控制；Glory 的三个专属古神没有这一层过滤。
3. `RunManager.EnterAct` 大体先清理旧房间，选幕、重置问号概率并生成地图。开局若 `StartedWithNeow` 为真则自动进入起点古神，否则把首幕起点改为怪物并先打开地图。后续幕先到地图，后由玩家前往古神起点。存档读取使用保存的幕列表、房间队列和访问进度；有保存地图时用 `SavedActMap`，仍运行 late 与 after 钩子。
4. 标准地图使用独立 `act_{n}_map` Rng，宽度 7。单人幕房间数依次是 15、15、14、13。行号从 0 算，起点古神为行 0，行 1 固定怪物，进入 Boss 前一行固定休息，标准宝箱在 `GetRowCount()-7`。余量按休息、商店、精英、问号分配，未分配者成为怪物。普通随机放置禁止行 6 前的精英、休息，以及末三行的随机休息；固定末行是有意例外。相邻父子和同一父节点的兄弟还有分类型限制。连线在类型分配后经 pruning、修复、居中与拉直。玩家实际行动按可达连线和已公开的出发条件，飞靴等行进权限另在 `MapTravel` 生效。 [地图覆盖证据](../../../../issues/bridge-006.md)

## 全部幕池遭遇

| 幕 | 弱怪候选 | 常规候选 | 精英候选 | Boss 候选 | 弱怪先入队的次数 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Overgrowth | 4 | 12 | 3 | 3 | 3 |
| Underdocks | 4 | 10 | 3 | 3 | 3 |
| Hive | 4 | 10 | 3 | 3 | 2 |
| Glory | 3 | 9 | 3 | 3 | 2 |

80 个不同的幕内遭遇都由 `ActModel.GenerateRooms` 的四个分支解释。普通怪用同一条队列先写入弱怪，再写入常规怪。精英用独立队列，预取 15 次。两类按等权 grab bag 抽取并移除，袋空才重填。每次优先选与上一项不同且无交集标签的遭遇，无合格候选时回退到整袋抽取。弱怪切换到常规怪时也会与同一队列的上一项比较标签。因此标签不是硬禁止条件，弱怪也不是地图上的固定楼层。Hive 的 `BowlbugsWeak` 和 `BowlbugsNormal` 同为 `Workers`，属于不同袋但在交界处仍受比较。固定怪和掷出怪物的问号消费同一个普通计数，精英不推进这个计数；房间嵌套与预完成存档也不重复计数。遭遇开始时其构成由总楼层、运行 seed 与遭遇 ID 派生的独立 Rng 生成，故遭遇名的静态成员闭合不等于每种怪物组合或意图已验收。

Boss 先均匀抽取，标准局随后按 `BossDiscoveryOrder` 选择第一个档案尚未见过的 Boss，发现顺序已写入各幕行。Overgrowth 初次运行还有 7 条普通怪、2 条精英和 2 条事件的固定前缀，都是生成后交换或补入。其余三个幕的 `ApplyActDiscoveryOrderModifications` 为空。A10 只为末幕生成第二 Boss，抽取排除最终选定的第一 Boss。标准地图有相应独立节点，`RoomSet.NextBossEncounter` 在第一 Boss 已访问后才取第二个。两个 Boss 的读档兼容分支会重抽已废弃的 Boss，并避开另一个。奖励页 `NRewardsScreen.OnProceedButtonPressed` 在实际有第二节点且当前是第一 Boss 节点时返回地图，否则经 `ActChangeSynchronizer` 进入下一幕或终章。`CombatManager.EndCombat` 同样按是否有第二节点判断哪一次最终 Boss 胜利设置 WinTime。

反例：同样的 Overgrowth、seed 和进阶，所有 Boss 已见过的档案走随机抽取；尚未见过 Vantom 的档案改为 Vantom。全解锁的 headless 开局无法复原这个覆盖分支。第一个问号若掷为 Monster，也能提前消耗原本以为要留到某固定楼层的弱怪。

## 问号、事件与覆盖规则

地图点类型与实际房间类型在 `RunManager.EnterMapPointInternal` 才绑定。固定类型直接路由到对应房间，古神单独取幕内古神，问号走 `UnknownMapPointOdds.Roll`。首局头两个问号强制事件、第三个强制怪物，并早于一般几率和 Hook。通常问号从事件、怪物、宝箱、商店选取，精英初始权重为负；原生按剩余概率给事件，已抽出的非事件回到基线，其他可选非事件权重递增。上一个地点含商店，或所有直接子节点皆为商店时排除商店。这个黑名单针对实际房间历史，不能由问号图标本身恢复。

事件队列由幕池与共享池合并并按事件 epoch 剔除未解锁成员后随机排列。进入时用当前局状态执行 `IsAllowed`，并检查跨幕已访 ID。遍历一圈仍无合格者时重新落回原队列位置，原版会记警告并继续；这里既不能保证未重复，也不能保证回退时仍满足 `IsAllowed`。选中之后还会运行 `Hook.ModifyNextEvent`，再登记最终 ID。因此 `IsAllowed` 和已访条件定义正常候选过滤，不能用它们重新推断已经实际发布的事件。终章 The Architect 从最后一幕结束直接进入，不参与随机事件队列。

58 项事件中，22 项继承恒真的基类谓词，36 项覆写已逐个读取并列于[事件候选条件](event-gates.tsv)。Event1、Event2、Event3 三个 epoch 分别解锁 Trash Heap、Reflections、Colorful Philosophers。以 Luminous Choir 为例，队列筛选要满足规范实例的 149 金与袋内有可用遗物，进入事件后才随机降低实际价格，因此不能用购买页面的最终价格逆推较早的候选资格。War Historian Repy 的正常谓词恒假，提供了 Hook 替代规则和普通池出队不同的反例。

原生覆写能改变上述地图和候选：

| 入口 | 可在本范围生效的覆写 | 具体差别 |
| --- | --- | --- |
| `ModifyGeneratedMap` | Golden Compass、Spoils Map | 第二幕用两条不同入口替换标准图。Tezcatara 的礼物 Golden Compass 在获得时重建当前图为黄金单线。第一幕 The Legends Were True 获得的 Spoils Map 指定第二幕，把多条路径集中到一个宝箱。 |
| `ModifyGeneratedMapLate`、`AfterMapGenerated` | Fur Coat、Spoils Map | Fur Coat 在目标幕恢复或重新选若干怪物／精英坐标，附任务并在对应战斗把敌人 HP 降为 1。Spoils Map 在载入的图上重找宝箱，再给该格附任务。房间基本类型可能相同，但公开地图及房内结果有差别。 |
| `ModifyUnknownMapPointRoomTypes` | Juzu Bracelet、Golden Compass、Lantern Key | 手环移除 Monster；有效幕的罗盘限定 Event；第三幕 Lantern Key 限定 Event。首局固定问号分支早于这些修饰。 |
| `ModifyNextEvent` | Lantern Key | 第三幕强制取 War Historian Repy，覆写已过滤的队列项；War Historian Repy 还能检查玩家是否已带钥匙。 |
| `BeforeRoomEntered` | Dowsing | 牌组中的任务卡只统计根房间，按当前节点是 Unknown 判断而不按该点最终房间类型，五次后变为 Abundance。 |
| `ModifyOddsIncreaseForUnrolledRoomType` | Deadly Events | 属于范围外的运行 modifier。地图替换的 Big Game Hunter 也范围外。 |

以上 Hook 声明与虚调用方可从[原生规则登记](../rule-ledger/members.tsv)按方法名反查。地图换形与挂钩是生成例外，实际事件选项和购售、休息动作仍需以进入当步的原生发表为准。

地图改写可以共同生效。第一幕保留 Spoils Map，第二幕遇到 Tezcatara 并选择 Golden Compass 时，`RunState.IterateHookListeners` 先遍历牌组、再遍历未熔化的遗物。早阶段的地图对象依次被 Spoils Map、Golden Compass 替换，最终保留黄金路线。随后 Spoils Map 的 late Hook 在这个最终图找第一处宝箱，after Hook 才挂任务。两种替换图自身都不构造第二 Boss 节点，但上述常规来源都发生在第二幕，不能据此推断第三幕 A10 被移除。

原版 `NNormalMapPoint.RefreshMarkedIconVisibility` 只用 `Point.Quests.Count > 0` 表示公开任务图标，首次构建和 `NodeMarkedChanged` 后更新。Glory 的 Nonupeipe 能给 Fur Coat，生成后原地标记怪物或精英点，所以待访图标可以在同一地图和拓扑中变化。历史里的 Fur Coat 记录是战后才有，不能恢复决策时已见的图标。原生显示支持的是有无任务标记，任务数量和底层模型属于额外信息。

### 古神起点的公开图标

`RunManager.GenerateMap` 每次取当前幕，`NMapScreen.SetMap` 只在这张图的 `StartingMapPoint.PointType` 为 Ancient 时构造 `NAncientMapPoint`。组件的 `_Ready` 直接把当前幕 `Ancient.MapIcon` 和轮廓放进画面，`MapIconPath` 取同一实际对象的 `Id.Entry`。未到幕的古神虽已分配在内部队列中，地图入口只取当前幕。首局未解锁 Neow 时，新鲜地图在显示前把起点改为 Monster。尚未生成地图时的 `NullActMap` 只有未分配的替代起点。读档时 `RoomSet.FromSave` 恢复 AncientId，`SavedActMap` 恢复存档起点种类，显示仍以实际重建的当前幕地图为准。未知旧 ID 可落入 `DeprecatedAncientEvent`，不属于已核实的八图标。

未访起点的鼠标与手柄焦点改变缩放或颜色。文字来自基类的历史 hover，只给已走过且当前所在格以外的历史点，`NMapPointHistoryHoverTip._Ready` 以实际已入事件的 `Title` 填入房间行。未进入时可认出图标，具体文字此时尚未作为该点的提示发布。

定点解码了 8 张主图，共 165,794 B 的 CTEX，各有一张 278×278 WebP。原版场景的 Icon 为 208×208 的等比框，Outline 在主图背后。所有全不透明的源像素均为白色，节点用 `StsColors.pathDotTraveled` 等非零深色调制，差别表现为可见轮廓。统一放在 208×208 框时，任意一对至少有 2,083 个位置满足一方四个参与采样的 texel 全不透明、另一方全透明，上界为 8,657。同法在 198 与 218 逻辑像素下复核，各对分别至少保留 1,869 与 2,341 个位置。计数基于原版主图层的实际像素与保守取样范围，场景文本另外证明轮廓的层级。[八图标及配对计数](ancient-icons.json)

由此可在已发布当前幕地图的实际古神起点，以八个已核实的 `EVENT.*` 定义身份表示公开图标。模型输入应记录这一来源为图标，历史文字继续以实际可查的进入记录为源。当前地图缺失、起点类型改变或素材未获证实时应省略身份。运行 `python ancient_icons.py <原版PCK>` 可重算 [JSON 证据](ancient-icons.json)，需要启用 WebP 的 Pillow。脚本只读固定目录、一个小场景、八份导入元数据和八张主图，输出计数而不导出游戏图像。 [定点核对入口](ancient_icons.py)

## 普通房间后继

- **商店**由 `MerchantRoom.Enter` 为本地玩家建立 `MerchantInventory.CreateForNormalMerchant` 库存。已知候选购买或移除付费，离场时库存的跳过项进入历史。Fake Merchant 使用自己构建的假遗物货架，另可通过实际持有的 Foul Potion 引发战斗，不能沿普通商店库存推导。
- **休息处**由 `RestSiteSynchronizer.BeginRestSite` 从 `RestSiteOption.Generate` 生成当步选项。实际选择经 `OnSelect`，返回 false 时保持可选，成功后记录历史并按 `ShouldDisableRemainingRestSiteOptions` 清空或只移除该选项。离开时调用同步器边界。可继续选择的遗物覆写会改变普通一次行动的判断。 [房间保真回归](../../../../issues/bridge-004.md)
- **宝箱**进入时可先生成潜在遗物，`NTreasureRoom.OpenChest` 才发普通／额外奖励并显示遗物。打开后选取与 Skip 的输入各自进入 `TreasureRoomRelicSynchronizer`，选择完成后再回地图。仅凭房间已生成候选不能提前公开宝箱内容。 [宝箱保真回归](../../../../issues/bridge-002.md)
- **普通战斗与终局**从 `CombatManager` 的胜利事件进入对应奖励或房间出口。原版 `CreatureCmd.Kill` 等待死亡处理并确认所有玩家死亡才走败北；战斗检查冲过了复活、奖励及等待边界时不能从零 HP 推定结束。RunManager 另有主动弃局标记和终章胜利入口，二者也使用清理用死亡。 [结束原因的采集回归](../../../../issues/bridge-010.md)

## 事件遭遇与终局

| 入口 | 原生选择和例外 | 后继 |
| --- | --- | --- |
| Battleworn Dummy | 三个 Setting 各选 V1、V2、V3。三种都是事件房间内另开真实战斗。 | 返回原事件。用尽回合的挑战失败仍存活，没有对应成功奖励。成功时 V1 提供随机已解锁药水，V2 升级最多两张合格牌，V3 提供随机遗物。 |
| Dense Vegetation | 单人可进入，Fight 才另开战斗；Trudge On 是独立结果。 | Fight 战斗完成不恢复原事件，从奖励／继续回地图。 |
| Fake Merchant | 至少第二幕且单人，拥有 100 金或 Foul Potion 时才进普通候选。开启时抽六件假遗物。 | 购买使用实际在售货位；在此使用 Foul Potion 会引发战斗。战斗的战利品取关联的地毯和仍在售假遗物，战后不恢复商店页面。 |
| Punch Off | 总楼层至少 6；Nab 与 Fight 独立。 | Nab 立即加入诅咒并有定制遗物奖励；Fight 另开战斗并加入遗物与药水奖励，战后不恢复原事件。 |
| The Lantern Key | Return the Key 直接得金。Keep The Key 的下一页才发布 Fight。 | 战斗奖励携带特殊 Lantern Key，战后不恢复原事件。 |
| The Architect | 最后一场 Boss 后由 `RunManager.EnterNextAct` 直接进终章，`CanonicalEncounter` 仅构建对白场景的角色摆设。没有可提交的普通战斗。 | 各句由终章选项前进，最终调用 `RunManager.WinRun`。它先发确认的 victory，再执行玩家死亡清理；不能据清理时 HP 误判为败北。 |

所以登记表的六个关联事件入口含五个实战事件、七个真实事件战斗，以及一个仅用于终章场景布置的遭遇。事件战斗经 `EventModel.EnterCombatWithoutExitingEvent` 等待自带房间，成为房间栈子项；`RunManager.EnterRoomInternal` 只给根房间记该幕访问。恢复原事件时读取实际预完成房间和 `ShouldResumeParentEventAfterCombat`。Boss 的胜利跨幕／第二 Boss／终章分流与玩家死亡、主动弃局是各自原生出口。尤其 Battleworn Dummy 的挑战失败不等同游戏结束。 [终局与原生命令验证](../../../../issues/bridge-010.md)

## Scroll Boxes 整包确认前的药水

固定版自然创建的单人常规局，在 Scroll Boxes 整包确认前药水槽全空。直接类型和泛型调用点可把取得链收敛到第一幕 Neow，再沿开局与保存边界复核：

- `Neow.get_PositiveOptions @ IL_00fc` 的 `RelicOption<ScrollBoxes>` 是实际取得入口。另一个外部具体引用是 `EventRelicPool.GenerateAllRelics @ IL_03eb` 的目录项。Scroll Boxes 属于 Ancient 稀有度，普通遗物工厂从共享池与角色池取 Common、Uncommon、Rare 或 Shop，`UnlockState.Relics` 的汇总用于图鉴与查阅。后续七位古神的礼物来源和普通遗物抽取都没有这个候选。 [整包调用索引](../selectors/members.tsv)
- `Player.CreateForNewRun` 给三格药水槽，五个常规角色都继承空 `StartingPotions`。这五套牌组实际使用的 19 个卡牌定义均未覆写 `AfterCreated`，五件起始遗物的启动效果及进 Neow 时可生效的 Hook 均无发药。开局已解锁 Neow 时 `EnterAct(0)` 自动先进 Neow；未解锁时该起点是怪物。Neow 的常规礼物是单次选择；同页 Lost Coffer 的药水奖励及 Phial Holster 的发药均在各自实际领取后触发。
- 选择 Scroll Boxes 时，`AncientEventModel.RelicOption` 等待 `RelicCmd.Obtain` 执行 `ScrollBoxes.AfterObtained`，完成后才进入古神结束页。Scroll Boxes 生成牌组候选后立即等待 `CardSelectCmd.FromChooseABundleScreen @ IL_0082`，确认后才逐张加进牌组。领遗物时的 UI 监听、候选生成和此前的礼物展示均不发药。
- 进入房间前的正常存档仍处在上述空药水阶段；`EventRoom.OnEventStateChanged` 等待古神事件完成才保存预完成房间，所以未确认的整包回调不会成为正常续玩点。`Player.FromSerializable` 恢复已保存的药水和遗物，已领遗物的 `AfterObtained` 不重放。来源未获证实的外部旧档和调试注入可能预装药水，后续仍能新开整包需要额外的取得入口或未完成的 Neow 状态，不能由存档可读推导其自然可达性。

## 复验与剩余范围

按[来源索引](../README.md)先生成 `native-pool-roots.json`。用 .NET SDK 构建本目录 `RunGeneration.csproj`，传入同一 `-p:CecilDll=/本机路径/Mono.Cecil.dll`。用 .NET 9 运行 `RunGeneration.dll <原版DLL> <native-pool-roots.json>` 保存 stdout，再运行 `node verify.mjs <新生成的 TSV>`。检查成员双向差、各类别分母，并将手工审核的 36 个事件覆写条件与 IL 成员集合求差。提取器会拒绝不匹配的原版哈希和池索引 MVID。该批只读取程序集与已有池索引。

本批闭合 80 项地图战斗与 8 项事件相关遭遇的入口分类，逐项登记了所有普通／终章事件和古神的结构候选，并审核了普通事件出队时的状态过滤。所有古神礼物组合、地图钩子的运行时联合作用、具体遭遇内可战斗的构成与后继，以及完整的初次档案教程仍需分支证据。静态成员一一匹配不能证明这些路径的完整动态覆盖。
