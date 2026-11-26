# 23 个附加 Mock 类型操作数

固定 Steam build `24724944` 原版的 SHA-256 为 `9cb4f1ad8c9f284aa8fec3122ffd6d780bbf543d875c817abdd12ff63fbf12b4`，MVID 为 `57785517-0b16-42b9-8b36-bad6fb28384b`。总账原列的 23 个 `011-MOCK-USE-OPEN` 位置包括 13 次测试牌池构造、8 处测试遭遇枚举或生成、1 处药水目录构成、1 处已有能力的卡牌查找。表中 `explained` 指具体操作和已核的局内边界有原版证据。分母不含已归档的注册 token。 [完整操作数键](sites.tsv) · [原版附加索引](../../extra-index.json)

## 真实角色、跨池和测试牌

`ModelDb.AllCharacters` 明确列 Ironclad、Silent、Regent、Necrobinder、Defect。常规选人按钮从此枚举构造，`UnlockState.Characters` 只从同一列表中剔除尚未揭示第一 epoch 的角色。`UnlockState.CharacterCardPools`、已解锁牌池与起始牌从该角色集合派生。无论解锁多少，Deprived 都不会进入其中。广义 `ModelDb.AllCards` 合并这五个角色牌池、Colorless、Curse、Deprecated、Event、Quest、Status、Token 七个共享池和五套起始牌。DeprivedCardPool 不在其中，普通 `NCardLibraryGrid` 的定义及牌池枚举也没有七种 Mock 牌。

这七个具体类型在测试池生成 13 个变体。Attack、Skill、Power 各有 Common／Uncommon／Rare，另有 Curse、Quest、Status 和 Common 的回合末手牌记录牌各一个。每次 `MockCard<T>` 从注册的 canonical 克隆，写入所需稀有度并标记为测试 canonical。`RunState.CreateForTest@0022` 在未传玩家列表时创建 Deprived，该角色的 `IsPlayable` 固定为 false。Deprived 的 CardPool getter 默认返回 DeprivedCardPool，可显式调用 `SetMockCardPool` 替换为手工注入成员。MockCardModel 的 Pool getter 也允许已有对象查回同一池。

普通奖励、商店与战斗生成使用实际角色的已解锁池或明确共享池。染色／跨角色扩展也有独立的有限来源。Prismatic Gem 并入 `UnlockState.CharacterCardPools`，Kaleidoscope 从已解锁的其他角色池取样，Colorful Philosophers 写死上述五个角色池，Orobas 依已解锁的角色给 Sea Glass 绑定，Dingy Rug 只加 Colorless。旧档、具体给予和变形还各有条件。普通随机变形读现有卡自己的池或 Colorless，遇到已经注入的 Mock 对象可以读取其测试池。Curse／Quest／Status 的名义稀有度也不会把测试变体自动加入生产共享池。现有具名事件、遗物、怪物生成与拷贝链中没有上述七牌新的正常首入点。固定版 `CardFactory.CreateForMerchant` 的按牌类实现禁止 Deprived，Scroll Boxes 与 Large Capsule 的替代入口另要求 TestMode 且确为 Deprived。 [原生逐牌与候选源](../../run-generation/card-sources/README.md) · [TestMode 的附加门](../../test-mode/README.md)

## 会被枚举的测试药水

`ModelDb.AllSharedPotionPools@0021` 确实包括 MockPotionPool。其 0000 处把 `MockDiscardAndAddShivsPotion` 放入单元素目录。基类池的 `GetUnlockedPotions` 原样返回成员，因此 `ModelDb.AllPotions` 和 `UnlockState.Potions` 都能命中它。普通战内外随机药水由 `PotionFactory.GetPotionOptions` 从实际角色池叠加 `SharedPotionPool` 取样，滚 Common／Uncommon／Rare，对普通药水工厂没有该测试池，且指定的 Mock 药水稀有度为 None。Wellspring、Endless Conveyor 的随机发药同样显式合并实际角色与 SharedPotionPool，Potion Lab 的各组只加载 Common、Uncommon、Rare 及 Event／Token。即使档案拥有该 Mock ID，None 仍不会变成图鉴格子。

真实的账户统计读法不同。`NGeneralStatsGrid.LoadStats@04bf` 将 `ModelDb.AllPotions.Count()` 代入当前语言 `ENTRY_POTION.bottom`，固定版英文和简中正文都显示这个计数。该目录项因此计入账户屏幕的汇总值。它不会据此成为实际药槽、玩家可查的药水图鉴条目或随机奖励。开发入口 `PotionConsoleCmd.Process` 同样直接从 AllPotions 匹配 ID 并调用 `PotionCmd.TryToProcure`。在控制台可用、运行中、药槽有位且 Hook 许可的条件下，具体对象可通过这条非普通流程得到。 [账户药水文案](../../../../../vendor/sts2-cli/localization_eng/stats_screen.json#L20) · [A 药水图鉴组](../../../../../vendor/sts2-cli/src/Sts2Headless/AutoSpireCompendiumInventory.cs)

## 遭遇目录与实际战斗

三种 Mock 遭遇的六条 getter／生成引用共享有限来源。各 `AllPossibleMonsters` 返回各自 canonical 怪物的单元素定义，只说明 supplied encounter 里有什么。`GenerateMonsters` 各克隆一个真正战斗实例。MockPlatingEncounter 还将同一可变实例 cast 成具体类型并写入该遭遇的 `PlatingAmount`，默认 1。随后该怪物的 `AfterAddedToRoom` 以此值申请真正的 PlatingPower。三条 Plating 生成操作数指向一次构造和配置。

原版四幕的遭遇池、具名事件战、终章以及事件遭遇目录的 88 个候选没有这三种 Mock 遭遇。已核特殊路径包括 Battleworn Dummy 的三个分支、Fake Merchant、Dense Vegetation、Punch-Off、Mysterious Knight 与 Architect。MockEventModel 的转发只传未绑定的泛型 T，默认两个按钮仅设置测试选项编号。无法据此多得一个普通事件候选。Bestiary 取实际幕的 AllEncounters 和固定 EventEncounters，应与这些根一起判断。普通统计的怪物总数用 `ModelDb.Monsters`，该聚合从相同原生幕和实际事件遭遇读取候选。

与药水一样，登记仍有实际调试用途。开发 `FightConsoleCmd.GetArgumentCompletions` 使用 `ModelDb.AllEncounters`，所以不提示这三个 ID。它的 Process 按明确给定 ID 直接调用 `ModelDb.GetById<EncounterModel>`，克隆并交 `RunManager.EnterRoomDebug`。这条方法接受已给定的实际 Encounter 实例。直接传入测试遭遇也能触发真正生成。旧档和其他按注册 ID 重建对象另有入口。 [幕和遭遇范围](../../run-generation/README.md) · [Bestiary 原生来源](../../compendium/bestiary/README.md)

## 临时力量能力上的卡牌查找

`MockTemporaryStrengthLossPower.get_OriginModel@0000` 只响应该已提供能力对象的 source getter。原版 `TemporaryStrengthPower.get_Title@0001` 和 `get_ExtraHoverTips@000b` 经同一虚调用取 source。Mock 覆写返回 canonical MockSkillCard，用来关联标题和悬停，不调用牌工厂或入牌组。具体 Mock Power 另在通用能力定义目录登记，已检查的具名原版操作数只有注册 token，没有普通卡牌或遗物明确施加它的入口。测试可以传入注册的能力实例。本项语义在标题和提示调用处已有证据，未从登记推导普通跨对象动态配置全部不可达。

## 复算

用[现有 NativeExtra 提取器](../../README.md#重建)从同一 DLL 生成 extras.json，按 `symbol/compact(caller)@offset` 与操作码定位。上游原版池工具可独立复查四幕、事件根和特殊遭遇。当前总账的非注册操作数与本表可双向核对。范围外包括外部存档文本、任意反射或注入配置，以及模组和测试调用者的组合。本次没有运行游戏或解包资源。

```sh
diff -u \
  <(awk -F '\t' '$1 == "reference-extra-operand" && $4 != "011-REG-TOKEN" { print $2 "\t" $5 }' ../../rule-ledger/members.tsv | sort) \
  <(tail -n +2 sites.tsv | cut -f1,2 | sort)
```
