# 暂停菜单怪物图鉴

本页保留原版行为与当时的验证记录。相关展示桥接及专项入口已退役。

固定原版 Steam 24724944 的程序集 SHA-256 为 `9cb4f1ad8c9f284aa8fec3122ffd6d780bbf543d875c817abdd12ff63fbf12b4`。以下只覆盖单人局中从暂停菜单进入图鉴所能查到的内容。

## 入口与分组

- `NPauseMenu.OnCompendiumButtonPressed` 用本局 `IRunState` 初始化 `NCompendiumSubmenu` 并挂到暂停子菜单栈。固定构建的 `NGame.IsReleaseGame()` 返回 true。`NPauseMenu` 的图鉴按钮因此还须 `SaveManager.IsCompendiumAvailable()`，即真实档案已经有一次结束的运行。到达 `NCompendiumSubmenu.OnSubmenuOpened` 后，Bestiary 按钮另检查 `NBestiary.CanBeShown()`，要求 `DiscoveredActs.Count > 0` 且至少一条 `EnemyStats.TotalWins > 0`。事件、怪物遭遇或赢过一场的证据无法替代缺失的外层门。
- `NBestiary.CreateEntries → AddAct` 依 `ModelDb.Acts` 顺序只遍历已发现幕。按本幕 `AllEncounters` 和其 `AllPossibleMonsters` 探索定义集合，第一次见到同一 ModelId 时确定其代表遭遇和分类，并检查 `ShouldShowInCompendium`。Hive 另有一个按实际 encounter 独立登记的 Decimillipede。Events 由 `ModelDb.EventEncounters` 构成，拥有自己的去重集合。各组先按原生 `RoomType`，Boss 再按本地化遭遇标题，最后按条目原生标题使用当前文化排序。
- 普通怪物需要该 `EnemyStats.TotalWins > 0`。Hive 的 Decimillipede 使用 `EncounterStats.TotalWins > 0`。败战记录和同名的其他对象都不揭晓条目。原版 `NBestiaryEntry._Ready` 对未揭晓行禁用控件并显示 `UNSEEN.monsterName`。发布只保留这个匿名占位，不带 ID、颜色级别、动作或代表遭遇。不会读出未发现幕的组。已揭晓行的编号使用原生怪物定义或真正遇敌入口的定义。米白、紫、红的三个侧栏层级分别对应 `normal`、`elite`、`boss`。

原版程序集的定点 IL 核对覆盖 98 个 `get_AllPossibleMonsters`、5 个 `GenerateAllEncounters` 和 2 个 `get_ShouldShowInCompendium` 方法体，用以对照固定定义遍历。候选枚举中没有直接选择随机遭遇。额外串接的 `BowlbugsWeak.Bugs` 也是已定义候选，真正抽取发生于另一条 `GenerateMonsters` 路径。投影不调用后者。

## 公开标签与账户边界

`NBestiary.RefreshStatisticsText` 与 `DisplayCharacterData` 会访问档案的全局及逐角色胜负、胜率、角色评价文案。训练观察只用上述胜局门解锁当前条目。原生统计页不会进入模型观察。固定程序集两个现有记录的 `IncrementWin` 调用都在 `ProgressSaveManager.UpdateAfterCombatWon`，其初次胜利分支也可直接插入记录。原生正常写入不减少这些赢过的记录，新档案或读档替换 progress。共用查询以账户及进度身份和已赢条目数确定变化。已可见条目的正胜场次数继续增加不会改变其可见性。

已揭晓的 Test Subject 使用实际原生标题 `Test Subject #C{Count}`，其中格式化变量取 `TestSubjectKills + 8`。只读出此页玩家看到的整个标题，原始计数不单独发布。其唯一代表遭遇 `TEST_SUBJECT_BOSS` 只含 Test Subject，且遭遇标题已经确定其在本组 Boss 中的排序。原生定向检查遍历此构建各幕及事件全部实际图鉴入口，确认只有 Glory 组有此怪物。遮蔽时不读取含计数的怪物标题。共用版本仅在 Glory 和 Test Subject 均已揭晓时观测此原生标题的计数来源。

Decimillipede 的特殊布局直接构造三个动作按钮，从原版 `DECIMILLIPEDE_SEGMENT.moves` 取得 Writhe、Reattach、Dead 的实际文本和顺序。其它布局的完整动作表还依赖原生怪物战斗准备、Rng.Chaotic、动作过滤和当前视觉资源，部分会加入复活、受伤和死亡演示。该类动作表和图像仍缺证据。当前读取不会实例化图鉴节点、运行演示或暴露猜测的动作清单。

## 定向复验

`Operations.Checks compendium_bestiary` 和 `compendium_bestiary_zh` 的原生定向检查均可在本机固定引擎上执行。它们从一个短开局进入原生测试态，使用原版进度对象验证无已发现幕、只有败战、同一 Nibbit 在多个 encounter、Hive 遭遇专属门、未揭晓 Test Subject 和同一已揭晓标题从 C33 变化为 C34。该次 headless SHA-256 为 `0c8929986b27a2155d3d8644d39319d62a741d4cf5fe0320ae5a29f988ad0454`。英文和中文各生成一份真实投影 section，无需完整运行或解包资源。样本覆盖 Overgrowth 29、Hive 24、Glory 27、Events 5 个侧栏条目，分别只有确切揭晓的三个身份。共用 `get_compendium` 入口及快照存取由集成用例验证。 [原生读出](../../../../../vendor/sts2-cli/src/Sts2Headless/AutoSpireCompendiumBestiary.cs) · [原生用例](../../../../../vendor/sts2-cli/tests/Operations.Checks/NativeCompendiumBestiaryChecks.cs)
