# 事件悬停与发现进度

固定原版 Steam 24724944，程序集 SHA-256 `9cb4f1ad8c9f284aa8fec3122ffd6d780bbf543d875c817abdd12ff63fbf12b4`。本页沿[事件悬停渲染](README.md)核对三类发现记录。读取原版托管程序集及现有 fork。

## 两条实际写入路径

- **Canonical 提示**。`NHoverTipSet.Init` 在去重后，每项从 `IHoverTip.CanonicalModel` 取 Card、Relic 或 Potion，分别调用 `SaveManager.MarkCardAsSeen`、`MarkRelicAsSeen`、`MarkPotionAsSeen`（IL `01e9`、`01f7`、`0205`）。卡提示返回 CanonicalInstance。文本 `HoverTip.SetCanonicalModel` 强制 canonical，许多通用文本不设这一属性。SaveManager 均转发至 `ProgressSaveManager`，先以定义 ID 添加至档案 `ProgressState` 对应 HashSet。仅在首次添加且 `LocalContext.IsMine(model)` 时追加本局 `Player.Discovered*`。IsMine 对三类均要求可变实例，因此 canonical 路径自己只写档案。方法无 TestMode 条件，也未当场保存。后续写档会序列化新增 ID。
- **实际卡牌节点**。同一 focus 在 canonical 检查之前还会经过 `NHoverTipCardContainer.Add → NCard.set_Model`。setter 在 Model 变化后，对关联 RunState 或 CombatState 的本地可变牌调用 `MarkCardAsSeen(actual)`（IL `007d`）。此前未见时，一次真实悬停会同时写档案和本局发现。Tinker Time 的 `RunState.CreateCard<MadScience>` 创建并绑定 owner 和 run，模型尚未作为奖励取得就满足条件。无 owner 的通用工厂牌只通过后续 canonical 写入。遗物和药水的事件文本提示没有对应的实际模型节点 setter。全局阻止 tooltip 会在 Init 之前退出，开发用隐藏开关发生在 Init 之后。

本局列表还受**标记顺序**影响。只走 canonical 的提示若先添加档案 ID，之后 `RelicCmd.Obtain`、`PotionCmd.TryToProcure` 或可见牌节点处理同一 ID 时，首次添加条件已失败，可能不会再加入本局发现。反过来，先显示一张符合卡牌节点条件的未见牌，即使尚未获得，也可进入本局列表。商品或奖励展示也可能更早标记，实际结果取决于第一个成功写入者。

## 读取者和门槛

[discovery.tsv](discovery.tsv) 索引固定 DLL 三个 getter、Mark／seen 包装及四类数据对象的 backing field 的直接 IL 引用。共 138 条，其中 50 条读、49 条写、39 条 backing field 访问。读者落在 UI、序列化／反序列化及写入所用的 owner 列表。

| 读取者 | 原版单人局可见后果 |
|---|---|
| 卡牌图鉴 | `NCardLibraryGrid.RefreshVisibility` 复制档案 DiscoveredCards，并另算解锁池。`NCardLibrary.UpdateFilter` 不在未见牌中搜索正文。`ShowCardDetail` 限制点开和翻页只包含已见牌。模型先要属于图鉴纳入且允许查阅的集合。 |
| 遗物收藏、药水实验室 | `NRelicCollection.LoadRelics`、`NPotionLab.LoadPotions` 使用档案对应已见定义。分类先判已解锁，再分 Visible 和 NotSeen。真实 focus 可以使同一局稍后打开的图鉴显示原来的剪影项。原版可由 `NPauseMenu → NCompendiumSubmenu` 在局内进入三册。release 模式要求 `SaveManager.IsCompendiumAvailable`，即 `Progress.NumberOfRuns > 0`，否则隐藏入口。 |
| 遗物详情、统计 | `NInspectRelicScreen.UpdateRelicDisplay` 主体先判 unlocked 再判 `IsRelicSeen`，另用 seen 门槛开启额外提示。`NGeneralStatsGrid.LoadStats` 读取卡牌、遗物已见数量。对于实际商店货架，`MerchantRelicEntry.SetModel` 在完成报价后即标当前实物已见，较早查看事件里的同一遗物不会再改变该商品的详情状态。此写入也在当前 headless 执行。 |
| 本局结算与档案 | `NRunSummary.AnimateInDiscoveries` 从本地玩家的三个列表显示名称与数量，所以先查看还是先取得同一 ID 可以改变原生结算页。档案 Progress 和本局 Player 分别序列化。发现记录不构成原生胜负的条件。 |
| 生成、库存和提交 | 三组字段的直接读者中未见候选池、余额／定价、使用资格或动作入口。`UnlockState(ProgressState)` 只复制已揭示 epoch、遇见遭遇标记与 NumberOfRuns。后者为实际胜负局数。池解锁条件与三组已见集合独立。 |

## 当前 headless 发布

- `RunSimulator.Initialization` 在取得默认 SaveManager 前设 `TestMode.IsOn=true`，使用 profile 0，并在注册 ModelDb 后初始化进度。原版 `SaveManager.ConstructDefault` 在 TestMode 使用 `MockGodotFileIo("user://test")`，由进程内字典保存文件与目录。无已有档时，`ProgressSaveManager.LoadProgress` 创建默认档并预标 Ironclad 起始牌和遗物。原生游戏命令仍能更新进程内档案。
- 开局的 `Player.CreateForNewRun(... UnlockState.all ...)` 使用全解锁池。standard_unlocked 的幕池用 all 的原生 seeded 选择，legacy_default 使用固定默认。all 由 epoch、遭遇和计数构造，未替档案预填发现。商店详情另用实际 `GenerateUnlockStateFromProgress` 和 `IsRelicSeen`；因此局的全解锁生成池与虚拟档案的 locked 状态可以并存。
- `AutoSpireEventOptionTips` 读当前可用选项已有集合并执行 `IHoverTip.RemoveDupes`。这一步未创建 `NHoverTipSet` 或 `NCard`，也未调用三种 Mark。已有 `NativeEventOptionFocusChecks` 用同一次 Tinker Time 定向试验核对重复读取前后的档案卡牌发现、双方 RNG、牌组和预览值。该测试区分读取行为与实际 GUI focus。普通及紧凑提示帧可以提供可查内容，无法证明玩家真的使某个按钮获得过焦点。
- CLI 当前缺少原版图鉴、结算发现统计及确证的显式 focus 输入。静态目录不具备原版图鉴的可见性。已确认的差异是 GUI 后续可查内容和发现摘要，未证实其改变当前策略动作或已发布执行后继。将来若覆盖这些界面，仍需固定真实发行版档案的解锁和暂停入口，在相同档案上比较真实 focus 与跳过，并检查卡、遗物、药水的发现和摘要。当前只读审计未执行 GUI 或游戏。

按 [主审计的复算命令](README.md#复算)，将表名换为 `discovery` 即可重建此次引用索引。
