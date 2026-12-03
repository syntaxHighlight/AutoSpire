# 固定构建的运行时补丁与动态绑定

Steam build 24724944 的 Release CLI 在正常单人初始化完成后有 **27 个 Harmony 注册族、90 个不同目标、117 个回调**。其中有 60 个 prefix、13 个 postfix、26 个 transpiler 和 18 个 finalizer。89 个目标属于游戏程序集，另一个是当前 CLR 的 `YieldAwaiter.get_IsCompleted`。`FromHand`、`FromHandForUpgrade` 和 `FromDeckForTransformation` 各属于两个注册族，按完整目标签名各计一次。[完整签名与实际回调](registrations.tsv)

CLI 先配置程序集解析，再发送 `ready`。首个有效新开局或载入走 `EnsureModelDbInitialized`。它检查原生回合队列等待，开启原生 `TestMode`，绑定本地同步上下文，调用 `PatchTaskYield → InstallHeadlessAdapters → PatchTreasureExecution → PatchNativeRunOutcome → PatchNativeMapHistoryStats → PatchRollingBoulderFidelity → PatchCardDisclosures → PatchPandorasBoxDisclosure → PatchDummyCombatResume → PatchMerchantCardRemovalUse → InstallRunReuseEndingObservation → InitLocManager`，随后完成初始化验证。重复开局复用进程级补丁。生产引擎及 Godot stub 源树中的 46 个直接 `Harmony.Patch` 调用经循环、重载过滤和辅助函数展开后得到上面的注册表。该源树未注册 `PatchAll`、特性式 Harmony 补丁或直接 detour。固定原版 `ModManager.Initialize` 在 CLI 使用的 TestMode 默认分支返回 `Skipped`，该分支不会到达外部 mod DLL/PCK 或它的 `PatchAll` 路径。零局探针验证了这一状态。[入口](../../../../vendor/sts2-cli/src/Sts2Headless/Program.cs) · [初始化](../../../../vendor/sts2-cli/src/Sts2Headless/Runtime/RunSimulator.Initialization.cs) · [适配器入口](../../../../vendor/sts2-cli/src/Sts2Headless/Headless/HeadlessAdapters.cs) · [源锚点](source-sites.tsv)

## 回调对执行的影响

下表计数为每个实际注册族的不同目标数。状态机目标按真实 `MoveNext` 签名保存在 TSV。

| 注册族 | 目标数 | 实际影响 |
| --- | ---: | --- |
| `sts2headless.talkpatch` | 2 | `TalkCmd.Play` prefix 跳过气泡创建并返回空。Whispering Earring 的开局 Hook 状态机只替换其实际调用点。局部捕获观察原生已选提示和实际存活玩家，保留原生调用与动作。在当前普通地图战斗真正到达同一玩家首回合出牌决策时发布提示回执。 |
| `autospire.headless-architect` | 5 | `NEventRoom.Create` postfix 衔接单人缺失的终章图形进入回调。`TheArchitect.OnRoomEnter` transpiler 绑定已有展示用角色并追踪原生首行任务，`ShowSpeechBubble` prefix 记录实际当前行。两个 `AncientDialogue` transpiler 对 Architect 和 Neow 对白恢复真实本地化键存在性，令原生选择正确的重复变体与说话者。 |
| `autospire.headless-death-audio` | 3 | Crusher、Rocket 的死亡 Hook 只替换缺失的单次音频调用。SoulNexus 替换三段战斗节点和 Spine 访问或动画调用。原生死亡 Hook 和退订仍执行。 |
| `autospire.headless-rest-effects` | 1 | Dense Vegetation 的睡眠音效和震动门控在 TestMode 下关闭。治疗和事件页面变更走原生流程。 |
| `autospire.headless-jungle-audio` | 1 | Jungle Maze 的 Safety in Numbers 跳过缺失音频接收者，原生等待、金币和页面结算仍执行。 |
| `autospire.headless-event-screen-shake` | 3 | Amalgamator 两个选项、Punch-Off 的 Nab 仅替换画面震动。Amalgamator 另外移除两段 VFX 间固定的 300 ms 等待。 |
| `autospire.headless-trial-effects` | 2 | Trial Accept 和肖像 VFX 帮助方法替换本地展示门，保留原生抽取、页面和奖励。 |
| `autospire.dummy-event-completion` | 2 | 在原版父事件恢复时取得同一原生任务，在该方法状态机唯一的单牌升级调用后读取展示牌面。升级仍由原版执行一次，额外奖励关闭后再记录事件正文。 |
| `sts2headless.yieldpatch` | 1 | CLR `Task.Yield()` 仅在 CLI 的 `DoEndTurn` 作用域改成同步完成，`finally` 恢复开关。这是延续调度变化。 |
| `sts2headless.combat-completion` | 1 | `ActionQueueSet.PopAction` 只在取消的己方出牌仍为当前执行项、其队列已空、战斗已结束、无动作错误且选择器为 CLI 所有时跳过第二次出队。 |
| `autospire.selection-preferences` | 15 | `CardSelectCmd` 的公共静态方法按 `CardSelectorPrefs prefs` 或两枚明确方法名选中。入口在 AsyncLocal 中保留本次原生参数，finalizer 恢复之前的调用上下文。这里也传递手牌、战斗牌堆顺序和 Claws 预览上下文。 |
| `sts2headless.owned-choice-context` | 4 | `FromHand` 和 `FromHandForUpgrade` 共用安装路径，各在公开方法注册 prefix、postfix、finalizer，在对应 `MoveNext` 注册 transpiler。入口建立选择身份，实际任务完成时关闭，finalizer 恢复上层上下文并在同步异常时关闭身份。仅 CLI 所有的选择器继续下行到原生选择编号和暂停。发布前核对原调用、玩家、来源和选择器，保留各方法的原生完成信号。 |
| `sts2headless.combat-pile-choice-context` | 1 | `FromCombatPile` 具体重载的首个选择门对 CLI 独占选择器开放，使原生开始和结束信号仍配对。后续本地选择仍由绑定的选择器交给操作者。 |
| `autospire.crystal-sphere-screen` | 1 | 在有归属的 TestMode 原生操作中，`ShowScreen` prefix 把同一晶球网格交给 CLI 并跳过 GUI 创建。点击、原生完成任务和奖励同步仍由游戏执行。 |
| `autospire.headless-merchant-potion` | 2 | Foul Potion 的可用性 postfix 补上当前普通或尚未开战的假商人窗口。假商人分支 prefix 将缺失按钮转到 `FakeMerchant.FoulPotionThrown`，原生用药动作仍管理消耗和 Hooks。普通商人沿原生用药方法。 |
| `autospire.merchant-pricing` | 1 | `MerchantPotionEntry.CalcCost` 只将内部 `TestMode.IsOff` 检查改为真，恢复正式价格和 Shops RNG 消耗。属于价值及随机序列变化。 |
| `autospire.merchant-card-removal` | 1 | `MerchantCardRemovalEntry.OnTryPurchase` 的三参数异步重载共用于 Parasol 免费删牌及手工购买。transpiler 核对原生删牌成功分支，仅在此分支的 TestMode 缺少 `NRun` 时对同一货架项执行 `SetUsed()`，补回真实商店界面的库存状态。原生删牌、收费、取消和有界面时的通知仍走原调用。 |
| `autospire.headless-relic-rewards` | 2 | Calling Bell 和 Cauldron 的 `GenerateRewards` 共用 transpiler，各将一个局部 `TestMode.IsOn` 检查改为假。Calling Bell 恢复正式稀有度、遗物袋与随机生成，Cauldron 恢复按原生药水奖励构造器抽取并消耗奖励 RNG。 |
| `autospire.headless-merchant-history` | 1 | `MerchantRoom.Exit(IRunState)` transpiler 去掉最前面的 TestMode 提前返回，原生同步记录退出时尚在售的货架。postfix 在正常返回时按当前商店历史和玩家身份记录完整性证据，空货架也可有证据。 |
| `autospire.map-history-stats` | 1 | `RunManager.UpdatePlayerStatsInMapPointHistory()` transpiler 去掉 TestMode 提前返回，保留原生当前玩家和历史条目守卫。在原生 CurrentGold、CurrentHp、MaxHp 全部写成后记录该条目身份。 |
| `autospire.treasure-execution` | 1 | `GameAction.Execute` postfix 仅观察 CLI 注册的拾取动作和实际返回任务，对照原生异常与 `Finished`，主动将失败送回等待方。获奖处理留在后续作用域。 |
| `autospire.run-outcome` | 1 | `RunManager.OnEnded(bool)` 入口为当前单人非弃局、非清理的运行记录首个原生胜负证据。正常返回时，用同一次原生序列化结果计算标准单人终局徽章。两次读取均早于胜利后的叙事死亡，后续执行故障仍按操作处理。共 2 个回调。 |
| `autospire.run-reuse-lifetime` | 3 | `CreatureCmd.Kill` 集合重载在入口定位己方死亡候选，postfix 保留或包装实际任务，仅在成功且同局死亡后记录。战斗加载正常返回时绑定 turn-loop，Reset 前后核对任务、状态和取消令牌身份，允许原生完成关闭产生的取消。其余 fault/cancel 仍按动作结束证据处理。 |
| `autospire.card-disclosures` | 29 | 单牌 `CardCmd.Preview` 在符合条件的出牌中记录牌面。两个 `PreviewCardPileAdd` prefix 同样跟踪容量，并可捕获横排预览实际成功加入己方战斗牌堆的牌面。列表 `Preview` 和 `Upgrade` 继续只预留容量，21 个按 20 条源码选择器匹配的成员保守标记容量未知。Astrolabe 的遗物来源、选牌结果和可视门维持各自的挂点。共 30 个回调。 |
| `autospire.pandoras-box-disclosure` | 1 | `PandorasBox.AfterObtained` 的原生状态机仅替换一次结果屏调用。替代调用仍执行原方法，已核实的 Darv/TestMode 路径另外读取实际结果与页脚，并补回初始卡片节点造成的有限发现副作用。 |
| `autospire.rolling-boulder-fidelity` | 1 | `RollingBoulderPower.DoDamage(PlayerChoiceContext, IEnumerable<Creature>)` 正常返回任务后的 postfix 仅在 TestMode 实际接到多目标集合时弱引用关联运行并标记采集差异。保留原任务和目标集合。 |
| `sts2headless.locpatch` | 7 | 六个本地化 prefix 改变结果。`GetRawText` 在公开格式化作用域按该语言模板后退到英文或 key，作用域外直接返回 key。`GetLocString` 构造 `LocString`，`HasEntry`、`IsLocalKey` 和 `Exists` 返回真，前缀列表查找返回空。这些值也可能改变原生调用方判断。第七个 `FromChooseABundleScreen` prefix 接管选包并等待有效 CLI 选择，空候选立即返回空，无已绑定 wrapper 时源实现直接取第一包。 |

Astrolabe 的 `BeginAstrolabeOrigin` 和 `RestoreAstrolabeOrigin` 绑定和恢复异步调用归属。固定三张的手工提交捕获所选实例。Darv 原生 `choose_option` 直接变形一至三张时，`BindAutomaticAstrolabeSelection` postfix 只读取 `CardSelectCmd.FromDeckForTransformation` 已同步成功返回的原生列表，并在同一 Darv 遗物作用域内绑定本地牌组实例。原版先筛掉任务牌及不能变形的牌。候选数不高于最少选择数且无需手工确认时直接返回这份列表，候选为空则返回空数组。该 postfix 保留原生任务和列表。

`ObserveTransformVisualGate` 作用于批量 Transform 的 `MoveNext`，在完成原生替换 Hooks 与本地所有权判断后观察非手牌展示门。正式模式仍走原生图形分支。TestMode 维持禁用 VFX，在符合显示布局和容量证据时捕获原牌与实际替换牌。发布要求原生 Darv 已结束，直接后继为地图决策，原牌已经离开牌组，全部捕获的替换牌保序且保留记录的升级。手工和自动路径各在实际提交回执发布 `card_cmd_transform_astrolabe_v1`。其余非手牌预览在到达展示门时只保守更新占用状态。选择、随机变形、升级和原生替换仍由原生执行。 [观察与归属](../../../../vendor/sts2-cli/src/Sts2Headless/AutoSpireAstrolabeDisclosure.cs) · [Darv 提交入口](../../../../vendor/sts2-cli/src/Sts2Headless/AutoSpireNoncombat.cs)

`ObservePandorasBoxScreen` 仅修改 `PandorasBox.<AfterObtained>d__4.MoveNext` 的 `0x06009d31@IL_00f5`，对应 `NSimpleCardsViewScreen.ShowScreen(List<CardPileAddResult>, LocString)`。它读取原状态机的实际遗物实例并保留原方法、原列表、页脚和返回值。只有 TestMode 中对应本次 Darv 选项的私有作用域读取结果。已证明的 1920×1080 初始布局为五列、五行（含缓冲行）。同一作用域只为前 25 个实际成功且属于当前本地持有人的结果调用原生发现方法。后续可滚动查看的牌面仍按原序进入回执。仅有合法直接提交且原房间正常回到同一地图节点时才发布牌面。 [实现和逐步检查](../../../../vendor/sts2-cli/src/Sts2Headless/AutoSpirePandorasBoxDisclosure.cs)

同一作用域内，Bing Bong 可在结果屏打开前对实际加入永久牌组的牌调用原生单牌 `PreviewCardPileAdd`。已有 `CapturePileAdd` prefix 在占用预留前调用一次 `ObserveDeckPreview`。若现有容量上界能证明原版会建立并绑定牌节点，则调用原生发现方法。容量未知时，同档案记录受影响的定义，卡牌图鉴区段暂为 `unprovided`，其余区段和实际结果屏回执保持各自的发布门。该分支复用已有 prefix，没有新增注册。 [同一回调](../../../../vendor/sts2-cli/src/Sts2Headless/AutoSpireCardDisclosures.cs) · [档案和版本门](../../../../vendor/sts2-cli/src/Sts2Headless/AutoSpireCompendium.cs)

`CapturePileAdd` 和 `CapturePileAddBatch` 分别替换同一游戏目标上的容量回调。列表重载由原版直接逐个预览，prefix 因此只预留一次整个批次的容量，并按原列表次序读取满足条件的成功结果。活动出牌、己方战斗牌、横排、非负有限展示时间及保守的五格容量门均成立时，回执 `card_cmd_preview_combat_v2` 保留已预览牌面与来源顺序。它绑定实际出牌参数及前后修订。单牌直接预览仍可独立发布在原有回执范围。 [卡牌预览回调](../../../../vendor/sts2-cli/src/Sts2Headless/AutoSpireCardDisclosures.cs) · [回执修订](../../../../vendor/sts2-cli/src/Sts2Headless/AutoSpireEventCompletion.cs)

原版 Rolling Boulder 在 TestMode 将可命中的敌人作为一次伤害传入，图形分支随每次命中回调分别传入单只敌人并等待相应任务。 `RecordRollingBoulderBatch` 记录多目标调用这一边界，生成 `rolling_boulder_multi_target_batch_v1` 采集证据。标记不包含目标、次序或逐次伤害，也不证明伤害任务已经完成。该差异来自原版两条分支，现有 postfix 保留实际调用。 [原生批处理取证](../../../../vendor/sts2-cli/src/Sts2Headless/Headless/Compatibility/RollingBoulderFidelity.cs) · [单目标、多目标与独立局回归](../../../../vendor/sts2-cli/tests/Observation.Checks/NativeRollingBoulderFidelityChecks.cs)

Architect 终章从原生 `EnterNextAct` 进入。CLI 复用原生事件同步器生成的展示用 Architect 生物，调用 `OnRoomEnter` 并等待 `PlayCurrentLine`。已经选好的当前行在该决策的普通和紧凑事件页可查。原生继续选项推进该行，最后的 `WinRun` 走通常的胜利结算。局部键探测恢复 `PopulateLines` 的真实角色判定，通用本地化 fallback 仍适用于其他文本。配置一胜的中文原生夹具还核对显示角色绑定前后 RNG 未改变，整个对白无活动战斗，以及末尾确切的原生胜利。 [终章桥接](../../../../vendor/sts2-cli/src/Sts2Headless/AutoSpireArchitect.cs) · [原生夹具](../../../../vendor/sts2-cli/tests/Operations.Checks/NativeArchitectChecks.cs) · [Whispering Earring 回执](../../../../vendor/sts2-cli/src/Sts2Headless/AutoSpireWhisperingEarring.cs)

各 transpiler 的指令形状断言、目标反射缺失或注册异常通常直接中止惰性初始化。此前的部分注册没有回滚。由 `StartRun` / `LoadSave` 送出 fault，协议清空已发布决策并阻止复用。Talk 和 Yield 两个安装器捕获异常并写警告，部分反射空值也可跳过。Localization 的 `GetRawText` 注册失败落入初始化器的外层警告，`GetLocString`、bundle、常规 PatchMethod 各有局部捕获或空目标跳过。最终的 .NET 9 和实际 bundle prefix 检查必须通过，其他本地化注册失败后进程仍可初始化。固定构建的一次零局启动没有补丁注册警告，注册表双向吻合。该结果证明正常安装，本次没有注入各注册失败。 [故障发布](../../../../vendor/sts2-cli/src/Sts2Headless/Program.cs) · [本地化安装与回退](../../../../vendor/sts2-cli/src/Sts2Headless/Localization/RunSimulator.Localization.cs) · [Yield 与 Talk](../../../../vendor/sts2-cli/src/Sts2Headless/Runtime/RunSimulator.Yield.cs)

## Harmony 表之外的绑定

| 绑定 | 目标和作用域 |
| --- | --- |
| 进程启动 | 默认 `AssemblyLoadContext.Resolving` 通过 `GameLibrary.DependencyPath` 优先使用已安装的本地 `sts2.dll.original`，否则尝试配置 Steam 游戏目录和普通本地文件。`GodotSharp.dll` 由 CLI 的 GodotStubs 工程输出提供。异常事件订阅用于报告及禁止复用。启动设置全局 `TestMode.IsOn`，安装 CLR 同步上下文，等待和 Pump 复用该上下文。游戏原方法仍可依据 `TestMode` 选择已有分支。 |
| 本地化对象 | 反射替换原生 `LocManager.Instance`，写入 `_tables` 和 `_engTables`，尝试设置 `Language` 和 `CultureInfo`，尝试调用 `LoadLocFormatters`，必要时写 `_smartFormatter`。FieldRef 读取 `LocTable._name` 供范围受限的公开文本格式化。 |
| 新局档案 | `ready.run_progress_scope="per_run_v1"` 对应三个开局模式在创建玩家前安装独立的 `SaveManager.Progress`。初始化验证隔离默认进度或显式 `AUTOSPIRE_PROGRESS_FILE` 提供的副本，保存可重复反序列化的基线。`native_profile` 的解锁与进阶使用本局同一份副本。成功开局后原生发现及战绩继续写入当局对象，失败则恢复先前的进度对象。`LoadSave` 走已有的载入入口。 |
| 每次开局和载入 | `RunManager.SetUpTest`、`SetUpNewSingleplayer` 或 `SetUpSavedSingleplayer` 绑定单人上下文。`native_profile` 在原生新局设置中临时开启原生发现顺序。`RewardsSet.testSelector` 把原生 `RewardsSet.Offer` 的 TestMode 分支交给 `ShowNativeRewards`，避免未绑定时的原生逐项选择。`CardSelectCmd.UseSelector` 将 CLI 的 `ICardSelector` 装到原生栈。`LocPatches._bundleSimRef` 跟随同一 wrapper。CombatManager 的 `TurnStarted`、`CombatEnded` 只唤醒等待。释放时验证原生栈独占并恢复原回调或摘除本方订阅。 |
| 临时交互 | Treasure 的 `RelicsAwarded` 与动作 `BeforeCancelled` 只订阅当前拾取，结束或失败后退订，真实原生获奖结果经 `RelicCmd.Obtain` 完成。商店药水 `PurchaseFailed` 只订阅当次购买，消费原生 FailureForbidden/FailureSpace。Trial 确认经强类型私有 `RunManager.AbandonInternal` 委托，等待原生单人弃局任务，取消只退回原生父页。 |
| 决策执行进度 | 动作作用域订阅原生 `CombatManager.CombatWon`，在 `finally` 退订。只用当前原生幕、地图格、遭遇与进入记录认证正式首领胜利，和实际已进入楼层一起生成 `execution_progress` 证据。Inspector 和投影无需重演战斗。 |
| 存档和诊断 | 检查点回退的反射 setter 只写序列化副本中的 `VisitedMapCoords`、`ActFloor`、`CurrentMapCoord`、`PreFinishedRoom`、`CurrentRoom`。诊断命令可通过反射写当前及最大 HP，普通公开动作不使用诊断 setter。私有字段的只读检查、普通动作调用及内容投影不改写原生方法体。 |

历史补丁磁盘比较的 50,815 个相同 IL 方法体只说明磁盘内容相同。历史差异把原生回合排队等待替换为直接完成。当前 CLI 选中原版游戏 DLL，并在安装 Harmony 前拒绝那段已知旧替换体。运行时 Yield 和出队补丁属于另外两个调度边界。使用同一原版 DLL 的调用方仍可能经过上述回调和替代依赖，也会走原生 TestMode 分支。例如异步 `CreatureCmd.Kill` 集合重载在 TestMode 下跳过 `OnEnded(false)`，而绑定的 `RewardsSet.testSelector` 把原生快捷结算分支交给实际选择。Foul Potion、Calling Bell、Cauldron、药水价格和历史写入各有实际原生结果差异。新局使用的幕池配置和解锁条件另有审核。该清单把共享差异定位到族和调用点，一次启动只验证注册。 [历史托管 IL 差异](../assembly-diff/README.md) · [队列与规则原生来源](../rule-ledger/RULES.md) · [开局及幕池](../run-generation/README.md) · [所有权绑定](../../../../vendor/sts2-cli/src/Sts2Headless/AutoSpireSimulatorLifetime.cs)

## 重算与双向验收

Pandora’s Box 的隔离 Release `8ecb7ceac053896e0d3aa69375508e65f4cf0e2a36c749d88b1d66e5f3531d7d` 及加入 Bing Bong 发现门后的 `9e3fb43c69e063539ad8207502500670cfb8849a42b9f106f3e210d32c4f323e` 均在 .NET 9.0.20 arm64 加载固定原版。两次零局初始化均为 256 个源锚点、27 个注册族、90 个目标和 117 个实际回调，登记逐行一致。相对上一份台账只增加一条 Pandora transpiler 及五个源锚点。两份样本的 `GodotSharp.dll` 摘要均为 `5696635fd621331bf441ce7cae7e520db336835816a9ba0a5645b9557e9d3ab3`。

先前的商店删牌隔离 Release `c0260ff9403564fcf686f3c9fe33e719f31f47c7282183a5334c00d8a1c1ba19` 也在 .NET 9.0.20 arm64 加载原版 `9cb4f1ad…`。零局初始化的 251 个源锚点和 116 个实际注册回调均与当时清单双向一致。相对标准 Release `23a2794e…` 的 246 个锚点和 115 个回调，增加了一个商店删牌运行时回调及其五个源锚点。样本 `GodotSharp.dll` 摘要为 `a047f7b54cba943d5d26b799edeb4264edf2465c2486ea9930cbbae4417bfa37`。 [商店删牌桥接](../../../../vendor/sts2-cli/src/Sts2Headless/AutoSpireMerchantCardRemoval.cs)

显式提供档案进度副本时，预启动身份查询也可触发同一个只执行一次的初始化，并将已解析的进度装入原生 SaveManager。默认档案的身份查询仍可在冷启动完成。图鉴标记和内容比较直接读取进度数据。源清单也保留事件完成页订阅与解绑，以及用于测量的计时累加候选。[档案基线](../../../../vendor/sts2-cli/src/Sts2Headless/AutoSpireProgressProfile.cs) · [新局进度安装](../../../../vendor/sts2-cli/src/Sts2Headless/RunSimulator.cs)

上一轮零局证据的 CLI SHA-256 为 `77d9f898fab4278a2b44431b64d6f8c402d08b832bd6fa823816d24aaf6e061e`，计 233 个源锚点、24 族、85 目标和 108 回调。该轮核实了两个 `PreviewCardPileAdd` prefix 的新捕获回调。Stone Cracker 的地图入场预览落在转场黑屏期间，可见性待核实，当时已从正式注册表撤下这一处实验 transpiler。

早期手牌升级修订增加 `FromHandForUpgrade` 的三段归属回调和对应 `MoveNext` 的 transpiler。公开方法此前已由 `selection-preferences` 安装，该修订增加一个不同的 Harmony 目标。源码台账同时跟踪共用安装辅助函数及其两个调用。独立进度复制与恢复移到三个新局模式共用的入口，属于直接运行时绑定。[选择归属实现](../../../../vendor/sts2-cli/src/Sts2Headless/AutoSpireChoiceContext.cs) · [手牌专项](../../../../vendor/sts2-cli/tests/Operations.Checks/NativeHandInstructionChecks.cs)

用 .NET 9 在仓库根构建固定 fork 的 Release CLI 和本目录小探针。探针复用 CLI 的游戏依赖解析函数，读同一 CLI、原版游戏库、Harmony 及 Godot stub，调用实际私有初始化方法，保持 CLI 的本地化基准目录及运行时配置。初始化前应无任何 Harmony 目标。它不会发送命令、生成局或解包资源。

```sh
audit=specs/scene-action-schema-20261117/native-audit/runtime-patches
fork=vendor/sts2-cli
scratch=$(mktemp -d)
dotnet build "$fork/src/Sts2Headless/Sts2Headless.csproj" -c Release
dotnet build "$audit/RuntimePatches.csproj" -c Release -p:GameLib="$PWD/$fork/lib"
.local/runtime/dotnet/dotnet "$audit/bin/Release/net9.0/RuntimePatches.dll" \
  "$fork/src/Sts2Headless/bin/Release/net9.0/Sts2Headless.dll" "$fork/lib" \
  > "$scratch/registrations.tsv"
node "$audit/verify.mjs" --verify "$scratch/registrations.tsv"
```

源码名单可单独用 `node "$audit/verify.mjs" --print-source` 重算。验收对照全生产源树的注册、展开入口和动态绑定源锚点，核对源码声明的 owner 与实际 owner 双向相等，再按完整目标、回调阶段和实现名逐行求差。源码检查是对应当前写法的 API 和调用点清单，新增注册机制时更新来源检查。实际运行注册表也能发现源码计数相同但目标或回调不同的情况。本次 `--verify` 返回 256 个源锚点，双向差均为零。在隔离副本替换 Pandora 回调名称时，登记表报告一条新增和一条消失；移除 Pandora 初始化调用时，源台账报告该锚点缺失。此前商店删牌回调的两类反例也已验收。

这里的两份 TSV 固定于上述历史构建。现行 fork 仍可用同一探针独立输出注册表，用 `--print-source` 重算源码锚点。清理 Node 诊断时，用 Release `1b3ae648…` 和原版 `9cb4f1ad…` 实际枚举了 118 个回调。与历史表对照时，校验器报告实体连续性、地图裁剪和旧历史路径等源码差异。历史表随主仓提交 `608228d8` 保存，其子模块指针也已晚于历史采样。

本次身份为 .NET 9.0.20 arm64，原生 ModManager `Skipped`，成功加载 46 个本地化表并注册 1,660 个模型。零局运行只验证初始化和注册。每局档案重置、选择时序与候选结果以各自的专项执行证据为准。先前仅提供历史补丁的隔离探针触发回合队列等待检查，安装前退出，注册表为空。SHA-256 随探针输出到 stderr。

| 输入 | SHA-256 |
| --- | --- |
| `Sts2Headless.dll` | `aab651d3d51a56f45c2707186cff1f7ec89ac5e518260f1e04e0fef564d8d879` |
| `sts2.dll.original` | `9cb4f1ad8c9f284aa8fec3122ffd6d780bbf543d875c817abdd12ff63fbf12b4` |
| `0Harmony.dll` | `ef1898322c9f5c86dc1b0758b272a9c440823b4a41ca9a0b82a3aa6b3d206387` |
| `GodotSharp.dll` | `9d11ba5ada189fa8af7902ef6d9a2cbc7d9bcba7c95b5a6230bdff887c015274` |

加入稳定队列与血条警示、修复恢复时的意图提示后，以标准 .NET 9 Release 输出 `a69395ef8c4fb478ddccb87343c8c36497e5ca0a25e736b08433d8c773e98e63` 重跑同一零局初始化。游戏、Harmony 和 GodotSharp 三份输入保持上表的摘要，235 个源码锚点与全部 112 个实际回调双向一致。

Stone 附魔选择器修复后的标准 Release `3a649c25cd9fe88154fa7238c4c7086bbe3635901a38b031734744547ded7a6f` 亦在固定原版上完成零局初始化，235 个源锚点、24 族、86 个目标和 112 个回调均与清单相符。

终局徽章的隔离 Release `89919be15064eed1ad42ad5572be4690da541e3b056784a72bc016501021eb6b` 在同一原版和 Harmony 上完成零局初始化。该构建的 GodotSharp 摘要为 `ffaf4d9033a29e4a63e736099f1d71cc8d2df51b1e9e79ae589cce0b8d247c44`。与上一份注册表逐行比较只增加现有 `RunManager.OnEnded(bool)` 的 `CaptureNativeRunEndBadges` postfix。核对两条回调注册源码后共 237 个源锚点、24 族、86 个目标和 113 个回调，双向差为零。[终局取证](../pool-roots/registered-misc/README.md)

合入球槽查阅、X 付款与奖励发现修复的标准 Release `c8ea74968e14f83c81ac0851247deaea5e820292d5d8a581a950bde74dbd4cf2` 同样完成零局初始化。237 个源锚点和实际注册的 24 族、86 个目标、113 个回调逐项一致。[fork 用途与构建记录](../../../../issues/bridge-009.md)
