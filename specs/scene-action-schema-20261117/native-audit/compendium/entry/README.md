# 单人局的暂停与图鉴入口

本页保留原版行为与当时的验证记录。相关展示桥接及专项入口已退役。

固定原版 Steam build 24724944。审计使用 `vendor/sts2-cli/lib/sts2.dll.original`，SHA-256 `9cb4f1ad8c9f284aa8fec3122ffd6d780bbf543d875c817abdd12ff63fbf12b4`，MVID `57785517-0b16-42b9-8b36-bad6fb28384b`。结论来自该 DLL 的方法体、调用点和七个有界 TSCN 读取。没有启动新局或以 headless 状态代替 GUI 输入实测。

## 入口与现场

`NTopBarPauseButton.OnRelease` 调用共享 Run UI 的 `NCapstoneSubmenuStack.ShowScreen(PauseMenu)` 并以当前 `IRunState` 初始化菜单。此调用没有按房间、战斗状态或胜负分支。首次打开时，`NCapstoneContainer.Open` 用 `NOverlayStack.HideOverlays` 暂藏当前普通叠层，单人暂停战斗，关闭时解除暂停并按现场恢复叠层。`NPauseMenu.OnSubmenuOpened` 另置 `RunManager.IsPaused` 并注册阻断其他热键的屏幕。该路径证明查阅入口，与选择提交或回合推进是不同调用链。

| 现场 | 原版可证条件和例外 |
| --- | --- |
| 战斗出牌、地图、普通事件与 Ancient、休息、宝箱、商店 | 共享 TopBar。暂停的指针入口要求按钮仍挂载、可见、可点，并无实际输入阻断。地图对 capstone 有自己的响应；它没有按地图阶段禁用暂停。商店交易过程的 `BlockInput` 可暂时改变输入，不能把稳定商店的结论外推给交易瞬间。 |
| 战后奖励、稳定牌组和礼包选择 | `run.tscn` 的 `OverlayScreensContainer`（含 backstop）与 TopBar 是同一 `GlobalUi` 下的兄弟，普通叠层排在 TopBar 之前。普通叠层可被 Capstone 暂藏。当前选择可取消时，`NBackButton` 或 `CardRewardAlternative.EndSelectionAndDoNotCompleteReward` 可优先消费返回快捷键。 |
| Crystal Sphere | `NCrystalSphereScreen` 为普通 overlay。其可见性回调控制自身 Proceed，开暂停时不要求先完成挖掘。它的取格热键与返回键分别处理。挂载/过渡时点与其他叠层遵循同一限定。 |
| 已稳定显示的 Game Over | `NRun.ShowGameOverScreen` 关闭旧 capstone/地图并推普通 `NGameOverScreen`，没有关闭共享 TopBar。该终局屏控制房间背景和自身 summary 面板，未设置全局返回键处理或阻断。`NPauseMenu.Initialize` 在结束时禁用 Give Up，图鉴按钮仍取存档条件。支持范围以原版挂载中的终局屏为界，CLI 终局快照本身不足以表示过渡中或离开后的鼠标可达性。 |
| 第一课引导、确认模态、卡/遗物详情、购买阻断、选目标或药水浮窗 | 有实际阻断或返回键拦截；不可仅由底层房间推出可用。原版见 `NFtue._EnterTree`、`NModalContainer.Add/ShowBackstop`、`NInspectCardScreen.Open`、`NInspectRelicScreen.Open`、`NMerchantInventory.BlockInput`，以及 `NTargetManager`、`NControllerCardPlay`、`NPotionPopup` 的输入处理。要分别判定指针被覆层拦截与按键被其他控件消费。 |

`MegaInput.pauseAndBack` 的 24 个直接字段引用逐项列在 [entry.tsv](entry.tsv)。`NTopBarPauseButton.get_Hotkeys` 使用这个键。`NHotkeyManager._UnhandledInput` 取该键绑定栈的末项，允许其他控件先消费。该索引还包括实际直接输入消费、不同屏幕绑定和键位初始化。它证明快捷键不能作为所有画面的暂停替代；指针入口由场景顺序与阻断单独推导。[小型场景片段](resources.json)

## Release 和档案门槛

固定 DLL 的 `NGame.IsReleaseGame()` 方法体只有 `ldc.i4.1; ret`。`NPauseMenu.Initialize` 使用 `!IsReleaseGame() || SaveManager.IsCompendiumAvailable()` 决定图鉴按钮。`SaveManager.IsCompendiumAvailable` 在 release 要求 `Progress.NumberOfRuns > 0`，即所有角色档案完成数之和 `Wins + Losses`。Start 或读入一局并不增加此计数。`NMainMenu.RefreshButtons` 也有同一个档案门槛，属于局外入口。源码里保留的非 release 绕行在这个 DLL 中不可选。原版 `NCompendiumSubmenu.Create` 另在 `TestMode.IsOn` 返回 null，所以测试宿主应投影已证的 release 条件和数据来源。

默认 CLI 进程在 `TestMode` 选隔离档案 0，调用原生 `InitProgressData`。原生 `SaveManager.ConstructDefault` 使用自己的 `MockGodotFileIo("user://test")`，没有存档便创建默认进度并标记铁甲战士初始牌与遗物。`RunSimulator.StartRun` 调用 `SetUpTest` 使用默认的 `shouldSave=false`。原生结算只有在 `ShouldSave` 时才经 `UpdateProgressWithRunData` 写角色胜负统计，故重复运行或完成一局都不会打开空档的图鉴。现在也可通过 `AUTOSPIRE_PROGRESS_FILE` 显式提供进度副本。引擎用原生存档类型反序列化当前版本的进度，每局从该基线创建独立档案，CPU 账本绑定实际读取字节的 SHA-256。验收副本由固定原版的序列化器生成。[来源与正常入口](../../../../../docs/engine.md#局内图鉴和档案来源)

## 各册真正读什么

- **卡牌。** `NCardLibrary.OnSubmenuOpened` 刷新。`NCardLibraryGrid.RefreshVisibility` 用当前 profile 的 `DiscoveredCards`，用 `GenerateUnlockStateFromProgress()` 给各可收集池调用 `GetUnlockedCards(unlockState, CardMultiplayerConstraint.None)`。局内 `NCardLibrary.Initialize(IRunState)` 取得本地玩家角色作为默认筛选维度，成员身份来自 profile 和 canonical card，当前持有牌堆不是来源。
- **遗物和药水。** 打开子页会各自运行 `NRelicCollection.LoadRelics` 或 `NPotionLab.LoadPotions`。两者以已知模型解析档案中的 `DiscoveredRelics` 或 `DiscoveredPotions`，并检查 `UnlockState.Relics` 或 `UnlockState.Potions`。原版分别处理锁住、解锁未发现、已发现；只知道拥有或已发现不足以推导解锁。
- **怪物册。** 图鉴父门槛之后，`NBestiary.CanBeShown` 仍要求 `DiscoveredActs.Count > 0` 且至少一个 `EnemyStats.TotalWins > 0`。`OnSubmenuOpened` 读取当前进度的序列化快照与 `IsBestiaryActionsPreferred`；`CreateEntries` 分别以 `EnemyStats.TotalWins > 0` 和 `EncounterStats.TotalWins > 0` 建已发现集合。仅一次战斗记录、仅一次失败、行数相同或当前对手可见均无法推出怪物册的两种可见身份。
- **UnlockState。** `UnlockState(ProgressState)` 读取已揭示且可解析的 epoch、可解析的 `EncounterStats` 键、`NumberOfRuns`。`UnlockState.all` 为所有 epoch、所有遭遇和很大的局数构造独立的运行池输入。它不会反向写进档案，也不会令图鉴显示所有对象。
- **发现写入。** `SaveManager` 经 `ProgressSaveManager.Mark*AsSeen` 改当前 Profile 的 `ProgressState`，首次发现且模型归本地时还写玩家的小型本局集合。怪物及遭遇统计另经战斗/局结算入口改变。原版事件提示确有单独发现写入，见 [focus discovery 审计](../../event-options/focus/discovery.md)。CPU 查阅应复用已公开入口及只读数据，避免触发 GUI focus 的真实副作用。

## 发布和缓存边界

发布应取已验证的当前决策现场和活跃档案。固定普通 CLI 的零完成数可直接给出不可用。正档案下，若当前决策无法区分真正阻断、过渡或是否仍挂载，支持状态仍须保留为未知。奖励、Crystal、原生挂载终局不能因阶段标签被解释为原版永远不可用。样本中的测试准备记录不可解释为普通 CLI 取得了玩家持久档案。

对于可复用查阅内容，验证 DLL、已用资源和语言，使用当前 SaveManager/档案生命周期身份及确实会影响内容的变化。至少包括已揭示 epoch、遭遇键、局数、各册已发现身份集，怪物或遭遇从零胜变为有胜，以及输出所含的实际统计、筛选/模式或当前角色默认筛选。档案 UID、文件修改时间、种子、同一 `ProgressState` 引用或集合长度单独都不足以据此复用。若 watcher 代替数据比较，覆盖重载、重置和等数量替换，且需按输出语义覆盖每个相关统计写点。原版内部模型集合可以参与计算；隐藏实体标识、完整档案内容和锁定集合不作为查阅公开数据。

## 复算

从项目根运行，.NET 目标按机器已安装 SDK/runtime 选择。工具扫一次固定 DLL 的方法操作数，索引选定路线目标及 `pauseAndBack` 直接字段引用，资料独立于反编译器预处理的行号；通过 token/IL 位置核查实际方法分支。PCK 工具验证目录摘要与所读资源 MD5，只读列出的七小份场景资源。

```sh
entry=specs/scene-action-schema-20261117/native-audit/compendium/entry
scratch=$(mktemp -d)
cecil="$PWD/.local/cache/nuget/mono.cecil/0.11.6/lib/netstandard2.0/Mono.Cecil.dll"
MSBUILDUSESERVER=0 dotnet build "$entry/CompendiumEntry.csproj" -o "$scratch/bin" \
  -p:AuditTarget=net11.0 -p:CecilDll="$cecil" \
  -p:BaseIntermediateOutputPath="$scratch/obj/" -p:RestoreSources="$PWD/.local/cache/nuget"
dotnet "$scratch/bin/CompendiumEntry.dll" vendor/sts2-cli/lib/sts2.dll.original | cmp - "$entry/entry.tsv"
node "$entry/resources.mjs" "$original_pck" | cmp - "$entry/resources.json"
```

尚未用 GUI 逐帧实证可见/可点击，尤其是过渡与多层自定义输入组合。该不确定性不覆盖已能由具体方法与固定场景结构确定的稳定路线。多人、主菜单导航和各册内的完整筛选及渲染规则另有分母。
