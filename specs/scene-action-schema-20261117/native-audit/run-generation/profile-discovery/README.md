# 首次问号房与档案发现

固定 Steam build `24724944` 单人标准局。原版程序集 SHA-256 为 `9cb4f1ad8c9f284aa8fec3122ffd6d780bbf543d875c817abdd12ff63fbf12b4`，MVID 为 `57785517-0b16-42b9-8b36-bad6fb28384b`。[程序集调用位置](anchors.tsv)

## 问号翻牌

`RunManager.EnterMapPointInternal` 从当前实际历史和所选节点的直接子节点建立房型黑名单，再由 `RollRoomTypeFor` 路由。正常进入的 `MapPointType.Unknown` 调用 `UnknownMapPointOdds.Roll`。该方法读本局 `UnlockState.NumberOfRuns`。计数为零时，跨幕展平 `MapPointHistory` 并统计已经走过的 Unknown 节点。此前为 0 或 1 个就返回 Event，为 2 个就返回 Monster。这三个返回都先于候选过滤、Hook、随机抽取与机会累进。重置每幕几率不会清空用于计数的跨幕历史。计数为正或已经过三个 Unknown 后走原版 RNG 与几率累进，其结果由实际房型候选和黑名单共同决定。

`UnknownMapPointOdds.Roll` 自身没有 `TestMode` 分支。`native_profile` 从档案生成真正的 `UnlockState`，因此直接使用上述原生规则。`legacy_default` 和 `standard_unlocked` 原来传入包含大于零局数的 `UnlockState.all`，也继续走各自原有的入口。本专项无需增加问号钩子。[开局接线](../../../../../vendor/sts2-cli/src/Sts2Headless/RunSimulator.cs)

`TryGetRoomTypeForTutorial` 有独立的 TestMode 旁路。虽然 XML 称其覆盖问号，真正检查的是 `MapPointType.Unassigned`，并要求全局 `SaveManager.Progress.NumberOfRuns` 为零、单人和至今没有 Unassigned 历史。`StandardActMap.AssignPointTypes` 完成候选分配后把剩余 Unassigned 改成 Monster，并把独立起点设为 Ancient。`RunManager.GenerateMap` 则在尚未揭示 Neow 的首幕把该起点设成 Monster。普通地图的有效选择不会进入该 Unassigned 旁路。恢复预先完成的问号房另用已存房间对象，由 `EnterMapPointInternal` 的加载分支处理。

## 生成和档案写入

原生 `SetUpNewSingleplayer` 设置当前状态、执行 `InitializeNewRun`，并仅生成一次房间。`RunManager.GenerateRooms` 在每幕完成随机房间后用 `ShouldApplyTutorialModifications` 决定是否重排发现顺序。它在固定原版先看 `ForceDiscoveryOrderModifications`，然后才检查 TestMode、状态与标准模式。发现顺序依本局档案已见遭遇决定，例如首个未见 Boss 优先。进阶 10 在这之后排除最终第一 Boss，再随机抽第二 Boss。`native_profile` 的包装只在这次同步原生 setup 内设置 `ForceDiscoveryOrderModifications`，`finally` 恢复原值。它不影响普通地图翻牌、后续启动、全局 TestMode 或隔离档案写入。[设定范围](../../../../../vendor/sts2-cli/src/Sts2Headless/AutoSpireProfileActs.cs)

`Overgrowth.ApplyActDiscoveryOrderModifications` 另检查零完成局。其普通战斗队列前两项为 `NibbitsWeak` 和 `SlimesWeak`，事件队列前两项为 `ByrdonisNest` 和 `SapphireSeed`。实际进房时，还要经过相应房间队列和事件资格检查。这个重排解释了同一路线上前序战斗可以不同，以及首次强制 Event 实际显示哪个事件。[生成位置](anchors.tsv)

固定版 `ProgressState.MarkActAsSeen` 只有两处直接调用，原版 `ProgressSaveManager.UpdateWithRunData` 和开发命令 `UnlockConsoleCmd.UnlockActs`。真实局结束时，`RunManager.OnEnded` 只在 `ShouldSave` 为真时进入 `SaveManager.UpdateProgressWithRunData`，逐个登记有地图历史的幕下标对应的幕。启动、`EnterAct` 和进入早期房间不会写 `DiscoveredActs`。本配置有意以 `shouldSave:false` 执行隔离运行，读到的原始 Act 发现状态保持，单次运行结果不成为下次启程的持久档案进度。

原版 `NMapScreen.InitMapPrompt` 会在尚未看过时安排真实 `map_select_ftue`，弹窗阻挡期间不能点起点。`NMapPoint.OnRelease` 自身另查起点和 `SeenFtue`。提示标记在展示时写入，之后等待确认。`NRewardsScreen.OnProceedButtonPressed` 和 `ProgressSaveManager.SeenPopup` 有各自的原版 TestMode 旁路。这些图形教学确认、图形点击时序和教学完成记录没有在 headless 里重现。本专项比对的是教学结束后可稳定选择时的原生节点和所进实际房间。

## 复验

`anchors.tsv` 的 token、IL 偏移来自固定 DLL。用 `ilspycmd -il -t` 查表中首列对应的 `MegaCrit.Sts2.Core.` 类型及 async 状态机。用 Mono.Cecil 在方法体中枚举 `MethodReference`，可以独立复核 `ProgressState.MarkActAsSeen` 的两处全局调用。

使用 .NET 9 SDK，构建定向检查。两个参数分别提供仅完成局数不同的合成档案副本，检查源文件字节未变。采用同一个种子 `EARLYMAP-13` 和一副缩短战斗的 Bludgeon 测试牌组。前置战斗和问号房均通过原生地图上的真实当前候选提交。两个样本都由 `(3,0)` 经 `(1,1)` 走到首个问号 `(1,2)`。零局进入 Byrdonis Nest 并公开 `event_choice`，RNG 计数仍为 0。一局进入 Fuzzy Wurm Crawler 并公开 `combat_play`，RNG 从 0 增至 1。第二、第三、第四次问号的判定另用脱离活动局的原生状态，直接安排历史并调用 `Roll`，覆盖跨幕计数、短路与 RNG 接续。[实测摘要](first-unknown.json)

```sh
checks=vendor/sts2-cli/tests/ProfileDiscovery.Checks
dotnet build "$checks/ProfileDiscovery.Checks.csproj" -c ProfileDiscovery
for completed in 0 1; do
  dotnet "$checks/bin/ProfileDiscovery/net9.0/ProfileDiscovery.Checks.dll" "$PWD/vendor/sts2-cli" "$completed"
done
```
