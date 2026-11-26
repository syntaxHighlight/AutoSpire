# TestMode 的启动、文件和显示分支

[逐点判据](support.tsv)覆盖 [原版索引](sites.tsv)中未由入口形状或既有逐点复核覆盖的 25 个相关直接站点。token 与 IL 偏移都按 Steam build `24724944`、SHA-256 `9cb4f1ad8c9f284aa8fec3122ffd6d780bbf543d875c817abdd12ff63fbf12b4`。用原索引工具的 `--il` 和表内 token 可复验，仅解释固定版本的控制流。

- **启动与 Mod。** `ExecuteVeryEarly` 用新 `SettingsSave` 代替从磁盘读设置，随后仍调用 ModManager。CLI 走自己的初始化入口，显式开 TestMode、传空 Mod 设置并用虚拟档案与默认偏好。原版 `ModManager.Initialize` 的测试跳过发生在记录配置之后。测试开关特许初始化时，`TryLoadMod` 的五个站点仍区别文件 DLL、PCK、DLL 初始化和测试回调。常规无 Mod 单人局不进入这些已接受 Mod 的装载枝。`ModManager.ResetForTests` 与 `RunRngSet.GetMockInstance` 都无固定 DLL 内的直接方法引用，后者的空 seed mock 不可据此归因给真实运行的随机数流。 [CLI 启动](../../../../vendor/sts2-cli/src/Sts2Headless/Runtime/RunSimulator.Initialization.cs)
- **读档与榜单。** 原版 `RunManager.SetUpSavedSingleplayer`（`060097a8@IL_003d`）会直接调用 `IncrementNumReloads` 并将加一后的值传给 `InitializeShared`。TestMode 跳过即时写盘，仍更新内存值；`forceInTest` 可以恢复这次写盘，且保留单机／主机条件。当前 CLI 读档也调用这个原生入口。实际异常退出后磁盘计数如何体现尚无行为对照。Null 平台榜单在构造和刷新时读本地 `leaderboards.save`，该分支只影响离线榜单历史；对应写分支已有 `test-returns-void-at-entry` 形状。 [CLI 读档](../../../../vendor/sts2-cli/src/Sts2Headless/Persistence/RunSimulator.Persistence.cs)
- **区域语言与资产。** 设置语言时本地化信息同步换入，推迟的是 `TriggerLocaleChange` 内的 Godot locale、已订阅回调及 GC。原 DLL 的直接订阅入口为 `LocString.SubscribeToLocaleChange`（`06004acd@IL_0006`）。回调递交与当前可见文本的时序尚未实测。字体替换只处理界面主题。主菜单、局、幕、房及战斗路径涉及不同的资源集合和缓存动作；这些分支能解释为何图形或相关表面缺少资源。是否丢失决策所需内容仍须核对各消费者。`LoadRoomCombatAssets` 的已生成怪物校验不受其内部路径枚举的测试旁路影响。
- **过渡、输入与调试。** `RoomFadeOut` 先置 `InTransition`，仅随后淡出和遮挡输入受测试条件影响；`RoomFadeIn` 的提前返回还跳过复位。原版 `NInputManager` 的热键、Fkb、未处理输入均读这个标志（`060086f9` 至 `060086fb` 的 `IL_000a`）。常规房间旅行由 `RunManager.FadeIn/FadeOut` 负责，TestMode 在外层选测试委托，可将这两个内部站点与模型的房间选择规则独立看待。调试控制台的普通测试工厂直接返回空，生命周期站点仅在已有节点时生效。径向模糊 `Activate` 只触发视觉覆盖层和 tween。

本次用固定程序集复验归属和分支，保留语言回调、读档即时写盘、资源消费者相关的行为验证缺口。没有启动游戏。
