# Darv 的完成页与地图继续

在固定原版 Steam build `24724944` 中，Darv 的 Astrolabe 选择结束后确实存在可见的 **Proceed／继续** 按钮。单人普通路径中，它只打开可旅行的地图。三个变形结果先通过原生牌面预览呈现，完成页不增加对白或描述正文。CLI 将这个单一路径合入 `map_select`，并在确认选牌的回执携带三个结果。结论适用于这里核对的 Darv、固定原版 Ancient 布局、英文及简体中文。

## 从选牌到界面

1. `Darv.GenerateInitialOptions` 将 Astrolabe 生成为普通 `RelicOption(relic)`。`AncientEventModel.RelicOption` 等待 `RelicCmd.Obtain` 后才调用 `Done`。`Astrolabe.AfterObtained` 先等待永久牌组选出三张，然后以选中顺序升级并执行三个 `CardCmd.Transform`。完成页因此属于同一次确认后的时点。见[现有三对原生检查](../../../vendor/sts2-cli/tests/Operations.Checks/NativeAstrolabeDisclosureChecks.cs)。
2. `AncientEventModel.Done` 更新古神选择历史，再调用 `SetEventFinished`，本例使用 `ancients:DARV.pages.DONE.description`。`EventModel.SetEventState` 在选项清空时先置完成，再触发 `StateChanged`。`EventRoom.OnEventStateChanged` 在所有参与者完成时将房间标为 pre-finished 并触发保存。
3. 原版 `NEventRoom.RefreshEventState` 先尝试更新描述，再执行 `NAncientEventLayout.ClearDialogue`，移除开场对话节点。`NEventRoom.SetupLayout` 只在 Ancient 初始化且未标记 pre-finished 时挑选开场对白。`NEventRoom.SetOptions` 根据完成状态构造一个可见的 `PROCEED` 操作，它不在模型清空后的 `CurrentOptions` 里。
4. `NEventRoom.OptionButtonClicked` 直接调用这个 `IsProceed` 选项关联的 `NEventRoom.Proceed`。它设置地图可旅行并打开地图，不重做变形，也不推进楼层。地图的 `OnBackButtonPressed → Close` 关闭覆盖层，不会恢复对白或重新写入完成状态。原生 `EventRoom.Exit` 发生在真正离房时，会等待未完成选项任务并做清理。CLI 则在检测到完成时执行 `ProceedFromRoom`，必要时直接切到 `MapRoom`，随后返回 `map_select`。见 [EventChoiceState](../../../vendor/sts2-cli/src/Sts2Headless/Presentation/RunSimulator.EventState.cs#L17) 和 [ProceedFromRoom](../../../vendor/sts2-cli/src/Sts2Headless/Simulation/RunSimulator.Navigation.cs#L61)。

## 可见正文核对

`NEventRoom.SetDescription` 要求 `LocString.Exists()`。`GetDescriptionOrFallback` 只在描述对象为 null 时换成错误文本，Darv 的 Done 键对象已经存在。即使将来资源增加这个键，固定原版 `NEventLayout.SetDescription` 也只写自身 `_Ready` 加载的 `%EventDescription` 节点。Darv 继承 `AncientEventModel.LayoutType.Ancient`，固定布局没有这个节点，开场对白使用另一个容器。`PROCEED.title` 在两个语言文件各自存在。

核对使用 SHA-256 `9cb4f1ad8c9f284aa8fec3122ffd6d780bbf543d875c817abdd12ff63fbf12b4` 的原 DLL 和 [固定原版 PCK 目录](README.md)。仅定点读取了两份本地化文件与 Ancient、EventRoom 两个布局，检查原生目录内 MD5。两份原版本地化和 fork 同名资源逐字节相同。

| 原版资源 | MD5 | 结果 |
| --- | --- | --- |
| `localization/eng/ancients.json` | `1a9ca5b938cf69ed7c0dd4aad02c01d6` | 无 `DARV.pages.DONE.description`，`PROCEED.title` 为 `Proceed`。 |
| `localization/zhs/ancients.json` | `8fb883bab5b7aff835ba14d54dbeea7f` | 无 `DARV.pages.DONE.description`，`PROCEED.title` 为 `继续`。 |
| `scenes/events/ancient_event_layout.tscn` | `29f3ca2b9520380b4ca22f69be563cd9` | `NAncientEventLayout` 有选项和独立对白布局，无 `EventDescription` 节点。 |
| `scenes/rooms/event_room.tscn` | `2520ac2cc80913d648362f8b2b001f58` | 根节点绑定 `NEventRoom`。 |

既有 `.local/bridge-20261118/native-observation/astrolabe/{default,policy}.json` 在两种 CLI 模式均记录 `card_select → map_select`，确认回执带三对 `card_cmd_transform_astrolabe_v1`，随后 `get_state` 复读地图时没有再发。没有新开局或运行 GUI。若调查其他古神，应独立核对其实际选项委托、结束键、布局和对白调用，以及是否包含另一个可提交的后继。单见 `IsFinished` 或 `.pages.DONE.description` 键不能证明玩家见过对白。
