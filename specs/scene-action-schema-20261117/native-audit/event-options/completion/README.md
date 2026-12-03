# 原生事件完成页

固定 Steam build `24724944`，原版 DLL SHA-256 `9cb4f1ad8c9f284aa8fec3122ffd6d780bbf543d875c817abdd12ff63fbf12b4`。[IL 索引](sites.tsv)包含 60 个所有者的 119 处 `SetEventFinished`、29 处 `SetEventState` 调用和 9 处 `EnterCombatWithoutExitingEvent` 调用。索引还登记布局覆写、后续恢复和清理方法。最后一列是同方法中的最近页面字符串提示，复合、参数传递及多分支位置必须再核原方法。

## 原版显示与完成条件

- `EventModel.SetEventFinished` 先以空选项调用 `SetEventState`。后者先更新 Description，再把 `_isFinished` 置为真，随后通知 `StateChanged`。`EnsureCleanup` 在通知之后。原版 `NEventRoom.RefreshEventState` 先显示描述，再清除旧选项并为完成事件插入单独的 Proceed。画面的 `Proceed` 只启用并打开地图。CLI 已自动执行对应离开，因此可把当时读取的描述交给本次执行回执。
- `NEventRoom.SetDescription` 仅使用当前已存在的本地化键，并叠加拥有角色、本局 `IsMultiplayer` 和事件变量。原版 PCK 的 `scenes/events/default_event_layout.tscn` 有 `%Title` 与 `%EventDescription`。`ancient_event_layout.tscn` 没有 `%EventDescription`，古神结束键不表示曾出现完成正文。`combat_event_layout.tscn` 有 `%EventDescription`，没有 `%Title`。`NCombatEventLayout.HideEventVisuals` 在进入事件战斗时隐藏正文与选项。取证仅从 PCK 读这三个 TSCN，未读取整包素材。
- Default 布局的结果正文常用 `<事件>.pages.<页>.description`。`Trial.SetTrialFinished` 在 `0600370f@002a` 使用同一事件的 `TRIAL.trialResult` 包装之前选定的本地化结果。标题保持同一原生模型。`SlipperyBridge.HoldOn` 可先切换到新页，后来出现的 Overcome 仍用 `INITIAL` 选项键。`AbyssalBaths` 的选项还能共享 `ALL` 段，提交来源取实际选项和当前页面。没有从选项命名推导结果页。
- Combat 布局已证实的同次直接完成是 The Lantern Key 的 ReturnTheKey，`0600a6dd@008b`。它先给予金币、再刷新正文，未进入战斗。只发布实际正文。KeepTheKey 产生下一页，随后 Fight 走 `060036dc@0046` 进入战斗。The Architect 有独立对话及终局路由。PunchOff 的 Nab 先实际开放奖励，之后才可能返回原布局显示结果。这条跨奖励边界的纯正文未由本次通道发布。
- 唯一找到的未完成事件通用 `PROCEED` 分支是 `RelicTrader.GenerateInitialOptions` 的零可交换遗物回退，回调仍走普通 `SetEventFinished`。固定常规生成要求每位玩家已有至少五件可交换遗物，故用受控入口验证 `advance` 归属。原生自动 Proceed 与这个事件自身提交的 `PROCEED` 是两个不同步骤。

## 发布边界

正常 `choose_option` 在实际原生调用期间监听当步活动事件，在 `StateChanged` 捕捉真正完成的新正文。实际返回地图、运行仍相同且原生操作已完成后，才由回执发布 `event_completion_page_v2`。来源携带当时的原生事件、页面、选项键和对应的选项引用及下标。动作入口或强制 `advance` 产生后继修订后，把实际起点和后继分别写入回执的 `before_revision` 与 `after_revision`。强制步骤再把回执从后继移到对应步骤，查询相同修订不重发。已有 v1 Overcome 帧仍按旧作用域读取。

Headless 会在实际格式化之前把某些嵌入文本降级成本地化键。复用原版事件正文的角色等覆盖规则，并仅在已定位的插入点恢复对应表中已经绑定的文本。Aroma of Chaos 和 Sunken Treasury 读取角色文本，Ranwid 和 Stone of All Time 读取当时已绑定物件的名称，Trial 读取实际已经选定的结果键。没有用将来对象或生成器补正文。无法渲染出非空正文、仍含无法解析模板、布局未显示正文、加载或进入已有结束事件均缺少这项披露。默认布局还要求显示标题。

## Self Help Book 的卡牌选择

三条阅读选项把各自的完成描述传进 `SelectAndEnchant`。原版在同一原生任务内先等待 `FromDeckForEnchantment`，收到提交后附魔所选牌，再在 `0600a67f@0137` 调用 `SetEventFinished(finalDescription)`。Read the Back、Read Passage 和 Read the Entire Book 分别绑定 Sharp、Nimble 和 Swift，附魔量均为 2。没有可用选项时，原版 `NO_OPTIONS` 仍按直接 `choose_option` 完成页处理。

实际 `choose_option` 返回必选的单张牌组网格后，在原生选项任务与当前选择请求任务间保留轻量绑定。当前选择的 `event_origin` 只携带已经公开的页面、选项、语言和标题。下一次有效的 `select_cards` 仅能消耗同一运行、房间、事件、描述对象和两个任务对应的请求。解析出的下标必须是当前网格中的唯一标准十进制索引。监听从这次提交唤醒选择任务前到当步返回结束，在两个决策之间只保留任务绑定。

原生请求实际返回同一张牌、该牌仍在牌组且已得到对应附魔、原生选项已完成、显示了配对结果页并直接到地图时，回执发布 `self_help_book_selection_completion_v1`。来源绑定选项与当前所选牌引用，修订由与直接 v2 相同的发布入口写入。两个生产作用域均按真实执行后继绑定。其他牌组选项没有新增绑定分配。Crystal Sphere 的独立盘面、战后 `Resume` 与跨奖励边界的结束页仍缺少对应完成动作的来源证明。

## 复验

按[原生检查](../../../../../docs/engine.md#原生检查)构建并运行 `Operations.Checks` 的 `event_completion_sources` 和 `event_completion_sources_zh`。两项各用一个受控短链核对相同的事件选择路径。

历史夹具由 vendor 提交 `5e5a309c9b6bd4091b83784064ad54a5443496d3` 的 `tests/test_event_completion_native.mjs` 生成，输出路径由 `AUTOSPIRE_EVENT_COMPLETION_CAPTURE` 指定。

历史普通英语与紧凑中文样本均通过旧验证，两套都核对 Slippery Bridge 后续页的 Overcome 实际减一张牌，Sunken Treasury 实际增加金币并解析当前角色的整句本地化插入，Lantern Key ReturnTheKey 增加金币并省略不存在的标题，以及原生 Relic Trader 的一步 `advance`。Self Help Book 的 Read the Back 在打开选牌时只增加来源记录，拒绝空提交，实际选牌后同一牌组实例获得 Sharp 2，只有这次提交返回完成页。Read Passage、Read the Entire Book 的配对核对了固定原版方法，实跑采用 Read the Back。已有进入战斗、Neow 和未完成中间页保留为负例。每个正例随后读取相同修订，回执字段不重复。

最新实际帧包含两端修订。普通与紧凑回执新增的未压缩 UTF-8 JSON 分别为 Slippery Bridge 563 / 557 B、Sunken Treasury 890 / 923 B、Lantern Key 611 / 602 B、Relic Trader 单步 518 / 524 B、Self Help Book 811 / 806 B。Book 选牌观察的来源另增加 212 / 210 B。采样生产者 SHA-256 `29a9525f5ef02b3e4a1ecd8294623377c5aec98f8fa566cbf8cd4ba234a20d43`，捕获文件 SHA-256 `9d4a5081a86328484f63d9952057bf9da36841c488b9e210b7cf6db66636e624`。这些数字衡量的是发布字节增量。

从本目录使用现有 Mono.Cecil 和本地 .NET 9 可重算 IL 索引。

```sh
dotnet build EventCompletionSites.csproj "-p:CecilDll=$CECIL_DLL"
dotnet bin/Debug/net9.0/EventCompletionSites.dll /path/to/sts2.dll.original > /tmp/event-completion-sites.tsv
diff -u sites.tsv /tmp/event-completion-sites.tsv
```
