# 直接卡牌预览与变形披露

固定 Steam build `24724944`，原版 `sts2.dll` SHA-256 `9cb4f1ad8c9f284aa8fec3122ffd6d780bbf543d875c817abdd12ff63fbf12b4`。对 `CardCmd.Preview` 的 13 个调用点、`PreviewInternal` 的 4 个调用点逐项核对了所选实例、效果发生时机和发布范围。变形是另一个原生入口。 [直接调用逐项结论](preview-sources.tsv) · [原版完整调用签名归属](native-callers.tsv)

## 直接预览

`PreviewInternal` 需要实际有牌堆的本地卡、非 TestMode、战斗未处于结束阶段，以及相应 UI 容器。任意预览容器合计已有超过 50 个子节点时提前返回。HorizontalLayout 的普通容器已有超过 5 个子节点时转用 MessyLayout。卡过多还有超出屏幕的风险。EventLayout、GridLayout 只允许非战斗牌堆。创建 `NCard` 后在实际 `PileType` 下按 `CardPreviewMode.Normal` 刷新，之后才启动飞牌与遗物闪烁。`Preview(list)` 在正常展示分支依次读取当前实例。相同名称、相同牌面且不同实例仍可各生成一张预览。空列表不展示。`PreviewCardPileAdd` 的实际成功过滤与飞牌参数另审。 [相关原生规则](../../rule-ledger/RULES.md)

两个固定的 `Preview(list)` 调用点只有一个能画出来。`ChainsOfBindingPower.AfterCardDrawn` 是 `AfflictAndPreview<T>` 的唯一原版调用，以 `CardPreviewStyle.None` 传入当步所抽卡。原生仍施加 Bound，该样式跳过 `Preview(list)`。Stone Cracker 在 `CombatRoom.StartCombat` 完成 `SetUpCombat` 后收到 `AfterRoomEntered`，按真实 CombatCardSelection 洗牌并截取至多两张可升级的抽牌堆副本。两张均先升级，随后以列表当前顺序分别展示。Biiig Hug 在持有者洗牌后插入并展示一张真实 Soot，所选堆位置没有展示。Hidden Gem、Drain Power 和已有的出牌披露可复用实际单卡入口。其余三条事件与五条遗物单卡路径属牌组附魔、降级或收尾，场景和操作关联仍待独立验证。 [出牌披露的既有来源](../../rule-ledger/RULES.md) · [手牌队列和时间边界](../../../../../issues/schema-011.md)

## 地图淡出与 Stone Cracker

`NMapScreen.TravelToMapCoord` 等待 `RunManager.FadeOut` 完成后进入地图格，等 `EnterMapCoord` 返回才启动 `RunManager.FadeIn`。实际这两条经过 `NTransition.RoomFadeOut` 和 `RoomFadeIn`。正常模式和快速模式均会在进房前达到全屏不透明。淡入启动后才将 `SimpleTransition` 的 alpha 在 0.8 秒或 0.3 秒内降至零。Instant 跳过 RoomFadeOut 的遮罩动画，也跳过 `Cmd.CustomScaledWait`。RoomFadeIn 的 Instant 分支先清零简单遮罩，随后有效 shader 路径仍会将 alpha 设为 1 并启动动画，因此不能用模式名称推断整段遮罩状态。地图旅行调用默认 `showTransition: true`。

`NCombatRoom._Ready` 先将整个 CombatUi 隐藏。活动房间在 `_EnterTree` 订阅 `CombatSetUp`，`CombatManager.SetUpCombat` 的同步末尾事件使 `NCombatRoom.OnCombatSetUp` 调用 `Ui.Activate`，在 Stone Cracker 回调之前重新显示 CombatUi。`AnimIn` 只启动手牌、能量和牌堆控件的动画。横排预览容器是 `CombatUi` 的独立子节点。原版场景的 `RootSceneContainer` 在 `GameTransitionRect` 之前，后者的全屏 `SimpleTransition` 可遮罩此牌面及战斗 VFX。卡牌与气泡没有独立的跨遮罩 CanvasLayer。

Stone Cracker 请求绘制后等待 Normal 1.0 秒或 Fast 0.5 秒，整个 `AfterRoomEntered` 监听器链仍须结束才能返回到淡入入口。牌面 tween 从零缩放至全尺寸用 0.25 秒，默认再等 1.2 秒启动飞牌。飞牌开始后移动缩小，并使用表现 RNG 决定速度。只看最短源码路径，Fast 通常还有展示余量，Normal 开始飞牌时淡入可能尚未结束。调用点无法证明每次实际渡过了遮罩、牌面飞离之前的可读时段或与其他动画的空间关系。当前保留原版升级效果和原生探针，地图旅行回执不提供 Stone Cracker 的卡牌批次。

`CombatRoom.StartCombat` 先等 `AfterRoomEntered` 整条链完成，再启动首回合任务。该任务由 `AfterCombatRoomLoaded` 启动后异步运行。战斗开始还有 1.0 秒或 0.5 秒的模式等待，随后自动出牌完成才可能调用 Whispering Earring。气泡先展开，再停留至少 1.0 秒后退出。因此原生入口顺序为 Stone Cracker、Whispering Earring，气泡并非必须在地图淡入前生成。瞬时遮挡及两个画面的玩家可见先后缺少独立图形证据。保留原有耳环回执，本次不合并两种来源。 [耳环来源](../../talk-disclosures/README.md)

局部 PCK 读取校验了下列资源，目录 SHA-256 与固定原版记录相同。 [原版资源身份](../../README.md)

| 资源 | 目录 MD5 |
| --- | --- |
| `scenes/game.tscn` | `dc9a89798eb1bb38e23563866e746ac5` |
| `scenes/rooms/combat_room.tscn` | `f09ee4aba1a1584abac2f5825f18a12d` |
| `scenes/combat/combat_ui.tscn` | `8145d156acd3e63c898712601ec19a09` |
| `scenes/vfx/vfx_speech_bubble.tscn` | `ddb611bcdc3a896a4ff490e3d1278bcb` |

早期生产者 `f39246b77413f48ef25e428e6bd42770ac1aab7ef7fe21d5718671c2cf2688ce` 的普通／紧凑直调及强制旅行四帧仅用于核对原生列表和触发顺序。现行独立 `Operations.Checks <fork>` 的 `stone_cracker`、`stone_cracker_one`、`stone_cracker_zero`、`stone_cracker_debug_room` 以测试挂钩读取原生实际列表，分别验证两张、一张、零张或调试进房。玩家永久牌组始终不升级，随机流与克隆流相同。定向构建 `9e81cc15af9a6c407d94c69859ffd5719df96c48d91c22945e9074e01caa8ff7` 用一次地图旅行核对同时持有两种遗物时仍只有原有耳环单源回执。 [CLI 负控采集](capture-stone-cracker.mjs) · [独立原生探针](../../../../../vendor/sts2-cli/tests/Operations.Checks/NativeStoneCrackerDisclosureChecks.cs)

## 变形的不同显示边界

通用 `CardCmd.Transform(IEnumerable<CardTransformation>)` 不调用 `Preview`。按来参依次取得实际随机或指定替换，记录当时的牌堆索引并立即移去旧牌。之后才按牌堆类型和这些可能已经移动的索引排序；同 pile 的索引可能相同，不能从原始位置或提交顺序重造原生处理次序。全部替换、添加事件及转换回调之后才按这一实际次序建立 VFX。`AfterCardGeneratedForCombat` 在 VFX 创建之后触发，但部分动画仍在播放。

- Deck 批量示例是 Claws 和 Leafy Poultice。前者的确定查阅预览在选择器另有来源，结果披露需要绑定原生选中与 VFX。Astrolabe 则按提交顺序逐张调用单卡 `Transform`，已验实现不能扩成一般批量排序规则。 [选择器和 Claws](../../selectors/README.md)
- Pandora’s Box 以 `CardPreviewStyle.None` 变形整组，随后通过 `NSimpleCardsViewScreen.ShowScreen` 展示实际 `CardPileAddResult`。修改入组牌的遗物可改变窗口收到的实例，网格还允许查看升级与未升级牌面。[Darv 的结果页](../pandora/README.md)
- Compact 在手牌中执行批量变形，经过 `TryCancelCardPlay`、撤销排队和 `NCardTransformShineVfx`。
- 非手牌 `NCardTransformVfx` 先以 `PileType.None` 渲染旧牌，等待至切换时才在 `NCardTransformShineVfx.UpdateCard` 用新牌当时的 `endCard.Pile.Type` 渲染。若牌离开场景或新牌的堆消失可中断。Charge 在 `TransformTo` 返回后还可能升级抽牌堆里的 Minion Dive Bomb，而非手牌动画并未等待结束。观察 Create 的同一帧只证明发起动画，不能普遍确定实际切换时的牌面；最终牌堆差集也无法给出哪些变更先可见。

可以复算集合。构建 [现用 NativeIndex](../../model-index/NativeIndex.csproj) 后用原版 DLL 运行并传入以下 8 个查询名，与 `native-callers.tsv` 比较。47 条包括 13 条 `Preview`、4 条 `PreviewInternal`、1 条 `AfflictAndPreview`、12 条 `Transform`（3 条包装层）、6 条 `TransformTo`、8 条 `TransformToRandom`、2 条手牌 Shine 工厂引用及 1 条普通变形工厂引用。直接 17 项的 IL 偏移可与规则账本交叉核对。 [规则账本成员](../../rule-ledger/members.tsv)

```text
CardCmd.Preview CardCmd.PreviewInternal CardCmd.AfflictAndPreview CardCmd.Transform CardCmd.TransformTo CardCmd.TransformToRandom NCardTransformShineVfx.Create NCardTransformVfx.Create
```
