# Pandora’s Box 的整批变形结果页

本文中的 `src/schema/` 和 `tests/schema/` 指向历史实现与用例，可从退役前的提交定位。 [历史证据与提交](../../../../../reports/rebuild-evidence.md#node-诊断与历史用例)

固定 Steam build `24724944` 的普通单人游戏中，已解锁 Darv 的玩家可能实际获得 `RELIC.PANDORAS_BOX`。选择这份礼物后，原版先完成整批变形，再向本地玩家打开独立的结果页。原始依据为游戏 DLL `9cb4f1ad8c9f284aa8fec3122ffd6d780bbf543d875c817abdd12ff63fbf12b4`，MVID `57785517-0b16-42b9-8b36-bad6fb28384b`。[全部结果页调用](sites.tsv) · [牌组变形的其他来源](../direct/README.md)

## 怎样实际取得礼物

1. `ProgressSaveManager.UpdateEpochsPostRun` 检查其他所有 Ancient 均已有 `AncientStats` 后，尝试给予 `DarvEpoch`。`UnlockState.SharedAncients` 在该 epoch 已揭示时加入 `ModelDb.AncientEvent<Darv>()`。`RunManager.GenerateRooms` 用 `UpFront` 打乱并给首幕后各幕分配互不重叠的共享子集，`ActModel.GenerateRooms` 从允许的本幕古神和该共享子集中实际抽一位。到达相应 Ancient 地格时，`RunManager.CreateRoom` 取本幕的 `PullAncient`。单人合法，只在满足解锁和抽取条件的局出现。[幕与古神的来源](../../run-generation/README.md)
2. `Darv..cctor` 在 `IL_00ca` 取得 `ModelDb.Relic<PandorasBox>()`，置入一个只有这件遗物的 `ValidRelicSet`。条件精确为当前玩家的 `RunState.Modifiers` 中没有 `ClearsPlayerDeck` 的成员。正常无修改器的单人局满足。真正的 `Darv.GenerateInitialOptions` 用当前玩家过滤集合，从每组抽一件创建 `RelicOption`，打乱后取两件并加 Dusty Tome，或取三件。`AllPossibleOptions` 是另外的枚举入口。玩家可以在这两条实发分支抽到魔盒，`.flavor` 文案不参与过滤、抽取和提交。
3. `EventOption.FromRelic` 建立实际选项文字。`AncientEventModel.RelicOption` 绑定的 `OnChosen` 等待 `RelicCmd.Obtain(relic,Owner)`，后者完成持有/发现与历史登记并等待此实例 `AfterObtained`。调用返回后才设置 `CustomDonePage` 并 `Done()`。`EventRelicPool.GenerateAllRelics@0349` 另有目录登记。Draft、Insanity、Sealed Deck 中的六个泛型调用均为 `RelicGrabBag.Remove<PandorasBox>()`。`RunManager.FinalizeStartingRelics` 会对开局已有的遗物遍历 `AfterObtained`，此通用机制没有证明魔盒是此处合法初始礼物。

## 屏幕拿到哪些卡

`PandorasBox.AfterObtained` 先从当前 `Owner` 永久牌组按当时顺序取非空且 `IsBasicStrikeOrDefend && IsRemovable` 的实例。基类 `IsBasicStrikeOrDefend` 检查 Basic 稀有度与 Strike 或 Defend 标签。每个实际来源用 `CardFactory.CreateRandomCardForTransform(c,false,Owner.RunState.Rng.Niche)` 生成目标，包装成带有替代实例的 `CardTransformation`，交给 `CardCmd.Transform(batch,null,CardPreviewStyle.None)`。重复查询若再次执行工厂会推进原生随机流。

`CardCmd.Transform` 在战斗关闭期或空组时返回空。它取每张原牌在移除当时的 `Pile` 和下标，移除后按 `PileIndexSort` 排序。相邻原牌可能记录相同下标。处理每个永久牌组替代时，先用 `Hook.ModifyCardBeingAddedToDeck` 的返回值写 `CardPileAddResult.cardAdded`，再加至牌组，等待 `AfterCardChangedPiles`、执行加牌完成和两侧变形通知，并把结果附在列表末尾。Fresnel Lens 对适格新牌可以重新 `RunState.CloneCard` 并施加 Nimble，三种 Egg 对各自适格牌可以给出已经升级的结果。只看工厂候选或比对前后牌组，会遗漏实际修改及来源顺序。[已审变形调用](../direct/native-callers.tsv)

原生结果数大于零且 `LocalContext.IsMe(Owner)` 才调用 `NSimpleCardsViewScreen.ShowScreen`。传入这次真实结果列表和 `relics/PANDORAS_BOX.infoText`。`ShowScreen` 逐项只取 `cardAdded`，保留次序、重复卡和实例当时的升级。页面只展示结果，没有原牌与结果的成对关系，也没有候选抽取顺序或可提交的卡牌引用。空批、非本地持有者和异常中止均不足以发布。TestMode 在这个显示函数开头直接返回 `null`，所以 headless 需要在实际函数边界核对及读取实参，单纯在事件选项或永久牌组计数上判断会混入未发生展示的路径。

## 打开、查阅与关闭

已存两份定点 PCK 资源验证了绑定。`res://scenes/screens/simple_cards_view_screen.tscn`（5,506 B，MD5 `3601d73ae5ef515b41115ea0d6d0b61f`）的 `CardGrid` 实例来自 `res://scenes/cards/card_grid.tscn`（1,726 B，MD5 `c01b35f2be89c7ee9cc683631b09488d`）。后者绑定普通 `NCardGrid`。其 `IsCardLibrary` 为假、`GetCardVisibility` 为 `Visible`，`SortingOrders.Ascending` 直接保留输入顺序。虚拟滚动窗口使玩家可依序查阅整批，同时显示的 holder 数随布局变化。

| 路径 | 固定原版行为 | 对普通结果读出的含义 |
| --- | --- | --- |
| 开屏 | `ShowScreen` 在 `NCapstoneContainer.Open` 设置当前屏幕并添加节点。`NSimpleCardsViewScreen._Ready` 给网格传 `Deck` 和 `Ascending`，用 `gameplay_ui/VIEW_UPGRADES` 标识升级开关。`NCardsViewScreen.ConnectSignals` 将同次 `_infoText.GetFormattedText()` 赋给 `BottomLabel`。 | 指向本次结果的页脚和顺序均可直接验证。升级开关标签是另一项公开文本。 |
| 当前普通牌面 | `NCardGrid.InitGrid@01b8` 用实际结果实例和 `Deck,Normal`。滚动时 `AssignCardsToRow@0042` → `NCardHolder.ReassignToCard@002d` 用同一结果实例和 `None,Normal`。两条均无另一个选定目标。 | 在当前 Darv 事件，同一次读取的普通牌面文字及数值可覆盖全批，具体等价条件见下段。 |
| 可选升级与详情 | `AfterCapstoneOpened` 把勾选清为假，切换鼠标控件可看升级，方向导航会隐藏开关、清除勾选。点击一个 holder 时，`ShowCardDetail@003b` 打开当前已分配 holders 的清单，可前后查阅其中的牌。`NInspectCardScreen.SetCard` 对已升级牌或已打开组升级开关设置勾选。 | 详情取当前牌的 `MutableClone`，开勾时对可升级的未升级牌做 `UpgradeInternal` 并用 `ShowUpgradePreview`，关勾时能对已升级牌 `Downgrade` 并按 `None,Normal` 绘制，同时显示该副本的 `HoverTips`。详情中的对照面不会修改牌组。 |
| 短暂闪示 | `AfterCapstoneOpened` 调度 `FlashRelicsOnModifiedCards`，等下一处理帧后，对当时 holder 对应的 `cardAdded` 遍历 `modifyingModels.OfType<RelicModel>()`，闪示遗物以及其卡牌。 | 只对那一帧找到的 holder 生效；打开时的批次无法证明每张卡都曾在屏上闪示、闪示未被另一个界面遮住，或任何反向归因。 |
| 关闭 | Confirm 调用 `NCapstoneContainer.Close()`，恢复先前 overlays，单人调用 `CombatManager.Unpause()`，本结果节点隐藏并释放。`ShowScreen` 返回屏幕对象，原版的 `AfterObtained` 没有等待关闭或读玩家选择值。 | 玩家查看、切换显示或确认离开不会改变本次变形接纳的成员、数量或次序。 |

固定的 `NCard.UpdateVisuals` 用相同的 `Normal`、目标和模型变量刷新卡及附魔数值预览（`IL_0084`、`IL_00c3`），并调用非虚 `GetDescriptionForPile`（`IL_00e2`）。后者对传入 pile 的分支只涉及 `OnTable`（Hand/Play）和 `InCombat`（`CombatManager.IsInProgress` 且模型所在堆或备用 pile 为战斗堆）。此处实际事件未在战斗中，`Deck` 与 `None` 的两项判断均为假。能量及星星的文字计算也相同，仅 Hand 的费用警示/颜色有特殊分支。因而同一时刻普通结果字段可用于已滚动到的行。若界面驻留期间有新的动作改变模型，后续重绘的快照应单独看待。原生还显示 `UpdateEnchantmentVisuals` 的附魔图标与按 `ShowAmount` 决定的徽标；通用当前牌面字段不能代替这些独立可见元素、升级查看和下一帧闪示。

网格本身的 `NGridCardHolder.UpdateCardModel` 为每张 `IsUpgradable` 的当前结果制作 `MutableClone`，再 `UpgradeInternal`。打开组升级开关时，`SetIsPreviewingUpgrade` 将这个副本切至 `ShowUpgradePreview()`。已经升级、仍支持再升一级的牌，因此可以在网格中查看下一级。详情自己的勾选分支只在原牌尚未升级时额外升一级，其关勾分支则可查看 `Downgrade` 后的对照。这些不同面应注明各自的来源和当前升级级别。

**滚动会影响发现记录。** `NCard.Create` 在节点上绑定实际 `Model` 时，若模型有 `RunState` 或 `CombatState` 且属于本地玩家，触发 `SaveManager.MarkCardAsSeen`。`ProgressSaveManager.MarkCardAsSeen` 先更新进度，在真正首次发现时还写入玩家的 `DiscoveredCards`。初次绑定包括已预分配的卡行。以 1920×1080 逻辑视口为例，原生顶部预留 80，滚动区左右预留 150/200，卡尺寸 `300×422 × 0.8`，间距 40。`Columns` 为 5，`CalculateRowsNeeded` 为 `ceil((1000 + 40) / (337.6 + 40)) + 2 = 5` 且受实际总行数限制。首批最多绑定 25 张。滚动复用 holder 后，其他结果可以在新绑定时触发发现。全批可查阅不能单独证明第 26 张及后面新定义已自动计入图鉴。其他尺寸应按原生几何重新计算。

`ActiveScreenContext.GetCurrentScreen` 会优先返回显式模态窗口或卡牌详情，局内通常优先返回当前 capstone，其次才看地图、overlay 和房间。`Open` 会先关闭已有 capstone 并隐藏普通 overlays。直接 Darv 回调随后更新现有 Ancient 页，仍须玩家点击房间 Proceed 才旅行。这里能确认原生普通结果页的内容、查阅能力及确认操作的效果；其他调用上下文中过场或并发模态的可见性，以及顶栏操作独立的合法域，需要各自的来源。[Darv 的后继页](../../ancient-completion.md)

## 模型在何时获得哪些信息

在 Darv 当步选择魔盒，普通和紧凑发布均从同一次原版调用取得结果。非空批次形成一条 `card_result_batch`，含页脚、原生顺序的牌面和各自可查的对照。关闭页面的确认没有选牌含义。消费者把批次写入这次提交的历史，地图轮询和同请求重放沿用此前记录。空批没有结果页。[桥接入口](../../../../../vendor/sts2-cli/src/Sts2Headless/AutoSpirePandorasBoxDisclosure.cs) · 回执与模型读回（`tests/schema/pandora-box.mjs`）

六个定向原生用例覆盖 0、1、9、34 张结果。正常 Darv 选项生成的九张中有两张 Bloodletting，两张实际入组牌带 Nimble 2。模型读到四张可查下一级和五张可查基础面的牌。34 张无 Bing Bong 的用例中，初始 25 个卡位新增发现 22 种，后段还有七种未发现。六份用例中结果读取自身均未额外消耗 Chaotic RNG。原版变形仍每个来源消耗一次 Niche RNG。[原生检查](../../../../../vendor/sts2-cli/tests/Operations.Checks/NativePandorasBoxDisclosureChecks.cs)

Bing Bong 会在变形中另行预览新加入的牌。能证明预览容器有余量时，同一组 34 张结果实际登记 29 种新发现。容量上界已达饱和时，初始网格能保证 22 种，另七种的发现状态未知。此时仅卡牌卷标为未提供，其他三卷各保留自身状态，结果批次仍有全部 34 张。定向检查随后调用原生发现入口登记这七种牌，再从新修订查询图鉴。两种传输都恢复了卡牌卷，独立读回的历史仍保留之前的未知状态，整段只有一次策略选择。CLI 采用固定的 1920×1080 初始布局。原版主动滚动可带来额外发现，CLI 尚未表达这次交互。下一帧闪示的来源与时序也仍待核实。[发现与查询](../../../../../vendor/sts2-cli/src/Sts2Headless/AutoSpireCompendium.cs) · 冷读回归（`tests/schema/pandora-box.mjs`）

本机 `.local/bridge-20261118/native-observation/pandora-box/` 保留每份原始回执及实际加载的程序集身份。零张、单张和无 Bing Bong 的 34 张来自隔离 Release `8ecb7cea…`，九张和预览容量可证的 Bing Bong 对照来自 `9e3fb43c…`，容量不明和后续恢复来自工作区标准 Release `7a5f22a1…`。六份均使用本文所列原版 DLL。

## 复算完整方法引用

固定 DLL 只有一项 `NSimpleCardsViewScreen.ShowScreen` 声明和一个方法引用。实际调用在 `PandorasBox/<AfterObtained>d__4.MoveNext@IL_00f5`。`ShowScreen` 自己的 LINQ 投影委托读取 `cardAdded`；提取器枚举全部嵌套类型、全部方法体、所有携带 `MethodReference` 的指令，按完整声明类型及方法名纳入所有重载，输出包含参数及返回类型的签名。原版的 Godot `GetGodotMethodList`、`HasGodotClassMethod`、`InvokeGodotClassMethod` 也没有为这个静态结果入口绑定字符串调用。

从仓库根运行以下命令，使用本机同主版本 .NET SDK 和运行时。生成过程读取游戏 DLL 一次，无需开局或解包场景。

```sh
audit=specs/scene-action-schema-20261117/native-audit/card-previews/pandora
build_dir=$(mktemp -d)
dotnet build "$audit/Pandora.csproj" --artifacts-path "$build_dir" -p:AuditTarget=net11.0 \
  -p:CecilDll="$PWD/.local/cache/nuget/mono.cecil/0.11.6/lib/netstandard2.0/Mono.Cecil.dll"
dotnet "$build_dir/bin/Pandora/debug/Pandora.dll" vendor/sts2-cli/lib/sts2.dll.original > "$build_dir/sites.tsv"
diff -u "$audit/sites.tsv" "$build_dir/sites.tsv"
```
