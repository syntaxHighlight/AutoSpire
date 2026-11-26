# 加入牌堆时的原生卡面预览

固定 Steam build `24724944`，原版 DLL SHA-256 `9cb4f1ad8c9f284aa8fec3122ffd6d780bbf543d875c817abdd12ff63fbf12b4`，MVID `57785517-0b16-42b9-8b36-bad6fb28384b`。扫描完整程序集所有方法体，得到 `CardCmd.PreviewCardPileAdd` 的 70 个直接调用。37 个传单 `CardPileAddResult`，33 个传 `IReadOnlyList<CardPileAddResult>`。全部是 IL `call`，没有相关方法指针或虚调用。69 个方法体分布在 64 个外层类型。同一处直接调用可在循环中多次实际发生。Distinguished Cape 同一方法体中的两个调用有不同偏移，先发诅咒批，等待 0.75，再发 Apparition 批。[原生调用点](sites.tsv) · [70 条来源、调用方门槛和顺序](provenance.tsv)

## 实际公开哪些对象

1. 两个重载都要求处在 Release 的非 TestMode 路径，且 `CombatManager.IsEnding` 为假。对单条或批中每条独立检查 `success` 与 `LocalContext.IsMine(cardAdded)`，然后将同一个 `cardAdded` 和 `modifyingModels` 中的遗物交给 `PreviewInternal`。批按结果容器自己的迭代顺序前进。失败、远端、默认值的行不占成功预览位置。
2. `LocalContext.IsMine(CardModel)` 要求卡非空、为可变实例，并通过所有者的 `NetId` 与本地网络 ID 匹配。它无需判断创建者，规则可显示怪物、伙伴或敌方 Power 为本地玩家生成的牌。不同玩家所有的牌在此入口被筛掉。这个判据没有核对 `RunState` 对象身份。使用引擎适配器发布时还应确认对象确属当前活动局及接收它的本地玩家，避免把旧局的相同网络 ID 当作当前身份。
3. `PreviewInternal` 再检查 `card.Pile`、TestMode、结束战斗状态、本地所有权，并将当步 `card.Pile.Type` 用于选择容器和渲染。没有牌堆的结果直接返回。Horizontal 与 Messy 对战斗牌堆走 `NCombatRoom.Instance.Ui`，对非战斗牌堆走 `NRun.Instance?.GlobalUi`。Event 和 Grid 只接受非战斗牌堆，传战斗牌堆会抛错。初选非战斗容器为 null 即返回。战斗侧直接取已挂载的 combat UI，应以有效活动场景为前提。`IsEnding` 不能用 `IsInProgress` 替代。Pael’s Tooth 在原生 `AfterCombatEnd` 把牌加回永久牌组时，`IsInProgress` 已清除，`IsEnding` 也为假，仍可使用 Run UI 的预览容器。
4. `NCard.Create` 使用结果对象，默认 `ModelVisibility.Visible`。它的同一个实例用 `UpdateVisuals(实际 pileType, CardPreviewMode.Normal)` 渲染。标题、动态描述、当前费用、升级和附魔外观可由显示当步的牌面读到。不能用原入参、`oldPile`、`targetPile`、结算后牌组或未来牌堆重建这张实际牌。Deck 首次加入可被 `Hook.ShouldAddToDeck` 拒绝，也可被 `Hook.ModifyCardBeingAddedToDeck` 换成不同模型。Hand 满时 `CardPileCmd.Add` 把实际牌置入 Discard，而结果的目标字段仍记录请求的 Hand。`AfterCardChangedPiles` 和生成 Hook 在返回调用方前还可能再次移动、修改或衍生卡牌。非活动战斗的通用 `Add` 路径也可保留 `success` 标记而未执行搬移，所以实际 `Pile` 判定有独立意义。
5. `modifyingModels.OfType<RelicModel>()` 仅在后续 tween 回调触发 `FlashRelics`，依实际回调给牌面闪遗物图标。其他修改者不走这条视觉通道。只观察到原生调用前缀时，不能声称该回调已发生，也不能把结果结构里的完整修改者列表作为已见信息。

## 容器和动画边界

`GetTotalCardsBeingPreviewed` 合计当前 Combat 的 Horizontal、Messy，以及 Run 的 Horizontal、Messy、Event 和 Grid 六个容器中仍存在的节点。合计大于 50 时拒绝下一张，等于 50 时仍可尝试加入一张。Horizontal 目标已有超过 5 个子节点才把该张改送 Messy。批大小大于 5 的 Horizontal 仅记录警告，既不会预截断，也不会提前全批改用 Messy。原始请求布局有 Horizontal 61、Messy 3、Event 4、Grid 1，另有一处按状态卡批长度选 Horizontal 或 Messy。

同一批可以在过滤与动态容器占用后只显示部分。Horizontal 和 Grid 的排布以容器中的子节点序为基准，Grid 还受视口宽度约束。Messy 使用 `Rng.Chaotic` 取位置。Event 有独立容器。可保留的是已确认调用及其中有效结果的相对插入顺序，原始列表位置、后续落牌顺序、屏幕坐标、同时性、像素遮挡与玩家实际看到了多久都需要额外证据。

`PreviewInternal` 创建卡节点后起缩放 tween，随后闪遗物，再按该请求的时间尝试将原节点交给飞行效果。飞向的牌堆可在回调时按 `card.Pile` 再读取。目标 VFX 容器缺席或 `NCardFlyVfx.Create` 不能构造时，原节点直接移除。飞行动画以独立的随机参数、帧时间、节点生命周期与取消处理推进。TestMode 没有实测的节点生命周期，不能从等待秒数、工具回执边界或成功加入牌堆推算当前仍在的预览数。计算容量上界时，可以在活动局内累计有证据的可能占位，未知写者保留为未知。

## 入口分母与反例

70 条分为普通永久牌组 37、战斗 25、运行修饰器永久牌组 6、多人限定永久牌组 1、战后永久牌组 1。普通组含遗物获得、事件分支、选牌后实际加入、休息点克隆及特殊卡牌奖励。战斗组含普通出牌、怪物攻击、Power 生成、首回合遗物和通用状态卡 helper。写入牌堆和调用预览之间可嵌套其他预览。Soulbound 和 Bing Bong 分别可能在外层正在等待生成与搬移时先发自己的预览；测试时应根据实际调用顺序保留它们。每行的准确来源与门槛见逐点表。

- Severance 实际加入 Draw、Discard、Hand 三张 Soul，直接预览批只含 Draw、Discard 两个结果。Bing Bong 和 Hoarder 预览的是各自的新克隆。Hefty Tablet 允许跳过所选 Rare，此时依然预览成功加入的 Injury。Sea Glass 或事件网格零张提交时没有加入预览。Tinker Time 只在确定 rider 后预览已配置的 Mad Science。Trash Heap 只公开抽中的一张，不披露固定十项的未抽中牌。Reflections 的 Deck 克隆循环和随后追加 Bad Luck 有不同调用路径。
- `AddToCombatAndPreview` 有 17 个外部调用与一个重载转发。按每个目标的 Player 或 PetOwner 创建状态卡，已死玩家跳过，无 CombatState 没有可显示行，仅本地且所请求的目的地为非 Hand 才提交批。Withering Presence、Myte 和 Mecha Knight 请求 Hand，因此这三路不会在此 helper 调用 `PreviewCardPileAdd`，满手导致实际落入 Discard 也不改变此前置条件。Tea of Discourtesy 请求 Draw 随机插入，其余 13 个外部来源请求 Discard。Hand 的普通加入动画与这里的披露是独立入口。
- 其他 26 个辅助调用包括 CardPileCmd 批诅咒的 5 个入口和具体诅咒包装的 17 个入口，Brain Leech 与 Room Full of Cheese 各一次调用事件网格 helper，Bugslayer 两个分支各调用一个不同封闭类型的加入 helper。四个外部直接批诅咒分支分别提供 Field of Man-Sized Holes 的 Normality、Lost Wisp 的 Decay、Unrest Site 的 Poor Sleep 和 Wellspring 的实际数量 Guilty。单卡诅咒 helper 包括水晶球、Trial 等选项，也包括 Calling Bell 等遗物效果。子路径仍复用共用结果过滤。 [44 个辅助入口位置](helpers.tsv)

普通 `CardCmd.Preview`、升级、替换、普通搬牌动画、选择器、独立卡面与敌人出牌也可公开信息。这里的 70 个点精确限定 `PreviewCardPileAdd` 的输入边界，不足以枚举所有可能预览或所有容器写入。此专项为固定发行版静态核对，没有图形逐帧实测。

## 复算

读取本机原版安装的程序集或同一身份的已保留副本。下面的 `CECIL_DLL` 指向本机 Mono.Cecil 0.11.6。用 .NET 9 SDK 可省略 `-p:AuditTarget=net11.0`。输出每个调用点的外层类型、完整方法、token、IL 偏移、操作码及准确签名。最后一列为调用前一条 IL 指令，可复核请求布局常量，条件布局另查 helper 方法体。验证同时与既有规则台账和逐点审计求双向差。

```sh
audit=specs/scene-action-schema-20261117/native-audit/card-previews/pile
out=$(mktemp -d)
dotnet build "$audit/PilePreviewIndex.csproj" -p:AuditTarget=net11.0 -p:CecilDll="$CECIL_DLL" --artifacts-path "$out"
for part in sites helpers; do
  dotnet "$out/bin/PilePreviewIndex/debug/PilePreviewIndex.dll" vendor/sts2-cli/lib/sts2.dll.original "$part" > "$out/$part.tsv"
  diff -u "$audit/$part.tsv" "$out/$part.tsv"
done
node "$audit/verify.mjs" "$out/sites.tsv" "$out/helpers.tsv"
```

用 ILSpy `-t` 对第一列的 `MegaCrit.Sts2.Core.` 外层类型可以重新定位对应方法和局部条件。共用判断另查 `Commands.CardCmd`、`Commands.CardPileCmd`、`Context.LocalContext`、`Combat.CombatManager`、`Nodes.Cards.NCard`、`Nodes.CommonUi.NCardPreviewContainer`、`NMessyCardPreviewContainer`、`NGridCardPreviewContainer` 和 `Nodes.Vfx.NCardFlyVfx`。 [既有完整原生索引](../../README.md)
