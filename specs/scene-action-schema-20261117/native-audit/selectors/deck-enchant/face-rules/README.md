# 附魔单选确认页的前后牌面

固定原版 `24724944` 中，普通永久牌组的**干净实例**可以在单选附魔确认页按原生方式生成后牌面。干净指该实例尚无附魔、无异常，属于当前本地玩家和永久牌组，原生 `CardScope` 是本局 `RunState`。这里的证明只覆盖实际候选、战斗外当前普通牌面和原版传给预览的附魔量。已有附魔或异常的实例有能触发原牌监听的真实反例。

## 注册分母和可显示条件

| 固定范围 | 数量 | 判断依据 |
| --- | ---: | --- |
| 实例若实际进入单选候选，可等价绘制后牌面 | 557 | 原生类型为 Attack、Skill、Power，或 Mad Science 当步决定类型。须再满足实际来源、解锁、本次过滤器及干净实例条件。这 557 个定义中有 37 个带 `MultiplayerOnly`，普通单人牌池过滤将其排除。 |
| 固定类型已被所有来源的 `EnchantmentModel.CanEnchant` 排除 | 39 | 普通状态、诅咒及任务牌的类型值为 4–6。两个显式列表来源 Sapphire Seed 与 Royal Stamp 也先用实际附魔的 `CanEnchant` 过滤。 |
| 测试模型 | 7 | Mock 类型由测试牌池提供，普通单人注册来源中没有对应的获得入口。 |

逐卡表与固定版注册根 `AbstractModelSubtypes` 双向求差，共 603 个身份。牌面适用范围仅约束已发布候选的显示，不参与生成或缩小合法候选。原生各来源共使用 17 种附魔，其中 15 种有单选确认，Adroit 和 Instinct 的固定入口只有多选。Sharp 和 Steady 存在两种模式。多选即使只选中一张，也只以现牌显示已选项。[逐卡分类](cards.tsv) · [逐附魔分类](enchantments.tsv) · [原生来源与数量](../calls.tsv) · [牌池与单人条件](../../../run-generation/card-sources/README.md)

## 两张牌是怎样出现的

1. `NDeckEnchantSelectScreen.UseSingleSelection` 取 `prefs.MaxSelect == 1`。`NEnchantPreview.Init` 用真实候选和默认可见性创建左侧 holder，`IL_0039` 以该实例实际 `Pile.Type`、`CardPreviewMode.Normal` 更新牌面。永久牌组的左牌因此以 `Deck` 渲染，保留当前升级、附魔和存档内实例数据。它引用既有候选，只需保存一次。
2. `NEnchantPreview.Init@0045` 用同一张卡的 `CardScope.CloneCard` 创建右牌。随后依次用这次传入的 canonical 附魔 `ToMutable`、`EnchantInternal`（`005a`）、`IsEnchantmentPreview=true`、`ModifyCard`（`0067`）。第二个 holder 对此结果使用 `None,Normal`（`008f`）。此链不会提交选择，也没有执行 `CardCmd.Enchant` 的真实落牌、历史或 `FinalizeUpgradeInternal`。Pael’s Growth 的确认参数为 1、结算为 4，Clone 徽标隐藏，两者均不能作为当前公开数字。
3. 在上述战斗外来源，`RunState.CloneCard` 的原实现等于 `ClonePreservingMutability()` 后调用私有 `AddCard`。副本保留当前 owner、升级、暂时费用及各卡实例字段，`AfterCloned` 清空目标、打出序号、牌组版本及事件委托。两条实现均产生一张未加入任何 `Player.Piles` 的副本，`CardModel.Pile` 从 owner 的实际 piles 查引用。`AddCard` 在这里额外做的操作是把副本放入 `_allCards`。完整 IL 找到该字段的四处访问及 `ContainsCard` 的三处方法引用；能查询成员的是 `ContainsCard`，调用者限于 `RunState.AddCard`、`CardPileCmd.Add`、Pael’s Tooth 的 `AfterCombatEnd`。确认页后牌的绘制不会进入这些调用。跳过登记保留相同牌面，也避免为每张可查候选永久登记一张临时牌。[字段与调用者](registration.tsv)
4. `AbstractModel.MutableClone` 的顺序是 `MemberwiseClone → DeepCloneFields → AfterCloned`。`CardModel.DeepCloneFields` 独立复制本地关键词集合、动态变量与 owner、能量费用及本地修改器、临时星星费用列表。若原牌已经附魔或带异常，深复制过程中会重挂旧附魔（`IL_00a8`）或异常，触发尚未来得及清除的复制委托。额外读取所有候选可能调用原牌订阅者。此时可保留该候选和原有合法提交，省略未证明的后牌面。所有这批附魔均无 `IsStackable` 覆写，实际来源正常也会过滤已附魔牌。带 Bound 的受控负例可直接观察多调一次监听。[原生对照检查](../../../../../../vendor/sts2-cli/tests/Operations.Checks/NativeEnchantSelectionChecks.cs)

## 动态牌面与具体覆写

固定卡的 `CanonicalVars` 中直接出现 22 种不同的变量类（泛型 `PowerVar<T>` 按类合并）。`DynamicVarSet.Clone` 逐变量复制、重设预览并绑定副本。`ModifyCard` 依次调 `OnEnchant`、`RecalculateValues`、各 `CalculatedVar.RecalculateForUpgradeOrEnchant`；最后一步更新计算变量自己的基数。`NCard.UpdateVisuals` 刷新当前卡及附魔的数值，再用 `GetDescriptionForPile(None,target)` 生成当前描述，附带原版可见的附魔文字、条件关键词及 Replay 等内容。徽标的公开数字由 `ShowAmount` 控制，新附魔实例的内部参数不能一律当徽标。

- 43 张卡各给一个计算变量装入 multiplier 委托，完整函数名列于卡表。`CalculatedVar.Calculate` 在 `IL_0024` 和 `002c` 检查 `CombatManager.IsInProgress` 与当前卡的 `CombatState`，通过两项才在 `0042` 调委托。战斗外用零乘数，继续读实际基数及额外基数。`SetOwner` 和 `RecalculateForUpgradeOrEnchant` 也只读各自基数。Body Slam、Mind Blast、Perfected Strike 等的战斗统计不应在确认页重新求值。Damage、Block、OstyDamage、ExtraDamage 系仍按原生新附魔调整本次预览值，Power 与 Summon 的全局战斗钩子受 `runGlobalHooks` 门控制。
- `EnergyCost.Clone` 为新卡复制本地费用修改，原版战斗外能源与星星不走战斗成本 Hook。X 能源或 X 星星照原卡显示 X，不推算未来花费。右牌保留实际的 `CurrentUpgradeLevel`，没有额外升级操作。557 个条件适用定义均继承基类 `MaxUpgradeLevel = 1`。Wither 有另读 `_fakeUpgradeLevel` 的标题，但它是不能进入该选择的 Status，不能拿标题后缀推断有多级附魔候选。Genetic Algorithm 和 The Scythe 的原生变量构造读当前实例保存值，现有变量复制也保留实际基数。
- Mad Science 的 `Type`、`TargetType`、`GainsBlock` 和 `AddExtraArgsToDescription` 读复制的 `TinkerTimeType/TinkerTimeRider`，只将条件加入本次 `LocString`。Shiv 自身的目标分支读同一 owner 的 Fan of Knives。Sovereign Blade 的 `AfterCloned` 在两条路径均清 `CreatedThroughForge`，目标分支读同一 owner 的 Seeking Edge，`GetOwnerParryAmount` 对没有战斗牌堆的副本返回零。这些门解释了为什么必须用当前实例。存档、快照的私有字段不作为模型输入。
- 单选效应中仅 Royally Approved、Steady、Souls Power 覆写即时 `OnEnchant`，分别在新副本加 Innate/Retain、加 Retain、移除 Exhaust。Souls Power 经过 `CardCmd.RemoveKeyword`，其 `NCard.FindOnTable` 在原版非战斗时直接返回空。Sharp、Nimble、Vigorous、Momentum、Corrupted 和 Spiral 在原生对应的数值/重复次数读出点生效。Momentum 的 `ExtraDamage` 在 `OnPlay` 后才累计。Slither 的随机费用只在 `AfterCardDrawn` 调用，Imbued 自动出牌在首回合 Hook，Perfect Fit 的排序在洗牌 Hook；这些都不属于本次确认。Royal Stamp 的 `Niche` 打乱已经发生在候选列表创建之前，投影复用该列表的实际次序。

## 仍需另外取证的可查内容

两侧 `NPreviewCardHolder.Create` 均开启 `showHoverTips`。`OnFocus@0035` 对当前 holder 调 `CreateHoverTips`，由 `CardNode.Model.HoverTips` 生成原生提示，包括卡特有提示、附魔、关键词、Replay、Block 等。Fasten 会从拥有者当前角色的解锁牌池中取首张带 Defend 标签的牌作额外卡预览；Mad Science 按本实例 rider 取不同提示。普通牌面的正文或附魔说明键均不能证明完整悬停列表。本表的等价结论限于当前牌面字段；没有把额外提示、纹理、动画或逐个卡与附魔组合的实机呈现记为已验证。

## 复算

从仓库根运行下列命令。提取器验证原版 SHA、注册卡身份、已有固定来源的候选类型；从每个卡的实际方法体提取变量构造与委托，从各来源的参数清单取附魔，输出其在本 DLL 声明的虚槽覆写。读取程序集与已有 TSV 即可，无需启动游戏或读取 PCK。

```sh
audit=specs/scene-action-schema-20261117/native-audit
face="$audit/selectors/deck-enchant/face-rules"
build_dir=$(mktemp -d)
dotnet build "$face/FaceRules.csproj" --artifacts-path "$build_dir" -p:AuditTarget=net11.0 \
  -p:CecilDll="$PWD/.local/cache/nuget/mono.cecil/0.11.6/lib/netstandard2.0/Mono.Cecil.dll"
for group in cards enchantments registration; do
  dotnet "$build_dir/bin/FaceRules/debug/FaceRules.dll" vendor/sts2-cli/lib/sts2.dll.original \
    "$audit/run-generation/card-sources/models.tsv" "$face/../calls.tsv" "$group" > "$build_dir/$group.tsv"
  diff -u "$face/$group.tsv" "$build_dir/$group.tsv"
done
```
