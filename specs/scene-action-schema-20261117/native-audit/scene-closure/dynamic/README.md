# 动态场景目录与局内查阅入口

本文中的 `src/schema/` 和 `tests/schema/` 指向历史实现与用例，可从退役前的提交定位。 [历史证据与提交](../../../../../reports/rebuild-evidence.md#node-诊断与历史用例)

[目录分类](catalog.tsv) 覆盖固定 PCK 中未进入既有静态实例闭包的全部 **959** 个场景。该 PCK 有 1,037 个场景，原先 26 根与 52 个静态子场景均从分母剔除。分类是复核顺序，按目录分类的 `candidate` 无法单独证明该资源只做表现、正常局能到达或具有新增语义。原版构建、目录和静态边见[上级说明](../README.md)。

| 分类 | 场景数 | 目前能判定什么 |
| --- | ---: | --- |
| 背景、角色、其他主体、战斗版式候选 | 366 | 原生背景、Creature visuals 和 encounter 布局有动态加载根。几何与遮挡可能影响实际结果，需看消费者。 |
| 卡牌与普通 VFX 候选 | 315 | 视觉场景可能携带可见牌面，也可能把回调连接到伤害，不能按 VFX 路径一律排除。 |
| 通用控件壳候选 | 48 | 先核对加载者与数据源。单个已证无独立事实的 `map_dot` 单列。 |
| 局外查阅或菜单、开发测试、教程候选 | 105 | 区分普通局内是否可访问、首次使用的额外门槛、影响开局分布的设置。 |
| 交互与数据消费待复核 | 118 | 包含自定义事件、额外选择及菜单，按实际窗口逐项找绑定。 |
| 已证局内动态事实和载体 | 5 | 遗物详情和牌堆屏幕，以及三个提示容器。 |
| 已证纯壳与已证参与结算的 VFX | 2 | `map_dot` 与 Rolling Boulder 各一，属于不同原生消费者。 |

[程序集提取器](Program.cs) 扫描全部托管方法和常量，记录 975 个指定加载、路径构造或实例化调用点、48 个完整场景路径常量、87 个完整路径字面量、270 个直接传入 `SceneHelper` 的短路径、12 个 `res://scenes/` 片段。完整路径归一后匹配 PCK 中 311 个不同场景，285 个属于 959 项。加载调用表也含通用 `ResourceLoader.Load`，其中可能是图像等资源。目录中的 674 项缺少这里支持的直接拼写来源，仍可经模型拼接、节点实例、缓存加载和运行时分派到达。路径常量与资源预取均不足以证明 GUI 能打开。

## 已核实的动态根

| 原生消费入口 | 资源来源与门槛 |
| --- | --- |
| `NCreature.Create → Creature.CreateVisuals → MonsterModel.CreateVisuals` | `MonsterModel.VisualsPath` 缺省用 `creature_visuals/<小写 ModelId entry>`，存在模型覆盖和找不到资源后的 fallback。显示节点可以读取规则模型，不过路径本身不确定状态条、意图或遮蔽。 |
| `NCombatRoom.CreateEnemyNodes → EncounterModel.CreateScene` | `encounters/<小写 encounter entry>` 适用于有场景的 encounter。`PreloadManager.LoadRoomCombatAssets` 由已生成的战斗及其组成怪物收集资源，不能用预取清单代替真实战斗成员。 |
| `EventModel` 的动态布局、背景和 VFX | Custom 由 `events/custom/<event entry>` 选择布局。Ancient 背景由 `NAncientEventLayout.InitializeVisuals → EventModel.CreateBackgroundScene` 消费。`NEventLayout.InitializeVisuals` 按 `HasVfx` 才调用事件 VFX 创建。事件正文、可提交选项和动画的证据各自独立。 |
| `NCard.InitPool / Create` 与提示中的卡牌 | 普通 `NCard` 复用同一 `scenes/cards/card.tscn`，牌面来自传入模型和展示可见性。`NHoverTipCardContainer.Add` 从 `card_hover_tip.tscn` 取 `%Card`，设置 `CardHoverTip.Card` 再更新牌面，不能把牌提示容器归为纯装饰。 |
| `NCombatCardPile.OnRelease → NCardPileScreen.ShowScreen` | 对允许打开的牌堆，动态实例化 `card_pile_screen.tscn` 后把当前牌堆交给容器。抽牌堆显示按稀有度、ID 排序，弃牌和消耗保持原顺序。未 peek 的叠层依旧遵守原生许可，隐藏抽牌顺序从未由此给出。 |
| `NMapScreen.CreatePath @ IL_0052` | `map_dot.tscn` 仅一个无脚本 `TextureRect`，用于画已经存在的地图边。点的排布、微扰和着色不新增动作或目的地。 |
| `RollingBoulderPower.AfterPlayerTurnStart → NRollingBoulderVfx.Create` | `vfx_rolling_boulder.tscn` 的碰撞信号驱动单目标伤害。这个实例证明不能将 VFX 源统一筛出，验收情况见[战斗模型 TestMode 分支](../../test-mode/combat-models.md)。 |

## 普通商店遗物详情

可达起点是商店界面已展开、当前遗物槽有实际模型。`NMerchantSlot._Ready` 绑定鼠标释放，悬停且未屏蔽的非购买鼠标分支调用虚方法 `OnPreview`，控制器 `confirm` 也走此分支。`NMerchantRelic.OnPreview` 使用当前槽 `_relicNode.Model`，仅将这一件遗物传入 `NInspectRelicScreen.Open @ IL_0049`。它在 `@ IL_0038` 先调用 `NGame.GetInspectRelicScreen`，后者在 `@ IL_0009` 首次调用 `Create` 并挂到 inspection 容器。`NInspectRelicScreen` 的静态构造调用 `SceneHelper.GetScenePath`，实际路径为 `scenes/screens/inspect_relic_screen/inspect_relic_screen.tscn`。

`Open → SetRelic → UpdateRelicDisplay` 读取存档解锁与已见状态。普通库存 `MerchantRelicEntry.SetModel` 会先 `MarkRelicAsSeen`。对已解锁且已见的对象，设置名称、稀有度、大图标及实例 `DynamicDescription @ IL_01cd` 和 `Flavor @ IL_01e3`。已见对象另可用 `HoverTipsExcludingRelic @ IL_0223`，由 `NHoverTipSet.CreateAndShow` 动态挂出文本或卡牌级提示。举例，普通稀有度 Vajra 的 `ExtraHoverTips` 返回 Strength 的 Power 说明。详情中的额外提示属于当前 offer 的可查阅事实。用 `Open` 的一项列表限制左右翻页，不能由此读其他货架或未显示的遗物。锁定或未发现的分支分别有不同文案，大图标可能改成锁图标或剪影。额外提示有自己的 seen 条件。

CLI 两种模式都在普通商店有货遗物行发布 `relic_inspection`。它以当前槽的 `offer_ref` 和 `model_id` 绑定实物，购买所需金币与查阅权限各自判断。原生档案判定为可见时发布本地化标题、稀有度标签、实例说明和风味文案，以及独立的原生稀有度枚举。锁定及未见分别发布原版占位文案，仍按独立的 seen 条件判断可支持的提示。已售槽没有这层查阅字段。假商人事件在开打前使用同一原生遗物槽和详情页，六个货位从九种赝品中抽取。只有实际本地事件库存发布 `shop_relic_inspection_source=fake_merchant_inventory_v1`。购买时原槽清空，普通商店折扣和 Courier 补货都要求 MerchantRoom。另有动作途中展示的购物对白待核实。[场景绑定与条件](path-origins/interaction/README.md) 原有普通模式下的货架显示与模态详情可同时保存在 `observation.inspections`，例如同一物品的货架显示为 Joss Paper，模态标题为 Locked。模态详情由 `detail.shop_relic` 标明原生显示状态，模态提示由 `tooltip.source=shop_relic_preview` 标明来源。[`ShopState`](../../../../../vendor/sts2-cli/src/Sts2Headless/Presentation/RunSimulator.RoomState.cs#L62) · [原生数据投影](../../../../../vendor/sts2-cli/src/Sts2Headless/AutoSpireShopRelicInspection.cs) · 消费端（`src/schema/cli-observation.mjs#L968`）

提示复用固定原生模块 `57785517-0b16-42b9-8b36-bad6fb28384b` 内的同一家族。按原版程序集的 `get_ExtraHoverTips` 方法体，可重算 **28** 个 `FromPower<T>(default(int?))` 单元素构造，以及 Rainbow Ring 与 Sparkling Rouge 两个仅构造固定 Power 对的数组。两种形状都没有读取遗物实例状态。涉及的十个 Power 使用继承的标准标题和说明，`GetDumbHoverTip` 读取规范模型，投影沿模态原版的 `IHoverTip.RemoveDupes` 并保持顺序。继承原版空实现时发布 `tips:[]`，未验证的覆盖、卡牌图形提示及含私有依赖的动态提示保留为未提供。大图、锁图标和剪影尚无图形读出。药水预览沿原版空 `OnPreview`，遗物货位的读出另包含已核实的假商人事件库存。

字面文本和上述 Power 提示按有效语言缓存。动态说明在每个新商店决策重新渲染，读取同一在售实例的最新数值。原版 `DynamicVarSet.AddTo` 将变量放进新建 `LocString`，精确类型为 `DynamicVar`、`CardsVar` 的数值变量可在实物上只读格式化。`DynamicDescription` 实际写入 `EnergyVar.ColorPrefix`，有这类变量或未审核格式行为时使用独立副本。原生商店 `cauldron-native-4` 两种模式开店和增加玩家金币后各有两个带参数的可见说明，买走 War Paint 后有一个，本组都没有额外复制遗物。`get_state` 复用已发布结果。新字段在这组无压 JSON 中分别增加 930 与 573 字节。

固定原版实测中，普通和紧凑 CLI 都能读到 War Paint 实例化说明及 Joss Paper 锁定占位，金币不足仍可以读。真实购买令 War Paint 的旧查阅引用在下一决策消失，两个模式均通过规范快照存入和冷读等价。原生专项在受控的真实商店库存验证中文 Vajra 单 Power、Rainbow Ring 两个 Power 的提示顺序和显示，以及同店数值、解锁和已见状态的变化。同时核对了 Philosopher’s Stone 展示原版能量标记并且没有改写实物的能量颜色，读取详情没有消耗商店 RNG。原生复验入口为 `Operations.Checks shop_relic_inspection`。历史用例 `tests/schema/shop-relic-inspection.mjs` 通过 `AUTOSPIRE_SHOP_RELIC_INSPECTION_FIXTURE` 读回双模式实帧。

定点读取 3 个场景正文，共 13,892 字节，均匹配固定 PCK 目录的 MD5。`map_dot.tscn` 为 `c81bb72f562ba04dff2492cebd3697e3`，`card_hover_tip.tscn` 为 `8379417af09a0b647abef169936a9c5b`，遗物详情为 `0b7f48a74fff1fc09345046e2110dc73`，其根脚本绑定 `NInspectRelicScreen`，有遗物名、稀有度、说明和风味文案的控件。未启动游戏、读取纹理或展开其他剩余场景。

## 复验

沿用原审核的 `pck.json`。在仓库根构建提取器，传入已有 Mono.Cecil 0.11.6。默认目标为 .NET 9，当前本机也可用 `-p:AuditTarget=net11.0`。`--totals` 重算上表，`--unmatched` 展示有完整路径拼写但不在目录的条目，固定输入为零。要复查实际消费，沿表中方法用 `ilspycmd -il -t <完整类型名> <固定原版DLL>` 对照位置。

```sh
audit=specs/scene-action-schema-20261117/native-audit/scene-closure/dynamic
scratch=$(mktemp -d)
dotnet build "$audit/DynamicSources.csproj" "-p:CecilDll=$CECIL_DLL" --artifacts-path "$scratch"
dotnet "$scratch/bin/DynamicSources/debug/DynamicSources.dll" \
  vendor/sts2-cli/lib/sts2.dll.original > "$scratch/sources.tsv"
node "$audit/catalog.mjs" "$AUDIT_WORK/pck.json" "$scratch/sources.tsv" |
  cmp "$audit/catalog.tsv" -
```
