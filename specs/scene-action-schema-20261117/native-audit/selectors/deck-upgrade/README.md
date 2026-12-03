# 永久牌组的升级选择

本文中的 `src/schema/` 和 `tests/schema/` 指向历史实现与用例，可从退役前的提交定位。 [历史证据与提交](../../../../../reports/rebuild-evidence.md#node-诊断与历史用例)

固定 Steam build `24724944`，原版程序集 SHA-256 `9cb4f1ad8c9f284aa8fec3122ffd6d780bbf543d875c817abdd12ff63fbf12b4`。`CardSelectCmd.FromDeckForUpgrade` 的 7 个实际调用点皆可由常规本地单人局到达。`sites.tsv` 的 `closure` 标记原游戏来源和结算是否解释完毕，桥接在修复前的差异另列 `bridge_boundary`。 [逐项来源与后继](sites.tsv) · [原版方法和调用点](../members.tsv)

## 同一个原生选择器

`FromDeckForUpgrade` 按永久牌组的实例次序收集 `IsUpgradable`。该条件检查 `CurrentUpgradeLevel < MaxUpgradeLevel`。同型号的重复牌仍是不同候选，已经升级的牌若能继续升级也仍入域。候选为零时直接返回空。如果候选数不超过 `prefs.MinSelect`，而 `RequireManualConfirmation` 为假，则立即返回全部合格实例，并保留原牌组次序。其他情况才调用选择器或打开 `NDeckUpgradeSelectScreen`。此时真正确认动作及候选数来自 `prefs`。七处都用 `TO_UPGRADE`，每个 `CardSelectorPrefs` 的最少与最多数相同。构造器在两数相同时默认不要求为这个人数边缘保留开窗。Smith 明确覆盖它。

实际 UI 的单选预览打开前后牌面，多选在选到 `MaxSelect` 后打开预览，Confirm 返回当前选中实例。预览内 Back 清空临时选择并留在同一网格。仅启用 `Cancelable` 的整个网格 Close 才返回空并退出。七条中唯一允许该退出的是 Smith。其余六条出现空结果来自候选耗尽的原生短路；可选择的牌不足请求数但数量大于零时会自动升级全部。原版在选择命令本身没有花费金币或触发升级。后继由各调用者恢复执行。

Smith 的 `SmithCount` 在固定版本初始化为 1，原版全程序集查询没有 setter 调用。自然 `RestSiteOption.Generate` 默认增加该选项，再由休息点选项 Hook 决定是否保留；父页 `IsEnabled` 要求至少一张可升级卡。因此在可达的常规 Smith 分支，一个候选也要打开可返回的预览。Close 让 `OnSelect` 返回 false。`RestSiteSynchronizer.ChooseOption` 不会记录成功锻造或消费可用休息点选项，Proceed 仍按已有成功状态处理。Confirm 先升级选中实例，再走 `AfterRestSiteSmith`；固定版没有该 Hook 的模型覆盖。成功才记录 `SMITH` 并消耗选项。有 Miniature Tent 时保留其余选项并可 Proceed。卡牌复合提交折叠无副作用的打开与确认。已有 native 和策略证据亦覆盖 AnyTime 药水窗口，选择中的饮用或丢弃不重开原请求。手工注入 `SmithCount > 1` 时原 UI 可打开一个不足以确认而仍可退出的网格，桥接父页更早拒绝；固定无修饰常规局未发现达到此状态的写入。 [A 复合牌组参数](../../../../../vendor/sts2-cli/src/Sts2Headless/AutoSpireDeckArguments.cs) · [药水窗口](../../potion-windows.md)

## 调用方的实际后继

- Overgrowth 的 Aroma of Chaos 选择 Maintain Control，请求 1 张升级。有牌时升级后完成事件。无牌时仍推进同一完成页，并按实有角色渲染 `AromaPrinciple`。Sapphire Seed 的 Eat 先按 Heal 变量回血（基础 9），再请求 1 张。即使一个候选也没有，回血仍已发生。两项正常结束后没有新的实质选项。
- Hive 的 Spirit Grafter 选择 Rejection，请求 1 张，有牌时先升级。之后仍按 `RejectionHpLoss` 施加不可阻挡且不受力量修饰的伤害（基础 10）。空结果并不免除扣血，可触发真正败北。存活时结束该事件。父选项公共伤害提示与本次最终施加顺序一致。
- Glory 的 Trial 先接受审判（可从初始页或拒绝页到达），再由事件自己的 `Rng.NextInt(3)` 选剧情分支。结果 `0` 才进入 Merchant 页并提供其 Innocent 选择。它先尝试原生把 Shame 入永久牌组，再请求最多两张可升级实例。若短路为空，前面的诅咒处理仍生效。结束时沿 Merchant Innocent 的实际完成页推进。
- Pomander 可来自首幕 Neow 的正面礼物分支。Yummy Cookie 可来自 Hive 的 Tezcatara `OptionPool1`；持有相符的 Basic Strike 可以让同池多一个 Nutritious Soup 候选。两个古神都等待 `RelicCmd.Obtain` 的后继，遗物先已取得，再分别请求 1 张、4 张升级。没有可升级牌也保留遗物，结束原古神选项。目录 `EventRelicPool` 的成员身份不作为另一个独立的领取来源。 [幕与事件来源表](../../run-generation/members.tsv)

## 两个实质多选

Trial Merchant Innocent 至少有三张候选，或 Yummy Cookie 至少有五张候选时，会打开真实多选。`NDeckUpgradeSelectScreen.OnCardClicked` 在初始空 `HashSet<CardModel>` 中加选实际实例，确认把该集合直接交回。在无删除后重加的点击序列中，固定 .NET 9.0.7 的 HashSet 会按添加次序枚举。已有战斗网格审计证明了该库行为。再删选时可以复用空槽，因此此证明用于可实现的原生提交序列，不用来推断所有点击历史。

以 Trial 可升级实例 A 和 B 为例。能够先按 A、B 确认，也能先按 B、A 确认。调用方分别以两种次序调用 `CardCmd.Upgrade`，每次对当前地点 `PlayerMapPointHistoryEntry.UpgradedCards` 追加该牌的定义 ID。两次升级可能得到相同永久牌组。走到下一格并查看旧格时，`NMapPointHistoryHoverTip.PopulateRewardAndSkippedEntries` 按该列表直接生成升级历史行。选择不同牌名的 A 和 B，玩家可查到顺序相反的两条记录。Yummy Cookie 的前两张对换，另外两张保持次序，同理。原版即时动画是否也可区分不影响这个已证的长期后果。 [同版 CoreLib 枚举证明](../README.md)

修复前 `HeadlessCardSelector.ResolvePendingByIndices` 已按原始输入索引次序把牌送回调用者，A 却给这个网格标 `selection_order=unordered`，B 的 `selectionIndices` 只允许按候选索引升序的同集提交。这样，两个合法的原游戏顺序中只有一个能由策略表达。所需改动限实际多选的 `FromDeckForUpgrade` 请求及其模型路由。Smith、单候选、无选择回退、原生自动全选仍依原来的基数和时序。上述七项 `closure=explained` 表示原游戏规则已解释；两条历史顺序反例及集成验收仍分别归属桥接改动。 [A 选择器](../../../../../vendor/sts2-cli/src/Sts2Headless/Simulation/RunSimulator.CardSelector.cs) · B 提交路由（`src/schema/cli-actions.mjs`）

## 复算与证据边界

`node recompute.mjs` 与其上游 `selectors/members.tsv` 双向逐行核对七个真实 MoveNext、偏移、目标签名和 prefs。固定原版的 `NativeIndex.dll <原版DLL> SmithRestSiteOption.set_SmithCount CardModel.add_Upgraded PlayerMapPointHistoryEntry.get_UpgradedCards` 可复算 Smith 写入与历史的读取点。`CardModel.Upgraded` 的直接订阅来自 `CombatStateTracker` 和 `NHandCardHolder`。历史 getter 的来源包括原生 Upgrade 追加、保存、指标、匿名化和实际地图 hover。这里以已见历史顺序为反例，未逐项推演每种 CardModel 的升级内部效果。 [原版查询工具](../../model-index/NativeIndex.csproj)

复用 `Observation.Checks <fork> smith` 和 `deck_argument_smith`。已有记录检查普通与紧凑牌面预览、候选引用、当步读出不会改动 RNG 和卡牌，打开及取消保持资源，复合提交只升级选中实例。另有历史策略帧 `rsa3`，生产者 `8e7ec0930ac112987e5efe69e9d1ed4cf69670dde417ab74eb08be7840bcb2b9`，记录 Smith → Fruit Juice → 丢弃战斗药水 → 升级，保留同一 10 张候选，最大生命 80→85 后返回地图。该帧是替换原版加载之前的 fork 辅助证据，语义以本次复核的原版来源为准。其余六项未重启整局或重跑专门房间。 [现有本机原生检查](../../../../../vendor/sts2-cli/tests/Observation.Checks/NativeCombatObservationChecks.cs)
