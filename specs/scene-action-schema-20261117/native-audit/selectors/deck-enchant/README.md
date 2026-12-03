# 永久牌组附魔选择

本文中的 `src/schema/` 和 `tests/schema/` 指向历史实现与用例，可从退役前的提交定位。 [历史证据与提交](../../../../../reports/rebuild-evidence.md#node-诊断与历史用例)

原版 Steam build 24724944，MVID `57785517-0b16-42b9-8b36-bad6fb28384b`，SHA256 `9cb4f1ad8c9f284aa8fec3122ffd6d780bbf543d875c817abdd12ff63fbf12b4`。范围是常规单人走到 `CardSelectCmd.FromDeckForEnchantment` 的选择。此类的三个重载有 19 处固定 IL 调用，包含 2 个内部转发、13 个最大选 1 的效果入口、4 个多选效果入口。[逐调用点表](calls.tsv)以原版完整调用者签名与 IL 偏移对齐[选择器总表](../members.tsv)。表中数量是传参，以各自构造时的数值为准。事件或遗物如何被原生抽到由各自来源决定。

按[上级提取流程](../README.md)从固定 DLL 重建并核对 `members.tsv`。在仓库根运行 `node specs/scene-action-schema-20261117/native-audit/selectors/deck-enchant/verify.mjs`，逐项核对三种目标签名、调用点集合与 19 行分组。候选、父节点与后继由各原版 caller、`CardSelectCmd`、`NDeckEnchantSelectScreen`、`NEnchantPreview` 和 `CardCmd` 的方法体交叉核对。

## 原版候选、预览与提交

- 玩家重载从永久牌组按 `EnchantmentModel.CanEnchant` 及可选额外谓词过滤。列表重载复查全为 Deck 且可附魔，再根据所有者的 Deck 实例索引产生界面候选序。小于等于请求最少数时直接返原始入参列表，连手动确认标志也不拦截。其后的正常本地界面才有玩家死亡守卫。Royal Stamp 在进入该方法前已用 Niche RNG 打乱自己的列表，排序恢复候选界面次序。该打乱有 RNG 后继，与只取一张的界面次序分开。
- `NDeckEnchantSelectScreen` 显示根据实际请求构造的附魔标题、动态说明及图标。它用可变副本设 `Amount` 再 `RecalculateValues`，此时尚无持有牌。公开数值取已渲染文字或明确显示的列。Stone of All Time 的 Push 可在牌面看到 Vigorous 8，Punch Dagger 的 Momentum 5 与 Gnarled Hammer 的 Sharp 3 也有量化说明。Pael's Growth 的 Clone 用 1 预览、实际附上 4，Clone 的说明和徽标都不显示该数。它的营地选项用所附类型筛牌并各复制一次，无依据从面板公开 1 或 4。
- 请求上限恰为 1 时，确认视图用 `NEnchantPreview.Init` 展示当前原卡与附魔后的牌面。它为临时副本设置 `IsEnchantmentPreview`，用本次附魔和量执行 `EnchantInternal` 与 `ModifyCard`。请求上限更大时显示已选原卡的有序列表，即便只圈一张也使用该多选视图。审计内所有具体附魔模型都继承 `IsStackable=false`，没有经该选择器叠加同类型附魔的实例。
- 17 个效果入口的 `Cancelable` 均为 false。确认页返回重选会解除选中并回到原网格。在 Gnarled Hammer 与 Kifuda 的 0..3 原生设置中，零候选由命令直接返回。非空候选时，可打开空确认视图，`ConfirmSelection` 的非空守卫禁止完成。空视图的返回方法存在对空集合取 `Last()` 的源码路径。它没有结束这次选择或返回零张的语义。本 fork 已对非空且不可取消的情形将有效最少数提到 1。固定数量及候选不足保留原生自动返回。

## 桥接实现与验证

1. **保留多选提交顺序。** 原生 `OnCardClicked` 往 HashSet 添加实例，`PreviewSelection` 直接遍历，`CheckIfSelectionComplete` 原样交付。固定运行时保留活动条目的枚举次序。在新网格先点 A 再点 B 或反序均可实现，删除重加可以复用既有槽位。四个多选调用者用返回顺序执行 `CardCmd.Enchant`，每次成功依次追加 `CardsEnchanted`，地图历史也按此顺序呈现。普通商店的 Gnarled Hammer 接受 Ironclad 未附魔的 Strike 与 Bash，交换提交会反排两张牌的历史。当前桥接为有效上限大于一的挂起附魔选择发布有序且无重复的提交，并按索引原样执行。候选不足仍由原生命令自动结算。同一普通商店的正反序历史尚未用实帧对照。 [A 的选择上下文](../../../../../vendor/sts2-cli/src/Sts2Headless/AutoSpireCompatibility.cs#L266) · [A 的索引执行](../../../../../vendor/sts2-cli/src/Sts2Headless/Simulation/RunSimulator.CardSelector.cs#L155) · B 的索引绑定（`src/schema/cli-actions.mjs#L266`）
2. **公开本次附魔和已证可查的比较。** `autospire.prompt.enchantment_selection` 从实际 `FromDeckForEnchantment` 请求发布标题、经原版格式化的说明、选择提示及确认类型。单张确认按当步引用发布原版渲染的前、后牌面，保留真实升级后缀、动态说明、附魔和可见徽标。固定版本 15 种可单选的附魔均有来源，603 个定义已逐项分类，557 个在实际入选且实例条件成立时可生成等价的后牌面。真实 Punch Dagger 帧的两个 Headbutt 分别显示 9 和 12 点伤害，提交索引 1 后只有 Headbutt+ 获得 Momentum 5。[逐卡条件](face-rules/README.md) · 两种传输与历史读回（`tests/schema/enchantment-selection.mjs`） 候选须是战斗外、未附魔且未带 Affliction 的当前永久牌组实例。预览副本不注册为持有牌，绑定仍用当步原候选引用。其他合法候选可提交，缺少的后卡牌面保持未提供。多张确认只提供当前原牌。 [A 的附魔上下文](../../../../../vendor/sts2-cli/src/Sts2Headless/AutoSpireCompatibility.cs#L278) · [A 的附魔投影](../../../../../vendor/sts2-cli/src/Sts2Headless/AutoSpireDeckEnchantment.cs) · B 的观察读出（`src/schema/cli-observation.mjs#L1692`）

普通英文与紧凑中文的短局夹具均记录了 Clone 的隐藏徽标、Sharp 2、Vigorous 8，以及 Gnarled Hammer 和 Kifuda 的原牌确认。普通和紧凑帧的观察、冷热读及候选路由用例已通过。原生检查在重复直接投影时核对了原牌、动态变量、注册表、回调和 RNG，并确认真正提交只附魔一次。Nimble、Swift、Adroit 的单张后卡限于固定 DLL 的源码核对。 [原生专项](../../../../../vendor/sts2-cli/tests/Operations.Checks/NativeEnchantSelectionChecks.cs) · 两种协议的观察检查（`tests/schema/enchantment-selection.mjs`）

`CardCmd.Enchant` 再验合法性，附着并调用 `ModifyCard`，再 `FinalizeUpgradeInternal`，最后为 Deck 写历史。各来源还会通过 `NCardEnchantVfx` 或 `CardCmd.Preview` 尝试显示实际结果。记录选中结果、当地预览和最终所附参数分别依各自消费点。原版叠层动画期间的其他输入、全部英中卡面文本、挂载后的实际画面及各入口抽取概率仍未经验证。

## 玩家死亡或被救回后的附魔选择

Stone of All Time 的 PUSH 先造成伤害，再请求 Vigorous 附魔。候选超过原生最少数时，通常会开一个附魔窗口；此时若玩家已死亡，原版直接返回空。被动免死可以先把玩家救回，原版照常开窗。零张或只有一张且满足直接返回条件的候选，在原版死亡检查之前就已决定。原版调用者仍可能给这一张牌附魔。其他提供者各有自己的顺序。[死亡与免死监听](../../rule-ledger/death/lifecycle.md)

本地旧构建在 1 HP、两张合格牌的真实 PUSH 后等候选牌 10 秒，返回未确认。修复后的两种协议均读到 `player_death_completed`。同一选择初始持有瓶装妖精时，玩家恢复到 24 HP，可以继续提交一张牌，实际选中的 Strike 得到 Vigorous 8。普通与紧凑分别由同次原生执行编码。此事件短链只验证转移及终局来源。[引擎检查](../../../../../vendor/sts2-cli/tests/Operations.Checks/NativeStonePushChecks.cs) · 会话与历史冷读（`tests/schema/cli-session.mjs`）
