# 普通手牌选择

本文中的 `src/schema/` 和 `tests/schema/` 指向历史实现与用例，可从退役前的提交定位。 [历史证据与提交](../../../../../reports/rebuild-evidence.md#node-诊断与历史用例)

固定原版 Steam build 24724944，MVID `57785517-0b16-42b9-8b36-bad6fb28384b`，SHA256 `9cb4f1ad8c9f284aa8fec3122ffd6d780bbf543d875c817abdd12ff63fbf12b4`。原版 `CardSelectCmd.FromHand` 有 24 个直接调用，其中 23 个外部效果入口纳入此表，另一个来自 `FromHandForDiscard` 的内部转发。专用手牌丢弃、升级与内部转发由各自分母负责。表的 `explained-single-player` 指普通单人中可调用的效果状态、原生选择规则与第一层结果消费者。这一级的判断不推出完整游戏后继或 CLI 字段已齐备。 [逐点表](sites.tsv) · [原版全选择器提取](../README.md)

## 原版手牌选择的边界

- `CardSelectCmd.FromHand` 在战斗已经结束或正结束时返回空。普通本地路径收起手中未提交的出牌操作，检查是否须撤回结束回合标记。没有全局 selector 时分配 choice ID，并以 `CancelPlayCardActions` 启动 choice context。它先于枚举手牌和免提示分支。实际取消了 GUI 拖拽、已排队动作或两者，须沿各自所有权继续核对。CLI 自有 selector 的 Harmony gate 保留原版 choice context。 [现有 A 的选择上下文](../../../../../vendor/sts2-cli/src/Sts2Headless/AutoSpireChoiceContext.cs#L70) · [原版排队另案](../../rule-ledger/queue-timing/README.md)
- 候选来自目标玩家的当前 Hand 实例，按实际手牌顺序应用谓词。23 处中有 2 个 CombatOnly、AnyPlayer 药水读取实际目标的手牌，普通单人目标为自己。入口可以完全自动执行。零候选直接返空，确定数量且 (n≤min) 时无需选择并按原始候选序传回。Whispering Earring 的原生 chooser override 可在自动出牌作用域中取前 max 项。只有正常本地 `NPlayerHand.SelectCards` 才有等待玩家选择的界面，远端、回放及另设 selector 分开。
- 正常手牌界面先隐藏不符合谓词的牌，Peek 时可以看见原手牌与允许查阅的牌堆。Peek 不接受选中或扩大候选。候选卡被添加到 `List<CardModel>`，移除时从列表剔除，重选追加。确认返回 `ToList()`，无重复实例，候选展示顺序不限制提交次序。单一有效选择的完成仍按该调用的自动分支或界面确认处理。Guards、Purity、Ashwater 在非空候选时可以从 0 张开始确认。23 个调用都没有设置 Cancelable，零张确认与解除整个操作不同。战斗结束时不打开选择界面、手牌为空、玩家主动选空、组件退出取消分别保留其语义。
- 五个来源可多选。Guards、Entropy 依提交序逐张变形。后者每次调用 `TransformToRandom` 使用同一原生 CombatCardSelection RNG。Purity、Ashwater、Tyranny 依序消耗，顺序进入战斗牌堆和对应 Hook。当前 CLI 手选保留序列，并按有效候选数量截断上界。因此 Guards 和 Ashwater 原版用的 999999999 参数不会作为模型动作上界。 [当前选择列表与顺序](../../../../../vendor/sts2-cli/src/Sts2Headless/Simulation/RunSimulator.CardSelector.cs#L88) · 消费者有效上界（`src/schema/cli-actions.mjs#L307`）

## 额外可见语义

1. **当前手牌选择标题。** `NPlayerHand.SelectCards` 以 `prefs.Prompt.GetFormattedText()` 更新当前标题。Transfigure 的固定英文和简中资源均说明为所选卡加入 Replay。X 牌与无法打出的牌仍可选择，增加当局能量费用才有额外条件。Begone 的标题说明变形，结算会替换所选牌。桥接在实际本地手牌请求建立时格式化一次，以 `autospire.prompt.hand_instruction` 发布结果。缺本地化或渲染为空时省略该字段。 [CLI 当前选择约束](../../../../../vendor/sts2-cli/src/Sts2Headless/AutoSpireObservation.cs#L547)
2. **Decisions, Decisions 有真实的视觉扮演。** 这组中只有它显式设 `PretendCardsCanBePlayed`。该处先抽牌，候选为 Skill 且无 Unplayable 关键词。界面 `UpdateSelectModeCardVisibility` 在有效候选牌调用 `SetPretendCardCanBePlayed`，Peek 时清除。固定版 `NCard` 的费用文字及描边对 InsufficientResources 使用普通颜色。颜色不会改变费用、作为正常出牌的合法性或本次真实候选。选择后通过原生 AutoPlay 对同一实例尝试三次，仍受各次执行守卫。若选到会继续选牌的 Skill，例如 Regent 可从普通商店取得的 Purity，内层手牌选择有它自己的标题、候选与零张确认，外层 workflow 触发仍可指向 Decisions。确认需要保留当步提示及动作角色，不能以回执外层身份、视觉颜色或耗能预测替代下一次选牌。
3. **延迟结果各有自己的披露边界。** Nightmare 保存已选牌的克隆，移除其 Affliction 并经原生下一次 BeforeHandDraw 生成复制牌。原版 power tooltip 可看已选标题，该公开字段已有独立生产与证据。未触发的完整克隆数据不因来源表可推导就进入观察。True Grit 只在升级后进入此选择，未升级时原版直接随机消耗，不能额外要求玩家确认。Brand、Burning Pact、Scavenge 与 Toasty Mittens 的后续效果不因没有候选就省略。 [Nightmare 的公开来源](../../inspection/power-values/README.md)

## 标题出现与再次查看

固定原版 DLL 只在两个调用点进入 `NPlayerHand.SelectCards`。普通 `CardSelectCmd/<FromHand>d__28::MoveNext@02dc` 传已有 prefs 与 `SimpleSelect`。专用 `<FromHandForUpgrade>d__30::MoveNext@02ac` 在实际 GUI 分支内新建 prefs 与 `UpgradeSelect`，`@0276` 读取 `gameplay_ui.CHOOSE_CARD_UPGRADE_HEADER`。固定英文与简中资源分别显示 “Confirm Card to Upgrade” 与“确认要升级的牌”。`FromHandForDiscard` 只给原 prefs 增加金色提示谓词，再转用普通入口，标题仍来自该次调用传入的 prefs。

| 真实路径 | 何时玩家能读取标题 |
| --- | --- |
| 普通手牌与专用弃牌转发 | 战斗未结束、筛选后有候选，且没有走 `!RequireManualConfirmation && n <= MinSelect` 的自动返回。还要求选牌者是本地玩家、非回放、没有全局或本地 override。固定选择只剩唯一候选会直接结算。可选零张的手动选择即使只剩一张仍能打开，标题可读。 |
| 专用手牌升级 | 战斗未结束，至少两张 `IsUpgradable` 候选，且进入同样的本地 GUI 分支。零或一张直接返回。固定版唯一实际调用者 Armaments 只有未升级的牌才请求手选。升级后直接升级可升级的手牌。 |
| 无窗口路径 | 自然自动结算、Whispering Earring 等 chooser override、远端或回放同步未调用这处文本渲染。已经构造 prefs、已发 Begin/End 或已取消排队动作均不足以证明标题显示。 |

`NPlayerHand/<SelectCards>…::MoveNext@0120` 在每次真实选牌开启时读 `prefs.Prompt` 并格式化一次，设置 `SelectionHeader.Visible=true`，外部 `[center]` 只控制布局。同一次选择中候选重验、点选、撤回一张或升级前后对照不会重新取标题。`NPlayerHand._Ready@0180` 将 header 纳入 `NPeekButton.AddTargets`。开启 Peek 时 `SetPeeking` 只隐藏当前可见目标并登记，手牌的 Toggled 处理禁用确认，点牌也提前返回。关闭 Peek 恢复原先登记的控件，并按现有选择刷新确认按钮。原标题在同一次未结束的请求里重新可见，没有重新格式化或提交。正常确认后的 `AfterCardsSelected` 则隐藏标题。此判断限稳定的本地选牌视图，未将窗口拆除、异常终止或其他叠层遮挡当作同一视图。

整个待选决策保留可返回查看的原标题。若表示某一时刻正显示的 GUI，Peek 期间原控件隐藏。普通手牌及丢弃转发取本次实际 prefs。专用升级入口没有 prefs 形参，所以桥接只在真实待选请求上使用原版升级标题资源。

英文普通与中文紧凑的原生夹具覆盖 Transfigure、Begone、专用弃牌转发、只有一张候选仍可确认零张的 Purity，以及基础 Armaments 的零、一、两张可升级候选。零或一张的 Armaments 自动结算时无标题。Decisions, Decisions 选择 Purity 后，内外待选请求的外层 `source` 相同，外层标题要求选择 Skill，内层标题要求选择至多三张牌以消耗。重复投影保留当前请求文本，缺本地化时省略。 [当前请求创建](../../../../../vendor/sts2-cli/src/Sts2Headless/Simulation/RunSimulator.CardSelector.cs#L116) · [原生标题专项](../../../../../vendor/sts2-cli/tests/Operations.Checks/NativeHandInstructionChecks.cs)

两种协议的实帧通过共享块冷读后，模型历史入口的当前观察在 `scene.selection.instruction` 保留当步文本及原有强调样式。专项同时核对合法候选、提交和旧帧缺字段时的缺席语义。 观察与归档专项（`tests/schema/selection-instruction.mjs`）

## 复核

以[父级方法](../README.md)从固定 DLL 重建 `members.tsv`。下列检查按原版完整调用者签名和 IL 偏移比较 23 条外部引用。候选过滤与后继另沿对应外层模型的原版方法体复核，界面规则取 `NPlayerHand.SelectCards`、`SelectCardInSimpleMode`、`RefreshSelectModeConfirmButton` 与 `NCard` 的费用样式函数。此专项没有重跑自然局，围绕真实 GUI 的剩余风险是 Peek 和过渡动画期间的并发改变及完整队列状态。

```sh
cd specs/scene-action-schema-20261117/native-audit/selectors
diff -u <(rg '^site\t.*"rule":"hand"' members.tsv | cut -f2 | rg -v 'Commands.CardSelectCmd/' | sort) \
  <(tail -n +2 combat-hand/sites.tsv | cut -f1 | sort)
```
