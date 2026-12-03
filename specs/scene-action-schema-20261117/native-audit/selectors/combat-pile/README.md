# 战斗牌堆选择

本文中的 `src/schema/` 和 `tests/schema/` 指向历史实现与用例，可从退役前的提交定位。 [历史证据与提交](../../../../../reports/rebuild-evidence.md#node-诊断与历史用例)

固定原版 Steam build 24724944，MVID `57785517-0b16-42b9-8b36-bad6fb28384b`，SHA256 `9cb4f1ad8c9f284aa8fec3122ffd6d780bbf543d875c817abdd12ff63fbf12b4`。两个重载共有 19 个直接 IL 调用点。[逐点表](sites.tsv)包括一个四参到五参转发、17 个常规单人来源、一个仅多人来源。单人类 17 个入口中，五个可要求多选，十二个最多选一。这里的 explained 仅覆盖方法到选择窗口、候选和第一层结果消费者。卡牌或药水的取得概率、一个结算的全部后续 Hook 和动态排队交互另计。

## 共用路径

- `CardSelectCmd.FromCombatPile` 的五参实现先在 `CombatManager.IsEnding` 为真时返回空，再要求有效的战斗牌堆，并检查是否需要撤回正在玩家阶段的结束回合标记。原生在无全局 Selector 时保留 choice ID 和 Begin/End 信号。当前 CLI 用专门的 gate 在自有 selector 上也保留这条信号路径。战斗结束的判定先于窗口创建，伤害之后的 Headbutt、Graveblast、Neow’s Fury 与 Seeker Strike 均可能因此不打开选择。Seeker Strike 在调用共用方法前已经执行本地 CombatCardSelection 的候选抽样。
- 过滤后为空即原生自动返回空。固定所需数且候选不超过它时，直接按实际牌堆筛出的原列表返回所有候选。这个内部顺序可决定结算，不能用界面显示顺序替换。通常其余场景由本地真实网格选择。回放及远端路径留在原版同步层。若有全局 Selector，原版改由该 selector 取得结果。常规单人的 Whispering Earring 在其首回合自动出牌作用域中压入 VakuuCardSelector，可覆盖嵌套抵达的同一选择器。其 `Take(maxSelect)` 自动处理本次结果，Draw 先按 Rarity 和 ModelId 排。这是遗物执行，玩家网格仍按其自身规则。无论是否存在 selector，原生的空列表和免提交路径都排在 Selector 获取结果之前。 [Earring 与总控证据](../README.md) · [CLI 信号 gate](../../../../../vendor/sts2-cli/src/Sts2Headless/Headless/Compatibility/CombatPileChoice.cs#L84)
- `NCombatPileCardSelectScreen` 从玩家实际点击收集 HashSet，不允许重复实例。固定数量由选择达到有效上限完成。手动确认用当前可展示数量和 prefs 的最小值决定按钮状态。定值不足已由命令在开窗前自动处理。所有 18 个模型调用均未设置 Cancelable。Neow’s Fury 的非空候选窗口可以确认零张，即使候选或可用手牌位置只有一张。空提交合法，不能据 Cancelable 禁止。现有 CLI 通过合法的空索引处理。网格还监听真实牌堆变化，重算成员并剔除不可选实例，若为空或所有剩余候选已选中则结束。单人稳定快照可使用其当前域。并发牌堆更新的实际可达性及牌队列行为仍依独立审计。
- Draw 的玩家网格配置 RarityAscending 与 AlphabetAscending，Discard 默认依筛出次序。提交序独立，四个搬入手牌的多选和 Charge 均按返回序消费。现有 Dredge 原生检查已正反提交同一批牌并得到反序手牌，候选不足的分支仍走内部顺序。Draw 选择存在同标题比较键并列的公开次序缺口，当前 A 标注未核实且避免用这个次序泄露实际抽牌顺序。Peek 可以开启相应牌堆的免费查询，这个查询域独立于主网格的可提交候选。例如 Seeker Strike 只接受实际抽中的至多三张、Secret Weapon 只接受攻击牌。可查阅其余牌不会扩大本次选择域。 [既有选择顺序和实证](../../../../../issues/schema-011.md#011-select-combat-pile-sequence-战斗牌堆多选)

## 底栏说明与来源边界

1. **原版底栏说明已发布。** `NCombatPileCardSelectScreen._Ready` 显示 `prefs.Prompt.GetFormattedText()`，其数值由本次构造的 `Amount`、`MinCount`、`MaxCount` 注入。桥接在实际挂起的本地 `FromCombatPile` 请求建立时按原生 prefs 格式化一次，并以 `autospire.prompt.combat_pile_instruction` 发布玩家可读的文本。缺本地化、空文本或其他网格均省略。相同的渲染文本没有额外的内部模板键。已有原生专项通过英文普通与中文紧凑两种协议验证了四张相同候选的 Cleanse 消耗、Séance 变形、Dredge 必取三张与 Neow’s Fury 至多两张。重复投影的文本一致，缺本地化时以及无关 `SimpleGrid` 均无此字段。两种协议的实帧亦通过观察投影、共享块冷读及模型历史验证。`scene.selection.instruction` 保留当步文字和强调样式。旧帧缺字段时保持缺席，候选与合法动作域保留。 [CLI 提示来源](../../../../../vendor/sts2-cli/src/Sts2Headless/Simulation/RunSimulator.CardSelector.cs#L67) · [字段发布](../../../../../vendor/sts2-cli/src/Sts2Headless/AutoSpireObservation.cs#L545) · [原生专项](../../../../../vendor/sts2-cli/tests/Operations.Checks/NativeCombatPileInstructionChecks.cs) · 观察与归档专项（`tests/schema/selection-instruction.mjs`）
2. **两个 Power 是两次独立的原生选择。** Foregone Conclusion 仅在所有者的 BeforeHandDraw 中触发。其 `ShuffleIfNecessary` 遇空 Draw 且 Discard 非空，等待 Shuffle 内的 AfterShuffle。Stratagem 若也有效，即可先按当前 Amount 打开 Draw 选牌并依序取牌。Foregone 回来用这时剩余的 Draw 和自己的 Amount。它即使拿不到牌也在结算后移除，Stratagem 则保留。一个外层 end_turn 可以前后对应不同的原生候选和数量。固定版两者的中英文模板在相同 Amount 时渲染同字，不能据显示文字推断实际 Hook 身份。
3. **Tutor 的选择属于多人域。** 它在 Regent 卡池中有定义，但明确声明 MultiplayerOnly。普通手动出牌的 `CardModel.CanPlay` 还要求至少两位活着的 PlayerCreature，默认无显式目标的原生自动出牌也找不到另一位活着的玩家。目标一旦合法，负责选牌的是目标玩家，牌堆和手牌都属于目标。不能从程序集直引数推断普通单人多了一个选择来源。

四个搬牌多选的表列 Hand 是传给原生命令的目标。一般 `CardPileCmd.Add` 在实际加牌时还检查满手和规则 Hook，未保证所有实例最终仍在手牌。Charge、Séance 的表列变形使用同一战斗牌堆，`TransformTo` 的替换结果与后续 Hook 也受当步状态约束。两种药水所选目标是实际被使用的玩家，Liquid Memories 调用 `SetToFreeThisTurn` 后才加到手。Seeker Strike 的抽样结果从实际候选发布，内部洗样次序没有直接的可见面板。

## 复核

照[父级提取流程](../README.md)重建 members.tsv，取 `rule=combat-pile` 且目标签名为 `Commands.CardSelectCmd::FromCombatPile` 的直接调用。以下对调用者完整身份与原版 IL 偏移做双向差。再以 ILSpy 对相应外层类和共用方法核对表内语义。只重读固定发行程序集，没有运行游戏。

```sh
cd specs/scene-action-schema-20261117/native-audit/selectors
diff -u <(rg '^site\t.*"rule":"combat-pile"' members.tsv | cut -f2 | sort) \
  <(tail -n +2 combat-pile/sites.tsv | cut -f1 | sort)
```
