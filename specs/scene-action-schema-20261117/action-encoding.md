# 完整动作与合法前缀

本文中的 `src/schema/` 和 `tests/schema/` 指向历史实现与用例，可从退役前的提交定位。 [历史证据与提交](../../reports/rebuild-evidence.md#node-诊断与历史用例)

公开 `ActionSpace` 定义当前可执行的完整动作。CPU 编解码器按 `action-prefix-v1` 将一次完整动作编成规范 token 序列，并从同一构造派生逐前缀的合法候选。执行与在线轨迹中的动作字段使用 `CompleteAction`。采样、监督和概率重算共用同一语法。 [公开动作规则](reference.md#7-动作合法性与执行) · [编解码类型](action-encoding.d.ts)

## 1. 规范序列

在线采样在打分前确认已编译的编解码器属于当前决策。前缀到达 `complete` 就返回该动作和采样时累计的对数概率。提交端负责检查请求与当前可执行域，离线编解码的往返性质由定向回归验证。在线采样器（`src/schema/online-policy.mjs`）

每条序列从一个 `operation` 开始，随后按下表填写参数。表内角色均为 `object` token，值是本决策内的实例键。坐标、工具、离开范围和控制符使用各自的 token 类型。运行时可为本批候选分配整数行号，按原角色和值还原。实例键只用于寻址。同组的多个合法牌实例可共享描述特征，保留独立候选和各自的执行引用。

| 公开动作 | `operation` 后的规范参数 |
|---|---|
| `use` | `source` → `target` 或 `implicit_target`，后者解码为 `target: null` |
| `discard` | `source` |
| 普通 `buy` | `shop_entry` |
| 带选牌的 `buy` | `shop_entry` → 零或多个 `argument_card` → `list_end` |
| 普通单项 `choose` | `choice_item`，填入 `control: 'submit'` 和单元素 `selected` |
| 带选牌的 `choose` | `choice_item` → 零或多个 `argument_card` → `list_end`，填入选项和 `cards` |
| 待决选牌提交 | 零或多个 `selected_card` → `list_end`，填入 `control: 'submit'` 和 `selected` |
| 待决选牌取消 | `cancel`，填入 `control: 'cancel'` |
| `travel` | `map_position`，选择一组完整 `(row, col)` |
| `divine` | `divination_tool` → `crystal_cell`，选择该工具下的一组完整原格 `(x, y)` |
| `take_reward`、`skip_reward` | `reward` |
| `leave` | `leave_scope` |
| `open_chest`、`end_turn` | 无 |

同一选择对象可出现在不同角色下。`take_reward` 与 `skip_reward` 的同一个 `reward` 也由开头的操作区分。购买或选择参数使用 `cards`，待决选择使用 `selected`。固定长度分支填完即结束，变长分支以 `list_end` 明确提交。训练张量可有 padding，规范序列没有 padding。

`finite` 按完整合法行取后继。选了 `use` 的源以后，目标域只来自该源的合法行。`divine` 的格坐标保留真实的 11×11 精度，模型对棋盘做分区汇聚后仍按原格执行。行列分量或工具与原格的笛卡尔积不能替代当前合法组合。可以依据相同前缀组织有限行以复用查找，组合选牌直接使用 `SelectionContract` 或 `CardArgument`，不展开卡牌子集。

父条目标有 `open_selection` 时，`buy` 或 `choose` 的编码在服务或选项处结束。看到真实子决策后，再根据当步合法域构造选牌、用药或弃药序列。药水槽不能作为选牌答案，父动作也不能附加子页牌参数。没有可插入动作且父条目发布了完整牌参数域时，仍在同一序列中生成牌参数。

带有序父参数的 COOK 按顺序生成两个 `argument_card`，再以 `list_end` 提交。交换两张候选实例会得到另一条合法序列，已有真实地图历史可区分两种移除顺序。 [COOK 提交边界](action-normalization.md#3-已核实的具体边界)

现行 CLI 决策使用 `autospire-observation-v5`。其中的 `autospire-action-ir-v2` 合法行发布 `command` 和带角色的 `parameters`。消费端绑定原生命令和当步实例，再从 `ActionSpace` 生成 `action-prefix-v1` 的规范序列。地图位置和水晶球工具、原格按联合参数校验，组合选牌由 `prompt` 的候选、数量和顺序约束。 CLI 读口（`src/schema/cli-publication.mjs`） · 动作绑定（`src/schema/cli-actions.mjs`）

## 2. 合法前缀与变长选择

当前公开合法域中的每个规范动作对应一条序列。某前缀能补全至少一条合法序列时才有效。`inspect_prefix` 在尚未完成时返回非空的 `legal_next`，每种后继 token 只列一次，已完成时返回对应动作。没有合法补全、已完成后追加 token 或参数角色错误都返回 `invalid`。若固定长度结构与参数规则可能同时进入同一操作，规则必须保证在需要选参数前已经区分，例如同一 `shop_entry` 只能发布普通购买或带参数购买。若动作域重复发布同一完整动作，或令某前缀既能完成又有合法扩展，应在构造 codec 时报告契约错误。 [规则来源](action-normalization.md#4-合法域直接由新契约给出)

- **有序列表**按提交顺序编码。每步的对象候选来自当前公开域中未选且仍有合法补全的实例。
- **定义排序的有序列表**由 `SelectionContract.submission_order_normalization: "definition_ordinal_v1"` 启用。按公开的定义 ID 序值非降序提交，同 ID 的不同实例可以交换。每个前缀只开放 ID 不低于上一张且仍能补足最低张数的未选实例。同 ID 的剩余实例计入可补全数量。原生候选位置继续用于执行寻址。[Pael’s Tooth 的适用条件](action-normalization.md#4-合法域直接由新契约给出)
- **无序列表**按该参数域在快照中发布的候选顺序严格递增。保留候选实例，不能根据卡名、分组或不透明键改排。若最低要选 `m` 张，已选 `k` 张，当前候选总数 `n`，选下标 `i` 后必须满足 `k + 1 + (n - i - 1) ≥ m`。这会屏蔽不能达到最低数量的前缀。两类列表都禁止重复实例，达到上限后不再提供对象。
- **提交**在已选数量满足当前约束时开放 `list_end`。`minimum = 0` 时，列表起点就允许 `list_end`。达到上限时，提交分支只允许 `list_end`。
- **取消**只在待决选择的起点开放，前提是 `cancelable` 确认原生存在独立且有效的取消结果。`minimum = 0` 的空提交与独立取消可同时合法。同一原生结果只有一个规范回答。取消可占一条合法路径，列表中间的减选、退回或免费取消参数准备可在提交前完成。选择游戏提供的 `Skip` 替代项仍是选中该对象后提交。

当前选牌绑定将允许空提交的原生空结果编码为 `list_end`。下限为正且原生允许取消时，使用 `cancel`。不同的公开执行结果各有自己的条件概率。 原生选牌绑定（`src/schema/cli-actions.mjs`）

`encode` 接受当前合法的规范动作。未规范化的无序成员排列应在公开动作进入该接口前根据原候选顺序整理。`decode` 要求 `codec`、`decision`、`catalog_id` 和 `publication_id` 均与重建时使用的版本和快照匹配，且只能在完整序列结束后得到动作。对于同一个快照，合法规范动作与完整序列互相往返，并且已完成序列没有合法扩展。版本、局 ID、revision、共享资料身份和实例键用于绑定、预处理或执行寻址。 [在线执行绑定](reference.md#7-动作合法性与执行)

### 对照样例

下表省略首位 `operation` 并用对象名简写已经绑定角色的 token。假定普通 `use` 合法行含 `(X, null)`、`(Y, E)`，水晶球合法行含 `small (2,3)`、`big (2,4)`。有序与无序选牌均使用候选顺序 `[A, B, C]`，数量恰为二。

| 上下文 | 合法 | 非法 |
|---|---|---|
| `use` | `X, implicit_target` 和 `Y, E` | `X, E`，即使 `E` 对另一张牌合法 |
| `divine` | `small (2,3)` 和 `big (2,4)` | `small (2,4)` |
| 无序选牌 | `A, B, list_end`，`B, C, list_end` | `C` 开头、`B, A`、`A, A`、`B, list_end` |
| 有序选牌 | `A, B, list_end` 与 `B, A, list_end` 各是一种结果 | `A, A`、`B, list_end` |
| 当前开放独立取消的可空选牌 | 单独的 `list_end` 提交 `[]`，单独的 `cancel` 取消 | `A, cancel` |
| `open_chest` | 操作本身已完整 | 操作后附 `reward` 或 `list_end` |

## 3. 完整动作概率

下述前缀归一化用于当前采集器。Swift 模型在有限完整候选和组合入口上共用根分布，并在组合入口内部复用本节的合法前缀。完整动作模型概率见 [场景策略规格](../scene-policy-20261120.md#b3-共享场景主干与完整动作概率)。

对每个非完成前缀，只在 `legal_next` 内归一化。仅有一个合法后继时填入该 token，条件概率为 1。首版使用完整合法域的掩码 softmax。分块打分沿用整个域的归一化常数和抽样分布。若改变采样变换，采集配置需绑定规则及参数，日志记录该实际分布下的概率。

对于实际提交的规范序列 `a = (t₁,…,tₖ)`，记录 `log π(a | O, H) = Σᵢ log π(tᵢ | O, H, t₁,…,tᵢ₋₁)`，其中 `O` 是当步公开信息，`H` 是动作前已提交的因果历史。无序列表每个集合只有一条采样路径，公式直接给出集合的概率。以上无序样例中，若第一个候选 `A`、`B` 的概率为 `0.6`、`0.4`，选 `A` 后 `B`、`C` 的条件概率为 `0.25`、`0.75`，三个集合的动作概率依次为 `0.15`、`0.45`、`0.40`，和为 1。

在线采集使用模型生成时的前缀，训练重算使用已执行动作编码的前缀，两者使用同一合法分支和动作前历史。`LiveTransition.behavior.log_probability` 记录一个完整动作的 log probability。`policy_id` 绑定权重、输入、历史、动作编码和采样规则的版本。GRPO 的概率比在完整动作粒度计算为 `exp(log π_new(a | O, H) − log π_behavior(a | O, H))`。组内整局优势施加到真实已执行的动作。 [在线轨迹与采样组](reference.md#8-在线轨迹与监督资格)

一个由策略选出的序列对应一次 `ActionSubmission`。有选择分支的动作在提交成功后进入策略历史。批量自动推进和通过普通命令提交的唯一合法完整动作都在采集侧执行，其结果体现在下一处策略决策的观察中。完整执行记录保留每步回执。若开箱时存在改变后果的其他行动，则 `open_chest` 仍是策略候选。揭示遗物后，有领取、放弃等独立分支时发布新决策。 [完整决策边界](action-normalization.md#2-什么构成一次完整决策)

## 验收

用同一批公开快照核对 C# 合法域和 Swift 的 `encode`、`decode`、`inspect_prefix`。小型选择域可枚举完整结果，检查成员、顺序、取消、归一化和唯一序列；大域检查前缀补全及实际采样无需枚举完整结果。对真实在线转移核对同一策略重算的逐动作概率比为 1（允许数值误差），并检查过期快照、联合目标、嵌套选择、强制结算和执行失败。
