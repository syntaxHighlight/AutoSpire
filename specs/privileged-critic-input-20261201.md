# 特权价值输入与数值传输

**状态　已接入在线训练。** C# 生成领域记录，在线回执传输数值列，Python 轨迹保留逐步对齐的只读列。特权信息包含真实抽牌顺序、当前幕普通及精英遭遇短前缀、下一次敌人招式预览和受支持的合法问号房预览。

## 1. 决策边界

在动作提交前的稳定决策上，C# 用同一份原生状态生成公开配方与特权输入。每份特权输入绑定当前决策修订。训练采集会话在现有在线回执中接收特权输入。一个回执含多步强制结算时，只为即将交给策略的实质决策生成一份。开局后的首个实质决策适用同样规则。终局和指令失败走现有的结算与错误回执。

模型配置启用 `critic` 后，在线训练以 `RecipeCollector(..., critic_inputs=True)` 采集。轨迹中的 `critic_inputs`、`critic_credit` 与 `steps` 逐项对应。检查点绑定招式词表 ID 和大小。价值模型用独立查询、Transformer 和 MLP，读取同修订的公开实体、MinGRU 历史和特权摘要。抽牌、普通遭遇、精英遭遇、敌招和问号房各自汇总为最多一个 token，按序列位置表达牌和遭遇的顺序，按公开实体锚定敌招和房间预览。可用性与各类行数随查询输入。策略和已结算历史读取公开配方，后继监督读取已确认的公开后态，评估和公开归档使用公开记录。专用的 `record` 命令将特权数值列写入单独的本地文件，`replay` 以公开回执重建信用边界。 [采集器](../src/autospire/rollouts/recipe_collection.py) · [价值头](../src/autospire/mlx_model/critic.py) · [录制与回放](../docs/engine.md#录制与回放)

## 2. C# 领域 schema

| 记录 | 内容与来源 | 适用条件 |
| --- | --- | --- |
| 抽牌堆快照 | 沿实际抽取方向取前 8 张。每项为原生卡牌定义 ID 和当前升级等级，位置由列表顺序确定。 | 在可信的出牌阶段发布。已知空牌堆发布空列表。策略继续通过公开配方获得游戏规则已经揭示的位置。 [原生快照](../vendor/sts2-cli/src/Sts2Headless/Training/RunSimulator.CriticInputs.cs) · [公开顺序契约](scene-action-schema-20261117/reference.md#2-组装共享和实例) |
| 当前幕遭遇快照 | 按原生取用顺序读取普通、精英各自已生成的前 3 项。短队列按实际长度发布，两类独立表示可用性。 | 本幕对应队列存在时发布。首项表示进入该类型房间时所取的队列项。具体怪物组成按实际入场时的原生生成规则决定。 [遭遇生成](scene-action-schema-20261117/native-audit/run-generation/README.md#全部幕池遭遇) |
| 敌人招式预览 | 每项包含当前敌人引用，以及预览招式的怪物定义 ID 和原生 `MoveState.StateId`。复制 `MonsterAi` 随机流，按原生敌人行顺序推演当前招式完成后的下一次抽签。 | 在可信的出牌阶段发布已取得结果的行。首版支持直接后继和已核实的原生常量权重分支。遇到无法安全推演的分支时保留此前确定的前缀。玩家动作、召唤和其他随机消耗都可能改变真实结果。 [原生预览](../vendor/sts2-cli/src/Sts2Headless/Training/CriticMovePreview.cs) · [AlphaDefect 的敌招推演](https://github.com/hmty-CHEN/AlphaDefect-Public/blob/51b6ccba61d181740a040be0d76874a8f72ad544/engine/Sts2Headless/Engine/Obs/Privileged.cs#L23-L50) |
| 问号房预览 | 每项包含一个当前合法的问号节点引用及其预测房间类型。每个候选从同一动作前状态复制 RNG 和概率表，应用该节点的原生过滤和 Hook。 | 已核实的原生地图决策上发布。 [原生问号房规则](scene-action-schema-20261117/native-audit/run-generation/README.md#问号事件与覆盖规则) |

前两类是已物化的原生事实，后两类是基于明确假设的预测。推演使用隔离的随机流及可变状态。问号候选在采样前统一生成，敌招预览使用当前局面。实际选中动作后的随机结果通过其真实回执进入后继和监督。

## 3. 线上数值布局

沿用现行 varint32 分帧与 Protobuf 回执。新增一个可选的训练附件，挂在在线信封上，携带一个对应的决策修订。当前归档写入会复用 `RecipeReply`，因此附件挂在它外面。训练采集器使用同一回执里的 `DecisionRecipes` 核对修订，并沿用会话词表绑定。 [信封定义](../vendor/sts2-cli/src/Sts2Headless/Protocol/public_decision.proto#L11) · [现有配方列](../vendor/sts2-cli/src/Sts2Headless/Protocol/public_decision.proto#L1098)

| 列块 | 列布局 | 行的解释 |
| --- | --- | --- |
| 抽牌堆 | `card_definition_index: u32[]`，`upgrade_level: u32[]` | 两列同长。第 0 行是下一张牌。允许重复卡牌定义及等级 |
| 遭遇前缀 | 可选的 `normal_definition_indices_u32` 和 `elite_definition_indices_u32` | 两列各自按原生消费顺序保存 1–3 个词表索引 |
| 敌招预览 | `enemy_row: u32[]`，`move_index: u32[]` | 两列同长。敌人行号是同修订完整公开配方的 `enemies` 区块内零基行号 |
| 问号房预览 | `map_node_row: u32[]`，`room_kind: u8[]` | 两列同长。节点行号是同修订完整公开配方的 `map_nodes` 区块内零基行号。房间类型编码为 1 事件、2 普通遭遇、3 宝箱、4 商店、5 精英遭遇 |

每类列块有独立的存在性。块内数组各自放在 `bytes` 字段中。多字节列采用小端，行数由字节长度除以元素宽度确定。卡牌与遭遇使用已安装配方词表的定义嵌入索引。招式词表从原生图鉴中各怪物的初始状态机生成，按 `(怪物定义 ID, StateId)` 排序后分配零基索引。会话安装时传词表 ID 和大小，运行时新增且不在表中的招式行缺席。价值头的检查点应绑定该词表 ID。 [定义索引](../vendor/sts2-cli/src/Sts2Headless/Preparation/RecipeVocabularyLookup.cs#L16) · [招式词表](../vendor/sts2-cli/src/Sts2Headless/Training/CriticMoveVocabulary.cs)

缺席块或稀疏列里缺失的行，在价值输入中用可用性掩码表示。显式空牌堆和升级等级 0 保持各自的已知语义。Python 在收帧时一次核对修订、词表绑定、列长度、索引范围和行引用唯一性。错位或损坏的附件按现有无效回执路径处理。合法的未知结果以缺席表达。校验后由轨迹持有只读数值视图，模型组批时直接消费。

## 4. 价值训练与信用分配

同一 Critic 编码和隐层后有两个标量读出。所有决策的主目标为整局剩余进度 `R - P(s)`，其中 `R` 是终局进度分，`P(s)` 是决策前已确认的累计进度分。战斗决策另回归本战存活，存活为 `10/191`，失败为 0。对战斗决策先将两个目标的平方误差相加，再按已有 Critic 损失权重和阶段归一化汇总。单独记录的存活 MSE 是战斗决策上的均值。价值输入经独立权重的 Transformer 融合，block 配置沿用主干。零层配置对有效 token 池化。价值损失训练价值头、共享实体编码和历史编码。启用信用修正时，价值预测和价值回归梯度在同一冻结权重下产生。策略与后继一起提交优化器更新。 [融合头](../src/autospire/mlx_model/critic.py) · [更新目标](../src/autospire/training/rloo.py)

- 战斗内 GAE 延续到本战最后一步，用下一个真实决策点的整局剩余价值作引导。终局以真实终局分结算奖励，末值为零。局部 GAE 减去本战首个决策的整局剩余残差，再按权重修正整局 RLOO 优势，避免重复计算后半局。
- 局外 GAE 在真实局外决策锚之间递推，必要时跨过没有局外决策的间隔，直接连接下一个局外锚。局外信用以首次局外决策的整局剩余残差为基准。
- `combatCreditWeight` 和 `betweenCombatCreditWeight` 分别覆盖共享默认值 `criticCreditWeight`。`criticWarmupRounds` 的前 N 轮让两个阶段都使用原始留一策略优势，价值回归继续训练。启用 Critic 的实验身份使用 `combat-bootstrap-survival-v1`。新的价值目标和辅助输出需要使用新实验目录。

只对有已知进度且所在组取得资格的轨迹使用价值和策略更新。未取得组资格但有真实后继的轨迹继续贡献后继监督。 [信用计算](../src/autospire/training/critic_credit.py) · [训练配置](../docs/engine.md#特权-critic)

## 5. 验收和待核实事项

- [x] **数值与语义。** 原生检查覆盖抽取方向、升级等级、已知空牌堆、队列首项、同种怪物实例和无结果的预览。Python 检查覆盖错修订、错误列长度和越界行。 [原生检查](../vendor/sts2-cli/tests/Observation.Checks/NativeCriticInputChecks.cs) · [回执校验](../tests/autospire/test_recipe_wire.py)
- [x] **随机流隔离。** 同种子配对经过两次结束回合，公开配方、合法行动、执行进度及后继一致。同一稳定前态的重复读取一致。原生检查覆盖共享随机流上三只同种敌人的实际抽签。 [线上配对](../tests/autospire/test_native_recipe_session.py) · [原生检查](../vendor/sts2-cli/tests/Observation.Checks/NativeCriticInputChecks.cs)
- [x] **消费者隔离。** 同一公开帧带有特权附件时，固定权重的策略输出和行为 logP 保持一致。冷读归档重建相同的动作历史，归档仅含公开数据。首帧特权输入校验失败时保留公开开局。 [采集验证](../tests/autospire/test_recipe_collection.py) · [策略验证](../tests/autospire/test_native_recipe_session.py)
- [x] **价值训练。** 数值组批覆盖输入缺席、空牌堆、稀疏行与填充。梯度回归核对固定的策略信用和共享特征梯度。轨迹检查覆盖战斗中选牌、强制跨战和局外尾段。 [价值头测试](../tests/autospire/test_recipe_critic.py) · [信用测试](../tests/autospire/test_critic_credit.py) · [更新测试](../tests/autospire/test_rloo.py)

问号房预览覆盖标准单人局的已结算地图选择。原生检查逐候选对照过滤、看见的房间类型、RNG 与概率表的隔离。载入模组、尚有未决操作及其他未覆盖条件时，预览列缺席。 [原生预览实现](../vendor/sts2-cli/src/Sts2Headless/Training/CriticRoomPreview.cs)
