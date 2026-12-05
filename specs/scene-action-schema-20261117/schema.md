# 场景、玩家与动作 schema

本文记录首版公开场景契约。其中 JS 调用示例、归档接口和测试路径保存在历史提交。现行训练使用引擎发布的嵌入配方和原生公开归档。 [历史证据与提交](../../reports/rebuild-evidence.md#node-诊断与历史用例) · [现行传输与配方](../typed-decision-embedding-20261129.md)

2026-11-19 · `scene-action-v2` · 单人在线 RL，build 24724944，无运行 modifiers，A0–A10

首版训练观察以 [017 工单](../../issues/schema-017.md) 的八组字段为准。工单给出每项适用的决策、CLI 来源、模型读口和已知缺口。动作由当步合法域约束，训练使用已提交动作的真实后继和经确认的终局。[动作编码](action-encoding.md) · [轨迹及监督](reference.md#8-在线轨迹与监督资格)

## 1. 类型索引

下文说明已有公开协议能表达什么。策略读取的值集中在 `Observation.player`、`Observation.scene` 及 `ActionSpace` 中，`DecisionSnapshot` 和 `ExecutionReceipt` 将动作与后继关联。实例牌面、动态效果和可查的机制说明按其适用时点发布。[完整类型声明](schema.d.ts) · [字段参考](reference.md)

## 2. 一次决策

首版策略编码器从 `history.policyInputSource()` 取得当前观察、当前合法域，以及此前有选择分支且已提交的观察与动作。强制结算更新后继观察。采样器在当步合法前缀上选出一个 `CompleteAction`。`DecisionSnapshot.decision` 由采集端关联提交，`catalog_id` 和 `publication_id` 在局内固定。归档重放使用同一模型历史规则。策略输入（`src/schema/cli-history.mjs`） · 采样（`src/schema/online-policy.mjs`） · 归档重放（`src/schema/cli-live-run.mjs`）

- `observation.player`描述玩家身份、进度、资源、持有物、永久牌组和自身战斗状态。
- `observation.scene`描述当前交互、房间/Boss、公开战斗和可查地图，以及本类场景的专属内容。
- `observation.card_refs` 为当前决策引用的分组牌实例提供路由。普通观察中的牌组和牌堆只携带公开内容。
- `observation.inspections` 保存当步公开的机制说明和警告。牌面、牌堆和卡牌对比已有专用结构，使用同一份事实。
- `actions`直接发布当前合法域。有限动作列完整行，组合选择用封闭的参数规则表达。

`decision` 由局 ID 和递增 revision 组成。它与动作请求 ID 都属于 CPU 元数据。执行器负责实例寻址，可以使用多次内部调用完成一个意图。

原生共用的展示入口负责物化结构化字段与实际显示的文本。例如事件页保留本地化后正文，意图附带可查 tooltip。遇到暂未解析的句子仍可保留原始显示文本。无需逐个事件为每一种机制新增字段。免费查看的投影在同一 revision 下完成，粘贴到下一步的旧数据不能证明本步可见。仅在两步之间公开的结果通过 `PublicDisclosure` 附于本次执行回执，提供给后继决策的历史。

事件按钮按当前实例保留可查提示。两张预览即使共用卡牌定义，牌型、效果和升级情况也可以不同。按钮查阅（`tests/schema/event-option-tips.mjs`）

牌组归玩家，地图归场景，均可作为独立资料查阅。`Shared` 可内联或者引用完整不可变块。牌组块只包含公开描述、数量及公开顺序，内容相同即复用同一身份。当前决策的引用在快照中单独发布。

首版采集端对每步调用 `createSharedAssetStore().writeSnapshot`，同一局复用一个 store。返回值包含引用形式的快照及本次新增块。先保存新增块，再发布引用它们的快照。读者以 `readAsset(id)` 提供块，用 `readSnapshot` 恢复该步的完整观察和动作域。会话在相邻决策间可复用公开牌面的分组键，始终重新绑定当步的可执行实例。共享读写实现（`src/schema/shared-assets.mjs`） · 读回与跨决策测试（`tests/schema/shared-assets.mjs`）

## 3. 状态、实例与共享

`Value` 有 `known`、`unknown`、`not_applicable` 和 `not_provided` 四种状态。`known` 可携带空列表、允许的 null 或真实零。缺席的辅助输入用 `not_provided`，已确认没有药水时记录 `known([])`。合法域的必需数据缺失时结束该局采集。[字段规则](reference.md#2-组装共享和实例)

公开顺序按来源保留，隐藏顺序不构造。原生None/Unknown仍可为合法游戏类别，尤其地图Unknown是已知问号节点。

`ObjectKey` 的执行权限限于本次决策。`CardUse` 引用当前已描述的 `Card` 或 `CardRef`，也可用 `offer` 内联新公开的候选。回执证明手牌、play 或敌人集合连续时，才可跨两帧按键对齐对应实例。

`CardCollection` 用于 deck、draw、discard、exhaust。每个 `CardGroup` 保存相同的公开牌面、查阅结果和实际张数。`display_order` 保存玩家查看列表时的组顺序；`sequence` 保存独立公开的实际机制顺序，也可以只含少量已透露的位置。只有当前动作或公开候选需要定位具体牌时才发布该实例的 `CardRef`。手牌、play、offer 保留单实例。 [分组与引用规则](reference.md#2-组装共享和实例)

## 4. 玩家与公共场景内容

| 归属 | 内容 |
|---|---|
| 身份与进度 | character、ascension、act、act_definition、floor |
| 自身资源与状态 | hp、max_hp、block、gold、max_potion_count、powers |
| 持有物 | relics、potions；独立可查永久deck |
| 自身战斗状态 | player_turn、energy、max_energy、stars、orb_slots、hand、draw、discard、exhaust、play、pets、orbs |
| 公共场景资料 | room_type、boss、map、battle |
| battle | round、公开行动阶段、存活敌人的生命显示、powers 和 intents。在已核实的稳定战斗，`retained_enemy_bodies` 单独保存倒下后仍留场的身体引用、种类和槽位。动作目标由当步合法域提供。 |

player_turn为回合编号。格挡和自身Power按本次公开来源提供，不因PCS不存在就删掉。自身战斗与场景battle分别按可用性表达，不只看scene.type/room_type。不适用的公共块只表达状态，不实际创建敌人或地图占位。

## 5. 十二种场景

| type | 专属内容与决策 |
|---|---|
| combat | 当前battle；use来源和合法目标、end_turn等 |
| shop | 卡／遗物／药水／删牌服务／出口条目；删牌服务提供card_argument |
| event | 当前event、page、options；不提前读取未来页面 |
| rest | RestOption或出口；SMITH/COOK提供card_argument，CLONE没有选牌参数 |
| treasure | 未开宝箱或已揭示遗物；在有实质替代动作时开放开箱，揭示后按实际权限领取或放弃 |
| rewards | 金币、药水、遗物、普通卡牌奖励、特殊单卡、删牌奖励六分支 |
| card_reward | source、当前cards、alternatives；Skip/REROLL/SACRIFICE保留区别 |
| card_select | 真正待决的SelectionContract，例如抽牌后才公开的弃牌选择 |
| bundle_select | source及当前bundles；选整个包，不任取包内卡 |
| map | 当前地图与travel合法目的地 |
| crystal | 11×11 棋盘的逐格公开观察，divine 的工具和原格坐标 |
| terminal | 原生确认的 victory 或 defeat，动作域为 terminal。 |

类型按当前游戏交互划分，不按窗口或房间名字猜。商店可以位于事件房间；水晶球虽来自旧event_choice，也有自己的语义模板。

待决选择带上本次仍公开的背景，不复制上一帧。当前来源确实会在战斗内card_select/card_reward/bundle_select重新发布战斗信息；战后奖励不能因room_type仍为战斗就继承过去敌人。

地图保留节点坐标、类别、children、当前位置及 visited 集合。坐标范围 18 行 7 列。地图连线和合法旅行分别发布。

修复候选发布中的 Boss 地图节点可分别带遭遇定义，按坐标映射到 `MapNode.encounter`；战斗宠物另保存当步发布的存活状态。揭示宝箱的遗物行按实际公开顺序读回，动作仍各自绑定当前行。未开箱和揭示后空结果走各自的原生边界。 [修复候选的发布差分](cli-publication-v4.md#求差和证据等级)

水晶球逐格保留坐标、遮罩和可确认为空、已知物品或揭开但不可辨的状态。结构化属性必须有公开依据，只在遮罩足以证明时才发布已知空格。[逐格规则](reference.md#6-空间规则)

## 6. 动作意图与决策步

| operation | 参数与含义 |
|---|---|
| buy | 接受商品／服务交易，shop_entry；已公开的删牌目标通过cards给出 |
| use | 主动使用手牌／药水，source及适用target |
| choose | 回答当前选择，submit(selected)或cancel；SMITH/COOK等选项可附cards |
| travel | 地图目的地destination |
| divine | 水晶球tool、x、y |
| discard | 放弃持有药水source；不新增主动弃手牌能力 |
| end_turn | 结束当前回合 |
| open_chest | 打开未开宝箱，在有实质替代动作时发布 |
| take_reward | 领取／开启奖励reward |
| skip_reward | 放弃一项奖励reward |
| leave | 结束当前交互，scope=room/rewards |

buy/use/choose复用稳定意图；travel不再藏在choose的map分支里。leave统一房间退出和奖励处理结束，但逐项skip_reward仍独立。操作种类数不是设计目标。

普通商店删牌、SMITH、COOK 在父页公开候选。当查看候选期间没有可插入的行动时，一次提交买服务或选择休息选项及其牌参数。如果能在子窗口结算药水，`card_argument.submission="open_selection"` 表示先选择服务或选项，再从新决策选牌、用药或弃药。每条路径各记录实际提交的条件概率。免费查看牌面、预览和撤选均不计步。CLONE只选选项，克隆带Clone附魔的牌是效果，不增加任选卡能力。

无实质玩家分支的强制结算由引擎完成，保留原生费用、触发、随机调用与公开结果。处理到下一处真实选择即发布新决策。只有一件奖励时仍须核对放弃权，领取和放弃会改变结果时两者都保留。 [自动推进与决策边界](action-normalization.md#2-什么构成一次完整决策)

Acrobatics的抽后弃牌、Discovery的生成后选牌必须在公开新结果后继续choose。是否合并还要检查中间可插入的行动、取消副作用、支付与随机顺序以及真实等待/回报，不以“当前没看见新信息”单独判定。

## 7. 动作合法域

ActionSpace.active发布ActionRule列表：finite完整合法行，pending_cards读取当前SelectionContract，purchase_cards读取删牌服务的CardArgument，option_cards读取SMITH/COOK的CardArgument。参数域只存一份，不枚举卡牌组合，也不按旧命令拆出一个多余启动动作。

现行策略先从引擎发布的配方动作中选择根动作。组合选择沿实际发布的前缀推进，每个前缀只开放仍可形成合法完整动作的后继。有序选牌保序，无序选牌使用当前候选顺序，坐标与目标沿发布的联合合法域选择。行为记录保存完整动作的对数概率。 [动作路由和合法前缀](action-encoding.md)

CardArgument 描述当前候选、有效数量、顺序及公开变化预览。升级预览使用当前卡实例。SelectionContract.ui 保存这次发布的手牌或网格选择形式，order 表示选择顺序是否影响提交。最多选一张时，两种形式都能给出相同的无序动作。maximum 保存按候选数量收紧的有效上限。

动作提交绑定 `before` 及 `request_id`。`advanced` 和 `terminal` 回执直接交付同一次执行产生的后继快照，后继可以是新的待决选择。`abandoned`、`rejected` 和 `interrupted` 分别记录主动弃局、确定未执行或无法建立完整后继。 [执行回执](reference.md#7-动作合法性与执行)

## 8. 在线采集与训练

当前 Python 在线路径按计划槽确定 GRPO 组资格。生产实体数值列按[行为、失败与迁移契约](../online-training-performance-20261126.md#3-行为失败与迁移契约)迁移，进度和验收以该规格为准。下文记录公开语义和归档契约。

`DefinitionCatalog` 按内容身份保存静态字段、canonical 参数、正向机制标签及来源。快照可经定义查询已绑定的 canonical 值。目录缺席或某项未知时，`CardFacts.canonical_parameters` 保存该步另有来源的公开参数。公开预览与实例值各自保留。`audit_text` 正文留作 CPU 资料。

一条 `LiveRun` 从初始决策开始，每个成功动作保存实际执行回执、完整动作概率（如有）和本步进度。后继的结构化原始观察只写一次，成为下一动作的起点，模型特征可按版本派生。训练只接收确认胜利或死亡的 `CompleteLiveRun`。主动弃局、截断和中断记录用于诊断。终局监督 GRPO 先固定组内局 ID、开局条件与冻结策略，再独立采样每局。环境 seed 只在采集端用于定义开局。 [采样组资格](reference.md#grpo-采样组)

当前已实现 `CompleteLiveRun` 的逐行冷读、默认按幕进度评分与显式胜败评分。采集时保留独立的受信来源和运行身份，写端摘要绑定实际落盘的观察、行为、完整动作及其后继。读端核对同一局的公开输入和合法域，直到唯一原生终局。两局不同种子的真实数据已分别经过冷启动和进程复用。正式模型及 GRPO 组的入库条件独立于这项胜败监督。[读取示例](../../docs/engine.md#从完整局读出胜败和按幕进度) · [实测](../../issues/schema-015.md#原生胜败监督的合格局)

归档将会话返回的提交和回执作为同一条记录保存，按局、步号和请求 ID 读回。如果事后重写已存动作并沿用原请求 ID，历史接口无法从这个 ID 恢复原动作。历史接口契约（`src/schema/cli-history.mjs`）

场景 schema 是权威的公开观察契约。`D_i` 表达真实 `S_i` 到 `S_{i+1}` 的部分内容差分。模型输入为 `[A_0,D_0,...,A_{n-1},D_{n-1},S_n]`，先预测 `A_n`，再以已选动作预测 `D_n`。 [架构决定](../../docs/adr/0003-action-before-difference.md) · [差分 schema 草案](model-change-draft.md)

## 9. 接口验收

观察读回按 [017 的字段及适用条件](../../issues/schema-017.md) 验收。动作和监督从改动影响的训练路径验收。例如，改动目标选择时，用一个多目标决策验证策略只能采到当步合法目标、执行器能指回所选实例、回执交付同次提交的后继。改动评分时，用已有终局和缺失进度的记录验证对应标签。复用同一批数据；仅在已有证据无法区分结果时补一个反例。动作采样（`tests/schema/online-policy.mjs`） · 整局评分（`tests/schema/cli-live-run.mjs`）

在 CLI 消费边界校验会影响训练的语义，在提交边界校验当前决策和动作，在归档读回时校验来源与连续性。采样器可以直接使用同一编解码器刚刚生成的完整动作。发生隐藏游戏状态泄漏、遗漏实质选择、错误后继或已测吞吐回退时，按受影响的路径回查引擎。[覆盖与已知缺口](coverage.md)

Protobuf 是候选传输编码。字段映射及跨语言往返需按同一组公开用例验收。 [Protobuf 候选](protobuf.md)
