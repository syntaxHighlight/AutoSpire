# 场景、玩家与动作 schema

2026-11-18 · `scene-action-v2` · 在线决策、转移与变化监督设计

原生引擎在每个决策点发布公开观察与合法动作。每次成功执行记录真实后继，整局确认原生胜利或死亡后才进入训练。 [类型契约](schema.d.ts) · [字段规则](reference.md) · [动作编码](action-encoding.md) · [覆盖核对表](coverage.md) · [变化监督](observation-change.md)

观察 schema 结构化记录原生引擎在该决策公开的原始信息，保留可见内容、公开位置、顺序和可用性。共享引用和分组可以节省空间，消费后须能恢复对应的公开事实。模型输入和变化监督由真实观察派生。引擎负责发布真实后继和完整合法域。

类型与当前合法性仍分别校验。例如BuyWithCards规定交易及牌参数的形状，当前服务的CardArgument给出实际候选和数量，执行时还需验证快照与游戏状态。动态合法域随本次快照发布，静态类型不代替它。

采集器从新局开始记录在线轨迹。动作含义由原生规则、公开信息、实际可选分支与执行效果确定。

范围固定为 build 24724944、单人、无运行 modifiers、A0–A10。训练直接读取 `sts2-cli` 的权威决策接口。引擎可以越过无实质选择的界面步骤，仍须发布完整的实质选择域。免费可查资料按发布器能力结构化提供。与原版界面的保真度独立核对。 [公开接口覆盖与缺口](../../reports/rebuild-evidence.md#公开接口覆盖与缺口)

## 1. 完整清单

| 类别 | 实际需要的schema |
|---|---|
| 观察入口 | DecisionSnapshot、Observation、PlayerState、PlayerCombat、Scene |
| 基础值 | Value、ExactNumber、Shared、DefinitionId、ObjectKey、SourceIdentity及类别枚举 |
| 游戏内容 | CardFacts、CardDescription、Card、CardUse、CardCollection、CardGroup、CardRef、Power、Intent、Enemy、Pet、Orb、Relic、Potion、CardEffect |
| 参数与预览 | ParameterIdentity、ParameterValue、Parameter、ParameterSet、Parameters、CardPreview、Cost、StarCost、StaticCost |
| 动作参数域 | CardArgument、CardChangePreview、SelectionContract |
| 可查资料 | CardCollection、MapState、PublicFace、Inspection、CardInspection、PublicCompendium、SharedAsset |
| 场景内容 | SceneBase、Battle、ShopEntry、EventOption、RestOption、RewardEntry、RewardAlternative、Bundle、CrystalCell、CrystalAppearance |
| 十二种场景 | CombatScene、ShopScene、EventScene、RestScene、TreasureScene、RewardsScene、CardRewardScene、CardSelectScene、BundleSelectScene、MapScene、CrystalScene、TerminalScene |
| 动作与合法性 | CompleteAction、ActionRule、ActionSpace、ActionSubmission；模型侧 ActionToken、ActionCodec |
| 执行资料 | PublicationProfile、DecisionRef、ExecutionReceipt、PublicDisclosure；原生实例路由由执行器内部维护 |
| 定义与来源 | Definition、DefinitionCatalog、Category、NativeParameterSources、ParameterSourceRule |
| 在线轨迹 | CompleteLiveRun、IncompleteLiveRun、LiveTransition、Progress、GrpoGroupPlan、GrpoGroup |
| 变化监督 | EffectObservation、ObservationChange、ChangeTarget、CompactChange |

费用、效果、Intent、参数与预览直接属于相应游戏描述。现有面板、悬浮解释和地图历史的语义内容按对象或坐标关联，原生窗口层级与装饰信息不进入契约。

## 2. 一次决策

DecisionSnapshot 包含 `decision`、`catalog_id`、`publication_id`、`observation` 和 `actions`。目录与发布配置在整局固定，引用用于验证和寻址。

- `observation.player`描述玩家身份、进度、资源、持有物、永久牌组和自身战斗状态。
- `observation.scene`描述当前交互、房间/Boss、公开战斗和可查地图，以及本类场景的专属内容。
- `observation.card_refs` 为当前决策引用的分组牌实例提供路由。普通观察中的牌组和牌堆只携带公开内容。
- `observation.inspections` 保存本次显示或可免费查阅的说明、警告、语义图像和历史。牌面、牌堆和卡牌对比已有专用结构，使用同一份事实。
- `observation.compendium` 可引用暂停菜单当前公开的图鉴，遵循原生的可查条件与内容遮蔽。
- `actions`直接发布当前合法域。有限动作列完整行，组合选择用封闭的参数规则表达。

`decision` 由局 ID 和递增 revision 组成。它与动作请求 ID 都属于 CPU 元数据。执行器负责实例寻址，可以使用多次内部调用完成一个意图。

原生共用的展示入口负责物化结构化字段与实际显示的文本。例如事件页保留本地化后正文，意图附带可查 tooltip。遇到暂未解析的句子仍可保留原始显示文本。无需逐个事件为每一种机制新增字段。免费查看的投影在同一 revision 下完成，粘贴到下一步的旧数据不能证明本步可见。仅在两步之间公开的结果通过 `PublicDisclosure` 附于本次执行回执，提供给后继决策的历史。

牌组归玩家，地图归场景，均可作为独立资料查阅。`Shared` 可内联或者引用完整不可变块。牌组块只包含公开描述、数量及公开顺序，内容相同即复用同一身份。当前决策的引用在快照中单独发布。

## 3. 状态、实例与共享

`Value` 有 `known`、`unknown`、`not_applicable` 和 `not_provided` 四种状态。`known` 可携带空列表、允许的 null 或真实零。`not_provided` 专用于发布配置明确缺席的辅助字段，例如尚未接入的图鉴。已支持字段读取失败时回报采集错误。合法域的必需数据缺失时中断整局。 [字段规则](reference.md#2-组装共享和实例)

公开顺序按来源保留，隐藏顺序不构造。原生None/Unknown仍可为合法游戏类别，尤其地图Unknown是已知问号节点。

`ObjectKey` 的执行权限限于本次决策。`CardUse` 引用当前已描述的 `Card` 或 `CardRef`，也可用 `offer` 内联新公开的候选。回执证明手牌、play 或敌人集合连续时，才可跨两帧按键对齐对应实例。

`CardCollection` 用于 deck、draw、discard、exhaust。每个 `CardGroup` 保存相同的公开牌面、查阅结果和实际张数。`display_order` 保存玩家查看列表时的组顺序；`sequence` 保存独立公开的实际机制顺序，也可以只含少量已透露的位置。只有当前动作或公开候选需要定位具体牌时才发布该实例的 `CardRef`。手牌、play、offer 保留单实例。 [分组与引用规则](reference.md#2-组装共享和实例)

## 4. 玩家与公共场景内容

| 归属 | 内容 |
|---|---|
| 身份与进度 | character、ascension、act、floor |
| 自身资源与状态 | hp、max_hp、block、gold、max_potion_count、powers |
| 持有物 | relics、potions；独立可查永久deck |
| 自身战斗状态 | player_turn、energy、max_energy、stars、orb_slots、hand、draw、discard、exhaust、play、pets、orbs |
| 公共场景资料 | room_type、boss、map、battle |
| battle | round、公开行动阶段、存活 Enemy；每个 Enemy 含公开生命显示方式、powers 和 intents |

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
| terminal | victory/defeat，动作域terminal；可查原生局内结算摘要 |

类型按当前游戏交互划分，不按窗口或房间名字猜。商店可以位于事件房间；水晶球虽来自旧event_choice，也有自己的语义模板。

待决选择带上本次仍公开的背景，不复制上一帧。当前来源确实会在战斗内card_select/card_reward/bundle_select重新发布战斗信息；战后奖励不能因room_type仍为战斗就继承过去敌人。

地图保留节点坐标、类别、children、当前位置、visited 集合以及原生允许查看的已访节点记录。坐标范围 18 行 7 列。地图连线和合法旅行分别发布。

水晶球逐格保留坐标、遮罩和可确认为空、已知物品或揭开但不可辨的状态。结构化属性必须有公开依据，部分显露的图案保留实际裁剪。[逐格规则](reference.md#6-空间规则)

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

普通商店删牌、SMITH、COOK的目标和约束可在提交前公开，可直接形成buy(service,cards)或choose(option,cards)。免费打开、预览、撤选不计游戏步。CLONE只选选项，克隆带Clone附魔的牌是效果，不增加任选卡能力。

无实质玩家分支的强制结算由引擎完成，保留原生费用、触发、随机调用与公开结果。处理到下一处真实选择即发布新决策。只有一件奖励时仍须核对放弃权，领取和放弃会改变结果时两者都保留。 [自动推进与决策边界](action-normalization.md#2-什么构成一次完整决策)

Acrobatics的抽后弃牌、Discovery的生成后选牌必须在公开新结果后继续choose。是否合并还要检查中间可插入的行动、取消副作用、支付与随机顺序以及真实等待/回报，不以“当前没看见新信息”单独判定。

## 7. 动作合法域

ActionSpace.active发布ActionRule列表：finite完整合法行，pending_cards读取当前SelectionContract，purchase_cards读取删牌服务的CardArgument，option_cards读取SMITH/COOK的CardArgument。参数域只存一份，不枚举卡牌组合，也不按旧命令拆出一个多余启动动作。

模型编码按操作和参数角色生成唯一序列。每个前缀只允许仍可形成完整合法动作的下一项。有序选牌保序，无序选牌使用当前候选顺序，坐标与目标按发布的联合合法域选择。实际提交时记一次完整动作的条件对数概率。 [动作编码](action-encoding.md)

CardArgument描述当前候选、有效数量、顺序及公开变化预览。升级预览来自当前卡实例，不能用全新canonical卡替代。SelectionContract不携带旧UI类别或请求的巨大上限，原始请求留来源证据。

动作提交绑定 `before` 及 `request_id`。`advanced` 和 `terminal` 回执直接交付同一次执行产生的后继快照，后继可以是新的待决选择。`abandoned`、`rejected` 和 `interrupted` 分别记录主动弃局、确定未执行或无法建立完整后继。 [执行回执](reference.md#7-动作合法性与执行)

## 8. 在线采集与训练

`DefinitionCatalog` 按内容身份保存静态字段、canonical 参数、正向机制标签及来源。快照内的 `Parameters` 只含实例值，canonical 通过定义查询。公开预览和合法域仍供该步决策。`audit_text` 正文留作 CPU 资料。

一条 `LiveRun` 从初始决策开始，每个成功动作保存实际执行回执、完整动作概率（如有）和本步进度。后继的结构化原始观察只写一次，成为下一动作的起点，模型特征可按版本派生。训练只接收确认胜利或死亡的 `CompleteLiveRun`。主动弃局、截断和中断记录用于诊断。终局监督 GRPO 先固定组内局 ID、开局条件与冻结策略，再独立采样每局。环境 seed 只在采集端用于定义开局。 [采样组资格](reference.md#grpo-采样组)

变化预测读取动作前观察 `O_t`、因果历史和实际提交的完整动作。`ObservationChange` 记录实际发生的精确投影变化。`CompactChange` 涵盖 25 个有可用状态的数值和 4 个分类字段。两类标签都可从同一对在线快照派生。 [变化监督](observation-change.md)

## 9. 接口验收

在线接口验收覆盖开局、出牌后嵌套选择、结束回合、终局和执行中断。按原生有效分支核对合法域，在缺少实质选择时停止采集并报告缺口。 [覆盖核对表](coverage.md) · [已知接口缺口](../../reports/rebuild-evidence.md#公开接口覆盖与缺口)

Protobuf 是候选传输编码。字段映射及跨语言往返需按同一组公开用例验收。 [Protobuf 候选](protobuf.md)
