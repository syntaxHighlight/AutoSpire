# 字段规则、来源与验收

本文中的 `src/schema/` 和 `tests/schema/` 指向历史实现与用例，可从退役前的提交定位。 [历史证据与提交](../../reports/rebuild-evidence.md#node-诊断与历史用例)

首版策略需要读取的观察、适用时点与覆盖结论见 [017 工单](../../issues/schema-017.md)。本页解释已有字段的取值、关联、数量和因果约束，供使用这些字段的读者查询。[类型声明](schema.d.ts) · [变化监督草案](model-change-draft.md) · [接口规格](schema.md)

观察、动作与执行共同使用同一套schema。结构校验、当前合法域校验与执行前状态校验共同使用同一套类型和规则；静态类型通过并不表示在当前快照可执行。合法域由引擎按当前公开状态发布，不能仅从静态类型猜出。

动作意图、决策边界及已核实的原生规则见动作设计。已发布的字段遵循其公开条件，合法域绑定当次决策。 [动作设计](action-normalization.md)

## 1. 基础类型

| 类型 | 确定含义 |
|---|---|
| Int | 原生精确有符号Int32；不接受布尔冒充整数或静默舍入 |
| Count | 非负安全整数，用于记录数、分组数量、索引；不把样本最大值写成全域上限 |
| DecimalString | 原生CLR Decimal的有限十进制精确值，保留96位系数、符号及0–28 scale的数值；不先转float再存 |
| ExactNumber | 明确区分integer与decimal；只用于原生精确参数 |
| Value | `known` 必须有值。`unknown` 表示发布器涵盖该字段，当前公开事实仍未知。`not_applicable` 表示语义不适用。`not_provided` 表示当前发布器没有该字段的公开来源。后三者无 payload。 |
| ObjectKey | 非空不透明关联键，执行作用域为当前决策。回执可证明同局相邻观察中指定集合的键连续性。键本身不得携带隐藏身份、位置或原生路由，始终为 CPU 数据。 |
| DefinitionId | 非空、保持大小写的原生ModelId；未解析也不抹掉已知身份 |
| ContentId | 不可变完整资料块的SHA-256；内容变化生成新身份，加载／并发策略变化不改身份 |
| SourceIdentity | 本次公开prompt.source的原值；定义身份、操作名或事件选项身份都可能出现 |
| CatalogValue | 指定类别在当前build目录中的成员；不是允许任意新增字段的逃生口 |

模型投影按字段规则显式取值。动作与路由的结构是封闭的，以免把带额外参数的提交当作另一个合法动作。没有Value包装的身份、判别标签、动作参数与选择契约字段必须已知。集合状态包住整个集合，成员字段仍独立表达状态。已知空为Known([])，已知无效果为Known(null)。不在完整观察中引入no_update；存储引用必须先解析成当步事实。

DecimalString使用无指数十进制文本，接受可精确表示的原生Decimal；数值相同的比较按精确数值，不因字符串尾零不同产生假差异。JSON／二进制如何表示Int与Value不由此页规定。

## 2. 组装、共享和实例

训练从 `sts2-cli` 的本次决策取得策略使用的公开观察和实质选择，并从同次提交取得后继。本文描述现有字段可表达的内容。新字段按策略输入、动作路由或训练标签的实际用途引入。结构化原始观察可无损分组和共享，数值化、汇聚及降采样由模型输入层执行。私有状态与未来信息不参与补值。 [公开接口覆盖与缺口](../../reports/rebuild-evidence.md#公开接口覆盖与缺口)

在线采集在开局时计算一次 `publication_id`，绑定引擎与游戏版本、观察协议、语言、幕池、目录和晶球可见性缓存。各步引用同一身份。类型表中的 `PublicationProfile` 可用于描述配置，训练快照直接使用 `publication_id`。身份计算与归档读回（`src/schema/cli-live-run.mjs`）

发布器允许 `not_provided` 的字段须为辅助观察。构造合法域所需的对象、候选、坐标和规则仍须齐全。当步未提供的机制说明可标 `not_provided`。已实测的空药水列表送 `known([])`。已遮蔽的牌序用 `unknown`，适用性按当前公开规则判定。一个父区块有状态时，只发布其状态，已知区块内才可以对成员各自标状态。

v5 顶层发布 `decision`、`context`、`player` 和场景当步事实。`autospire` 保存结构化扩展、修订和合法动作 IR。投影区分 `not_provided`、遮蔽的 `unknown`、不适用以及可观察的空值或零。原始 revision、索引和命令用于执行关联，训练 schema 的递增 revision 由真实发布链分配。 [现行协议](../../docs/engine.md#在线策略与采集)

实际发布的 `context.act_id` 以完整原生 `ACT.*` 定义身份映射至 `PlayerState.act_definition`，`act` 保留本局幕序号。静态目录只解析已经发布的定义，原生 ACT 条目使用目录中的 `model_id` 和 `kind`。已显示的 `act_name` 可用作地图查阅的标题。开局配置、幕序号、Boss 和翻译文本各自表达独立的事实。

提供 `get_state` 的发布配置将同一 revision 的只读回读绑定到现有快照。前置拒绝后回读同帧既不增加策略步，也不证明任意提交可重复。已确认的 `abandon_result` 来源可映射为 `abandoned`；它不创建终局快照，且主动弃局不进入训练。 [修复候选的独立证据](cli-publication-v4.md#求差和证据等级)

同一 `ObjectKey` 在观察内唯一标识一个具体实例。`CardUse.reference` 解析到本步的 `Card` 或 `CardRef`。当前公开关系足以确定候选属于现有牌堆时使用引用，独立公开的候选可以内联为 `offer`。引用链、悬空引用和同键冲突均非法。

普通商店的旧发布若同时显示玩家持有 Lord’s Parasol、删牌仍可购买且服务使用状态未经证实，历史在该决策起停止向策略供样，整局从训练资格中排除。动作仍可在原始回执中诊断。若旧策略输入曾包含已禁用删牌服务的未证实报价或候选，冷读可恢复经筛选的公开观察，但不能追认当时的采样概率。[来源与反例](native-audit/selectors/deck-removal/README.md#商店服务的消耗时点) · 终局资格检查（`tests/schema/cli-live-run.mjs`）

活跃战斗发布 `autospire.card_ref_scope=combat_decision_v1` 时，非永久牌组的战斗卡引用只在当前决策内关联牌面、候选和实际命令。读回同一 revision 保留引用，下一次发布重新分配。永久牌组仍可在已证实的披露中关联提交前的原牌。旧生产者在弃牌、洗牌和重抽后仍会复用对象键。无作用域证明且含战斗实例键的旧观察，只能用于相应诊断。历史视图在首次出现这类观察时截断。`history.policyInputSource()` 自该决策起持续返回 `null`，即使稍后读到新的带标记发布。可信链上，该入口将当前观察、动作和历史交给策略特征编码器。原始作用域标记、对象引用的字面值及 CPU 专用 `audit_text` 均须排除在模型特征之外。 [原生反例与作用域](native-audit/ordered-continuity.md) · 输入与采样（`src/schema/online-policy.mjs`） · 旧轨迹历史截断（`tests/schema/old-card-history.mjs`）

Python 生产协议的战斗敌人引用也按修订分配。两次同一战斗、已完成且已排空动作队列的公开可操作场景之间，可随真实回执记录仍在同一公开区块的手牌、play 和敌人对应。回执用前后两次发布各自的区块行号。原生移出、隐藏往返、无法证明可见性的叠层或战斗切换会切断相关对应。敌体仍以留场身体公开时，活敌列表中的消失不足以生成删除标签。强制结算仅沿连续有证据的分步对应合成。 [回执线格式](protobuf.md#当前-python-引擎协议) · [原生观察窗口](native-audit/ordered-continuity.md#可证明的连续性范围)

deck、draw、discard、exhaust 分别发布 `CardCollection`。按完整公开 `CardFacts` 与共同的 `views` 分组，保留可用性、当前牌面、附属效果、费用、实例参数和免费对比。`count` 为正整数。比较前规范化无序参数、关键词和精确数值，将共享块的内联值和引用归一到同一内容身份，再按 `{description, views}` 的 JCS 字节序排序。组内存在不同的可查结果即拆组。`can_play`、本次交互位置和按实例发布的操作预览放在手牌、play 或候选侧。 [规范化规则](observation-change.md#2-从观察生成可应用的变化)

`display_order` 记录原生免费查看的默认展示顺序。`sequence` 记录游戏规则另外公开的实际顺序，下标从公开序列起点零计，抽牌顺序的首位指下一张。两种完整顺序均要求组下标有效、各组出现次数等于该组 `count`。部分公开的 `sequence.positions` 至少一项，按有效位置递增、位置唯一、组使用次数不超过该组 `count`，已完整公开时用 `complete`。`unknown` 表示该顺序适用但当前未公开，`not_applicable` 表示无该顺序语义。`NCardPileScreen.ShowScreen` 对抽牌列表按稀有度和定义 ID 排序后显示；必须使用实际公开结果，隐藏序列不参与分组、排序或候选位置。

固定构建在常规 `combat_play` 中允许查阅牌堆。弃牌与消耗牌格沿用发布列表的顺序。抽牌格按原版 `CardRarity` 的数值和定义 ID 的 Ordinal 顺序排序。一个稀有度与定义只对应一种公开牌面时，以该组张数重复组下标，可以还原 `display_order`。同键有不同牌面时，现行发布缺少其牌格相对位置，完整展示顺序记为 `not_provided`。以上各情况的实际抽取顺序都保持 `unknown`。选牌叠层还受 peek 与牌堆按钮是否启用限制，嵌套选牌中的展示顺序保留缺席。牌堆正反例（`tests/schema/cli-observation.mjs`）

`Observation.card_refs` 只收录当前观察引用、候选或动作需要的分组牌实例。`zone` 指向已知集合，`group` 是有效下标，同组具体引用数至多为 `count`。`display_position` 和 `sequence_position` 各自仅在实例与相应顺序位置的关联确已公开时为已知，位置小于总张数、同集合和同位置类型内唯一，并与对应公开顺序一致。即使知道某位置的组，也不能据此把它强行绑定到同组某个具体候选。实例键只供 CPU 寻址，模型可复用组描述编码。

`Shared` 指向完整不可变的牌组、地图布局、公开面板或公开图像。包必须自包含或绑定可用的内容仓库，并核对类型及内容身份。块身份统一以 `{kind, value}` 的规范 JCS UTF-8 字节计算 SHA-256。计算父块时，所有已知的内联子块先按子块种类得到内容身份，再与引用使用同一引用形态。引用须可解析，禁止循环。相同内容跨 revision 复用。旧 `CardRef` 的执行权限随快照失效，当前合法域和实例映射必须重新校验。

### 原生展示与免费查阅

`PublicText` 保留当前局所用语言中实际显示的文字、换行、公开语义强调和图标。图标使用经过公开渠道确认的稳定词条或素材身份；有可见或可查标签时一并保留。按原生展示解析文本，省略样式或代码控制指令。无需先将规则文本中的每个机制映射为字段。已知数值与真实展示文本可同时存在，并分别注明适用的作用域。事件正文、选项、来源、提示用当步原生本地化结果，保留不同条目的实例身份及实际给出的引用；相同 `option_identity` 不代表同一行。

`Inspection` 附于当前结构化对象或公开坐标，保留界面正在显示或可免费查看的内容。`object` 只能引用快照中的可见对象；剩余 `PublicSubject` 分支分别解析自身资源、集合位置、状态及交互控件。技能效果等无需定义新的查阅类型即可使用按对象关联的 `detail`、`help` 或 `tooltip`。同一次查阅中的提示按原生顺序，允许正文或只读卡面。`CardInspection` 按原生入口发布当前、基础、升级、附魔或变形面板。`illustration` 保留原生明确作为示例的显示结果；未公开的随机变形结果留到实际发生。只读视图没有动作键。公共资料只发布当前可查的实例和受展示规则限制的内容；静态定义目录的覆盖范围不构成观察权限。

普通商店有货遗物的查阅页绑定当步货位引用和定义身份。`detail.shop_relic.visibility` 区分可见、锁定和未发现，标题与正文保存在同条 `detail.content`。可见时另有原生稀有度枚举。锁定与未发现使用相应的原生占位。货架悬停详情单独保留。附加提示来自预览页时以 `source=shop_relic_preview` 标明，当前已支持继承的空提示和固定 Power 提示家族。其他动态提示未提供。购买仍由当前商品的合法动作单独提交。[原生查阅入口](native-audit/scene-closure/dynamic/README.md) · [发布条件](../../vendor/sts2-cli/src/Sts2Headless/AutoSpireShopRelicInspection.cs)

在同一 revision 投影免费查阅，不执行策略动作，也不改变游戏、RNG、进度和可选结果。Peek 底下确实可访问的面板可以读取，无法访问的同类字段按各自可用性处理。免费资料的获取可按需组装，提交权威快照前保存可还原的内容或不可变引用。`inspections=known([])` 表示发布器已覆盖该查阅面且本次无附加内容。发布器当前未提供该查阅面时，用配置允许的 `not_provided`。

额外语义图像仅保存实际公开的图案或空白，采用左上起点、整型像素尺寸、逐行 straight RGBA8、标准带 padding 的 base64；完全透明像素四字节皆为零。图像可共享。语义图像适用于只有公开图案能表达的线索。它不携带导致遮罩的原物件描述，也不提供客户端窗口截图。

例如，三张公开状态相同的牌只写一条 `count=3`。平时可以没有这组牌的实例引用。进入升级选择时，引擎为每张实际可升级牌发布各自的引用和适用预览，三个引用可指向同一组。选中并升级一张后，真实后继的旧组减一，新组加一。

## 3. 玩家、卡牌与附属内容

| 字段／集合 | 规则 |
|---|---|
| character、定义、枚举 | 按本build来源目录校验；未解析定义不等于身份未知 |
| act、floor | `PlayerState.act` 与 `MapLayout.act` 一致，以 1–3 计幕。`PlayerState.floor` 取本幕 `ActFloor`，以 0 开始，切幕重置。全局累计进度单独取 `ExecutionFacts.progress`。 [引擎公开上下文](../../vendor/sts2-cli/src/Sts2Headless/Presentation/RunSimulator.PlayerState.cs#L154) |
| player_turn | PCS.TurnNumber，整数回合编号；来源null为NA，缺失且无可用依据为unknown |
| energy/max_energy | 当前公开战斗中取本次值；不以room_type或上一帧值填充 |
| player.block/powers | 直接读取当前玩家creature的公开值，不以PCS是否存在删掉 |
| deck | 永久牌组；不与战斗副本按相同定义合并 |
| hand/position | 保留公开手牌顺序；仅来源真实提供位置时 known |
| draw | 使用当前公开的分组事实，整个顺序或个别位置只有在明确公开时才可表示 |
| cost/star_cost | 模式和 amount 各有状态。X 的 amount 只有此刻原生显示具体值或可由明确公开支付规则推出时为已知。若卡面只显示 X 且无法推出，值为未知。原生以往捕获的 X 可能与本次支付不同，不可作为替代。unplayable 或无星费时不填真实 0 |
| can_play | 当前手牌显示的可用状态或可由本次公开规则确定的状态。内部 `Card.CanPlay()` 只有等价于公开反馈时提供依据。非手牌为不适用；实际可提交动作以 `ActionSpace` 为准 |
| keywords/native_tags/accepted_tags | 三个不同来源；不得把普通参数名或58个机制标签当卡牌关键词 |
| enchantment/affliction | 每种一个槽；Known(null)是无效果，unknown不是空；不添加原生未发布的动态参数 |
| relic.status/counter | status为Active/Disabled/Normal；counter仅来源显示时known，否则NA |
| relic.wax、relic.melted | 持有实例的蜡制及已熔状态按两个布尔值成对读取。旧帧两者均缺席时保留 `not_provided`。状态禁用本身无法确定是否已熔化。当前持有的蜡制遗物及已分配角色的 Sea Glass 在库存序号处绑定公开标题。Toy Box 的蜡制遗物出现在奖励页时，标题绑定当前奖励引用，定义身份沿用原值。[遗物实例查阅](native-audit/inspection/relic-potion.md) |
| potion.position | 当前容量内的真实药水槽，不能用紧凑列表下标替代；槽位唯一 |
| enemy.position/slot | position为本次存活敌人的列表序号；slot为原生SlotName字符串或已知null，二者均不是持久身份 |
| intents | 来源顺序保留；damage为每次攻击伤害。有damage且来源省略hits时，按当前来源定义为1；非攻击damage/hits为NA |
| powers | 只收IsVisible项；不同Instanced状态分项，不按定义合并 |
| pets/orbs | 只记录实际发布字段；没有自身动态parameters；Pet的Power有自己的参数 |

Card.zone 只取 deck/hand/draw/discard/exhaust/play/offer。手牌与 Orb 的规则上限在原生事实层校验。观察保留完整的活敌、Intent、永久牌组、牌堆、Power、遗物、药水容量、Pet 与候选列表。 [场景容量核查](../../reports/rebuild-evidence.md#场景容量与输入布局)

## 4. 参数、预览与静态资料

参数身份键为(producer,native_name,native_type,binding_kind)，scope 单独保留。CLR 完整泛型类型与名字大小写均保留。canonical、instance_base、instance 各有独立集合状态，同一集合中身份唯一。预览参数的 scope 必须与所属 CardPreview 一致。

`Parameters` 内的记录 scope 必须等于字段名。已绑定的 `Definition.canonical_parameters` 由快照的 `catalog_id` 和定义身份查询。同一步另行发布而目录未提供的值保存在 `CardFacts.canonical_parameters`，已知值冲突时停止接收该帧并保留原始证据。目录和当步均无证据时，该值缺席。实例字段和预览使用各自的值及可用状态。

binding_kind=none对应来源none或已核实的producer:type:name声明指纹，后者规范化为none并在证据中留原值。unknown只保存来源明确发布的未知绑定标记，不吞并多个端点；当前封存训练来源要求manifest接受的none结构。真实实例端点、无法归约的绑定直接报结构覆盖错误，不丢端点继续。

number必须是精确Int/Decimal；boolean必须是布尔语义，旧来源0/1按明确类型转换。audit_text的Value状态只描述CPU正文是否已知；对应的模型数值状态恒为NA，不能把正文Known映射成数值Known，正文不进入决策特征。CalculatedVar.instance_base作为操作数时unknown，不冒充最终结果；原因留来源证据。关键词scope进入keywords，不再放进参数集合。

CardPreview 的来源由所属卡确定。`targeted_preview` 指向当前公开且可触发该预览的对象，例如敌人或可选宠物；`untargeted_preview` 不带目标。不同目标、kind、scope 分开。预览同时记录该上下文原生显示的 `face` 和可公开的计算参数，同组内参数身份唯一。只读取本次原生公开预览。 原生依据为 `NCard.UpdateVisuals`。

固定普通 v4 的 `hand[].damage_by_target` 以 `target_index` 绑定同帧扩展活敌引用，匹配后保存为相应 `targeted_preview.attack_summary`。分别保留明确发布的每击伤害、次数与总量。字段缺席按发布配置及当前来源处理，不以 `DynamicVar` 猜测额外击数。对非攻击或不适用的目标预览，摘要为 `not_applicable`。普通 `after_upgrade` 由按现有升级等级构造的 canonical 克隆产生，保存为 `CardInspection` 的 `canonical_preview` 来源，载荷仍按可用字段表达。它只支持来源关联的查阅语义，不能作为真实实例变化或购买／升级执行回执。 [战斗及升级来源](cli-publication-v4.md#决策和观察字段)

有已核实的实例 Upgrade 预览时，`CardInspection` 保留 `exact_preview` 和该次实际提供的字段。修复发布的 `cards[].target_highlights` 是另一项原生展示事实。Self、AllAllies 的 `player` 映射到玩家，Osty 的引用绑定当前存活宠物，没有活体时保留已知空列表。高亮不改变 `CardPreview` 的数值或目标模式，也不扩展 `ActionSpace`。旧发布缺字段时保留 `not_provided`。

附魔的公开状态、描述键与当前描述参数分别写入 `EnchantmentEffect`。发布的 `stats_availability=known` 允许已知空参数表，`unknown` 保留未解析模板的状态。旧帧没有这些字段时标 `not_provided`。数值、布尔及仅供审计的文本保留各自语义。模型所用的附魔字段由输入和预测差分的覆盖范围决定。

Definition.kind=other只表示没有本规格专属native字段的已注册定义类型；native_kind必须保留原生种类，并继续校验其canonical来源。canonical当前适用于Card/Enchantment/Event/Potion/Power/Relic，其它类型为NA；解析失败为unknown，不能变成已知空。Card/Potion/Relic/Power静态字段全部见类型声明。

DefinitionCatalog 包含完整定义、字段类别目录、自包含参数 producer/type/source 规则和已接受机制标签词表。pool_ids 表达完整 canonical 成员关系，accepted_tags 表达已知的正向机制。静态字段若与实例公开字段同名，通过各自的语义来源解释。

`NativeParameterSources` 保存原生参数来源审核清单，沿用现有 manifest 校验。要求 schema/build 匹配、unresolved 为空、source path/hash/symbols 完整，producer/type/scope/binding 规则受支持。目录只绑定 `parameter_sources_id`。原清单单独随来源资料保存，由发布器和验收工具核对，采集和策略消费只需其身份。所有内容身份的 id 字段自身不参与 payload 哈希，审核资料沿用现有身份算法。

事件page/option及SourceIdentity使用本次公开原值；不从全部本地化键组合猜候选。词表身份是编码阶段的资源选择，不阻止这里完整描述公开标识。RewardAlternative本build封闭为Skip/REROLL/SACRIFICE；after_selected为原生四值枚举，不按名称预测未来结果。

## 5. 场景与条目

| 语义模板 | 当前来源 | 完整内容与限制 |
|---|---|---|
| combat | combat_play | 本次round、存活Enemy；合法动作以actions为准 |
| shop | shop，含事件内商店 | CardOffer、RelicOffer、PotionOffer、RemovalService、Exit；卡牌保留实际价格与 `on_sale` 标记 |
| event | 普通event_choice | event、page、现有选项；公开身份可确定时 `option_identity` 保留原 `option_key`，关联按可见性发布 |
| rest | rest_site | RestOption或Exit；变长，不按不同kind总数限制实例数 |
| treasure | 原生宝箱房 | `unopened` 无预揭遗物；`revealed` 含一件当前可领取或放弃的公开遗物 |
| rewards | reward_screen | 六种RewardEntry；空列表也可能仍需leave_rewards |
| card_reward | card_reward | 候选动态数量，不能写死3/4；替代项至多2个 |
| card_select | card_select | 当前 SelectionContract，来源取当前公开选择 |
| bundle_select | bundle_select | 当前ScrollBoxes为2包、每包3张；仅公开当前包内容 |
| map | map_select | 当前map必须known；目的地是完整合法动作中的坐标 |
| crystal | event_choice+crystal_context/crystal_cells | 固定 11×11、两工具；保留逐格公开信息 |
| terminal | 原生结果 | 核实胜利或死亡后发布 `victory/defeat`，动作域 `terminal`；结算用 `run_summary` |

SceneBase.battle/map是可用性明确的公共资料，不是要求每个场景分配实际敌人或节点。当前来源在战斗内card_select/card_reward/bundle_select重新发布战斗信息。其他场景如本次只发布部分战斗字段，按实际字段状态表达；不得因存在敌人身份就编造缺失round，也不得因缺少round就丢掉已公开敌人。不能复制上一帧补齐。

定义 ID、事件页面、参数生产者和原生槽位都要有对应的公开事实。内部 ID 用于还原已公开的身份，身份仍隐藏时只展示当时的名称、图或可查结果，并按未知处理身份字段。仅用于引擎计算的动态变量不可放入公开参数集合。从公开状态确定的规则含义可供模型派生。

生命条需反映原生公开显示。`hp_display='hidden'` 或 `'infinite_without_numbers'` 时，`hp/max_hp` 只有在另一免费可查面独立显示数字时才能为已知。Waterfall Giant 的内部占位数和无血条宠物内部血量不得代替公开信息。`lethal_cues` 保留原生显示的毒／毁灭提示。状态牌意图保留 `status_card_count`，意图说明走 `Inspection.tooltip`。无公开图标、标签、数值或提示的内部招式不发布；潜在内容未知不能变成已知零。Power 列表只含公开图标或可查条目，计数遵循原生可见 `DisplayAmount` 或其它公开数值来源。`visible_queue` 记录玩家在决策点确实能看到的排队牌面及次序，决策时是否支持可插入队列动作依原生执行审计决定。 原生依据包括 `NHealthBar.RefreshText`、`NIntent.UpdateVisuals` 和 `PowerModel.HoverTips`。

固定 v4 的战斗展示从不同原生入口生成意图的 `damage,hits,total_damage` 和敌人级 `intends_attack`，分别保存。原生明确给出的总伤害优先保持其原值，尤其是不同单位的量不能一律按每击伤害乘次数反推。敌人级攻击提示与当前各条意图的可用性分别记录。

普通及紧凑模式都把原生显示相同的强、普通减益发布为 `Debuff`。`DeathBlow` 保留单独图标类别和单击伤害，`StatusCard` 保留卡数。完整的意图悬停说明与各叠层可查状态仍缺 CLI 来源。[原生意图来源](native-audit/intent-readout/README.md) · [原生读出检查](../../vendor/sts2-cli/tests/Observation.Checks/NativeIntentReadoutChecks.cs)

The Architect 终章的当前阶段和唯一继续项进入 `EventScene`。真实执行最终 Proceed 后，由原生引擎确认胜利。[原生推进](../../vendor/sts2-cli/src/Sts2Headless/AutoSpireArchitect.cs)

只有卡牌商品附CardUse；遗物／药水商品只有当前公开定义与条目参数，不虚构持有后的counter、stack_count或position。服务与出口没有虚假定义。enabled来自本次选择；具体允许哪些操作仍由IR决定。

RewardEntry.kind=card不包含未来候选池；special_card必须带已公开的具体卡；card_removal不提前带待删候选。金币amount为当前值，药水／遗物definition为当前公开身份；其它分支没有不适用的amount/model字段。

开箱会产生金币、遗物揭示及 Hook。若开启前有用药或其他影响结果的合法分支，发布 `treasure.unopened` 及 `open_chest` 的完整合法行。开箱为必经且无替代时，由引擎顺序推进。揭示后的原生取／弃权限分别由 `take_reward`、`skip_reward` 表示。空箱推进、领取后额外奖励或新的待决选择按实际原生顺序处理。 原生依据包括 `NTreasureRoom` 和 `SkipRelicLocally`。

发布器处于揭示态时，`TreasureScene.relics` 保存至少一条已发布遗物、各自的实例键与公开顺序。若没有实际遗物并继续地图，应发布地图后继。每条取弃命令按原生明确发布的 `reward_index` 对应同一步遗物引用。原生仍允许用药或丢药时一并保留。

CardRewardScene的cards与alternatives构成互斥选择。can_skip由Skip替代项存在派生，不再重复保存。REROLL可能继续给出新决策，after_selected原样保留。Bundle只选择包，不把包内每张卡改成可独立选。

## 6. 空间规则

MapLayout.nodes坐标唯一，0≤row<18、0≤col<7，children端点必须存在。MapKind.Unknown表示已知问号节点。current为已知null时表示当前没有可定位节点；visited只表示访问成员。当前地图的act须与玩家所在act一致。合法旅行与拓扑分离，特殊旅行不篡改children。所有跨行、跨列连边均保留，不假设左中右三向。

已知非null的current和每个visited坐标都必须指向解析后layout内实际存在的节点；visited不得重复。它们不能用越界坐标或不存在的位置表示未知。

`get_map` 回执由独占命令通道和调用顺序关联到当前决策，可补充 Boss 展示名。地图拓扑与动作域来自当步决策的地图和合法行。

`CrystalScene.cells` 恰好包含 11×11 个坐标，每个坐标出现一次。`hidden` 格只带坐标和可见性，`revealed` 格区分已知物品、已知空格与物品未知。类别、`big_gold` 和稀有度仅从原生明确公开的提示或实际可见图案确定。一个原生物品可能占多格，单格揭开不构成整个物品的披露。

CLI 以 `crystal_context.cell_visibility_source` 说明可见性依据。`native_mask_border_clipped` 可证实空格。`fully_revealed_items` 只证实完整揭示的物件，其余保留未知。

隐藏格的内容、未来奖励身份和底层随机数由原生引擎持有。`divine` 的 `(x,y)` 是原格坐标 0–10，联合合法性以当前 `ActionSpace` 为准。区域统计、直方图和局部邻域特征从逐格观察派生。

## 7. 动作、合法性与执行

ActionSpace.active.rules是当前公开合法域。TerminalScene只允许terminal域；其它可行动场景使用active，不能以空规则掩盖尚未支持的决策。finite规则列完整有限动作；pending_cards、purchase_cards、option_cards给出已命名的组合参数域，不枚举卡牌子集。

finite只接受该规则中按全部字段精确匹配的动作；不能忽略cards后把BuyWithCards当作普通Buy，也不能用TypeScript的结构可赋值性代替协议校验。参数化规则必须有cards字段，普通buy/choose不得偷偷附带cards；cancel不得有selected或cards。相同完整语义动作不得由多条rule重复发布。

| 角色／rule | 必须满足的约束 |
|---|---|
| use.source | 当前手牌或持有药水，保留对象类型与使用条件 |
| use.target | 当前规则允许且已公开描述的显式目标，或null表示按对象规则使用隐式目标；不固定等于Self，也不被旧target_index语法限定 |
| buy.shop_entry | 当前商品／服务，条目enabled已知为true |
| choose.selected，finite | 恰一个当前事件／休息选项、奖励卡、替代项或Bundle；不选ExitEntry |
| travel.destination | 当前地图存在节点，且该联合坐标在真实旅行规则下合法 |
| divine | 工具与原格x/y联合合法，不能独立相乘 |
| discard.source | 当前持有药水；不增加主动弃手牌能力 |
| open_chest | 当前 `TreasureScene.stage='unopened'`，且开箱此时是一条可选完整动作 |
| take/skip.reward | 当前 `RewardEntry` 或已揭示宝箱遗物；take 要求 enabled，skip 遵循独立权限 |
| leave.scope | 当前可结束的room或rewards上下文；公开其结束后果，不代替逐项skip |
| pending_cards | 仅当前CardSelectScene，读取其唯一SelectionContract |
| purchase_cards | 指向当前RemovalService，读取其唯一card_argument |
| option_cards | 指向当前SMITH/COOK，读取其唯一card_argument；提交selected恰为该一个选项 |

CardArgument的候选必须是当前已描述的永久牌组实例键且唯一。所有卡牌答案均不得重复实例，COOK的[cardA,cardA]非法。0≤minimum≤maximum；当minimum大于候选数时，成功答案域已知为空，不把数量改小。普通删牌成功恰1张，COOK成功恰2张，SMITH成功恰SmithCount张，不允许少选，也不能擅自钳制成min(SmithCount,N)。当前build默认SmithCount=1；候选不足时不发布参数化成功动作，条目enabled为false。参数域可描述禁用条目缺少目标的事实，不必伪造可选牌。

条目 enabled 描述当前存在可完成的意图。参数化rule只有在条目enabled且有完整合法参数时发布。参数化服务／选项不再发布一个无参数启动的同义finite动作。CardArgument没有cancel：只有准备过程的无效果取消时，以不提交buy/choose覆盖。真实待决选择保留SelectionContract.cancelable，因为它可能结束已启动的父流程。当 `card_argument.submission="open_selection"` 时，该父条目只产生一个无牌参数的 finite 动作。它打开实际待决窗口，候选选择和当场可结算的药水各有自己的路由。父页仍保留候选及预览，禁止再给同一条目添加带牌参数的同义策略动作。

明确禁用的删牌、SMITH 或 COOK 条目可仅发布当时展示的事实。若该条目同时发布候选，仍按给定顺序保留。缺候选的启用条目或可用性未知的条目构成发布缺口。已发布有效域的新版命令以 `indices` 传入候选表的位置，执行桥接还须验证原生打开的请求与已发布域一致。

SelectionContract候选唯一，0≤minimum≤maximum≤候选数，allow_repeated=false。maximum是实际有效上限，不携带旧UI的requested_maximum；不因钳制上限而降低minimum。order描述真实游戏允许的顺序能力，不按新协议的UI表现自行增加排列。ordered保序，unordered以候选公开顺序规范化，不以旧native index定义游戏语义。

固定 v4 的 `card_select` 以 `prompt` 给出候选和约束，有限列表可以为空。检查候选引用和索引双向唯一及本帧可路由后，用 `min(max_select,候选数)` 作为实际最大值。其空列表提交与 `skip_select` 返回相同空选择结果。下限为零时保留空提交，下限为正且原生允许空取消时保留取消。由其它已验证来源证实两者有各自后果时可分别发布。已发按钮若只打开后续选择且当前无法确认候选、效果或取消，保留为来源缺口，不能从牌组或展示字段推断组合域。 [固定合法域路由](cli-publication-v4.md#可执行分支和选择约束)

`minimum=0` 时允许 `submit([])`。`cancelable` 独立表达取消是否具有可单独提交的合法结果，此时使用 `control:'cancel'`。原生取消与空提交效果相同时只保留 `submit([])`，有独立效果时两者可共存。游戏的 Skip 替代项使用 `submit([alternative])`。引擎发布仍可补全为合法结果的前缀后继，实际提交后才产生完整游戏步骤。 [合法前缀与提交](action-encoding.md)

`CardChangePreview` 引用当前实例，预览只包含该实例的合法公开变化，未公开字段按状态保留。Hook、随机奖励和后续选择在实际发生时记录。`SMITH` 从当前卡实例生成预览。`COOK` 和删牌的其他公开效果由选项或服务的参数表示。

`ActionSubmission` 提交完整动作，并携带 `before` 和同局唯一的 `request_id`。执行器按 `(run_id, request_id)` 先核对已有提交，重复请求等候或读取原回执，异载荷返回 `request_id_conflict`。协议重试与当前 revision 的推进独立，同一请求身份的冲突不会覆盖首次结果。新请求才校验 revision、对象及合法域，串行进入引擎。回执与后继在执行端一起提交。超时且无法确认原结果时使用 `result_unconfirmed`，不能用新 ID 重新执行该动作。

| 回执 | 引擎和采集器的责任 |
|---|---|
| `advanced` | 提供同局、下一 revision 的真实可行动快照、本步进度和集合连续性证明。父流程等待玩家时，快照即为当前待决选择。 |
| `terminal` | 同样提交本步事实和下一 revision。`outcome_source` 报告本局原生胜败的来源，必须与终局 `result` 一致。 |
| `abandoned` | 已执行本局原生主动弃局，有最后公开观察时保留作诊断。 |
| `rejected` | 新提交未执行。典型原因是 revision 已过期、动作非法或请求 ID 已被另一载荷占用。 |
| `interrupted` | 无法建立同次执行的完整可信后继。保存结构化原因及可确认的部分公开事实，用于诊断。 |

`unsupported_decision` 表示无法完整发布已抵达的实质选择或为其建立执行路由。此时不得发布一个缩水合法域，也不得把该分支变成自动操作。对已发布合法动作实际执行失败，用 `engine_failure`。如 v4 的 Trial `DoubleDown` 会抛异常，只有原生确认主动弃局时才返回 `abandoned`。可在首帧构造就失败的局另作采集尝试诊断，已有初次决策的局用 `IncompleteLiveRun` 收尾。 [公开接口覆盖与缺口](../../reports/rebuild-evidence.md#公开接口覆盖与缺口)

策略为当前决策选动作时产生的历史更新可以暂存。`advanced` 或 `terminal` 后提交该动作的历史，拒绝时不能把待选动作写进真实历史。每个请求至多提交一次动作和一个后继。强制结算、动画和免费查看不增加策略步，有效游戏变化随所属动作记账。引擎在首次出现有不同游戏后果的可选分支时发布新决策，选择域包含真实的取消、跳过或继续。 [完整决策边界](action-normalization.md#2-什么构成一次完整决策)

`disclosures` 按发生顺序记录同次执行中新公开的行为反馈和已结算卡牌结果。反馈与产生它的动作一起写入回执和因果历史。初始决策直接提供当步观察与合法域。

CLI 的 `advance_result` v2 从客户端持有的 `start_revision` 逐步展开，每步记录实际命令、后继和完成状态。普通 `action` 在当次响应顶层携带新披露。唯一地图旅行触发耳环台词时，只有该次已完成的自动步骤携带披露。自动步骤进入历史和轨迹，携带 `automatic: true`，行为概率为空。批次后续失败时，`interrupted` 回执保留已确认步骤和故障原因，轨迹在最后确认的后继处中断。

| 原生执行中出现的信息 | 模型何时可以读取 |
|---|---|
| 战斗单牌预览 | 绑定实际出牌的 `card_result.after` 保存公开牌面。 |
| 战斗中交错的单牌及入堆预览 | 出牌后，按原生调用和批内顺序记录当时显示的牌。Overclock 先见 Soot 再见 Burn。Dirge 一次展示三张 Soul 时，历史保留三个结果。绑定原出牌的手牌与目标参数、前后修订。 |
| Darv 的 Astrolabe 变形 | 结算后每个 `card_result` 保存原永久牌组实例的 `original_ref`、当时展示的原牌和替换牌面。超过三张合格牌时，由后续手动选牌决定变形顺序。一至三张时，原版在选择遗物的动作中按牌组顺序直接结算。 |
| Darv 的潘多拉魔盒 | 选择礼物后，非空结果页作为一个 `card_result_batch` 归入该步回执。`cards` 依原生窗口收到的次序保留实际入组牌、重复项、实例附魔及可查的对照牌面。原版未展示原牌与新牌之间的配对。关闭结果页不增加策略步。[原生取得和展示](native-audit/card-previews/pandora/README.md) |
| Slippery Bridge 的 Overcome 完成页 | 提交 Overcome 后，`notice` 保存事件、完成页键、配置语言及可见文本。 |
| 商店拒绝购买仍上架的药水 | `merchant_purchase_failure` 保存本次购买的商品引用以及禁止获取或空间不足的反馈。玩家仍可继续购物。 |
| Whispering Earring 首回合台词 | 普通 Monster 地图目的地的实际旅行在持有者存活的首回合出牌处完成时，`dialogue` 保存本次发出的 approval 或 warning、遗物来源、说话角色及本地化正文。零次自动出牌或玩家已死的实帧没有台词。 |

这些披露进入所属动作的回执，随后查询只返回后继决策。已覆盖的回执标为 `partial`，缺少披露字段的回执标为 `not_provided`。Stone Cracker 的入场预览在地图过场中触发，此时玩家能否读到被选牌面尚待证明。训练历史不从这次内部选牌或最终牌堆补写结果。多张战斗牌面（`tests/schema/card-preview-disclosures.mjs`） · [地图入场条件](native-audit/card-previews/direct/README.md) · 变形配对（`tests/schema/astrolabe.mjs`）

发布 `game_over.outcome_source` 的版本须验证两者一致。原生胜利来源对应 `victory=true`，原生失败与本局死亡完成来源对应 `victory=false`。未知来源、与 bool 冲突或无法关联到本次执行的终局观测留下中断与诊断。

## 8. 在线轨迹与监督资格

每条 `LiveRun` 从同局 revision 0 的真实初始可行动观察开始。开局的自动准备先完成。每条 `LiveTransition` 的 `receipt.before` 精确指向此前已提交的决策，`receipt.next.decision.revision` 加一。局 ID 等于 `LiveRun.id`，catalog 与 publication 身份固定。一次写入包含完整动作、带进度的回执和行为概率（如有）。打包、分块和批次边界不改写执行链。遇到无法确认的执行分歧，结束当前局的采集。

`behavior` 绑定实际行为策略版本和有限、非正的完整动作 log probability。该概率覆盖全部实际选择和采样规则。人工动作或未记录真实行为分布的动作可用 null，只在需要行为概率的目标中屏蔽。动作前策略只能读取此前已提交的历史。

同局实际触发 Rolling Boulder 多目标批量结算时，采集证据记录 `rolling_boulder_multi_target_batch_v1`，整局从合格训练计数中移出，包括此前的决策。模型观察、动作和公共历史继续只含玩家可知的数据。裸存档恢复不了此前的取证。历史记录没有这个标记时，其资格仍由采集时的来源和其他证据决定。[原生差异](native-audit/test-mode/combat-models.md) · 在线采集（`tests/schema/tools/measure-online.mjs`）

| 结尾 | 数据与训练含义 |
|---|---|
| `terminal` | 原生胜利或死亡。轨迹必须有至少一步，最后一步为唯一的 terminal 回执，作为 `CompleteLiveRun` 整局发布。最后一步的 bootstrap 为零。 |
| `cut` | 采集从可行动决策退出，例如预算到期或采集器结束会话。保留诊断，整局不进入训练。 |
| `abandoned` | 最后一个已提交游戏动作导致原生主动弃局。保留提交与回执，整局不进入训练。 |
| `interrupted` | 采集或最后执行受阻。出现未完成提交时在 `pending` 保存请求与已知回执，否则 `pending=null`。整局退出训练。 |

终局判断优先取 `RunManager.OnEnded` 的首个可信原生胜利结果。`run_ended_defeat` 或 `player_death_completed` 需要绑定当前局的原生通知，排除弃局、清理流程与胜利后的叙事死亡。只有受信执行端提交的回执可作入库证据，单靠结构校验无法证明执行来源。无法证明终局时保留中断。成功动作可逐步暂存，发布索引只在真实终局和连续性校验通过后一次性加入整局。正常分块写入、批处理预算达到和进程内暂停不结算终局；在可行时继续当前采样直至游戏结束。 [原生结果采集](../../vendor/sts2-cli/src/Sts2Headless/AutoSpireRunOutcome.cs) · [原生死亡完成证据](../../vendor/sts2-cli/src/Sts2Headless/AutoSpireRunReuse.cs)

回执中的 `progress` 按幕保存本步实际新增楼层与击败 Boss 的计数。执行端从该动作及其自动结算的原生实际进度收集，每个里程碑计一次。A10 额外 Boss 单独记，退出战斗区或敌人消失不足以给 Boss 计分。已知没有进度时计数全为零，无法确定进度时用 unknown。`remaining-progress-v1` 将三幕楼层计 1/2/3 分、Boss 计 10/20/30 分，总分除以 191。总分只累计上述里程碑。

固定单人构建从普通动作响应或某个已执行的自动步骤取 `execution_progress`。协议整数 `0` 明确表示已证零，非零按 `floors_by_act` 和 `bosses_by_act` 各三个计数传输，来源缺席为 `unknown`。真实地图旅行须新添与所选坐标一致的同幕历史条目。Boss 则须来自自然进入的对应 Boss 房间并收到本次原生胜利回调。一动作内两个类别分别最多记一次。A10 第三幕可分别记录两个 Boss，临时死亡、重生和调试进入的同名遭遇均不给击败分。它们属于训练回执，首帧与 `get_state` 保持纯决策。[原生进度捕获](../../vendor/sts2-cli/src/Sts2Headless/AutoSpireProgress.cs) · 回执及分幕计数验收（`tests/schema/native-progress.mjs`）

191 是此版设计固定的计分尺度。按固定构建的标准单人路线推算，起点 Neow 在首个决策前已经进入，后两幕起点都由实际旅行进入。A0–9 胜局的逐幕新增楼层为 `[16,16,15]`，Boss 为 `[1,1,1]`，得 `153/191`。A10 的第二 Boss 另占一个节点，逐幕楼层为 `[16,16,16]`、Boss 为 `[1,1,2]`，得 `186/191`。第二幕使用 Golden Compass 特殊地图时多两个可计数楼层，分别得 `157/191` 和 `190/191`。这些值来自地图生成、旅行和终局规则的推导。其他地图与开局规则须另行核算。[固定原版的地图生成、古神与 Boss 条件](native-audit/run-generation/README.md) · [单人开局配置](../../vendor/sts2-cli/src/Sts2Headless/RunSimulator.cs)

本版在线训练入口只读 `CompleteLiveRun`。变化监督来自策略步两端真实公开观察的部分内容差分。执行证据用于对齐记录、确认归因和限定覆盖。训练奖励未知时，已有覆盖证据的变化仍可监督。TD 另外要求该步奖励已知，进度 MC 要求从该决策到终局的进度已知。标签从已提交事实按需派生。显式缓存需绑定两端决策、规范化规则和目标版本。 [变化监督草案](model-change-draft.md)

`scoreCliLiveRun(run)` 从受信任原生开局连续记录到原生胜败的完整局计算 `remaining-progress-v1`。任一步进度未知时返回 `null`，全部已知且没有里程碑时返回 0。显式选择 `victory-binary-v1` 可独立取得胜败。决策间缺乏逐实例对应只影响需要此对应的标签，历史披露可按实际发布保留 `partial`。已证执行差异、策略曾能读取隐藏战斗引用，或暖开局继承未经隔离的档案，仍会使受影响的局失去资格。冻结策略、行为概率和采样组按使用它们的目标另行验证。完整局读取（`src/schema/cli-live-run.mjs`） · [两局实测](../../issues/schema-015.md#原生胜败监督的合格局)

### GRPO 采样组

Python GRPO 依[槽级资格契约](../online-training-performance-20261126.md#b4-槽级资格一次重试与封组)运行。同一计划槽至多重试一次，所有计划槽终结后封组，优势按有效成员计算。已归档结果以其采集时使用的契约解释。

对终局监督 GRPO，完整局是组内一个样本。采集清单先保存 `start_id` 对应的有效开局配置（build、角色、进阶、解锁等规则条件、locale 和环境 seed）。每组另在采样前提交不可变的 `GrpoGroupPlan`，指定不同且未启动的至少两个 `run_ids`、冻结的策略和评分。`plan_id` 是该计划的内容身份。每个槽独立启动新局，绑定 `group_slot`，使用独立的策略随机流。各局开局的 Trace 独立初始化。同一环境 seed 控制开局条件，之后不同动作仍可能改变原生随机调用顺序。计划、槽与 seed 都属于 CPU 元数据。 [DeepSeekMath，第 4.1 节](https://arxiv.org/html/2402.03300v3#S4.SS1)

省略 `start_run.act_pool` 等同于显式传入 `standard_unlocked`，两者都从全解锁幕池按种子选幕，并将 `standard_unlocked` 写入开局回执和采集身份。`native_profile` 使用进程初始档案的独立副本，按原生规则限定参与角色、进阶、选幕和房间生成。其成功启动回执的 `run_start` 给出标准化种子、实际角色 ID 与进阶，采集端据此绑定开局身份。[CLI 来源清单](cli-publication-v4.md#求差和证据等级)

`GrpoGroup` 引用原始计划。发布时逐槽核对局 ID、`group_slot`、`start_id`、`publication_id` 和实际策略与计划一致。拒绝相同开局和策略下事后重组或替换的局。每个有选择分支的动作都须有完整动作 log probability，每成员都须有同一评分定义下的已知整局分数。`policy_id` 绑定权重、模型输入、策略历史、动作编码版本和采样规则。若同一行为策略重算的概率比偏离 1，应先核对条件分布与记录。

早期全组资格路径在缺少合格成员时整组退出，保留失败诊断。Python 当前逐槽重试一次，保留所有最终有效成员和独立合格的变化监督。组摘要记录计划数、有效数、缺失数、终局和重试原因的聚合值。较长的局或某类局更常中断时，按有效成员计算优势可能有选择偏差。按预分配成员采样，保留全胜、全败及同分结果。

`remaining-progress-v1` 是首版默认整局评分，要求整局各步进度已知，未知时整局分数不可用。`victory-binary-v1` 可显式选择，以原生胜利计 1、死亡计 0。胜败是共同的入库条件，评分定义可独立选择。组优势按整局评分减组均值再除组标准差，标准差按组内 `G` 个分数计算，同分组取零。优势供该局各有选择分支的完整动作使用。是否采用 GRPO、后续损失和 KL 计算由训练配置确定。

## 9. 错误条件和验收

训练验收沿具体消费者进行。策略读到当步公开信息，采到的完整动作能在同一决策路由，实际后继可作为下一步起点。字段规则和原版来源可以复用已有证据。[训练契约](schema.md#9-接口验收)

消费 CLI 时检查所用字段的公开性、对象角色和绑定。提交时检查当前 revision、请求幂等与合法动作；读回时检查实际使用的数据块、执行链和结束状态。单个监督目标缺少所需标签时，只禁用依赖该标签的计算。

涉及合法域或前缀概率的改动，用可区分正确和错误输出的决策验证。涉及样本资格的改动，用相应的可信终局、中断或标签缺失验证。[动作编码](action-encoding.md) · [变化监督草案](model-change-draft.md)

以下用例可从接口实验取材，作为采集与编解码的共同验收输入。

| 输入 | 应核对的结果 |
|---|---|
| 当前药水槽为空，实际抽牌顺序隐藏 | 药水列表为 `known([])`，抽牌顺序为 `unknown`。 |
| Discovery 出牌，随后选择已出现的一项 | 出牌回执发布新的 `card_select` 和完整候选域。旧 revision 被拒，重发同一请求仍读原回执，候选出现前不能寻址。 |
| Trial 的实质选项无执行路由 | 停在发布前并以 `unsupported_decision` 收尾；已提交而执行抛错时返回 `engine_failure`。两者均没有可用于训练的终局。 |
| 切换到下一幕，幕内楼层归零 | 公开层数的差可以为负。地图 `act` 与玩家一致，实际累计进度单独读取。 |

## 10. 来源索引

以下来源用于核查固定 build 的原生事实与现有桥接行为。

| 来源 | 本规格采用的事实 |
|---|---|
| [会话入口](../../vendor/sts2-cli/src/Sts2Headless/Program.cs) | 权威快照与传输入口 |
| [原生观察](../../vendor/sts2-cli/src/Sts2Headless/AutoSpireObservation.cs) | 玩家、复用记录、参数、预览、嵌套选择 |
| [场景检测](../../vendor/sts2-cli/src/Sts2Headless/Simulation/RunSimulator.Decisions.cs) | 原phase与当前交互优先级 |
| [非战斗条目](../../vendor/sts2-cli/src/Sts2Headless/AutoSpireNoncombat.cs)、[奖励](../../vendor/sts2-cli/src/Sts2Headless/AutoSpireRewards.cs) | 商品、服务、事件、休息、六类奖励 |
| [原生操作](../../vendor/sts2-cli/src/Sts2Headless/AutoSpireOperations.cs) | 实例索引、操作参数和选择提交 |
| [地图投影](../../vendor/sts2-cli/src/Sts2Headless/ObservationMapProjection.cs)、[水晶球](../../vendor/sts2-cli/src/Sts2Headless/AutoSpireCrystalSphere.cs) | 地图节点／访问成员，公开格子与工具坐标 |
| [类别目录](../../data/catalog-24724944.json)、[静态目录生产](../../vendor/sts2-cli/src/Sts2Headless/AutoSpireStaticCatalog.cs)、[参数来源清单](../../data/static/native-parameter-sources.json)、[静态定义清单](../../data/static/definition-inventory.json) | 枚举、静态字段、producer/type/binding证明 |
| [已复核机制标签](../../data/static/reviewed-mechanism-tags-24724944.json) | build 绑定的正向机制标签、证据引用及抽样裁决 |
| [容量核查](../../reports/rebuild-evidence.md#场景容量与输入布局) | 版本绑定界及未设小上限的增长集合 |
| [公开接口覆盖与缺口](../../reports/rebuild-evidence.md#公开接口覆盖与缺口) | 决策边界、原生终局及已知执行缺口 |

`PostAlternateCardRewardAction`、`PaelsWing.TryModifyCardRewardAlternatives`、`CardRarity` 和 `PotionRarity` 分别提供替代奖励枚举、SACRIFICE 选项以及卡牌和药水稀有度。
