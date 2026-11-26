# sts2-cli v4 观察字段历史对照

图鉴、地图展示历史、终局徽章、晶球原始图层和开场对白的条目记录的是历史协议，当前生产界面见[引擎文档](../../docs/engine.md)。

这里记录 v4 普通、紧凑 CLI 发布及可选查阅的字段来源和存取行为。现行训练使用 v5。首版训练范围以 017 工单为准。 [现行协议](../../docs/engine.md#在线策略与采集) · [首版范围](../../issues/schema-017.md) · [历史发布清单](cli-publication-v4.md)

## 历史字段检查

旧版 Roslyn 扫描按 C# 生产点记录嵌套对象键集合，分别核对同名写入，覆盖字典行、后赋值、镜像字段表、策略空字段表、匿名对象和可见的动态键写入。扫描包括内部写入、诊断、工具参数和运维回复。动态键的实际域与发布去向仍由对应生产者的控制流确定。源码扫描没有纳入词表或游戏参考包。

最后一轮字段检查覆盖 548 个源码位置和 1,289 条候选字段写入，双向求差为零。固定 fork `ee61633d` 与当时的审阅工作树分别通过 135 组发布规则检查。新增规则覆盖奖励按钮及图标、偷牌怪扣留的牌面、持有药水的附加提示、顶栏 Boss、假人即时升级和完成页，以及领取前的药水查阅。普通商店另核对实际在售瓶、同帧价格与删牌服务消耗。假商人的遗物查阅与附魔确认前牌面以该轮源码差集登记。累计楼层与 Boss 图标共用已证窗口。Darv 的 Pandora’s Box 结果页另核对实际遗物调用、原序牌面、当前页脚、回执前后修订和图鉴发现的可证明范围。恢复帧、密封卡奖、不同语言和同一动作的多次披露各有独立反例。 [历史发布条件](cli-publication-v4.md#求差和证据等级)

隔离副本刻意改坏十处，涉及事件按钮锁定、Stone 的能量图标、Power 远端持有者与徽标参数、完成页的房间与选项引用、修订是否变化，以及 Self Help Book 的选牌来源、分支附魔与附魔数量。八个对应检查组均报告差异。Roslyn 对改名的选项引用同时报告新增和消失。此前删除 `lethal_warning` 或商店稀有度、改变星费可见性或 Boss 获胜条件的负例仍保留历史结果。攻击意图另有五个独立负例，分别改动每击伤害的原生来源、命中次数来源、精确类型检查、乘法溢出语义或重复调用同一伤害修正。五个负例均被该检查组识别。

此前在隔离源码中分别更改附魔确认的请求上限、显示数量的门、Pael’s Tooth 的委托归属、Armaments 的标题键和 COOK 提交顺序。五个变体均在相应发布规则组产生差异。最后一轮分别移除附魔候选的玩家归属检查、允许已开始战斗的假商人进入查阅。两项仍用同一字段集合写出，分别由附魔和商店规则组检出。

在隔离副本改名完整图鉴回执的 `sections`、条件回执的 `known_version` 和启动档案来源的 `sha256` 后，逐字段检查报告三条新增和三条消失，候选写入总数未变。

Pandora’s Box 的隔离反例分别倒转结果次序、改名页脚、改变同节点后继条件、把所有结果标为已见、用普通模式制作升级比较、扩大 Bing Bong 预览容量及把未知卡牌发现的图鉴标成完整。七个变体均被发布审计检出，Roslyn 对页脚改名另报一条新增和一条消失。 [挂点回归](native-audit/runtime-patches/README.md#重算与双向验收)

全字段扫描和发布分支比对已随旧验收退役。协议回归仍核对两种格式的决策、合法动作和回执。 [验收调整](../../issues/schema-018.md) · [协议回归](../../tests/schema/cli-publication.mjs) · [动作回归](../../tests/schema/cli-actions.mjs)

## 普通与紧凑模式

普通模式从 `autospire.state` 读取权威值并校验顶层副本。紧凑模式删去同名顶层副本（`type` 保留），递归清理空展示占位，生产者还跳过部分展示计算。其他顶层字段如 `from_event`、商店兼容面板和包面板仍可发布。本表的存取位置采用 [schema 类型](schema.d.ts) 的语义路径。落盘层将适用的牌组、可见文字、地图布局和栅格替换为可解析的共享块，局与动作仍保存当步的实例引用。 [读取](../../src/schema/cli-publication.mjs) · [观察](../../src/schema/cli-observation.mjs) · [存取](../../src/schema/shared-assets.mjs)

| 表中分类 | 生产条件、取值与绑定 | 两模式消费与存取 |
| --- | --- | --- |
| DECK_ENCHANTMENT | `autospire.prompt.enchantment_selection` 绑定当前非战斗附魔请求，含附魔定义、公开标题、说明、选择指令与确认方式。仅当原生上限为一、为本机单人玩家、确处非战斗且效果在已审范围内，才可为该玩家永久牌组中未附魔且未带 Affliction 的候选生成预览。固定版有 15 个单选来源，Adroit 与 Instinct 只进入多选分支。每行 `ref` 绑定原牌，`card` 是附魔后的原生牌面，`before` 可分别附同一候选附魔前实际可格式化的 `name` 和 `description`。两线格式发布同一结构。 | `scene.selection.enchantment` 保存已格式化的文字、原候选引用、附魔前公开文本与结果。同帧永久牌引用和结果定义必须一致。多选仅显示所选原牌。旧帧缺失的附魔前文本和稀疏列表中未提供的预览分别保持缺席。Clone 的实际执行数量仍由原生动作处理。[原版显示与稀疏范围](native-audit/selectors/deck-enchant/README.md) |
| SELECTION_ORDER | 仅 Pael’s Tooth 的本地永久牌组删除请求可发布 `submission_order_normalization=definition_ordinal_v1`。COOK 父页与独立待选页均保留实际两个实例的顺序。 | 编码器按当前公共牌组的卡定义归并跨定义顺序，同定义的不同实例保留各自的顺序。候选展示次序独立于动作约束。[归一化规则](action-normalization.md) |
| HEALTH_BAR_CUES | 本地常规战斗的稳定出牌决策，或已就绪且可 Peek 的原生选牌决策发布一次 `health_bar_cues_source=native_health_bar_v1`。玩家、敌人和宠物分别绑定各自可见且有限的数值血条，以 `lethal_cues` 记录实际警示。 | 已证无警示为已知空列表，致命中毒和毁灭两者最多取一项。中毒颜色优先；无数字、隐藏或缺少可靠预测的实体不补警示。模型仅见警示类别。[原版显示条件及七处调用](native-audit/inspection/health-bar/README.md) |
| VISIBLE_COMBAT_QUEUE | 稳定本地常规出牌决策中，原生动作队列和执行器均成功排空时发布 `autospire.visible_queue=[]`。 | `player.combat.visible_queue` 读回已知空列表。旧帧和未证明队列可见的窗口保留缺席。[等待牌与执行中牌的区别](native-audit/rule-ledger/queue-timing/README.md) |
| SLY_DISCARD_GOLD | `sly_gold_candidates` 在本地手牌丢弃窗口列出原版金框的候选实例。来源为此次丢弃选择的实际委托，使用同帧出牌许可及资源失败位，并按原生阶段扣除红框优先的牌。 | 显示金框的实例按当步候选次序保存，已证无金框时保存空列表。其余窗口可缺席。该提示独立于合法弃牌域、能否手动出牌和未来自动结算。[原版反例](native-audit/selectors/hand-discard-upgrade/highlights.md) |
| SELECTION_INSTRUCTION | 已打开的本地战斗牌堆窗口发 `combat_pile_instruction`，手牌窗口发 `hand_instruction`。原生请求格式化一次，Armaments 的专用标题位于实际打开升级页的分支。 | 两种模式与共享块冷读均保留 `scene.selection.instruction` 的文字、高亮与数量。Decisions, Decisions 自动打出 Purity 后，公开触发相同，内层用 Purity 自己的说明。翻译键不会作为模型可知身份。[原版手牌](native-audit/selectors/combat-hand/README.md) · [读回反例](../../tests/schema/selection-instruction.mjs) |
| INTENT_HOVER | `autospire.enemies[i].intents[j].hover_tip` 在稳定单人战斗可查时给出当步文案，Hidden 明示无提示。两种模式的兼容显示行只承载数值及顺序。 | 以敌人实例引用和意图下标绑定一次查阅。已读、明确为空、未发布可分别辨认。归档与公开历史保留实际本地化内容。 |
| RUN_START | `native_profile` 新局首次成功回复的顶层 `run_start` 给出真实角色、种子、进阶和开局模式。 | 采集端读取实际配置来计算 `start_id`。首帧之后用原生修订追踪，模型输入使用当步公开事实。 |
| OPENING_DIALOGUE | 首个 Neow 礼物决策有已展示的对白时，`opening_dialogue` 绑定这次启动修订、语言及各行说话者。只有中间行带继续标签。 | `session.initial_disclosures` 保存实际顺序。采集端将其写入初始记录并交给 `createCliHistory`，第 0 步即可取用。后续轮询及回执不重复附加。 |
| ENVELOPE、POLICY | 每个可用 decision 由 `AddAutoSpireObservation` 扩展，`revision` 为决策身份，`schema` 与 `action_ir_schema` 是格式身份。镜像字段名单和可空展示名单由源提取。 | 格式和镜像在 `readCliDecision` 校验，修订关联当前 action 与回执，省略的副本可从权威对象等价重建。紧凑删掉的唯一显示值保留缺席。 |
| CONTEXT、PLAYER | 同局实际角色、整数进阶、当前一基幕序、幕定义、幕内楼层、房间类型、金币、HP、上限、Block、药水容量。Boss ID 为本幕第一 Boss 的 Entry。 | `player`、`scene.room_type/boss`。角色、幕和 Boss 名进入查阅，紧凑可省略名。顶层 `act/floor/act_name` 来自同一值源，兼容副本。旧帧缺少 `act_id` 时只保存当时实发文字，不能从种子或地图猜。 |
| CARD | 永久牌组、活战斗 `hand/draw/discard/exhaust/play` 及实际候选 `offer`。每条含实例键、定义、区、升级整数、类型、稀有度、目标、能量与星费种类和数值、关键词、保留／虚无／Sly 标记、附魔和灾厄。手牌额外发索引、可打、公开高亮、条件预览。费用区分 fixed、X、unplayable 与不适用，旧 X 付款未经产物能力验证时未知。Replay 发布在稳定战斗的本地手牌及当步可免费查阅的三类牌堆牌面。原生正数为可见次数，无正数时发 null。 | `player.deck/combat` 和各候选 `CardUse`。Replay 记入实例 `sts2.card_replay:GetEnchantedReplayCount`，明示 null 为不适用，键缺席不补零。稳定牌面不用于推断此前步骤的预览。按公开牌面归组，可见牌堆展示顺序另存，实例和手牌位置各自保留。抽牌堆无公开抽取序列。 |
| CARD_REF_SCOPE | 有可用玩家战斗状态的活跃战斗，包括该战斗的待选牌决策，发布 `autospire.card_ref_scope=combat_decision_v1`。永久牌组引用继续指向牌组实例。其他战斗牌引用由当步的实例表分配，同步用于同决策牌面、关联参数和动作。下一次发布用新表。 | 标记用于判断当步引用是否具备已证范围，保存在发布证据中。旧帧若用到这些引用但缺标记，记录 `combat_card_ref_scope_not_provided`，仍保留当步路由和诊断快照，默认可信动作历史在首个未证环节前截止。 |
| STATS | 同一生产者命名空间、CLR 类型、原生字段名、主体、可空目标、预览模式与作用域。六类常见实例来源是牌、附魔、遗物、药水、Power、事件／休息／商店选项。数值为 CLR Decimal 字符串，Bool 为 0/1 并带类型标记，StringVar 的文字单独标记为审计文本。缺失值、计算基础操作数、确实无参数是独立条件。 | 作用域进同类型的 `ParameterSet`，`source_ref` 由父对象验证，目标由对应预览保存。`binding` 是同一生产者、类型、字段名的连接。canonical 可由经游戏程序集身份校验的静态定义表共享。未被该表覆盖的实际行保留在 `CardFacts.canonical_parameters`。计算基础操作数解释留诊断，audit_text 不证明文字实际出现在界面。 |
| CARD_EFFECTS、CARD_EFFECTS_DISPLAY | 槽为空时 null，已有元素给 `kind`、显示数、状态、附魔描述键和模板参数可用性。普通 hand/deck 另发附魔和灾厄标题，紧凑省略。 | `CardFacts.enchantment/affliction` 保存独立作用、数值及同牌普通标题。旧兼容量／状态使用同一对象和显示条件，可从结构行恢复。紧凑缺标题时保留缺席。 |
| CARD_DISPLAY | hand、永久牌组、商店、卡奖、选牌、包内牌的旧显示。普通模式 locale 名称及文字可见，旧描述可含未解析模板。旧的 `stats/vars` 是裁整、转小写、或在商店重新取 canonical 的数值表。兼容 `cost=0` 也可由 unplayable 默认补成。手牌固定星费和可打状态与当步权威观察共用原生投影。 | 只有经同一牌实例或候选索引对齐的文字可进入牌面。数值用结构行的精确字段，模板原文和旧 stats 留诊断。老 `upgraded` 对应 `upgrade>0`，忽略同义布尔副本。空关键词在兼容面板可为 null，结构行的已知空仍保留。 |
| UPGRADE | `GetUpgradedInfo` 对可升级的离线牌副本按 Deck/Combat 分支应用升级。发布升级后费用种类、星费、完整关键词、增删关键词、参数和描述。两模式保留数值 `stats`。在 `stats_encoding=decimal_number_with_overrides_v1` 下，安全整数及绝对值不超过 10 亿的 1/16 倍数可以直接由 JSON 数字无损恢复，其余 Decimal 另发按相同参数名索引的 `exact_stats` 字符串。 | `CardInspection[upgrade]` 或 `SMITH` 候选预览。逐个校验完整关键词与同帧增删，以及精确覆写与兼容数值一致。兼容保留已知的旧整数输出，可能丢过精度的历史 JSON 数字按未知处理。只有已验证的实例预览作为精确来源。紧凑的描述缺席，不从旧文字补齐。 |
| CREATURE、COMBAT、ATTACK_SUMMARY | 活跃战斗发布存活敌人、敌索引、可选站位、宠物及其生死。血条可见性独立限定 HP／max HP。意图保持原序。`Attack` 和独立显示的 `DeathBlow` 都有单击、次数和条件总额，状态意图有卡数。多击按同一当前意图的 `Repeats` 和 `GetSingleDamage(playerCreatures, e)` 各读取一次。仅实际类型正好是原版 `MultiAttackIntent` 时，按原版 Int32 的 `unchecked(damage * hits)` 复用结果。其他类型和单击按原生 `GetTotalDamage` 读取。原生共用显示的两类减益归为 `Debuff`。目标摘要通过 `target_index/target_ref` 对应同帧活敌，目标名为展示。公共资源为回合、能量、球槽及已显示的星数。 | `scene.battle`、`player.combat`、手牌预览。旧 `DebuffStrong` 也读成 `Debuff`。可见战斗叠层复制同一步前景战斗字段，购买菜单和战后不复用旧战斗状态。旧未证明可见的血量留缺席。牌堆计数和星数可见条件见下节。 |
| PILE_INSPECTION | 活跃战斗按单一 `autospire.combat_pile_inspection=available/blocked/unknown` 门控抽牌、弃牌和消耗面板。仅 available 完整发布三个牌区的行。非活跃场景省略字段。 | `PlayerCombat.pile_inspection/pile_counts`、牌组与公开候选独立存取。两模式的旧稳定战斗已有可查依据，缺字段的旧叠层按缺席处理。 |
| OSTY | 活跃战斗当前 Osty 如存在则含引用、HP、格挡、可见性、生死与普通名，Necrobinder 无宠物时旧面板可为 `alive:false`。 | 数值和生死由 `autospire.pets` 结构行及已知空集合恢复。普通名以同一引用和原生定义匹配后进入查阅，缺席时不补。 |
| POWERS、POWERS_DISPLAY | 玩家、活敌和活宠物身上的可见 Power 按实例发布。Counter 的 `amount` 来自徽标 `DisplayAmount`。在 `native_power_tooltip_v2` 下，`stats` 对照固定原版 43 项动态字段，只发布当前原生正文、额外提示或徽标可以精确读回的值；12 类还可发布独立的实例 `Amount`。 | 徽标、`sts2.dynamic_vars / instance_base` 与 `sts2.power_tooltip / instance / System.Int32 / Amount` 分开保存。通过当前 Power 引用校验参数主体，v2 的已知空可读回。旧 v1 和更早资料按已证的原版分支筛选模型输入，保留原始诊断材料。 |
| POTION_HOVER | 本机单人稳定出牌时或已确认可用药水栏的正常地图上，按实际持有槽取得附加悬停提示。药水册按自己的解锁和已见条件复用提示转换。 | 模型把按原顺序去重的额外说明、卡面和完整性绑定到对应的持有槽，使用后只移除已消耗槽的提示。[固定原版与消费](native-audit/inspection/potion-hover/README.md) |
| POTION_REWARD_HOVER | 当前本机奖励页的已填充药水行发布该实际瓶的标题、说明及去重的有序附加提示，缺译时保留能读取的字段。 | `potion_reward_hover` 绑定奖励引用。满槽时也能查阅，模型使用和领取动作仍按独立的合法域生成。旧帧保留缺席。[领取前的查阅](native-audit/rule-ledger/rewards/README.md) |
| INVENTORY、INVENTORY_DISPLAY | 遗物、药水、战斗球保持各自的原生顺序。活动局遗物的 `status` 及满足 `ShowCounter` 的 `DisplayAmount` 对应原生外观和徽标。持有遗物 `wax/melted` 读取实例状态。`autospire.inventory_values_source=native_inventory_tooltip_v1` 认证同实例现行主提示能精确读回的 `stats`。兼容 `vars` 也使用该门槛，再限于 Int32。药水索引用于派发，槽位用于显示。球位置是队列顺序。 | `player.relics/potions/combat.orbs`，显示文字按同一位置或对象绑定查阅。当前来源允许保留经检验的实例参数及已知空；旧归档按已证模板、类型和值筛选库存值并过滤内部叠数。蜡制和融化状态的缺字段保留缺席。 |
| INVENTORY_INSPECTION | `autospire.relics[].inspection_title={key,text}` 来自已持有 Sea Glass 实例的实际角色标题，或原生确认为蜡制的遗物实例。未领遗物奖励仅经实际 `RelicReward.Relic.IsWax` 在 `autospire.rewards[]` 发布同形标题。Sea Glass 核对其角色与五个固定原生标题键，蜡遗物核对原生包装键 `TOY_BOX.waxRelicPrefix`。文字按实际实例、本地化语言和标题变体缓存。 | 两模式在 `Inspection.detail` 保留实际标题，分别绑定持有位置或当步奖励引用。来源键用于验证，遗物仍沿用原模型身份。 |
| INVENTORY（球槽查阅） | 稳定出牌和原生允许 Peek 的手牌选择，按槽取得当前已显示标签与实际可查的本地化提示，含空槽。 | 两种模式和归档读回都按位置关联。同类球各保留自己的值，缺译文时只保留有依据的标签。[原版分支与消费](native-audit/inspection/orbs/README.md) |
| EVENT、EVENT_LEGACY | 当前页模型定义、页面键、`_loc.Lang` 和格式化标题／正文。原生当前选项的 `lethal_warning` 以同一持有人运行 `WillKillPlayer`，锁定按钮为 false。标题／正文使用实际选项词条与原生遗物回退，参数读取限制在当前源的直接占位符，局部词条回显按已证事件与字段解析。Trial 的确认页面有单独页面键。The Architect 只在原生已播出的当前终章页发布 `speaker_id`。 | `EventScene.event/page/language/options` 与 `Inspection.detail`。事件按钮的致死警示和是否可执行分别保存。有结构和兼容副本时校验一致，缺字段保留缺席。Architect 同步校验当前对白、选项及 `EventScene.speaker`，同修订可查。已求值文字主来源是结构页和选项，兼容裁整数值和词条回显留诊断。 |
| EVENT_FOCUS | 当前启用的原生事件按钮按原顺序发布去重的焦点提示 `choices[].hover_tips={complete,items}`。实际卡牌面、文字、附有定义身份的遗物或药水均来自同一按钮。锁定按钮和无此原生来源的继续或确认项省略。 | `Inspection.tooltip` 的 `source=event_option_focus` 绑定同帧选项引用，保留顺序、牌面、已有文字和完整性。明确空、已知部分及旧帧缺席可区分。策略输入和共享块读回都保持该绑定。双模式真实选项中 Stone 的 LIFT 显示 Fire Potion 20、PUSH 显示 Vigorous 8，Cheese 的 SEARCH 显示 Chosen Cheese +1，GORGE 为明确空。同定义药水若有依原持有人变化的能量图标，仍保留部分提示。 |
| CHOICE、REST_LEGACY、SHOP_DISPLAY | 事件／商店／休息的条目引用、顺序、语义 ID、原生命令与参数路由、角色、可用性、可空价格、关联牌及数值。结构商品行仅在有货时发布。既有三类顶层货架行另有 `index,is_stocked`。休息的兼容 `name` 来自 CLR 类名。SMITH／COOK／删牌若存在参数域，候选为永久牌组引用并明确最小／最大、顺序、禁重。 | `scene.entries/options` 与绑定 IR。现行观察从既有普通和紧凑货架行存取 `ShopScene.slots`，有货位置绑定同索引商品，空货位只保存序号与无货状态。原始哨兵、空货位的旧价及旧按钮启用信号留诊断。普通商品文字仅关联同索引有货行，`on_sale` 独立于价格。禁用且无原生候选域的删牌服务保留展示。 |
| SHOP_RELIC_INSPECTION | 普通商店与已证明可打开当前库存的假商人共用 `relics[].relic_inspection` 带商品引用、定义和当前查阅。主面板状态由原生存档的解锁及已见状态共同决定，解锁且已见时才发实际标题、格式化正文、原生稀有度枚举、稀有度标签和风味文字。锁定及未发现态各取原生占位标题与正文。提示独立使用已见标记，覆盖原生继承的空列表、固定模块的 30 种遗物 Power 提示，以及 `FakeAnchor`、`FakeOrichalcum` 的 `BLOCK`，与 `FakeHappyFlower`、`FakeVenerableTeaSet` 的 `ENERGY`。附加提示按原生顺序去重，核对原生提示 ID 和本地化词条，按语言及遗物类型缓存。假商人仅在通过固定原版、本地存活单人及真实库存身份核对、操作结束、战斗未开始且至少有一个遗物有货时附顶层 `shop_relic_inspection_source=fake_merchant_inventory_v1`。 | 两模式按有货索引、引用和定义绑定当步商品。标题正文进 `Inspection.detail`，`shop_relic` 保存锁定、未发现或可见，以及可见时的枚举和文字。提示进 `Inspection.tooltip` 并带 `source=shop_relic_preview`。已知空与缺席分别保存。旧普通商店沿用已证位置，旧事件售货帧无来源标记时保留实际公布的已有货架字段。读取只使用同帧资料，保留原有买卖合法域。 |
| TOP_BAR_BOSS | 稳定地图和已核实的前景战斗从当前幕及地图坐标确定所绘 Boss 图标和原生悬停文字。首 Boss 坐标只显示第二枚。 | 图标次序进 `scene.top_bar_bosses`，当前可查的标题和说明归属顶栏。已隐藏为空列表，来源不明保留未知。[原生切换与协议](../../tests/schema/top-bar-boss.mjs) |
| TOP_BAR_FLOOR | 稳定地图和已证前景战斗从当步原版顶栏取得累计楼层 `autospire.top_bar_floor`。 | `player.total_floor` 与幕内 `player.floor` 分别存取。已隐藏的最终 Boss 图标仍可与已显示的楼层共存。旧帧未提供该读数。[楼层规则及实帧](native-audit/inspection/top-bar-controls/README.md) |
| POTION_SHOP_HOVER | 普通商店在售 `buy_potion` 行的 `potion_hover_tips` 来自该货位当步实际的瓶子，含主提示和有序附加提示。价格和可购买条件从同一修订独立读取。 | `inspections` 以 `potion_shop_hover` 绑定货位引用。部分译文、已售、补货和恢复分别处理，同种定义的不同瓶可显示不同数值。[货架来源](native-audit/inspection/shop-potion/README.md) · [模型冷读](../../tests/schema/shop-potion-inspection.mjs) |
| CHOICE、SHOP_DISPLAY 中的删牌服务 | `used` 为真时行禁用，价格为空且无选牌参数；未用但钱不足的行仍有价。 | 模型保留已用状态，价格为不适用。对缺消耗标记的旧禁用行，重新读取时价格为未提供，原始候选不会加入模型输入。真实下单、取消及拒绝由对应回执证明。[修复前后](../../tests/schema/parasol-shop.mjs) |
| REWARD（按钮文字与图标） | 每一已展示奖励行有其真实按钮文字。卡奖的灰色、蓝绿色或金色图标在原生父页建立时取值，随后随按钮保留。 | 每行的 `display_text` 与 `icon_variant` 分别存取，旧帧和不可读项保留未知。未打开的卡奖不展开候选。[六种实物奖励](native-audit/rule-ledger/rewards/README.md) |
| REWARD | Gold、Potion、Relic、Card、SpecialCard、CardRemoval 的行域。金额只对金币，模型定义和实卡关联各按奖励种类。满药带时有效 Sozu 仍可消耗药水奖励并推进套组，普通玩家可先弃药再领取。宝箱 `unopened` 没有遗物，`revealed` 按原生顺序列出遗物。 | `scene.entries/relics` 保存种类、金额／定义、候选、可用性和实例身份。`take_reward` 由当步发布的可用行决定。`reward_type` 同 `kind`，`index` 属路由位置，放弃资格从实际动作行取得。 |
| PROMPT、PROMPT_DISPLAY | 卡包选一、卡奖候选／专用替代、待决卡牌选择。来源是发起动作的公开因果线索。两模式的新版卡奖在 `autospire.prompt.from_event` 再用当步已求出的同源布尔值，顶层保留兼容。当前所有 `card_select` 发 `autospire-selection-order-v3`，独立列 UI、有效数量边界、取消资格、提交顺序与禁重。抽牌堆网格额外发条件布尔值 `candidate_display_order_known`。 | `scene.selection`、`scene.cards/bundles/alternatives` 及绑定 IR。候选引用为当前修订内引用，`selection.ui` 独立于提交顺序。v2 多选网格保留旧的无序规则，并标记顺序未验证。重复的 min/max 和 can_skip 可由约束或 Skip 替代行恢复。优先读取结构卡奖来源并校验顶层副本，只有顶层的旧帧以已核实产物能力回退。 |
| TRANSFORM_PREVIEW | 只有已核对的 Claws 原生预览委托，且当前每个候选都能独立进入并取消确认预览时，才发 `transform_previews.source=claws_confirm_preview_v1`。两模式按当前候选顺序，各发一次原牌 `ref` 及不注册实例的 Maul 牌面。兼容附魔附定义、可见数值、状态、名称和描述键，可为空。 | `SelectionContract.transform_previews` 逐项绑定同帧永久牌组候选和排序。预览内容只读。提交仍引用原牌，预览牌没有独立实例键。Astrolabe 的随机新牌在提交前保持未知。 |
| PROMPT、DISCLOSURE | `autospire.prompt.transform_source` 只在同一玩家的原生 Astrolabe 待选窗标记遗物来源，三张牌按提交顺序变形。Darv 的 Astrolabe 事件选项也可在没有待选窗时由原生直接处理一至三张合格牌。两条路径共用 `disclosures.scope=card_cmd_transform_astrolabe_v1` 及有序的 `pairs[].{original_ref,original,replacement}`，无合格牌时不发批次。 | 会话根据提交命令绑定当前 Darv 选项或前景选牌窗。引用来自提交前的牌组，独立验证命令顺序或原生直接选取顺序、原牌移除及后继牌组中的新牌顺序。每对牌面记录实际公开的变形，保留在执行与公开动作历史。稳定 `get_state` 不重复披露。 |
| PANDORA_CARDS_VIEW | `pandoras_box_cards_view_v1` 的 `command`、`source` 及前后修订共同绑定真实的 Darv/Pandora’s Box 直接结算。原版结果屏接到的实际牌按顺序保存，含具体附魔与有原版查看路径的升级或未升级比较。 | 读取端核对本次合法选项、同一地图后继及新取得的遗物。整个页面作为一个 `card_result_batch` 写入当次公开动作历史和冷存档。牌面没有动作路由。缓存决策和后续查询不重发结果。Bing Bong 可能改变图鉴发现且当时预览容量不明时，独立的 `compendium_result.sections.cards.state` 为 `unprovided`，其余书册仍按实际状态发布。 [原生阶段与回执](cli-publication-v4.md#执行披露) · [模型读回](../../tests/schema/pandora-box.mjs) |
| IR | 行带 tokens、command、parameters，原生参数为由场景生产者约束的整数索引与选择输入，晶球另有 tool 与坐标角色。已证的非战斗待选窗可同时发布当步独立用药／弃药行。若合并父参数会跳过这样的选择机会，`card_argument.submission=open_selection` 表示先开启原生选择窗。 | 原生命令和槽位由 IR 验证。父条目带 `open_selection` 时只提交打开父原生窗，候选由后继实际选择窗决定，其他情况按原结合参数规则。独立药水服从当步发布的合法域，不消费候选答案。 |
| MAP、MAP_QUERY | 静态地图节点和边、幕内坐标、访问和当前状态。两模式在决策节点和查询的 `rows/start/boss/second_boss` 发布任务旗标。原版普通节点和非 Ancient 起点按实际任务列表是否非空显示，Ancient 专用起点与两 Boss 专用节点为 false。当前实际的古神起点还能发布已证 `ancient_icon_id`。查询边仍为坐标对，Boss 附 Entry 和条件显示名，第二 Boss 可空。 | `MapState.layout/current/visited/quest_markers`。旗标是真坐标集合，已知空与旧全缺席分开，旗标更新不改变共享布局。古神图标按同一节点保存到共享布局。查询必须同一决策并逐节点校验。任务 ID、数量及隐藏任务留在生产端。Boss 名可从同修订查询补充，紧凑名称缺席。合法域独立来自有限行。 |
| MAP_HISTORY | 仅当前幕已访、非当前坐标。楼层、房间种类与可选模型。HP/max HP/Gold 必须有 `player_stats_source=native_map_history_update_v1`，商店完整未买货架必须有 `merchant_stock_source=native_merchant_exit_v1`。动作、奖励和略过来自原生记录，有序且带类型。附魔和变换有独立的两字段对象。 | `MapState.history` 保持已知空／缺席、条目顺序和带类型的值。旧 HP/max HP/Gold 没有来源标记时缺席，真实 0 可保留。缺少完整来源的旧商店 `skipped` 为未知，并保留已经记录的非空子集 `recorded_skips`。普通与紧凑采用同一行来源，查询与当步结构观察校验一致。 |
| CRYSTAL、CRYSTAL_CHOICE、RASTER | 11×11 按坐标的格点和当前次数，隐藏格无物件属性。无缓存仅发布全揭物件属性。只有 `native_mask_border_clipped` 能确认已揭空格和图层，原版边框后的像素清零。尺寸固定 57 px／格，格式是 zlib RGBA8。工具选择引用当前格和大小。 | `CrystalScene.cells/appearance` 与合法的 divine 参数。栅格以共享内容身份存取，解析拒绝坏维度、隐格和多余数据。旧 `native_mask` 和无来源帧的图象只留诊断，缺少证明不等于已知空。 |
| HOPPER_CARDS | 稳定的 Thieving Hopper 遭遇，以当前活敌上的本机 Swipe 实例为来源，按玩家可以查看的 Deck/Normal 牌面发布已扣留的牌。 | 模型保留独立可读牌面，不给出手牌或目标的动作引用。没有扣牌与资料未知可区分。[原生来源及短战斗](native-audit/run-generation/encounter-members/encounter-rules.md) |
| RETAINED_ENEMY_BODIES | 稳定战斗按四个原生遭遇及其保留身体的规则单列仍可见的死敌。 | 只保存当前身体的引用、定义及槽位。合法目标和索引来自当步动作。[原版入口与读回](native-audit/run-generation/encounter-members/README.md) |
| TERMINAL、OPERATION | 原生胜／败带 `outcome_source`，主动弃局单独返回 abandon。ready、配置、退出、保存、恢复和错误信号在操作协议。 | 终局胜负与最终 HP 留场景，来源用于 session 信任判断和回执证据。错误、失败、弃局与主动退出不发虚假终局。路径、回溯、错误诊断留原始传输或运维，debug `top_cards` 不进观察。 |
| COMBAT_CARD_PREVIEW | `card_cmd_preview_combat_v2` 绑定当次出牌的实际参数、前后修订和有序 `reveals`。已确认显示的牌按调用和批内顺序发布。 | 每个牌面进入所属动作的 `card_result`。相同牌面多次出现时保留张数。成立的 `preview`／`pile_add` 来源按相同下标写入采集端 `evidence.disclosure_sources`，仅用于核对原生来源。[源码与存取检查](../../tests/schema/card-preview-disclosures.mjs) |
| ADVANCE、DISCLOSURE | v2 有起始修订及按序步骤，各有原生命令、同模式后继、`completed`、可选披露和可选进度。单人本地无修饰器、地图移动进入普通怪物格并稳定停在活着的首回合出牌时，Whispering Earring 发布原生回调实际播放的一句提示。范围 `whispering_earring_talk_v1` 带遗物、`player` 说话者、`relics` 定位表、`WHISPERING_EARRING.approval` 或 `WHISPERING_EARRING.warning`、语言和文字。买药拒绝范围仍用同一实际货位和原生 `FailureForbidden/FailureSpace`。 | 普通提交按原生命令与后继校验因果。单卡保存公开牌面，完成页保存带身份和语言的 notice，买药拒绝保存为 `merchant_purchase_failure`。唯一地图移动的强制步可以携带已绑定到本步前后场景的 Whispering Earring 对白。披露保留在该步执行与公开历史，稳定 `get_state` 不重复。 |
| DUMMY_COMPLETION | 同一 Battleworn Dummy 父事件恢复真实战斗子房间时取得原生 Resume 任务，在遮蔽结果页的奖励与嵌套选择结束后发布实际事件文字。 | 受控源、原命令和前后修订共同确定归属。模型历史只接收实际露出的胜负页，同次已展示的卡面按发生顺序保留。该挑战的失利可以继续本局。[收据与冷读](../../tests/schema/dummy-completion.mjs) |
| DUMMY_UPGRADE | 二档实际恢复时原版最多调用两次升级。已证明可读的牌面随击杀或完成战斗选择的动作发布，每次升级记录一项。 | 有额外奖励时先记录升级，完成页等原生遮挡结束。相同定义的牌也按顺序读回，每项只含公开牌面。[原版调用与显示](native-audit/run-generation/encounter-members/encounter-rules.md) · [回执与冷读](../../tests/schema/dummy-completion.mjs) |
| DISCLOSURE（事件完成页） | `event_completion_page_v2` 在同一单人本地事件的原生状态更新中捕捉已完成的新页。当步返回地图且操作已结束时，在回执发布事件、原页面、选项键、选项引用和索引。默认布局保留标题和正文。The Lantern Key 交还钥匙分支只显示正文。 | 仅在实际提交和同一步后继对应时读成公开历史的 `notice`，按页保留语言、身份和实际内容。普通提交和自动步都绑定原始前后修订。旧 Slippery Bridge v1 按已证选项和页面路径读回，缓存查询无完成页。 |
| DISCLOSURE（Self Help Book 选牌） | 三个已知事件选项打开挑一张牌的原生牌组网格。只有同一局、同一未结束事件和同一待执行选择才发 `prompt.event_origin`。实际提交后，`self_help_book_selection_completion_v1` 绑定前后修订、原事件页、选项、所选牌引用以及原生完成页。 | 核对同节点的前后决策、牌候选和实际附魔。Read the Back、Read Passage、Read Entire Book 分别要求 Sharp、Nimble、Swift 等级 2。通过后，所显示的完成页写入这次选牌的公开回执。Read the Back 已有双模式实帧，其余两条按固定原版调用路径核对。 |
| EXECUTION_PROGRESS | `execution_progress` 在普通动作回复顶层或 `advance_result.steps[]`。缺席表示无充分证据，`0` 表示证实无增量，其他值为 `floors_by_act`、`bosses_by_act` 两个三项 0/1 数组。楼层须由命令实际到达同幕同一地图的请求坐标，原生当幕节点历史恰增一条。Boss 由原生 `CombatWon` 证明，核对已跟踪的 Boss 房间、坐标与遭遇定义，含第三幕第二 Boss。 | 会话按命令和前后幕／房间核对证据，保存在对应 `ExecutionReceipt.progress`。决策缓存、步内 `after` 与观察没有回执进度，避免重复归账。 |
| COLLECTION_EVIDENCE | 只有 TestMode 的原生 Rolling Boulder `DoDamage` 传入多于一个目标，并且能归到该玩家当前 `RunState` 时，才发 `autospire.collection_issues=["rolling_boulder_multi_target_batch_v1"]`。同一个运行对象保留标记，单目标和仅持有技能不触发。原生裸存档无此进程内证据。 | 普通和紧凑一致。CLI 读取、会话执行证据与采集摘要保留标记并可将整局排除出验证过的训练数据。模型观察、合法域和公开动作历史不含此字段。标记说明命中真实的 TestMode 多敌批处理分支，逐场景的伤害差异须另证。 |
| CATALOG、STATIC | 两个目录是分开的静态查询。有限类别来自原生枚举／常量和模型族，动态类别来自注册定义及适用属性。静态 Profile 有 canonical 变量、原生属性、属性来源、可用性、关联池。独立身份查询与静态目录共用 `runtime_identity`，从实际加载的 CLI、游戏程序集路径各读取一次 SHA-256，并附程序集名称和 MVID。 | 原始目录经来源校验供词义与共享块使用，快照引用 `catalog_id`。独立身份回复供会话来源核对，已读静态目录可复用同一身份。目录成员和路径只属于来源证据。 |
| COMPENDIUM_ACCESS | 仅当前已发布的决策授权查阅。`autospire.compendium_access` 取 `available`、`unavailable`、`unknown`，前者带不透明 `version`。无完成局的档案给出不可用。单人档案、语言或查阅条件证据不足时为未知。`get_compendium` 核对当前修订与活动版本。完整回执 `compendium_result` 带 `sections`。条件回执 `compendium_unchanged` 带 `known_version`，同时绑定当前修订与新版本。 | 普通和紧凑线内容一致，紧凑线另有 `policy_wire`。版本与查询修订只用于授权、缓存和诊断。经核对的四册进 `Observation.compendium`，相同内容复用共享块。旧帧无标记时保留缺席。查询保持原决策修订。 |
| COMPENDIUM_CARDS | `cards.groups[]` 保留原版默认可浏览分组、图标、分组说明与顺序。未发现牌是含可见牌类型和占位面的匿名行。已发现牌可查定义、基础牌面和原版可升级时的独立预览。已发现但当前锁定的牌仍可打开详情，同时保留匿名锁定的 `grid_face`。 | 序列保留分组和每个位置。基础牌及升级牌均无战斗实例引用。卡册为 `partial`，其中欠缺玩家统计、额外提示、遮罩画面和其他筛选排序状态。 |
| COMPENDIUM_INVENTORY | 遗物和药水按各自原版收藏页分组、排序。可见项同时通过档案解锁和发现门，发布定义、图标和已核验的标题与说明。遗物另有风味、稀有度标签，锁定或未发现时可查占位详情。古神子组仅在已知时带实际组名和图标。域外程序集的两册返回 `unprovided`。 | `visibility`、`concealment` 与匿名位置分别读回。古神子组的遮蔽标记限制身份和图标。内部标题缓存含排序用的隐藏条目，词条缓存复用固定文字。两种缓存均留在引擎内。 |
| COMPENDIUM_TIPS | 限可见遗物或药水的原生提示。遗物发布确证空列表或固定模块中经核对的 Power 提示。药水保留原生去重顺序里已核对的文字和独立牌面。动态写入只替换该牌面的 `name` 和 `description`。 | `tips.complete` 决定已知或部分覆盖，合法子集与确证空列表可以读回。提示卡牌沿用独立牌面格式。隐藏条目无这条提示来源。 |
| COMPENDIUM_BESTIARY | 已发现幕和至少一次原生怪物胜利打开此册。分别以实际胜利纪录判断怪物与遭遇发现，按原版房间等级和标题分组排序。隐藏项只给匿名占位标题。可见项发布定义、等级和标题。Decimillipede 另有原版布局的三个有序动作标签。 | `actions[]` 的数组索引是公开位置，三个文字位置按实际顺序保存。其他怪物动作演示与视觉仍欠缺，相关分册保留 `partial`。隐藏条目无定义、等级或动作。 |
| START_PROFILE | `runtime_identity.progress_profile` 取 `{source:"isolated_default"}` 或 `{source:"native_progress_copy",sha256}`，由轻量身份回复和静态目录共用。显式配置 `AUTOSPIRE_PROGRESS_FILE` 时，读取文件并在内存副本上执行原生迁移与校验，摘要来自实际文件字节。 | 历史缺字段时仍为来源未知。CPU 读取核对形状，runner 以此绑定启动来源和 `start_id`。图鉴访问使用活跃的原生进度。档案路径、原文件内容、私有发现集合和启动来源摘要均无模型观察位置。 |
| INTERNAL、DIAGNOSTIC | 仅内存索引、解析请求、渲染中间数据、调试行为、stderr 计时、错误堆栈、未知决策提示。 | 留在对应运行过程或原始诊断，拒绝作为可见场景事实。与语义相同的副本只有在同源条件得到验证时才省去。 |

意图的显示区分、遗物实例标题和两类原生对白均有针对相应原版调用点的证据。 [意图](native-audit/intent-readout/README.md) · [遗物查阅](native-audit/inspection/relic-potion.md) · [对白](native-audit/talk-disclosures/README.md)

商店说明含动态参数时，生产者先核对原版本地化词条。固定原版模块中仅含精确类型 `DynamicVar` 或 `CardsVar` 的实例可直接读取原生说明，例如 Cauldron 和 War Paint。其余实例用独立副本格式化，使原生写入 `EnergyVar.ColorPrefix` 等副作用留在副本内。两种路径都读取当步实例的参数。 [说明生产者](../../vendor/sts2-cli/src/Sts2Headless/AutoSpireShopRelicInspection.cs) · [原生回归](../../vendor/sts2-cli/tests/Operations.Checks/NativeShopRelicInspectionChecks.cs)

库存参数依据当前语言的主提示模板。直接整数可精确回读，读预览的格式还须验证预览和基础值相等，百分比格式要求精确的整数百分比。字符串条件只认实际非空分支，九个已核对字面量与当步实例的值精确匹配。缓存对象是词条读取方案，实例值每次读取。 [库存证据](native-audit/inspection/inventory-values/README.md)

Power 的提示数值和徽标有各自的显示来源，例如 Panache 的打牌计数与伤害量。无数字徽标时仍可独立保留已证的正文值。 [Power 提示证据](native-audit/inspection/power-values/README.md)

事件按钮在同一决策帧及同一原生选项实例上复用已求值的显示和警示，首次发布结构行时消费该临时记录。 [事件按钮证据](native-audit/event-options/README.md)

## 从存取字段回查来源

共享块读回必须恢复同一公开值和可用性。牌区分组可展开为已知张数、公开展示顺序和待决可选引用，抽牌真实顺序保持未知。地图布局可恢复位置确认、边与访问集合，历史列表独立读回。费用、预览、模板参数和目标按表中原生类型、阶段及身份逐项读回。一旦紧凑模式的唯一值被删，读回不可借旧帧、静态模型或另一顺序补出。

### 图鉴查阅与启动档案

引擎在授权查询中按实际依赖构造各册，复用可证明未受变化影响的已交付分册。生成前后核对同一活动档案和版本。进度对象、档案身份、已揭示纪元、影响内容的发现或胜利变化，以及可见 Test Subject 标题中的数字，用于内部版本检查或实际可见面。各册从当前档案解锁与发现的原生来源读取。看不见的模型标题可用于重现原版排序，发布仅保存玩家可知的顺序、遮蔽类别和占位内容。通用文字赋值的键只来自 `title`、`description`、`flavor`、`rarity_label` 四种调用。古神子组的 `Ancient` 是本地化替换参数，组标题渲染后才发布。 [入口](native-audit/compendium/entry/README.md) · [卡牌](native-audit/compendium/cards/README.md) · [遗物与药水](native-audit/compendium/inventory/README.md) · [怪物](native-audit/compendium/bestiary/README.md)

会话在一个版本首次可读时用串行通道取得四册，按查询修订核对结果并保留不可用、欠缺和部分覆盖。后续版本可带最近一次验证收到的 `known_version`。引擎在同一局、同一档案、语言及线格式范围内，以最近一次已成功写出的版本为基线比较四册公开内容。相等时只发双版本和修订；基线未知或内容改变时回完整四册。读取器必须核对同次请求、当前决策和已验证基线，才复用同一份结构化图鉴对象。有效负载进 `Observation.compendium` 后按内容身份复用，存取仍校验遮蔽行字段。查询失败可留下缺口，已发生的动作及回执仍归原提交。查询本身无动作或训练后继。 [会话与存取验证](../../tests/schema/compendium-session.mjs) · [采集回放](../../tests/schema/online-collector.mjs)

显式启动档案经隔离的 `MockGodotFileIo` 运行原生装载与迁移，进程把校验后的 `ProgressState` 安装到活动档案。独立身份查询在有显式配置时等待这次初始化，再返回所读文件的 SHA-256。默认隔离档案只发布来源类型，旧生产者可以省略。启动来源描述初始化输入，之后图鉴版本仍取活动档案变化。单人测量沿用不保存的运行设置，启动来源及 `start_id` 留在 CPU 账本。 [装载器](../../vendor/sts2-cli/src/Sts2Headless/AutoSpireProgressProfile.cs) · [来源读取](../../src/schema/cli-catalog.mjs)

### 其余待核对的字段

以下字段仍缺少对应发布依据。原生是否应发布另外核验。 [桥接覆盖](coverage.md)

- 已证可见窗口之外的血条警示、未单独发布的玩家血条展示方式、待决选牌时的队列及非空等候牌面、目标预览文字和一些修订的具体升级提示。已发布的数值条及其逐实体警示见上表 HEALTH_BAR_CUES。
- 尚无证据的叠层／战斗可查窗口，原生归属的事件选项目标，除已发表部分外的图鉴与通用查阅。
- 缺少遮蔽来源的旧血条、旧费用、旧晶球图层，以及未跨该模式发送的唯一展示名称。它们分别为不可采信或模式缺席。
- 窄单牌预览／完成页之外的执行间暂态。缺批次只证明发布器没有给出这些记录。

### 战斗牌堆查阅和星数

无待决选择的本地出牌阶段，或持有已验证 Peek 能力的本地待决手牌／战斗牌堆／单牌／SimpleGrid 选择，发布 `available`。牌组类选择、战斗中的卡奖及卡包选择在证实无法查阅时发布 `blocked`。战斗结束中、非本地控制或其它未证的活跃窗口发布 `unknown`。正常和紧凑模式都用同一可用条件。任一已知空堆仍可保存完整空组，但空堆按钮不打开面板。

`available` 才组装完整成员与可见 Replay。弃牌／消耗用原生面板顺序。抽牌免费面板按原生稀有度枚举和定义 ID 比较，若并列的两个公开组可区分，展示顺序仍为缺席。抽取序列一直为未知。牌堆大小独立读取已经发布的当步 `draw_pile_count/discard_pile_count`，可以查阅完整成员时核对计数。消耗的计数只从完整成员恢复。关闭或未证窗口的剩余牌堆行不进入模型。仍可直接操作的选择牌在该分支用 `offer`，旧帧也只内联这张候选的牌面，省去牌堆实例绑定、成员关系与位置。

现行 `autospire.stars` 读取本地战斗 HUD 的可见源。原生要求始终显示时直接发数值。其他角色首次出现正星数后，按本玩家的原生星数变化历史保留可见性，随后归零也继续发 0。隐藏时为 null。旧实现会因不可查牌的星费而改变零值的发送；缺现行门标记且非 Regent 时，旧的 0、null 和缺字段等同为未知，原生已知正值继续可用。 [牌堆与 HUD 生产条件](../../vendor/sts2-cli/src/Sts2Headless/AutoSpireObservation.cs) · [遮蔽与读回](../../tests/schema/cli-observation.mjs)

手牌结构行和兼容摘要复用同一 `CardModel.CanPlay` 与 `GetStarCostWithModifiers`。原生减免后的固定星费可为 0，两处保留真实零值。X 星费在手牌结构行可带当步读数，其他牌区保存 X 种类及未提供的数值。 [星费与目标验收](native-audit/action-permissions/card-targets/README.md)

### 非战斗待选窗药水

当步是已发布的卡牌选择、卡奖或卡包选择且本地原生行动队列空闲时，可发布持有药水的独立弃用和用药行。同步器须已进入 `NotInCombat`，没有进行中的战斗、开场、即将败北或正在执行的动作。已结束战斗等待房间重置的旧任务不会覆盖该同步器状态。用药还须通过原生时机、目标及自定义检查。需要点选非生物目标的药水在该窗没有用药行。合法的药水动作保持待决选项的因果来源，后继以同一个原生选择窗继续等待。

SMITH、COOK 与删牌服务若当前条目已启用、有可弃的药水且满足上述空闲条件，父层 `card_argument` 发 `submission:"open_selection"`。父命令在此形态不携带候选索引，保留打开原选择窗后先用药或弃药的决策机会。没有此字段时仍依原来的共同参数规则匹配候选、数量和排序。 [动作窗和执行](../../vendor/sts2-cli/src/Sts2Headless/AutoSpireOperations.cs) · [父层参数](../../vendor/sts2-cli/src/Sts2Headless/AutoSpireNoncombat.cs)

复用十组普通模式前后帧核对了 SMITH、卡奖、商店删牌、Wood Carvings 和带受控药水的 Scroll Boxes。每个场景各有一次当步用药和弃药。每次获得新 revision，保留同类选择、相同来源及候选引用，只消耗指定的现有药水。另用调试入口准备 SMITH 夹具，随后由真实 policy wire 会话依次开启父窗、用药、弃药、提交候选。四次回执和修订依次相接并回到地图，产物 SHA-256 为 `8e7ec0930ac112987e5efe69e9d1ed4cf69670dde417ab74eb08be7840bcb2b9`。

### 当前幕古神图标

`ancient_icon_id` 仅出现在当前幕实际已建地图的 Ancient 起点，以及同一地图的 `get_map.start`。仅八种固定版可区分图标有对应的 `EVENT.*` 值。该值表示图标身份，未访时没有标题。未建图、未来幕、非 Ancient 起点、未核实古神和旧帧均为缺席。两模式实跑均仅在 `(row=0,col=3)` 发布 `EVENT.NEOW`。重复查阅和同修订查询一致。 [图标资源审核](native-audit/run-generation/README.md) · [路线与起点生产者](../../vendor/sts2-cli/src/Sts2Headless/ObservationMapProjection.cs)

### 地图历史原生记录来源

恢复地图历史的玩家数值写入和商店退出库存记录时，两个窄补丁保留各自的原版写入时点。`player_stats_source` 需要证明该条目三项数值已由原生更新，包括由游戏保存的最大生命值大于零的旧存档行。`merchant_stock_source` 需要同一条目有本进程实际执行商店退出后记录的证据；存档读回仍保留原生选择子集，发布方保守省略完整性标记。加载记录或投影不会以现地图和玩家状态补写历史。 [玩家数值补丁](../../vendor/sts2-cli/src/Sts2Headless/Headless/Compatibility/MapHistory.cs) · [读取校验](../../src/schema/cli-observation.mjs)

### 抽牌堆选择网格

原生抽牌堆待选网格与普通可免费查阅的抽牌堆面板各有顺序。现行发布器只对 `CardSelectCmd.FromCombatPile(Draw)` 的自有 grid 选择用原生稀有度等级、本地化标题和定义身份排列候选。已核对 en／zh locale、所有标题可用且排序无并列时，`candidate_display_order_known=true`。无法证明整个排列时为 false，仍输出安全候选排列，并列以不含牌序的随机实例引用打破。未证明排列只记 `SelectionContract.candidate_display_order=unverified`。普通查询面板的顺序仍保持独立来源。

旧帧缺少该标记，原始候选及旧索引留给 CPU 路由。模型候选和实例引用表按不含牌序的引用排列旧 draw 槽位。选择时使用同一集合并还原成原生索引，按原生空选、数量上限及禁重语义提交。合成旧帧只改变候选的抽取相对顺序，得到相同公开快照而回译各自真实索引。 [原生选择排序](../../vendor/sts2-cli/src/Sts2Headless/Headless/Compatibility/CombatPileChoice.cs) · [顺序与路由反例](../../tests/schema/cli-observation.mjs)

v3 的 `selection_order` 表示提交给原生消费者的顺序。有效最多选一为 `unordered`。`FromCombatPile` 的 Dredge、Neow’s Fury、Foregone Conclusion 和可叠加 Stratagem 多选按序入手，Charge 则逐项执行变形和触发。排序字段与候选网格展示位置独立。已保存的原生 Dredge 定向检查以同组三张牌提交正序与逆序，得到不同的手牌位置，重复项被拒绝。其余四项按原版源码位置和返回列表顺序审计。v2 多选网格不补认顺序。 [原版调用与验证](../../issues/schema-011.md#011-select-combat-pile-sequence-战斗牌堆多选) · [fork 提交规则](../../vendor/sts2-cli/docs/selection-order.md)

永久牌组升级和变形在实际需要选择多张时同样发布 `ordered`。例如 Trial 的升级会按返回次序写入地图历史；其双牌变形则按次序使用事件的随机流。模型提交各自的实例键，执行器还原实际原生索引。历史发布若写了 `unordered`，读回只承认当时发布的动作域。能否查到变形预览或途中结果独立于选牌顺序，只有具有对应来源标记的回执才提供这项事实。[升级调用](native-audit/selectors/deck-upgrade/README.md) · [变形调用](native-audit/selectors/deck-transform/README.md)

Room Full of Cheese 和 Sea Glass 的奖励网格多选也按提交次序逐张入组。单选仍只有一种提交顺序。Gorge 的八选二和普通无奖励的选择网格分别从各自的生产入口核对。[奖励网格的三个直接调用](native-audit/selectors/README.md#奖励网格的三个直接调用)

## 已证实的映射反例

- 用保存的两模式真实卡奖帧，只将 `from_event` 从 false 变为 true，早期读取器生成完全相同的观察。现行读取优先选 `prompt.from_event`，并拒绝同帧顶层副本冲突。只有顶层时仍需核实旧生产者能力。固定基点永远填 true，无来源时按缺席。该位与 `prompt.source` 的因果线索含义不同。
- 卡牌 `stats[].scope=canonical` 已独立发布。用已保存地图帧改动一条已知数值，早期观察完全相同。当前的共享规则使用同源静态定义，并保留其未覆盖的实际行。实例基础值不用于推算定义值。当前静态目录的 603 张卡含 758 个已知值、43 个未知字段和 2 个未知整组。早期两模式实帧的 454 条 canonical 行与目录一致。后续以 49 张原生牌覆盖两种模式下全部 43 个未知字段和 2 个未知整组，逐项核实保留的状态及当步公开行。[实际发布测试](../../tests/schema/card-publication.mjs)
- 用同一牌的 1.5、2.5 替换一个真实预览键，早期观察完全相同。现行带编码标志的生产者可无损保留二进制可精确表达的数字，其余通过稀疏的 Decimal 覆写保留精度。此前可能有舍入的 JSON 小数保留未知。
- 普通牌区单独发布附魔及灾厄标题，早期只保存定义和参数。当前从同帧牌面保留标题，并将普通 Osty 名按已存在的宠物引用存入查阅。紧凑裁剪后的标题仍为缺席。
- 页面 `language` 未在早期场景类型中保留，当前从同一渲染对象存取实际配置值。只改语言标签的测试保持区别。仅从文本字符推断语言会合并不同发布。
- 两模式各有最多选一的原生 grid 实帧。只将 `selection_ui` 改为 hand，仍然是 unordered，但早期投影将两种界面合并。当前 `SelectionContract.ui` 保留实际 UI，合法完成动作仍按原有顺序约束。

这些反例只改变独立公开字段或依据来源证明其唯一性。源表与存取映射分开复查，确证等价需要读回能回答相同的公开问题。原生定向预览的当前目标现在可按玩家或同帧可见生物恢复，敌人伤害摘要仍使用活敌路由索引。已验证的形状需要与实际原生实例范围分开记录。 [观察反例入口](../../tests/schema/cli-observation.mjs) · [生产者](../../vendor/sts2-cli/src/Sts2Headless/AutoSpireObservation.cs)

### 当前实例的可见数值

- 已持有遗物或药水的参数由当前语言实际模板、启用的分支、精确数值或经核对的固定字面决定。来源标记 `inventory_values_source` 保存在 CPU 侧。旧资料缺乏证明的字段从模型输入中撤下。数值不可精确反推时也保留缺项。遗物内部的 `StackCount` 没有这条公开来源。[原生条件](native-audit/inspection/inventory-values/README.md) · [读回](../../tests/schema/inventory-parameters.mjs)
- 283 个原版具体 Power 中，37 个具有动态字段，共 43 项。40 项各有可核验的显示条件，当前值可能因模板、远端持有者、取整或精度而缺席。Barricade 的选择变量、Thievery 的累计值和 Tangled 未使用的操作数共 3 项不公开。12 项独立的提示 `Amount` 另计。旧 v1 只认证该独立 `Amount` 及 Thievery 的排除条件。[原版字段表](native-audit/inspection/power-values/fields.tsv) · [读回](../../tests/schema/power-values.mjs)
- `EventOption.lethal_warning` 表示原生按钮实际是否显示危险提示。锁定按钮不显示警示，可以提交的按钮也可能有警示。旧帧缺少该字段时返回未提供。已知旧本地化中的未展开键与未启用分支不会变成模型特征。[按钮和文字来源](native-audit/event-options/README.md) · [旧历史反例](../../tests/schema/event-options.mjs)
- 事件焦点的消费可用同键两槽药水、包含卡牌和关键字文字的选项、锁定、明确无提示与部分文字的例子复查。完成页的原生回调及回执匹配另有独立验证。[焦点来源](native-audit/event-options/focus/README.md) · [焦点读回](../../tests/schema/event-option-tips.mjs) · [完成页来源](native-audit/event-options/completion/README.md) · [完成页读回](../../tests/schema/event-completions.mjs)

### 从恒缺字段反查

沿 `readCliDecision → bindCliActions → projectCliObservation` 读取保存的普通和紧凑帧，以当前写入点和固定原版可见条件查证如下。

| 模型位置 | 发布依据与可复查的边界 |
| --- | --- |
| `player.combat.visible_queue` | 模型只在收到当前发布的空列表时知道没有等候出牌。原版 Hologram 获得选择时，人类可有一张尚未执行的预排牌；反过来，动作队列也可能仍有正在等待选择的父动作。牌堆和执行器空闲标志都不足以推断待决选牌中可见的队列。旧帧继续缺席。 [原版时间与取消见证](native-audit/rule-ledger/queue-timing/README.md) · [读回条件](../../tests/schema/visible-queue.mjs) |
| `player.hp_display` | 普通局 `NTopBarHp.UpdateHealth` 直接显示当前 HP／上限。两线旧 combat 实帧的 `80/80` 作为数值读回，保留展示方式未提供。现行稳定单人战斗已有 `autospire.player_health.hp_visibility=numbers` 时，B 读取 `normal`。地图和其他未认证窗口可读已发的数字，模式标签仍缺席。敌人及 Osty 各自的 `hp_visibility` 已在对应行消费。 [数值源](../../vendor/sts2-cli/src/Sts2Headless/Presentation/RunSimulator.PlayerState.cs) · [显示模式发布／读回](../../src/schema/cli-observation.mjs) |
| `player.relics[].stack_count` | 旧紧凑实帧的 Anchor 有 `stack_count:1`，该值是内部叠数，原版实际可见徽标取 `ShowCounter` 下的 `DisplayAmount`。现行发布已移除叠数，两线 Winged Boots 实帧的 `counter:2` 正常读回。旧快照原值留诊断，当前和历史策略观察都按已审阅的来源隔离。 [原版库存来源](native-audit/inspection/inventory-values/README.md) · [旧包及现行帧读回](../../tests/schema/inventory-parameters.mjs) |
| `CardPreview.face`、普通升级查阅的附魔／灾厄与 `tips` | 稳定战斗发布的定向预览有数值、目标引用和可用的攻击摘要，普通 `hand[].description` 属原牌展示。普通升级行的已发费用、关键词、精确参数和原文已读入查阅，升级后的附魔／灾厄对象及提示无对应字段。现场未发的牌面或提示保持未提供，避免把原牌文字或静态词条当成另一状态的原生显示。 [预览生产](../../vendor/sts2-cli/src/Sts2Headless/AutoSpireObservation.cs) · [升级生产](../../vendor/sts2-cli/src/Sts2Headless/Presentation/RunSimulator.PlayerState.cs) |
| `EventOption.subjects`、`PublicFace.notes` | 事件行没有当前可寻址对象关联，实际焦点的药水／遗物定义、卡面和文字已在 `inspections` 按选项键保存。真实双模式焦点夹具可复查这种绑定。现行公开提示单列于查阅，通用牌面无独立 `notes` 载荷。 [焦点读回](../../tests/schema/event-option-tips.mjs) |
| 牌区 `sequence/sequence_position`、嵌套选择的 `battle.phase` | 普通／紧凑帧都用真实展示顺序构造 `display_order`，独立机械顺序需要另有公开来源。当前隐藏抽取序列保持未知。战斗的普通 `combat_play` 可判定为玩家阶段，Gambling Chip 的实际选牌发生在进入 Play 之前，当前选牌帧的回合和外层触发不足以还原通用阶段字段。 [顺序规范](reference.md#2-组装共享和实例) · [Gambling Chip 原生分支](native-audit/selectors/hand-discard-upgrade/highlights.md) |
