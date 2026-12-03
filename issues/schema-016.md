---
id: schema-016
title: 从 sts2-cli 实际发布分支建立 schema 输入清单
status: done
category: enhancement
triage: ready-for-agent
depends_on: []
---

本文引用的旧 Node 源码和用例可按[历史提交与文件回查方法](../reports/rebuild-evidence.md#node-诊断与历史用例)查阅。

这份固定版本的发布清单供查找字段生产者。全字段扫描和发布分支比对随旧验收退役，以下保留当时的检查结果。首版训练必读字段见 [017](schema-017.md)。 [验收调整](schema-018.md)

当时为 CLI 到 schema 的接口建立可重查的输入清单。按 fork、协议版本和 RL 所用的发布配置分别推导。观察、动作与轨迹设计可从已有发布器开始，原版游戏审计在桥接工单独立推进。[总规格](../specs/sts2-cli-bridge-20261118.md) · [CLI 覆盖方法](../specs/scene-action-schema-20261117/coverage.md#从-cli-生产入口推导-schema-覆盖范围)

单选附魔的 `previews[].before` 由候选引用绑定到当步实际牌面。模型可以分别读取升级实例的名称和伤害、拟附加的 Momentum 5，以及选择后的真实结果。旧帧缺少前牌面时保留未提供。假商人货位使用同一查阅结构，消费时核对事件库存来源和在售引用。两种协议的帧都验证了查阅、真实提交及归档读回。附魔确认（`tests/schema/enchantment-selection.mjs`） · 遗物货位（`tests/schema/shop-relic-inspection.mjs`）

当时核对开局时三个幕池模式各自取得独立进度、启动失败时恢复前一进度的条件，并核对等待选牌的原生来源如何决定有序性。永久牌组升级、变形和奖励网格各有可区分顺序的原版后继。Astrolabe 的结果来源与 Claws 的预览判据独立核对，普通事件使用同一种选择器时仍只获得本来源的公开信息。 [历史发布证据](../specs/scene-action-schema-20261117/cli-publication-v4.md#求差和证据等级) · [字段与顺序](../specs/scene-action-schema-20261117/cli-observation-fields.md)

- [x] 从正常命令、查询、配置协商与发送路径追到生产者和消费者，列出决策、观察、动作与约束、回执、途中披露、终局及错误。对照协议与源码展开发布条件，记录默认 JSON、紧凑表示与字段裁剪各自的真实行为。诊断信息、私有字段、兼容入口和同义副本均注明处理理由。对实际出口集合与已归类集合求差，保留未解析的生产分支。 [固定发布清单](../specs/scene-action-schema-20261117/cli-publication-v4.md)
- [x] 实际发布入口、协议位置、条件和用途已逐项登记。复用终端及会话测试、真实 CLI 帧、原生检查和本次静态目录，分别注明使用范围。Wiki 与图鉴仅用于解释或发现线索，当前公开帧及其许可来源提供本局事实。 [逐出口证据](../specs/scene-action-schema-20261117/cli-publication-v4.md#逐出口证据)
- [x] 交付各配置的已解释范围、未解析出口、上游漏发／疑似泄漏的线索，对缺席的必需事实或不完整的合法域注明采集影响。用唯一地图动作的实帧和 Winged Boots 的源码入口区分地图拓扑与当步可行目的地。对应来源已补充观察与动作设计。联合保真结论由 014 按发布身份汇合。 [观察存取](schema-012.md) · [动作与转移](schema-013.md) · [桥接审计](schema-011.md) · [联合验收](schema-014.md)

固定 `ee61633` 和当时的审阅工作树各有六十一组零差。已编译的 Roslyn 工具对 325 个位置及 911 条候选写入求差为空。v2 的普通和策略捕获与历史 v1 分开记录。隔离副本删除发布字段或改变已审阅的发布条件会报出差集。 [逐出口证据](../specs/scene-action-schema-20261117/cli-publication-v4.md#逐出口证据) · [历史字段检查](../specs/scene-action-schema-20261117/cli-observation-fields.md#历史字段检查)

Claws 的四候选正常 policy 实帧及独立双模式原生回归分别核对引用、Maul 牌面、附魔继承和查看期间原生状态。v3 战斗牌堆多选对五个实际模型路径逐一审核，Dredge 原生回归已验证相反手牌顺序。商店货架只补消费者侧存取，未增加发布字段。 [Claws 与 v3 证据](schema-011.md#011-select-claws-确认前可查的变形预览) · [商店货架](../specs/scene-action-schema-20261117/cli-observation-fields.md#普通与紧凑模式)

Hidden Gem 单卡、Slippery Bridge 完成页、Sozu 拒绝购买及 Darv/Astrolabe 变形均有普通及紧凑实帧。批次随实际提交出站，随后 `get_state` 保持相同后继及修订。当前三种强制步骤都不能产生上述披露。早期晶球帧中被不透明边框遮住的 126 个像素作为隐私反例，现行消费端不把这批数据投影到观察。修复后的开盘帧确认同格为 `empty` 且无栅格，后续已揭图层实帧验证读回。合法内联存档读入、带保存的成功退出、自动推进 `empty/no_progress` 的实线路径、兜底 `unknown` 可达性、未发布查阅以及窄披露范围外的结果仍在各条目留档。 [现行推进格式](../specs/scene-action-schema-20261117/cli-publication-v4.md#当前-advance-v2) · [执行披露](../specs/scene-action-schema-20261117/cli-publication-v4.md#执行披露) · [外观增量](../specs/scene-action-schema-20261117/cli-publication-v4.md#求差和证据等级)

复用的两模式牌堆样本验证了公开、阻挡与展示排序未证。原生定向检查覆盖隐藏星费牌和 HUD 已显示后归零。Fur Coat 的两模式地图查询与当前决策旗标逐点一致，现行布局与路线可复用。两模式古神图标仅见实际起点，查询和缓存读回一致。非战斗药水复用普通模式十组前后帧和 SMITH 的真实 policy 会话，验证原候选、因果来源、按序开启及提交。 [嵌套字段和旧帧保护](../specs/scene-action-schema-20261117/cli-observation-fields.md#从存取字段回查来源)

玩家数值、离店未买货位分别恢复各自原版记录时点，以不同来源字段发布。两模式原生检查核对真实零值、保存后的原生历史及离店时的 11 个未买条目。旧地图历史的未证数值保留缺席，未证完整的商店略过保留已记录子集。Cauldron 恢复原版药水奖励内容，回合末恢复原版队列等待，两者沿用现有字段。独立运行时身份查询和完整静态目录共享程序集证明，历史样本沿用各自实际 DLL。 [地图历史与存取](../specs/scene-action-schema-20261117/cli-observation-fields.md#地图历史原生记录来源) · [原版 TestMode](../specs/scene-action-schema-20261117/native-audit/test-mode/README.md) · [磁盘 IL 对照](../specs/scene-action-schema-20261117/native-audit/assembly-diff/README.md)

Astrolabe 的 `transform_source` 绑定前景三张牌选择。Darv 直接处理一至三张合格牌时不打开选择窗，共用同一执行披露范围。实帧还覆盖零合格牌及无关事件选项均无批次。Rolling Boulder 的多目标标记随同一运行对象保留在 CPU 侧采集证据，模型观察与公开历史省略，裸原生存档不保留此证据。协议循环搬到 `RunProtocol` 后保留原有回复，日志走 stderr。 [发布与执行归属](../specs/scene-action-schema-20261117/cli-publication-v4.md#执行披露) · [嵌套字段与消费](../specs/scene-action-schema-20261117/cli-observation-fields.md#普通与紧凑模式)

加入决策内战斗引用、执行进度、Architect 当前说话者、耳环动作披露、怪物意图、蜡制及角色变体遗物和普通商店遗物查阅后，固定基点与审定工作树各 74 组发布检查通过。Roslyn 以 351 个生产位置、951 条候选写入双向核对，差集为空。普通商店的检查同时约束原版模态可见门、提示家族、语言缓存和数值说明只读条件。此结果表示已登记的发布来源与代码一致，原版规则的可达性仍由 011 单列。 [历史发布证据](../specs/scene-action-schema-20261117/cli-publication-v4.md#求差和证据等级) · [原版门与存取](../specs/scene-action-schema-20261117/cli-observation-fields.md)

更新后的审阅工作树覆盖 83 组发布条件，352 个生产位置和 962 条候选写入，两套求差均为空。事件警示、持有物品与能力的来源标记以及固定星费降为零都设有能检出错误实现的反例。统计面属于发布源码，原版可达组合的审计仍归 011。 [字段与反例](../specs/scene-action-schema-20261117/cli-observation-fields.md#历史字段检查)

该轮固定基点和审定工作树各有 92 组发布检查，双向差为空。Roslyn 在工作树枚举 374 个生产位置、1,002 条候选字段写入，与审阅表双向差为零。事件按钮查阅、两类完成路径、43 个能力动态字段及诊断计时均已归属。隔离篡改十处字段或门槛时，八个对应条件组均能报出差异。 [字段与反例](../specs/scene-action-schema-20261117/cli-observation-fields.md#历史字段检查)

选牌阶段的发布覆盖原生窗口的指令、丢弃金框、附魔确认与删牌顺序。该阶段在固定基线和审阅工作树各通过 111 组协议检查。470 个生产位置、1,180 条候选字段写入与当时的审阅表双向一致。改变附魔原始上限、徽标、Pael’s Tooth 的来源、手牌升级标题和 COOK 顺序的五个隔离变体均被检查检出。 [字段与反例](../specs/scene-action-schema-20261117/cli-observation-fields.md#历史字段检查)

加入血条警示后，两侧各核对 112 组发布规则。审阅工作树的 475 个生产位置及 1,186 条候选写入双向差为零。分别改动中毒等号、Doom 组合阈值、运行 modifiers 门槛、恢复帧、宠物归属或奖励网格门控，六个隔离变体均在 HEALTH_BAR_CUES 报出差异。来源标记每帧只发送一次，每个实体用自己的警示行表明可用性。[生产者与消费契约](../specs/scene-action-schema-20261117/cli-observation-fields.md)

稳定单人战斗的等待出牌队列加入后，固定基线和审阅树各通过 113 组发布检查。476 个生产位置的 1,187 条候选字段写入与审阅表逐项一致。将队列或执行器的完成门从“成功”改为任意完成，或令恢复帧重新携带稳定意图提示，均可触发对应检查。紧凑模式八个裁剪键可从实际 C# 常量模式提取，改名后会同时报告一个新增与一个消失。 [历史字段检查](../specs/scene-action-schema-20261117/cli-observation-fields.md#历史字段检查)

从入牌组附魔的窗口来源再检查死亡门。原版先处理零张和可自动返回的一张候选，只有随后会进入附魔选择的分支在玩家仍死亡时跳过。发布规则检查从已有的附魔组核对这项执行条件，普通与紧凑实际回执由 Stone 的致死和免死两条短链验证。[选择与后继](../specs/scene-action-schema-20261117/native-audit/selectors/deck-enchant/README.md#玩家死亡或被救回后的附魔选择)

当前 Release 增加终局徽章、仍可见的倒地身体、球与空槽查阅，并声明手牌 X 付款的读数含义。固定及当前两个源码面分别核对了 118 组发布规则，当前 Roslyn 清单为 493 个位置、1,211 个候选字段写入，双向求差为零。该分母覆盖固定 fork 的发布结构与所列条件，原版行为仍由 011 独立追踪。[字段表](../specs/scene-action-schema-20261117/cli-observation-fields.md)

后续 Release `c357da1e…` 的固定基线与审阅树分别核对 125 组规则，字段清单为 522 个位置、1,251 条写入，双向差为零。奖励行的显示文字及封闭卡奖按钮、扣留牌面、持有药水、顶栏 Boss 与假人事件完成页均按各自的可见时点绑定。英文原生局结束后复用相同进程进入中文局，持有槽及药水册均读取当前语言；主动损坏单条可选文案后，仍可按原合法命令继续。260 项关联回归均通过。[字段表](../specs/scene-action-schema-20261117/cli-observation-fields.md) · [来源与例外](../specs/scene-action-schema-20261117/coverage.md)

Release `23a2794e…` 增加假人二档升级回执、稳定地图和待领奖励上的药水查阅。普通和紧凑发布均从实际物件获得查阅内容；资金和槽位等选择条件仍由合法域单独约束。源规则 129 组，Roslyn 530 个位置和 1,261 条候选写入，均与审定清单双向相符。关联检查 269 项通过。[协议字段](../specs/scene-action-schema-20261117/cli-observation-fields.md)

标准 Release `9e4829c0…` 的累计楼层、商店药水及服务消耗状态已接入生产字段清单。固定基点及审阅工作树各核对 133 组规则，Roslyn 的 533 个源码位置、1,264 条候选写入与审定清单双向相符。观察、动作、存取及在线采集的联合回归共 334 项，全部通过，零跳过。[字段及来源](../specs/scene-action-schema-20261117/cli-observation-fields.md) · 服务新旧帧（`tests/schema/parasol-shop.mjs`）

标准 Release `7a5f22a1…` 接入 Darv 魔盒的实际结果批次与发现条件。固定基点及审阅工作树分别核对 135 组发布规则。Roslyn 的 544 个源码位置、1,285 条候选写入与审定清单双向相符。普通及紧凑读回保留结果次序、重复牌与对照牌面，卡牌卷的暂缺与后续恢复分别绑定各自修订。381 项联合回归通过，零跳过。[字段审计](../specs/scene-action-schema-20261117/cli-observation-fields.md) · 真实回执与冷读（`tests/schema/pandora-box.mjs`）
