---
id: schema-013
title: 完善完整动作、合法前缀与转移的 schema 设计
status: done
category: enhancement
triage: ready-for-agent
depends_on: []
---

本文引用的旧 Node 源码和用例可按[历史提交与文件回查方法](../reports/rebuild-evidence.md#node-诊断与历史用例)查阅。

以固定版本 sts2-cli 在受支持普通与紧凑配置中向 RL 发布的 `legal_actions`、选择约束记录 `prompt` 及回执为设计验收基点。`ActionSpace` 与经确认完整、公开发布的动作域按玩家意图归一后双向相等。每个 `CompleteAction` 都要说明当前决策中的执行路由，回执要表达同次执行的真实后继和沿途公开披露。交付必要的类型、约束、前缀规则和反例。 [总规格](../specs/sts2-cli-bridge-20261118.md) · [动作归一](../specs/scene-action-schema-20261117/action-normalization.md) · [动作与回执规则](../specs/scene-action-schema-20261117/reference.md#7-动作合法性与执行)

- [x] **设计可表达性。** 从 CLI 源码、协议、终端消费者和实帧核对各受支持配置的选择条件与参数。对已完整公开的域，逐一证明每个发布意图都能编码，schema 的每个合法动作都映射回发布域，归一后同一意图只有一个编码。用药水的隐式与显式目标、地图目的地与水晶球联合坐标检验条件绑定，用有序手牌及无序网格检验多选，并区分有实质后果的取消、有效空提交及 Skip 替代项。 [CLI 观察和合法域](../vendor/sts2-cli/src/Sts2Headless/AutoSpireObservation.cs) · [动作类型](../specs/scene-action-schema-20261117/schema.d.ts)
- [x] **桥接边界与路由。** 对有公开语义的成员按配置映射或说明，逐类列出来源、联合参数、实例绑定、当前动作的命令路由与披露时点。用宝箱揭示后取弃、单项可跳过奖励及卡牌结算后的待决选择核对。原生裁决复用 011，wiki 和图鉴只用于机制候选或词义。CLI 漏发、已发但执行失败、疑似私有信息和未证实完整的域交回桥接，保留待验记录。旧 v4 的命令和回执只表明当前接线行为。 [桥接审计](schema-011.md)
- [x] **执行与轨迹契约。** 规定动作如何绑定 `before`、`request_id`、当前局及决策内实例。过期、异载荷复用请求 ID 或非法动作均不执行。同 ID 同载荷重试交付原回执或等待原执行，原生效果和后继各只提交一次。已提交且结果无法确认时记录相应失败，避免重复执行。给出推进、嵌套选择、原生胜败、主动弃局和中断各自的回执及训练资格，用一次提交前拒绝和一次提交后故障区分其语义。
- [x] **结算与披露。** CLI 负责按原生费用、触发和 RNG 次序推进。schema 须把其公开的结算结果、新选择及短暂披露归到对应提交，读回时可区分提交前的信息和真实后继。用 Acrobatics 抽后弃牌、宝箱开启后揭示的取弃区分两次选择。强制结算及免费查阅没有独立策略动作或概率。已知 CLI 漏发的选择标注桥接缺口。[CLI 发布清单](schema-016.md)
- [x] **前缀双向推导。** 在已经确认完整的公开域内说明合法完整动作如何编解码，并给出前缀下一项的充要条件。小域可穷举。组合域按候选约束、剩余数量、顺序及可补全条件推导。每个发布动作均有唯一编码，每个有效前缀都有合法补全，下一项无遗漏或伪枝。用重复实例、角色错误、非法联合目标、已完成后追加和过早结束等反例检验边界。 [编码规则](../specs/scene-action-schema-20261117/action-encoding.md)

设计样例由当时的动作前缀探针 `tests/schema/action-prefix.mjs` 检验。发布域完整性、生产路由和回执接线各自需要证据，缺失时保持待验。前缀、路由和转移读写成本另按第二层性能要求核对。 [分层覆盖验收](schema-014.md) · [第二层性能验收](schema-015.md)

固定基点已映射 17 个有限动作名和 3 种提示。四个已捕获实帧上的 21 条合法行用动作绑定器核对当前及过期 revision，覆盖唯一地图行、战斗联合目标和空奖励离开。旧 `skip_select` 与 `select_cards` 的空参数按已证同效归一，新契约仍容纳经证实的独立取消。合成前缀检查通过 192 个选择域及 8,094 个完整动作，新动作 codec 的 6 项检查通过。并行修复短场景验证了宝箱开箱和取弃的决策边界、前置拒绝后的只读回读及 Trial 主动弃局。此基点的普通 `action` 单独更新下一帧；修复发布上的幂等回执见下文，旧 `advance` 步骤只作为列明前后快照的局部证据。 [发布动作与路由](../specs/scene-action-schema-20261117/cli-publication-v4.md#可执行分支和选择约束) · [前缀编码](../specs/scene-action-schema-20261117/action-encoding.md)

## 修复发布配置的落地结果

实现按有限命令、待选牌、商店删牌与休息选项四类构造域，候选序列保留本步实例与原生顺序。原生删牌／SMITH／COOK 在父页公开完整候选和基数。这组无可插入动作的样本用一次带 `indices` 的命令提交。两个发布模式、三种操作的六条真实命令均得到原生后继。禁用的条目保留展示，仍缺参数的旧发布配置标明缺口。编码探针对小域检查前缀与完整动作的双向对应，大域按候选顺序和剩余数判定可补全。[原生参数域](../vendor/sts2-cli/src/Sts2Headless/AutoSpireDeckArguments.cs) · 绑定与路由（`src/schema/cli-actions.mjs`） · 前缀实现（`src/schema/action-codec.mjs`）

独占通道的会话绑定 `before` 与 `request_id`。同 ID 同载荷只有一次真实写入，异载荷、过期及不合法动作在发送前拒绝。发送后丢失响应则封存会话，记录结果未确认。正常出牌、Discovery 进入选牌、离开奖励、胜负、主动弃局均有实际原生响应。[执行接线与证据](bridge-010.md) · 真实 CLI 检查（`tests/schema/cli-session-native.mjs`）

转移绑定这次动作实际产生的公开决策。`advance` v2 按顺序借用起点与后继并排除实质策略选择。可以核实的临时披露随原生步骤或普通提交一起保存，发布覆盖程度记在 `evidence.disclosures`。[v2 验收](bridge-008.md)

当前 card_select 发布 `autospire-selection-order-v3`。最多选一张时，两种界面均无先后差异。战斗牌堆的真实多选保留完整提交顺序。18 个外部调用中，五类可以选多张。Dredge 的真实运行把同三张牌按正反两种顺序送进不同手牌位置，两个动作各有唯一可执行编码。其余网格的等价性按各自来源查。旧 v2 网格多选的采集记录可保留原来发布的域，并明确记录未提供真实有序域的风险。[原版选择器](../specs/scene-action-schema-20261117/native-audit/selectors/README.md) · 前缀与路由（`tests/schema/cli-actions.mjs`）

当前发布的 `card_cmd_preview_single_combat_v1` 记录一部分原生单牌战斗预览。Hidden Gem 的普通和紧凑实帧回读得到同一张 Drain Power 牌面及 Replay 2。该 `card_result` 只写入所属提交的 `ExecutionFacts.disclosures`，并保留请求及前后原生 revision。两种模式的 `get_state` 都只返回后继决策。已有生产者只在稳定战斗的真实出牌时捕获这些牌面。将牌面附到旅行、结束回合或自动步骤会破坏动作归属。此来源标为 `partial`，缺包标为 `not_provided`。Acrobatics 弃牌候选和宝箱揭示后的取弃仍属于各自的后继合法域。临时对白及其他未覆盖来源继续保留在桥接审计中。[原生披露生产者](../vendor/sts2-cli/src/Sts2Headless/AutoSpireCardDisclosures.cs) · 会话与回读检验（`tests/schema/cli-session.mjs`）

### 打开选择后可以用药

父页是否保留单独的打开动作取决于当步药带权限。SMITH、COOK 或商店删牌公开 `card_argument.submission="open_selection"` 时，只编码无牌参数的父选择；读到实际子页后，可提交当步药水或选牌。普通商店和紧凑锻造的完整链均经 `createCliSession` 验证，打开、喝水果汁、弃药、最后选牌的四次提交各自绑定真实命令和后继。末步分别收费移除一张及锻造后回地图。没有可插入动作的既有场景仍使用一次带牌参数的提交。[动作边界](../specs/scene-action-schema-20261117/action-normalization.md) · 编解码（`tests/schema/cli-actions.mjs`）

商店购买受 Sozu 禁止时，`merchant_purchase_failure` 只可归属直接购买同一上架药水且返回同一商店货物的执行。玩家可继续购买其他商品或离店。禁止获取与药带空间不足有不同反馈，不能据类型构造尚未发布的随机对白。后继可查询，旧反馈只从对应历史项读取。真实回执及反例（`tests/schema/cli-session.mjs`）

### Darv 的星盘

原生按永久牌组的既有顺序找出非任务且可变形的牌。超过三张时，`select_cards` 允许按任意顺序提交三张不同实例。1–3 张时，`choose_option` 直接完成变形并回到地图，动作域中没有中间选牌。每对原牌及实际替换牌只进入结算动作的历史。真实顺序 `4,0,2` 给出 Anger → Pact’s End+、Bash → Battle Trance+、Defend → Feel No Pain+。同一组候选倒序有独立编码。零张、同场景另选遗物、重复查询和界面容量缺少依据均无配对。独立附魔图标仍缺少专门的披露字段。普通与紧凑模式都通过会话、动作编解码及历史读回。[原生显示门](../vendor/sts2-cli/src/Sts2Headless/AutoSpireAstrolabeDisclosure.cs) · 完整回执和存取（`tests/schema/astrolabe.mjs`）

Whispering Earring 的公开台词归属于实际进场的普通动作或对应自动步骤。自动步只持有其后继一次，台词和按幕进度均只记录在所属执行回执。重复提交不重复记账，重复查阅不重发。Architect 的继续选项属于当前模型动作域，点击后才可取得下一行和说话者。直属与自动回执（`tests/schema/native-dialogue.mjs`） · 分幕进度（`tests/schema/native-progress.mjs`）

事件直接完成页随实际提交的选项或强制步骤回执落到历史。Sunken Treasury 两个箱子的结果页互异，把原披露移到另一同层地图后继也会因原生修订不符被检出。Self Help Book 拆为打开选择器、提交实际牌两次决策，后一次的回执才能携带附魔后的正文。Sharp 2 经双模式实际提交。Nimble、Swift 的分支配对来自固定原版调用。执行绑定与实帧（`tests/schema/event-completions.mjs`）

COOK 两种相反的提交均可执行并留下相应的地图删牌顺序。Pael’s Tooth 仅在本步受验证的来源上按定义排序，仍容纳同定义不同附魔实例的先后。真实 6 选 5 的动作域由 10 条规范动作构成。枚举对照验证每个有效前缀均可完成。父条目声明独立开窗但动作域却要求附牌参数的矛盾快照也会被识别。[动作语义](../specs/scene-action-schema-20261117/action-normalization.md) · 编码器（`tests/schema/action-codec.mjs`） · 实帧绑定（`tests/schema/choose-one-actions.mjs`）
