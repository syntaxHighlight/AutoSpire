---
id: schema-011
title: 从游戏规则与已报问题审计 sts2-cli 的读出
status: cancelled
category: enhancement
triage: needs-triage
depends_on: []
---

本文引用的旧 Node 源码和用例可按[历史提交与文件回查方法](../reports/rebuild-evidence.md#node-诊断与历史用例)查阅。

**已取消全游戏穷举交付 · 2026-11-19。** 原工单目标是在 build `24724944` 的单人常规局、无运行 modifiers、A0–A10 范围内枚举所有原生入口、可达规则和例外，并逐项与 CLI 求差。训练范围已收敛至所选配置的稳定决策采集，旧验收条件由定向核验取代。已有来源、反例、回归和未证范围留作参考。此前暂停的全游戏运行目标仍保持暂停。[总规格](../specs/sts2-cli-bridge-20261118.md) · [定向核验口径](../specs/scene-action-schema-20261117/coverage.md#从原生入口推导覆盖范围)

后续只在具体问题影响所选配置的公开策略输入、实质动作及路由、真实后继或奖励、或实测吞吐时，复用这里的原版材料定位受影响路径。既有上游报告、联调和发布证据仍可独立使用。[上游 #103 的报告和维护者复现](https://github.com/wuhao21/sts2-cli/issues/103) · [本地决策链与回归证据](bridge-010.md) · [CLI 发布清单](schema-016.md)

从 299 个注册遗物的实际稀有度 getter 和八个古神的候选生成链，追到 102 件 Ancient 遗物的取得条件。101 件有普通单人取得路径，Massive Scroll 的两条正常入口均要求多人。Darv 的潘多拉魔盒即使带有“将来揭晓”的风味说明，仍在有机会抽中的真实候选组中。其余 197 件已追到普通抽取、商店、起始、替换、事件、后备或旧档恢复入口。299 件中共有 297 件有普通单人条件取得路径，另有多人专属的 Massive Scroll 和旧档专用的 Deprecated Relic。五件可从普通奖励袋取得的遗物被商店过滤；Lantern Key 可以强制触发自然抽取关闭的事件。本次取得来源的记录不含逐件持有效果。[非 Ancient 取得条件](../specs/scene-action-schema-20261117/native-audit/pool-roots/relic-acquisition/non-ancient/README.md) · [逐件取得来源](../specs/scene-action-schema-20261117/native-audit/pool-roots/relic-acquisition/README.md) · [潘多拉魔盒结果页](../specs/scene-action-schema-20261117/native-audit/card-previews/pandora/README.md)

下列历史记录保留原生来源、预期公开语义、CLI 差异及可复算的集合，也保留跨场景反例、局部已证范围和未证条件。

## 预览与预排动作的覆盖边界

原版入堆预览有 70 个直接调用点。按调用和批内的真实顺序取成功结果所指的本地卡，可以解释两条原先缺失的动作历史。普通协议中 Overclock 先展示 Soot、再展示 Burn。紧凑协议中 Dirge 连续三张 Soul，不能按牌种去重。从最终手牌或目标牌堆无法重建这两条历史。默认采集只接入已提交出牌期间、实际战斗牌堆和已证可读的展示。选择器随后恢复、其他布局及战后永久牌组各有独立公开条件。[原版调用点与反例](../specs/scene-action-schema-20261117/native-audit/card-previews/pile/README.md) · 回执验收（`tests/schema/card-preview-disclosures.mjs`）

Stone Cracker 在地图旅行中会从实际抽牌堆选取并升级至多两张牌，随后调用批量预览。地图过场在进房前已进入遮蔽，其他进房效果还能延迟恢复。默认发布保持这次选牌未知。原生调用、顺序、随机流及最终升级只作为来源证据。另一个规则边界是 Survivor 触发的弃牌会取消预排的 Defend。同样的两张牌，预排和等候可分别结算为 8 和 13 格挡。串行策略省略 Defend 也可得到前一种后继，因而尚未证明存在只能预排才可抵达的稳定状态。[入场预览](../specs/scene-action-schema-20261117/native-audit/card-previews/direct/README.md) · [自然开局与预排规则](../specs/scene-action-schema-20261117/native-audit/rule-ledger/queue-timing/README.md)

## 档案开局与稳定战斗意图

`native_profile` 从隔离档案取得命名角色、进阶偏好与上限、解锁池和已发现幕。成功开局才安装新局的档案实例。原生在战斗胜利后可改动该实例；下次开局从进程初始档案重新派生。固定原版上，五种档案条件各比较 32 个种子，三幕身份和随机状态全部相同。三组生成对照还覆盖首局遭遇前缀、Neow 与 A10 第二 Boss。同种子同坐标的首个问号在零完成局时进入 Byrdonis Nest 且不消耗问号随机数，一完成局时进入 Fuzzy Wurm Crawler 并消耗一次。[角色与进阶](../specs/scene-action-schema-20261117/native-audit/run-generation/profile-start/README.md) · [房间生成](../specs/scene-action-schema-20261117/native-audit/run-generation/profile-acts/README.md) · [问号](../specs/scene-action-schema-20261117/native-audit/run-generation/profile-discovery/README.md)

普通和紧凑协议都验证了四类短开局的真实出口。A4 铁甲进入 Neow 时为 64/80 HP，无 Neow 时从 80/80 HP 的地图开始。固定首场使用攻击药水时，两份档案的候选随解锁池改变，与独立的原版生成结果一致。禁止锁定角色的复用请求保留原终局，后继合法复用成功。随机角色按钮及教程拦截尚待覆盖。协议检查（`tests/schema/profile-start.mjs`）

稳定单人战斗读取原生单个意图图标的本地化标题与说明，按当步敌人和图标位置保存。明确无提示与尚无可靠读出分开表示。固定程序的 15 个具体意图类已追到查阅入口；两种协议各取五个真实战斗帧验证了并列图标、多击、死亡打击、状态牌与强减益。未见的叠层窗口不从静态目录补文。[原生意图规则](../specs/scene-action-schema-20261117/native-audit/intent-readout/README.md) · 当步模型读回（`tests/schema/intent-readout.mjs`）

## 暂停菜单可查的四册

固定 release 的总入口要求档案中至少完成一局。四册各自再判断角色或幕、解锁、发现以及胜场。卡牌格的遮蔽与可点击详情分别取证，原版 594 张入册卡合计有 604 个分类位置。药水册有 64 个位置，另两个注册药水未进入该册。遗物的古神子组与面板使用各自的公开条件。怪物册区分怪物胜场与遭遇胜场，Test Subject 的已显示名字随计数变化，未揭晓时仍只出现通用占位。[入口](../specs/scene-action-schema-20261117/native-audit/compendium/entry/README.md) · [牌库](../specs/scene-action-schema-20261117/native-audit/compendium/cards/README.md) · [遗物与药水](../specs/scene-action-schema-20261117/native-audit/compendium/inventory/README.md) · [怪物](../specs/scene-action-schema-20261117/native-audit/compendium/bestiary/README.md)

当前 CLI 可从显式提供的进度副本建立隔离档案。原生分册与读取版本均取这份档案的实际状态。进度副本装载、查询和提交已在一条短链上联合验收。固定空档独立可用。终局的画面挂载时点、瞬时模态阻挡、部分原生提示与怪物招式仍缺充分读出。八个相关 UI 类型已在规则总账指向本项，仍保留开放状态。[源总账](../specs/scene-action-schema-20261117/native-audit/rule-ledger/RULES.md) · [当前采集与读回](schema-015.md#图鉴查询和真实提交的联合短测)

## 固定 build 的来源核实

根场景的 79 条静态实例边已追到 52 个子场景。该次递归读取的 78 个场景和未纳入这批递归的 959 个场景分别登记。选牌目录随后补读七个屏幕、三个依赖，累计 88 个不同场景。运行时打开的遗物详情与牌堆是静态依赖以外的入口。选择器专项逐项核对 29 个方法、210 个直接引用和 122 个外部选取调用的参数。场景成员与选择器成员的双向差均为空。这些分母分别说明来源身份，实际局内激活和动态后继的证据范围另存。[场景依赖](../specs/scene-action-schema-20261117/native-audit/scene-closure/README.md) · [选择器专项](../specs/scene-action-schema-20261117/native-audit/selectors/README.md)

历史检查为已提取的注册、Hook、override、选择器与预览调用、场景及绑定登记了稳定身份、规则和状态，并在固定原版做过双向差分。缺失项、无来源项和改变判定可独立检出。未解释的动态激活、可查时点和实际后继保留在原来的证据范围内。

总账登记 6,247 条成员，含 57 个原生规则入口。1,682 条已有局部规则解释，27 条有不可达依据，86 条超出范围，4,452 条仍待解释。各类成员粒度不同，计数仅表示已登记来源的审计进度。225 处幕池引用已按完整 IL 位置区分候选、开房、布景、存档与图鉴。71 个注册表／反射消费点均已给出实际用途和固定范围内的调用条件。普通继续局的地图笔迹解码不读取模型 ID，显式载入回放文件会读。[集合用途](../specs/scene-action-schema-20261117/native-audit/pool-roots/registry-collections/README.md) · [身份与动态入口](../specs/scene-action-schema-20261117/native-audit/pool-roots/registry-identity/README.md) · [规则总账](../specs/scene-action-schema-20261117/native-audit/rule-ledger/RULES.md)

98 个遭遇和 126 个怪物已与固定原版逐身份对齐。87 个实战各自的开场构成有来源，其中两场事件战不在原生图鉴的遭遇目录中。208 个成员虽已确定入口或初始成员关系，战中行为和其它公开属性继续开放。五套打击、防御的取得、局部实现及消费链已核对到异步结算，六个战后奖励 Hook 的 8 个调用、24 个覆盖也都有具体来源。[遭遇与怪物](../specs/scene-action-schema-20261117/native-audit/run-generation/encounter-members/README.md) · [打击与防御](../specs/scene-action-schema-20261117/native-audit/action-permissions/card-targets/README.md#五套起始牌组中的打击与防御) · [奖励](../specs/scene-action-schema-20261117/native-audit/rule-ledger/rewards/README.md)

210 个选择器直接调用位置均已归类，204 个有局部解释，6 个限于多人、测试、AutoSlayer 或运行 modifier。它们包括 82 个辅助调用、5 个内部转发，以及指向实际游戏效果的外部位置。原版候选、是否可以选零张、顺序是否影响后继、可读标题和恢复行为按调用点分别记录。普通与紧凑发布的局部验证另存；这一分母不含全部公开信息。[选择器索引](../specs/scene-action-schema-20261117/native-audit/selectors/README.md) · [永久删牌](../specs/scene-action-schema-20261117/native-audit/selectors/deck-removal/README.md) · [附魔](../specs/scene-action-schema-20261117/native-audit/selectors/deck-enchant/README.md) · [专用手牌](../specs/scene-action-schema-20261117/native-audit/selectors/hand-discard-upgrade/README.md)

三份原生定向记录验证了这个局部修复。Trial 普通模式提交 `3,0` 后，玩家离开该点才可查到 Anger、Strike 的升级记录。Yummy Cookie 紧凑模式提交 `4,2,0,3`，随后可查到 Bludgeon、Bash、Strike、Anger。Morphic Grove 的四张候选中提交 `3,0`，事件随机流推进两次，原生历史记为 Finesse → The Bomb 和 Bash → Fight Me，最终牌组吻合。观察层能读回已公开的升级历史，并在第三个事件只读回当时实际发布的内容。该事件的原生变形配对仅用于核查。三个用例均通过定向房间进入，各自的常规局入口由上表的原游戏来源说明。[原生升级检查](../vendor/sts2-cli/tests/Operations.Checks/NativeSelectionOrderChecks.cs) · [原生变形检查](../vendor/sts2-cli/tests/Operations.Checks/NativeMorphicGroveTransformChecks.cs) · 动作与归档读回（`tests/schema/choose-one-actions.mjs`）

Room Full of Cheese 的奖励网格另有同样的动作遗漏。原版从八张候选中选二，逐张按序入组。修复后定向事件提交 `1,0`，实际牌组和 CLI 公开牌组末尾均为 Setup Strike、Cinder。冷读保留父选项和该次选牌两步。此用例直接验证牌组次序；离开旧格后可查的获牌记录由原版写入与地图查阅来源独立核实。Sea Glass 也使用此网格，允许选择零张直至实际候选总数。[原生奖励网格](../specs/scene-action-schema-20261117/native-audit/selectors/README.md#奖励网格的三个直接调用) · [Gorge 定向检查](../vendor/sts2-cli/tests/Operations.Checks/NativeRewardGridOrderChecks.cs)

148 个公共 Hook 已分类监听者来源、迭代顺序和重验时机，共追到 949 个模型覆盖，含经私有方法调用的 38 个伤害覆盖。权限专项已进一步解释 21 个 Hook、22 个虚槽、57 个具体覆盖和 26 个直接调用者的返回值如何改变游戏后继。[权限调用与组合](../specs/scene-action-schema-20261117/native-audit/action-permissions/callers/README.md) · [激活边界](../specs/scene-action-schema-20261117/native-audit/rule-ledger/activation/README.md)

`011-REWARD-COMBINATION` 是一个可以从实现推到合法动作的例子。玩家同时持有 Prayer Wheel 与 Driftwood 时，前者为普通怪物战后追加卡奖，后者在随后的 Hook 阶段遍历修改后的奖励列表，允许新增卡奖重掷。生成的卡奖页有 REROLL，实际重掷会替换候选并消耗权限。只查看原始奖励列表会漏掉这个动作。[规则与原生位置](../specs/scene-action-schema-20261117/native-audit/rule-ledger/RULES.md)

603 个注册卡牌类型与 596 个 `ModelDb.AllCards` 成员有不同用途。五个角色的开局共含 19 种牌，按解锁和单人条件分析，400 张角色牌可进入普通商店或卡奖候选、53 张无色牌可进入无色商店。Trash Heap 的十张旧牌则沿独立固定数组供给。固定原版下实际选择 Grab Random Junk 后，永久牌组新增 Rebound 且获得 100 金币。定向设置只负责进入事件；开幕候选、原生门槛、事件随机和取得后继分别取证。Battleworn Dummy 又给出相反方向的例子。三处遭遇引用用于缩放选项中的生命值，真正开战另有提交点。[逐牌来源与证据](../specs/scene-action-schema-20261117/native-audit/run-generation/card-sources/README.md) · [逐个幕池引用的用途](../specs/scene-action-schema-20261117/native-audit/run-generation/pool-sites/README.md)

可复验的原版注册、幕池、PCK 和参考包集合差见[提取入口及结果](../specs/scene-action-schema-20261117/native-audit/README.md)。已固定原版、patched 与参考包身份，登记 1,660 个模型、148 个 Hook、210 个选择器直接调用点和四幕显式池。证据覆盖原版与 CLI 之间的来源身份和部分规则族。该历史检查未闭合动态可达性、实际生效的 override、组合效果和所有查询的公开条件。

`011-START-01` 原版 `StartRunLobby.BeginRunLocally` 用种子派生 `act_selection`，再按 `ActModel.GetRandomList` 与局档解锁、发现进度选幕。相同角色与种子在不同档案条件下可有不同首幕，已解锁且首次发现的 Underdocks 是反例。基线 `ee61633` 的 `StartRun` 使用 `UnlockState.all` 和 `GetDefaultList()`，常规新局只到 Overgrowth。55 次基线开局均不能证明第二首幕可达。相关档案条件及旧 seed 重现策略随新局配置留存。[CLI 新局](../vendor/sts2-cli/src/Sts2Headless/RunSimulator.cs)

### 011-START-01 实施与验证

`start_run.act_pool` 省略时使用 `legacy_default`，同种子保留历史默认幕池。`standard_unlocked` 通过原版 `act_selection` RNG 和 `ActModel.GetRandomList` 选幕，对应全解锁、全发现的配置。首发现保底及解锁生效顺序取决于原版档案，仍由来源清单核对。读档继续使用存档中的幕序列。 [CLI 新局](../vendor/sts2-cli/src/Sts2Headless/RunSimulator.cs)

Ironclad A0 的固定种子 `ADVANCE-PROBE` 通过正常 JSON 行入口验证。省略幕池和显式旧幕池得到相同开局，首幕 Overgrowth，Boss 为 `CEREMONIAL_BEAST_BOSS`。新幕池在两次独立进程中均为 Underdocks，Boss 为 `SOUL_FYSH_BOSS`，首个决策一致。无效配置的拒绝保留 `get_state` 的原决策及 revision。 [CLI 对照](../vendor/sts2-cli/tests/test_run_protocol.py)

`011-QUEUE-01` 原版单人战斗可在上一动作仍执行时提交后续出牌。`NPlayerHand.CanPlayCards` 按战斗、叠层、交互模式和本玩家权限检查，未要求 `ActionExecutor` 空闲。`TryManualPlay → RequestEnqueue` 将牌送入有序队列并显示队列牌面，`PlayCardAction.ExecuteAction` 到执行时重新检查手牌、费用和目标。反例是在同一份剩余能量下连续排入两张牌，第二张到执行时可能失去可打条件；原生选牌暂停还可取消已排入的后续牌。拖牌阶段的取消和队列对未执行项的取消有不同的执行证据。当前 CLI 单写会话在稳定后继或子选择处才接受下一条普通命令，无法发布这个排队窗口。单人稳定决策采集须标明配置，不能将这些局外推为原版全部输入时机。[覆盖判定](../specs/scene-action-schema-20261117/coverage.md) · [原生动作边界](../vendor/sts2-cli/src/Sts2Headless/Runtime/RunSimulator.ExecutionBoundary.cs)

对 RL 的影响可在固定原版分成两种情况。未升级 True Grit 结算时可从实际手牌中随机消耗已排队的下一张 B。B 此前只从手牌显示移入队列，真正执行时 `PlayCardAction.ExecuteAction` 复查已不在手，直接返回，未扣资源。这个稳定后继可由串行执行 True Grit 获得。Headbutt 的弃牌选择还提供了保留队列的对照。`FromCombatPile` 使用 `PlayerChoiceOptions.None`，玩家待选期间队首暂停。若敌人存活、弃牌有两个选择、后续牌 B 的目标和费用仍合法，串行执行 Headbutt、选择同一张弃牌、再打 B 可以复现这个结算。另一种情况是 Hidden Gem 先等待施法，再随机选中实际牌并显示预览。原版可在披露前决定排入 B，稳定策略则在得到 A 的回执后才决定是否打 B。即使 B 在两种时机都成功，决策可见的信息与行为概率仍有差别。这些规则证实两种策略的输入时机有别；是否存在只有排队才能抵达的稳定局面仍待证明。依据为原版 `TrueGrit.OnPlay`、`HiddenGem.OnPlay`、`NCardPlayQueue.OnLocalCardPlayed` 和 `PlayCardAction.ExecuteAction`。

`011-DISCLOSE-01` 固定 DLL 的 `CardCmd.Preview`、`PreviewCardPileAdd` 与 `PreviewInternal` 分别有 13、70、4 个直接 IL 调用点。这些是独立核查的入口。Hidden Gem 打出后先由原生 RNG 从抽牌堆选择合格牌，再修改重放次数并预览被选中的那张牌。普通游戏受所属玩家、牌堆、战斗是否结束及同时预览数上限等条件约束；TestMode 在展示入口提前退出。模型的回执可以接收真正显示的卡面，绝不提早得到 RNG 候选或隐藏牌序。Drain Power 的随机升级与预览，以及 Scrape 先抽后弃，是只看两个决策端点不足以复原公开顺序的反例。当前 CLI 尚无完整有序披露生产者。[执行语义](../specs/scene-action-schema-20261117/reference.md#7-动作合法性与执行)

- 桥接在稳定战斗决策的 `play_card` 执行期间捕获已核实的单牌 `CardCmd.Preview` 入口。它只记录符合本地所有者、实际战斗牌区、非结束阶段、无待决叠层、可用布局和容量约束的牌面。原生调用已经确定选中对象并完成相应变更，卡面当场从脱离的副本生成，省略原生引用、牌区、位置和其余候选。普通出牌成功响应的顶层 `disclosures` 可携带 `card_cmd_preview_single_combat_v1` 子范围。缓存决策和 `get_state` 无旧披露，拒绝及未确认操作不携带可信披露。本范围只适配该稳定战斗入口，其他动作路径、批量预览、对白及 Scrape 等仍属部分覆盖缺口。 [原生入口和回执](../vendor/sts2-cli/src/Sts2Headless/AutoSpireCardDisclosures.cs) · [逐步回执](../vendor/sts2-cli/src/Sts2Headless/AutoSpireAutomaticAdvance.cs)
- 固定 build 的容量审计沿原生 preview 容器的 getter 查找可增加子项的实际调用。单牌、列表、入堆列表和可限量的升级调用占用本局保守累计上界。直接写容器且缺可证明占用数的路径把上界置满。原生在 50 个子项时还能显示一张。累计上界达到 51 后，本局后续披露缺席。当前没有已证清空全部相关容器的边界，累计值不按 headless 时钟减少，因此可能省略本来已经能够看到的牌。缺少字段或空的消费端披露数组均不能证明没有原生内容。
- `Observation.Checks card_disclosures` 验证双 Nibbit 的 Hidden Gem 发布一张带 Replay 2 的实际牌面，Drain Power 依原生升级顺序发布两张。回归覆盖未提交时缺席、查询不重发、拒绝不归属、牌堆无关副本、非本地玩家、无公开布局、战斗结束、未适配列表只占容量以及跨命令饱和抑制。重复构造时原生预览值、RNG、HP、能量和牌序保持一致。默认与 policy v1 的真实 JSON 行也各完成一次 Hidden Gem。自动推进的三种强制命令均无法触发单牌战斗预览。将这样的披露附到地图旅行是一个来源不成立的反例。局部投影探针在 .NET 9.0.20 arm64 预热 200 次并测五批各 2,000 次，空捕获作用域中位数为 0.034 µs 和 72 B，单张牌面构造为 20.306 µs 和 17,350 B。开局 Harmony 安装、完整动作耗时、IPC 和完整局吞吐未单独测量。 [原生回归](../vendor/sts2-cli/tests/Observation.Checks/NativeCombatObservationChecks.cs)

`011-INSPECT-PILE` 固定版 `NCombatCardPile.OnRelease` 对可用的非空牌堆打开 `NCardPileScreen`。其 `OnPileContentsChanged` 给 Draw 使用展示排序，Discard/Exhaust 交给网格时保留原有顺序。选牌且未 peek 时按钮受 `NCombatUi.Enable` 禁用。单人打开／关闭 capstone 可调用 Pause/Unpause，实际暂停点由原生 `WaitForUnpause` 决定。可查窗口、牌面集合、展示顺序和真实抽牌顺序应分别判断。

### 011-SELECT-CHOOSE-A-CARD 跳过权限

固定原版 `CardSelectCmd.FromChooseACardScreen` 的 13 个直接 IL 调用点都传常量。Abundance（`IL_00dc`）、Toolbox（`IL_00b5`）和 Knowledge Demon 的 `ChooseCurse`（`IL_0096`）传 `false`。Hefty Tablet、Lead Paperweight、Massive Scroll、Attack Potion、Colorless Potion、Power Potion、Skill Potion、Discovery、Quasar 和 Splash 传 `true`。原版本地 UI 把该值传给 `NChooseACardSelectionScreen.ShowScreen`。`false` 时跳过按钮禁用并隐藏，点击牌面提交一张。原版两个自动化 selector 分支一律传 `0..1`，旧 CLI 因此误将必选场景发布为可空选。 [原版调用点索引](../specs/scene-action-schema-20261117/native-audit/rule-ledger/members.tsv)

桥接随原生调用捕获 `canSkip`，必选发布 `1..1` 且禁止取消，只有一个候选时也等待提交。旧版选择字段与标准 prompt 使用同一参数域。空 `select_cards` 和旧 `skip_select` 在必选页都于原生继续前被拒绝。可跳过场景仍发布 `0..1`，两个旧入口继续接受空选，规范动作使用同一个空提交。 [参数捕获](../vendor/sts2-cli/src/Sts2Headless/AutoSpireCompatibility.cs) · [选择请求](../vendor/sts2-cli/src/Sts2Headless/Simulation/RunSimulator.CardSelector.cs)

在 .NET 9.0.20 上，`Observation.Checks choose_a_card` 从真实战斗打出 Abundance 和 Discovery，验证完整与 policy prompt、两个旧入口、拒绝后候选不变及原生单候选手动提交。实际选中的 Abundance 升级牌进入手牌。Toolbox 和 Knowledge Demon 的权限来自固定原版 IL 核对。原生 SMITH 和两类原生选择顺序检查通过，JS 动作与 CLI 绑定的 18 项检查通过。 [原生回归](../vendor/sts2-cli/tests/Observation.Checks/NativeCombatObservationChecks.cs) · 编解码回归（`tests/schema/cli-actions.mjs`）

### 011-SELECT-DECK-ENCHANT 附魔页的空提交权限

固定原版的 Kifuda（`AfterObtained` 调用点 `IL_005d`）和 Gnarled Hammer（`IL_0071`）都用 `MinSelect=0`、`Cancelable=false` 进入 `CardSelectCmd.FromDeckForEnchantment`。终端重载在候选数不超过原始最小值时直接返回，两个遗物的零候选因此直接完成。非空候选会打开 `NDeckEnchantSelectScreen`，其 `ConfirmSelection` 只有选中至少一张时才能提交，唯一能返回空集合的页级关闭按钮由 `Cancelable` 控制。 [原版调用点索引](../specs/scene-action-schema-20261117/native-audit/rule-ledger/members.tsv)

桥接仅在这个原生附魔提供者实际提交非空候选且页面不可取消时将最小选择数从 0 调整为 1。旧版决策和标准选择约束共用该请求，单候选仍等待玩家操作，`skip_select` 与空 `select_cards` 均在原生继续前被拒绝。零候选沿用原生直接完成，有关闭按钮的附魔页仍可提交空集合。 [原生上下文](../vendor/sts2-cli/src/Sts2Headless/AutoSpireCompatibility.cs) · [选择请求](../vendor/sts2-cli/src/Sts2Headless/Simulation/RunSimulator.CardSelector.cs)

`Operations.Checks enchant_selection` 在 .NET 9.0.20 上用真实遗物获得操作复现修前 Gnarled Hammer 的单候选范围 `0..3`。修后 Hammer 的单候选与 Kifuda 的三个候选均发布 `1..3`，两种空输入均被拒绝，随后选中的卡分别获得 Sharp 和 Adroit。另验证 Hammer 无可附魔攻击牌时直接完成，以及启用原生附魔页关闭按钮时允许空提交。`Observation.Checks choose_a_card` 和 `Operations.Checks selection_order_grid` 回归通过。 [附魔回归](../vendor/sts2-cli/tests/Operations.Checks/NativeEnchantSelectionChecks.cs)

### 011-SELECT-DRAW-GRID 抽牌堆待选网格

原版 `NCombatPileCardSelectScreen.UpdatePileContents` 仅在 Draw 选择页采用 `RarityAscending` 和 `AlphabetAscending`，`NCardGrid.SetCards` 再按模型 ID 断开并列。这里的稀有度把 Status、Curse、Event、Quest、Token 排在 Ancient 后，标题使用原版 locale 的文化比较，包含升级后缀。免费查阅抽牌堆的 `NCardPileScreen` 走另一套规则，按稀有度枚举值和定义 ID 排序。原生测试选择器把 Draw 候选按稀有度枚举和 ID 排列，不能直接当作待选网格的显示顺序。

当前桥接只在该本地 Draw 待选网格建立请求时按原生展示规则排列一次。完整排列可证明时发布 `candidate_display_order_known=true`。标题不可用或比较键并列时标为 false，并列通过与抽取位置无关的 opaque 引用分配索引。旧终端的 `cards[i]`、`prompt.candidates[i]` 和执行都用同一实例。原生自动完成路径不进入请求排序，显式多选按传入索引次序把实例交给原生消费者。Foregone Conclusion 和 Stratagem 都可依次把返回实例移入手牌。 [原生网格与索引绑定](../vendor/sts2-cli/src/Sts2Headless/Headless/Compatibility/CombatPileChoice.cs) · [发布规则](../specs/scene-action-schema-20261117/cli-observation-fields.md#抽牌堆选择网格)

`Observation.Checks draw_selection` 与 `draw_selection_zh` 用 Droplet of Precognition 的实际 Draw 选择验证默认和 policy 投影。两种语言都把 Doubt 排到 Distraction 前，Defend 与 Strike 随原版文化切换顺序。给两张 Doubt 制造相反的隐藏相对位置仍只得到安全索引和未证标记，原生抽牌顺序不变。另验证反向显式多选的实际实例返回顺序及自动选择路径。真实 policy JSON 行连续使用两次药水，经 JS 读取未证与已知顺序后分别提交 Doubt 与 Distraction，后继手牌均出现对应实例。 [原生回归](../vendor/sts2-cli/tests/Observation.Checks/NativeCombatObservationChecks.cs)

### 011-CARD-REPLAY 稳定战斗牌面

固定原版的 `NCard.UpdateVisuals` 从 `GetDescriptionForPile` 构造普通可见牌面。`CombatStateTracker` 响应 `ReplayCountChanged`，延期一帧通知 `NPlayerHand.OnCombatStateChanged` 重刷手牌。`NHandCardHolder` 对同一牌事件的直接回调负责闪光。稳定战斗可免费打开的抽牌、弃牌和消耗面板用 `NCardGrid` 创建默认 Visible 的卡面。牌面追加的 Replay 行以及牌本身的动态悬浮信息仅在 `GetEnchantedReplayCount()>0` 时出现。该值读取牌实例与附魔，原版 Glam 已使用后不再增加，Spiral 仍增加。真实结算另行加上首次出牌并经 `Hook.ModifyCardPlayCount`，因此牌面数字只描述额外次数。

现行 `autospire.cards[].replay_count` 只在无待决选择的稳定 `combat_play` 检查己方实际手牌、抽牌、弃牌和消耗实例。正整数为当前牌面显示数字，显式 null 表示该已核实牌面没有 Replay 行。选择叠层和其他牌区缺该字段。当步引用和实际隐藏抽取位置仍各自独立。此前的预览披露继续只归属当次回执，当前公开 Replay 可在稳定后继和 `get_state` 持续读取。 [牌面投影](../vendor/sts2-cli/src/Sts2Headless/AutoSpireObservation.cs)

`.NET 9.0.20` 的原生 `card_disclosures` 测试复用 Hidden Gem 选出的 Drain Power，核对真实 Replay 2、相同候选引用和原生抽取顺序。在其它已证牌区继续得到相同 Replay，移至 Play 后该字段缺席，Spiral 的牌面证明使用了附魔读取。真实 Abundance 选择验证叠层不发布既有手牌 Replay。默认和 policy 的 JSON 行验证同一原生结果，旧披露在缓存查询中缺席而稳定牌面的数值仍在。叠层内可查时间、其他牌区和任意牌面完整文字仍未被此项证明。 [原生回归](../vendor/sts2-cli/tests/Observation.Checks/NativeCombatObservationChecks.cs)

### 011-SELECT-CLAWS 确认前可查的变形预览

固定原版 `Claws.AfterObtained` 在 `IL_005f` 将 `<AfterObtained>b__6_1` 传给 `FromDeckForTransformation`。该委托只为一张原牌创建 `forPreview: true` 的 detached Maul，保留原本升级并复制与 Maul 兼容的附魔。 `NDeckTransformSelectScreen.OpenPreviewScreen` 只显示当前选中的组合，但 Claws 的最小选择数为 0，任意单张候选都能打开确认页；取消预览会清空选择并返回列表，不会完成原生选择。 `NTransformPreview.Initialize` 显示确切 replacement；随机变形在 replacement 为空时循环展示替代牌。实际 Claws 提交走另一委托并在此时创建和注册新牌。 [原版调用点索引](../specs/scene-action-schema-20261117/native-audit/rule-ledger/members.tsv)

桥接只对当前可独立查看单张的 Claws 选择，以该原生委托生成 `autospire.prompt.transform_previews`。每行引用已发布的可点击原牌，附可查的 Maul 牌面及继承的附魔，预览牌没有实例引用。任意其他变形提供者、随机轮播及提交后才产生的替代牌不由这一字段提供。 [预览投影](../vendor/sts2-cli/src/Sts2Headless/AutoSpireTransformPreview.cs)

`Operations.Checks transform_preview` 从真实 Claws 获得操作验证普通投影与 policy 投影一致，升级 Bash、Sharp Strike、无法把 Imbued 继承到攻击牌的 Defend，以及普通 Headbutt 都与当前可点击引用对应。重复投影前后的局 RNG、玩家 RNG、预览轮播使用的 Chaotic RNG、永久牌组、原牌动态变量和注册牌列表一致，源牌监听器没有因投影触发。提交只替换选中的两张，实际保留相应的升级和附魔。Astrolabe 的随机结果在同类网格选择阶段没有具体预览。另有真实 policy v1 JSON 行验证四张候选与重复查询一致。 [原生回归](../vendor/sts2-cli/tests/Operations.Checks/NativeTransformPreviewChecks.cs)

### 011-SELECT-COMBAT-PILE-SEQUENCE 战斗牌堆多选

逐项核对固定原版的 18 个模型调用及 `FromCombatPile` 的四参转发。五个模型可产生多选。Discard 的 Dredge 和 Neow's Fury 按返回顺序把牌加入手牌。Draw 的 Foregone Conclusion 和可叠加的 Stratagem 也按该次序入手。Draw 的 Charge 逐张调用 `TransformTo`，每次分别执行进入战斗及跨牌区 Hook，按次序展示变形。其余 13 个库存调用最多选一，包含只改变费用的 Séance 升级和 Droplet of Precognition。 [原版调用点索引](../specs/scene-action-schema-20261117/native-audit/rule-ledger/members.tsv)

原版 `NCombatPileCardSelectScreen` 通过 `HashSet.Add` 收集新点击，完成时直接把集合交给 `FromCombatPile` 的 `ToList`。固定运行时从空集合以相反顺序选相同的牌可得到不同的返回序列。当前 `autospire-selection-order-v3` 单独描述 UI 类型和提交顺序。该提供者有效最大数超过一时，仍是 grid，并发布 ordered。选一时为 unordered，原生自动完成路径照常直接返回。显示位置仍由原版对应网格的展示规则决定。其他 grid 提供者保留现有协议和独立的审计项。 [fork 提交协议](../vendor/sts2-cli/docs/selection-order.md)

真实 `Observation.Checks draw_selection` 以同一个 Discard 前三实例两次执行 Dredge。提交 `0,1,2` 与 `2,1,0` 分别得到同一组三张牌的正序和反序手牌位置，重复索引仍在继续原生动作前被拒绝。起始 Droplet 为单选无序，Draw 多选保留反向提交，强制选全仍按原生原始输入顺序完成。中文网格、Survivor 单选、Gambling Chip 反序与旧适配的 SimpleGrid 回归均通过。 [原生战斗回归](../vendor/sts2-cli/tests/Observation.Checks/NativeCombatObservationChecks.cs) · [选择回归](../vendor/sts2-cli/tests/Operations.Checks/NativeSelectionOrderChecks.cs)

### 011-MAP-GENERATION 幕、遭遇和任务图标

从地图生成、房间队列和五个能进入真实战斗的事件倒推，88 个遭遇定义中，80 个来自幕池，7 个是事件战斗，Architect 的一个定义只用于终章对白布局。158 个来源成员和全部 36 个事件资格覆写已核对。Battleworn Dummy 挑战失败可回事件，不能据战斗失败直接判整局败北。Fur Coat 把地图怪物或精英标记为特殊遭遇，实际进入时敌人只剩 1 HP。普通和紧凑配置在同一张 62 节点地图均能读回 8 个标记；移除标记后原查询随之更新。A10 两个 Boss 均没有普通节点的任务图标。 [生成规则与全成员](../specs/scene-action-schema-20261117/native-audit/run-generation/README.md) · [原生地图验证](../vendor/sts2-cli/tests/Observation.Checks/NativeMapQuestChecks.cs)

本幕古神身份在 Ancient 起点图标上可辨。八枚原生主图逐对检验，28 对在 208×208 显示框中均有明确轮廓差异。当前地图的古神起点可用 `EVENT.*` 编码已公开的图案；未访问的起点没有悬停标题，未来幕和改成普通怪物的开局也没有这份图标信息。普通与紧凑模式在 (0,3) 读回同一 Neow 图标及完整旅行合法域。[原版窗口和资源](../specs/scene-action-schema-20261117/native-audit/run-generation/README.md) · 原生与 schema 实帧（`tests/schema/cli-observation.mjs`）

### 011-COMBAT-INSPECT 选牌时的牌堆与星数

能否免费查牌由打开的选择器和 Peek 权限决定。普通稳定战斗及允许 Peek 的选择页提供牌面、可见 Replay 和展示顺序。禁用查牌的叠层只留下独立可见的手牌、计数和候选，候选不得暴露不可查的原牌堆位置。抽牌堆的展示顺序也不会给出真实抽取次序。非 Regent 的星数来自当前战斗 HUD 的启用条件；仅持有一张隐藏的星费牌不能从零值探出其存在。普通与紧凑实帧覆盖可查和受控的阻挡情形，受控阻挡在常规局的自然可达性尚待证实。 [原生投影](../vendor/sts2-cli/src/Sts2Headless/AutoSpireObservation.cs) · 观察与存取回归（`tests/schema/cli-observation.mjs`）

### 011-COMBAT-TARGET 复活标记与可提交目标

单人稳定战斗的手动敌方目标沿 `IsHittable` 追到实际写入。三个复活效果均在恢复正生命前清除标记，固定原版的其他相关升血路径均无法把该标记与正生命同时带到可提交窗口。这使该项可单独按原生可达条件归并，无需把全部目标交互逐局重放。瞬时排队窗口独立裁定。[写入点、适用条件与反证标准](../specs/scene-action-schema-20261117/native-audit/action-permissions/is-hittable.md)

### 011-POTION-WINDOW 房间子选择与商店反馈

单人回合内队首等待出牌选择时，下一瓶药无法先于当前选择结算。房间任务独立等待锻造、商店删牌、Wood Carvings 附魔及战后卡奖时，药带可在原选择保持打开的情况下生效。已验证水果汁加 5 当前及最大生命、弃药移除所报槽、原候选可继续提交。整包窗口在受控持药状态也可结算药水。固定版自然单人局只在第一幕 Neow 提供 Scroll Boxes，提交整包前药槽必空；正常续玩也保留该条件。这种持药夹具只验证协议的结构行为。[自然取得与存档边界](../specs/scene-action-schema-20261117/native-audit/run-generation/README.md#scroll-boxes-整包确认前的药水)商店里的 Foul Potion 在删牌子页无法接触商人，仍可丢弃。玩家持有 Sozu 购买上架药水，原生反馈禁止获取，随后能继续购物。战后领取药水奖励另有独立的已领取语义。 [药水与队列条件](../specs/scene-action-schema-20261117/native-audit/potion-windows.md) · [许可 Hook 与例外](../specs/scene-action-schema-20261117/native-audit/action-permissions/README.md) · [原生迟到与故障回执](../vendor/sts2-cli/tests/Operations.Checks/NativePotionSelectionChecks.cs)

### 011-ENGINE-DIFFERENCES 原版相同行为和 headless 例外

从游戏规则沿注册和可达调用推导时，还能从 fork 侧反向缩小需要逐项解释的范围。固定两份 DLL 各 51,602 个方法，其中 50,816 个有托管方法体。磁盘比对只发现一个不同的方法体。运行时 Harmony 实际注册的入口和出口另列，原版在 TestMode 中主动选择的路径也有单独分母。只有这些路径、额外的模拟器调用和对外投影均不改变某规则的输入、执行顺序与公开事实时，才可用共同实现解释该规则族。[程序集结构差](../specs/scene-action-schema-20261117/native-audit/assembly-diff/README.md) · [运行时补丁](../specs/scene-action-schema-20261117/native-audit/runtime-patches/README.md) · [原版 TestMode 全部直接引用](../specs/scene-action-schema-20261117/native-audit/test-mode/README.md)

- 旧磁盘补丁将 `WaitUntilQueueIsEmptyOrWaitingOnNonPlayerDrivenAction` 替换为立即完成。Void Form 和 Regret 的同条件对照中，两边都在 1 HP 时因回合末效果死亡；旧补丁在父牌出队前执行了回合结束阶段。相同终局不能证明结算次序未变。[原生执行顺序](../specs/scene-action-schema-20261117/native-audit/assembly-diff/queue-wait.md)
- Cauldron 的原版常规路径从玩家奖励 RNG 生成五项药水。TestMode 分支改给五种固定测试药水。商店购买修复后，两个发布模式的五项实际奖励同序，独立复算与完整 RNG 状态一致。领取一项后仍可处理其他项，完成后回到已售罄的商店。[原生奖励校验](../vendor/sts2-cli/tests/Operations.Checks/NativeCauldronChecks.cs)
- 原版 TestMode 也会跳过历史地图的三项玩家数值和普通商店未买库存。旧数据的默认零和空货架都无法证明当时实际看到的数值或库存，原生修复和模型输入回读须各自验证。[存取语义](../specs/scene-action-schema-20261117/reference.md#6-空间规则)

原版 `NonInteractiveMode` 的 31 个间接调用已按实际分支归类。队列处理仍执行同一 GameAction，并保留等待真实玩家选择与执行后的通知；音频、展示及暂停窗口分别记录。[间接调用](../specs/scene-action-schema-20261117/native-audit/test-mode/noninteractive.md)

固定原版 396 个 TestMode 直接引用和上述 31 个间接引用现均可逐项重算。判明一个展示分支被跳过，还须追到该载体何时把新信息交给玩家。Darv 选星盘后，三个原生变形显示的是可以逐项配对的旧牌和新牌。完成页只有打开地图的继续按钮，中英文原版资源都没有新增正文。Whispering Earring 的首回合台词可让玩家区分已自动出牌且不足十三次、已达到十三次。普通战斗进场并停于同场存活首回合时，动作回执已保留原生实际台词，零次没有台词。Architect 的当前行和说话者则属于当前决策，继续后出现下一行，最后继续触发原生胜利。普通和紧凑协议均已检验这两种不同的公开时点。[逐站点求差](../specs/scene-action-schema-20261117/native-audit/test-mode/README.md) · [Darv 完成页](../specs/scene-action-schema-20261117/native-audit/ancient-completion.md) · [对白调用](../specs/scene-action-schema-20261117/native-audit/talk-disclosures/README.md)

Rolling Boulder 的原版常规路径按实际碰撞逐一启动伤害，TestMode 会将多个目标传给一次伤害调用。凯撒蟹的两只钳有会改变后续伤害的死亡回调。原版真实场景和批量分支已观察到不同的存活结果。原生回归区分仅有能力、单目标触发、实际多目标触发、同局后继及新局。受影响的局保留诊断，训练资格剔除整局。[原生时序](../specs/scene-action-schema-20261117/native-audit/test-mode/combat-models.md) · [原生回归](../vendor/sts2-cli/tests/Observation.Checks/NativeRollingBoulderFidelityChecks.cs)

### 战斗牌、怪物意图与遗物可查事实

原版洗牌会混合底层牌实例。旧 fork 在这类混合后仍报告同一个实例键，五张同名牌的对照能从前后两帧追认具体副本。当前普通和紧凑模式只给战斗牌决策内引用，永久牌组保持独立。可目视追踪的移动仍需按场景补证。另已推导 15 个具体意图类型，修正了减益内部枚举额外泄露以及 DeathBlow 已显示伤害的消费遗漏。299 种遗物与 66 种药水的计数、标题和提示来源已可重算。实帧验证了 Toy Box 奖励与持有后标题、Sea Glass 角色专名。内容索引本身不足以证明所有叠加条件下能看到哪些详情。[战斗引用](../specs/scene-action-schema-20261117/native-audit/ordered-continuity.md) · [意图推导](../specs/scene-action-schema-20261117/native-audit/intent-readout/README.md) · [遗物和药水](../specs/scene-action-schema-20261117/native-audit/inspection/relic-potion.md)

推导可达性时采用两个分母。674 个缺少直接场景路径拼写的资源中，已有 431 个找到可枚举或逐项核实的加载来源，其余 243 个在该次核验中没有定位来源。610 个加载调用中，553 个第一参数可还原到字面值或单一定义，其余 57 个按注册 getter、目录、原生转发、VFX 和编辑器来源列明。这些证据约束路径来源。当步是否可达和公开属于实际消费者及显示条件的独立证据。[按来源重算](../specs/scene-action-schema-20261117/native-audit/scene-closure/dynamic/path-origins/README.md)

## 当前决策的输入边界

对 603 个具体卡牌类追到实际目标和可用性入口后，用原版 Regent 的 Void Form 复现固定星费的 2 → 0 → 2。修复后，手牌摘要、结构卡行、可打目标与实际支付一致。三节 Decimillipede 的前节留场死亡、其后复活时，CLI 的敌人下标均按当时可被命中的序列解释。药水的 66 个具体定义另按实际 Usage、TargetType、OnUse 与等待中的子选择列出；Foul Potion 的商店、战内效果各沿原生结算。旧直接命令对部分多余参数的宽容不增加模型动作域。[卡牌](../specs/scene-action-schema-20261117/native-audit/action-permissions/card-targets/README.md) · [药水](../specs/scene-action-schema-20261117/native-audit/action-permissions/potions/README.md)

持有物品的变量沿原生显示模板追到当前语言和分支，真实实例证明 Tea 的 Heal、Combats 可变而公开结果不变。事件的致死提示则是能改变决策的独立公开维度，原版允许玩家提交带红色警示的选项。Future of Potions 的两个同键选项必须各绑定当步实际列出的药水与奖励类别。玩家购买前未知的具体奖励，不能从后继补写到输入。[物品](../specs/scene-action-schema-20261117/native-audit/inspection/inventory-values/README.md) · 事件读回与反例（`tests/schema/event-options.mjs`）

固定原版的无窗口 Godot 进程在 Normal 速度下运行同一 Kaiser Crab 战斗场景。两爪各余 1 HP、零格挡，滚石伤害为 1。第 437 帧 Crusher 死亡，第 451 帧 Rocket 已有 6 力量并获得 99 格挡，第 488 帧 Rocket 受击，留下 98 格挡和 1 HP。批量分支在这组初值下会杀死两只爪。该场景保留原生节点、过程帧、碰撞和死亡回调。不同帧调度的碰撞可能交错，故现有采集继续标记实际多目标批处理的局。[原版信号、方法与适用边界](../specs/scene-action-schema-20261117/native-audit/test-mode/rolling-boulder/README.md)

## 中毒和毁灭的当步警示

原版数值血条会结合中毒预测和 Doom 层数决定是否显示致死警示。敌人余 5 HP、3 层中毒与 2 层 Doom 是一个可区分两种算法的局面。通常显示 Doom，若对侧 Accelerant 使预测中毒达到 5，则显示中毒。七处伤害修正调用已按实际消费者区分，原版 18 处 Peek 与叠层绑定进一步说明，Discovery 等选择挂起时底层原生警示仍然可查。稳定选牌和出牌的普通及紧凑实帧保留同一警示，阻挡窗口、隐藏宠物和无限血条单独处理。[原版调用与作用条件](../specs/scene-action-schema-20261117/native-audit/inspection/health-bar/README.md)

原版等待出牌列表已核对入队、开始打出、取消和异常排空四种时点。常规单人稳定决策在队列与执行器的完成任务均成功后，能确认没有等候牌。Hologram 的待选动作和排队的后继牌可以共存。仅凭当前出牌堆或一个“为空”标志会给出错误结论。此次也修正了超时恢复帧把普通战斗的意图悬停说明附到诊断观察的问题。正常决策的说明继续可读。[时序和原生失败反例](../specs/scene-action-schema-20261117/native-audit/rule-ledger/queue-timing/README.md) · 恢复读回（`tests/schema/visible-queue.mjs`）

## 死亡、免死与终局标签

7 个死亡相关 Hook 的 11 个直接调用和 53 个覆盖均已分清局部用途。免死路径也会触发 AfterDeath；零血多阶段怪物可留场，胜局结尾也可能强制杀死玩家。终局以原生结算来源裁定。另从全部 148 个 Hook 找出 17 个没有模型覆盖的入口，逐项检查其默认方法与 22 个消费者。4 个异步调用仍有完成通知或选择上下文的潜在后继。[死亡权限](../specs/scene-action-schema-20261117/native-audit/rule-ledger/death/permissions.md) · [回调与重入](../specs/scene-action-schema-20261117/native-audit/rule-ledger/death/lifecycle.md) · [无覆盖时的行为](../specs/scene-action-schema-20261117/native-audit/rule-ledger/default-hooks/README.md)

该追溯发现并修复 Stone of All Time 的致死 PUSH。旧 fork 在玩家死亡后等待两张候选的附魔，导致已证实的败局被记录为执行未确认。当前两种协议分别在无免死和被瓶装妖精救回时，读回原生败北和可继续的附魔选择。[原版分支与反例](../specs/scene-action-schema-20261117/native-audit/selectors/deck-enchant/README.md#玩家死亡或被救回后的附魔选择)

## 遭遇共用规则与实际决策差异

固定原版的 EncounterModel 有 49 个自有方法和 489 个覆写，已登记 256 个直接方法引用与 34 个相邻执行锚点。87 个实战遭遇共用开场生成，84 个继承普通战后奖励门，三档 Battleworn Dummy 走各自事件恢复。初始怪物、后续召唤与同一场内转阶段分别有其入口。从这些分支找到了偷牌怪身上的牌面和战后返还标签、三档假人的结果文字、顶栏双 Boss 的切换。奖励的 90 个直接构造点与 7 个原版类型也已逐项定位。这个子索引追加的是已登记成员的证据；界面来源分母另从原版脚本表重算。其他怪物招式、原版特效的可读时序和尚未回连的资源仍开放。[遭遇方法与例外](../specs/scene-action-schema-20261117/native-audit/run-generation/encounter-members/encounter-rules.md) · [奖励构造](../specs/scene-action-schema-20261117/native-audit/rule-ledger/rewards/sources.tsv) · [逐层验收](../specs/scene-action-schema-20261117/coverage.md#当前两层能各自确认什么)

二档假人升级两张同名 Strike+ 时，两张牌面可以显示不同数值。奖励页也能同时出现两瓶显示 13 和 37 点伤害的 Fire Potion，满槽时两行仍可分别查阅。桥接按展示顺序或当步奖励身份保留这些差异。由顶栏 Boss 控件追查脚本注册还发现，旧界面分母漏收 40 个类型。此后普通商店的药水查阅也已按实际货位接入；重叠预览的可读时机仍待证明。[药水实例与查阅范围](../specs/scene-action-schema-20261117/native-audit/action-permissions/potions/simple-lifecycle.md) · [界面分母](../specs/scene-action-schema-20261117/native-audit/rule-ledger/RULES.md#从原版注册补足界面类型)

## 普通商店与顶栏楼层

固定原版的自动购物能在没有显式购买命令时消费本店删牌服务。由原生成功通知追到了两项漏接：第二次付费删牌曾进入合法域；即使已禁用，旧发布仍会带出隐藏的 60 金价签和 16 个候选。现行引擎和消费者均修复，普通付费、取消、无候选与换店分别验证。顶栏楼层另从原生读取累计访问数，跨幕不再只剩幕内楼层 0。已注册界面中仍有房间图标和进阶提示尚未完整进入模型。[商店删牌](../specs/scene-action-schema-20261117/native-audit/selectors/deck-removal/README.md#商店服务的消耗时点) · [药水货架](../specs/scene-action-schema-20261117/native-audit/inspection/shop-potion/README.md) · [顶栏](../specs/scene-action-schema-20261117/native-audit/inspection/top-bar-controls/README.md)
