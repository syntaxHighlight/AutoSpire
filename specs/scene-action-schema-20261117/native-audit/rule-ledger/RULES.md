# 原版 24724944 的逐项规则审计

本清单给出两个独立结论。DLL、PCK 及已选原生入口可以复算并逐项求差。单人常规局、无运行 modifiers、A0–A10 的所有公开事实和动作后继尚未证明覆盖。下表中的语义判断只适用于该行注明的入口及条件。

## 规则、参数与后继

原版 299 件注册遗物中有 102 件 Ancient。八位古神的实际候选分别为 Neow 30 件、Darv 12 件、其余六位各 10 件。101 件有条件地可在普通单人局取得，Massive Scroll 的正常取得入口要求多人。总账将这 102 个模型关联到已查明的取得入口，其余 197 件也已逐件追到发放或旧档恢复入口。合计 297 件有普通单人条件取得路径，Massive Scroll 限多人，Deprecated Relic 只作旧档恢复。持有后的触发、显示与后继仍按各自证据判定。[Ancient 取得根](../pool-roots/relic-acquisition/README.md) · [其余 197 件及复算](../pool-roots/relic-acquisition/non-ancient/README.md)

Darv 的潘多拉魔盒是其中一例。原版从变形的实际入组结果打开有序列表，遗物替换后的牌面与对应的查看方式可以追到同一实例。结果窗和通用查看控件关联至 `011-PANDORA-RESULT`。[固定调用点和分支](../card-previews/pandora/README.md)

普通与假商人共享的遗物详情、假商人的两个库存入口、单选附魔双牌面均已定位到真实节点。Wongo 离场时则由原版 `MoveNext@0069` 在降级后发出牌面预览，完成页另有稍后的调用。总账将这些成员分别链接到对应的查阅或执行规则。[商人库存](../scene-closure/dynamic/path-origins/interaction/README.md) · [附魔比较](../selectors/deck-enchant/face-rules/README.md) · [Wongo 的两个公开结果](../event-options/wongo-leave.md)

`011-SELECT-CHOOSE-ONE` 覆盖 `FromChooseACardScreen` 的 13 个直接来源，分别核对调用、候选来源、`canSkip` 与选择后的效果。12 处有单人入口；Massive Scroll 的取得限定在多人。普通选择时只看 `ICardSelector` 的 0..1 会让玩家错误地跳过 Knowledge Demon 的诅咒。Whispering Earring 自动出牌时则要按原版的选择器栈判断谁作答。卡牌添加、后续 Hook 与其他选择器各按其自身规则继续展开。[逐项作用域及实帧](../selectors/choose-one/README.md)

| 规则 | 原生入口与参数 | 公开条件、选择与后继 |
|---|---|---|
| 011-COMPENDIUM | NTopBarPauseButton、NPauseMenu、NCompendiumSubmenu，再到四册各自的原生分组、过滤与详情 | 档案完成局数控制总入口。卡牌、遗物、药水使用原版解锁和发现规则，怪物按已发现幕、怪物及遭遇的胜场门槛。已解释这些读出，原版瞬时输入遮挡、筛选和未发布的详情仍逐项开放。[入口](../compendium/entry/README.md) · [牌册](../compendium/cards/README.md) · [遗物与药水](../compendium/inventory/README.md) · [怪物](../compendium/bestiary/README.md) |
| 011-START-01 | StartRunLobby.BeginRunLocally、ActModel.GetRandomList、Player.CreateForNewRun、RunManager.SetUpNewSingleplayer 与 UnknownMapPointOdds.Roll | 指定角色从档案中取得解锁和可选进阶。每个幕位有已解锁但未发现的非默认幕时优先取它，否则消耗该幕位的一次随机抽取。原生生成随后应用首次遭遇顺序、Neow 门槛及首局问号规则。玩家只见当前已公开的幕和地图。[开局](../run-generation/profile-start/README.md) · [逐幕与 RNG 对照](../run-generation/profile-acts/README.md) |
| 011-INTENT-HOVER | NIntent.OnHovered、AbstractIntent.GetHoverTip、AttackIntent 与 StatusIntent 的 GetIntentDescription | 本方稳定战斗中的敌方意图按实例和图标位置绑定。Hidden 的原生图标没有提示，Unknown 可有问号提示。攻击说明使用当步每击伤害及次数，状态牌说明使用张数。叠层与执行中途仍有独立的可查条件。[意图入口](../intent-readout/README.md) |
| 011-NEOW-OPENING | NEventRoom.SetupLayout、AncientDialogueSet.GetValidDialogues、NAncientDialogueLine._Ready | 新开单人局直接进入 Neow 时，角色与档案访问次数决定对白池，表现随机流从中选一次。多行时先显示本行和继续标签，到最后一行才可选礼物。开局披露按实际经过的顺序进入第一步历史。[对白依据](../run-generation/profile-start/neow-dialogue.md) |
| 011-HOOK-TRAVEL | MapTravel.GetTravelablePointsFrom、WingedBoots.ShouldAllowFreeTravel、AfterRoomEntered。输入当前节点、下一行、边和遗物使用次数 | 单人未耗尽使下一行可用，普通情况下沿 children 行进。首个房间内的旅行跨越非原有边时，已有至少两份已访坐标，次数才增加。三次用尽后恢复原域。另一个实际 override 是本配置排除的 Flight 运行 modifier。 |
| 011-MAP-01 | NMapPoint.OnFocus。参数为当前坐标、待查看坐标、输入模式 | 允许输入，且鼠标等非方向导航进入非当前已访节点并有历史项时，显示本玩家的节点历史。未来点、当前点均不能经此入口取得记录。此查询不改变节点或合法边。 |
| 011-TRIAL-01 | Trial.DoubleDown、NAbandonRunConfirmPopup 的 Yes 与 No | 事件选择后打开弃局确认。取消关闭弹窗并回到事件，确认调用 RunManager.Abandon 并结束该局。提交事件选项本身不等于同意弃局。 |
| 011-TREASURE-01 | NTreasureRoom.OpenChest、OnProceedButtonPressed。单人、宝箱及额外奖励 | 打开后等待普通及额外奖励处理，然后才展示遗物。非空遗物也允许等待跳过生效后放弃，返回地图。额外奖励可插入独立选择。 |
| 011-CRYSTAL-01 | CrystalSphereMinigame.ClearCell、AreAllOccupiedCellsClear。参数为格坐标、工具效果和已有遮罩 | 只处理范围内尚遮蔽的格。可见图案随已经揭开的格变化。一个物件的所有占用格均清除后才揭示该物件，隐藏布局不能随部分揭示泄露。 |
| 011-QUEUE-01 | NPlayerHand.CanPlayCards、CardModel.TryManualPlay、PlayCardAction.ExecuteAction、ActionQueueSet.PauseActionForPlayerChoice | 可交互的本方出牌阶段允许在前一动作未结束时排入后续手牌及目标。执行时重新判定手牌、消耗和目标。子选择按 CancelPlayCardActions 标志可取消未执行项。未发现玩家直接撤回任意已排入牌的通用操作。单写 CLI 接受稳定后继，缺失这种输入窗口。[同一出牌意图的时点反例](queue-timing/README.md) |
| 011-INSPECT-PILE | NCombatCardPile.OnRelease、NCardPileScreen.OnPileContentsChanged。参数为按钮、牌堆、当前交互及 peek 状态 | 玩家可打开可用的非空牌堆。抽牌堆按展示规则排序，弃牌与消耗堆保留原顺序。未 peek 的选牌界面限制按钮。查看不消耗动作，暂停只在原生协作等待点生效。 |
| 011-POTION-WINDOW | NPotionPopup.RefreshButtons、UsePotionAction.ExecuteAction。参数为实际槽、目标、Usage 和玩家权限 | 可访问该弹窗时，AnyTime 药水可越过普通本方阶段限制。普通药水要求存活、本方战斗阶段、非选牌且动作可用。CanUseOrRemovePotions 为假时使用与丢弃均关闭。执行再取该槽及校验目标，失败取消。任意界面能否打开弹窗另需核对。 |
| 011-DISCLOSE-01 | HiddenGem.OnPlay、DrainPower.OnPlay、CardCmd.PreviewInternal。参数为已选中且已修改的实际牌、所属堆、样式、可用展示容器 | Hidden Gem 从抽牌堆抽选合格者，再改重放次数与展示。Drain Power 选弃牌堆可升级牌，再升级与展示。有效本机所有者和牌堆、战斗未结束、已有同时预览数不大于 50、容器和样式相容等控制原版展示。已查的出牌回执绑定这一实际预览实例。此判定只覆盖这两个直接调用。[直接预览](../card-previews/direct/README.md) |
| 011-SELECT-UPGRADE | CardSelectCmd.FromDeckForUpgrade 的 7 个直接调用。按各自的入口、IsUpgradable 实例、数量和确认条件逐项推导 | Smith 可取消并保留休息点机会。Trial 和 Yummy Cookie 手动选择多张时，返回次序决定之后可查的地图升级记录。候选不足时六个非 Smith 调用自动使用合格牌，之前的治疗、取得遗物或添加诅咒和随后的伤害仍按各自的原生分支生效。[逐个调用](../selectors/deck-upgrade/README.md) |
| 011-SELECT-TRANSFORM | CardSelectCmd.FromDeckForTransformation 的 9 个直接调用。候选为永久牌组中可变形的非任务牌 | Trial 和 Morphic Grove 按提交顺序使用事件随机流，Astrolabe 逐张变形并升级；Claws 在移除先前的原牌后记录下一张的位置。提交次序可改变原牌与结果的对应、地图历史或牌组次序。单选、自动返回与手动多选各有独立条件。[逐个调用](../selectors/deck-transform/README.md) |
| 011-SELECT-DECK-REMOVAL | FromDeckForRemoval 的 16 个外部调用，以及直接调用 FromDeckGeneric 的 3 个单选来源。两方法间的内部转发单独归类 | 普通商店只删一张，成功后才收费。Cook 确认两张后逐张删牌并增加 5 最大生命。11 个来源可多选，Pael’s Tooth 的消费者另按定义 ID 稳定排序，同定义实例的差异仍会影响以后归还哪张牌。[逐项门槛、空选和后继](../selectors/deck-removal/README.md) |
| 011-SELECT-DECK-ENCHANT | 三个 FromDeckForEnchantment 重载共 19 个调用位置，2 个内部转发，17 个外部效果 | 13 个来源单选，4 个可多选。原始最大值决定确认时可查附魔后牌面还是仅展示所选原牌。向附魔对象传入的数量只有经真实可见文字或徽标才可作为观察。确认多张时地图附魔记录保留实际顺序。[逐项效果及公开来源](../selectors/deck-enchant/README.md) |
| 011-HOOK-REWARDS | RewardsSet.GenerateWithoutOffering、Hook.ModifyRewards。输入玩家、当前奖励表、当前房间和活跃监听者 | 先填充初始奖励，随后对同一可变奖励表执行普通与 Late 两轮，各轮重新枚举监听者。再填充新增奖励、执行 AfterModifyingRewards、排序，Offer 按玩家和房间条件展示。中间列表尚不能作为玩家观察。 |
| 011-DAMAGE-EXECUTION / EFFECT / BAR / INTENT / PREVIEW | Hook.ModifyDamage 的全部 7 个直接消费者逐点区分实际伤害、Thrash 的战斗牌面修改、生命条阈值预警、单击意图及三种卡面数值预览。每条规则解释调用结果去向；具体牌面和所有叠加效果仍按各自参数验收。[七个原生使用位置](../inspection/health-bar/README.md) |
| 011-DEATH-PERMISSION / LIFECYCLE | 7 个公共 Hook、11 个直接消费者与 53 个模型覆盖分别定位免死、清除能力、移出战斗和死亡回调。原版在免死成功时也能发出 AfterDeath，敌人的复起阶段和玩家的整局败北各有完成条件。6 个仅能注入的测试模型覆盖单列范围外。[免死、留场与终局](death/permissions.md) · [回调、时点及重入](death/lifecycle.md) |
| 011-HOOK-DEFAULT / DEFAULT-SIGNAL-OPEN | 固定原版有 17 个公共 Hook 的虚槽没有模型覆盖。按实际默认方法体和 22 个直接消费者说明返回值。4 个异步入口仍发送 ExecutionFinished，AfterSummon 还会切换选择上下文，相关回调后继继续单列。既有动作许可判定沿用各自证据。[默认方法、订阅者及适用范围](default-hooks/README.md) |
| 011-REWARD-COMBINATION | SharedRelicPool 的 Prayer Wheel 与 Orobas.OptionPool2 的 Driftwood。核对两个 override、CardRewardAlternative.Generate、CardReward.Reroll | 本玩家同时持有两者时，在普通怪物房，Prayer Wheel 第一轮增加一份三候选卡奖，Driftwood 在 Late 对现有全部卡奖设置 CanReroll。新增卡奖也会给出一次 REROLL。使用后保留旧候选的未选历史，清除重掷权限，重新填充该卡奖。单独计算两遗物对初始表的影响会遗漏新增卡奖的合法动作。共享池与古神池提供取得路径；此推演条件化于两者均已取得。 |
| 011-HOOK-CARD-REWARD | Hook.ShouldAllowSelectingMoreCardRewards、AbstractModel 同签名虚方法。输入玩家与当前卡奖 | 基类返回 false。当前原版程序集无该签名的覆盖，无 mod 时拿一张结束此卡奖。跳过与重掷经各自 alternative 处理。 |

## 机械集合与未解析边界

[members.tsv](members.tsv) 的列依次为集合、成员身份、判定、规则编号、来源细节。按字节序排定。签名中的 `MegaCrit.Sts2.Core.` 省略，`scg.` 表示 `System.Collections.Generic.`。IL 偏移以十六进制记录。每行的判定只回答其集合中的问题，多个集合可引用同一原生对象，跨集合不可相加计算玩家覆盖率。

| 机械规则编号 | 判定涵义 |
|---|---|
| 011-IDENTITY、011-POOL-ROOT | 记录源身份、显式幕和共享／事件候选及所属池边。候选进入清单之后，抽中所需档案、房间、种子或后续生成仍须单独判断。 |
| 011-REG-OPEN、011-REG-TOKEN | 每个注册 ID 和类型逐项列出。生成表中的具体类型 token 已解释为注册。注册模型的公开字段、实际取得和后继各自需要证据。 |
| 011-REGISTERED-ROOT | 46 个幕、角色及牌/药水/遗物池分别有取得路径、实际使用和披露范围。随机角色会在开局前替换；被目录枚举的 Mock 药水池仍可能没有普通掉落入口。[逐身份依据](../pool-roots/registered-roots/README.md) |
| 011-REGISTERED-MISC | 7 种球、多人倍率模型、2 个徽章计数器及 9 个成就监听器按实际创建、触发及展示入口分类。单人仍会创建多人倍率模型；徽章属于本局终局的公开结果。[逐身份依据](../pool-roots/registered-misc/members.tsv) |
| 011-STARTER-CARD、011-MOCK-CARD | 五名角色的打击、防御按本人的牌池和起始份数取得，各家族完整的局部实现相同。七张测试牌只归入测试池。[牌的规则与方法体](../action-permissions/card-targets/README.md#五套起始牌组中的打击与防御) |
| 011-REWARD-HOOK | 六个奖励 Hook 的 8 个调用和 24 个模型覆盖按完整槽位和来源核对，区分生成、重掷、取得、跳过和重返父页。已单列的组合依据和完成信号边界继续生效。[逐项说明](rewards/README.md) |
| 011-ENCOUNTER-ENTRY-OPEN、011-ENCOUNTER-MOCK、011-ENCOUNTER-NO-ENTRY、011-ENCOUNTER-FALLBACK | 98 个遭遇与 126 个怪物均对过初始取得。87 个真实战斗、终章布景和无初始入口的怪物各有独立记录；初始成员资格不足以解释其战中行为。14 个 Mock 在当前配置之外，TunnelerNormal 没有普通入口，DeprecatedEncounter 参与旧档占位处理。[入口、实例和开放义务](../run-generation/encounter-members/README.md) |
| 011-REGISTRY-COLLECTION / IDENTITY | 71 个直接调用里有 31 个集合读取、40 个身份、初始化或反射等用途。71 处的用途和普通单人入口均已说明。普通存档可读地图笔迹包，显式回放另会读模型 ID，两种解码归属不同。CardModel.Pool 可决定合法变形的候选，DebugEnchantments 也参与普通资源预加载。完整目录、已获内容和玩家能查到的信息各按真正消费点判断。[集合读取](../pool-roots/registry-collections/README.md) · [身份和动态入口](../pool-roots/registry-identity/README.md) |
| 011-MOD-OUT、011-TEST-OUT | 该配置不启用运行 modifier，故按运行 modifier 身份登记的模型及其相应 override 列范围外。CI 测试启动场景也属范围外。 |
| 011-MOCK-ROOT、011-POTION-ROOT、011-MOCK-OPERAND | 23 处非注册操作数的实际用途包括测试牌池构造、测试遭遇生成与枚举、药水目录构成和提示牌查找。Mock 药水的稀有度和货架／奖励池将它排除在常规取得路径外，账户统计却使用含该药水的总目录。[逐点操作数与边界](../pool-roots/mock-operands/README.md) |
| 011-POOL-* 引用用途 | [幕池引用表](../run-generation/pool-sites/sites.tsv)按实际调用者、IL 偏移、操作码和被调签名记录用途。候选池、真实开房、初始化临时战斗状态、用于数值缩放的遭遇、图鉴、存档以及调试分别标注。解释某一处引用的用途，仍须独立论证它在哪种合法开局中实际经过。 |
| 011-HOOK-EDGE、011-HOOK-CALL-OPEN、011-HOOK-OPEN、011-OVERRIDE-OPEN | 148 个入口有 210 个直接调用点。沿入口、状态机与私有辅助方法找到 184 条入口到模型虚槽的关系、949 个覆盖，其中 800 个与 Hook 同名。通用名单的组成、迭代顺序和重验时点见[监听者激活](activation/README.md)。每个模型的实际取得、共同触发后的公开信息及后继仍需追踪。 |
| 011-PERMISSION-CONDITION、011-HOOK-ACHIEVEMENT | [57 条条件](../action-permissions/conditions.tsv)各自关联唯一的具体覆盖，其中 53 条新标为已解释，3 条为范围外 modifier，1 条已有单独旅行规则。判定涵盖输入条件与返回效果。原生运行／战斗监听者均不加入 AchievementModel，14 个覆盖在无 mod 的通用 Hook 枚举中不可达。 |
| 011-PERMISSION-DISPATCH、011-PERMISSION-CALLER | 57 个覆盖归到 21 个原生 Hook 和 22 个虚槽，包含五个默认值生效且无实际覆盖的 Hook。26 个原生直接调用均按调用签名、IL 偏移和目标绑定局部生效时点、实际后继及 GUI/CLI 范围。出牌队列输入时点、测试模型的常规可达性、未穷尽的组合和瞬态 UI 另有边界。[调用方与复算](../action-permissions/callers/README.md) |
| 011-SELECT-SERVICE / FORWARD | [选择器来源表](../selectors/README.md)与本表按完整调用签名、IL 偏移及目标签名逐项相交。82 处辅助方法调用负责选择器栈、本机和网络判定、软锁、日志等，5 处将请求转发给已登记的实现。 |
| 011-SELECT-AUTOSLAY / MODIFIER | 1 处位于 AutoSlayer，1 处属于 SealedDeck 运行 modifier，均在当前单人常规局范围以外。 |
| 011-SELECT-REWARD-BUNDLE | 四个单人奖励网格、普通网格或包选择入口按真正的候选、恢复和提交规则审阅。Sea Glass 可以空选，Scroll Boxes 必须收下一整包，Gorge 按提交顺序入组。[四处调用](../selectors/reward-bundle/README.md) |
| 011-SELECT-COMBAT-PILE | 17 个单人来源、一个多人 Tutor，另一个内部转发归入 FORWARD。清理与变形可在相同抽牌候选上显示不同任务，Neow’s Fury 允许零张。[原版来源](../selectors/combat-pile/README.md) |
| 011-SELECT-HAND / HAND-SPECIAL | 普通 FromHand 有 23 个单人直接调用，专用弃牌与升级有 9 个常规和 2 个测试来源。手牌顺序、零张确认和原生选择标题按各处请求判断。Armaments 在判断候选数量前处理行动队列。[通用手牌](../selectors/combat-hand/README.md) · [丢弃及升级](../selectors/hand-discard-upgrade/README.md) |
| 011-PREVIEW-PILE-PARTIAL | 70 个 PreviewCardPileAdd 调用含 37 个单结果与 33 个批量重载，两次 Distinguished Cape 调用分别保留原偏移。逐项核对已加入牌的来源、目标堆、守门与顺序。成功的本机结果才会交给 PreviewInternal，后者仍受实际牌堆、TestMode、战斗阶段、样式和容器限制。除下一行七处，余下 63 处保持开放。44 条上游辅助调用另表保存，触发路径和发布逐项另证。[加入堆预览](../card-previews/pile/README.md) |
| 011-PREVIEW-SCOPE-OUT | 六个运行 modifier 调用和一处受原版 MassiveScroll.IsAllowed 限制的多人遗物调用，均超出该单人常规局配置。[逐点来源](../card-previews/pile/provenance.tsv) |
| 011-PREVIEW-DIRECT-PARTIAL | 13 个 Preview 与 4 个 PreviewInternal 调用有逐项来源。Hidden Gem 和 Drain Power 依上表限定范围，Stone Cracker 与 Bound 分列。其余 13 处保持开放，含 4 个共用转交入口及 Biiig Hug 在既有出牌回执外的洗牌触发。变形、选择器、公开战斗动作及其他展示 API 有各自的分母。[直接预览与变形](../card-previews/direct/README.md) |
| 011-PREVIEW-STONE-TIMING | StoneCracker.AfterRoomEntered 先升级至多两张合格的抽牌堆战斗副本，再将实际批次传给 Preview(list)。普通地图进场在同步进入战斗房前已黑屏，Stone 本身及其他 AfterRoomEntered 监听者可以异步等待，回屏时间可变。调用点及其早于 Whispering Earring 的顺序已查，预览能在回屏后被玩家看见的条件仍开放。[进场时点与遮挡](../card-previews/direct/README.md) |
| 011-PREVIEW-BOUND-NONE | 固定原版的 `AfflictAndPreview<T>` 只有一个调用者。ChainsOfBindingPower.AfterCardDrawn 以 Bound 实例化并明确传 CardPreviewStyle.None。Bound 仍施加，当前调用链到达 Preview(list) 的分支不可达。[原生调用者](../card-previews/direct/native-callers.tsv) |
| 011-RESOURCE-BIND、011-UI-OPEN、011-SCENE-OPEN | PCK 目录有 1,037 个场景。对旧审计已选的 26 个场景，分别读取实际外部脚本声明和节点 script、实例化 PackedScene 绑定，得到 65 个场景—脚本声明、115 个节点脚本绑定及 79 个节点实例绑定。首轮余下 1,011 个资源体。后续沿 79 条静态实例边补读 52 个场景体，选牌屏幕及直接依赖再增加 10 个。其余 949 个场景在这两项静态闭包之外。运行时信号、继承和间接打开窗口仍待查。[场景依赖补审](../scene-closure/README.md) 每个场景及 757 个由程序集注册或节点命名空间识别的类型各有一行。 |
| 011-TOP-BAR-BOSS、011-POTION-HOVER、011-REWARD-ROW、011-DUMMY-UPGRADE | 顶栏 Boss、药水槽、奖励按钮、升级预览这四个类型，已按相应窗口核实部分公开行为。完整类型仍开放。[顶栏](../inspection/top-bar-boss/README.md) · [药水槽](../inspection/potion-hover/README.md) · [奖励按钮](rewards/README.md) · [升级预览](../run-generation/encounter-members/encounter-rules.md) |
| 011-POTION-LIFECYCLE | Block Potion、Energy Potion 和 Fruit Juice 的取得、实际数值、使用、弃用及后继已追到原版。普通货架与待领实物已按当步窗口核实；持有瓶主说明及其他窗口仍有独立义务；这三种类型保持开放。MockDiscardAndAddShivsPotion 在常规单人局内不入槽，注册类型列为范围外，账户汇总仍可能包含该定义。[逐类型依据](../action-permissions/potions/simple-lifecycle.md) |

### 从原版注册补足界面类型

新增的顶栏候选已分别追到数值、房间、头像、进阶说明及 modifier 来源。总账中 `011-TOP-BAR-FLOOR`、`011-TOP-BAR-RESOURCE`、`011-TOP-BAR-CHARACTER` 和 `011-TOP-BAR-ROOM` 指向逐控件结论。商店的 `011-SHOP-POTION` 和 `011-SHOP-REMOVAL` 分别记录在售实物的查阅与消费服务的时点。各控件未核实的显示或执行路径继续开放。[顶栏逐项对照](../inspection/top-bar-controls/README.md) · [药水货架](../inspection/shop-potion/README.md) · [删牌服务](../selectors/deck-removal/README.md)

此前从顶层类型筛选 `MegaCrit.Sts2.Core.Nodes` 得到 717 项，实际顶栏 Boss、金币、生命等八个控件位于 `MegaCrit.sts2.Core.Nodes.TopBar`。现从原版 `Godot.AssemblyHasScriptsAttribute` 取得所有 709 个注册身份，与逐类型的 `Godot.ScriptPathAttribute` 双向核对，再加节点命名空间内 48 个未注册为脚本的辅助类型。类型身份保留原始大小写。相较旧表新增 40 项，包括这八个顶栏控件、其他命名空间的 15 个节点，以及 17 个字体效果等资源脚本。独立沿同版本原生 GodotSharp 的基类链查到 691 个游戏程序集内的 `Godot.Node` 派生类型，均在现在的 757 项内。原版及 fork 随附程序集的这份索引相同。此次只读程序集元数据，复用已有 PCK 目录和绑定清单，未重扫资源包。这些身份提供待解释的候选范围，其中也包含工具及测试入口，玩家在常规局中的实际可达性仍逐项裁定。[提取器](../model-index/Program.cs)

### 选择器与预览的覆盖范围

固定 DLL 的 210 个选择器直接调用位置均有局部归属。204 个已解释，另 6 个属于多人、测试、自动玩家或运行 modifier。这里覆盖该组调用点的原版语义；具体牌面的显示、并发窗口、复合 Hook 和桥接实际行为仍按各专题验收。

该预览分母共 87 个原生调用点，2 个在所列条件内已解释，7 个范围外，1 个分支不可达，77 个保持开放。

仍在跟踪的外部选择器调用中，奖励网格的提交次序已能单独核实。原版将 Room Full of Cheese 和 Sea Glass 的选择逐张加入永久牌组，地图的取得记录可区分所选次序。这个结论只限定动作参数和入牌顺序，两条成员仍保留对每次生成候选、选择叠层与入牌 Hook 后继的开放条件。[奖励网格来源](../selectors/README.md)

## 玩家请求和原生动作队列

固定原版程序集有 12 个 `GameAction` 子类型。对全程序集求继承闭包和 IL 引用，得到 24 个构造位置，以及普通入队、Hook 入队、直接入队三个入口的 18 个引用。构造也可以来自网络反序列化。每一行都保留完整签名、调用方和 IL 偏移。[队列成员](queue-members.tsv) · [提取器](../model-index/ActionQueueAudit.cs)

| 类型 | 单人局中的含义及与策略动作的关系 |
|---|---|
| PlayCardAction、UsePotionAction、DiscardPotionGameAction | 承接出牌、使用或丢弃药水。使用意图绑定手牌或槽位，在执行时重验。预先入队可能只留下未成功的请求。药水窗口随当前操作和目标变化。[药水窗口](../potion-windows.md) |
| EndPlayerTurnAction、UndoEndPlayerTurnAction、ReadyToBeginEnemyTurnAction | 结束回合由按钮或教程确认提交。按钮先禁用。单人 `CombatManager.AllPlayersReadyToEndTurn(turnState)` 在存在 turnState 时返回 true，`AfterPlayerEndedTurn` 因此保持禁用；多人未齐时才可出现撤销。准备敌方回合由结算生成。这些类型在同一程序集出现，只能为单人稳定策略导出一个结束回合动作。 |
| VoteForMapCoordAction、MoveToMapCoordAction、VoteToMoveToNextActAction | 本地选点涉及投票及实际移动，换幕通过本地 ready 请求。原生内部操作个数不能作为策略决策数。地图可选位置仍由当前幕的边、玩家位置及许可规则决定。[生成与路由](../run-generation/README.md) |
| PickRelicAction | 宝箱同步器接受可空位置。真正的取舍按揭示后可领遗物和可跳过条件编码。[宝箱分支](../../../../issues/bridge-003.md) |
| GenericHookGameAction、ConsoleCmdGameAction | 前者承接可以在效果中再要求玩家选择的 Hook 流程，后者来自开发控制台。Hook 内真正发生的子选择需沿各提供者追踪。开发控制台命令不属于常规单人局。 |

普通静默猎手首手可用 Survivor 与 Defend Silent 分开验证输入时点。Survivor 的弃牌选择会取消已预排且未执行的 Defend。等选择后再提交 Defend 可以成功结算。从零格挡和三点能量开始，两条路径分别为 8 格挡／2 能量和 13 格挡／1 能量，Defend 分别留在手牌和进入弃牌堆。前一种稳定后继也可以在串行策略中省去第二次出牌来得到。反例来自原版方法和可重算首抽，原版 GUI 输入尚未捕获。[预排见证](queue-timing/README.md) · [原版回合末队列屏障](../assembly-diff/queue-wait.md)

队列也有旁路。房间的锻造选择和战后卡奖可以在各自房间任务中直接等待选择，空闲的玩家动作队列在此时仍可结算药水。仅枚举 GameAction 会把许多真实决策漏掉。复验时从同一 DLL 运行 `NativeIndex.dll "$original_dll" --action-queue`，将 stdout 与 `queue-members.tsv` 执行 `diff -u`。程序集、方法实现或可见条件发生变化须重查对应规则。

## 重建与反证

总账输出前会核对每个规则及其入口名与当前 `rule-entries.json` 一致。同一原版 DLL 曾留下 35 个入口的旧提取结果，也有同为 57 项却把 Stone Cracker 归在旧规则的结果。这两份文件都不能用来更新当前总账。

使用父目录原有提取器生成 `native.json`、`native-pool-roots.json`、`pck.json`、`comparison.json` 与 `extras.json`。用相同 Mono.Cecil 0.11.6 构建本目录的 `extractor/RuleSites.csproj`。该程序读取 PE/IL 元数据，不运行游戏。规则入口名必须能解析到原版方法。另外按[激活提取器](activation/README.md)从同一 DLL 生成 hooks.tsv、sites.tsv 和 overrides.tsv，放入 "$work/activation"。

```sh
dotnet RuleSites.dll "$original_dll" rule-entries.json > "$work/rule-sites.json"
node ledger.mjs "$work" "$work/rule-sites.json" "$work/activation" --check members.tsv
node ledger.mjs "$work" "$work/rule-sites.json" "$work/activation" --summary
```

`--check` 对比已归档的成员表，分别报告来源新增、已失来源，以及同一成员的判定、规则或调用目标变化。三个方向均会触发非零退出。复验新 build 时先看差异，再审核后按需以 `--emit` 更新已确认的清单。工具还独立校验原 800 个同名覆盖和 210 条选择器调用的多重集合。虚槽来自该 DLL 内公共 Hook 可到达的状态机、委托体及私有辅助方法。非 Hook 入口、运行时补丁与跨效果组合另有各自的证据要求。

预览调用按调用者全签名、IL 偏移和被调重载与两个专项索引逐项求差。加入堆的每个 token 和 IL 偏移还须恰有一条来源。直接预览以独立提取的调用签名校核，并验证 Bound 链的唯一上游。固定程序集复算得到 6,247 行，其中 57 个规则入口。更改 `rule-entries.json` 后先重算 `rule-sites.json`。[加入堆复算](../card-previews/pile/README.md) · [直接预览复算](../card-previews/direct/README.md)

**验收结论**　机械分母的成员分类与规则追溯可以复验。11 号工单要求从合法开局递归推出全部可达例外和后继，当前证据只收束上述窄集合。该验收项应保持开放。schema 可基于已确认的 CLI 发布契约继续设计，将未知条件、公开缺失与隐藏事实区分并显式携带。
