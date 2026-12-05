# 动作意图与决策边界

本文中的 `src/schema/` 和 `tests/schema/` 指向历史实现与用例，可从退役前的提交定位。 [历史证据与提交](../../reports/rebuild-evidence.md#node-诊断与历史用例)

2026-11-18 · 在线决策与完整动作

本页定义公开合法域、执行与轨迹共用的完整动作。模型从引擎发布的动作入口和合法选择前缀中生成这些动作。 [模型动作路由](action-encoding.md)

执行器可以用一次或多次底层调用实现一个公开语义动作，须保持游戏规则、公开信息边界、实际效果与可用策略。旧 headless 操作用于查证现有游戏行为。

## 1. 操作表示意图，参数描述对象

| operation | 意图与参数 | 边界 |
|---|---|---|
| buy | 接受商店交易：shop_entry，服务需要时附cards | 买卡／遗物／药水／服务共用交易语义 |
| use | 使用持有资源：source、target | 卡和药水保留类型、费用、消耗与目标规则 |
| choose | 回答当前选择：selected及submit/cancel；参数化选项可附cards | 单选／多选、奖励卡／替代项／礼包共用选择结构 |
| travel | 选择行进目的地：destination | 地图路径决策单独表达，不塞进通用对象选择 |
| divine | 水晶球探查：tool、x、y | 坐标不是通用语义，不能因此与travel合并 |
| discard | 放弃持有药水：source | 当前仅作用于药水，不新增主动弃手牌能力 |
| end_turn | 结束当前回合 | 与离开场景、结束选择不同 |
| open_chest | 打开当前未开的宝箱 | 开启前有实质替代动作时独立决策，揭示后另选领取或放弃 |
| take_reward | 领取／开启一项奖励：reward | 可以继续产生后续选择，不保证立即完成领取 |
| skip_reward | 放弃一项奖励：reward | 不等于取消选择，也不结束其余奖励 |
| leave | 结束当前可退出交互：scope=room/rewards | 保留结束范围及放弃剩余奖励的后果 |

按完整意图划分操作类型。引用、目标和列表复用公共参数结构。

buy合并合理：它们接受同类交易。use合并合理：都是主动使用来源对象，类型由输入对象保留。choose的对象选择可以统一，数量和顺序由契约表达。travel拆出后，choose不再需要一个无关的map分支。

同一药水可use或discard，同一奖励可take或skip，不能仅按引用对象确定意图。leave结束当前交互，skip_reward只放弃一项后继续处理其它项。若当前只有一个合法leave范围，scope由契约填入，不要求额外预测。

## 2. 什么构成一次完整决策

不能只以“中间没有新信息”决定合并。只有以下条件同时满足，才能把准备步骤与目标选择收进一次完整动作：

1. 参数对象、价格、数量、顺序与联合合法性在提交前已公开可得，不引用未来产生的实例。
2. 被收起的中间阶段没有其它可利用的游戏行动机会；不能吞掉用药、退出或处理别项奖励的策略分支。
3. 打开／取消／重选不产生需要保留的收费、计数、触发或其它游戏变化；“不提交”确实覆盖原无效果取消。
4. 底层支付、触发、随机调用及其顺序不变。随机步骤本身不禁止合并，但不能让它本来影响的后续选择提前决定。
5. 合并的是同一游戏意图的准备过程，而不是仅因可预先规划就把两次独立游戏行动拼成宏。真实时间、等待、中断或回报若有规则意义必须保留。

因此两个choose可以属于不同决策；一次buy也可以启动产生新信息的后续choose。操作标签相同或同属一个流程，都不等于必须合成一步。

强制结算属于引擎推进。已归为强制的步骤必须连续执行到下一实质选择或真实终局，例如点击无替代的继续。这些内部步骤不生成策略动作、采样概率或额外轨迹步。保持原生费用、触发、随机调用及其顺序。自动推进规则绑定 `publication_id`，局内禁止切换。

候选数量与选择数量分别判断。单个候选若还能跳过、取消、离开或先执行其他会改变结果的动作，该决策仍有分支。游戏规则证明确实没有候选时可以按原生空结果推进。观测不到已存在的候选属于覆盖问题，应报告具体缺失分支。

## 3. 已核实的具体边界

| 当前流程 | schema表达 | 判定依据 |
|---|---|---|
| 普通商店删牌（无可插入动作） | buy(removal_service, cards=[card]) | 当前价格与全deck已公开；可删过滤无RNG；成功选择后才收费／删牌／计次 |
| SMITH（无可插入动作） | choose(selected=[option], cards=[...]) | 当前可升级牌及SmithCount可公开；升级预览来自当前实例clone；选完后才升级 |
| COOK（无可插入动作） | choose(selected=[option], cards=[card1,card2]) | 当前可删牌中恰选两张，按提交顺序移除并增加最大生命值 |
| CLONE | choose(selected=[option]) | 无玩家选牌：实际克隆所有带Clone附魔的牌，不新增任选卡能力 |
| Acrobatics | use(card) → 公开抽牌后 → choose(弃牌) | 抽到的牌及新手牌在出牌前未知 |
| Discovery | use(card) → 公开生成候选后 → choose(卡) | 具体三张候选由出牌后的RNG产生 |
| 单人宝箱 | 必经开箱自动处理，有实质替代动作时发布 `open_chest`；揭示后发布 `take_reward`／`skip_reward` | 原生 Proceed 可放弃已揭示的遗物。开箱触发可能受先用药等游戏行为影响 |
| 普通和假商人 | 按当步原生权限发布 `use(Foul Potion, null)` | 目标是唯一隐含商人。免费收起库存可归入使用准备，假商人命中后进入战斗 |
| Trial `DoubleDown` | `choose([DoubleDown])` 表示确认主动弃局，返回 `abandoned` | 选项走原生 Proceed 分支直接打开确认，拒绝只关闭。确认调用 `RunManager.Abandon()`，即使显示死亡也不进入胜败训练 |

前四条并不吞掉实际升级／移除后的Hook。Hook若又产生奖励、随机结果或新的选择，就在那个边界发布新观察与选择。SMITH/COOK也不意味着所有休息选项都可以预先绑定任意牌。

普通删牌、SMITH、COOK 的父选项根据当步的实际权限使用一种提交方式。没有可插入的行动时，父页直接提交牌参数。可以打开原生选择后使用或丢弃药水时，父页的 `card_argument.submission="open_selection"` 对应唯一的无牌参数动作。打开后以子决策发布候选和此时能结算的药水动作。用药可以改变生命或药带，也可以改变下一步选择。完成候选选择后才继续父流程。免费预览与撤选仍属于参数准备；能够结束已启动父流程的取消保留在真实待决选择中。[单人药水窗口](native-audit/potion-windows.md)

现行 COOK 父参数发布 `card_argument.order: "ordered"`。直接提交时，`cards` 的顺序就是 `choose_option.indices` 的顺序。独立选牌开放时，同一顺序由原生子页的有序选择契约约束。两条实测路径选中同两张永久牌，分别以 `2,0` 折叠提交和 `0,2` 在子页提交。重新进入地图后，公开历史保留了相反的移除顺序。普通商店单张删牌和 SMITH 使用各自的选择契约。 COOK 实帧检查（`tests/schema/choose-one-actions.mjs`）

## 4. 合法域直接由新契约给出

ActionSpace不再是“旧IR逐行改名”。它发布当前可用的ActionRule：

| rule.kind | 唯一约束来源 | 可生成的完整动作 |
|---|---|---|
| finite | 该rule的legal列表 | use、普通buy、单项choose、travel、divine、discard、end_turn、open_chest、take/skip_reward、leave |
| pending_cards | 当前CardSelectScene.selection | choose(selected)或允许的cancel |
| purchase_cards | 当前RemovalService.card_argument | buy(shop_entry,cards) |
| option_cards | 当前SMITH/COOK条目的card_argument | choose(selected=[option],cards) |

CardArgument 发布候选引用、有效 minimum/maximum、顺序和可查变化预览。SelectionContract.ui 记录发布的 hand 或 grid，order 记录完整动作是否区分选择顺序。maximum 已结合本页候选数，原始请求上限留在来源证据。

原生 Pael’s Tooth 对已选实例按卡牌定义 ID 稳定排序。只有明确发布 `prompt.submission_order_normalization: "definition_ordinal_v1"` 的有序永久牌组选牌页才启用这一约束。当前已验证范围为超过五个候选、恰选五张且无独立取消的 v3 网格页。规范提交跨定义按 ID 非降序，同定义的不同实例可按任一相对顺序提交。候选照原页顺序发布，历史记录规范提交的实例序列。 [选牌前缀](action-encoding.md#2-合法前缀与变长选择)

固定 fork 的有限行和 `prompt` 分别保留为证据。普通 `choose_option` 映射当前选项，水晶球同名命令按已发布的 `tool,x,y` 联合映射 `divine`。`select_map_node` 的 `row,col` 取动作行，地图的连边只说明拓扑。带药水目标的行按 `source,target` 绑定，隐式目标保持 null。卡牌待决只由 `prompt.kind=card_select` 推导，兼容别名按实际效果合并。已发布但执行条件不一致时，按缺口处理相应决策。 [固定 CLI 动作与约束](cli-publication-v4.md#可执行分支和选择约束)

同一语义动作不能在多个rule中重复发布。参数化服务／选项不同时以无参数finite动作发布；否则会产生同义的两条策略路径。有限单选的submit、唯一作用范围和已由对象确定的类型可由编解码器填入，不作为额外预测任务。

这些rule是当前具体意图的封闭约束，不引入任意参数袋或递归命令树。新增一种真实游戏参数结构时明确扩充schema，不能靠隐藏“原生args”继续执行。

## 5. 观察必须支持这些回答

`CardArgument.candidates` 使用本步 `card_refs` 中指向永久牌组的具体实例键。同组有多张合法牌时，每张保留各自的键和预览。普通删牌只含当前真正可删牌，SMITH 只含可升级牌，COOK 的 minimum 和 maximum 都是 2。候选顺序沿用游戏交互契约。

`CardChangePreview` 指向当前实例，并给出该实例的合法公开变化预览。升级预览使用当前实例的费用、附魔及其他状态，未公开字段保留其可用性状态。

use.target=null只表示没有提交显式对象目标。自身、群体、随机和隐含商人目标依对象规则解释，不把它们强制当成Self。若schema发布显式目标，目标必须在本步公开描述且符合真实游戏目标域；不被旧target_index只寻址敌人的结构限制。

## 6. 执行、记录与概率

DecisionSnapshot 发布当前观察与 ActionSpace。实例路由由执行器维护。ActionSubmission 绑定本局当前决策及唯一请求 ID，执行器按当前规则校验并执行完整动作。纯准备步骤和自动结算位于同一个执行边界内。

`advanced` 和 `terminal` 回执直接提供真实后继。`abandoned` 记确认为原生弃局的末次提交，`rejected` 表示确定未执行，`interrupted` 可带已观察到的部分效果。 [执行规则](reference.md#7-动作合法性与执行)

后继若要求玩家回答新公开的选择，`advanced` 返回该选择快照。Acrobatics 的出牌转移包含已经发生的抽牌和当前弃牌候选，弃牌效果由下一次 `choose` 执行产生。费用、触发和随机顺序归实际发生的执行边界。

在线行为策略在根动作域和引擎实际发布的各选择前缀内分别归一化，累加真实选中项的对数概率。唯一合法后继的对数概率为零。变化、TD 和 MC 分别按真实执行和进度派生。 [完整动作概率](action-encoding.md#3-完整动作概率)

## 7. 原生依据

| 决策 | build 24724944 来源 |
|---|---|
| 普通商人删牌 | `CardModel.IsRemovable`、`CardSelectCmd.FromDeckForRemoval`、`MerchantCardRemovalEntry.OnTryPurchase`、`OneOffSynchronizer.DoMerchantCardRemoval`。 [价格](../../vendor/sts2-cli/src/Sts2Headless/AutoSpireNoncombat.cs) · [公开牌组](../../vendor/sts2-cli/src/Sts2Headless/AutoSpireObservation.cs) |
| 休息处 | `CardSelectCmd.FromDeckForUpgrade`、`SmithRestSiteOption.OnSelect`、`NUpgradePreview`、`NDeckUpgradeSelectScreen`、`CookRestSiteOption`、`CloneRestSiteOption` |
| 出牌后发布选择 | `Acrobatics` 先抽后弃，`Discovery` 先生成后选 |
| 宝箱、假商人与弃局 | `NTreasureRoom`、`SkipRelicLocally`、`FakeMerchant.FoulPotionThrown`、`Trial.DoubleDown`、`NAbandonRunConfirmPopup.OnYesButtonPressed`、`RunManager.AbandonInternal` |

新执行接口应以定向用例核对这些边界。 [公开接口覆盖与缺口](../../reports/rebuild-evidence.md#公开接口覆盖与缺口)
