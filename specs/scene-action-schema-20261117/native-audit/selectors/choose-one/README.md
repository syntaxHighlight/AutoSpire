# 固定原版的选一张牌界面

本文中的 `src/schema/` 和 `tests/schema/` 指向历史实现与用例，可从退役前的提交定位。 [历史证据与提交](../../../../../reports/rebuild-evidence.md#node-诊断与历史用例)

Steam build `24724944`，原版程序集 SHA-256 `9cb4f1ad8c9f284aa8fec3122ffd6d780bbf543d875c817abdd12ff63fbf12b4`。表中 13 处 `CardSelectCmd.FromChooseACardScreen` 已逐项追到原生调用者、候选工厂和选牌后继。其中 12 处可在普通无 modifiers 的本地单人路径调用，Massive Scroll 的普通来源限制在多人。`false` 调用为 Abundance、Knowledge Demon 和 Toolbox。逐项列出独立实帧与仅查源码的边界。 [调用表](sites.tsv) · [原版调用分母](../members.tsv)

## 原版边界和桥接

- 0 张在撤销结束回合准备、发出选择信号和建立界面前触发 `ReportSoftlock`，记录错误后返回 `null`。这是原生兜底。超过 3 张在界面之前抛 `ArgumentException`。
- 1–3 张进入真实界面时均保持等待。界面依次从当前 `CardModel` 构造可点卡，使用 `PileType.None`、`CardPreviewMode.Normal`。点牌结束并返回该实例。右击查看和战斗牌堆 Peek 不提交。`canSkip` 决定 Skip 是否连接并显示，只有有效 Skip 正常返回空列表，继而由调用方得到 `null`。界面被拆除时未完成的任务会取消，和按 Skip 后恢复原操作有不同后继。
- `CardSelectCmd` 的全局 `Selector` 和本地测试 `LocalSelector` 分支，都将区间 `0..1` 传给 `ICardSelector`。桥接在 `CaptureSelectionPreferences` 取被调方法的实际 `canSkip`，`CardSelector.GetSelectedCards` 把 `false` 还原成 `1..1`，保留单候选时的人工提交。当前选择命令按实例引用及其原索引绑定，普通命令 `skip_select` 和空 `indices` 收敛为同一个空答复，仅允许最少张数为 0 的提示。B 将已绑定提示投影为 `pending_cards` 域；模型动作仍受同一 `min_select/max_select` 约束。 [A 参数捕获](../../../../../vendor/sts2-cli/src/Sts2Headless/AutoSpireCompatibility.cs) · [A 选择器](../../../../../vendor/sts2-cli/src/Sts2Headless/Simulation/RunSimulator.CardSelector.cs) · B 路由（`src/schema/cli-actions.mjs`）

此核对只涉及稳定提交、候选与后继。原 UI 的开窗、按键冷却、选择前队列撤销、牌面几何和真实过程时间仍分别由其原生和桥接证据覆盖。 [选择和队列](../README.md)

正常游戏另有一条自动分支。Whispering Earring 在 `AfterAutoPrePlayPhaseEnteredLate` 的自动出牌作用域内压入原生 `VakuuCardSelector`。这是固定版唯一的 `PushSelector` 调用。`Selector` 读取栈顶，`VakuuCardSelector.GetSelectedCards(options, 0, 1)` 取列表第一张并完成。被它实际打出的 Abundance、Discovery、Quasar、Splash 走自动选择，候选仍由各卡的原生工厂生成。Toolbox 的 `BeforeHandDraw` 先于该自动出牌作用域，Knowledge Demon 从敌方回合调用选择。桥接通过 `UseSelector` 安装底层选择器。`CaptureSelectionPreferences` 只保存参数，改写选择上下文的补丁限于手牌和战斗牌堆入口。`FromChooseACardScreen` 保留原生栈顶分派，出耳环作用域时恢复原选择器。 [原版选择器栈调用](../members.tsv) · [桥接选择器安装与释放](../../../../../vendor/sts2-cli/src/Sts2Headless/AutoSpireSimulatorLifetime.cs)

## 候选数量及选择的影响

战斗工厂 `GetDistinctForCombat` 先查测试注入，再按人数和 `CanBeGeneratedInCombat` 过滤，排除 Basic、Ancient、Event 并 `Distinct`。`IEnumerableExtensions.TakeRandom` 对当时源集合做 `ToList().UnstableShuffle(rng).Take(count)`，随后为目标玩家创建本场 `CardModel`。正常调用都使用 `RunState.Rng.CombatCardGeneration`。已发选项是这一轮真实构造的牌。以后读取或提交使用同一批次。测试 override 路径、Discovery 和 Splash 的 Mock 字段仍属独立范围。

从固定牌池索引排除全部有 epoch 条件的牌和 `MultiplayerOnly`。只数 `Common/Uncommon/Rare`、CombatRandom 为真的行即可给出保守下界。五个角色池分别有 69、69、70、69、71 张，任一池至少 23 张 Attack、24 张 Skill、13 张 Power。无色池至少 36 张。Splash 在一个已解锁角色池时仍用该池，在多个时移除当前池后至少还有一个；这些已证明池足以满足普通 3 张战斗选择。Knowledge Demon 的源是三对固定定义，每次对位于本次效果中的存活目标生成 2 张。普通单人路径的 0 或 1 张是界面合约边界，未在上述正常战斗源中找到可达样本。 [牌池定义和解锁](../../run-generation/card-sources/README.md) · [下界与调用清单复算](recompute.mjs)

Neow 的三个遗物经 `RelicOption → RelicCmd.Obtain → AfterObtained`，遗物先入库存，等待选牌再从古神选项完成。`MassiveScroll.IsAllowed` 要求多人，且 `IsAllowedAtNeow` 默认委托给它。Hefty Tablet 的未锁角色 Rare 下界每池 22 张。Lead Paperweight 的无色 Uncommon 和 Rare 下界是 28、10。两条使用 `CreateForReward`，依次生成指定数并用此前原定义当黑名单，耗尽时在工厂内报错。各调用传 `Source.Other`，未设置 `IsCardReward`。固定无 modifiers 的 `DingyRug`、`PrismaticGem` 因 flags 跳过改池，`LastingCandy` 因 Source 非 Encounter 跳过改列表。不同的奖品选项可影响卡级别，Hefty Tablet 明确关升级抽签。一般战后产物的卡奖 reroll 和继续动作属于其他入口。

- Abundance、Discovery、Splash 和四种同族药水让选中的牌本回合免费。Quasar、Toolbox 保留当时费用。Abundance 在选择前尝试升级每个候选，Splash 或 Quasar 只在原出牌已升级时尝试升级。Deck 库存、Combat 实例及使用者和持有者的归属以具体工厂和真实放入堆为准。`AddGeneratedCardToCombat` 发起 Hand 放入，满手可重定向到 Discard。
- 药水 `UsePotionAction` 先验证实际槽与目标。`PotionModel.OnUseWrapper` 在发出选择前 `RemoveBeforeUse`。Skip 保留已用药水的处理，不生成卡。Toolbox 的强制选择发生在真实首回合 `BeforeHandDraw`，之后恢复当次开场抽牌。
- Hefty Tablet 即使 Skip 也会产生永久 `Injury`；成功选择则先放入选中的 Rare，再放入 Injury。Lead Paperweight 和 Massive Scroll 的 Skip 无新增牌。三者仍保留遗物并在有当前地点记录时标注未选项。
- Knowledge Demon 的 `ChooseCurse` 对死亡目标返回。存活目标按 Curse of Knowledge 的实际施放计数得到 `Disintegration` 6／7／8，以及对应的 `Mind Rot`／`Sloth`／`Waste Away`，都属于本次战斗。选中项调用自己的 `IChoosable.OnChosen` 施加同名 Power。若返回 `null`，调用者只跳过该 Power，外层在当场战斗仍存活时照常推进施放计数。必选界面将这个正常绕过排除。

## 实帧与复算

现有 `Observation.Checks <fork> choose_a_card` 的成功输出包括 Abundance 的强制 `1..1`、两种空输入拒绝、选中后的实际升级牌进入手牌，Discovery 的可跳 `0..1` 和两种空输入恢复战斗，以及同一原生命令仅 1 张时仍等待真实提交。复用该有界证据。 [原有原生检查](../../../../../vendor/sts2-cli/tests/Observation.Checks/NativeCombatObservationChecks.cs)

Knowledge Demon 和 Hefty Tablet 实帧的生产者为 `77d9f898fab4278a2b44431b64d6f8c402d08b832bd6fa823816d24aaf6e061e`。耳环实帧来自稍后同原版游戏程序集的构建 `e3a8555360864fceb88fff72976e8c25bede22c40e28dee12ba2c35862ac9496`。

- Ironclad 种子 `choose-one-knowledge-demon` 用调试入房定位 `KNOWLEDGE_DEMON_BOSS` 真实战斗。`end_turn` 打开两项 `1..1`，`skip_select` 拒绝，`get_state` 的同一修订保留原候选。提交索引 0 后进入第 2 回合，玩家得到数值 6 的 `DISINTEGRATION_POWER`，两张临时候选均没有进牌堆。自然第二幕的可达入口依据 Hive 遭遇池索引。 [原生遭遇池](../../run-generation/members.tsv)
- Ironclad 种子 `cauldron-native-4` 复用此前已确认会出现 Hefty Tablet 的 Neow 起始选项。点击后实际提示 `0..1`，三张 Rare 均未升级。`skip_select` 回到地图，保留已获得的遗物，永久牌组只多一张 Injury。未选历史行与选到 Rare 的后继仍以调用者源码为依据。
- Regent 种子 `whisper-native-call-0` 用调试准备仅设置实际首回合所需遗物和牌组，再提交真实地图旅行 `(1,1)`。Divine Right 在进房时给 3 星以满足 Quasar 的 2 星费用。一次旅行中四种牌全由原生耳环打出。按原生选择日志、牌堆结果和来源规则，Quasar→Restlessness，Discovery→Seeking Edge，Abundance→Arsenal，Splash→Drain Power。正式响应是首回合 `combat_play`，公开了实际入堆的牌和在场 Power，没有选择提示、offer 候选或额外披露。诊断 stderr 只为核验实际选择，不进入模型观察。耳环的原有气泡仍在该旅行回应上。选中牌随后生成、飞牌或再次自动打出的短暂画面须由各自入口确认。 [预览入口边界](../../card-previews/direct/README.md)

其余调用源、第二及第三次施放、多人流程未逐一运行。`node recompute.mjs` 复算双向集合、`scope` 列和下界。`node check-captures.mjs <Knowledge Demon JSON> [Hefty Tablet JSON] [Whispering Earring JSON]` 复验已有的原生事务。Knowledge Demon 样本的 `identity`、`before`、`prompt`、`reject`、`cached`、`response` 分别取 `autospire_runtime_identity`、`enter_room`、`end_turn`、`skip_select`、`get_state`、`select_cards` 的回应。Hefty Tablet 样本用 `identity`、`before`、`command`、`prompt`、`response` 保存身份、起始选项、实际 `choose_option` 指令、选牌提示和 Skip 后继。耳环样本用 `identity`、`before`、`travel`、`after`、`cached`、`log` 保存实际旅行及单独诊断日志。 [复算入口](recompute.mjs) · [实帧检查](check-captures.mjs)
