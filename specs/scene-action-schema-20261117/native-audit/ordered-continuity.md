# 战斗对象的公开引用与有序连续性

固定原版为 Steam build 24724944，游戏程序集 SHA-256 为 `9cb4f1ad8c9f284aa8fec3122ffd6d780bbf543d875c817abdd12ff63fbf12b4`。本次沿公开决策、原生牌区写入和战斗对象生命周期核对。训练变化标签的语义以 [观察变化规格](../observation-change.md#对齐与可见性) 为准。

## 已验问题与发布边界

旧 CLI 用 `ConditionalWeakTable<object, ObservationIdentity>` 在同一个 `RunSimulator` 内为 CLR 对象分配随机 GUID。GUID 与抽牌顺序无关，但同一对象离开公开区域后仍保留旧键。因此，索引只限当前修订以及 `continuity=false` 均无法消除键本身泄漏的对应关系。JS 对手牌、play 和选择中的内联牌使用收到的引用，公开观察及其轨迹可以比较这些值。 [旧引用来源及当前发布](../../../vendor/sts2-cli/src/Sts2Headless/AutoSpireObservation.cs) · [模型观察投影](../../../src/schema/cli-observation.mjs) · [执行与续局](../../../vendor/sts2-cli/src/Sts2Headless/AutoSpireRunReuse.cs)

旧 Release `af178c5d22439106075ae61db057a439d5b7e60c19f97a69d1da4bc26cb9f40d` 的现存普通帧 `.local/bridge-20261118/final-default-integrated.jsonl` 复现该问题。Ironclad A0，种子 `ADVANCE-PROBE`，受控五张 BLUDGEON。首战回合一打出一张后，四张留手、一张在弃牌、抽牌堆为零。实际 `end_turn` 弃牌、打乱这五张，再一并抽入回合二。五个旧键仍全部出现，四个手牌键看似横跨两个端点保留。同一牌面在两端重复，不能从画面恢复哪一张曾处在哪个位置。由旧轨迹的原始字节无法补出可靠的公开连续性。

当前活跃战斗发布以 `autospire.card_ref_scope=combat_decision_v1` 表示别名作用域。非永久牌组的卡牌，包括手牌、play、可查堆和该战斗中的候选，在每个新发布中分配新别名。同一帧只有一份对象到别名的映射，卡牌数值的主体、前景候选、有限动作和对应原生索引使用同一引用，附魔和灾厄引用也随父卡别名变化。永久牌组的实例和非战斗原有引用沿用已有语义，保留 Astrolabe 等披露对前决策的永久牌组引用。已有 `get_state` 缓存继续使用同个原始决策和同组别名。 [作用域](../../../vendor/sts2-cli/src/Sts2Headless/AutoSpireCombatCardReferences.cs) · [发布与缓存](../../../vendor/sts2-cli/src/Sts2Headless/Program.cs)

原版 `Player.PopulateCombatState` 逐张调用 `CombatState.CloneCard`，在新实例中设置 `DeckVersion`，再初始化洗牌。CLI 以永久牌组的实际对象成员关系判断作用域，不公开这个克隆反向指针。公开且可辨识的独特牌面仍完整显示。牌面可辨与能跨混合区追踪一个底层副本是两个条件。`get_state` 保留观察，执行进展与其他回执字段仅随实际提交返回。

抽牌堆仍不发抽取位置，原始展示行按独立随机别名排列。同一牌堆选择网格若同稀有度、标题和定义无法证明相对展示顺序，当前选择为并列组产生独立排列。这样既不用真实抽取顺序或旧机器身份解并列，也不消耗游戏 RNG。候选在该实际待选窗中按所发布的列表派发。非并列项继续由已证的原版排序决定。 [抽牌堆网格](../../../vendor/sts2-cli/src/Sts2Headless/Headless/Compatibility/CombatPileChoice.cs)

旧运行缺少作用域标记时，可逐帧保留公开观察和原生动作路由。已有投影归档也可能携带可跨步追踪的战斗键。`createCliHistory` 在首次涉及这类引用的边界截断模型可用的前缀，之后 `policyInputSource()` 持续返回 `null`。采集器记录首个受影响的 revision 并剔除整局训练资格。替换旧键无法补证它们在隐藏区域中的顺序或可见连续性。[旧原始帧和旧投影归档](../../../tests/schema/old-card-history.mjs)

## 可证明的连续性范围

同一底层对象、同一场景区块和同一公开期间是三个条件。场景与原生对象的充分证据缺失时，精确变化仍可用整块设置，定宽变化目标也照常使用已确认的前后公开值。三个连续性位各自独立，不能用其中一个作为整局资格条件。

| 区块 | 可证的原生来源 | 需要切断身份或补证的路径 |
| --- | --- | --- |
| 手牌 | `CardPile.AddInternal/RemoveInternal` 有对象实参。一次公开动作只使其余手牌位置移动时，若有证据证明剩余实例一直在公开手牌，才可将它们配对。原版 `NPlayerHand` 的当前持有与图形队列也会移动，列表下标变化本身不意味着替换。 | `CardPileCmd.Add` 能携同一对象离堆、跨堆、静默移入或把超出容量的牌落到弃牌。普通抽牌前 `ShuffleIfNecessary` 可调用 `Shuffle`，将弃牌加回带乱序的抽牌堆。只比较端点或监听 `ContentsChanged` 均漏掉同一动作内的静默往返。手牌 Retain、离开后又返回、生成相同定义副本要分别验证。 |
| Play | `CardPileCmd.AddDuringManualCardPlay` 移原对象到 play，原版 `NCombatUi.GetCardFromPlayContainer` 可从显示节点读到同一牌。某些执行暂停会公开仍在场的牌。 | 原版 Tween、手牌节点或队列与 play 容器的迁移、移出/临时牌消失以及 `CardCmd.Transform` 更换同位实例均需区分。当前 fallback 的全部 play 模型行并未证明在每个叠层都能连续看到其画面。 |
| 敌人 | `CombatState.CreateCreature/AttachCreature` 建立新对象并分配 CombatId。`AddCreature` 加入列表，`SortEnemiesBySlotName` 和 `SetEnemyIndex` 可重排。原版 `NCombatRoom.GetCreatureNode` 用节点的 Entity 关联具体对象。若同场战斗的两次公开面之间无移出、可见性中断或替换，可保留原对象的公开对应。仅不可被选为目标不表示原版隐藏了该敌人。 | `RemoveCreature/CreatureEscaped`、`CreaturesChanged`、`CurrentHpChanged`、`HealInternal` 的 `Revived`、重建节点、场景遮挡、离开战斗均可能中断。原版 Decimillipede 的 `ReattachPower` 阻止所属节段移出，稍后对原对象调用 `CreatureCmd.Heal`。CLI 的 `IsAlive` 过滤可以省略并再发同一对象，原版可能仍显示不可交互的死亡节段。此例需要独立的公开画面和发布范围证明。槽位、显示顺序、名字、定义与 CombatId 都不单独证明可见连续性。 |

原版 `CardPile.RandomizeOrderInternal`、`MoveToTopInternal`、`MoveToBottomInternal` 直接重排列表，`CardPile.Clear` 可静默移除，`CardPileCmd.Shuffle` 在新列表上调用 RNG 和原生 Hook 后重新加入。原版战斗牌由可变模型或克隆创建，`CardCmd.Transform` 用替换对象写入相应牌堆，并可能留下始末相同的公开描述。完整事件方案至少要覆盖上述写入、原版面板的可查范围变化，以及一个原生操作内的中断和再公开。当前采用单次发布局部别名，代价是当前仍不能用所见实例执行有序精确编辑，即使某些公开动作的实际连续窗口足够清晰。 [原生 TestMode 的通知和画面差异](test-mode/README.md) · [战斗牌堆查阅](../../../vendor/sts2-cli/src/Sts2Headless/AutoSpireObservation.cs)

首批可证明的严格窗口限定为同一活跃 `CombatState` 的连续两次稳定公开发布之间。需要对同一牌保持在同一可查牌区，或同一敌人一直存在且可辨认提供因果证据。进入隐藏混合区域会中断实例对应。读档、跨战斗、调试替换、异常或缺失的直接后继要重新建立窗口。两端名称相同或同一时刻的索引相等不构成因果证据。历史上的独立诊断会话只为相应有序变化提供整块语义。 [会话证据](../../../src/schema/cli-session.mjs)

2026-11-29，Python 生产协议接入 `entity_continuity` 执行证据。C# 在已完成且动作队列排空的公开战斗边界记下手牌、play 和敌人的原生对象顺序。实际动作期间记录原生移出、敌人生命归零、移出战斗及重置。成功发布后只写前后区块行号和已证实离场。行号、同修订别名及资产摘要各有独立作用域。待选遮挡、恢复及跨战斗暂不证明对应。真实牌堆清空、洗牌及同对象静默往返，和真实敌人离场、留场及复活均有原生定向检查。 [实现](../../../vendor/sts2-cli/src/Sts2Headless/AutoSpireEntityContinuity.cs) · [原生用例](../../../vendor/sts2-cli/tests/Observation.Checks/NativeCombatObservationChecks.cs) · [回执](../protobuf.md#当前-python-引擎协议)

## 定向验收

- 同样五张牌重演第一回合出牌和第二回合抽取。两次发布的所有非永久牌组键无交集，原生索引仍选中正确的手牌。同修订只读查阅与原决策内容一致，永久牌组引用稳定。无战斗的帧省略作用域标记。
- 后续的因果证明需添加同位新牌、重复同牌、静默往返、暂时无权查阅、相同名字敌人的替换、实际死亡或逃跑、跨场景以及明确的公开位置平移。每条转移要单独说明哪些集合拥有连续性证据。先做真实观察和合法命令校验，再核对共享存取与变化标签。

Release `c9c01b553fc049b71d188d9c740275add842c00363adca3fec40015b6d60cf34` 加载固定原版 DLL，实测普通与紧凑均通过上述五牌回归。原生检查另验证并列的抽牌候选仍绑定实际索引，Dredge 正序与逆序得到不同的实际手牌位置，Abundance 战斗待选三行及 Hidden Gem 的公开 Replay 正确。Dismantle 的附魔引用随父牌别名换发，其参数仍指向同帧附魔。此次没有对所有图形过渡做可见性验收。 [原生定向检查](../../../vendor/sts2-cli/tests/Observation.Checks/NativeCombatObservationChecks.cs)

可用已构建的原版 CLI 运行 [短回归](../../../tests/schema/card-identity.mjs)，默认和紧凑各消费一次两回合定向战斗。需要留存时以 `AUTOSPIRE_CARD_IDENTITY_CAPTURE` 指向已建立的本地目录。已有相同目录的 `default.json` 和 `policy.json` 时，用 `AUTOSPIRE_CARD_IDENTITY_FIXTURES` 直接回放，不再运行游戏。

```sh
AUTOSPIRE_CARD_IDENTITY_CLI=/absolute/path/to/Sts2Headless.dll \
  AUTOSPIRE_CARD_IDENTITY_RUNTIME="$PWD/.local/runtime/dotnet/dotnet" \
  node --test tests/schema/card-identity.mjs
```

## 局部发布成本

对同一 Release 的六个已捕获战斗帧，只移除 `card_ref_scope` 重编码原帧。标记每帧增加 38 字节。原版格式的牌引用仍为 32 字节。无附属牌面时，普通三帧为 36,923–40,169 字节，紧凑三帧为 30,998–33,766 字节，均不含行末换行。实际发布附魔或灾厄时，附属引用每出现一次分别增加 12 或 11 字节。

另以 .NET 9.0.20 直接调用同一产物的 `ObservationRef` 和 `CombatCardPublication`。复用五个永久、五个战斗对象，按第一张捕获帧的形状做十次牌引用和五次动作引用查找。预热 20,000 次后交替顺序测七组，每组 100,000 次。

| 局部路径 | 当前线程分配每次 | 耗时中位数 |
| --- | ---: | ---: |
| 作用域外已预热的旧 weak table | 0 B | 0.136 µs |
| 新作用域和相同引用查找 | 1,240 B | 1.415 µs |
| 仅构造和释放新作用域 | 416 B | 0.128 µs |

这一对照只计分配作用域、生成和查找引用。实际原生推进、其余观察组装、序列化、IPC 和训练吞吐未纳入，不据此估计整帧性能。
