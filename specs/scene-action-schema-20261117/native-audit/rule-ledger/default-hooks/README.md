# 固定原版中无模型覆盖的 Hook

Steam build `24724944`，原版 MVID `57785517-0b16-42b9-8b36-bad6fb28384b`，SHA-256 `9cb4f1ad8c9f284aa8fec3122ffd6d780bbf543d875c817abdd12ff63fbf12b4`。范围是同一原版程序集、正常单人局、无运行 modifiers 及第三方订阅。此证明限定于实际调度的虚槽和各直接消费者，后续效果继续由原版负责。

## 分母与中心账对接

从 148 个公共 `Hook` 根减去 [实际虚槽覆盖表](../activation/overrides.tsv) 中有覆盖的根，得到 17 根。独立读取 Mono.Cecil 全模块 9,760 个类型，追踪 `AbstractModel` 的递归子类和显式覆盖，得 1,686 个派生类型，其中 1,660 个具体类型、26 个抽象类型。沿公共根、编译器状态机、私有辅助方法与委托重新解析虚槽，得到同一 17 根。每根仅派发至一个 `AbstractModel` 基类虚槽，17 个槽均无固定程序集覆盖，包括抽象中间类。另逐条找出这 17 根的 22 个直接调用，未发现取得根方法地址的 IL。17 个槽本身的直接引用各只来自其根调度体。

[成员表](members.tsv) 的列为 `kind, hook, signature, token, offset, opcode, target, target_token, status, local_fact`，以 TSV 保存完整签名和原版 IL 偏移。`root` 描述完整公共根和默认槽及其实际 IL。`dispatch` 锁定根体或 `MoveNext` 到该虚槽的精确站点。`callsite` 锁定外部消费者，`completion`、`choice_context`、`subscription` 和 `subscription_reset` 记录默认值之外的真实操作。中央账可按 `hook-entry` 的完整签名和 `hook-callsite` 的调用者签名、IL 偏移及完整目标映射。

| 状态 | 可采用的结论 |
| --- | --- |
| `local` | 仅使用已核实的默认槽、根归约和该直接消费者局部含义。它可用于解释这一站点，不能自动给相邻 Hook、GUI 或后续动作上覆盖判定。 |
| `permission_reference` | 五根、七处消费者已有权限来源的解释，沿用其现有判定。该表核对原版虚槽和调用位置。 [权限根表](../../action-permissions/callers/hooks.tsv) · [权限消费者](../../action-permissions/callers/sites.tsv) |
| `boundary_open` | 已识别局部操作和直接后继，通知、选择上下文、实际激活组合及对外观测仍有独立边界。中心账可采用局部事实，保留该消费者的开放状态。 |

22 个直接消费者中，11 处可新采纳局部解释，7 处复用权限专项，4 处保留通知后继边界。链路上其余已核实的默认槽和派发位置都可引用。

## 可合并的默认归约

17 根各只使用 `guarded_combat` 或 `run_null_child` 的已核对监听名单。四个数值修正根依序将当前值传入槽，然后返回当前值。默认 IL 是 `ldarg; ret`，所以即使名单非空，归约也保留原值。九个布尔根按首个 veto 或首个许可短路。七个默认真根都采用全体同意，两个默认假根采用任一同意，两种结果也都适用于空名单。`ShouldAddToDeck` 和 `ShouldAllowTargeting` 同时将 `preventer` 写成 `null`。这些根不发送 `ExecutionFinished`。

| 公共入口 | 局部结论及原版下游 |
| --- | --- |
| `ModifyAttackHitCount` | `BeforeAttack` 已执行，然后以 `_hitCount` 为输入保留整数次数，根转 `decimal` 供循环。每轮仍会检查攻击者死亡和当前目标。 |
| `ModifyCardRewardUpgradeOdds` | 原版先抽 `NextFloat`，再查 `IsUpgradable`，非稀有牌还先叠加幕层项。此槽保持最后的比较阈值，既不省去 RNG，也不确定生成结果。 |
| `ModifyMerchantCardRarity` | 指定稀有度和按牌类抽稀有度的两个工厂都保留传入值。`ModifyMerchantCardPool`、人数过滤、依牌类回退、Shops RNG 和升级判定仍各自执行。 |
| `ModifySummonAmount` | `OstyCmd.Summon` 保留本次实际输入，零量早退和召唤、成长或复活分别沿原版。`SummonVar` 在允许全局试算时写 `PreviewValue`。只有实际可读的牌面可以提供该试算。 |
| `ShouldAfflict` | 此 Hook 不否决。战斗结束、无战斗状态及 `CanAfflict` 检查仍独立生效，实际附加或叠加仍由命令执行。 |
| `ShouldAllowAncient` | 进行中的 `InitialDescription` 不选该 Hook 的拦截用 `WAX_CHOKER.blockMessage`。选项生成进入真实子类，并保留 `DebugOption` 和空选项替换。仅由此 veto 导致的 `PROCEED` 单选分支在固定版不可用。 |
| `ShouldEtherealTrigger` | 原版 `DoTurnEnd` 先分出有 `HasTurnEndInHandEffect` 的手牌。剩余真正有 Ethereal 的实例均通过这个门，之后依次调用实际 `Exhaust`。其他来源对关键词和结算的改动仍生效。 |
| `ShouldGainStars` | 不增加星数否决。`GainStars` 的 `IsEnding` 检查、实际战斗资源写入和 `AfterStarsGained` 仍执行。 |
| 五个已有权限入口 | `ShouldAddToDeck` 和 `ShouldAllowTargeting` 无额外 veto，`ShouldProceedToNextMapPoint` 仍受其他地图及奖励按钮门约束。`ShouldAllowSelectingMoreCardRewards` 不授权同一奖励再选，`ShouldPayExcessEnergyCostWithStars` 不授权能量差额用星支付。 [现有逐点语义](../../action-permissions/callers/README.md) |

## 空回调之后仍发生的操作

另四个公共根的默认槽只有 `Task.get_CompletedTask; ret`。根等待每个默认任务时不因它挂起，但成功后仍为实际实例调用 `InvokeExecutionFinished()`。

| 公共入口 | 原版调用时点及仍开放的边界 |
| --- | --- |
| `AfterRestSiteSmith` | 选择非空、实际升级各牌之后，返回休息点操作成功之前发送完成通知。空选择不会到达这一处。 |
| `AfterRewardTaken` | `Reward.OnSelect()` 返回成功之后通知，随后才写 `SuccessfullySelected`。父奖励集移除和继续调用用其自身条件。 |
| `BeforeBlockGained` | 战斗可进行且生物未死时先发送通知。其后仍有 `ModifyBlock`、非负截断、`AfterModifyingBlockAmount`、实际格挡和历史写入、`AfterBlockGained`。 |
| `AfterSummon` | 真实召唤或增益、可能的复活回调与召唤历史之后通知。每个模型先 `PushModel`，等待默认槽，通知成功后 `PopModel`。这是共享选择上下文的真实栈变化，订阅者运行时仍能读到该模型在栈顶。`PopModel` 不在 `finally` 中，若订阅者抛错会走原生异常后继。零量早退不会到达。 |

`InvokeExecutionFinished` 是原生实例事件。固定程序集中的唯一外部订阅点是 `NPlayerHand.AfterCardsSelected`，绑定本次选择实际来源。`OnSelectModeSourceFinished` 恢复选中手牌控件和升级预览，然后从同一来源取消订阅。`AbstractModel.AfterCloned` 清空副本的事件。逐站点扫描保留这组添加、移除和清空。事件订阅与 `ModHelper` 的 run/combat 监听者扩展是两条独立路径。后者的两个注册入口没有原版托管调用或取得方法地址的引用，且当前 headless TestMode 启动不会载入外部 mod。局部默认回调本身无规则动作，整个 dispatcher 是否能省略仍需证明实际实例未被订阅，或证明订阅者在正在分析的窗口没有影响。这四根的普通 GUI 组合未在本次穷举。 [原生监听者构造](../activation/README.md) · [手牌确认生命周期](../../selectors/combat-hand/README.md)

## TestMode 与 fork 的局部核对

按原版方法 token 联结 17 个公共入口、默认槽、实际派发状态机和外部消费者，去重 59 个方法。它们没有命中已枚举的 TestMode 直接读点或 `NonInteractiveMode` 的间接读点，也没有命中标准 SDK Release `aab651d3d51a56f45c2707186cff1f7ec89ac5e518260f1e04e0fef564d8d879` 的 Harmony 目标。核对限于这些方法。CLI 仍通过本机 selector、奖励 `testSelector`、档案及房间入口和原生队列等待补偿接入。原版奖励与地图按钮使用上述返回值决定当前能否继续。桥接的动作域仍须按各自发布证据验证。召唤牌面、星数可见性、房间奖励和完成通知也各有上游及后继条件。 [TestMode 读点](../../test-mode/sites.tsv) · [运行时挂点与非 Harmony 绑定](../../runtime-patches/README.md)

## 复核

用[激活提取器](../activation/Program.cs) 重建根、派发站点和覆盖表，按根名取覆盖集合差。另沿继承、显式覆盖和生成体，按完整签名独立复算实际虚槽。用[调用提取器](../extractor/Program.cs) 得到所有直接 Hook 引用，并将该组 22 个调用与本表双向比对。通知和订阅用 Cecil 检查精确的 `InvokeExecutionFinished`、`add_ExecutionFinished`、`remove_ExecutionFinished` 与 backing field 操作数，用原版 ILSpy 确认上下文及可见条件。原生转场、异步订阅的具体激活及多个效果的后继留在本次证明范围之外。未启动游戏。
