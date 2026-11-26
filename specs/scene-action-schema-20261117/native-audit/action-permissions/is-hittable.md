# 稳定战斗中可选中的敌人

在 Steam build 24724944 的固定原版、常规单人、已完成先前动作的战斗输入窗口内，未找到被 `IsHittable` 额外排除的敌人。源码核对覆盖同一程序集的全部复活标记直接写入和现生命直接写入，并按生命回升路径检查复活所有者。

原版 `NTargetManager.AllowedToTargetCreature` 检查目标类型、阵营、存活与本次调用传入的筛选，`OnCreatureHovered` 再调用 `ShouldAllowTargeting`。该 Hook 在固定原版没有覆盖，默认允许。`NTargetManager._Process` 会在悬浮目标变得不可命中时取消定位。`Creature.IsHittable` 需要 `CurrentHp > 0` 且全部活跃 `ShouldAllowHitting` 监听者同意。fork 在 [`AutoSpireObservation.AddAutoSpireObservation`](../../../../vendor/sts2-cli/src/Sts2Headless/AutoSpireObservation.cs#L528) 生成敌人动作候选时枚举存活敌人，按原生 `CardModel.IsValidTarget` 和 `PotionModel.IsValidTarget` 过滤。两者的 `AnyEnemy` 目标守门都检查阵营和存活。

就额外命中条件而言，共同通过的集合是满足原生目标守门的存活敌人。施加命中条件只能令集合缩小。源码中可能缩小集合的状态是目标拥有活跃的 Adaptable、Illusion 或 Reattach，目标仍处于复活标记，且 `CurrentHp > 0`。`DieForYouPower` 对存活目标恒允许。另两个覆盖属于 Mock。见 [许可条件索引](conditions.tsv)。

## 所有复活标记写入

三个内部数据对象从 `false` 开始。[状态索引](target-state.tsv) 找到六次 `stfld`，每种各有一次真值和假值写入，没有取得这些字段地址的 IL。`CreatureCmd.KillWithoutCheckingWinCondition` 在派发死亡回调前用 `LoseHpInternal` 扣除剩余生命。死亡被阻止的路径传 `wasRemovalPrevented: true`，三者均跳过置位。其他 `AfterDeath` 监听者或死亡流程中的生命回升仍须经过下节的写入路径。

| 覆盖及常规所有者 | 置位 | 清位与生命回升 |
| --- | --- | --- |
| `AdaptablePower`，Test Subject | `AfterDeath` 验证死者为自身 Test Subject，置位后切换死亡招式。 | `TestSubject.RespawnMove` 调用 `DoRevive` 清位，再执行 `TestSubject.Revive` 中的 `SetMaxHp` 和 `Heal`。 |
| `IllusionPower`，Eye With Teeth、Parafright | 自身 `AfterDeath` 置位并安装必须执行一次的 `REVIVE_MOVE`。两个模型均在 `AfterAddedToRoom` 为自己施加该 Power。 | `IllusionPower.ReviveMove` 先清位，再 `Heal(Owner, Owner.MaxHp - Owner.CurrentHp)`。 |
| `ReattachPower`，Decimillipede Segment | 自身 `AfterDeath` 在有其他活段或自身仍活着时置位，并关闭该原版节点交互。实际后一路需要死亡派发过程在先回血。 | `ReattachPower.DoReattach` 在仍有其他活段时先清位，再启用节点交互并 `Heal(Owner, Amount)`。无其他活段时不走回血路径。 |

## 排查绕过清位的写入

状态索引覆盖四次 `_currentHp` 的直接写入、上述六次标记写入、101 个相关方法调用以及 14 个相关泛型模型引用。对 `_currentHp` 没有取地址指令。两次构造写入和 `SetUniqueMonsterHpValue` 只初始化新实体，后者与多人缩放的调用点均属于 `CombatState.CreateCreature`。使用属性 setter 的 `LoseHpInternal` 只能扣血，`SetMaxHpInternal` 只能维持或向下裁剪现生命，`SetCurrentHpInternal` 可升高现生命。

| 从零升到正生命的入口 | 对复活所有者的实际条件 |
| --- | --- |
| `SetCurrentHpInternal` 的直接路径 | 非 `HealInternal` 的调用或者用于玩家同步及先古事件，或者用于新实体初始化，或者经 `CreatureCmd.SetCurrentHp`。`PunchConstruct.AfterAddedToRoom` 只写新拳击构造体。 |
| `CreatureCmd.SetCurrentHp`、`SetMaxAndCurrentHp` | `FurCoat.BeforeCombatStart` 取 `HittableEnemies`，`AfterCreatureAddedToCombat` 接收新加入的实体。`DecimillipedeSegment.AfterAddedToRoom` 在施加 Reattach 之前初始化现生命。其余常规 `SetMaxAndCurrentHp` 源是 Tough Egg 与 Waterfall Giant 的自身机制。 |
| `CreatureCmd.Heal` 与 `GainMaxHp` | 敌方自身治疗如 Knowledge Demon 和 Waterfall Giant 只写自身。`RegenPower.BeforeSideTurnEndEarly` 明确跳过已死所有者，即使其 Power 在死亡后保留。其余常规调用写玩家、Osty、指定玩家药水目标或各自遗物持有者。战斗外多人紧急回血路径要求目标为玩家。三个相关所有者的回升路径见上表。 |

可对照的四种条件是正常存活、已死且仍留在战斗列表、已经原生复活、假设中的活着且标记未清。正常存活与复活完成后的敌人通过额外命中条件，继续按各动作守门。保留的尸体在两边都被存活门槛排除。第四种若出现在稳定输入时，fork 会多发布一个目标，原版会取消对它的悬浮定位。本次未找到常规单人调用可把相同所有者写回正生命而保留复活标记。

改变结论所需的证据是在这一固定构建确认可到达的同实体升血路径，介于原生置位和清位之间，并能把该状态带到玩家可提交的稳定窗口。验证未运行原生 GUI 或战斗。排队过程中的瞬态和第三方修改超出本核对范围。
