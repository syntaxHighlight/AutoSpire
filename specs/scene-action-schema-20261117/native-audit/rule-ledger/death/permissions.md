# 死亡是否发生、死亡后是否留场与原生终局

本文中的 `src/schema/` 和 `tests/schema/` 指向历史实现与用例，可从退役前的提交定位。 [历史证据与提交](../../../../../reports/rebuild-evidence.md#node-诊断与历史用例)

固定 Steam build `24724944`，原版 DLL SHA-256 `9cb4f1ad8c9f284aa8fec3122ffd6d780bbf543d875c817abdd12ff63fbf12b4`，MVID `57785517-0b16-42b9-8b36-bad6fb28384b`。固定程序集有 3 个所选 Hook、6 处直接调用、4 个模型虚槽、12 个覆盖。9 个覆盖属于普通模型，3 个由 `IsMock=true` 的测试能力实现，按普通单人范围归 `out_of_scope`。固定 `extras.mocks` 对这三个类型各仅有一个外部操作数，均为 `AbstractModelSubtypes..cctor` 的注册 token。ModelDb 的预载仅访问图标；要获得实际监听实例需要显式测试或调试注入。每行 `explained` 只说明该签名的入参、判定或调用分支。运行时是否有这个具体实例，沿用已核实的监听者集合和原生设置者。[调用点及 IL 偏移](callers.tsv) · [覆盖实现及虚槽](permissions.tsv) · [当局监听者资格](../activation/README.md)

| 原版入口 | 接收者和默认值 | 合并与实际输出 |
| --- | --- | --- |
| `ShouldDie(run, combat?, creature, out preventer)` | `run.IterateHookListeners(combat)`，可以在战斗外为玩家执行。正常虚槽 @0018 与 Late 虚槽 @0054 的基类都返回 true。 | 第一轮任意实例返回 false，立即用它作 preventer。只有第一轮全部允许，才重新枚举当前监听者检查 `ShouldDieLate`。两轮全部允许才返回 true 和 null。两个槽对应同一个 Hook。 |
| `ShouldCreatureBeRemovedFromCombatAfterDeath(combat, creature)` | 当前 combat 的原生监听者列表，虚槽 @0017 的基类返回 true。 | 任意在场实例否决就保留目标。其他正在退场或复活的实体不会仅凭死亡状态被过滤。返回值供具体调用者处理敌方实体、死亡表现或宠物列表。 |
| `ShouldPowerBeRemovedOnDeath(power)` | 无 `power.Owner.CombatState` 直接允许。否则遍历该战斗的原生监听者，虚槽 @002b 的基类返回 true。 | 任一监听者否决就保留当前被检查的 power。调用方还先查这项 power 自己的 `ShouldPowerBeRemovedAfterOwnerDeath()`。该方法是另一个模型方法，默认 true，返回 false 会短路本 Hook。 |

## 死亡命令及物体作用域

`CreatureCmd.KillWithoutCheckingWinCondition` 排除脱离有效战斗的非玩家等情形，结算剩余 HP 扣除、HP 变化和 `BeforeDeath`。强制死亡或 `MaxHp<=0` 直接进入实际死亡分支，跳过 `ShouldDie`。通常死亡选中的第一个否决者，只有到 `AfterPreventingDeath` 时仍是 `run.IterateHookListeners(combat)` 的成员才执行自己的回调。原生命令还先调用 `AfterDeath(..., wasRemovalPrevented:true, 0)`；回调后若依旧零血，再试死亡，连续否决达到原生递归上限会报错。

- **角色。** Fairy in a Bottle 仅阻止持有人本体的死亡，自动使用真实药瓶。原版 `OnUseWrapper` 先移除这瓶药，然后请求回复最大生命的 30%，至少 1。Lizard Tail 仅在 Late 轮阻止尚未用过的持有人本体死亡，保存 WasUsed，再按其 Heal 参数回复，原版基值为 50%，至少 1。同持两者时普通轮的药瓶先于遗物，多瓶也只把实际选中的一个实例交给本次回调。生命值变化仍由 `CreatureCmd.Heal/Creature.HealInternal` 执行。强制死亡绕过二者。消耗、熔化、是否在当前监听者集合等均按真实实例。
- **宠物。** 原生 `OstyCmd.Summon` 给 Osty 施加 DieForYouPower。其否决只针对本 power 的 Owner。`PlayerCombatState.OnPetDied` 只在允许时退订死亡事件并从该玩家的宠物列表移除它。死去的 Osty 因此可以由后续 Summon 按宠物所有者重新找到并复生。角色的胜败仍看玩家角色。真正的玩家死亡会清空其 orb 队列、处理尚存活的 Osty 并停用玩家 Hook。
- **多阶段。** Test Subject 的 Adaptable 留住本体，另有 `ShouldStopCombatFromEnding`。第一次复生加入 Painful Stabs，两者都可否决移除；第二次复生进入第三形态并移除这两项能力。Painful Stabs 的 Amount 用于伤口数量，其留场判断只比较 Owner。Waterfall Giant 的 Steam Eruption 同样只保留本体并另行阻止结算；当实际死亡后进入蓄爆状态，原版改设 HP、安排招式，后续招式取 Amount、移除能力，爆炸结算后再调用 Kill。中间出现过死亡和死亡回调，单看 HP、留场或伤害次数均无法给出胜利。
- **同类片段与召唤物。** Decimillipede 的 Reattach 无条件为自身否决移除，即使本段是最后一段也如此。`AreAllOtherSegmentsDead` 只看同阵营、不同于自身且持有 Reattach 的实体；仍有活段才在复接时回复 Amount。全灭时走集体消退。Eye With Teeth、Parafright 获得 IllusionPower 后通常还获得 MinionPower，属于次要敌人；实际死亡可以挂起自身的复生动作。保留实体本身不保证战斗继续。
- **能力清理和叠加。** `Creature.RemoveAllPowersAfterDeath` 先定出应保留的实例，从其余实例各执行 RemoveInternal，原生命令再通知已移除项 AfterRemoved。IllusionPower 是唯一覆盖全局清理虚槽的实现。它允许删除**非临时的 Debuff**，否决其余类别，包括 Buff 和实现 ITemporaryPower 的 Debuff。实现没有检查被清理 power 的持有人、阵营或 Amount；只要 Illusion 仍是该次原生枚举的监听者，也可影响其他生物死亡时的清理。有些 power 自己的留存方法已经否决，例如 Adaptable、DieForYou、PainfulStabs、Reattach、SteamEruption。此时不会再调用全局 Hook；若持有人已经与 combat 分离，能否保留仍受该项自己的方法约束。

真正允许死亡时，命令先广播 Died，才求 `shouldRemoveFromCombat`；因此宠物事件里的判定与稍后的一次判定是两次独立读取。在该分支调用的 `AfterDeath(..., wasRemovalPrevented:false, …)` 即使实体被否决移除也传 false。对敌人原生命令检查阵营与实际成员，若怪物正在出招，`MonsterModel.PerformMove` 在原招式和历史记录完成后，再为仍死亡的实例查一次留场许可。最后一名主要敌人死亡还可导致仅余的存活次要队友进入 Kill。Doom 的另一次 `ShouldDie` 在有场景节点的怪物上仅选消失动画，结果忽略 preventer。真正的 Doom 处决随后独立调用 `CreatureCmd.Kill`。

## 胜败判定

1. **角色败局。** `CreatureCmd.Kill(IReadOnlyCollection<Creature>,force)` 依次等完本批每个目标和续命回调，再判断本批是否含玩家、有仍在进行且未清理的 run，以及该 run 的玩家是否全部死亡。普通单人只需检查唯一玩家；宠物和敌人不计入。战斗中 `CombatManager.LoseCombat` 设置 PendingLoss，`CheckWinCondition` 优先处理此状态并发 CombatEnded。正常游戏的 `TestMode.IsOff` 分支调用 `RunManager.OnEnded(false)` 并打开结束界面。
2. **战斗胜利。** 在已开始且无 PendingLoss 的战斗中，`CombatManager.IsCombatEnding` 检查有没有仍然存活的主要敌人；`Creature.IsSecondaryEnemy` 取此敌人任一原生 power 的 `OwnerIsSecondaryEnemy`。没有活主要敌人之后，还须 `Hook.ShouldStopCombatFromEnding` 没有阻止。随后 `CheckWinCondition → EndCombatInternal` 结算战斗、执行 AfterCombatVictory、记录房间、并在 turn state 仍存在时发出 CombatWon。该原生事件属于当前房间。
3. **整局胜利。** 原版最终幕在实际最后 Boss 房间胜利后记录 WinTime，可包含第二个 Boss 地格。随后 `RunManager.EnterNextAct` 进入 The Architect 的事件。当前玩家完成其终点选项才进入 `RunManager.WinRun → OnEnded(true) → GuaranteeKillAllPlayers`。后者强制杀死角色。原版 `OnEnded` 以 `_runHistoryWasUploaded` 保留第一次已经记录的结果；取此时 HP 或再次进入结束处理都会丢失胜负的先后关系。Headless 的 TestMode 接线是另一层，已有针对 Test Subject 临时死亡、真实 Boss 胜利和 Architect 终局对话的检查。进度实证（`tests/schema/native-progress.mjs`） · 公开对白（`tests/schema/native-dialogue.mjs`） · [fork 的终局发布来源](../../../../../vendor/sts2-cli/src/Sts2Headless/AutoSpireRunOutcome.cs)

## 复算边界

使用[固定程序集清单生成方法](../../README.md)，将三项 `extras.hooks[hook]` 的 Caller、Offset、Target 与 [callers.tsv](callers.tsv) 的前四列比较，偏移是十六进制 `IL_XXXX`。计数分别为 ShouldDie 2、ShouldCreatureBeRemovedFromCombatAfterDeath 3、ShouldPowerBeRemovedOnDeath 1。将 [activation/overrides.tsv](../activation/overrides.tsv) 按实际 Hook 过滤，与 [permissions.tsv](permissions.tsv) 按 Hook、完整具体签名、完整虚槽双向比较，计数依次为 4、7、1。对应 [activation/sites.tsv](../activation/sites.tsv) 的 model_virtual 偏移在首表列出。普通调度之外的测试实现单独列出，由其标记和实际方法体说明边界。这里没有扩展为对全部死亡相关回调或全部战斗结束否决者的效果审计。此次使用固定 IL 与已有专项证据，没有新开局。
