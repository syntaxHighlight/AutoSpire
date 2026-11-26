# 固定原版的死亡阶段

固定 Steam build 24724944，MVID `57785517-0b16-42b9-8b36-bad6fb28384b`，原版 `sts2.dll` SHA-256 `9cb4f1ad8c9f284aa8fec3122ffd6d780bbf543d875c817abdd12ff63fbf12b4`。本次覆盖四个死亡通知 Hook 的 5 个直接调用点及 41 个模型虚槽覆盖。其中 38 个覆盖说明固定原版的局部行为，另 3 个仅在测试注入范围内。[调用点和覆盖](lifecycle.tsv)

## 派发阶段

表内签名使用 `MegaCrit.Sts2.Core` 下的命名空间。完整签名和参数类型见调用点表，状态机 token 和槽偏移可与激活清单双向核对。[原版激活位置](../activation/sites.tsv)

| Hook | 原版直接调用和实际监听 |
| --- | --- |
| `System.Threading.Tasks.Task Hooks.Hook::BeforeDeath(Runs.IRunState,Combat.ICombatState,Entities.Creature)` | `CreatureCmd.KillWithoutCheckingWinCondition` 状态机 `@0263`。原生先取得原 run 与 combat，必要时扣到 0 并等待 `AfterCurrentHpChanged`，随后对 run 加可空 combat 的候选逐一 `await BeforeDeath`。下一步才检查强制、最大 HP 和原生死亡许可。死亡尝试此前受到合法 combat 和多人非战斗保护。 |
| `System.Threading.Tasks.Task Hooks.Hook::AfterDeath(Runs.IRunState,Combat.ICombatState,Entities.Creature,System.Boolean,System.Single)` | 同一状态机在 `@03b0` 传 `false` 及死亡动画时长。此前已发 `Creature.Died` 并取得移除决定，清理战斗成员和 powers 仍在本次通知之后。在 `@07dc`，本次死亡尝试受阻，调用传 `true, 0`。该支没有发 `Died`，随后尝试唤起实际 preventer。没有 `LocalContext.NetId` 时不派发。逐个从 run 加可空 combat 的候选构造 `HookPlayerChoiceContext`。等待边界是该任务暂停或完成，枚举器可以跨越暂停。 |
| `System.Threading.Tasks.Task Hooks.Hook::AfterPreventingDeath(Runs.IRunState,Combat.ICombatState,Models.AbstractModel,Entities.Creature)` | 同一状态机 `@0851`，在受阻的 `AfterDeath` 后。新枚举通过 `Contains(preventer)` 检查原本获选的同一实例是否仍在场，只回调这一个实例。随后仍死亡才重入。递归值达到 10 且当前尝试仍被阻止时抛异常，在该层的两次通知之前。 |
| `System.Threading.Tasks.Task Hooks.Hook::AfterDiedToDoom(Combat.ICombatState,System.Collections.Generic.IReadOnlyList<Entities.Creature>)` | `DoomPower.DoomKill` 状态机 `@0171`。输入非空时早先从首对象取 combat，按原列表逐一播放 Doom VFX 并等待每个 `CreatureCmd.Kill`，最后传回原列表。须有 `LocalContext.NetId`，直接枚举原始 combat listeners，可在战斗结束阶段运行。使用和 `AfterDeath` 相同的暂停或完成等待方式。 |

传入 combat 的 run 监听先取运行侧永久牌等，进入 combat 段才收集战斗候选。每次建表之后的 `Contains` 会检查实际归属。存在 combat 但尚未清理时，归零玩家、死亡怪物和其待处理 powers 仍可能被枚举。非战斗允许的玩家死亡用无 child 的运行侧名单。`AfterPreventingDeath` 重新枚举，所以 `AfterDeath` 或已排入的其他实际效果有机会令先前选中的 preventer 不再可用。怪物的 `Creature.Died` 事件、虚槽 `AfterDeath` 和最终移除分别有自己的时点。例如 `SoulNexus.AfterDeath(Creature)` 订阅前者，签名也不同于本表的模型虚槽。[候选生命周期](../activation/README.md) · [Headless 死亡显示兼容](../../runtime-patches/registrations.tsv)

## 救命、继续战斗与终局

- Fairy in a Bottle 在阻止死亡回调里走真实 `PotionModel.OnUseWrapper`，先移除药水，再经过原生用药 Hook 和治疗。Lizard Tail 先写持久 `WasUsed` 并禁用遗物，再按最大 HP 比例治疗。两者都以传入生物为目标，且治疗至少 1。`Creature.HealInternal` 在从死转活时重新启用玩家 hooks 并发出 `Revived`。强制杀死和非正最大 HP 跳过 `ShouldDie` 并走确认支，仍执行这些阶段的死亡通知。具体死亡许可规则由同目录的专项另行核对。[常规监听与启用门槛](../activation/README.md)
- `wasRemovalPrevented` 表示原生此次死亡许可被拒。死亡被接受但怪物因其它条件暂留在战场时，确认支仍传 `false`。`GremlinHorn`、`CrabRagePower` 和 Queen 的 TorchHeadAmalgam 分支没有读取该参数，所以通知与最终是否死亡是两个事实。`GremlinHorn` 的真实抽牌在战斗结束或将结束时可能被挡下。战斗能继续且实际抽中 Strike 标签牌时，已生效的 Hellraiser 可在 `AfterCardDrawnEarly` 里用同一 context 自动出牌。如果该牌击杀另一目标，原生会在外层死亡清理前重入 `CreatureCmd.Kill`。这条链按固定源码及其条件推导，具体组成和后继没有重放。[逐项分支](lifecycle.tsv)
- TestSubject 的 Adaptable、Illusion、Decimillipede 的 Reattach 在确认死亡时进入可以在之后执行治疗的招式阶段。Waterfall Giant 的 SteamEruption 当场进入 AboutToBlow，改写 HP 和显示，之后可再次进入真正死亡。Infested 当场加入四个 Wriggler，Stock 加入库存下一台 Axebot，Surprise 加入两个 Gremlin 并交接被盗金币账。召唤是实质变更，Infested 与 Stock 延后的是图层揭示。源事件均在清理与战斗结束判断之前。直接观察到敌人 HP 归零或收到一次 `AfterDeath` 时，尚无胜负依据。[逐项覆盖](lifecycle.tsv)
- `AfterDiedToDoom` 的原输入可以包含后来得到救助的目标。仅有的 Book Repair Knife 覆盖检查候选不是物主、且其当步每个 power 的 `ShouldOwnerDeathTriggerFatal` 为真，再按数量治疗物主。它没有按 `IsDead` 或阵营筛选。回调建立在清理后的现有 combat 名单上，死后已停用 hooks 的物主通常不会收到；逐个 `Kill` 的阶段仍须保留。该回调的数量属于遗物自己的规则，不能把 Doom 初始名单用作终局或击杀记录。
- 对实际死亡的非玩家，确认通知后可能移出敌方成员并运行 powers 的 `AfterRemoved`。主敌之后只剩存活副敌时另行 `Kill(teammates)`，导致新一轮通知。玩家确认死亡会清空 orb、递归处理存活 Osty、停用其玩家 hooks，再调用 `CombatManager.HandlePlayerDeath`。原版多人战斗中若还有队友存活，会按实际执行状态移除死者战斗牌、归零能量和星星；死者位于本方行动侧时外层 `Kill` 还可提交不能撤回的 EndTurn。多人非战斗的非强制杀死在通知前走回 1 HP 的保护支。托管行为可定位，联机远端选择、重连及同步时序超出单人基线。
- 批量 `CreatureCmd.Kill` 等待每个目标处理后，再确认同一仍运行且未清理的局。全部玩家仍死时，原版战斗内标记 `LoseCombat`，在 `TestMode` 关闭时调用 `RunManager.OnEnded(false)` 并打开终局 UI。`CheckWinCondition` 会先消化 pending loss；战斗胜利还取决于存活主敌及阻挡战斗结束的原生监听者。叙事胜利从 `WinRun → OnEnded(true)` 开始，之后才强制杀玩家。主动弃局先置 `IsAbandoned` 再作强制清理。[固定原版回合边界](../../assembly-diff/queue-wait.md)

## CLI 证据与边界

Headless 的 `TestMode` 略过上文原版常规败局的 `OnEnded(false)` 所在分支。现行桥接单独观察匹配当前单人 run 与玩家的原生批量 `Kill` 成功完成，且该玩家仍死，再记录 `player_death_completed`。原生 `OnEnded` 可记录胜负，终局来源对同一 run 保持首次记录，并排除弃局和清理。尚无记录的零 HP 会等待死亡或复生，失败或仍挂起会走执行故障或未确认。战斗回合仍未完成的败局会等当前原生回合任务结束。既有 `NativeLifecycleChecks` 包括真实 Fairy 复生到下个 `combat_play`、平常败局，以及受控挂起或失败的 `AfterDeath` 负控；`lifecycle_death_notified` 的通知由夹具注入，不能当作 Headless 默认 UI 路径。此证据重用现有源码与检查定义，本次未重跑游戏。[原生死亡观察](../../../../../vendor/sts2-cli/src/Sts2Headless/AutoSpireRunReuse.cs) · [决策等待](../../../../../vendor/sts2-cli/src/Sts2Headless/Simulation/RunSimulator.Decisions.cs) · [定向检查](../../../../../vendor/sts2-cli/tests/Operations.Checks/NativeLifecycleChecks.cs)

各行 `explained` 按固定原版的直接控制流，外部 mod、注入列表、三个 mocks 的运行轨迹、调试器强改 HP、联机通信和可组合效果的全部可达后继均超出结论。特别是一个回调内部又打开选择或触发另一轮死亡时，静态表不证明每一种组合已经正确投影到稳定动作域，也不证明淡出、发言和延后生成的视觉状态都已发布。

复算时用 [规则调用提取器](../extractor/Program.cs) 的 `hookCallers` 对四个全限定目标做精确方法名筛选，将 IL 转成四位十六进制，再与 `kind=caller` 的完整签名、偏移、目标做双向比较。`kind=override` 按 [激活虚槽表](../activation/overrides.tsv) 的四个 `hooks` 值比对完整覆盖签名和基类槽。以本页固定 MVID 校验两组输入。四个槽应各有 4、32、4、1 个覆盖，总计 5 个 caller、41 个覆盖。 [激活清单复算](../activation/README.md#覆盖差异与复验)
