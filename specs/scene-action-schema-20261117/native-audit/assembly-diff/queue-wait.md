# 玩家回合结束前的队列等待

固定 Steam build 24724944 中，磁盘补丁使 `CombatManager.WaitUntilQueueIsEmptyOrWaitingOnNonPlayerDrivenAction(CombatTurnState)` 直接完成。Headless 能等待最终回执稳定，但一次双 DLL 对照已证实，补丁可以在上一条玩家动作出队前开始回合结束结算。 [方法体差异与输入身份](changes.tsv)

## 原版调用和等待条件

原版 DLL 的全部托管方法（含生成的状态机）中，该入口只有一处直接调用。`CombatManager/<AfterAllPlayersReadyToEndTurn>d__127.MoveNext` 在 `IL_0173` 把同步器切到 `EndTurnPhaseOne`，在 `IL_0184` 调用该等待并 await，随后运行 `EndPlayerTurnPhaseOneInternal`。`EndTurnPhaseOne` 会取消尚未执行的玩家驱动战斗动作并开始拒绝同类入队。结算阶段包括 AutoPostPlay、回合末 Hook、手牌效果和胜负检查，仍在战斗才请求 `ReadyToBeginEnemyTurnAction`。

`AwaitTurnEndAndSwitchSides` 在此之前已等待 `EndTurnSignal`。最后一名玩家就绪时，`SetReadyToEndTurn` 捕获当时正在执行的玩家驱动动作。若有该动作，turn loop 先等它的 `CompletionTask`。该信号能来自 `EndPlayerTurnAction → PlayerCmd.EndTurn`，也能由实际卡牌 `VoidForm.OnPlay → PlayerCmd.EndTurn` 直接发出。捕获动作的 `CompletionTask` 完成后，`GameAction.Execute` 还须触发 `AfterFinished`，队列才通过 `PopAction` 移除该动作，随后执行器发出 `AfterActionExecuted`。

等待入口原样进入 `<WaitUntilQueueIsEmptyOrWaitingOnNonPlayerDrivenAction>d__128`。进入时若执行器没有当前动作，或当前动作不是玩家驱动，立即返回。否则订阅 `AfterActionExecuted`，回调重新运行 `GetReadyAction()`，直到没有可执行队首，或下一个可执行动作是 `GenericHookGameAction` 或 `ReadyToBeginEnemyTurnAction`。任务受当前 `CombatTurnState.Ct` 取消，`finally` 解除订阅。这个条件允许后续原生 Hook 仍在队列中。

## Headless 边界和实测差异

普通 CLI `end_turn` 在稳定的玩家行动阶段提交，先调用 `WaitForActionExecutor`，再调用 `PlayerCmd.EndTurn` 一次。`SubmittedTurnReady` 等已发布的真实子选择，或在执行器、队列和同步上下文空闲后检查下一回合、奖励或结果。出牌触发 `VoidForm` 的自动结束回合时，提交发生在父 `PlayCardAction` 内，普通 `end_turn` 的入场等待不覆盖它。CLI 出牌回执仍检查选择、动作完成、队列和原生回合阶段。战败回执依据实际原生结算完成，并等待仍未完成的 turn loop。这些检查能控制发布时点，已启动的回合末 Hook 在何时运行由 DLL 决定。 [出牌与结束回合](../../../../vendor/sts2-cli/src/Sts2Headless/Simulation/RunSimulator.CombatActions.cs) · [动作等待](../../../../vendor/sts2-cli/src/Sts2Headless/Runtime/RunSimulator.Waiting.cs) · [结束回合回执](../../../../vendor/sts2-cli/src/Sts2Headless/Runtime/RunSimulator.ExecutionBoundary.cs) · [终局观察](../../../../vendor/sts2-cli/src/Sts2Headless/Simulation/RunSimulator.Decisions.cs)

在 macOS arm64 的 .NET `9.0.20`，同一份测试程序分别加载 [changes.tsv](changes.tsv) 中的两份 DLL，各执行一次。使用相同 `Sts2Headless.dll`（SHA-256 `d980de47c26e0ad5053869599ef4b0c25a32a4e9aa696383e056bff38ef3295c`）和 Godot stub。固定 Regent 种子 `queue-barrier-native-regret`，测试设置 1/80 HP、无遗物、牌组为 Void Form、Regret、三张 Defend，进入 `SHRINKER_BEETLE_WEAK`。首手通过正常 `ExecuteAction("play_card", …)` 打出 Void Form 并自动结束回合。探针只在第一阶段方法入口、动作出队后的 `AfterFinished` 和执行器 `AfterActionExecuted` 记录队列状态、阶段和生命。Regret 的原生 `BeforeSideTurnEnd` 在它仍在手牌时造成伤害。

| 加载 DLL | 第一阶段入口 | 父 `PlayCardAction` 原生出队后 | 回执 |
| --- | --- | --- | --- |
| 原版 | 出队及 `AfterActionExecuted` 以后进入。队列为空，1 HP | 仍是 `Play`，1 HP，战斗中 | `game_over`，`victory:false`，`player_death_completed` |
| 补丁 | 出队以前进入。队列仍有父动作，1 HP | 已是 `End`，0 HP，战斗结束 | `game_over`，`victory:false`，`player_death_completed` |

两边进入第一阶段时父 `CompletionTask` 均已完成。因此它既不能证明动作已经出队，也不能代替原版等待。补丁让实际战败结算先于父动作出队，样本中第一阶段和战败各发生一次，最后可见回执一致。该反例确认内部时序差异。其他牌组与战斗是否会导致不同的稳定后继、跳过结算或重复效果仍待核实。相同的两个本地 DLL 与隔离探针可重建此对照，原始日志和探针保存在 `/private/tmp/autospire-queue-wait-probe.TzdWuP/`。

## 恢复原版等待

`setup.sh` 现在逐字节复制 Steam 的 `sts2.dll` 并保留原版备份。已有安装直接读取 `lib/sts2.dll.original`。缺备份时可从配置的 `STS2_GAME_DIR` 或现有 lib 读取，启动局时识别已知的 `Task.CompletedTask` 替换并报告如何恢复。构建将 `.original` 暂存为项目中间产物里的 `sts2.dll`，以标准程序集名称生成依赖清单。CLI 的 `autospire_runtime_identity` 与静态目录共用实际加载文件的身份，支持在启动局前查询。 [安装](../../../../vendor/sts2-cli/setup.sh) · [程序集来源](../../../../vendor/sts2-cli/src/Sts2Headless/Runtime/GameLibrary.cs) · [构建](../../../../vendor/sts2-cli/Directory.Build.targets) · [回归](../../../../vendor/sts2-cli/tests/Operations.Checks/NativeTurnQueueChecks.cs)

恢复后，同一 Void Form 与 Regret 用例验证父动作先出队，结算进入一次，随后返回原生战败。Vantom 两次普通结束回合，以及自动结束回合进入原生子选择或战败的已有检查也通过。隔离安装和启动验证了新安装、从旧安装备份直接读取、缺备份时使用已配置的 Steam 文件，以及仅有旧补丁时拒绝开局。公开观察检查的依赖清单与部署文件均使用 `sts2.dll`。在本次 macOS arm64 和 .NET `9.0.20` 检查中未观察到原版等待挂起。
