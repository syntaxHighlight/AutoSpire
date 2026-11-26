# NonInteractiveMode 的 31 个间接读点

逐点表按固定 Steam build 24724944 原版的 token 和 IL 偏移对应来源索引。23 个点跳过音频处理，2 个跳过展示定时及其取消观察，3 个改动战斗 GUI 的暂停时窗，另有动作执行调度、异常处理和配置外桌面帧率各 1 个点。音频曲目使用独立的 `bg_music` 随机源。Godot stub 的 `DisplayServer.GetName()` 返回 `headless`，窗口焦点帧率在读取这个 helper 前就会短路。 [逐点表](noninteractive.tsv) · [原始索引](sites.tsv) · [原生身份与提取](README.md) · [DisplayServer stub](../../../../vendor/sts2-cli/src/GodotStubs/Core.cs)

当前单人配置用 `TestMode.IsOn` 使 `NonInteractiveMode.IsActive` 返回真。原版的 `AutoSlayer` 静态构造器是 `AutoSlayerCheck` 唯一直接 setter 调用者，正常单人 CLI 不启动该功能。队列自己的 `ActionExecutor.Pause` 和等待直接询问 `AutoSlayerCheck`，仍可按原生进房和回合阶段停队列。受 `IsActive` 影响的是另外三处 `CombatManager` 暂停路径。原版在地图与 Capstone 的打开、关闭和清理时暂停或解除暂停。卡牌、药水及双方回合可以等待这类 GUI 停顿。当前 CLI 没有该暂停窗口。

队列恢复后，**这 31 个分支里没有自动接受、自动取消或跳过真实玩家选择的路径**。非交互 `ActionExecutor.ExecuteActions` 直接等待同一个 `GameAction.Execute`。后者仍在执行任务与玩家选择暂停任务之间等待，遇到选择可保留 `GatheringPlayerChoice`，收到选择后沿原生恢复路径继续。动作真正完成时，非交互分支仍调用 `AfterActionFinished`，发送恢复后的回合队列等待所订阅的 `AfterActionExecuted`。省略的 `JustBeforeActionFinishedExecuting` 唯一原版直接订阅是 `RunManager.SendPostActionChecksum`，当前 TestMode 已关闭校验和跟踪和战斗回放记录。普通执行的帧轮询和异常传播仍有差异。`GameAction.Execute` 遇到内层任务从无效动作状态完成时也由图形侧的日志与 Sentry 报告改为抛出异常。此处复核了原版控制流，未注入这种非法完成状态来核验每种 CLI 回执。

现有原版回归已验证 Void Form 的真实出牌完成和离开队列发生在 Regret 的致死结算前。另一用例保留自动换回合后的 Tools of the Trade 选牌并等待手工提交。营火子选择的药水用例也等待原生后置 Hook，返回同一个待选页，再提交并执行一次升级。这些样本覆盖恢复后的关键交互，结论限于 `IsActive` 的直接消费分支。直接读取 TestMode 的选包与奖励分支仍由各自的 CLI 绑定处理。 [回合队列回归](../../../../vendor/sts2-cli/tests/Operations.Checks/NativeTurnQueueChecks.cs) · [回合选牌回归](../../../../vendor/sts2-cli/tests/Operations.Checks/NativeAutomaticTurnChecks.cs) · [药水与选牌回归](../../../../vendor/sts2-cli/tests/Operations.Checks/NativePotionSelectionChecks.cs) · [直接 TestMode 读点](README.md)

在此目录用原版索引的全部 `derived` 键与逐点表求双向差。实际验收为 31 个键，双向无差，且无重复键。正文可用索引探针的 `--il` 按 token 复查。

```sh
diff -u \
  <(awk -F '\t' '$1 == "derived" { print $5 "\t" $6 }' sites.tsv | LC_ALL=C sort) \
  <(awk -F '\t' 'NR > 1 { print $1 "\t" $2 }' noninteractive.tsv | LC_ALL=C sort)
```
