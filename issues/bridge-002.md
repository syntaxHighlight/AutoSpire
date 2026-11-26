---
id: bridge-002
title: 以同一份原生终局证据发布胜败和判定进程复用
status: done
triage: ready-for-agent
category: bug
depends_on: []
---

工单草稿，关联[桥接规格](../specs/sts2-cli-bridge-20261118.md)。

当前决策路由在玩家 HP 归零时可直接发布败北，复用却另外要求已完成的原生终局证据。在 Steam build `24724944` 和 .NET `9.0.20` 上，令 HP=1 的玩家承受 `FUZZY_WURM_CRAWLER_WEAK` 的原生攻击，再挂起 `Hook.AfterDeath`。CLI 的动作处理已返回败北，死亡回调和原生回合任务仍在等待。让回调抛出异常后，原生回合任务进入 `Faulted`。过早发布的终局会使未确认执行混入完整在线局。 [当前终局判断](../vendor/sts2-cli/src/Sts2Headless/Simulation/RunSimulator.Decisions.cs#L22) · [原生死亡记录和复用](../vendor/sts2-cli/src/Sts2Headless/AutoSpireRunReuse.cs#L87) · [在线轨迹资格](../specs/scene-action-schema-20261117/reference.md#8-在线轨迹与监督资格)

每局保留一份可信原生终局证据，供终局发布与复用共同读取。原生 `RunManager.OnEnded` 的首个可信结果优先，胜利保留结局叙事前的 HP。当前测试模式下，缺少原生败北通知时，使用与当前局和玩家绑定且成功完成的死亡流程。弃局、清理和胜利后的叙事死亡均不得成为败北证据。进程复用另须满足无待决原生工作、所有权正确及清理完成的现有要求。 [胜利记录](../vendor/sts2-cli/src/Sts2Headless/AutoSpireRunOutcome.cs#L19) · [复用检查](../vendor/sts2-cli/src/Sts2Headless/AutoSpireRunReuse.cs#L122)

## 验收

- [x] 在原生死亡确认前不发布败北，包括 HP 已为零而死亡回调未完成的窗口。死亡流程成功并确认为本局原生败北后发布一次终局。回调错误、取消或超时继续走故障或未确认路径，且不取得复用资格。复活后继续发布真实的可行动决策。
- [x] 原生胜利后即使叙事阶段触发死亡，获胜结果和原生结束通知的 HP 保持一致。弃局和清理只触发各自路径。首次可信结果只属于当时的局，后续回调不覆盖它或泄漏至下一局。
- [x] 健康终局允许经过现有 idle 和所有权验证及原生清理后复用。复用前后对照新进程的初始决策，确认旧局的选择器、待决任务、终局状态和回调均未泄漏。未确认终局、原生任务故障、清理失败和无正常 `Reset` 证据的回合任务取消都拒绝复用。
- [x] 使用 [原生操作检查](../docs/engine.md#原生检查) 的独立测试进程，以 Ironclad、种子 `death-wait`、1 HP、无遗物和五张 `DEFEND_IRONCLAD` 进入 `FUZZY_WURM_CRAWLER_WEAK`。执行 `end_turn`，挂起自然敌攻中的 `Hook.AfterDeath` 并分别释放成功与抛出异常。断言等待期间没有 `game_over`，只有成功且确认为死亡后才有败北帧。补查 HP 归零后恢复的场景、原生 Architect 胜利叙事以及成功和拒绝复用的对照。故障注入留在测试进程。

## 验证记录

- `lifecycle_death_recover/fault/cancel` 覆盖 HP 已到零且死亡回调仍挂起的窗口。成功释放交付败北，抛错和取消均保留故障诊断且拒绝复用。`lifecycle_revive` 在原生 `ShouldDie` 验证 HP 到零，瓶装妖精介入后返回下一个战斗回合。 [原生检查](../vendor/sts2-cli/tests/Operations.Checks/NativeLifecycleChecks.cs)
- `lifecycle_victory` 通过 Architect 原生叙事，保留结局前的 45/105 HP。`lifecycle_death_healthy/notified` 验证两类败北，通知路径在测试模式下于原生死亡回调中补入 `OnEnded(false)`。三种来源分别为 `run_ended_victory`、`run_ended_defeat` 和 `player_death_completed`。普通决策在顶层与 `autospire.state` 发布 `outcome_source`，协商精简输出后从 `autospire.state` 读取。Trial 弃局另发 `abandon_result`。 [原生终局证据](../vendor/sts2-cli/src/Sts2Headless/AutoSpireRunOutcome.cs) · [Trial 验证](bridge-004.md)
- 健康胜败均通过复用和同种子初始决策比较。`lifecycle_reuse_cancel` 与 `lifecycle_reuse_cleanup` 分别注入无正常 Reset 的取消及清理异常，均拒绝复用。普通 JSON 行入口也核对了终局来源和新局首帧。 [原生检查](../vendor/sts2-cli/tests/Operations.Checks/NativeLifecycleChecks.cs) · [CLI 检查](../vendor/sts2-cli/tests/test_run_protocol.py)

Stone of All Time 的致死 PUSH 在修复前会因死后选牌挂起而丢失已确认的败局。工作树按原版只在真正需要打开附魔选择且持牌玩家仍死亡时返回空选。原版杀死玩家的操作正常完成，仍用原有终局证据给出败北。瓶装妖精复活则保持可供选择的真实后继，执行未确认和主动弃局继续单独处理。[原版与实帧](../specs/scene-action-schema-20261117/native-audit/selectors/deck-enchant/README.md#玩家死亡或被救回后的附魔选择)
