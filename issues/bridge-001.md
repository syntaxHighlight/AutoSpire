---
id: bridge-001
title: 隔离未确认的动作并消除结束回合重试
status: done
triage: ready-for-agent
category: bug
depends_on: []
---

本文引用的旧 Node 源码和用例可按[历史提交与文件回查方法](../reports/rebuild-evidence.md#node-诊断与历史用例)查阅。

工单草稿，关联[桥接规格](../specs/sts2-cli-bridge-20261118.md)。

结束回合提交给原生引擎后，等待后继超时仍可能已经扣血或进入下一回合。目前批量兼容性脚本会重发任意报错的 `end_turn`，而 CLI 清除已发布决策后仍接收普通 `action`。在 Steam build `24724944` 和 .NET `9.0.20` 上，`MAWLER_NORMAL` 的定向检查中，首次报错前原生回合从 2 走到 3。原生流程恢复后，重发又走到 4 并扣除额外 HP。 [结束回合入口](../vendor/sts2-cli/src/Sts2Headless/Simulation/RunSimulator.CombatActions.cs#L150) · [客户端重试](../vendor/sts2-cli/python/play_full_run.py#L201) · [CLI 错误处理](../vendor/sts2-cli/src/Sts2Headless/Program.cs#L158)

上游 `fec723a` 对挂起回合保留活体状态和错误诊断，挂起期间拦住后续动作，恢复后的首次请求只返回恢复态。借用这套行为和故障注入场景，沿用本地引擎的原生回合、真实待决选择与动作队列边界。可恢复只指能够证明原提交恢复到哪个决策。自动采集在失去同次执行的连续性时截断该局。 [上游提交](https://github.com/wuhao21/sts2-cli/commit/fec723a21741a1a33a4f54dc9b28c50df31d6e45) · [执行连续性](../specs/scene-action-schema-20261117/reference.md#7-动作合法性与执行)

## 验收

- [x] 确定在原生提交前拒绝的输入，既不执行动作，也不消耗当前可行动决策。引擎异常与提交后结果未确认可区分，首个错误的上下文得到保留。回合挂起返回错误与可安全读取的诊断，如当前 HP、回合和阶段。
- [x] 结果仍未确认时，结束回合、出牌、离开房间和继续等变化命令均不会再提交原生动作。可证明已恢复时，第一次查询或动作请求只交付原操作恢复后的决策，所带动作不执行。之后基于恢复决策提交的下一次合法动作最多生效一次。
- [x] 对无法确认的执行、原生任务故障和失去连续性的状态，自动客户端停止提交，保留诊断并截断该局。当前 CLI 不发布胜败，该局不进入完整在线局，进程不可复用。兼容性脚本、交互自动推进和代理错误分支均不靠重发或 `proceed` 等补救动作掩盖故障。
- [x] 使用 [原生操作检查](../docs/engine.md#原生检查) 的独立测试进程复现。以 Ironclad、种子 `mawler-b`、65/80 HP、五张 `STONE_ARMOR`、五张 `DEFEND_IRONCLAD` 和一瓶 `ENERGY_POTION` 进入 `MAWLER_NORMAL`。先结束第一回合，使用药水并各出一张上述牌，再在下一次 `SetupPlayerTurn` 完成原生初始化后用测试闸门暂挂。证明单次提交跨到回合 3，挂起后的其他命令不产生副作用。分别释放成功和释放为异常，核对恢复态、故障态和复用资格。客户端用模拟响应核对错误后的发送次数，健康 `end_turn` 和回合开始待决选择可继续用现有场景验证。

## 验证记录

- 运行 `Operations.Checks` 的 `lifecycle_turn_recover`、`lifecycle_turn_fault`、`automatic_turn_selection` 和 `selection_failure`。Mawler 单次提交推进 2→3，挂起期间出牌、离开、继续、推进、调试写入和存档请求均被拦截。成功释放后首次请求原样交付第 3 回合及 HP，后续新提交才到第 4 回合。故障保留原生回调异常和首个超时诊断。发生未确认执行的进程均拒绝复用。 [原生检查](../vendor/sts2-cli/tests/Operations.Checks/NativeLifecycleChecks.cs) · [执行状态](../vendor/sts2-cli/src/Sts2Headless/Runtime/RunSimulator.ExecutionBoundary.cs)
- JSON 行集成测试核对输入拒绝后 `get_state` 返回逐字段相同的决策及 revision。5 个客户端模拟响应检查均只提交一次动作。会话的 17 个定向测试覆盖故障、超时或失去同次执行的连续性后截断，并验证迟到的恢复帧不成为该次提交的回执。 [CLI 检查](../vendor/sts2-cli/tests/test_run_protocol.py) · [客户端检查](../vendor/sts2-cli/tests/test_execution_failure_clients.py) · 会话检查（`tests/schema/cli-session.mjs`）
- 存档写入成功、无效参数、文件读写失败及失败的保存退出均保留原决策。已有局时拒绝挂接存档，空闲进程在拒绝残缺存档后可读入合法存档。Wood Carvings 的待决选牌拒绝 `end_turn`，Neow 的普通事件页拒绝 `skip_select`，原决策可经 `get_state` 取回并继续提交合法动作。 [存档检查](../vendor/sts2-cli/tests/test_save_load.py) · [待决选择检查](../vendor/sts2-cli/tests/test_event_continuation.py)
