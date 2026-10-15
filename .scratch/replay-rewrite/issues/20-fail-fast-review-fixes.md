# 20：审查后收窄恢复边界并保留原生故障

**What to build:** 修复子代理审查发现的五项问题。引擎／协议／内部不变量失败立即终止当前构建，不作为来源歧义进入搜索；保留必要的单人宝箱自动领取及原始异常。

**Blocked by:** None。

**Status:** ready-for-agent

## 验收标准

- [x] 原生错误区分 fault 与显式 rejection；Python 保留原始响应、异常链，不把引擎错误降级为候选冲突。
- [x] 删除“持有 Stampede + 通用自动出牌”推断结束回合的分支。
- [x] abandoned_resume 仅接受来源绑定失败；候选身份不变量失败不得借未来重载跳过。
- [x] 同名但禁用的药水／卡牌奖励不触发初始化搜索；仅对象确实缺失时提供对应候选域。
- [x] 宝箱领取同步异常、异步异常、缺失授予回执立即传播；解除回调，不等待通用超时，不重试结算。
- [x] 原生集成、非集成契约、五角色各五局、39 条来源定向回归完成并记录覆盖变化。

## Comments

- 2026-10-15：五项修复已实现。GameAction.CompletionTask 在 ExecuteAction 同步抛错时不会完成，因此桥接本适配拥有的 PickRelicAction 实际 Execute Task；不对任意游戏动作添加恢复。Program 对错误包停止后续状态观察，避免二次失败覆盖首次错误，并终止已故障的 checkpoint 会话。
- 验证：48 项原生集成通过，5 项非 integration 被过滤；295 项非集成通过，34 项 integration 被过滤。五角色各五局共 25 局正常终止；不代表 25 局胜利。mypy 25 个文件、改动范围 Ruff、两仓库 diff whitespace 通过。原生任务总并发不超过 4，DOTNET_PROCESSOR_COUNT=1。
- 39 条覆盖变化和剩余问题见 `docs/validation/replay-terminal-turn.md`。不通过增加预算或恢复不充分推断维持旧完成率；独立 IR 复播未在本轮 39 条中执行。
