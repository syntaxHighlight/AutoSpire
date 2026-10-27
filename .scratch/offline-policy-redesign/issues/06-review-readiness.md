# 06 — 集成审查与正式训练交接

## What to build

依据 [规格](../spec.md)。完成Standards/Spec双轴审查并修复；定向检查、CPU/MPS有界冒烟与资源核验；更新ADR/领域文档及运行说明。正式训练与训练后游戏质量验收由用户运行，不能标为已完成。

实施必须遵守 implement-spec 与 tdd 技能；用户已确认 PolicySession 完整动作链路与转移／Q/V 数值契约测试边界，无需再次询问。只运行有界测试／冒烟，正式训练由用户启动。

## Blocked by

05 — 共享主干单入口分阶段训练

## Status

ready-for-agent

## 验收标准

- [x] 测试通过且无阻塞审查项；正式训练未启动；记录集成分支、命令、资源测量及未验证项。
- [x] 定向验证通过，记录结果及完成日期。

## Comments

2026-10-27：从总任务 01 拆分；状态不代表依赖解除或已经完成。

2026-10-27 完成实现交接：集成分支 `codex/flow-iql-integration`，最终代码修复
`fc27946`。Standards／Spec 两轴发现的词表预检与 MPS FP64 问题均已修复并独立复核，
无剩余代码阻塞。见 [审查](../review.md)、[启动说明](../RUNBOOK.md)。

核心定向检查 66 passed、8 skipped；训练入口相关 328 passed、1 skipped；修复后
受影响检查 147 passed、2 MPS skipped，受沙箱影响的 fake-engine 检查提权通过。
这些测试集合有重叠，不相加成总数。真实 MPS Flow SDPA／GDN2 两项通过；
MPS MC 数值契约及 compiled GDN2 三阶段恢复均通过。最终严格 mypy 覆盖 69 源文件；
各修改文件 ruff、git diff 空白检查通过。

生产尺寸模型完成 BC／MC／joint 各一次更新：真实 637 决策、632 TD，MC 用闭合多选夹具；
该轨迹内最大 352 实体场景动作合法、无 fallback。joint 单次含采样约 14.04 秒，
driver 采样最大约 1.30 GiB，不能当精确峰值或稳态吞吐。详见 [资源记录](../resource-smoke/README.md)。
没有全数据极值、8192 决策累积规模或正式训练质量证据，明确保留这些限制。

四个实施工作树均已安全移除，提交与分支保留。没有运行正式训练、全量认证导出或 50 局评估。
总任务置 ready-for-human，等待用户启动后续运行。
