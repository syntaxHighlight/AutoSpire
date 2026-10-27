# 04 — 双 Q、IQL 目标与完整路径 EMA

## What to build

依据 [规格](../spec.md)。负责独立可组合的完整动作双Q读出、IQL/MC损失、资格mask、权重停止梯度、可保存恢复的EMA工具。范围新增 src/policy/iql.py（或同责模块）与数值测试，不改scene_trace/trainer/config。预期输入已编码状态[B,D]、完整动作表示[B,A]与转移张量；集成方连接主干与动作编码。目标网络必须排除Flow头、覆盖完整Q路径，无优化器。

实施必须遵守 implement-spec 与 tdd 技能；用户已确认 PolicySession 完整动作链路与转移／Q/V 数值契约测试边界，无需再次询问。只运行有界测试／冒烟，正式训练由用户启动。

## Blocked by

None

## Status

ready-for-agent

## 验收标准

- [ ] 手算随机转移、expectile、真终局／未知后继、非有限检查、微批分母、双Qmin、停止梯度、EMA全路径与恢复。
- [ ] 定向验证通过，记录结果及完成日期。

## Comments

2026-10-27：从总任务 01 拆分；状态不代表依赖解除或已经完成。
