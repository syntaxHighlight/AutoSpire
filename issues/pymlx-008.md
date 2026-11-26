---
id: pymlx-008
title: 交付 Python 在线训练、调度、评估与恢复
status: done
category: enhancement
triage: ready-for-agent
depends_on: [pymlx-007]
parent: pymlx-000
---

已发布 · 2026-11-23

在 Python 正式 `train` 入口把冻结行为策略、引擎并发、内存核验、CPU 准备与 GPU 批执行接入整轮 GRPO。保留当前的持久化和恢复结果。 [规格 B3、B4、A7、A8](../specs/python-mlx-migration-20261123.md) · [流水线](../specs/grpo-cpu-gpu-pipeline-20261122.md) · [现行恢复入口](../swift/Sources/AutoSpireModelCLI/GRPOExperiment.swift)

- [x] 从零初始化，原槽随机流与冻结策略绑定，完成至少一次有策略信号的提交并从已提交权重独立评估。缓存和成批调度覆盖背压、跨局隔离、驱逐重建及局部失败。3.14t 下验证可变模型单所有者和交接数据的并发边界。
- [x] 使用 MLX SafeTensors 和标准库文件原语承接实验锁、原子检查点和训练/评估诊断。复用旧检查点发布、截断及恢复用例。恢复校验训练身份，按原种子重采未提交轮次，保留上一有效轮次和历史诊断。
- [x] 当前模型和训练样例经 Python 正式入口解释，统计能区分组资格、设备包、墙钟和跨 worker 累计的服务时间。

真实 20M 进程从保留的第零轮检查点重启，提交包含 105 个策略决策的第 1 轮，并继续用该轮权重完成留出评估。8 项检查点测试通过，Adam 及 Muon/AdamW 保存/恢复后的下一次更新完全一致。 [在线及恢复日志](../.local/python-mlx-migration/live-smoke-01-resume.log) · [检查点测试](../tests/autospire/test_checkpoint.py)

首个 48 槽冷轮提交 2,796 个策略决策。未通过审计的热轮留存了原始槽资格和上一提交点。留出评估检查策略、目录、种子与预算，完成报告原子发布。调度取消测试核对设备实际完成前保留准备配额。 [实局日志](../.local/python-mlx-migration/perf-48-recovery.log) · [取消回归](../tests/autospire/test_online.py)

同一检查点恢复复测成功提交第 2 轮的 3,292 个策略决策。 [恢复复测](../.local/python-mlx-migration/perf-48-warm-retry.log)
