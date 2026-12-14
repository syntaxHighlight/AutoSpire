---
id: pymlx-007
title: 迁移固定轨迹训练、GRPO 更新和性能剖析
status: cancelled
category: enhancement
triage: ready-for-agent
depends_on: [pymlx-005, pymlx-006]
parent: pymlx-000
---

**2026-12-14 取消。** 现行更新使用 PyTorch RLOO，停止 Swift 与 MLX 的 GRPO 对照。已有 Muon 偏差仍保留，pymlx-008 的独立结果不变。 [现行训练边界](../docs/adr/0012-rust-training-batches.md)

已发布 · 2026-11-23

在固定可信轨迹和匹配冻结权重上提供 `train-step` 与 `profile-grpo`。交付可作为在线入口唯一更新内核的整组 GRPO。 [规格 B4、A6](../specs/python-mlx-migration-20261123.md) · [现行更新用例](../swift/Tests/AutoSpireModelTests/GRPOTests.swift) · [现行剖析模式](../swift/Sources/AutoSpireModelCLI/GRPOBenchmark.swift)

- [ ] 固定组对照行为 logP、策略/差分/KL 的各自分母、同分组与辅助轨迹、全历史梯度、跨局设备包和预算边界。
- [ ] 优先用 MLX 内置 Adam、Muon、AdamW 与 `MultiOptimizer`。固定权重核对路由、梯度、更新公式和提交状态，借旧分块梯度测试对照整图。晚块审计失败或非有限梯度在优化器前中止，每 epoch 仅一次更新。
- [ ] 两个命令通过可信档案入口复跑。历史、设备批、优化器和同步内存剖析分别可用，分段计时与同步附加开销可区分。

21 项 GRPO 测试通过，覆盖同分、KL、差分、更新回滚、全因果梯度和有预算的跨局设备包。冻结样本的 Python/Swift 总损失分别约 0.496685 和 0.496685，独立参数和优化器对照仍在补齐。 [固定回放](../.local/python-mlx-migration/fixed-variants.log) · [GRPO 测试](../tests/autospire/test_grpo.py)

独立 Swift/Python 参数对照覆盖 126 个参数张量和 494 次策略决策。梯度相对 L2 误差 0.286%。同一输入梯度下原生 AdamW 和 Muon 的更新误差分别为 6.45e-6 和 1.49e-5。端到端 Muon 更新相对误差 30.21%，主要来自 GRU 循环矩阵对小梯度差异的放大。 [独立对照](../.local/python-mlx-migration/fixed-update/comparison.json)
