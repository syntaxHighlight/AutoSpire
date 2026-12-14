---
id: batch-008
title: 发布新契约并验证跨设备恢复与吞吐
status: done
category: enhancement
triage: ready-for-agent
depends_on: [batch-004, batch-007, batch-009]
parent: null
---

# 发布新契约并验证跨设备恢复与吞吐

本轮已确认。见[训练批次规格](../specs/rust-training-batches-20261212.md)第 8 组验收及 [ADR-0012](../docs/adr/0012-rust-training-batches.md)。

以本轮审核资料和主线模型完成发布验收，更新 README 与 docs/engine.md。清理被替代的训练适配路径，保留独立规则对拍能力。

## 验收

- [x] 8a CPU 固定样例对照、MPS 和 CUDA 各完成真实采集、更新、保存及评估。双向恢复验证权重、优化器状态和训练进度，语义身份不一致不能静默续训。
- [x] 8b 报告固定输入局部成本和相同工作负载整轮结果，附配置、样本量、误差口径和回归分析。确认主线无需旧词表或旧协议适配。

- [x] D8 按[设备支持、检查点与采集性能验收](../specs/training-device-validation-20261212.md)中的同编号场景核对结果。

## 验证入口

从 tests/autospire 下的对应测试扩展，按规格执行适用检查。重点覆盖 test_checkpoint.py、test_online_training.py、tests/kernels/ 和真实短轮。记录输入、结果和未覆盖范围。

## 证据

[恢复核对工具](../scripts/check_batch_restore.py)验证固定候选、权重、优化器和 EMA，跨机对照文件摘要及课程进度。使用相同轮 0 检查点对照 MPS 与 L4。旧词表被拒绝。吞吐范围和未分离阶段详见报告。[集成验收记录](../reports/training-batch-validation-20261212.md)
