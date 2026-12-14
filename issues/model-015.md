---
id: model-015
title: 按工作量批量执行多局 GRPO 决策块
status: cancelled
category: enhancement
triage: ready-for-agent
depends_on: [model-012, model-013]
---

**2026-12-14 取消。** Swift GRPO 设备批已随 4b2fb5ac 退役，停止旧编译变体对照。现行 PyTorch 批处理测量见[训练规模报告](../reports/training-scale-20261213.md)。 [现行训练边界](../docs/adr/0012-rust-training-batches.md)

当前入口逐局分块构造目标和梯度，完成后一次 Adam。让已准备的不同局在同一设备批执行，保留整组归约与逐局因果历史。 [GPU 更新 B4](../specs/grpo-cpu-gpu-pipeline-20261122.md#b4-满组后提高-gpu-更新有效工作量)

- [x] 批量消费独立决策及历史片段，按槽与位置回填 cotangent。固定输入逐项对照优势、权重、logP、差分损失、梯度和一次 FP32 Adam。
- [x] 验证设备预算、长尾及超限回退和数值失败路径。局部梯度保留至整轮审计完成。
- [ ] 复用现行内核，按实际形状比较原生、打包或融合路线及编译变体。记录冷编译、稳态、dispatch、溢出回退和峰值。 [验收 A4](../specs/grpo-cpu-gpu-pipeline-20261122.md#5-验收与测量)

已接入不可变逐局训练列与试验性的多局设备批。批次预留场景 token、场景 attention pair 和历史规模，超预算逐局回退。沿用打包场景和原生因果历史，按局回传历史梯度，在整轮审计通过后提交一次 Adam。FP32 固定组、KL、超预算回退和迟到行为审计失败回归均通过。四局固定 BF16 对照的中位耗时从 4.96 降至 4.77 秒，活跃峰值从 4.51 升至 6.01 GB，保持显式试验开关。 [训练器](../swift/Sources/AutoSpireModel/GRPOTraining.swift) · [定向测试](../swift/Tests/AutoSpireModelTests/GRPOTests.swift) · [BF16 实测](../.local/grpo-pipeline-validation.hJJ29d/multi-episode-update.jsonl)
