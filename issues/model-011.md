---
id: model-011
title: 减少分块 GRPO 里的历史前缀重算
status: done
category: enhancement
triage: ready-for-agent
depends_on: [model-009]
---

从共享的历史输入与测量入口验证每局不同反传块规模。历史仍占显著成本时，评估一次按局聚合的历史反向。[规格 B4／A5](../specs/grpo-runtime-io-20261122.md#b4-减少反传中的历史前缀重算)

- [x] 用相同样本对照块大小 16 和 32，报告反传块数、历史处理量、稳态吞吐和活跃峰值。配置选择有实测支持。
- [x] 若拆分历史反向，用每个场景块对历史读出的梯度累加，再做整局历史 VJP。共享编码器两条路径的梯度正确汇合，长尾有精确且有界的路径。
- [x] 不等长局、非零优势、差分和可选 KL 的损失、梯度与一次 Adam 对照通过。若额外拆分没有成立的收益证据，记录测量并选用已证实的块方案。

固定样本选用 32 决策块和宽桶。按局梯度汇聚实际命中 102 步那局，使处理的历史从 320 步降至 232 步，平均更新 3.82 秒降至 3.30 秒，峰值活跃内存 6.14 GiB 降至 3.93 GiB。现行路径只在至少三个有训练信号的块、所需历史至多 128 步且字段行数至多 131,072 时选择整局反传。CPU 不等长、非零优势、差分与 KL 测试和 BF16 同精度 Adam 一阶矩对照通过。[固定对照](../.local/grpo-runtime-io.BPCEyA/fixed-comparison.json) · [Swift 验证](../.local/grpo-runtime-io.BPCEyA/swift-final-validation.log)
