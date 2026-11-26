---
id: model-005
title: 验证真实轨迹上的训练和增量策略一致性
status: done
category: enhancement
triage: needs-triage
depends_on: [model-002, model-004, swift-004]
---

Swift／MLX 策略和训练共用归档回放、历史编码与场景主干。 [模型规格 B5／A5](../specs/scene-policy-20261120.md#b5-训练与在线边界) · [训练验证入口](../swift/Sources/AutoSpireModelCLI/Train.swift)

- [x] 两条真实轨迹合计 104 个实质决策，由 MLX 在 Metal 上完成有限损失及梯度检查、一次参数更新和因果回放。差分使用录制动作与可信后继，历史使用实测的已结算变化。
- [x] 同一权重下，批量与逐步计算的完整动作对数概率最大误差为 `4.77e-7`。另用固定初始化的 MLX 策略直接采集，26 个实际动作的归档概率与同权重回放相比，最大误差为 `1.19e-7`。
- [x] 开局、混合长度轨迹、自动折叠和中断由 Swift 测试及原生轨迹覆盖。在线探针一次命中原生 10 秒操作超时，保留了已确认前缀并失去训练资格。另一局取得可信终局。

批量训练使用[双通道采集](swift-005.md)中的两条复用进程轨迹。固定初始化模型的采集证据位于本机 `.local/swift-learned-policy.jRIiYE/archive2/summary.json`，SHA-256 为 `596c0988ca94f098623e697d02c218e3c55a3f162d172a341da868e53dcbb6e9`。正式模型吞吐另见 [schema-015](schema-015.md)。
