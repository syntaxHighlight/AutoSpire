---
id: model-003
title: 接通场景主干和有限加组合的完整动作采样
status: done
category: enhancement
triage: needs-triage
depends_on: [model-001]
---

本文引用的旧 Node 源码和用例可按[历史提交与文件回查方法](../reports/rebuild-evidence.md#node-诊断与历史用例)查阅。

将当前变长场景与给定的历史嵌入输入场景 Transformer，交付完整合法动作和计入根概率的行为对数概率。主干可用固定历史嵌入单独验收。 [模型规格 B3／A3](../specs/scene-policy-20261120.md#b3-共享场景主干与完整动作概率)

- [x] 每条规范完备动作恰好落入一个根候选。有限候选直接采样，选中组合入口才通过 cross-attention decoder 做合法前缀选择。每个组合解码步复用当前场景末层输出。
- [x] 在小混合域穷举概率和与唯一路径。覆盖空提交、独立取消、非法扩展及父动作开启真实子场景。
- [x] 固定 logits 与抽样输入核对当前合法域、完整命令以及采样和训练重算的完整动作概率。无合法候选或根归属冲突可定位失败。

语义对照使用了[公开动作类型](../specs/scene-action-schema-20261117/schema.d.ts#L519)和旧 Node 动作 codec 样例（`tests/schema/action-codec.mjs`）。

混合根与组合域的概率穷举和为 1，采样与重算使用相同合法域。[策略测试](../swift/Tests/AutoSpireModelTests/ScenePolicyTests.swift)
