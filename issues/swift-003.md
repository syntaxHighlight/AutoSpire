---
id: swift-003
title: 交付通用 Swift 结构差分与 MLX 记录嵌入
status: done
category: enhancement
triage: needs-triage
depends_on: []
---

提供与具体场景 schema 独立的结构比较和可训练字段编码。用户负责传入有依据的对齐键、字段布局和字段读取规则。用现有未接入的 Node／Python 原型核对行为。 [迁移规格 B5／A3](../specs/node-to-swift-20261120.md#b5-通用结构差分与记录嵌入) · [差分语义](../specs/scene-action-schema-20261117/model-change-draft.md)

- [x] 递归比较无环结构，区分字段缺席、空和零。普通顺序数组可整段替换。按稳定键比较行时支持增、删、改和重排，两侧重复键可定位。
- [x] 字段布局将多条对象记录转为 MLX 的记录向量、字段向量及存在掩码。验证字段类型和词表范围、部分字段、混合输入和空批次。同一字段可用于当前记录与历史变化。
- [x] 在可用的 Apple Silicon MLX 环境验证前向及梯度，掩码位置的填充值没有编码器梯度。确认相同行为后，替换原型的入口、测试和说明。

用 [结构差分用例](../tests/structure/diff.mjs) 和 [嵌入用例](../tests/model/test_record_embedding.py) 做行为对照。实际场景的连续性、差分覆盖和随机性判定由调用层决定，采集切换可先用诊断策略验收。

项目入口已切换为 Swift 工具。结构比较、稀疏字段、空批次和屏蔽梯度均通过 Swift 测试。既有原型保留作迁移对照。
