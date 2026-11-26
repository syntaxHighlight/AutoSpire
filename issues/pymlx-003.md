---
id: pymlx-003
title: 迁移场景投影、合法动作和真实因果历史
status: done
category: enhancement
triage: ready-for-agent
depends_on: [pymlx-001]
parent: pymlx-000
---

已发布 · 2026-11-23

用固定原生帧交付 Python 的 `inspect-frame` 及共享的 CPU 语义工具。输出可直接供模型和采集使用的公开观察、完整动作域、观测差分、定义目录及词表布局。 [规格 B2、A3](../specs/python-mlx-migration-20261123.md) · [场景 schema](../specs/scene-action-schema-20261117/schema.md) · [因果历史](../docs/adr/0003-action-before-difference.md)

- [x] 同帧对照公开场景、人读属性、去展示文本模型视图、定义与实例身份、结构差分、机制标签及缺席语义。
- [x] 对照有限动作、多 token 实例绑定、有序选择与集合、取消、强制动作、公开后继和已结算历史。使用现有真样本及其边界反例。
- [x] 有独立证据价值的 Node/Swift 语义断言对应 Python 或经核实等价的 C# 验收点，建立断言和出处映射。

9 个 Swift 固定帧和 6 个已存原生决策的公开场景结果一致，双方拒绝无结果终局。C# 目录 1,660 项定义及 ID 完全相同。真实 12 步轨迹验证了动作绑定和楼层归因。少见披露使用专门固定帧，强制及有序选择有回归测试。 [观测测试](../tests/autospire/test_observation.py) · [回执测试](../tests/autospire/test_publication.py) · [动作测试](../tests/autospire/test_actions.py)
