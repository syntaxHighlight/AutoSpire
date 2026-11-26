---
id: pymlx-005
title: 迁移诊断采集、归档核验和在线内存证据
status: done
category: enhancement
triage: ready-for-agent
depends_on: [pymlx-002, pymlx-003]
parent: pymlx-000
---

已发布 · 2026-11-23

用正式 Python `collect` 从真引擎采集诊断轨迹。独立调用者可按可信组摘要和原局 ID 冷读核验，并把同一套执行证据用于在线整组资格。 [规格 B3、A5](../specs/python-mlx-migration-20261123.md) · [归档契约](../docs/engine.md#从完整局读出胜败和按幕进度) · [资格规则](../specs/scene-action-schema-20261117/reference.md#grpo-采样组)

- [x] 真局一次执行留存目录、资产、原局轨迹和组摘要。优先用二进制流、`hashlib` 和经边界验证的 JCS 库核验所选局的身份、前缀字节和修订连续性。无关局只消费核验所需的元数据。
- [x] 测试篡改、缺帧、跨局、回执歧义、终局及进度未知，能从原槽报告资格和失败原因。
- [x] 在线路径交接有界类型化内存证据，保留分组计划、胜败、进度和训练资格。固定回放入口能区分诊断归档和仅含内存摘要的产物。

原生诊断导出的一局从独立可信摘要冷读，132 条推进和 108 个策略决策通过。冻结 Swift 的 8 局依同一清单独立读回，579 条推进、494 个实质决策及各局分数相符。归档与采集定向验证覆盖序列、篡改、共享资产、内存预算和资格。 [归档测试](../tests/autospire/test_archive.py) · [原生归档往返测试](../tests/autospire/test_collector.py)
