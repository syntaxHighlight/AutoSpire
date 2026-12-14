---
id: pymlx-006
title: 迁移场景主干、完整动作评分与增量历史策略
status: cancelled
category: enhancement
triage: ready-for-agent
depends_on: [pymlx-003, pymlx-004]
parent: pymlx-000
---

**2026-12-14 取消。** 旧 MLX 主干与前缀缓存已退出主线，不再补做 Swift 与 MLX 的逐项对照。依赖它的 pymlx-007 同步取消。 [现行训练边界](../docs/adr/0012-rust-training-batches.md)

已发布 · 2026-11-23

交付给定同一权重和场景历史后的 Python MLX 场景策略。共享模型入口承接推理、在线抽样和可微训练。 [规格 B4、A4](../specs/python-mlx-migration-20261123.md) · [模型读出契约](../specs/scene-relations-and-action-readouts-20261121.md) · [代表性模型](../configs/models/)

- [ ] 固定权重核对 CPU 准备列和模型读出，覆盖 Transformer/GRU、FP32/BF16、场景与差分视图、普通和多选动作。优先用公开 MLX 层和原语，特别核对采用内置 GRU 时的状态精度、门权重和投影语义。
- [ ] 核对合法根及后继完整 logP、有限值和梯度，以真实后继生成历史标签。检验当前动作输入的因果隔离。
- [ ] 核对逐步/合批及增量/全前缀等价，覆盖空历史、补多个结算步、驱逐、预算和变长输入。

词表基线 369 字段、2740 枚举和 1660 定义完全相符。8 局 494 个动作全量 logP 最大误差 0.00137，FP32 25 步诊断的批量/逐步误差 2.38e-7。 [冻结对照](../.local/python-mlx-migration/fixed-variants.log) · [FP32 诊断](../.local/python-mlx-migration/train-step.log)
