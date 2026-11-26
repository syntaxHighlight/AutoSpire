---
id: perf-017
title: 消除已验证原生数值列在绑定和消费中的复验
status: done
category: enhancement
triage: ready-for-agent
depends_on: []
parent: perf-013
---

已验收 · 2026-11-26。

原生引用解析已经建立实体地址唯一性和词表绑定，后续绑定、合并和编码仍有重复检查。共享首次验证的只读列和所属信息，内部消费直接使用。首次接收仍验证协议、目录和数据，场景绑定仍确认目标存在和类型匹配。 [B4 与 A4](../specs/release-path-cleanup-20261126.md#a4-原生列一次验证) · [原生列入口](../src/autospire/model_columns.py#L127)

- [x] 同一新资产、原生引用及其场景实体各在首次可判定的边界验证；内部可信消费者复用保证。损坏资产、重复地址、错位、错种类、错误词表和陈旧引用的拒绝行为保持。
- [x] 原生列与 Python 补齐的数值、场景顺序和训练交接结果一致。默认 Python 路径正常处理无原生列输入。

## 验证证据

混合输入回归从序列化回复进入正常训练准备，新列资产只验证一次。实体引用、只读列和首次宿主词表验证覆盖冷入口，内部合批和编码复用已验证列。原生混合和纯 Python 的场景列及策略概率一致。 [计数与训练回归](../tests/autospire/test_model_columns.py#L167) · [在线交接](../tests/autospire/test_scene_column_handoff.py#L334)
