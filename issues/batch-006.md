---
id: batch-006
title: 交付可跨局重定位的原生主机批次
status: done
category: enhancement
triage: ready-for-agent
depends_on: [batch-002]
parent: null
---

# 交付可跨局重定位的原生主机批次

本轮已确认。见[训练批次规格](../specs/rust-training-batches-20261212.md)第 6 组验收及 [ADR-0012](../docs/adr/0012-rust-training-batches.md)。

以冻结词表和异构场景样例验证 Rust 并行生产、只读主机数组及 Python 消费接口。覆盖静态地图、牌组共享和动态可见域，不依赖完整机制审核。

## 验收

- [x] 6a 不同长度、空附属区块、仅一个候选和变宽批次按场景拆回后与单独编码一致。边与操作数无跨局引用，牌区、地图原点和访问状态正确。
- [x] 6b 复用缓冲区、变更牌组及跨 Act 后，旧轨迹和在途读取结果不变。改变特权输入只影响 Critic 专用列，公开视图和策略 logits 不变。

- [x] R6 按[原生决策、采集调度与训练重算](../specs/native-rollout-contract-20261212.md)中的同编号场景核对结果。

## 验证入口

从 tests/autospire 下的对应测试扩展，按规格执行适用检查。重点覆盖 test_recipe_batching.py、test_scene_layout.py、test_recipe_critic.py。记录输入、结果和未覆盖范围。

## 证据

[打包测试](../tests/autospire/test_native_batch.py)覆盖跨局重排、空段、单候选、越界、预览、关系、特权空位及策略隔离。真实会话跨局保留只读切片，受控跨幕换牌测试保留旧值。地图状态和原生引用单独用 Rust 样例验证。[集成验收记录](../reports/training-batch-validation-20261212.md)
