---
id: model-014
title: 为冻结在线策略增量维护历史 K/V
status: cancelled
category: enhancement
triage: ready-for-agent
depends_on: [model-013]
---

**2026-12-14 取消。** Swift Transformer 历史缓存已随 4b2fb5ac 退役。当前默认模型使用 minGRU，不再筛选旧 K/V 内核和权重视图。 [现行训练边界](../docs/adr/0012-rust-training-batches.md)

在线每一步重新执行时序 Transformer 的整个历史前缀。以冻结策略、逻辑局和修订管理缓存，在设备侧只推进新增因果位置。 [历史与设备策略 B3](../specs/grpo-cpu-gpu-pipeline-20261122.md#b3-在线设备调度历史缓存与可度量的异步)

- [x] 配对核对普通/组合动作的完整分布、跨块位置、多步推进、空前缀、驱逐重建和换权失效。
- [ ] 测按活跃局和历史字节预算的缓存命中、长度敏感性和整条策略耗时。比较原生短查询注意力和仓库解码内核，选择实际形状中等价且有效的路线。
- [ ] 依据同一冻结权重的对照决定是否缓存其计算 dtype 视图。权重切换和恢复保留现行身份。

已实现逐层缓存、多步分块推进和驱逐后重建。关闭缓存或驻留预算不足时使用既有全前缀读取。BF16 投影沿用现有 FP32 注意力归约，历史步骤随动作分数求值。末层多步推进通过原 `0.008` 隐向量误差回归，FP32 跨块位置及 BF16 组合动作概率回归通过。四局在线回放的 213 个动作一致，开启缓存后相对串行的最大 logP 差为 `0.0014323`。热回放 2.44 秒，和无缓存合批相近，活跃峰值增加约 80 MB，默认关闭。 [在线回放](../.local/grpo-pipeline-validation.hJJ29d/frozen-online.jsonl) · [Metal 回归日志](../.local/grpo-pipeline-validation.hJJ29d/swift-tests.log)
