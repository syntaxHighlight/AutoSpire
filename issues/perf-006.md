---
id: perf-006
title: 推进引擎与模型交互提速
status: cancelled
category: enhancement
depends_on: []
---

**2026-12-14 取消。** 原 C# 与 MLX 生产链路已退出主线。bridge-019 与 perf-008 的剩余实验同步取消，A1–A8 未全部验收。现行吞吐见[第四轮报告](../reports/cuda-end-to-end-training-round4-20261213.md)。 [现行训练边界](../docs/adr/0012-rust-training-batches.md)

已发布 · 2026-11-24

从原生动作提交、公开观察生成到主机准备、模型评分和回执的生产链路提速。精确 RNG 用于原版对拍与留出评估。分布等价模式的实际采用按专项实验结果确定。 [规格和公共验收](../specs/engine-model-throughput-20261124.md)

| 类别 | 可独立推进的工单 |
| --- | --- |
| 直接实施 · 原生侧 | [精确 RNG 契约](bridge-015.md)、[帧内查询](bridge-016.md)、[地图剪枝](bridge-017.md)、[紧凑列](bridge-018.md)、[提交并续行](bridge-019.md) |
| 直接实施 · Python 侧 | [解码调度](pymlx-011.md)、[场景准备复用](pymlx-012.md)、[发批与交付](pymlx-013.md) |
| 实验 | [分布等价随机](perf-007.md)、[模型交互](perf-008.md)、[原生缓存](perf-009.md) |

- [ ] 核对 A1–A8 的可访问证据。实验未进入产品的候选记录原因及其适用输入。
- [x] 使用当前生产入口做固定输入和代表性实局对照。记录实际引擎身份、策略权重、组配置、线程与内存预算、资格、行为 logP 和首个已提交更新。将结果交给既有 [Python 切换验收](pymlx-009.md)，沿用其独立判断。

48 个原始槽均合格，审计最大绝对 logP 误差 0.002182，更新提交 2,796 次决策。采集和资格 16.17 秒，整轮 72.82 秒。完整场景列和续行中间快照仍需分项验收。 [本轮报告](../reports/engine-model-throughput-20261124.md)
