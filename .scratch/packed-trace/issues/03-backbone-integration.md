# 03 Packed Trace 主干与策略集成

## What to build

贯通 scene_trace 有效行打包、所有 GDN 层/循环、checkpoint 和最终输出还原；保留 SDPA、公开策略接口与在线单段状态。更新相关资源分析及正式架构文档。

## Blocked by

01 连续布局契约与分段数学参考

02 分段 Metal WY 前后向

## Status

ready-for-agent

## 验收标准

- [x] 投影到 FFN 保持连续布局，各层不重复拆批打包；参数及联合损失语义不变。
- [x] 完整策略 logits、loss、全部梯度及 checkpoint 开关对照通过。
- [x] 在线追加/crop/事务/会话隔离、SDPA 和保存加载回归通过。
- [x] 完成有界真实更新的独立资源测量与吞吐对照，或明确记录外部条件导致的未测范围。

## Comments

2026-10-23：已完成接口定位；依赖 01/02 验收后领取，不自动开启长训练。

2026-10-23：已完成。代码、公开策略／训练入口、CPU及真实MPS验证已验收；依赖亦已完成。完整测试、原生执行、容量与独立资源测量及限制见[统一验收记录](../../../docs/validation/model-input-compute.md)。Status保留triage语义，完成情况以勾选和本条记录为准。
