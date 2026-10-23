# 02 分段 Metal WY 前后向

## What to build

实现容量分桶的 packed MPS WY、段内 chunk、分段状态前扫和解析反向。包括 autograd/fake 接口与可导初末状态；保持现有 dense 公共语义。

## Blocked by

01 连续布局契约与分段数学参考

## Status

ready-for-agent

## 验收标准

- [x] 真正 packed GPU 执行；无 Python 逐段模型调用、设备读回排程或 CPU fallback。
- [x] output-only、state-only、联合损失与独立参考的所有梯度通过。
- [x] 同容量签名不同段长复用内核；报告实际分配与工作区生命周期。
- [x] MPS FP32/BF16、跨段状态隔离及尾块通过。

## Comments

2026-10-23：已完成算法边界调查；依赖 01 验收后领取。

2026-10-23：已完成。代码、公开策略／训练入口、CPU及真实MPS验证已验收；依赖亦已完成。完整测试、原生执行、容量与独立资源测量及限制见[统一验收记录](../../../docs/validation/model-input-compute.md)。Status保留triage语义，完成情况以勾选和本条记录为准。
