# 01 连续布局契约与分段数学参考

## What to build

按 ../spec.md 定义 packed 容量、cu_seqlens、chunk 描述符及输出还原索引；实现独立 CPU 数学参考与测试，明确空段、有效行和状态形状。

## Blocked by

None

## Status

ready-for-agent

## 验收标准

- [x] 输入、容量、段界与原 query 位置映射校验完整，无轨迹截断。
- [x] 多段输出、初末状态及梯度对照逐条参考通过，跨段影响/梯度为零。
- [x] 覆盖空段、尾块、容量尾部、FP32/BF16 与非方形状态。

## Comments

2026-10-23：用户确定准备实现；已定位现有 dense 接口，尚未实施。

2026-10-23：已完成。代码、公开策略／训练入口、CPU及真实MPS验证已验收；依赖亦已完成。完整测试、原生执行、容量与独立资源测量及限制见[统一验收记录](../../../docs/validation/model-input-compute.md)。Status保留triage语义，完成情况以勾选和本条记录为准。
