# 15: Scene 编译边界收敛

关联：[设计规格](../spec.md#补充规格数据管线解耦与-scene-编译边界收敛)。

**What to build:** 实施规格中的Scene 编译边界收敛，复用用户已确认的测试边界。

**Blocked by:** 13 — 模型无关纯数组准备

**Status:** ready-for-agent

- [ ] 分离同类型字段编码、关系聚合和规则 Scene 网络的编译边界，保留参数与数学语义。
- [ ] 审计并按证据采用 shapeless 或有限容量块；前后向均不得依赖完整稀疏维度组合。
- [ ] 验证 FP32/BF16 输出梯度、附件依赖、场景与 padding 隔离，复用有界 VJP。

## Comments

2026-10-29：用户授权 implement-spec；本票尚未完成。
