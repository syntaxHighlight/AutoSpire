# 13: 模型无关纯数组准备

关联：[设计规格](../spec.md#补充规格数据管线解耦与-scene-编译边界收敛)。

**What to build:** 实施规格中的模型无关纯数组准备，复用用户已确认的测试边界。

**Blocked by:** 12 — MLX 原生训练、混合精度与性能收敛

**Status:** ready-for-agent

- [ ] 抽离模型拥有的确定性准备，明确 NumPy 数组与 CPU 元数据契约。
- [ ] 所有字段、Scene、动作与历史打包在 CPU 完成，在消费边界统一转换 MLX 数组。
- [ ] 复用现有缓存身份与语义，模型参数树、完整动作及恢复兼容；补既定边界契约测试。

## Comments

2026-10-29：用户授权 implement-spec；本票尚未完成。

2026-10-29 实施中：已建立无模型 HostBatchPreparer/HostPreparationConfig、NumPy Scene/字段/完整动作/历史与静态 Flow 契约，并接入 MLXPolicy 消费边界。39 项现有 GPU 回归通过，覆盖 Scene FP32/BF16 输出与参数梯度、完整历史、PolicySession、BC 及特殊动作；CPU 独立导入、数组 dtype/连续性/边界元数据及缓存重建契约通过。旧 ActionLayout 类迁移与最终 Flow 静态模板消费接线待主代理集成；本票保持未完成，集成后再执行 strict mypy、Ruff 与最终 GPU 验收。
