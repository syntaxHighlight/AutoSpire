# 13: 模型无关纯数组准备

关联：[设计规格](../spec.md#补充规格数据管线解耦与-scene-编译边界收敛)。

**What to build:** 实施规格中的模型无关纯数组准备，复用用户已确认的测试边界。

**Blocked by:** 12 — MLX 原生训练、混合精度与性能收敛

**Status:** ready-for-agent

- [x] 抽离模型拥有的确定性准备，明确 NumPy 数组与 CPU 元数据契约。
- [x] 所有字段、Scene、动作与历史打包在 CPU 完成，在消费边界统一转换 MLX 数组。
- [x] 复用现有缓存身份与语义，模型参数树、完整动作及恢复兼容；补既定边界契约测试。

## Comments

2026-10-29：用户授权 implement-spec；本票尚未完成。

2026-10-29 实施中：已建立无模型 HostBatchPreparer/HostPreparationConfig、NumPy Scene/字段/完整动作/历史与静态 Flow 契约，并接入 MLXPolicy 消费边界。39 项现有 GPU 回归通过，覆盖 Scene FP32/BF16 输出与参数梯度、完整历史、PolicySession、BC 及特殊动作；CPU 独立导入、数组 dtype/连续性/边界元数据及缓存重建契约通过。旧 ActionLayout 类迁移与最终 Flow 静态模板消费接线待主代理集成；本票保持未完成，集成后再执行 strict mypy、Ruff 与最终 GPU 验收。

2026-10-29 完成：提交 `274360d`、集成适配 `048f9fb` 及 prepared 消费接口 `9b2c771` 已合入 `641bd33` 并同步回本票分支。`HostBatchPreparer(vocabulary, HostPreparationConfig(...)).prepare_array_trajectory(batch)` 返回 NumPy `inputs` / `flow_inputs` 与独立 CPU `metadata`；`MLXPolicy.consume_host_trajectory(host)` 是消费转换边界。Flow 静态布局、干净标签与权重提前准备，噪声和时间仍由消费端训练随机状态控制；目标校验仅每个有效决策一次，padding 不增加 GPU 同步。

后续 loader 接入：CPU worker 使用上述 factory；消费端转换后将 `PreparedArrayTrajectory` 交给 `MLXPolicy.trajectory_features_prepared(...)` 或 `FlowIQLModel.features_prepared(...)`，复用既有 off/eager 与 compiled 数值路径，不重复领域准备。raw 入口的 padding / include_last_action 语义保留，prepared 入口从实际布局报告物理位置数。训练 loader、MLX Data 依赖和传输 codec 均留给后续票；本票不绑定准备层实现语言。

验收：CPU 两项契约通过，包含新进程实际运行完整 host prepare 后无任何 `mlx` 模块导入、NumPy dtype/连续性、跨轨迹历史/reset/padding 以及现有确定性缓存重建一致；修改涉及的 14 文件 strict mypy、Ruff 和 `git diff --check` 通过。集成适配完成后，GPU 最终 8 项测试全部通过（1.08 秒）：`test_host_preparation.py` 四项（含 prepared off/eager Q/V 输出与全部参数梯度），以及 `test_mlx_global_compile.py` 的动态 Scene/噪声/动作/权重 FP32/BF16 两项、批量会话生成/RNG/回滚两项。此前 39 项针对回归证据继续适用，包含模型保存/恢复、Scene 全部参数梯度、完整历史、BC 和有序/无序/水晶动作。模型参数树与检查点身份未改变；未运行长性能实验，吞吐、预取恢复与后续 Scene 编译增长不属本票完成结论。
