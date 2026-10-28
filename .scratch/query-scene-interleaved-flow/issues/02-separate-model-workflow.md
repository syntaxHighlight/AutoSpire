# 02: 拆开模型计算与训练编排

关联：[设计规格](../spec.md)；首版任务关联[既有总任务](01-replace-policy-architecture.md)，后续评估以规格的阶段顺序为准。

**What to build:** 在现有训练与两种验证入口保持可用的前提下，拆清模型计算、完整动作语义、数据供给与监控的职责，为 MLX 迁移提供边界，不另建训练器。

**Blocked by:** None (can start immediately)

**Status:** ready-for-agent

- [x] 只提取迁移所需的边界；现有模型的完整动作、训练更新及两种验证调用行为保持，给出相关回归证据。
- [x] 模型和训练大文件中的职责可以分别迁移，调用方不直接依赖私有层布局；不增加通用后端注册器或纯转发抽象。
- [x] 保留现有崩溃修复、资源保护、参数统计、日志与进度总数；不回滚其他已有改动。

## Comments

2026-10-28：用户已确认拆分并要求发布。尚未实施；ready-for-agent 不表示依赖已解除。仅发布任务，不启动实现或正式训练。


2026-10-28 实施完成：

- 将 `SceneTraceConfig` 与确定性输入准备分别移到 `policy.config`、`policy.trace_input`，保留 `policy.scene_trace` 的公开导入。输入绑定、地图身份、完整动作引用及序列化格式保持原行为。
- 将共享 `FlowIQLModel` 从训练计算模块移到 `policy.flow_iql`；模型自行定义目标 Q 路径、阶段冻结、Q/V 预测、优化器输出层及共享梯度统计。训练器不再枚举这些内部层。参数结构统计移到 `policy.parameters`，训练侧保留优化器覆盖校验。推理缓存组件选择由模型负责。
- 训练、数据供给、检查点、监控和两种验证继续沿用现有入口；未改依赖、选择协议或模型权重键，未启动正式训练。
- TDD：新增完整历史 Q 目标测试，先因缺少公开模型模块失败，再通过；确认目标与在线完整历史 Q 一致、无策略/V 读出、冻结且能执行 EMA 更新。
- 验证：第一组完整动作历史、输入绑定、三阶段训练/恢复、开发集和独立游戏验证适配测试 47 passed（1 个 MPS 测试未执行）；会话/批量会话、缓存、完整动作、验证编排、进度、编译与资源保护扩展检查 119 passed、2 failed（8 deselected）；参数统计、配置和 IQL 检查 98 passed（2 deselected）。改动源文件严格 mypy、独立新增测试 mypy、ruff、`git diff --check` 均通过。
- 两项扩展检查失败已在未修改基线 `19cb8bc` 复现：`test_training_and_checkpoint_entrypoints_publish_completed_trajectory_counts[imitation]` 缺少旧 imitation 完成进度；`test_package_dependencies_follow_the_declared_direction` 的既有转移数据导入未列入 allowlist。本任务未改这些既有行为。
- 实际验证使用共享现有 Python 环境，`PYTHONPATH=src` 指向本工作树；仅运行 CPU fixture 回归，未执行真实原生引擎或 MPS/MLX 验收。该任务仅建立迁移边界，不声称完成 MLX 模型。
