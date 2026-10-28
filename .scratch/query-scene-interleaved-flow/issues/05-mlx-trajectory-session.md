# 05: 贯通整段轨迹训练与增量会话

关联：[设计规格](../spec.md)；首版任务关联[既有总任务](01-replace-policy-architecture.md)，后续评估以规格的阶段顺序为准。

**What to build:** 让真实普通动作轨迹在 MLX 上整段训练，并用相同模型逐步决策，保持历史、因果性与事务一致。

**Blocked by:** 04 — 跑通普通决策的 MLX 学习与生成

**Status:** ready-for-agent

- [x] Scene/完整 Action 交替；决策数、事件位置数、轨迹边界、末尾动作及后继映射明确，历史覆盖不因 token 翻倍减半。
- [x] 固定输入与噪声时，packed、分块、完整前缀和增量输出容差内一致；未来观察和当前监督动作不泄漏到当前 Scene。
- [x] 递归与卷积状态按轨迹、层、共享循环隔离；padding、chunk 边界不污染状态与梯度，重算不截断有效历史反向。
- [x] PolicySession 批量隔离、失败回滚、crop/reset 和权重版本失效覆盖两类缓存、地图、计数与随机流；临时验证分支不提交历史。
- [x] 真实轨迹完成 BC 更新，微批归约保持有效分母；无后继的末尾动作仍有行为监督，超预算显式处理。

## Comments

2026-10-28：用户已确认拆分并要求发布。尚未实施；ready-for-agent 不表示依赖已解除。仅发布任务，不启动实现或正式训练。


2026-10-28 实施与有界验收：

- `MLXPolicy.trajectory_features` 直接消费归档 `ArrayTraceStep.array_scene`，保留完整动作发生时的对象解析；数组更新不构造 `Observation`、`SceneInput` 或记录树。公开观察仍可由在线入口在边界准备一次。Scene query 按场景数及实际主体槽预算组批，合法的大场景独立处理，不裁掉对象。训练默认每段 T 个真实决策对应 2T−1 个真实位置，最后动作仍有 Flow 监督；完整提交历史可显式保留 2T 位置。返回 Scene/Action 位置、轨迹决策区间、已知后继索引及含 padding 的物理位置数；这些后继索引只描述顺序，不授予 IQL 转移认证。
- GDN 同时按 packed 边界重置递归矩阵和 kernel-size 4 卷积缓存；每个独立层、共享循环持有独立缓存。padding 必须在各批行末尾，保持两类缓存并隔离输出和输入梯度。chunk 通过可微缓存传递，不做历史 stop-gradient；重算仅把边界/padding mask 标为非学习元数据。完整、chunk、增量及重算输出/梯度在测试容差内一致，覆盖边界跨 chunk、两层/两循环、未来观察及当前动作因果性。
- `PolicySession.act_batch` 共享 Scene/GDN 批量阶段，随机 key 和历史属于各会话；整批神经求值及合法命令验证成功后才提交。失败/取消、临时 `branch()`、crop 重放和 reset 同时处理两类缓存、地图版本、完整决策/事件计数、终局状态与随机流；模型参数身份或权重版本变化使缓存失效。显式 crop/reset 保留当前随机流；临时 branch 恢复随机流。轨迹及在线决策超预算明确报错，不静默截断。
- 现有 `training.imitation_learning.update` 的 MLX 分支现在执行整段 BC，每个微批先按有效完整动作归约，再以总有效动作数合并梯度；每个微批的数组求值后释放激活图，不跨轨迹保留完整图。保留现有单优化器及一次权重版本提交。无后继的末尾动作参与行为监督。
- 验证：`PYTHONPATH=src /Users/unlikely/projects/AutoSpire/.venv/bin/python -m pytest tests/policy/test_mlx_trajectory.py tests/policy/test_mlx_policy.py tests/policy/test_mlx_gdn.py tests/encoding/test_mlx_fields.py -q`，14 passed；所改 6 个源文件 mypy strict 与 Ruff 均通过。Metal 测试需要升级执行；普通沙箱不暴露 Metal。原生 GDN 固定 16×128，未改成低维 fallback。
- 真实输入只读复用 `.local/data/replay-traces-merged-20261026` 的已归档数组（4551 轨迹，最长 1617 决策；既有 6 条失败来源继续排除）。选择第 3 条零基索引来源 `003fc3910cdc7955` 的 `[0,117)` 连续普通决策，原来源有 703 条记录，因此此项是一个真实连续前缀片段，不是整局。默认 Scene 192、Trace 768、1 层/4 共享循环、chunk 64、MLX 0.32.4、M4 Pro Metal GPU 上各完成一次 AdamW BC 更新：117 有效动作、233 真实历史位置，loss=0.8113964796，grad_norm=2.2235052586。相同 seed/noise 的普通分块与重算结果一致；MLX 分配器峰值分别 1,243,338,296 与 854,940,710 bytes（参数基线约 77,694,168 bytes），故默认 BC 开启重算。未计吞吐，不把有诊断/冷启动的单次更新当性能基准。
- 仍未验收：含水晶/多选的整局由 06/07 接通；最长 10 条完整轨迹、1617 决策长例、完整训练/恢复与硬件吞吐由 09/10/11 验收。原生 GDN VJP 仍约每位置每批 1 MiB 状态工作区；本次 233 位置的实际峰值改善不能证明任意长轨迹已可放入内存，也没有授权正式训练。
