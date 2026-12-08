# v8 本地训练采集与更新吞吐优化

已完成 · 2026-12-07

## 1. 问题陈述

在完成 v8 可见场景交互架构（`2223a121`）与初步批规划/向量化修复后，Apple M4 Pro（14 核 10P+4E / 24 GiB，Python 3.14t 自由线程 `gil_enabled=False`，28 路引擎，16×4=64 局/轮）上的实测基线为：

- `maxPolicyLag=1`：`401.3 dec/s`，`capture=9.72 s`，`update=6.74 s`，`overlap=7.53 s`，`wall=8.98 s`，峰值 GPU `3.87 GiB`（[v8-opt-lag1](file:///Users/unlikely/projects/AutoSpire/.local/runs/profile/v8-opt-lag1/profile.json)）。
- `maxPolicyLag=0`：`341.5 dec/s`，`capture=5.12 s`，`update=5.46 s`，`wall=10.71 s`，峰值 GPU `4.15 GiB`（[v8-opt-lag0](file:///Users/unlikely/projects/AutoSpire/.local/runs/profile/v8-opt-lag0/profile.json)）。
- `maxPolicyLag=0 --device-memory`（Round 2，3,794 决策）：`update=7.03 s`（[v8-opt-devmem-lag0](file:///Users/unlikely/projects/AutoSpire/.local/runs/profile/v8-opt-devmem-lag0/profile.json)）。

逐阶段剖析暴露出四类新的结构性瓶颈：

1. **单线程 `asyncio` 事件循环阻塞采集批宽（关键路径）**：`lag=0` 下 `recipe_binding_and_settlement_ms`（`3.14 s`）+ `native_decode_ms`（`0.67 s`）+ `host_prepare_service_ms`（`0.44 s`）合计占满单线程事件循环 `4.31 s / 5.12 s`（84%，每步 `~1.13 ms`）。即便有 28 路温引擎和 `rolloutBatchSize=16`，事件循环在单次 GPU 批（`~7.5 ms`）内最多仅能喂入 6–7 个请求，导致在线推理被迫打成 `619` 个小批（`mean_w=6.2`；`lag=1` 下 `481` 批、`mean_w=7.9`、`device_service_ms=9.48 s` 占满 `97%` 采集墙钟）。
2. **在线推理非主干算子未融合/未编译**：在 `w=8` 时，`advance_histories`、`SceneEncoder`、`_read_training_decisions` 与 `sample_roots_arrays` 占在线 GPU 批耗时约一半；批宽提升至 `16–24` 并减少小批 launch 次数后，在线 GPU 单位决策耗时可显著下降，同时大幅减轻 `lag=1` 下与 Learner 的单 GPU 争抢。
3. **Learner 端仍有可观可消除开销**：
   - `gradient_batch` 占更新 `65.4%`（`4.60 s`），训练侧 `packed_stack` 当前完全未启用 `mx.compile`（`learnerSceneCompile.traces=0`），且超过 `3.5–4.15 GiB` 的大批次出现 `1.47–1.69 ms/dec`（相对 `3.0 GiB` 批次 `0.98 ms/dec`）的延迟跃升，疑与 `mlxCacheLimitMiB=2048` 过紧导致的 Metal buffer 频繁回收有关。
   - `critic_gradient_batch`（`0.805 s`，11.5%）因 `_CRITIC_DISPATCH_COST=8192` 被拆成 `14` 个峰值仅 `1.05–1.35 GiB` 的碎批。
   - `history_forward_graph`（`0.311 s`）慢于其自身 GPU 求值（`0.233 s`），且 `batch_planning` 在大 cohort 下回升至 `0.286 s`。
4. **`maxPolicyLag` 结论已明确**：单 GPU 下 `lag=1` 已将 `100%` 的 `update` 重叠进 `capture`（`overlap ≈ update`），抬升至 `2–4` 无法增加 GPU 算力且引入 off-policy 截断损失与额外内存占用，故本次保持 `maxPolicyLag=1`，聚焦真正缩短单轮 CPU/GPU 总工作量。

## 2. 解决方案

在不改变模型架构、训练目标、数值契约与 `experiment_id`（保持现有实验可复现/可续训）的前提下，分四个独立切片推进：

1. **采集端事件循环去阻塞与绑定/结算加速（[perf-024](../issues/perf-024.md)）**：
   - 剖析并瘦身 `recipe_binding_and_settlement_ms` 热路径（`DecisionRecipes.from_wire`、`RecipeContinuity`、`RecipeStep` 结算与复用拓扑）；
   - 利用本机无 GIL 的 Python 3.14t 与多核 CPU，将每步回执的绑定、Critic 输入绑定、结算与 `prepare_decision` 从单线程 `asyncio` 事件循环安全卸载到有界工作线程池，并适当放开传输层 `_DECODE_WORKERS`。
2. **在线推理 GPU 路径加速与宽批适配（[perf-025](../issues/perf-025.md)）**：
   - 剖析在线 `RecipeActor._sample` 在宽批（`w=16..28`）下的子阶段耗时（`advance_histories`、`SceneEncoder`、主干、`_read_training_decisions`、`sample_roots_arrays`）；
   - 在保证行为 logP 审计严格通过（`< 0.005`）与零动态形状编译抖动的前提下，消除冗余 host-device 往返并按实测收益对在线高频算子做向量化/编译优化。
3. **Learner 批合并、构图/规划瘦身与训练编译评估（[perf-026](../issues/perf-026.md)）**：
   - 调优 `_CRITIC_DISPATCH_COST` 将 Critic 合并至每 cohort 1 批（`~14 -> ~6` 批），保持峰值显存安全；
   - 优化 `_prepare_settled_vectors`（压低 `history_forward_graph`）与 `plan_scenes`/`plan_critic` 大 cohort 规划耗时（压低 `batch_planning`）；
   - 实证评估训练侧 `packed_stack` 启用 `mx.compile` 的数值等价性、Metal 稳定性与真实吞吐收益（若不稳定或无净收益则记录结论不强合）。
4. **本机配置调优与配对端到端验收（[perf-027](../issues/perf-027.md)）**：
   - 对 `rolloutBatchSize`（`16 -> 20/24/28`）、`rolloutBatchWaitMilliseconds`、`mlxCacheLimitMiB`（`2048 -> 4096/6144`）进行受控 A/B 实测；
   - 运行 64 局配对 `lag=1` / `lag=0` 剖析与 `--debug-validation` 行为审计，确保 24 GiB 主机内存水位安全并同步结论至 [本地实验历史结论](../reports/local-experiment-conclusions-20261201.md)。

## 3. 调用场景

| 编号 | 调用场景 | 验收 |
| --- | --- | --- |
| S1 | 28 路并发在线采集收到引擎回执时，解码、绑定、结算与 `prepare_decision` 不阻塞单线程 `asyncio` 事件循环，在线批宽充分拉高。 | A1 |
| S2 | `RecipeActor._sample` 执行宽批在线采样时，单批/单决策 GPU 延迟下降，行为 logP 与训练重算在容差内一致。 | A2 |
| S3 | Learner 执行 RLOO 更新时，Critic 碎批合并、`history_forward_graph` 与 `batch_planning` 显著缩短，且训练侧 `mx.compile` 经实测决定采纳或否决。 | A3 |
| S4 | 维护者以优化后默认配置在 M4 Pro 上运行 64 局 `autospire profile`（`lag=1` 与 `lag=0`）与 `--debug-validation` 审计，端到端吞吐相对 `401.3 dec/s` 基线实现可复核净提升且内存安全。 | A4 |

## 4. 实现决策

- **兼容策略**：遵守项目主线契约，不保留旧的串行事件循环开关或冗余兼容层；不改变模型超参、loss 定义、优化器语义及 `experiment_id`。
- **并发与线程安全**：卸载到自由线程池的对象须为只读共享（如 `RecipeVocabulary`、冻结 `RecipePolicy` 元数据字典）或单局独占（如 `_Ledger` 在同一 `run_id` 串行推进），不跨线程并发修改同一 `_Ledger` 或 MLX 计算图；所有 MLX 执行仍严格限于各自单设备线程（`RecipeActor._executor` 与 `autospire-learner`）。
- **保持 `maxPolicyLag=1`**：本机单 GPU 上不引入多轮滞后队列（原因见上文剖析）。
- **实测驱动取舍**：训练侧 `mx.compile` 与各项配置调参必须以同基线实测吞吐、显存峰值和数值审计为判据，不凭局部算子时间宣称整体加速。

## 5. 测试与验收

验证入口沿用 `uv run --project . --locked --offline --no-sync python -m pytest -q tests/autospire tests/kernels`、`ruff check`、`autospire train --debug-validation` 与 `autospire profile`。

- [x] **A1 采集事件循环去阻塞（S1）**：利用 Python 3.14t 自由线程将回执绑定/结算（带取消安全等待）与 `prepare_decision` 卸载至有界线程池，同步优化稀疏系数比对与解码并发。`lag=0` 64 局采集平均批宽由 `6.2` 提升至 `10.2`、批数由 `619 → 407`/轮、采集墙钟由 `5.12 s → 3.74 s`（单决策 `-32.0%`）；全量并发/采集单测与 `--debug-validation` 通过。[perf-024](../issues/perf-024.md)
- [x] **A2 在线推理 GPU 提速（S2）**：实现批宽无关向量化逆 CDF 采样（`w=24` 采样 `1.13 → 0.43 ms`，`-62%`）、`RecipePolicyDecision` 延迟切片与 `SceneEncoder._relate` 2-matmul 合并；无新增编译缓存抖动，5 角色 2 轮 `--debug-validation` 最大行为 logP 误差 `0.000107 / 0.000139`（`< 0.005`），新增 `test_sample_roots_arrays_is_batch_width_invariant` 覆盖批宽不变性与零概率/键长边界。[perf-025](../issues/perf-025.md)
- [x] **A3 Learner 批合并、构图与编译评估（S3）**：`_CRITIC_DISPATCH_COST` 调至 `65536` 将 Critic 批数由 `14–16` 合并至 `6–8`（`plan_critic` 降至 `0.5 ms`，同步剖析 `critic_gradient_batch_graph` 降 `39.3%/dec`）；优化 `_combine_offsets`/`_combine_coefficients` 与 `plan_scenes` 早停阈值（`history_forward_graph` 降 `24.1%/dec`、`gradient_batch_graph` 降 `20.9%/dec`）；实测训练 `packed_stack` `mx.compile` 无净收益（`223.8 vs 222.0 ms/batch`）而保留 eager 路径；全量 RLOO/batching/policy 单测通过。[perf-026](../issues/perf-026.md)
- [x] **A4 端到端配对压测与文档同步（S4）**：调优 `rolloutBatchWaitMilliseconds=2`（保持 `batch=16`、`mlxCacheLimitMiB=2048`）后，64 局 `lag=1` 稳态吞吐由 `401.34` 提升至 **`572.82 dec/s`**（`+42.7%`，单轮最高 `597.77 dec/s`，峰值 `4.09 GiB`），`lag=0` 由 `341.47 → 426.63 dec/s`（`+24.9%`）；全量 835 passed + `ruff` 全过 + 独立审查发现已全部修复并复测，`experiment_id` 不变，实测记录已同步至 [本地实验历史结论](../reports/local-experiment-conclusions-20261201.md)。[perf-027](../issues/perf-027.md)

## 6. 范围之外

- 将 `maxPolicyLag` 改造为多轮预取队列（`lag=2–4`）。
- 修改模型结构超参、损失函数或优化器算法。
- 修改 C# 引擎协议或重新编译原生游戏引擎。

## 7. 补充说明

本规格基于 2026-12-07 对 `2223a121` 的全链路实测剖析综合，已获用户直接发布并实施授权。
