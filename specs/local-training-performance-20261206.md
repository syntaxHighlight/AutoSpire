# Apple Silicon 本地 RLOO 训练性能优化

已完成 · 2026-12-06

## 1. 问题陈述

在 Apple M4 Pro（14 核 CPU / 24 GiB 统一内存）上使用当时的 26M 参数五角色默认配置（[scene-20m-mingru-critic.yaml](https://github.com/syntaxHighlight/AutoSpire/blob/9d774ddb30e677c8ea03d972eae872ef3fdd78be/configs/models/scene-20m-mingru-critic.yaml) 与 [rloo-all-characters.yaml](https://github.com/syntaxHighlight/AutoSpire/blob/9d774ddb30e677c8ea03d972eae872ef3fdd78be/configs/training/rloo-all-characters.yaml)）运行整局 RLOO 训练时，268 轮累计墙钟 8,632.2 s（2.40 h），其中更新阶段占 **84.6%**（7,305.1 s，近 50 轮中位 34.35 s/轮），每 32 轮一次的 160 局留出评估占 **12.9%**（1,116.7 s，第 256 轮已涨至 187.8 s）。

基于第 267 轮检查点的本地同步剖析（8 组 × 4 局、5,802 决策）证实了四类明确的性能瓶颈：

1. **批规划纯 CPU 二次爆炸（占更新 21.5%–23.9%）**：接入场景压缩后单帧 `actor_tokens` 降至约 18 行，[recipe_batching.py](../src/autospire/mlx_model/recipe_batching.py) 中 `plan_scenes` 触发上百万次 Python 嵌套迭代与 dataclass 分配，在 32 局上耗时 **4.02 s**（含 `plan_critic` 0.36 s 合计 **4.48 s**），64 局估算约 7–8 s，期间 GPU 闲置。
2. **留出评估硬编码单并发与冷启动（占总墙钟 12.9%）**：[online.py](../src/autospire/training/online.py) 的 `_evaluate_recipes` 硬编码 `concurrency=1`、`actor.set_producers(1)` 与单 `lane` 解包，每次评估冷建引擎池并串行跑完 5 角色 × 32 局，而训练池的 24 个温引擎完全闲置。
3. **更新阶段碎片化 Python 构图与重复主机准备（占更新 13.0%）**：32 局中 `*_graph` 合计 **2.99 s**；Critic 逐帧处理 `map_nodes` 与特权锚点、SceneEncoder 逐帧构图与反复类型转换、EMA 后继目标在自动微分图内构建，以及 History 前反向重复执行 `_settled_vectors` 主机准备。
4. **在线推理与 Metal 内核冗余开销**：虽然当前采集（中位 22.3 s）借 `maxPolicyLag=1` 重叠进更新，但一旦更新加速至 ~20–23 s，在线推理（`device_service_ms` 占满 21.9 s）将立刻成为新瓶颈。当前每批推理都在重复拼接转置 12 层冻结权重、逐条评分、多次同步、重复计算 `scene_layout()`，且 `mlx_affine_scan` / `_mlx_segmented_readout` 将动态 batch/time 维度写进 Metal 编译模板导致 JIT 重编译。

## 2. 解决方案

在不改变模型结构、训练目标、优化器契约与检查点实验身份（保持可直接续训现有实验目录）的前提下，按以下四条等价优化主线与执行配置调优系统性降低本地训练墙钟，同时控制 Mac 24 GiB 总内存安全水位避免系统卡顿：

1. **批规划算法与数据结构优化（[perf-019](../issues/perf-019.md)）**：消除 `plan_scenes` / `plan_critic` 内层对象分配与冗余嵌套迭代，为满足数学最优条件的整段提供 O(N) 快速路径并向量化/标量化长段规划，规划结果与现行精确 DP 保持一致。
2. **留出评估多并发与温池复用（[perf-020](../issues/perf-020.md)）**：解除评估单并发与单 `lane` 解包限制，当训练引擎已是 `exact` 模式时直接复用训练温 `RecipeCollector`，使用配置并发度并允许跨角色面板共享引擎池，保留每个种子的独立确定性 `policy_seed`、目录结构与课程晋级语义。
3. **训练构图向量化与批数据复用（[perf-021](../issues/perf-021.md)）**：向量化 Critic 批构图与 `SceneEncoder` 末尾拼接，减少 `_fold`/`_relate` 整表精度往返，将 `_successor_targets` 移出自动微分 trace，在 `_CohortAdjoint` 缓存历史主机准备结果，并评估 `mx.async_eval` 双缓冲是否带来稳定整步收益。
4. **在线推理轻量化与 Metal 模板修复（[perf-022](../issues/perf-022.md)）**：缓存冻结推理权重与操作表、在线评分切到批处理路径、缓存多选 `_choice_context`、修复 Prefix 虚耗 `work_limit` 并合并 `_sample` 同步、复用采集侧 `scene_layout()`，同时将 Metal 内核中的动态 `B`/`T` 改为运行时 shape 读取。
5. **本机执行配置调优与配对验收（[perf-023](../issues/perf-023.md)）**：在 24 GiB Mac 上核实并发、批宽、MLX 缓存上限与更新内存预算的组合，在保持内存安全余量、不引发系统卡顿的前提下最大化提交吞吐，记录前后配对实测证据并同步文档。

## 3. 调用场景

| 编号 | 调用场景 | 验收 |
| --- | --- | --- |
| S1 | 本地 RLOO 更新规划 32/64 局轨迹的 history、actor 与 critic 批次时，CPU 规划耗时显著下降且切分与预算约束一致。 | A1 |
| S2 | 训练达到评估轮次时，多角色留出评估并发复用温引擎池完成 160 局并正确产出面板指标与课程状态。 | A2 |
| S3 | 训练更新执行 Critic、SceneEncoder、EMA 后继与 History 前反向时，构图耗时显著下降且损失与梯度在数值容差内等价。 | A3 |
| S4 | 在线采集执行 `RecipeActor` 批推理与回执结算时，不重复组装冻结权重或 `scene_layout`，无动态形状 Metal JIT 抖动，行为审计通过。 | A4 |
| S5 | 维护者以默认配置在 M4 Pro 上续训现有实验目录并运行 `autospire profile` 配对对照，获得可复核的端到端吞吐与内存水位证据。 | A5 |

## 4. 实现决策

- **兼容策略**：遵守项目开发阶段主线契约与用户授权，不保留旧的单并发评估或冗余构图兼容分支；同时保持检查点、模型配置、`experiment_id` 与现行主线一致，使现有 `.local/runs/train/rloo-all-characters-23M-16x4` 可直接续训。
- **批规划等价性**：`plan_scenes` 与 `plan_critic` 的优化须保留相同的内存峰值估算模型与最小代价切点语义，继续通过现有单元测试与 Z3 oracle 对照（若可用）。
- **已排除的非优化项**：按实测结果，不通过强行合并 cohort 或放大 Critic/Actor 批宽追求 GPU 提速（已证实纯计算稳定在 14.3–14.5 s 且抬高内存）；不改动优化器实现与 C# 引擎协议。
- **Mac 内存约束**：24 GiB 主机下保持 MLX 活跃内存与缓存、主机轨迹及 24 引擎进程总占用留有安全余量，防止进入高内存压力/swap 导致系统卡顿。

## 5. 测试与验收

验证入口沿用 [项目配置](../.gnosis/project.json) 的 `uv run --project . --locked python -m pytest -q tests/autospire`、[Metal 内核检查](../tests/kernels/)、`autospire train --debug-validation` 行为审计以及同检查点配对剖析。

- [x] **A1 批规划提速与等价（S1）**：`test_recipe_batching.py` 全部通过（离线环境未装 `z3-solver`，`test_batch_planning_z3.py` 跳过，已通过 1,952 次随机精确 DP 对照补齐等价核验）；32 局样本中 `_plan_recipe_update` 由 4.48 s 降至 0.174 s（`plan_scenes` 4.02 s → 4.6 ms），同步 profiling 批规划降至 0.118 s（占比 21.5% → 1.0%）。[perf-019](../issues/perf-019.md)
- [x] **A2 留出评估并行化与确定性（S2）**：评估多并发、温池复用与并发控制台回归测试通过；同第 267 轮权重 2 角色 × 8 种子（16 局）实测与单并发冷池结果逐位一致，墙钟由 20.58 s 降至 4.48 s（4.59× 加速）。[perf-020](../issues/perf-020.md)
- [x] **A3 训练构图与主机准备优化（S3）**：模型、Critic、SceneEncoder、History 与 RLOO 单测全通过；同检查点 32 局样本中单位决策 `*_graph` 总耗时下降 34.8%（其中 `history_backward_graph` 下降 88.0%），纯更新单决策耗时由 3.784 ms 降至 2.714 ms（+39.4%）。[perf-021](../issues/perf-021.md)
- [x] **A4 在线推理与 Metal 内核修复（S4）**：`tests/kernels/`（154 passed）与全量 Python 回归通过；32 局 4,303 决策 `--debug-validation` 最大行为 logP 误差 `0.002799 < 0.005`；Metal 核已改为运行时 shape 读取；冻结缓存 + 批处理评分 + `scene_layout` 复用已落地（`host_prepare_service_ms` 单位请求降 23.9%）。[perf-022](../issues/perf-022.md)
- [x] **A5 配对端到端吞吐、内存水位与文档同步（S5）**：完成第 267 轮检查点 64 局在线 A/B/C 对照（调优至 `28/16/28/4ms` 后 2 轮提交吞吐达 320.8 决策/s、单轮最高 341.2 决策/s，进程树 RSS 峰值 6.39 GiB、MLX 活跃峰值 5.26 GiB），核实 `experiment_id` 不变可直接续训，实测数据已同步至 [本地实验历史结论](../reports/local-experiment-conclusions-20261201.md#12-月-6-日-apple-silicon-批规划并发评估与构图优化)。[perf-023](../issues/perf-023.md)

## 6. 范围之外

- 修改模型结构超参（如改变 `compression.width`、主干层数、Critic 架构或优化器算法）——需单独评估训练收敛效果，不纳入本次等价性能优化。
- 修改 C# 引擎协议或重新构建原生 DLL。
- 跨机器分布式采样或 CUDA 专属 FlashAttention 内核。

## 7. 补充说明

本规格依据 2026-12-06 本地实测证据综合，已获用户直接发布与实施授权，具备立即实施条件。
