# 细粒度流水线、高并行度与代码结构优化规格

- **日期**：2026-12-14
- **前置基线**：`4ec25592`（[第 1–4 轮规格](native-rollout-and-fused-training-20261214.md)、[第 4 轮报告](../reports/native-rollout-round4-20261214.md)）
- **关联 ADR**：[ADR-0012 Rust 训练批次](../docs/adr/0012-rust-training-batches.md)、[AGENTS.md](../AGENTS.md)

## 问题陈述

前 4 轮改造将单台 L4（20M BF16）吞吐从 ~800 决策/s 提至 `1,620.8`（`16×4 streaming/2`）/ `1,863.0 决策/s`（`32×4 streaming/2`），GPU 活动率 68%，但距离单卡硬件上限仍有显著空洞。逐行审查热路径代码定位到 6 处核心流水线与结构瓶颈：

1. **流式多版本重复池化**：[online.py](../src/autospire/training/online.py) 与 [streaming.py](../src/autospire/training/streaming.py) 为 `streaming/2` 分配 `1 + maxPolicyLag = 3` 套完整 `RecipeActor`（3 份 GPU 模型、3 套 CUDA Graph、3 条高优流、3 个准备线程）、3 套 `NativeRollout`（9 个 Rust 线程）和 3 份 256 MiB FP32 `VisibleRound`（768 MiB），在 12 vCPU 上制造 21 线程超配，且将 64 并发槽位切碎到 3 个独立队列导致 `16×4 streaming/2` 均宽反跌至 `9.77`、宽 1–4 占比升至 `30.7%`。
2. **Actor CUDA Graph 仅 1-Deep 同步**：[actor_graph.py](../src/autospire/torch_model/actor_graph.py) 每批在 GPU 线程内执行 `host.done.synchronize()`，且 [recipe_runtime.py](../src/autospire/torch_model/recipe_runtime.py) 限制设备端最多 1 批在途，导致每批重放之间存在完整主机往返气泡。
3. **自由线程 Python 3.14t 下仍高频穿越 `asyncio`**：[native_round.py](../src/autospire/rollouts/native_round.py) 与 `RecipeActor._schedule` 让每个决策往返 5 次 `asyncio` 事件循环跳转，产生大量短命 `Future`/`Task` 分配与调度抖动。
4. **Learner 约 32%（~405 ms）CPU 打包与 GPU 训练串行**：[rloo.py](../src/autospire/training/rloo.py) 与 [recipe_policy.py](../src/autospire/torch_model/recipe_policy.py) 在 GPU 线程同步执行每个策略微批的场景/动作/后继打包（~317 ms）及 Critic/History 准备，打包期间 GPU 闲置。
5. **Actor 静态打包二次拷贝**：`actor_graph.prepare()`、`static_history.py`、`static_actions.py`、`static_backbone.py`、`scene_encoder.py:pad_scene` 每批在单准备线程分配 30+ 临时 NumPy 数组后再 `np.concatenate` 写入 `_Host.inputs`。
6. **历史结构债**：`layers.py` 与 `recipe_policy.py` 仍保留已被 Whole-Actor Graph 取代的“仅主干 CUDA Graph”旧路径；`VisibleRound` 在 BF16 模型下仍以 FP32 存储 `H`；`_CohortAdjoint.backward_history` 仍逐局发起 `torch.sum` 循环。

## 解决方案

通过四项解耦改造彻底消除上述气泡与冗余：

1. **单共享 Actor 与单共享 Rust 池（`perf-069`）**：流式模式收拢为 1 个共享 `RecipeActor` + 1 个共享 `NativeRollout` 池，更新后在 GPU 线程原地刷新权重；`VisibleRound` 支持按计算精度（BF16）存储并按窗口快照轮转回收；`native_round.py` 热路径改为无 `asyncio` 的纯线程流水线。
2. **真 2-Deep 设备流水线与原地直写 Slab（`perf-070`）**：`ActorGraphs` 为每档维护 A/B 两套静态 GPU 缓冲与两套锁页 `_Host`，`RecipeActor` 改用纯线程调度器在等待 Batch A 的 `done` 事件前先把 Batch B 的 `H2D → Replay → VisibleRound D2D → D2H` 入队到同一 CUDA 流；`actor_graph.prepare()` 预切分 `_Host.inputs` 视图原地写入，消除 30+ 临时 NumPy 分配与 `np.concatenate`；移除废弃的仅主干 CUDA Graph 路径。
3. **Learner 微批 CPU↔GPU 预取流水线（`perf-071`）**：在 `RecipePolicy` 抽出纯 CPU 的 `prepare_training_batch(requests)`，在 `rloo.py` 用单后台线程于 Critic 前向/反向期间预打包策略微批 0、于策略微批 `k` 的 GPU 前向/反向期间预打包微批 `k+1`，并向量化 `_CohortAdjoint.backward_history`。
4. **集成、本地/Metal 回归与单台 L4 同机对照（`perf-072`）**：验证数值一致性、本地/Metal 全回归及单台 Colab L4 对比 `4ec25592` 的实测收益。

## 调用场景

1. **US-1（单共享流式采集与无 `asyncio` 热路径）**：作为在线训练引擎，在 `streaming/1` 与 `streaming/2` 下仅维护 1 套 `RecipeActor` 与 1 套 `NativeRollout`，所有 64–128 并发槽位汇入同一批处理队列，单步采集不经由 `asyncio` 事件循环，消除线程超配与批宽塌陷。
2. **US-2（真 2-Deep GPU 流水与零临时分配打包）**：作为 Actor 推理服务，在 Batch A 仍在 GPU 执行时即向同一高优 CUDA 流发射 Batch B 的 H2D/Graph Replay/D2H，并直接向锁页 `_Host.inputs` 切片原地写入静态输入，消除批间 GPU 气泡与主机二次拷贝。
3. **US-3（Learner 微批 CPU↔GPU 预取）**：作为 Learner 训练循环，在 GPU 计算 Critic 或当前策略微批时后台预打包下一策略微批，将 Learner 独立回放压至 `≤ 1.0 s` 且保持梯度严格等价。
4. **US-4（端到端验证与结构瘦身）**：删除废弃的仅主干 CUDA Graph 路径，将 `VisibleRound` 改为 BF16 存储，在单台 Colab L4 上相对 `4ec25592` 给出可复现的吞吐、批宽、显存与 RSS 对比证据。

## 实现决策与跨模块契约

### 契约 A：`RecipeActor` ↔ `native_round.py` / `streaming.py` / `visible_round.py`

- **`RecipeActor.submit_roots(...)`**：新增线程安全、无 `asyncio` 跳转的热路径入口：
  ```python
  def submit_roots(
      self,
      items: Sequence[BatchItem],
      prepared: Sequence[PreparedRoot],
      *,
      on_roots: Callable[[list[tuple[int, Choice | str]]], None],
      on_prefixes_done: Callable[[list[tuple[int, Choice | str]]], None],
      on_error: Callable[[Exception], None] | None = None,
  ) -> None
  ```
  `RecipeActor` 内部由纯后台线程（`threading.Condition` + 有界队列）驱动打包与 2-Deep GPU 执行；保留 `async def sample_batch(...)` 与 `async def __call__(...)` 作为薄封装供离线评估与单测调用。`actor.run(work)` 在执行权重原址刷新、`visible.snapshot` 或 `seal` 前排空在途 2-Deep GPU 槽位。
- **单共享流式策略版本语义**：`GroupPool` 仅持有 1 个 `RecipeActor` 与 1 个 `NativeRollout`。每次优化器更新 `v → v+1` 时，`online.py` 在 Actor GPU 线程原址刷新权重、对选中组执行 `visible.snapshot()` 并将 Actor 轮转到 `2 + max_policy_lag` 长度的 BF16 `VisibleRound` 环的下一个空闲槽位。新开组记录 `start_version = v+1`；在途组保留其 `start_version`，软栅栏保证 `current - start_version <= max_policy_lag`；每步仍精确记录采样时的 `behavior_logps` 供 PPO 使用；严格 `lag == 0` 行为审计仅作用于 `start_version == current_version`（生命周期内无权重切换）的组。
- **`VisibleRound` 精度**：`VisibleRound.__init__(..., dtype: torch.dtype = torch.float32)`，在线 BF16 模型传入 `model.entities.compute_dtype`（`torch.bfloat16`），`append()` 按需转换，`compare()` 统一转 FP32 比较。

### 契约 B：`layers.py` ↔ `recipe_policy.py` ↔ `rloo.py`

- **移除废弃仅主干 CUDA Graph**：从 `layers.py` 与 `recipe_policy.py` 删除 `PreparedGraph`、`prepare_graph`、`_CudaGraphEntry` 及 `TransformerStack.forward_packed` 内的正键图捕获分支；保留 `_CudaGraphCache`（`begin_graph_warmup`、`seal_cuda_graphs`、`graph_replay_only`、`clear_cuda_graphs`、`cuda_graph_stats`）与 `TransformerStack.packed_static(...)` 供 `ActorGraphs` 使用。
- **Learner 纯 CPU 预打包**：`RecipePolicy.prepare_training_batch(requests, *, pcgrad_stops=()) -> PreparedTrainingBatch` 仅操作 CPU 数据与锁页打包，不访问模型权重或 GPU 张量；`RecipePolicy.training_batch_losses(..., prepared=None)` 消费预打包结果；`rloo.py` 用单后台线程预取下一微批并在异常时安全回收。

## 测试与验收

- [ ] 本地 `ruff check`、`ty check`、`pytest -q tests/kernels tests/autospire` 全通过；Metal 两进程续训、五角色评估与 `scripts/check_batch_restore.py` 全通过。
- [ ] Learner 预取路径与直接路径梯度相对差 `≤ 1e-5`；向量化 `backward_history` 与原实现数值一致。
- [ ] 单台 Colab L4 同机对照（对比 `4ec25592`，20M BF16）：
  - 独立热态 Learner 回放从 `1.253 s` 降至 **`≤ 1.0 s`**。
  - `16×4 streaming/2` 均宽从 `9.77` 恢复至 **`≥ 16`**，端到端吞吐显著高于 R4（`1,620.8` / `1,863.0 决策/s`，目标 **`≥ 2,200–2,600+ 决策/s`**），峰值显存与 RSS 低于 R4，零失败/重试/截断/丢局。
- [ ] 云端实例已停止且 `colab sessions` 返回 `No active sessions found on server.`；报告与 JSON 写入 `reports/fine-grained-pipeline-20261214.md` 与 `.json`。

## 范围之外

- 不修改 Rust 模拟器核心游戏规则或重写 `rollout.rs` 主逻辑（仅在必要时复用现有 Rust FFI）。
- 不引入 FP8 线性层或多卡分布式训练。
- 未获用户明确授权不执行 `git push`。

## 补充说明

- 实施就绪：已拆分 4 张无环工单（[perf-069](../issues/perf-069.md)、[perf-070](../issues/perf-070.md)、[perf-071](../issues/perf-071.md)、[perf-072](../issues/perf-072.md)），前 3 张写入范围完全互斥，可并行委派实施。
