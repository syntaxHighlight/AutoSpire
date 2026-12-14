---
id: perf-045
title: CUDA 双 Stream 隔离、Pinned H2D 缓冲与只读数组零拷贝
status: done
category: enhancement
triage: ready-for-agent
depends_on: []
---

[CUDA 全链路优化规格](../specs/cuda-end-to-end-training-20261213.md)

## 背景与现状

L4 实测显示，同一份源码从 Lag 0 切到 Lag 1 后，Learner 更新速度从 667.9 骤降到 527.8 决策/s（-21.0%），固定轨迹并发回放也慢 17.2%（5.096 s → 5.970 s），且 Actor 出现单批动作头墙钟 39.55 ms 但线程 CPU 仅 3.30 ms 的等待长尾（[root-forward-20261213.md](../reports/root-forward-20261213.md)、[graph-replay-20261213.md](../reports/graph-replay-20261213.md)）。

根因定位：
1. `src/` 全库除图捕获临时 `side_stream`（`src/autospire/torch_model/layers.py:742`）外无任何 `torch.cuda.Stream`，Actor（`autospire-torch`）与 Learner（`autospire-learner`）共用默认 CUDA Stream，导致 Actor 末尾 D2H 回读（`recipe_runtime.py:333`、`recipe_policy.py:1133`）被迫等待 Learner 已入队的整个反向微批。
2. `src/kernels/torch_device.py:42-67` 在非锁页（pageable）CPU 内存上调用 `non_blocking=True`（大块传输会同步阻塞 CPU 线程），且第 57–58 行对 `packing.py` / `native_batch.py` 标记为 `write=False` 的只读数组额外执行全量 `np.array(arr, copy=True)`。

## 改造范围

- **独立 CUDA Stream**：
  - 在 CUDA 环境下为 Actor 设备线程（`RecipeActor._executor`）和 Learner 线程（`online.py` `learner`）各绑定一条独立非默认 `torch.cuda.Stream`。
  - 权重快照（`freeze_weights`）、Actor 加载权重（`load_weights` / `_refresh_frozen_cache`）及 Lag 1 图封存（`seal_cuda_graphs`）使用 `torch.cuda.Event` 建立流间同步，禁止用全局 `torch.cuda.synchronize()` 阻塞另一线程。
  - 确保 `TransformerStack.packed_cuda_graph` 在 Actor 独立流上安全捕获与重放，保持 Lag 1 首轮预热后封存语义不变。
- **Pinned H2D 缓冲与只读数组零冗余拷贝**：
  - 改造 `src/kernels/torch_device.py`（`to_device`、`pack_indices_to_device`、`pack_floats_to_device`）：在 CUDA 上使用线程局部环形 pinned host staging buffer（带 per-slot `CUDA Event` 防止覆写竞态）执行真正异步的 `non_blocking=True` H2D 拷贝。
  - 直接从只读 NumPy 数组（`write=False`）写入 pinned buffer 或使用无拷贝只读视图，消除 `np.array(arr, copy=True)` 二次 CPU 拷贝。
- **非目标**：不改变模型结构、批大小规划或训练算法语义；Metal 与 CPU 路径保持原有行为。

## 验收条件

- [x] Actor 与 Learner 在 CUDA 上分别使用独立非默认 `torch.cuda.Stream`，流间同步仅通过 `torch.cuda.Event` 完成，无默认流隐式串行。
- [x] `torch_device.py` 在 CUDA 上使用 pinned staging buffer 完成异步 H2D，对 `write=False` 的只读 NumPy 数组不再触发额外 CPU 拷贝；环形槽位具备事件保护，并发压测无数据损坏。
- [x] 新增自动化测试覆盖双流并发推理+训练、pinned buffer 复用与覆写保护、只读 NumPy 传输、CUDA Graph 在非默认流捕获与重放。
- [x] L4 固定轨迹并发回放（`scripts/bench_gpu.py learner`）中，并发更新相对独立更新的减速惩罚从 ~17% 收敛至 < 5%。
- [x] 本地 `ruff check`、`ty check`、`pytest -q tests/kernels tests/autospire` 及 L4 `pytest tests/autospire/test_cuda_graph.py` 全部通过。

## 2026-12-13 验证

L4 双流、锁页缓冲复用、只读输入与非默认流图测试通过。合批 8 固定轨迹独立 4.559 秒，并发 4.679 秒，额外耗时 2.6%。 [本地与 L4 验收证据](../reports/cuda-end-to-end-training-20261213.md)
