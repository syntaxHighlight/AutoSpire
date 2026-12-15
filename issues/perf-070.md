---
id: perf-070
title: 实现真 2-Deep Actor CUDA Graph 流水线、零临时分配静态打包并移除废弃仅主干图
status: done
category: enhancement
triage: ready-for-agent
depends_on: []
---

[细粒度流水线、高并行度与代码结构优化规格](../specs/fine-grained-pipeline-and-structure-20261214.md)

## 改造范围（独占写入边界）

- `src/autospire/torch_model/actor_graph.py`
- `src/autospire/torch_model/static_history.py`
- `src/autospire/torch_model/static_actions.py`
- `src/autospire/torch_model/static_backbone.py`
- `src/autospire/torch_model/scene_encoder.py`
- `src/autospire/torch_model/layers.py`
- `src/autospire/torch_model/recipe_runtime.py`
- `tests/autospire/test_cuda_graph.py`
- `tests/autospire/test_static_actions.py`
- `tests/autospire/test_static_backbone.py`
- `tests/autospire/test_static_scene.py`
- `tests/autospire/test_recipe_actor.py`

1. 为 `ActorGraphs` 每档维护 A/B 两套静态 GPU 输入/输出槽位与两套锁页 `_Host`，并在 `RecipeActor` 中改用纯后台线程 2-Deep 调度器：先将 Batch B 的 `H2D → Replay → VisibleRound D2D → D2H` 入队到 Actor CUDA 流，再 `synchronize()` Batch A 并回传。
2. 暴露无 `asyncio` 的 `RecipeActor.submit_roots(...)` 契约，保留 `async def sample_batch(...)` / `__call__(...)` 薄封装；确保 `actor.run(work)` 先排空在途 2-Deep 槽位。
3. 预切分 `_Host.inputs` 视图，在 `actor_graph.prepare()` / `static_history.py` / `static_actions.py` / `static_backbone.py` / `scene_encoder.py:pad_scene` 中直接原地写入，消除 30+ 临时 NumPy 分配与二次 `np.concatenate`。
4. 移除 `layers.py` 中废弃的仅主干 CUDA Graph 路径（`PreparedGraph`、`prepare_graph`、`_CudaGraphEntry` 及 `forward_packed` 正键捕获）与 `actor_graph.py` 中的 `peers`。

## 验收条件

- [x] 2-Deep 流水线、原地直写静态打包与 `submit_roots` 单元测试全通过。
- [x] `ruff check`、`ty check` 与受影响单测全通过。
