---
id: perf-069
title: 收敛流式组池为单共享 Actor/Rust 池、BF16 VisibleRound 与无 asyncio 采集流水线
status: done
category: enhancement
triage: ready-for-agent
depends_on: []
---

[细粒度流水线、高并行度与代码结构优化规格](../specs/fine-grained-pipeline-and-structure-20261214.md)

## 改造范围（独占写入边界）

- `src/autospire/training/streaming.py`
- `src/autospire/training/online.py`
- `src/autospire/rollouts/native_round.py`
- `src/autospire/rollouts/recipe_collection.py`
- `src/autospire/torch_model/visible_round.py`
- `tests/autospire/test_native_rollout.py`
- `tests/autospire/test_visible_round.py`
- `tests/autospire/test_online_training.py`

1. 将 `streaming` 模式收敛为 1 个共享 `RecipeActor` + 1 个共享 `NativeRollout` 池（移除 `1 + maxPolicyLag` 份重复 Actor/Rust 池与 `actor.graphs.peers`），在优化器更新边界原址刷新权重并轮转 BF16 `VisibleRound` 环。
2. 将 `native_round.py` 采集热路径改为无 `asyncio` 跳转的自由线程流水线（优先调用 `actor.submit_roots(...)`，仅在组/轮边界通知 `asyncio`）。
3. 为 `VisibleRound` 增加 `dtype` 参数（在线 BF16 模型传 `torch.bfloat16`，`compare()` 转 FP32）。

## 验收条件

- [x] 单元测试覆盖单共享 Actor 流式调度、BF16 `VisibleRound` 多窗口快照与释放、无 `asyncio` 自由线程采集热路径。
- [x] `ruff check`、`ty check` 与受影响单测全通过。
