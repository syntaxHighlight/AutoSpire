---
id: perf-071
title: 实现 Learner 微批 CPU-GPU 预取流水线并向量化 backward_history
status: done
category: enhancement
triage: ready-for-agent
depends_on: []
---

[细粒度流水线、高并行度与代码结构优化规格](../specs/fine-grained-pipeline-and-structure-20261214.md)

## 改造范围（独占写入边界）

- `src/autospire/training/rloo.py`
- `src/autospire/torch_model/recipe_policy.py`
- `tests/autospire/test_rloo.py`
- `tests/autospire/test_recipe_policy.py`
- `tests/autospire/test_single_pass_critic.py`

1. 在 `recipe_policy.py` 抽出纯 CPU 的 `prepare_training_batch(requests, *, pcgrad_stops=()) -> PreparedTrainingBatch`，并让 `training_batch_losses(..., prepared=None)` 消费预打包结果。
2. 在 `rloo.py` 增加单后台线程预取器：Critic 前向/反向期间预打包 Policy 微批 0，Policy 微批 `k` GPU 前向/反向期间预打包微批 `k+1`，异常时安全清理。
3. 向量化 `_CohortAdjoint.backward_history`，消除逐局 `torch.sum` 循环；同步移除 `recipe_policy.py` 中废弃的 `PreparedGraph` / `prepare_graph` 引用。

## 验收条件

- [x] 预取路径与直接路径梯度相对差 `≤ 1e-5`、loss 与指标一致；向量化 `backward_history` 数值等价。
- [x] `ruff check`、`ty check` 与受影响单测全通过。
