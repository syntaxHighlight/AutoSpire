---
id: test-002
title: 拆解去耦合在线训练、RLOO、检查点与控制台测试并补齐续训/同步闭环
status: done
category: enhancement
triage: ready-for-agent
depends_on: []
---

规格见 [测试套件清理、去耦合与覆盖缺口补齐规格](../specs/test-suite-slimming-20261209.md)（A2）。

## 独占可写范围

- `tests/autospire/test_preparation_ownership.py`（拆分后删除）
- `tests/autospire/test_recipe_actor.py`（新建）
- `tests/autospire/test_online_training.py`（新建）
- `tests/autospire/test_online_curriculum.py`（合并或精简去重）
- `tests/autospire/test_online_metrics.py`（合并或精简去重）
- `tests/autospire/test_checkpoint.py`
- `tests/autospire/test_checkpoint_store.py`
- `tests/autospire/test_rloo.py`
- `tests/autospire/test_optimizing.py`
- `tests/autospire/test_training_console.py`

不得修改范围外文件与任何 `src/` 文件。

## 实施内容

1. **拆分 `test_preparation_ownership.py` 并整合在线训练测试**：
   - 将 `test_preparation_ownership.py:85-222`（`RecipeActor` 取消后历史隔离、多选合批）迁入独立 `tests/autospire/test_recipe_actor.py`。
   - 删除 `test_normal_recipe_update_skips_debug_audit_probes`（L586–610）与重复的 `optimizer_kind="adam"` 断言（L530–531）。
   - 将 360 行 11 场景巨型函数 `L225-584` 拆解为独立、语义清晰的用例迁入 `tests/autospire/test_online_training.py`，去掉对内部 `id(compiled_activations.silu)` 等脆弱实现细节的绑定；收拢 `test_online_curriculum.py` 与 `test_online_metrics.py` 中重复的评估面板测试，放松 `test_online_curriculum.py:151-155` 对 `_pool._closed`/`widths`/`producers` 内部细节的绑定（如已完全整合则删除多余旧文件）。
2. **补齐高优先级端到端与边界缺口**：
   - 在 `test_online_training.py` 新增 `train_configured_online` 评估轮闭环测试：(a) 评估轮提交后延迟保存 → 执行评估并推进课程 → 落盘 `evaluated_round` 与新 `curriculum_state` → 续训同一实验时跳过已评估轮（验证不重复调用 `evaluate()` 且不二次晋升）；(b) 评估前中断保存（`evaluated_round < completed`）后续训补跑评估并通过 `overwrite=True` 原子更新检查点。
   - 在 `test_online_training.py` 或 `test_checkpoint_store.py` 新增 `train_configured_online(..., checkpoint_store=...)` 实链同步测试（验证触发 `store.sync(saved)` 并产出 `rloo_checkpoint_synced`），以及 `CheckpointStore.sync` 同轮覆写同步与 `restore_checkpoint` 目标目录已存在时拒绝覆盖的测试。
   - 在 `test_checkpoint.py` 补齐 `prune_checkpoints` 直接单测与 `save_checkpoint(..., overwrite=True)` 替换失败时的 `backup` 回滚路径单测。
3. **清理 `test_checkpoint_store.py`、`test_rloo.py`、`test_optimizing.py`、`test_training_console.py`**：
   - `test_checkpoint_store.py`：移除 L67–80 全局 monkeypatch `Path.open` 断言未回读的脆弱前半段，保留中断上传不破坏上轮完整副本的核心断言。
   - `test_rloo.py` & `test_optimizing.py`：将 `test_rloo.py:776-813`（`test_muon_routes_hidden_linears_and_recurrent_matrices_only`）移入 `test_optimizing.py`；删除 `test_optimizing.py:45-50` 的 `test_optimizer_rejects_pure_adam`；清理 `test_rloo.py` 中重复的缺 `ppoClipEpsilon` 报错用例（保留 L465 处）并将 4 处精确 `_batch_calls`/`_history_calls` 列表断言改为行为与数值不变量（保留梯度等价、事务性防污染、PPO/分域熵/HL-Gauss 核心测试）。
   - `test_training_console.py`：移除对 Rich 私有成员 `_progress`/`_games`/`_activity` 的直接读写与历史残留 `"Trackio started"`，保留非 TTY 静默、stdout 干净、小终端不崩溃、多角色并发评估进度与中断渲染契约。

## 验收

- [x] `test_preparation_ownership.py`（及已整合的 `test_online_curriculum.py`/`test_online_metrics.py`）已拆分并删除，`test_recipe_actor.py` 与 `test_online_training.py` 职责清晰。
- [x] 新增的 `evaluated_round` 续训闭环、`checkpoint_store` 实链同步/覆写/冲突拒绝、`prune_checkpoints` 与 `overwrite` 回滚单测均在 Metal 环境下通过。
- [x] 上述全部 7 个测试文件在 Metal 环境下 `pytest` 全绿（`118 passed in 1.53s`）。
