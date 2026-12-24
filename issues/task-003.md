---
id: task-003
title: 修复 CUDA 跨流竞态、Phase B 权重缓存、Actor slab 泄漏、控制台崩溃与中间表示
status: todo
depends_on: []
category: bug
spec: specs/v1-post-review-remediation.md
---

## 目标

修复 PyTorch 模型、CUDA 流同步、Actor 管线、检查点迁移、交互训练控制台崩溃及 `representation/` 边界问题（对应 `SC-9`, `SC-13`, `SC-14`）。

## 独占文件边界

- `src/autospire/torch_model/**`
- `src/autospire/training/{online,rloo,evaluate,checkpoint,console}.py`
- `src/autospire/representation/{packing,recipe_steps,scene_schema}.py`
- `src/autospire/recipes.py`
- `tests/autospire/test_training_console.py`

## 验收条件

- [ ] `online.py` `install()` 在 `actor.stream` 记录 event，`commit()` 在 `learner.stream` 修改权重前 `wait_event`。
- [ ] `rloo.py` 在 `frozen_weights(critic_only=False)` 退出后调用 `refresh_training_weights()` 避免 Phase B 退化。
- [ ] `recipe_runtime.py` 释放取消未发射批次的 `packed.static`，并在 `drive_native_rollout` 异常/fallback 时不泄漏 `host.busy`、不乱序执行。
- [ ] `scene_encoder.py` `_owner_tag_table` 包裹 `torch.inference_mode(False)`；`actor_graph.py::prepare` 校验 `_frozen_cache_valid`。
- [ ] `evaluate.py` 透传 `vocab_overrides` 并校验 `criticMoveVocabularyID`；`checkpoint.py` 在招式变化但 `old_moves is None` 时抛 `CheckpointError`。
- [ ] `console.py` 移除过期 `optimizer`/`historySlots`/`historyLayers` 键，更新 `test_training_console.py` 匹配真实 `rloo_started` 载荷。
- [ ] `plan_scene_gather` 校验 `len(characters) == len(layouts)`，`selected_rows` 拒绝负下标，`SceneSchema.compile_policy` 补齐 `travel_operation`/`row_role`/`col_role`。

## 验证入口

- `AUTOSPIRE_DEVICE=cpu uv run --project . --locked python -m pytest -q tests/autospire/test_rloo.py tests/autospire/test_online_training.py tests/autospire/test_recipe_actor.py tests/autospire/test_scene_encoder.py tests/autospire/test_training_console.py tests/autospire/test_vocab_migration.py tests/autospire/test_evaluate.py tests/autospire/test_scene_schema.py`
