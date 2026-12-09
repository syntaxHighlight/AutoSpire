---
id: cleanup-003
title: 彻底移除 Python v5 精确公开协议栈、归档回放模块与残留目录
status: done
category: enhancement
triage: ready-for-agent
depends_on:
  - cleanup-002
---

规格见 [主线训练收束、遗留清理与跨机轻量化规格](../specs/mainline-training-slimming-20261208.md)（P4 / A4）。

## 目标与范围

在 `cleanup-002` 移除 `inspect-frame`、`record`、`replay`、`collect --checkpoint` 及 `catalog.py` 过度校验后，彻底切除 Python 侧整套非主线 v5 精确公开协议栈、原生归档回放模块、孤立测试与未跟踪空目录，使 `autospire train` 启动图完全不接触旧协议。

## 实施内容

1. **抽离极少量主线公共辅助并切换 `transport.py` 直接解码**：
   - 将 `engine/catalog.py` 借用的 ~40 行小辅助函数内联或收拢到主线模块，断开对 `observation.py` 与 `engine/card_parameters.py` 的导入。
   - 将 `AdvanceStop`、`NativeMilestones`、`wire_integer` 从 `publication.py` 迁出至主线协议/轨迹模块（如 `recipe_wire.py` / `rollouts/trajectory.py` / `json_types.py`）。
   - 在 `engine/transport.py` 直接解码 `PublicReply.control` 与 `PublicReply.recipe`（~15 行），删除 `PublicAssets()` 实例化、`public_decisions=False` 兼容开关、`decode_payload` 及死字段（`ready_ms`、`diagnostic_tail`、`sequence`、`CommandTrace.to_json`、`take_native_timings`、`EngineTransport.send`）。
   - 清理 `engine/session.py` 中的 `StartedRun`、`legacy_diagnostic`、`start_run`、`EngineLease.start_run`、`_invalidated_session` 的 `Typed*` 分支及死字段（`worker_id`、`startup_traces`、`EngineSession.send`）；清理 `recipe_wire.py` 的 `diagnostic()` 死方法。
2. **整块删除非主线生产模块**：
   - 删除 `src/autospire/actions.py`、`src/autospire/observation.py`、`src/autospire/publication.py`、`src/autospire/typed_publication.py`、`src/autospire/combat_action_ir.py`、`src/autospire/engine/card_parameters.py`。
   - 删除 `src/autospire/rollouts/native_archive.py`、`src/autospire/rollouts/recipe_replay.py`、`src/autospire/rollouts/critic_replay.py`，并清理 `recipe_collection.py` 中残留的归档恢复分支（`_archive_prefix`）。
   - 注：`src/autospire/combat_action_pb.py` 因仍被 `public_decision_pb.py` 生成代码 import，暂保留至 `cleanup-004` 同步精简 `.proto` 并重新生成时一并删除。
3. **清理孤立测试与工作区残留**：
   - 删除仅测非主线 v5 精确公开或归档回放的测试文件：`test_actions.py`、`test_card_parameters.py`、`test_combat_action_ir.py`、`test_observation.py`、`test_publication.py`、`test_typed_combat_columns.py`、`test_typed_publication.py`、`test_public_noncombat_native.py`、`test_native_public_archive.py`、`test_critic_replay.py`、`test_replay_profile.py`；将 `test_engine.py`、`test_engine_transport.py` 迁移至现行 `start_recipe_run` / `PublicReply` 线缆。
   - 删除未跟踪空目录 `src/{model,schema,structure}`、`tests/{model,schema,structure}` 及 `src/autospire/__pycache__/` 下的孤立旧 `.pyc`。

## 验收

- [x] 上述 9 个非主线源码模块（连同 `identity.py` 共 10 个）与 9 个孤立测试文件（加上 `cleanup-002` 删除的 2 个共 11 个）及 6 个空目录、70 个孤立 `.pyc` 均已删除；`pyproject.toml`/`uv.lock`/`.venv` 已移除 `rfc8785`。
- [x] `uv run --project . --locked python -c "import autospire.training.online, sys; ..."` 验证运行时 `sys.modules` 零命中已删模块与 `rfc8785`（`ONLINE_IMPORT_HYGIENE_OK`），且 `EngineTransport` 不再分配 `PublicAssets`。
- [x] `uv run --project . --locked python -m pytest -q tests/autospire` 全部通过（`549 passed, 10 skipped`）。
