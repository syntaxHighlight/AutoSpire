---
id: task-009
title: 替换 InteractiveSphere 为上游 crystal_sphere_digger 并暴露 PyO3 接口
status: done
depends_on: []
category: enhancement
---

# 目标

按 [specs/crystal-sphere-digger.md](../specs/crystal-sphere-digger.md) 移除 `InteractiveSphere` 交互路径及其专属补丁/词表条目，复用上游 `crystal_sphere_digger::pick`，并在 `_spire_native` 与 `autospire.engine.native` 中暴露 `crystal_sphere_pick` 公开信息求解接口。

# 修改边界

- 删除 `vendor/spire-sim/campaign/patches/sts2-content/src/events/crystal_sphere.rs.patch` 与 `vendor/spire-sim/campaign/patches/sts2-content/src/events/act2_hive.rs.patch`
- 裁剪 `vendor/spire-sim/campaign/patches/sts2-core/src/run_manager.rs.patch` 中 `complete_crystal_sphere` / `set_ordered_reward_screen` 补丁块
- `vendor/spire-sim/spire_native/src/sim/{campaign/mod.rs,phase_entities.rs,training_actions.rs}`
- `vendor/spire-sim/spire_native/src/training/{schema.rs,rows.rs,frame.rs,session/tests.rs}`
- `vendor/spire-sim/spire_native/src/py_ext.rs`（新增 `crystal_sphere_pick`）
- `src/autospire/engine/native.py`
- `tests/autospire/test_training_vocabulary.py`、`tests/autospire/test_crystal_sphere_digger.py`

# 验收条件

- [x] `CS-1`：补丁 `--fuzz=0` 应用且 `build_campaign.py --test` 全绿
- [x] `CS-2`：默认词表与 `OPERATIONS` 不含 `DIVINE_CELL`、`board_cell`、`tool`、`event_state:CRYSTAL_SPHERE`
- [x] `CS-3`：`crystal_sphere_pick` 正常求解与参数校验测试通过
