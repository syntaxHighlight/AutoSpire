# Crystal Sphere 公开信息 Digger 替换规格

状态：已发布（Ready for Implementation）

## 问题陈述

当前 Rust 模拟器通过 `InteractiveSphere` 补丁将 Crystal Sphere 事件展开为 11×11 交互式棋盘（121 个 `board_cell` 实体、2 个 `tool` 实体、最多 242 个 `DIVINE_CELL` 合法动作以及独立 `crystal_sphere` 阶段）。这不仅膨胀了训练词表与动作空间、需要维护多份上游补丁，而且在历史训练中带来了低价值微操与崩溃面。上游 `sts2-content` 已内置基于纯公开棋盘信息的启发式/精确求解器 `crystal_sphere_digger::pick`（`RunState::crystal_sphere_digger = true`）。

## 解决方案

移除 `InteractiveSphere` 交互路径及其专属补丁/词表条目，直接复用上游 `crystal_sphere_digger::pick` 自动完成 Crystal Sphere 占卜并进入标准奖励界面；同时在 `_spire_native` 中暴露轻量 PyO3 接口 `crystal_sphere_pick(...)`，供 `autospire play` 与 `Sts2Bridge` 实机观战直接调用同一套公开信息求解器。

## 调用场景

1. **训练与评测采样**：模拟器进入 Crystal Sphere 事件并选择占卜选项后，直接由上游 `RunState::crystal_sphere_digger = true` 调用 `crystal_sphere_digger::pick` 自动完成占卜并转入标准奖励界面，不产生 `crystal_sphere` 决策阶段或 `DIVINE_CELL` 动作。
2. **实机推理与 Bridge 观战**：外部调用方通过 `autospire.engine.native.crystal_sphere_pick(hidden_cells, shown_cells, remaining, total)` 传入公开 11×11 棋盘状态，获取下一步推荐点击坐标 `(x, y)` 或 `None`。

## 实现决策

- 删除 `vendor/spire-sim/campaign/patches/sts2-content/src/events/crystal_sphere.rs.patch` 与 `vendor/spire-sim/campaign/patches/sts2-content/src/events/act2_hive.rs.patch`。
- 从 `vendor/spire-sim/campaign/patches/sts2-core/src/run_manager.rs.patch` 移除 `complete_crystal_sphere` / `set_ordered_reward_screen` 补丁块（恢复 `debug_open_reward_screen` 原体，保持 `--fuzz=0`）。
- 在 `vendor/spire-sim/spire_native/src/sim/campaign/mod.rs` 移除 `InteractiveSphere`、`Candidate::Divine`、`"crystal_sphere"` 阶段与 `room_facts` 中的 `sphere` 块；确认 `set_agent_decisions()` 已启用 `crystal_sphere_digger = true` 且 `crystal_sphere_screen = false`。
- 从 `phase_entities.rs`、`training_actions.rs`、`schema.rs`、`rows.rs`、`frame.rs` 移除 `DIVINE_CELL`、`Operation::DivineCell`、`board_cell`、`tool` 与 `event_state:CRYSTAL_SPHERE`。
- 在 `py_ext.rs` 新增 `crystal_sphere_pick(hidden_cells, shown_cells, remaining, total) -> Option<(i32, i32)>`，校验坐标范围 `0..11`、`remaining <= total` 与物品类型字符串（兼容短名 `Relic/Potion/Card/Curse/Gold` 及 `CrystalSphere*` 全名），并在 `src/autospire/engine/native.py` 导出同名封装。
- 不保留旧检查点或旧词表兼容分支（按 `AGENTS.md` 现行主线契约）。

## 测试与验收

验证入口：`python3 vendor/spire-sim/tools/build_campaign.py --test`、`env -u PYTHON_GIL .venv/bin/python vendor/spire-sim/tools/build_campaign.py --python "$PWD/.venv/bin/python"`、`AUTOSPIRE_DEVICE=cpu uv run --project . --locked python -m pytest -q tests/autospire/test_training_vocabulary.py tests/autospire/test_crystal_sphere_digger.py`。

- [ ] **CS-1**：上游补丁以 `--fuzz=0` 干净应用，`build_campaign.py --test` 全绿（含 `rows_emitted_fields_exist_in_default_vocabulary` 与 `crystal_sphere_digger == true` 断言）。
- [ ] **CS-2**：默认训练词表与 `OPERATIONS` 不再包含 `DIVINE_CELL`、`board_cell`、`tool` 或 `event_state:CRYSTAL_SPHERE`。
- [ ] **CS-3**：`crystal_sphere_pick` 对合法 11×11 公开棋盘返回有效坐标 `(x, y)`，对越界坐标、非法 `remaining > total` 或未知物品类型抛出 `ValueError`。

## 范围之外

- 不在本规格中修改 `tools/sts2-bridge/` C# 侧的 Crystal Sphere UI 导出逻辑（归入后续 Bridge Phase 1）。

## 补充说明

实施就绪；对应工单：`issues/task-009.md`。
