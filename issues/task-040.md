---
id: task-040
title: 清理无消费者旧路径、统一数据生产者语义与解耦模块环
status: todo
category: enhancement
triage: ready-for-agent
depends_on: [task-032, task-035, task-039]
parent: code-quality-remediation
---

# 清理无消费者旧路径、统一数据生产者语义与解耦模块环

关联规格：[code-quality-remediation.md](../specs/code-quality-remediation.md)（对应审计「第一批」「第三批」简化与 5 组函数内导入环）。

## 目标与上下文

清理仓内确认无真实消费者的历史分支与重复解释逻辑，收窄后续维护面（遵循 `AGENTS.md` 开发期主线策略，删除前确保现行路径已有充分保护）：

1. **第一批无消费者路径**：
   - `engine/packing.py` 历史专用打包（`HistoryStep` / `history_indices` / `compact` 分支，依赖扩展中已不存在的符号）；
   - `training/batching.py` 旧 DP 批规划 `plan_batches`、仅服务它的穷举/Z3 测试及 `pyproject.toml` 对应可选依赖组（先给在用贪心扫描器补全连续无遗漏、预算、单项超限与先后次序验收，保留共用 `BatchCandidate`）；
   - 无人读取的 `largest_scene`、校准器未读设备用量参数、无数据来源的 `command_timing` 统计；
   - `NativeFrame` 已丢弃的 `dtype`/`previous` 参数与无用修订字段（保留 `continuity(previous, revision)`）；
   - `recipe_runtime.py` 空方法 `finish`/`release_slot` 与 `play.py` 无等待者的 `Condition`（改为普通锁）。
2. **第三批生产者语义统一**：
   - `cli/tools.py` 用 `dataclasses.replace` 覆盖 `EngineConfig`，移除 `engine/__init__.py` 字典双入口；
   - 合格局与辅助后继样本分开建模，移除 `rloo_math.py` 推算缺失字段逻辑及未读字段 `policy_scale` / `CriticEpisodeData.final_floor_fractions`；
   - 合并评估/观战的模型+词表+角色覆盖加载，合并本地/远端预览的模型配置与词表解析（保留各自 I/O）；
   - Rust `training.rs` / `phase_inputs.rs` 单次决策只计算一次候选并透传切片；核实并清理 `training_actions.rs` 确认重复的派生引用回退。
3. **拆解必要函数内导入环**：重点解除 `engine ↔ representation`、`rollouts.native_round ↔ recipe_collection`、`config ↔ training.rloo_math`、`bench ↔ cli.bench`（`kernels` 保持延迟装载避免 CPU 环境强制加载 Triton）。

## 验收条件

- [ ] 在用贪心批规划器具备完整行为验收测试（无遗漏、预算、单项超限、次序、冷却/退避），随后移除旧 DP `plan_batches`、`test_batch_planning_z3.py` 及对应 `pyproject.toml` 依赖组与锁文件条目。
- [ ] 上述无消费者分支与重复解释路径均已移除，相关公开行为与保留边界（通用 CSR、跨帧配对、显存冷却、采样隔离）保持不变。
- [ ] 静态 AST 导入分析确认除刻意保留延迟装载的 Triton 边界外，其余 4 组函数内导入环均已解除。
- [ ] `ruff check`、`ty check`、Python CPU 全量单测与 `cargo test --release --frozen -p spire-native` 全绿。

## 验证入口

- `uv run --project . --locked ruff check && uv run --project . --locked ty check`
- `PYTHONPATH=. uv run pytest -q tests/autospire tests/kernels`
- `cargo test --release --frozen -p spire-native`
