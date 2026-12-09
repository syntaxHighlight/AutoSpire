---
id: test-006
title: 执行测试套件全量集成验收、文档核对与独立审查
status: done
category: enhancement
triage: ready-for-agent
depends_on:
  - test-001
  - test-002
  - test-003
  - test-004
  - test-005
---

规格见 [测试套件清理、去耦合与覆盖缺口补齐规格](../specs/test-suite-slimming-20261209.md)（A6）。

## 目标与范围

待 5 个并行切片全部完成后，统一运行宿主机 Metal + 原生引擎全量测试、核对 `docs/engine.md` 原生检查入口文档、派发独立 `reviewer` 审查全量测试变更，并根据实测证据关闭全部工单与规格。

## 验收

- [x] `uv run --project . --locked python -m pytest -q tests/kernels` 全通过（`112 passed, 1 skipped`）。
- [x] `AUTOSPIRE_NATIVE_TESTS=1 uv run --project . --locked python -m pytest -q tests/autospire` 全通过（`568 passed, 1 skipped`，仅可选 Z3 随机对拍跳过，`plan_batches` 6 边界 + 160 组暴力枚举 oracle 在默认套件必跑且通过）。
- [x] C# `GodotStubs.Smoke`、`Output.Checks`、`Observation.Checks`（6 组纯内存 + 11/11 原生）、`Operations.Checks`（3 组原语 + 47/47 原生，含补回的 6 个 `selection_order_*` 场景与 1 参数拒绝校验）全部构建并通过，`test_setup_tools.py` 通过（`2 passed`）。
- [x] `docs/engine.md` 中列举的原生检查命令与实际产物及子命令一致（已修正 `Output.Checks` 产物名 `Sts2Headless.dll`、补充 `GodotStubs.Smoke` 与 `run_reuse`、修正纯内存表述），0 断链。
- [x] 独立 `reviewer` 完成变更审查，审查发现的 4 项问题（误删 6 个原 `selection_order_*` 场景、1 参数静默退出 0、`test_recipe_policy.py` `RecipeRowGroup` 注解导入、`docs/engine.md` 措辞）均已当场修复并复跑验收通过。
