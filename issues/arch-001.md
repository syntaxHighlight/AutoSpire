---
id: arch-001
title: 单步化多选展开并移除多选前缀机制
status: done
depends_on: []
category: enhancement
---

## 目标

按照 [统一架构规格](../specs/unified-architecture-route-b-20261218.md) A1，在 `vendor/spire-sim/spire_native` 内部取消人为的多选前缀打包，直接暴露原生的单步动作（`SELECT_ONE` / `FINISH_SELECTION` / `CANCEL`），并在 Python 侧彻底移除 `choice_prefixes`、`prefix_scorer`、`_prefix_executor` 与 `continuations.clone()`。

## 验收条件

1. `vendor/spire-sim/spire_native/src/training/{session,rollout,frame,trajectory,batch,settle}.rs` 移除 `training_rollout_prefix`、`spire_prefix_indices`、`Choice::root`、`selection_root`、`picks` 前缀路径编码；`automatic()` 仅做通用单候选强制步自动推进；`frame.rs` 保留 `selection` 实体与 `"selected"` 边编码，且 `continuity`/`observed` 保持合法。
2. Python 侧彻底移除 `RecipeChoice`、`RecipeChoicePrefix`、`ScoredChoicePrefix`、`choice_prefixes`、`prefix_scorer`、`choice_bounds`、`_ChoiceContext`、`_PrefixInputs`、`_prefix_executor`、`continuations.clone()`、`sample_prefixes*` 与 `_prepare_training_prefixes`。
3. 重新编译并安装 Rust `spire_native` 动态库与 PyO3 扩展，`cargo test`（`vendor/spire-sim/spire_native`）全绿，Python 可正常加载并跑通单步多选测试。

## 验证证据

2026-12-18 本地通过。

- `python3 vendor/spire-sim/tools/build_campaign.py --offline --test` 在仓库生成的 Cargo 工作区执行 `cargo test --release -p spire-campaign -p spire-native`，spire-native 41 项、spire-campaign 5 项全部通过。覆盖单候选自动推进、可取消选择、连续选取的独立观察与轨迹概率。
- `python3 vendor/spire-sim/tools/build_campaign.py --offline` 重建并安装动态库与 PyO3 扩展。Python 3.14t 已加载最终构建，38 个引用符号均可用。旧前缀 RPC、前缀索引和片段池入口已移除。
- [真实单步多选回归](../tests/autospire/test_native_rollout.py) 在 `SILENT/test2/0` 连选两张，候选从 6 张变为 5 张，确认动作仍可用。校验了新修订、`selected` 边、实体连续性、可观察变化、强制步计数和终局轨迹。CPU 重算选择步 logP 的绝对误差不超过 `1e-5`。最终训练冒烟实际采样 12 次选取和 1 次确认，见 [arch-004](arch-004.md)。
