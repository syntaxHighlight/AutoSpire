---
id: test-005
title: 清理合并 C# 原生测试并补齐 RecipeWireReply、CriticPack 与温复用覆盖缺口
status: done
category: enhancement
triage: ready-for-agent
depends_on: []
---

规格见 [测试套件清理、去耦合与覆盖缺口补齐规格](../specs/test-suite-slimming-20261209.md)（A5）。

## 独占可写范围

- `vendor/sts2-cli/tests/` 全部文件（子模块测试目录）。不得修改主仓 `src/`、`tests/` 或 `vendor/sts2-cli/src/`（除非测试暴露真实生产缺陷）。不要执行 `git commit`。

## 实施内容

1. **删除已废止测试与死夹具导出**：
   - 删除 `vendor/sts2-cli/tests/Operations.Checks/NativeRewardSeenChecks.cs`（174 行）并移除 `Operations.Checks/Program.cs:14` 的 `reward_seen` 分发。
   - 删除 `vendor/sts2-cli/tests/test_setup_tools.py:45-57` 的 `test_batch_exit_requires_game_over`（保留 L20–42 的 `test_extract_localization_validates_checksum`）。
   - 将 `GodotStubs.ConnectAbi/Program.cs:11-50` 的 4 项反射 ABI 断言（`GodotObject.Connect`、`Control.Connect`、`GodotObject.CallDeferred`、`Node.CallDeferred`）迁入 `GodotStubs.Smoke/Program.cs`，随后删除整个 `vendor/sts2-cli/tests/GodotStubs.ConnectAbi/` 目录。
   - 删除 4 处已废止的离线夹具 JSON 导出分支：`NativeRollingBoulderFidelityChecks.cs:93-103`（`AUTOSPIRE_ROLLING_BOULDER_CAPTURE`）、`NativeExecutionProgressChecks.cs:43-111`（`AUTOSPIRE_EXECUTION_PROGRESS_CAPTURE` 与 `captures`）、`NativeMorphicGroveTransformChecks.cs:87-91`（`AUTOSPIRE_MORPHIC_ORDER_FIXTURE`）、`NativePowerValueChecks.cs:34-50`（`AUTOSPIRE_POWER_VALUES_INDEX`）。
2. **清理旧内部协议标签与整理结构**：
   - 移除配方层不消费的旧内部协议版本字符串断言：`NativeInventoryValueChecks.cs:88`（`native_inventory_tooltip_v1`）、`NativePowerValueChecks.cs:115`（`native_power_tooltip_v2`）、`NativeCookRemovalOrderChecks.cs:68` / `NativeMorphicGroveTransformChecks.cs:63,68` / `NativeRewardGridOrderChecks.cs:31`（`autospire-selection-order-v3`、`TransformSource`）、`NativeEnchantSelectionChecks.cs:74-76`、`NativeTransformPreviewChecks.cs:49`（`header.Source`、`projection.Source`）；保留全部核心数值、预览内容与零副作用断言。
   - 清理 `NativeMapPruningChecks.cs:81-91` 误导性的 `pool ?? "default"` 命名（改为显式说明覆盖两幕首幕种子）。
   - 将 `Observation.Checks/NativeEventOperationChecks.cs` 合并进 `Operations.Checks/NativeEventChecks.cs`（保留事件操作检查入口）；将 `NativeRewardGridOrderChecks.cs`、`NativePaelsToothOrderChecks.cs`、`NativeCookRemovalOrderChecks.cs` 合并为 `Operations.Checks/NativeSelectionOrderChecks.cs`（保留原有子命令名）；将 `NativeOperationChecks.cs:29-43` 的二级分发收拢进 `Operations.Checks/Program.cs` 顶层 `switch`；将 `NativeRollingBoulderFidelityChecks.cs:40-44` 的 `AUTOSPIRE_ROLLING_BOULDER_EDGES` 改为显式执行或子命令不再隐藏。
   - 让 `Observation.Checks` 与 `Operations.Checks` 在无参默认运行时自动执行全部无游戏 DLL 依赖的纯内存检查（如 `PublicDecisionSnapshotChecks`、`RecipeActionRoutesChecks`、`RecipeNativeRowsChecks`、`RecipeWireReplyChecks`、`CriticInputProjectionChecks`、`ObservationMapProjection` 缓存检查，以及 `Operations.Checks` 的同步上下文/信号原语单测）。
3. **补齐 4 项高价值覆盖缺口**：
   - 新增无游戏 DLL 依赖的纯内存 `Observation.Checks/RecipeWireReplyChecks.cs`：覆盖 `RecipeRowPacking`（u16 窄化、稀疏系数阈值切换、全 1 系数省略）、`RecipeRowReuse`（`ReusedRows` 分段复用、`PackRemaining` 偏移重算与收益回退）以及 `RecipeWireReply.Project`（`Decision`/`Advance`/`ActionAdvance` 投影与 `RunStart != null` 重置基线防跨局误复用）。
   - 新增无游戏 DLL 依赖的纯内存 `Observation.Checks/CriticInputProjectionChecks.cs`：覆盖 `CriticInputProjection.Pack`（二进制打包、未知定义处理、`IsSubstantive` 边界，以及 `CollectionIssues` 非空 / `RecoveredFrom` 存在时抑制 Critic 发布的门控）。
   - 新增 `Operations.Checks/NativeRunReuseChecks.cs`（接入 `Program.cs` 的 `run_reuse` 分发）：经 `Program.RunProtocol` 跑 2 局 `reuse_process:true` 温复用、核对清理后状态正常，并覆盖 `autospire_grpo_start` preflight 与非法 `rng_mode` 拒绝。
   - 更新 `Operations.Checks/NativeArchitectChecks.cs`：覆盖线上真实空档 `TotalWins == 0` 路径进入 `TheArchitect` 并原生胜利终局（可保留或并行覆盖 `TotalWins == 1`）。

## 验收

- [x] `Sts2Headless`、`GodotStubs.Smoke`、`Output.Checks`、`Observation.Checks`、`Operations.Checks` Release 构建 0 错误；`GodotStubs.ConnectAbi/`、`NativeRewardSeenChecks.cs` 已删除。
- [x] `GodotStubs.Smoke`、`Output.Checks`、`Observation.Checks`（6 组无参纯内存全跑 + 11/11 原生场景）与 `Operations.Checks`（3 组原语全跑 + 47/47 原生场景含新 `run_reuse`、`architect_dialogue` `fresh_wins=0`/`returning_wins=1` 及补回验证的 6 个 `selection_order_*` 原生场景，且 1 参数误传明确报 `ArgumentException`）全部通过。
- [x] `.venv/bin/python -m pytest -q vendor/sts2-cli/tests/test_setup_tools.py` 通过（`2 passed`）。
