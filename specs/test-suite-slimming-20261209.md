# 测试套件清理、去耦合与覆盖缺口补齐规格

已发布并验收 · 2026-12-09  
关联工单：[test-001](../issues/test-001.md) · [test-002](../issues/test-002.md) · [test-003](../issues/test-003.md) · [test-004](../issues/test-004.md) · [test-005](../issues/test-005.md) · [test-006](../issues/test-006.md)

## 问题陈述

在 [mainline-training-slimming-20261208.md](mainline-training-slimming-20261208.md) 完成主线源码收束后，Python 测试套件（37 个文件、11,345 行）与 C# 原生测试套件（45 个文件、5,068 行）仍存在四类维护与覆盖问题：

1. **已废止功能的遗留负向断言与死测试**：Python 侧保留 13 处专测已删子命令/旧配置/旧分支的负向断言和 5 条配合已删内部 API 的重复白盒用例；C# 侧保留仅测已废止 `compendium`/`native_profile` 的 `NativeRewardSeenChecks.cs`（174 行）、测已废止 JSON 脚本的 `play_full_run` 测试、`GodotStubs.ConnectAbi` 旧 IL 偏移探针，以及 4 处已无消费方的离线夹具 JSON 导出分支。
2. **过度白盒耦合与结构碎片化**：`test_recipe_policy.py` 膨胀至 2,213 行并在文件顶部手写 9 个旧 API 替代 helper（其中 `_predict_next_rows` 串调 7 个私有方法与 `training_batch_losses` 做循环自证）；`test_preparation_ownership.py` 将 11 个场景混杂进单一 360 行函数；多个 12–69 行碎片文件与错位用例割裂分布；C# 原生测试仍绑定多处配方层不消费的旧内部协议版本标签（`native_inventory_tooltip_v1`、`autospire-selection-order-v3` 等）。
3. **跨机原生测试硬编码路径**：6 处原生测试与 `tests/autospire/fixtures/rloo.json` 仍硬编码 `.local/runtime/dotnet/dotnet`，在系统已装 `.NET 9` 的 Colab / Linux / 朋友电脑上运行 `AUTOSPIRE_NATIVE_TESTS=1` 会直接失败。
4. **现行主线的真实覆盖缺口**：`batch_planning.plan_batches` 因 `test_batch_planning_z3.py` 顶部 `importorskip("z3")` 在默认 `pytest` 中零直接覆盖；`train_configured_online` 的评估轮 `evaluated_round` 续训闭环与 `checkpoint_store` 实链同步无端到端测试；`EngineSession.install_recipe_vocabulary` 一次握手无离线单测；C# 侧缺 `RecipeWireReply`/`RecipeRowReuse`/`RecipeRowPacking`、`CriticInputProjection.Pack` 与 `AutoSpireRunReuse` 正常温复用回归，且 `NativeArchitectChecks` 仅测 `TotalWins == 1` 未覆盖线上真实空档 `TotalWins == 0`。

## 解决方案

按“只留现行主线契约、行为断言替代实现耦合、不降反升关键风险覆盖”的原则，并行推进 5 个文件完全不重叠的切片，最后做全量集成验证与独立审查：

1. **模型与批规划测试瘦身与 `plan_batches` 必跑化（`test-001`）**：清理 `test_recipe_policy.py` 与 `test_recipe_critic.py` 的废止断言、重复白盒用例及手写 `_predict_next_rows` 循环自证；拆出 `test_recipe_steps.py` 并归位显存规划/Critic 集成用例；将 `test_batch_planning_z3.py` 中不依赖 Z3 的 6 个边界切点用例与小规模暴力枚举 oracle 迁入常规必跑 `test_recipe_batching.py`。
2. **在线训练、检查点、RLOO 与终端测试去耦合与闭环补测（`test-002`）**：将 360 行巨型 `test_preparation_ownership.py` 拆为 `test_recipe_actor.py` 与 `test_online_training.py`（收拢 `test_online_curriculum.py`/`test_online_metrics.py` 重复面板测试），补齐 `train_configured_online` 的 `evaluated_round` 续训不重复评估/不二次晋升、中断补跑、`checkpoint_store` 实链同步与覆写同步，以及 `checkpoint.py` `prune_checkpoints` / `overwrite=True` 回滚边界测试；瘦身 `test_rloo.py`、`test_optimizing.py`、`test_checkpoint_store.py`、`test_training_console.py`。
3. **CLI、配置、词表与嵌入测试清理及合并（`test-003`）**：清理废止负向断言，合并 `test_run_directories.py` → `test_cli.py`、合并 `test_segmented_embedding.py` + `test_entity_recipes.py:329-534` → `test_recipe_embedding.py`；补齐默认 `rloo-all-characters.yaml` 省略 `engine.dotnet`、`cli.py` `dashboard`/失败退出码及 `test_catalog.py` 跨机 `dotnet` 路径。
4. **引擎会话、线缆与采集测试清理及握手补测（`test-004`）**：合并 `test_entity_continuity.py` → `test_recipe_collection.py`，去重 `test_recipe_wire.py:378-394` → `test_engine_transport.py`，去 `test_recipe_collection.py` 内部 `__post_init__` 补丁；统一原生测试与 `fixtures/rloo.json` 为默认 `Path("dotnet")`；补齐 `install_recipe_vocabulary` 一次握手离线单测与 `STS2_GAME_DIR` 回退测试。
5. **C# 原生测试清理、归位与核心缺口补齐（`test-005`）**：删除 `NativeRewardSeenChecks.cs`、`play_full_run` 测试、`GodotStubs.ConnectAbi/`（迁移 4 项反射 ABI 断言至 `GodotStubs.Smoke`）及 4 处离线夹具导出分支；移除旧协议版本字符串断言；合并事件与选牌顺序检查、收拢 `Operations.Checks/Program.cs` 分发、显式化 `AUTOSPIRE_ROLLING_BOULDER_EDGES`、无参默认全跑纯内存检查；补齐 `RecipeWireReplyChecks.cs`、`CriticInputProjectionChecks.cs`、`NativeRunReuseChecks.cs` 及 `NativeArchitectChecks` `TotalWins == 0` 路径。
6. **全量集成验证、文档核对与独立审查（`test-006`）**：运行全量 Metal 内核测试、`AUTOSPIRE_NATIVE_TESTS=1` 全量 Python 测试、全部 C# 构建与原生检查，同步 `docs/engine.md` 中若变动的原生检查名称，并由独立 `reviewer` 审查全部改动后关闭工单与规格。

## 调用场景

1. **US-1（低脆弱度日常重构）**：修改模型内部方法、RLOO 批规划或终端排版时，仅当公开行为或数值契约回归时测试才失败，不再因私有方法名或精确调用序误报。
2. **US-2（默认测试即覆盖核心风险）**：运行默认 `pytest` 即覆盖 `batch_planning.plan_batches`、`train_configured_online` 的 `evaluated_round` 续训与 `checkpoint_store` 实链同步、`install_recipe_vocabulary` 握手；运行 C# 纯内存检查默认全量执行，无需死记单个子命令名。
3. **US-3（跨机原生测试开箱即跑）**：在无 `.local/runtime/dotnet/dotnet` 但系统已装 `.NET 9` 的机器上设置 `AUTOSPIRE_NATIVE_TESTS=1` 运行 `pytest` 不再因硬编码路径失败。
4. **US-4（保留全部核心数值与原生防线）**：`tests/kernels/`、RL v2 数学契约、v8 场景/历史/PCGrad 数值校验、C# `PublicDecisionSnapshotChecks`、`NativeRollingBoulderFidelityChecks`、`NativeMapPruningChecks`、`NativeCriticInputChecks`、队列/异步续行/选牌顺序原生检查的保护范围不减反增。

## 实现决策

- **绝对保留的防线**：不删减 `tests/kernels/` 任何测试（包括 `test_mlx_scene_attention.py:93` 的 CUDA GPU 条件跳过用例）；不删 `PublicDecisionSnapshotChecks.cs`（保护 `SameFacts` 防自动推进死循环）、`NativeRollingBoulderFidelityChecks.cs`（保护 `collection_issues` 资格否决）与 `test_setup_tools.py` 的 `extract_localization` 校验。
- **不改业务生产代码（除非发现真缺陷）**：本规格仅调整 `tests/`、`vendor/sts2-cli/tests/` 与同步 `docs/engine.md`（如有新增/合并的 C# 检查名）；不借测试清理修改 `src/` 或 `vendor/sts2-cli/src/` 业务行为。
- **并行切片与零冲突边界**：`test-001`～`test-005` 拥有严格互不相交的可写文件集，仅共享只读 `tests/autospire/fixtures/rloo.json`（在启动并行实施前先由主代理移除第 16 行硬编码 `"dotnet"`，避免竞态）。

## 测试与验收

- [x] **A1（模型与批规划测试瘦身 + `plan_batches` 必跑化，`test-001`）**：`test_recipe_policy.py` 删去 4 条重复白盒测试与 `_predict_next_rows` 循环自证，拆分出 `test_recipe_steps.py` 并归位批规划/Critic 用例；`plan_batches` 6 个边界用例 + 暴力枚举 oracle 在默认 `pytest` 中无 Z3 也可运行并通过；`test_recipe_critic.py` 清理旧断言。
- [x] **A2（在线训练/检查点/RLOO/控制台测试去耦合与闭环补测，`test-002`）**：`test_preparation_ownership.py` 拆分为 `test_recipe_actor.py` 与 `test_online_training.py`；新增 `train_configured_online` 的评估轮 `evaluated_round` 续训（含不重复晋升与中断补跑）、`checkpoint_store` 实链同步/覆写同步及 `checkpoint.py` `prune_checkpoints`/`overwrite=True` 回滚单测并通过；`test_rloo.py`、`test_optimizing.py`、`test_checkpoint_store.py`、`test_training_console.py` 清理完成。
- [x] **A3（CLI/配置/嵌入碎片合并与补测，`test-003`）**：删除 `test_run_directories.py`、`test_segmented_embedding.py` 与废止负向断言，合并至 `test_cli.py` 与 `test_recipe_embedding.py`；补齐默认配置省略 `engine.dotnet`、`cli.py` `dashboard`/错误退出码及 `test_catalog.py` 跨机路径。
- [x] **A4（引擎/线缆/采集去重与握手补测，`test-004`）**：删除 `test_entity_continuity.py` 并并入 `test_recipe_collection.py`；去重 `test_recipe_wire.py:378-394`；所有原生测试与 `fixtures/rloo.json` 使用默认 `Path("dotnet")`；补齐 `install_recipe_vocabulary` 握手离线单测与 `STS2_GAME_DIR` 回退单测。
- [x] **A5（C# 测试清理、合并与核心补测，`test-005`）**：删除 `NativeRewardSeenChecks.cs`、`play_full_run` 用例、`GodotStubs.ConnectAbi/`（反射 ABI 断言迁入 `GodotStubs.Smoke`）及 4 处离线夹具导出；移除旧协议版本字符串断言；合并事件与选牌顺序检查、扁平化分发、无参默认全跑纯内存检查；新增 `RecipeWireReplyChecks.cs`、`CriticInputProjectionChecks.cs`、`NativeRunReuseChecks.cs` 及 `NativeArchitectChecks` `TotalWins == 0` 路径；所有 C# 工程 0 错误构建且全部检查通过。
- [x] **A6（全量集成验收与独立审查，`test-006`）**：`uv run --project . --locked python -m pytest -q tests/kernels`、`AUTOSPIRE_NATIVE_TESTS=1 uv run --project . --locked python -m pytest -q tests/autospire`、C# 全部检查全绿；`docs/engine.md` 检查入口与实际一致；独立 `reviewer` 审查通过且无未解阻断项。

## 范围之外

- 不改动 `src/` 或 `vendor/sts2-cli/src/` 生产实现（除非测试补齐暴露真实生产 Bug）。
- 不改动 `tests/kernels/` 已有数值测试逻辑。
- 不执行 `git commit` 或推送。

## 补充说明

- **实施就绪状态**：已就绪，5 张并行切片工单（`test-001`～`test-005`）无前置依赖且文件零重叠，可直接同时派发 `implementer` 子代理执行。
