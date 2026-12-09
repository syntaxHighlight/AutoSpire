---
id: cleanup-004
title: 收束 C# 引擎为单一 Recipe 契约、移除热路径本地化与披露并修复 Linux MapPruning
status: done
category: enhancement
triage: ready-for-agent
depends_on:
  - cleanup-003
---

规格见 [主线训练收束、遗留清理与跨机轻量化规格](../specs/mainline-training-slimming-20261208.md)（P5 / A5）。

## 目标与范围

改造 C# 子模块 `vendor/sts2-cli/`（`src/Sts2Headless/`、`setup.sh`、`Directory.Build.props`、`tests/`）及必要时同步 Python `engine/session.py` / `public_decision_pb.py`（如精简 `.proto` 后重生成并删除 `combat_action_pb.py`）。前置 `cleanup-003` 已清空 Python 侧所有旧 v5/归档/`legacy_diagnostic` 调用方。

## 实施内容

1. **移除死代码、旧探测与修复 Linux `MapPruning`**：
   - 删除 `autospire_debug_special_card_reward`（`Program.cs:774-777`、`AutoSpireRewards.cs:254-266`）、`LocLookup.Name`/`BilingualFromKey`/`IsLoaded`（`LocLookup.cs:34-40,93-111`）、`Program.cs` 中 `set_draw_order` 协议分派（保留 `RunSimulator.SetDrawOrder` 供 C# 测试调用）与 `autospire_runtime_identity` 命令。
   - 删除 `Runtime/RunSimulator.Initialization.cs:23-29` 旧磁盘补丁 IL 探测，以及 `Runtime/GameLibrary.cs` / `setup.sh` / `Directory.Build.props` 中的 `sts2.dll.original` 旧备份探测。
   - 移除 `Headless/Compatibility/MapPruning.cs:11-25` 的 `AuditedMapPruningSha256` / `AuditedMapPruningModule` 门控（保留 `try/catch` 反射兜底），修复 Linux 上静默跳过地图剪枝的 Bug 并省去每 worker 启动哈希 9.3 MB `sts2.dll`。
   - 删除 `AutoSpireCrystalAppearance.cs`（及 `AutoSpireCrystalSphere.cs` 中依赖它的离线掩码路径）、`AutoSpireProfileStart.cs`、`AutoSpireProfileActs.cs`、`AutoSpireProgressProfile.cs`（固定 `standard_unlocked` 空档开局），以及 `Runtime/NativePublicArchive.cs` 与 `autospire_seal_public_archive`。
2. **收束为单一 `--protobuf --public-decisions` 配方契约**：
   - 删除 `Runtime/Utf8JsonLineWriter.cs`、`Runtime/PublicReadout.cs`、`Persistence/RunSimulator.Persistence.cs`（`load_save`/`write_continue_save`/`quit` 存档分支）、`get_map`（`GetFullMap`/`MapBoss`）、旧动作别名（`skip_card_reward`/`skip_select`/`proceed`）、`--card-parameter-columns`/`--combat-action-ir` 开关、`ProtobufStructWriter` 中仅旧模式使用的 `controlEnvelope=false`/`WriteElement(JsonElement)`/`byte[]` 分支（保留用于 `PublicReply.control`），以及 `Program.cs` 和各投影文件中的 `!PublicDecisions` 字典分支。
   - 精简 `session.py` ready 握手断言与协议契约（同步移除不再发送的旧协议能力标志）。
   - 如同步精简 `public_decision.proto`（移除不再使用的 `PublicScene`/`combat_action.proto` 依赖），一并重新生成 C# 与 Python protobuf 代码并删除 `src/autospire/combat_action_pb.py`；若 `.proto` 中 `PublicScene` 仍为 C# 内部投影复用，则明确标注边界仅删除线缆发送与无用列计算。
3. **移除在线训练热路径上的无用展示 `Face`、本地化、披露与列 SHA**：
   - 移除在线训练永不读取的展示/本地化构造：`PlayerSummary` / `CombatState` / `Noncombat` / `Rewards` 中的 `_loc.Bilingual`、SmartFormat、BBCode 正则、`CardFace`/`EnemyFace`/`PowerFace`/`PublicPlayer` 文本、`AutoSpireIntentTips.cs`、`AutoSpireOrbInspection.cs`、`AutoSpireTopBarBoss.cs`、`AutoSpireShopRelicInspection.cs`、`RewardRowText`、商店与 `card_reward` 未被消费的 `GetUpgradedInfo` 克隆升级，以及 `ObservationMapProjection`/`AutoSpireCrystalSphere` 的 `PublicColumnIdentity` SHA-256。
   - 移除 6 个 `Disclosures` 捕获文件（`AutoSpireCardDisclosures.cs`、`AutoSpireAstrolabeDisclosure.cs`、`AutoSpirePandorasBoxDisclosure.cs`、`AutoSpireEventCompletion.cs`、`AutoSpireDummyEventCompletion.cs`、`AutoSpireWhisperingEarring.cs`）及其冷启动 25+ Harmony prefix。
   - **必须保留**：`Deck` 与 `card_select` 的 `AfterUpgrade` 数值计算（去掉未读的描述文本）、`HoverCards` 卡牌提取（供 `disclosed_cards` 配方行）、`AutoSpireCompatibility.cs`（6 个 `TestMode` 适配 patch）、`autospire_grpo_start`、`Training/` 下 4 个特权 Critic 文件，以及原生测试 fixture（`set_player`、`enter_room`、`autospire_debug_obtain_relic`、`autospire_debug_rewards`）。
4. **同步 C# 原生测试并清理子模块残余配置目录**：
   - 清理或更新受影响的上游 JSON/存档/披露测试，保留并验证覆盖现行配方与核心游戏规则的原生回归检查（`Observation.Checks` / `Operations.Checks`）；清理 `vendor/sts2-cli/` 下历史自定义配置残留的 `bin/`/`obj/`。

## 验收

- [x] `dotnet build -c Release vendor/sts2-cli/src/Sts2Headless/Sts2Headless.csproj` 零错误通过（`Sts2Headless`、`Observation.Checks`、`Operations.Checks`、`Output.Checks` 均 0 错误构建）。
- [x] `MapPruning.cs` 不含 macOS 硬编码 SHA-256 门控，静态核对确认 Linux 与 macOS 均进入地图剪枝安装路径，且 `Observation.Checks map_pruning` 实测通过（`ab_equal`，48 张地图 1506ms -> 638ms）。
- [x] 更新后的 C# 原生检查全部通过（`Observation.Checks` 16/16、`Operations.Checks` 39/39、`Output.Checks` 通过）；Python 侧 `AUTOSPIRE_NATIVE_TESTS=1 uv run --project . --locked python -m pytest -q tests/autospire/test_native_recipe_session.py tests/autospire/test_engine.py` 全部通过（`30 passed`）。
- [x] `autospire collect <tmp> SMOKE01 --budget 120` 驱动新编译的 C# 引擎跑通真实整局（`stop: terminal`，57 决策，484.2ms，0 failures）。
