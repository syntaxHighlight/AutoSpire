---
id: task-007
title: 对齐 C# Sts2Bridge 契约并修复 Headless/LiveMod/GodotStubs/setup.sh
status: done
depends_on: [task-002]
category: bug
spec: specs/v1-post-review-remediation.md
---

## 目标

将 `tools/sts2-bridge/` 与 `spire_native::encode_public_frame` 规范契约对齐，并修复 Headless 崩溃/死锁、LiveMod 加载/并发问题、`GodotStubs` 命名空间与 `setup.sh`（对应 `SC-22` C# 侧）。

## 独占文件边界

- `tools/sts2-bridge/**`
- `tests/autospire/test_sts2_bridge.py`

## 验收条件

- [ ] `PublicStateExporter.cs` 使用规范动词（`PLAY_CARD`/`END_TURN`/`MOVE_TO_NODE`/`USE_POTION`/`DISCARD_POTION`）、字段名（`character`/`stacks`/`position`/`zone`）、方向正确的关系（`owner -> power` `power`、`map_child`/`map_origin`）、导出敌人意图/Orbs/Osty/药水候选、修正 `StartingMapPoint` `row == 0` 地图候选、支持 `TargetType` 与 `CanPlayTargeting`。
- [ ] `GameActionExecutor.cs` 对齐规范动作并校验实体身份、避免 `MapCoord` `(byte)` 截断、防空 `Players` 越界。
- [ ] `StaticCatalogExporter.cs` 通过 `IsPlayable` 过滤非可玩角色。
- [ ] `LiveMod` 修正 `mod_manifest.json`（`has_dll: true`）、补齐 `[ModInitializer]`、为 `StepOnceAsync` 加重入锁与异常捕获、`BridgeHttpClient` 拒绝缺失 `action_index` 的响应。
- [ ] `Headless` 修复 `InlineSynchronizationContext` 泵循环避免 `.GetAwaiter().GetResult()` 死锁，并对 `LocManager`/`LocString` 做无头兼容以避免 `Neow`/`PlayCardAction` NRE。
- [ ] `GodotStubs` 将 `MethodInfo`/`PropertyInfo` 移入 `namespace Godot.Bridge`；`setup.sh` 补齐 `--` 与缺失 DLL 快速失败。

## 验证入口

- `dotnet build tools/sts2-bridge/Sts2Bridge.sln -c Release`
- `AUTOSPIRE_DEVICE=cpu uv run --project . --locked python -m pytest -q tests/autospire/test_sts2_bridge.py tests/autospire/test_play_server.py`
