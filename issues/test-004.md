---
id: test-004
title: 清理引擎、线缆与采集测试，移除硬编码 dotnet 并补齐握手与 STS2_GAME_DIR 单测
status: done
category: enhancement
triage: ready-for-agent
depends_on: []
---

规格见 [测试套件清理、去耦合与覆盖缺口补齐规格](../specs/test-suite-slimming-20261209.md)（A4）。

## 独占可写范围

- `tests/autospire/test_engine.py`
- `tests/autospire/test_engine_transport.py`
- `tests/autospire/test_recipe_wire.py`
- `tests/autospire/test_recipe_collection.py`
- `tests/autospire/test_entity_continuity.py`（删除，合并进 `test_recipe_collection.py`）
- `tests/autospire/test_native_recipe_session.py`

（注：`tests/autospire/fixtures/rloo.json` 已在启动并行切片前移除硬编码 `"dotnet"` 字段，本工单无需改写该共享 fixture。）不得修改范围外文件与任何 `src/` 文件。

## 实施内容

1. **合并与去重**：
   - 将 `test_entity_continuity.py`（69 行，测 `recipe_collection._Ledger` 跨强制步连续性合成）合并进 `test_recipe_collection.py` 后删除 `test_entity_continuity.py`。
   - 将 `test_recipe_wire.py:378-394`（`test_critic_inputs_cannot_enter_the_public_or_archive_path`，导入私有 `_WireError` 且与 `test_engine_transport.py:184-201` 重复）合并去重到 `test_engine_transport.py`。
   - 精简 `test_recipe_collection.py:169-253`（`test_uniform_diagnostic_runs_smoke_without_native_archive_or_episode`）：去掉 `RecipeStep.__post_init__` / `RecipeTargets.__post_init__` 计数补丁和 `"native_archive" not in row` 废止断言，改为直接断言输出目录内容与 `summary` 行为结果。
2. **消除原生测试硬编码 `.local/runtime/dotnet/dotnet`**：
   - 将 `test_engine.py:35`、`test_native_recipe_session.py:25`、`test_recipe_collection.py:448,485,547` 中构造 `EngineOptions` 时的硬编码 `Path(".local/runtime/dotnet/dotnet")` 统一改为默认 `Path("dotnet")`（或省略该参数），保证在系统已装 `.NET 9` 的 Linux/Colab 环境下也能跑通。
3. **补齐真实覆盖缺口**：
   - 在 `test_engine.py` 新增 `EngineSession.install_recipe_vocabulary` 一次握手离线单测：覆盖握手返回不匹配 `vocabulary_id` 报错、非法 `critic_move_count` / 空 `critic_move_vocabulary_id` 报错，以及同词表重复调用走 `_recipe_binding` 缓存不再重发命令。
   - 在 `test_engine.py` 补充 `EngineRuntime.resolve` 在 `fork/lib/sts2.dll` 缺失时回退读取 `STS2_GAME_DIR/sts2.dll` 的跨机路径单测（及两者均缺失时报错）。

## 验收

- [x] `test_entity_continuity.py` 已删除并并入 `test_recipe_collection.py`，`tests/autospire/` 对应原生测试已统一使用默认 `Path("dotnet")`。
- [x] `install_recipe_vocabulary` 握手边界与 `STS2_GAME_DIR` 回退单测通过。
- [x] 上述全部 5 个测试文件在 Metal + `AUTOSPIRE_NATIVE_TESTS=1` 下 `pytest` 全绿（离线+原生非 Metal `131 passed`，`test_native_recipe_session.py` 含 Metal `15 passed`）。
