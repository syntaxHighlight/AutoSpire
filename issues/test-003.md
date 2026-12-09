---
id: test-003
title: 清理与合并 CLI、配置、目录及嵌入测试并补齐跨机配置与 CLI 缺口
status: done
category: enhancement
triage: ready-for-agent
depends_on: []
---

规格见 [测试套件清理、去耦合与覆盖缺口补齐规格](../specs/test-suite-slimming-20261209.md)（A3）。

## 独占可写范围

- `tests/autospire/test_cli.py`
- `tests/autospire/test_run_directories.py`（删除，合并进 `test_cli.py`）
- `tests/autospire/test_config.py`
- `tests/autospire/test_catalog.py`
- `tests/autospire/test_model_preview.py`
- `tests/autospire/test_entity_recipes.py`
- `tests/autospire/test_recipe_embedding.py`
- `tests/autospire/test_segmented_embedding.py`（删除，合并进 `test_recipe_embedding.py`）

不得修改范围外文件与任何 `src/` 文件。

## 实施内容

1. **清理废止负向断言与合并碎片文件**：
   - `test_cli.py`：删除 `test_cli_exposes_only_retained_subcommands`（L18–22）与 `L64-67` 拒绝已删 flag 的负向断言；合并 `test_run_directories.py`（12 行）进 `test_cli.py` 后删除 `test_run_directories.py`。
   - `test_config.py`：将 L50 的 `{"compression": {"width": 32}}` 改为通用未知字段 `{"unknownField": 1}`；删除 L321–322 重复的 `optimizer: "adam"` 断言与 L342/L344 重复的 `critic: None`/`layers: 0` 断言（保留类型与下界校验 `critic: True`/`layers: -1`）。
   - `test_catalog.py`：删除 L69 的 `assert not hasattr(sources, "inventory")`，并将 L77 硬编码的 `Path(".local/runtime/dotnet/dotnet")` 改为默认 `Path("dotnet")`（或省略参数）。
   - `test_model_preview.py`：删除 L65、L83 对已删字段 `"blocks_reused_from_actor"`、`"selection_prefix"` 不存在的负向断言。
   - 将 `test_segmented_embedding.py`（62 行，随后删除）与 `test_entity_recipes.py:329-534`（205 行，测 `recipe_embedding.py` 的部分）统一合并进 `test_recipe_embedding.py`，使 `test_entity_recipes.py` 专注 `recipes.py` 线协议与缓冲复用，`test_recipe_embedding.py` 专注 `recipe_embedding.py`。
2. **补齐真实覆盖缺口**：
   - `test_config.py`：在验证默认 `configs/training/rloo-all-characters.yaml` 的用例中显式断言 `"dotnet" not in raw["engine"]` 且 `EngineOptions.from_config(cfg.engine).dotnet == Path("dotnet")`。
   - `test_cli.py`：补充 `autospire dashboard` CLI 参数分发测试，以及 `collect` 读取 `AUTOSPIRE_CHARACTER`/`AUTOSPIRE_ASCENSION` 与 `failed_episodes > 0` 返回退出码 `1` 的测试。

## 验收

- [x] `test_run_directories.py` 与 `test_segmented_embedding.py` 已删除，`test_catalog.py` 不再硬编码 `.local/runtime/dotnet/dotnet`。
- [x] 所有改动文件（6 个文件）在 Metal + `AUTOSPIRE_NATIVE_TESTS=1` 下 `pytest` 全绿（`161 passed in 2.12s`）。
