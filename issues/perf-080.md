---
id: perf-080
title: 修复 cli.py:233 ty 类型错误、.env 测试隔离失败与 routes.rs dead_code 警告
status: done
category: bug
triage: ready-for-agent
depends_on: []
---

对应 [第 1 轮优化规格](../specs/gae-capture-and-actor-graph-opt-20261217.md) 的 C 部分。

## 改造范围

1. `src/autospire/cli.py:233`：使用显式 `Protocol` 或类型标注替代 `publisher: object = None` + `# type: ignore[attr-defined]`，消除 `ty check` 唯一报错。
2. `.env` 测试隔离（`tests/autospire/test_cli.py`、`tests/autospire/test_evaluate.py` 及/或 `tests/conftest.py`、`src/autospire/cli.py`）：确保本地存在设置 `AUTOSPIRE_STORAGE=r2:autospire` 的 `.env` 时，CLI 与 eval 单测不受环境污染。
3. `vendor/spire-sim/spire_native/src/training/routes.rs`：清理未使用的 `routes_vec` 与 `select_rows_raw`（或移除其 dead_code 警告）。

## 验收条件

- [x] `uv run --project . --locked ty check src tests scripts` 输出 0 diagnostics。
- [x] 在仓库根存在 `.env`（含 `AUTOSPIRE_STORAGE=r2:autospire`）的情况下，`uv run --project . --locked python -m pytest -q tests/autospire tests/kernels` 0 failed。
- [x] `python3 vendor/spire-sim/tools/build_campaign.py --test` 全绿且 `routes.rs` 零 `dead_code` 警告。

## 2026-12-18 验收

采用已有 DashboardPublisher 类型，测试仅加载测试临时目录中的 .env，Rust 绑定专用函数按 python feature 编译。ruff 与 ty 均通过。保留根目录 .env 的完整本地回归 838 通过、128 跳过、61 未选中。build_campaign.py --test 共 45 项通过，routes.rs 零警告。详见[验收报告](../reports/gae-capture-actor-graph-20261217.md)。
