---
id: task-008
title: 重编原生扩展、全量集成验证、收口提交与空白上下文全仓复审
status: done
depends_on: [task-001, task-002, task-003, task-004, task-005, task-006, task-007]
category: enhancement
spec: specs/v1-post-review-remediation.md
---

## 目标

重编 `_spire_native.so`，运行全量集成验证与 6 角色实跑探针，关闭所有工单并更新规格，按意图本地提交，最后发起空白上下文子代理全仓 `/code-review`。

## 验收条件

- [x] `env -u PYTHON_GIL .venv/bin/python vendor/spire-sim/tools/build_campaign.py --python "$PWD/.venv/bin/python"` 成功。
- [x] `python3 vendor/spire-sim/tools/build_campaign.py --test` 全绿且 0 warning（80 passed）。
- [x] `uv run --project . --locked ruff check` 与 `ty check` 均 0 错误。
- [x] `AUTOSPIRE_DEVICE=cpu uv run --project . --locked python -m pytest -q tests/autospire tests/kernels` 0 failed（918 passed, 117 skipped, 1 deselected）。
- [x] `node --test deploy/dashboard-worker/test/*.test.mjs`（17 passed）、`bash -n`、`sync-ui.sh && git diff --exit-code`、`dotnet build tools/sts2-bridge/Sts2Bridge.sln -c Release`（0 warnings, 0 errors）全绿。
- [x] 6 角色 `NativeRollout` 探针与 `encode_public_frame` 往返校验通过（`table_size=4566`, `moves=330`, `op0=11` `MOVE_TO_NODE`）。
- [x] 全部工单标记 `done`，规格验收勾选更新并完成本地分组提交。
- [x] 3 路空白上下文 `reviewer` 子代理完成全仓复审，并将复审发现的 1 处 P1（`RolloutState::close` 并发清空 `slots`）与 1 处 P2（`play.py`/`online.py` 透传 `new_move_id`）全部修复验证。
