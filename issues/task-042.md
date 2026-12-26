---
id: task-042
title: 补强失敏测试、修补 CI 检查空档并同步文档与 ADR
status: done
category: enhancement
triage: ready-for-agent
depends_on: [task-036, task-037, task-038, task-040]
parent: code-quality-remediation
---

# 补强失敏测试、修补 CI 检查空档并同步文档与 ADR

关联规格：[code-quality-remediation.md](../specs/code-quality-remediation.md)（对应审计「测试质量与精简」「验证入口空档」「文档与现行契约不一致」）。

## 目标与上下文

审计在测试套件、CI 门禁与项目文档中发现三类系统性缺口：
1. **7 类失敏断言与测试冗余**：模型测试覆盖了 27 处非标准 `operations`；`test_native_slab.py` 对称输入下给 Critic 输出加 10 仍通过；`test_learner_fusion.py` PCGrad 两侧走同一 Torch 路径；词表审计/六角色路由/场景对照存在空批、半失败或非战斗通过漏洞；Sunder 测试删掉回能仍通过；`test_launch.py` 选项位置错误；`conftest.py` 顶层导入原生模块导致无 `.so` 时连 `test_config.py` 都无法收集；29 个旧字段重复测试与重复对局/重复 `_base_training_fields` 夹具。
2. **4 处 CI 检查空档**：`.github/workflows/ci.yml` 单次 `bash -n` 传多个脚本只检查第一个；UI 同步检查对 gitignored 目录做 `git diff` 恒通过；Rust 测试入口漏跑容量边界与 `energy_cost.rs` 补丁单测；缺原生库时纯 Python 测试收集失败。
3. **文档与 ADR 漂移**：`README.md`/`docs/training-guide.md`/`docs/colab.md` 有 10 条前置设备选项的失效命令示例，另含过期 `profiling` 依赖组、`analyze-mem`、v4 架构图、每堆 2 槽、除以 191 进度、已废除 `sceneVisibility`/相对损失、未读取环境变量 `AUTOSPIRE_CHECKPOINT_ARCHIVE_EVERY_ROUNDS`、`configs/dashboard.json` 无人输出的 2 个标签、以及 `tools/sts2-bridge/README.md` 过期说明。

## 验收条件

- [x] 7 类失敏断言全部替换为可识别反例的现行路径测试（按报告逐项验证：去掉操作数例外、Critic 加 10、PCGrad 解析期望、空批/单角色失败、删除 Sunder 回能条件、`train R --gpu L4` 合法位置拦截均会真实失败）。
- [x] 将原生辅助移出 `tests/autospire/conftest.py` 顶层，无 `.so` 环境可独立收集并运行 `test_config.py` 等纯 Python 测试；抽取共享测试工厂并合并重复默认开局与旧字段冗余用例。
- [x] 修复 `.github/workflows/ci.yml`：5 份脚本逐个 `bash -n`；`sync-ui.sh` 后使用 `cmp` 比对 HTML 与 JSON；将静态容量边界与有语义改动的补丁用例纳入 Rust 测试入口。
- [x] 同步更新 `README.md`、`docs/architecture.md`、`docs/training-guide.md`、`docs/colab.md`、`docs/profiling.md`、`docs/adr/0002-stateless-markov-recipe-policy.md`、`docs/adr/0003-rloo-combat-gae-and-privileged-critic.md`、`specs/critic-and-credit-v2.md`、`configs/dashboard.json` 及 `tools/sts2-bridge/README.md`，消除所有与现行实现冲突的命令、字段与数字。

## 验证入口

- `uv run --project . --locked ruff check && uv run --project . --locked ty check`
- `PYTHONPATH=. uv run pytest -q tests/autospire tests/kernels`
- `node --test deploy/dashboard-worker/test/*.test.mjs`
- `for f in scripts/*.sh deploy/dashboard-worker/sync-ui.sh; do bash -n "$f"; done`
- `bash deploy/dashboard-worker/sync-ui.sh && cmp src/autospire/training/dashboard_ui.html deploy/dashboard-worker/public/index.html && cmp configs/dashboard.json deploy/dashboard-worker/public/dashboard-config.json`
