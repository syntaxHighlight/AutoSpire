# 17：将独立复播改为可选验收

**What to build:** 默认使用搜索期间已经成功执行的单一路径发布 IR；在完整操作位置保存动作数、战斗数及执行摘要，避免失败尾部污染。独立复播作为 --verify 或发布后的 validate/replay/audit；包和报告区分构建成功与独立验收通过。完整构建成功可参与初始化频次统计。

**Blocked by:** [16：按历史成功频次排序初始化候选](16-initialization-success-ranking.md)，已完成。

**Status:** ready-for-agent

## 验收标准

- [x] 默认构建不调用第二次执行；完整操作前缀和失败分支计数准确。
- [x] --verify 可选；validate 能验收并保存尚未独立验收的包。
- [x] 新包采用 autospire-executed-ir-v3；IR v5 不变，读取历史 v2 包。
- [x] 完整构建成功参与频次排序，未验收不冒充 passed。
- [x] 非集成契约与原生 9 条构建回归，最多 4 workers。
- [x] 更新规范和全量命令。

## Comments

- 2026-10-15：用户确认搜索已经原生执行，移除发布时强制重复执行。该决定替代懒绑定 IR 规范原有的强制独立复播发布门槛；独立复播保留作回归与诊断。

- 2026-10-15：实现完成。269 条非集成测试、mypy 26 个文件、Ruff、diff whitespace 通过。原生 9 条默认构建为 9 胜利、190 场战斗、verification not_run 9；构建墙钟 54.45 秒（不含准备）。发布后单独 audit 隔离复播 9/9 通过，计数一致，25.72 秒。产物位于 `.local/data/replay/initialization-equal-rng-9-executed`。全量命令预检查确认 399 条来源，保留用户自行启动。
- 额外原生契约回归：嵌套操作截断、来源恢复及可选验收失败，共 4 项通过（单 worker）。
