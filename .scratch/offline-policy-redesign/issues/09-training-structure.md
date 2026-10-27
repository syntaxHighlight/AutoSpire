# 09 — 收拢 Flow/IQL 训练职责

## What to build

用户同意在不迁移 Fabric 的前提下整理训练结构：分离算法步骤与开发评估、阶段及
恢复状态、入口协调，复用现有运行支持模块。保留单入口、公开导入、检查点格式、
数据身份、随机流、EMA、内存保护及游戏评估续跑语义。不新增通用 Trainer 框架。
本任务不融合 Flow 内核，不运行正式训练或真实游戏评估。

## Blocked by

08 — 内存阈值保护与缓存边界（已完成）

## Status

ready-for-agent

## 验收标准

- [x] 模块具有明确职责，入口保持协调角色，没有新增零散包装层。
- [x] 现有恢复、阶段、内存保护及算法边界测试通过。
- [x] Ruff、改动模块的严格类型检查及独立差异审查通过（全依赖检查限制见下）。
- [x] 必要的真实 MPS 冒烟通过，合回集成分支并清理工作树。

## Comments

2026-10-27：本任务由用户明确接受训练职责整理后启动；Flow 动作头融合仅做只读分析。

完成日期：2026-10-27。实现 c1380bb，合并 f83bba0；已合回
`codex/flow-iql-integration` 并删除临时工作树，未合 main。
入口从 814 行缩至 417 行，learning 324 行、checkpoint 172 行。
150 项 CPU 检查通过、4 项跳过；指定真实 MPS 三阶段／恢复冒烟 1 项通过（15.68 秒）。
Ruff、三改动文件 mypy（--follow-imports=silent）及双轴独立审查通过。
默认导入检查仍被未改动的 src/game/diagnostics.py:183 的 dict KT 推断 [misc] 阻断；
在基线 2ee5ba2 上直接运行 mypy --no-incremental src/game/diagnostics.py 同样复现。
未修正任务外文件，未降低项目类型配置。未运行正式训练或真实游戏。
