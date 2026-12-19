---
id: native-clean-012
title: 同步使用说明并集成复查
status: todo
category: enhancement
triage: ready-for-agent
depends_on: [native-clean-001, native-clean-002, native-clean-003, native-clean-004, native-clean-005, native-clean-006, native-clean-007, native-clean-008, native-clean-009, native-clean-010, native-clean-011]
---

[原生训练主线清理与契约校准](../specs/native-cleanup-20261219.md)第 12 项。基线 `9d21cead`。

## 目标与边界

校准现行 README、引擎、剖析与部署说明，实际检查运行入口、参数和资源。独立复核跨工单契约及最终差异。

## 验收

- [ ] 复用定向证据，补跑 Python、Rust 集成、静态检查和本地工单核对，分别列出不可用的设备与外部环境。
