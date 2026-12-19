---
id: native-clean-001
title: 校准存储路由与远程凭据边界
status: todo
category: bug
triage: ready-for-agent
depends_on: []
---

[原生训练主线清理与契约校准](../specs/native-cleanup-20261219.md)第 1 项。基线 `9d21cead`。

## 目标与边界

CLI、Colab 与面板遵守同一存储位置。显式 Drive 目录和 S3 前缀不能丢失。移除错误的 R2 示例。凭据不进入持久命令行和准备进程。

## 验收

- [ ] 以占位值覆盖本地、已有会话、新 VM 和删除目标，检查准备阶段环境与带前缀面板。不得调用真实删除、凭据或云端。
