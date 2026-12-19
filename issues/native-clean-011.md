---
id: native-clean-011
title: 修复跨会话评估与测量口径
status: todo
category: bug
triage: ready-for-agent
depends_on: []
---

[原生训练主线清理与契约校准](../specs/native-cleanup-20261219.md)第 11 项。基线 `9d21cead`。

## 目标与边界

面板恢复已完成的目标时准确合并且无重复。基准比较验证实际测量窗口和组大小，监控绑定训练设备。

## 验收

- [ ] 内存事件回放验证部分恢复、重复和重启，比较不同预热窗口，模拟多设备和不可测场景。
