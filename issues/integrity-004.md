---
id: integrity-004
title: 取消原生采集时唤醒等待者
status: todo
depends_on: []
category: bug
triage: ready-for-agent
---

## 目标

[在线训练正确性与职责边界](../specs/training-integrity-20261219.md) 第 4 项。等待首个结果的借用挡住 close，现有 Python 停止标记不能唤醒原生等待。

## 验收条件

- [ ] 停止请求能唤醒阻塞的 take，停止后不重试或补位。借用排空后再释放，正常完成、失败和取消都保留所有权安全。

## 验证入口

Rust 受控阻塞与 Python NativeRollout 关闭、异常场景。
