---
id: integrity-004
title: 取消原生采集时唤醒等待者
status: done
depends_on: []
category: bug
triage: ready-for-agent
---

## 目标

[在线训练正确性与职责边界](../specs/training-integrity-20261219.md) 第 4 项。等待首个结果的借用挡住 close，现有 Python 停止标记不能唤醒原生等待。

## 验收条件

- [x] 停止请求能唤醒阻塞的 take，停止后不重试或补位。借用排空后再释放，正常完成、失败和取消都保留所有权安全。

## 验证入口

Rust 受控阻塞与 Python NativeRollout 关闭、异常场景。

## 验证证据

Rust 70 项中包括等待首结果时停止、归还交接帧、失败后禁止重试与补位。重建原生库后 `test_native_rollout.py` 和 `test_native_rollout_concurrency.py` 共 12 项通过。新增成功及异常返回时的阻塞借用测试，验证 stop 先唤醒、close 等借用排空，原有真实采集与生命周期检查通过。
