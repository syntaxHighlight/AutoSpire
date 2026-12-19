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

重建原生库后 `test_native_rollout.py` 和 `test_native_rollout_concurrency.py` 共 12 项通过，覆盖等待首结果时停止、失败后禁止重试与补位、成功及异常返回时排空借用。复查新增成功交接的已计费帧，验证停止时能重新申请全额预算。离线 Rust 测试合计 71 项通过。

复查复现了取消后迟到的准备任务重新占用 Actor 槽。新增 10 个受控并发用例，覆盖准备阻塞、晚到的回调、排队反馈、异常和重复取消。修正后待结算任务及 Actor 回调都在释放槽位前完成，下一局可复用同一槽位。
