---
id: perf-057
title: 消除 NativeFrame weakref 递归异常、全局注册锁与 CPython 3.14t STW GC 停顿
status: done
category: bug
triage: ready-for-agent
depends_on: []
---

[CUDA 全链路优化规格](../specs/cuda-end-to-end-training-20261213.md#第三轮工程收敛规格消除-gc锁争用与-actor-流水线队头阻塞)

## 背景与现状

第二轮 L4 验收与诊断（[cuda-end-to-end-training-round2-20261213.md](../reports/cuda-end-to-end-training-round2-20261213.md)）暴露了两项紧密关联的运行时缺陷与停顿来源：

1. **并发 48 日志出现 311 条 `weakref.finalize` `RecursionError`**：
   - `src/autospire/engine/native_frame.py:77`（`NativeFrame.__init__`）与 `L152`（`NativeTrajectory.__init__`）为每轮数千个原生帧逐一注册 `weakref.finalize`。
   - 在 CPython 3.14t（`PYTHON_GIL=0`）下，所有 `weakref.finalize` 共享全局 `_registry` 字典锁；每帧额外创建 `_Info` + `weakref.ref` + 参数元组并进入循环 GC 追踪，批量回收时易触发递归终结异常。
2. **Lag 1 下 CPython 3.14t Stop-The-World 循环 GC 造成明显尖峰**：
   - 诊断记录（第二轮报告 `L134`）显示：Lag 0 的 3 次更新与 GC 回调零交集，而默认 Lag 1 与 GC 回调交集达 **1.386 s**（导致单次更新飙升至 **5.35 s**）；临时调高 GC 阈值后交集降至 0.360 s，单轮更新回落至 **2.52–2.95 s**（接近 Lag 0 的 2.46 s）。

## 改造范围

- **以幂等 `__del__` 替代 `NativeFrame` / `NativeTrajectory` 的 `weakref.finalize`**：
  - 在 `NativeFrame` 与 `NativeTrajectory` 中直接持有 `_lib` 并实现幂等 `__del__`（防重复释放、防解释器退出时模块全局为 `None`），保留 `buffer.owner = self` 对最后存活 NumPy 视图切片的生命周期保证。
  - 彻底移除 `native_frame.py` 对 `weakref.finalize` 的依赖，消除全局 `_registry` 锁争用与每帧额外 GC 容器。
- **排查真实循环引用与受控 GC 策略**：
  - 对在线采集/步结算/Actor/Learner 生命周期排查是否存在非预期 Python 循环引用（若有则直接打断）。
  - 在模型与静态模块初始化完成后使用 `gc.freeze()` 避免 Gen-2 重复扫描常驻对象，并评估/落地安全的轮边界受控 GC 策略（确保 10 轮以上 RSS 稳定无泄漏）。
- **非目标**：不禁用垃圾回收以换取内存泄漏，不改变 Rust 原生帧内存预算或借用契约。

## 验收条件

- [x] 新增单元测试覆盖：`NativeFrame` / `NativeTrajectory` 由最后存活的 NumPy 切片保活并正确释放、批量释放 ≥ 5,000 帧零 `RecursionError`、重复释放幂等安全。
- [x] L4 Lag 1 诊断中，更新期 GC 回调交集从 1.386 s 降至 **≤ 0.2 s**（消除 ~5 s GC 尖峰），Lag 1 相对 Lag 0 更新退化从 23% 向 **≤ 15%** 收敛。
- [x] L4 并发 48 复验日志中 `weakref.finalize` `RecursionError` 为 **0**，且 10 轮训练 RSS 稳定无持续增长。
- [x] 本地 `ruff check`、`ty check`、`pytest -q tests/autospire tests/kernels` 全通过。

## 第三轮验证进展

L4 并发 48 首测出现 934 次 NativeFrame.__del__ 递归异常。将帧与轨迹释放改为保持线程附着的 PYFUNCTYPE 后，同种子十轮复验异常为零，更新与 GC 交集均为 0 秒，RSS 2794–2857 MiB，无持续增长。并发 64 三种子更新退化从 23.38% 降至 12.29%。修复后 L4 原生专项 13 项、本机全量 869 项通过，本机跳过 65 项。

[验收记录](../reports/cuda-end-to-end-training-round3-20261213.md) · [机器可读摘要](../reports/cuda-end-to-end-training-round3-20261213.json)
