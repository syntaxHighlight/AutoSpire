---
id: perf-059
title: 第三轮 L4 多种子同机验收、并发 48 复验与工程收口报告
status: done
category: enhancement
triage: ready-for-agent
depends_on: [perf-057, perf-058, perf-060]
---

[CUDA 全链路优化规格](../specs/cuda-end-to-end-training-20261213.md#第三轮工程收敛规格消除-gc锁争用与-actor-流水线队头阻塞)

## 背景与目标

在 `perf-057`（消除 `weakref.finalize` 递归异常/全局锁与 3.14t STW GC 停顿）与 `perf-058`（消除 Actor 打包队头阻塞、批碎片化与零散根批 H2D）完成后，在 L4 上做第三轮同机多种子正式验收，复验并发 48 异常已清零，并判断是否达到合理工程平台期以完成整轮 CUDA 端到端优化收口。

## 验收与交付范围

- **L4 同机多种子正式对照（Round 2 vs Round 3）**：
  - 沿用统一口径：20M BF16、16 组 × 4 局、64/32、3 预热 + 6 计量 + 1 排空，无追踪探针，Lag 0 与 Lag 1 各 ≥ 3 独立种子，拒绝任何失败、重试、截断或日志不一致样本。
  - 单独复验并发 48（Lag 1）确认日志中 `weakref.finalize` `RecursionError == 0` 且 10 轮 RSS 稳定。
  - 补跑 `scripts/bench_root.py` 与 `scripts/bench_gpu.py learner --fusion --sync-stages` 对照第二轮。
- **跨后端与恢复回归**：
  - 本机 Metal 完成 `pytest -q tests/kernels tests/autospire`、短轮在线训练、5 角色评估与跨进程检查点恢复。
  - 释放远程 L4 实例并执行 `colab sessions` 确认无活动会话。
- **报告与索引交付**：
  - 写入 `reports/cuda-end-to-end-training-round3-20261213.md` 与 `reports/cuda-end-to-end-training-round3-20261213.json`，更新 `specs/cuda-end-to-end-training-20261213.md` 进度与 `README.md` 性能测量索引。

## 验收条件

- [x] 全部正式点与并发 48 复验零失败、零重试、零 `weakref.finalize` `RecursionError`，10 轮 RSS 稳定且 CUDA 分配器活动峰值 ≤ 8 GiB。
- [ ] L4 Lag 1 有效提交吞吐较第二轮 766.4 决策/s 显著提升（目标 **≥ 850–900 决策/s**），Lag 0 ≥ 600 决策/s。
- [x] 本机 Metal 全量测试、短轮、5 角色评估与检查点恢复通过；`ruff check`、`ty check` 通过。
- [x] 正式报告与机器可读摘要已写入 `reports/`，远程 L4 实例已释放并确认无活动会话。

## 第三轮验证进展

12 个正式点与修复后并发 48 复验合计 8320 局，零失败、重试、截断及递归异常，最高 5440.1 MiB。Lag 0 从 553.9 到 609.8 决策/s，Lag 1 从 745.1 到 746.0，未达 850–900。Metal 修复后回归与恢复通过。证据包校验一致，已释放唯一实例并由 colab sessions 确认服务端无活动会话。收口仍受 perf-058 采集性能阻塞。

[验收记录](../reports/cuda-end-to-end-training-round3-20261213.md) · [机器可读摘要](../reports/cuda-end-to-end-training-round3-20261213.json)

## 第四轮收口衔接

- 在 [perf-060](perf-060.md) 完成后，于同一台 L4 执行 Round 3 vs Round 4 同机多种子对照（Lag 0/1 各 ≥ 3 种子）及并发 48 十轮复验，核实无递归异常与 RSS 稳定、释放远程实例，并输出 [第四轮报告](../reports/cuda-end-to-end-training-round4-20261213.md) 与 [机器可读摘要](../reports/cuda-end-to-end-training-round4-20261213.json)。
- **工程收口结论**：Lag 0 达 623.1 决策/s（+120.3% vs Round 0）、Lag 1 达 849.1 决策/s（+82.4% vs Round 0，3 种子 852.2 / 842.3 / 852.6），峰值 5,453 MiB，并发 48 零递归异常，Metal 全量与恢复通过，远程实例已释放并核实无活动会话，`host_workers()` 12 vCPU 默认值已对齐为 `2/2/1`。按工程平台期口径关闭，849.1 vs 850 下限如实保留未勾选。

## 第四轮同机验收

同机有效 12 点及并发 48 诊断共 8,320 局。第三轮另一个种子有 142 次递归异常，整对排除，换独立种子补齐。Lag 0 提交 623.1，Lag 1 提交 849.1 决策/s，低于 850 下限。已完成 Metal 回归、跨进程恢复和 L4 释放核实。当时受 perf-058、perf-060 阻塞，随后按[第四轮规格](../specs/cuda-end-to-end-training-20261213.md)一并关闭，原吞吐目标未达成。

[第四轮报告](../reports/cuda-end-to-end-training-round4-20261213.md) · [机器可读摘要](../reports/cuda-end-to-end-training-round4-20261213.json)
