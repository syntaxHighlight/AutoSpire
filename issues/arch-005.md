---
id: arch-005
title: L4 实机验证、128 轮后继 A/B 对照与 boto3 R2 冒烟
status: done
depends_on: [arch-004]
category: enhancement
---

## 目标

按照 [统一架构规格](../specs/unified-architecture-route-b-20261218.md) A5，在 Phase 1A diff 与本地测试复核通过后，于单台 Colab L4 上验证新架构实机正确性、学习曲线与 `boto3` R2 远端上传稳定性。

## 验收条件

1. L4 上通过新架构 `--debug-validation` 行为与数值审计。
2. 完成 128 轮 `differenceWeight: 1.0` vs `0.0` 学习曲线 A/B 对照（对比 Critic EV、Actor/Critic 梯度范数、6 角色 Act 1 Boss 胜率、均层与吞吐）。
3. 同步完成 `boto3` R2 检查点与面板上传冒烟，无异常中断。
4. 落盘 `reports/unified-route-b-ab-20261218.md` 与机器可读 JSON 摘要，记录 Phase 2 逐阶段性能基线。按用户本次指示只复用 `autospire-test`，验收结束核实该会话仍运行，留给 Phase 2，由用户自行释放。

## 验证证据

2026-12-18 · [实机记录](../reports/unified-route-b-ab-20261218.md) · [逐轮数据](../reports/unified-route-b-ab-20261218.json)

1. 单台 Colab L4 通过 v9 默认 32×4 两轮 `--debug-validation`。最大行为 logP 误差 0.000155，CUDA Graph 命中 607 次。实测 458 次单选、29 次主动确认，两轮 Critic 主干梯度均非零，Triton 后继 PCGrad 有效范数比约 0.2。
2. 相同种子 20261205、32×4。A（1.0）取原训第 1–71 轮和续训第 72–128 轮，原会话第 71 轮以后的结果全部排除。B（0.0）从头训练 128 轮。两组平均 Critic EV 为 0.0731、0.0670，逐轮梯度与裁剪已核对。第 128 轮六角色各留出 64 局，第一幕 Boss 胜率 109/384（28.39%）、85/384（22.14%），均层 18.55、17.33。
3. A 组用 boto3 完整下载第 71 轮检查点，清单 SHA-256、首轮行为策略 ID 与优化器计数匹配。两组最终检查点和面板均同步至 128，读回核对分片 ETag、面板曲线与归档哈希。A 续训、B 新训分别归档 57、128 条提交及各 6 条留出事件，退出码均为 0。原训无退出归档，R2 已按保留策略轮转第 71 轮。
4. 两份报告已落盘，185 轮细分计时覆盖采集、准备与打包、Actor Graph、冻结 Critic、联合前反向、优化器和 GPU 遥测。第 74–128 轮共同窗口为 1,284.1、1,376.6 决策/秒。北京时间 20:17 用 `colab sessions` 确认原 `autospire-test` L4 仍运行，未新建或释放实例。
