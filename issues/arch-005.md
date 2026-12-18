---
id: arch-005
title: L4 实机验证、128 轮后继 A/B 对照与 boto3 R2 冒烟
status: todo
depends_on: [arch-004]
category: enhancement
---

## 目标

按照 [统一架构规格](../specs/unified-architecture-route-b-20261218.md) A5，在 Phase 1A diff 与本地测试复核通过后，于单台 Colab L4 上验证新架构实机正确性、学习曲线与 `boto3` R2 远端上传稳定性。

## 验收条件

1. L4 上通过新架构 `--debug-validation` 行为与数值审计。
2. 完成 128 轮 `differenceWeight: 1.0` vs `0.0` 学习曲线 A/B 对照（对比 Critic EV、Actor/Critic 梯度范数、6 角色 Act 1 Boss 胜率、均层与吞吐）。
3. 同步完成 `boto3` R2 检查点与面板上传冒烟，无异常中断。
4. 落盘 `reports/unified-route-b-ab-20261218.md` 与机器可读 JSON 摘要，并核实云端 L4 实例已释放（0 活动会话）。

## 验证证据

待 Phase 1B 执行后记录。
