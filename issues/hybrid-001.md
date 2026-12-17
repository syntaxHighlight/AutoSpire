---
id: hybrid-001
title: 训练配置与按轮选择优势来源
status: done
depends_on: []
parent: null
---

# 训练配置与按轮选择优势来源

对应[同步混合训练规格](../specs/synchronous-rloo-gae-20261217.md)的 A1。配置负责选择模式，按已提交的绝对轮号推算。采样和更新共享这一次选择。调整规模时继续由模型配置指定结构。

## 验收

- [x] 三套训练配置都覆盖 32 轮冷启动和 7 轮 GAE 加 1 轮 RLOO 的周期。可显式选择纯模式，非法值不能启动训练。

## 证据

[配置测试](../tests/autospire/test_config.py)覆盖周期 0、1、3、4、从中途轮号恢复、三套模板、未知字段及非法类型。[训练入口](../src/autospire/training/online.py)将同一轮的选项交给采样和更新。联合验证结果见 [hybrid-004](hybrid-004.md)。
