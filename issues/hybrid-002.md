---
id: hybrid-002
title: 分离信用估计并统一单次同步更新
status: done
depends_on: []
parent: null
---

# 分离信用估计并统一单次同步更新

对应[同步混合训练规格](../specs/synchronous-rloo-gae-20261217.md)的 A2。完整组只计算同种子留一优势，按真实剩余分数监督 Critic。连续片段只计算双时间尺度 GAE 和 TD(λ) 目标。显存分批只控制执行，统一累积和裁剪。

## 验收

- [x] 数值样例区分两种估计，平局和零优势不改变分母口径，跨片段只有新动作贡献目标。每轮优化器最多前进一次。

## 证据

[信用计算](../tests/autospire/test_credit_math.py)和[递推样例](../tests/autospire/test_critic_credit.py)覆盖组内对照、阶段归一化、非零边界和跨战斗递推。[学习器测试](../tests/autospire/test_rloo.py)覆盖分批、历史梯度和异常回滚。[单次更新测试](../tests/autospire/test_single_pass_critic.py)核对两种模式交替时的优化器步数和行为概率。联合验证结果见 [hybrid-004](hybrid-004.md)。
