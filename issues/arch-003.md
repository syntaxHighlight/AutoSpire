---
id: arch-003
title: 解除 Critic stop_gradient 实现共享主干联合反传与独立梯度裁剪
status: done
depends_on: [arch-002]
category: enhancement
---

## 目标

按照 [统一架构规格](../specs/unified-architecture-route-b-20261218.md) A3，升级 `CriticHead` 与 `VisibleRound`，将 Learner 收口为“冻结估值 + 单遍共享主干联合前反向”，解除 `differenceWeight > 0` 对 shared-cohort 打包的限制，并拆分 Actor 与 Critic 梯度裁剪。

## 验收条件

1. `CriticHead` 新增轻量角色嵌入（启用 `characterExperts` 时加到 query token）、`layers: 4`、可配置 `hlGaussSigmaRatio`（默认 `1.25`）；`VisibleRound` 默认改为 `torch.bfloat16`。
2. 删除 `_CachingCriticRLOOModel` 与双遍 Critic 缓存；Phase A 用 `no_grad` + `VisibleRound` 跑冻结 Critic 获取 $V_t$ 并随即释放 `VisibleRound`；Phase B 单遍 12 层主干同时驱动 Action、Critic（经 `_ScaleGrad(H, critic_trunk_grad_scale)` 直通主干，默认 `0.5`）与可选 Successor（打通 shared-cohort 打包与 `H` 出口对 `g_pol` 的非对称 PCGrad）。
3. 梯度裁剪拆分为 `maxGradNorm`（Actor/Trunk/History/Successor）与 `criticMaxGradNorm`（`model.critic.*`），并记录 `criticTrunkGradCos`、`criticTrunkGradRatio` 与各自梯度范数/裁剪比。
4. 梯度流、PCGrad、独立裁剪与联合反传单测全部通过。

## 验证证据

2026-12-18 本地通过。

- [联合反传测试](../tests/autospire/test_single_pass_critic.py)在固定权重下比较 `0 / 0.5 / 1` 三档缩放，核对前向损失、主干增量、Critic 头梯度和历史梯度。开启后继监督后，跨历史分组的同角色样本仍能合批。每个联合微批次只构建一次带梯度的主干图。
- [策略测试](../tests/autospire/test_recipe_policy.py)验证后继 PCGrad 只对策略梯度投影，随后合并 Critic 梯度。[更新测试](../tests/autospire/test_rloo.py)分别触发两组参数的裁剪。[可见行测试](../tests/autospire/test_visible_round.py)和[预算测试](../tests/autospire/test_recipe_batching.py)覆盖 BF16 扩容、乱序复用、联合反传前释放和分阶段计费。
- 预算、联合更新、信用与融合定向测试合计 92 项通过，3 项跳过。CPU 冒烟两轮分别复用并比对 6,195 和 3,536 行，两个阶段共用一套当前权重。主干梯度和裁剪数据见 [arch-004](arch-004.md)。PCGrad 以联合微批次为单位，预算改变微批次边界时投影范围也会改变。[架构决定](../docs/adr/0013-unified-route-b.md)
