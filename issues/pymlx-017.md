---
id: pymlx-017
title: 把紧桶数值前反向编译接入实际策略与 GRPO 路径
status: done
category: enhancement
triage: ready-for-agent
depends_on: [pymlx-015, pymlx-016]
parent: perf-010
---

已发布 · 已授权实施 · 2026-11-24。

已有场景主干紧桶前反向的局部收益，但当前外层自动微分内的编译包装会遇到 tracer bypass。以准备好的批计划和物理包为入口，缓存纯数值前向/梯度，实际接入在线与完整 GRPO。[B7](../specs/model-input-pipeline-20261124.md#b7-紧桶与可缓存的数值前反向) · [局部证据](../reports/model-performance-ab-20261124.md#单个场景包的前反向)

使用持久 `mx.compile(mx.value_and_grad(numeric_objective))`，或沿现有 adjoint 在外层 AD 之外以具体数组调用显式 VJP。先针对实际剩余构图热点，避免只编主干便宣称已覆盖字段准备。当前权重、激活、偏移、有效位和余切均为动态输入；Python/NumPy 样本准备在外。覆盖所有输入形状的容量键、有限缓存和真实 trace 计数由本票统一维护。

- [x] A7：同容量两份不同真实布局、更换权重与余切只 trace 一次且结果正确；新签名、缓存驱逐、eager 路径、空边/重复边、场景隔离和尾部零梯度有定向验证。
- [x] 同形紧桶 eager/compile 隔离编译收益；精确 eager/紧桶隔离填充成本；首次追踪、首次 Metal 求值、暖态和跨更新命中分别报告。
- [x] A4/A8：保留原生自动微分和训练目标；候选/eager 的同输入完整动作 logP 误差门槛在 A/B 前按基线重跑与精度单独固定，核对长组合、路由及槽独立随机流。训练重评分对归档行为值仍用 0.005；梯度/更新另有 eager 重跑与固定梯度 Muon 对照，未解释的额外漂移不得推广。
- [x] 实际策略与完整更新入口均可选择持久编译对象，不以独立 benchmark 成功替代接入；按分段的正确性与完整成本选择默认，证明无收益或数值未过的段可保留 eager 并以否定证据完成取舍。未支持容量可观测 eager，审计失败不能静默回退。
- [x] `test_mlx_backbone.py`、`test_grpo.py`、`test_scene_layout.py`、`test_mlx_scene_attention.py` 相关组通过，复用小量可信回放核对准备＋更新的边际收益。

GRU 跨块统一反向与编译额外收益分开比较，复用当前有界 adjoint，不恢复整套旧 Tape。数值图选择同步文档，整轮验收由 perf-011 执行。

## 实施证据（2026-11-24，已验收）

- BF16 场景候选以 128 token／8192 pair／32 edge 紧桶，完整 shape/dtype 签名及有界 LRU 缓存持久 callable。前向与 `mx.compile(mx.value_and_grad(...))` 显式 VJP 使用动态权重、布局和余切；无效尾部输出及梯度归零。
- 已确认 MLX 在外层 AD 回调中的 compile bypass，生产 GRPO 因而采用具体数组的三段边界：损失反向、外层 AD 之外的场景 VJP、上游编码／参数原生反向；没有依赖 custom callback 虚报命中。
- 实际在线与完整更新入口支持 `sceneExecution=eager|compiled`，默认 eager。未支持精度／容量有可观测回退；审计错误仍失败，不静默回退。
- 场景定向与现有回归 31 项通过；同桶不同布局、换权重和余切实际前向／VJP trace 各一次。真实完整 GRPO 两次更新保持 adjoint trace=1，且覆盖冻结 scene／GRU 参数、合法组合及晚审计释放。完整 eager/候选梯度和 Muon 对照、首次/暖态总成本由集中回放报告交付，未通过前不默认启用。

- 持久同线程场景编译对照已由汇总验收完成：cache=64，无驱逐／回退；第二轮前向及反向 trace 各保持 27，调用累计 82，证明跨更新真实命中。同计划 eager 约 5.019/5.003 s，compiled 约 5.512/5.431 s，且梯度／Muon 额外漂移未满足默认推广门槛，因此实际入口保留可选候选而默认 eager。在线跨组 executor 的 MLX 按线程缓存不能据此宣称跨线程命中。
- profile-grpo 已应用实际执行配置并报告后端、物理限额、trace／驱逐／fallback／有效与分配容量及实际设备预算；缺可选依赖在读取归档前明确失败。监督诊断 train-replay-step 也在求导前建立显式批计划。

## 完成验收（2026-11-24）

- 持久 callable 的真实前向／反向命中、跨权重／余切与同桶不同布局、尾零梯度、场景隔离、缓存驱逐及 frozen slots 均通过定向验证。实际完整 GRPO 接显式具体数组三段反向；profile 和正常入口可选择并报告执行模式及回退。
- 同形紧桶及精确 eager 的已有设备段证据保留；实际持久更新 27 对 trace 在第二轮保持不变、调用累计 82，证明命中但约 5.43 s 慢于约 5.00 s eager，额外梯度漂移未充分解释。故默认 eager；在线跨新线程的命中不从训练线程结果外推。
- 最终 eager／NumPy／1.5 GiB 两轮共 6,081 决策完成更新、提交、同配置恢复；0.005 归档行为审计保持。8 GiB、宽包与 compiled 的未过默认门槛均作为明确否定取舍，C# 数值后端按 bridge-020 的完整成本保留 Python。[最终数值与分段成本](../reports/model-input-pipeline-20261124.md)
