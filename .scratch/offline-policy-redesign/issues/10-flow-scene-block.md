# 10 — Flow 复用 Scene 双向块

## What to build

用户明确选择复用 SceneTransformerLayer 的实现，Flow 保有独立参数。默认继续两层、
192 宽、8 头，使用 Pre-RMSNorm 与参数匹配的 SwiGLU（隐藏宽 512）；Flow 自注意力
明确使用 SDPA，不启用 Scene 的 TileLang 后端。保留交叉注意力与时间条件等其余结构。
架构变化必须更新模型及训练恢复身份，拒绝旧 Flow 权重和 checkpoint 的静默复用。
小 MLP 聚合本轮只调查，不跨模块改写。正式训练及游戏评估由用户运行。

## Blocked by

09 — 收拢 Flow/IQL 训练职责（已完成）

## Status

ready-for-agent

## 验收标准

- [x] Flow 直接复用 Scene 块实现，独立初始化且不共享权重；SDPA 路径明确。
- [x] 槽位掩码、前后向、保存加载、旧身份拒绝与阶段恢复检查通过。
- [x] Ruff、定向类型检查、独立审查和真实 MPS 有界冒烟通过。
- [x] 已合回集成分支、清理临时工作树，更新架构和运行说明。

## Comments

2026-10-27：本次不会因为实现复用而改变 Scene 主干行为，也不会将因果 Trace 结构用于槽位混合。

实现 67a72ee。49 项 CPU 检查通过，3 项 MPS 检查在该集合中排除；随后单独运行
真实 MPS BF16／Inductor 三阶段与恢复冒烟，1 项通过（19.94 秒）。Ruff、3 个源码
文件严格 mypy 和双轴独立审查通过。残差系数保持 1，最终 LayerNorm 保留。
模型架构 scene-trace-flow-v2，workflow shared-flow-iql-training-v2；采样语义不变。
未测量相对吞吐收益，未运行正式训练或游戏。

完成日期：2026-10-27；已以 3e7e397 合回 codex/flow-iql-integration，临时工作树已移除，未合 main。

小 MLP 调查：Flow 时间、Crystal 坐标和 map_destination 已批处理。content 两类关系
使用同形状不同参数的 MLP，是潜在 grouped GEMM 候选，但仅两组，尚无设备收益证据；
本次未新增聚合框架、内核或长期缓存。
