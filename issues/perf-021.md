---
id: perf-021
title: 向量化训练构图并复用历史主机准备与分离 EMA 目标构建
status: done
category: enhancement
triage: ready-for-agent
depends_on: []
parent: null
---

已发布 · 已授权实施 · 2026-12-06

削减更新阶段占 13.0%（32 局实测 2.99 s）的纯 Python 构图与主机拼接开销，覆盖 Critic 逐帧循环、`SceneEncoder` 构图与精度往返、EMA 后继目标在 AD 图内构建，以及 History 前反向重复准备 `_settled_vectors`。同步在同样本上实测评估 `mx.async_eval` 双缓冲是否带来稳定整步收益。[规格 A3](../specs/local-training-performance-20261206.md#5-测试与验收)

- [x] 向量化 [critic.py](../src/autospire/mlx_model/critic.py) `forward_packed` 的 `map_nodes` 摘要与逐帧锚点提取，减少每批数百个碎 MLX 节点。
- [x] 向量化 [scene_encoder.py](../src/autospire/mlx_model/scene_encoder.py) `encode_raw` 与 [recipe_policy.py](../src/autospire/mlx_model/recipe_policy.py) `_scene_pack_encoded` / `_successor_targets_packed`，并通过 `detached_successor_targets` 将 EMA 目标构图移出 `mx.value_and_grad` 内部。
- [x] 在 [rloo.py](../src/autospire/training/rloo.py) 的 `_CohortAdjoint` 缓存 `_PreparedHistoryBatch`，避免 `history_forward` 与 `history_backward` 重复组装 `_settled_vectors`，并统一 `readout_rows` 块序列契约。
- [x] 相关单元测试全通过且新增 `CriticHead.forward_packed` 前反向等价测试；同第 267 轮 32 局样本中单位决策 `*_graph` 下降 34.8%（`history_backward_graph` 下降 88.0%），纯更新单决策耗时由 3.784 ms 降至 2.714 ms（+39.4%）；GPU 计算占比已达 86.0% 且在线采训接近完全重叠，保留同步 `mx.eval` 路径以避免双缓冲额外显存波动。

2026-12-06 完成，已通过独立代码审查并修复审查提出的 `readout_rows` 契约统一、空请求边界及死代码清理。
