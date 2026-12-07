---
id: model-018
title: 重写 SceneEncoder 为归一化双向归属绑定与多跳地图图编码
status: done
category: enhancement
triage: ready-for-agent
depends_on: [model-017]
parent: null
---

已发布 · 已授权实施 · 2026-12-07

基于 `model-017` 提供的按场景可见域布局，重写 [scene_encoder.py](../src/autospire/mlx_model/scene_encoder.py)，删除 2 层 `compression_stacks` 及其全部查询/状态参数，修正 `_fold`/`_relate` 的度数发散与线性位置爆炸问题，并为独立保留的附属实体与可达地图节点建立明确的结构绑定。[规格 A2](../specs/visible-scene-interactive-policy-20261207.md#测试与验收)

### 交付范围与约束

- 彻底删除 `SceneEncoder` 中的 `compression_stacks`、`compression_in`/`compression_out`、`compression_types`、`pile_queries`、`pile_status` 与 `_read_groups`/`_compress` 分支；`encode_raw` 直接返回编码后的可见场景行及切分边界（不再返回 `pools`）。
- 修复数值尺度：
  - `_fold` 与 `_relate` 的位置编码改为有界形式 `pos / (1 + pos)`（替代线性 `position * relation_position`）。
  - 聚合按接收端入度执行 `1 / sqrt(deg)` 度归一化，并确保在 `embeddingNormalization: rmsnorm` 下无论实体挂 1 条还是 20 条边，输出 RMS 稳定在 `O(1)` 范围，消除非战斗 `player` 随遗物数量线性发散的问题。
- 独立附属实体的归属绑定：
  - 对 `SceneEncoding` 中保留的实体间归属边（如 `owner ↔ power/orb/relic/potion`）执行双向度归一化消息传递（`detail → owner` + `owner → detail`）；
  - 为同场景内拥有附属实体的宿主分配局部槽位标识 `owner_tag`（如正弦/查表槽位嵌入），同步叠加到宿主与其直接附属实体上，确保无序自注意力能零歧义配对归属。
- 地图拓扑编码：对可见 `map_child` 边执行 2–3 轮度归一化图消息传递（含由高深度向低深度的下游汇聚），使地图选路候选节点和短距离预览节点在进入主干前携带完整路径拓扑。
- 保留冻结权重缓存接口以维持在线推理零重复投影组装性能。

### 验收条件

- [x] `test_scene_encoder.py`、`test_recipe_embedding.py` 与 `test_segmented_embedding.py` 更新并通过。
- [x] 单测验证：同一宿主接入 1 条 vs 20 条关系边及远距离位置索引时输出 RMS 稳定在 `(0.5, 1.5)`；存在 2 个相同敌人各挂不同 `power` 时，互换归属边产生明确差异且 `owner_tag` 区分相同 `power`；多跳 `map_child` 拓扑变化传播至根节点，且 `target_encoding` 与 `actor_encoding` 严格等价。
- [x] `SceneEncoder` 及相关调用方中不再存在任何压缩 Transformer 权重或计算路径，且 `encode_raw` 内部全程保持 FP32 避免多次 BF16 往返舍入。
