---
id: task-010
title: 战斗冷池条件化 Query 与 noncombatMapDepth 扩容
status: done
depends_on: [task-009]
category: enhancement
---

# 目标

按 [specs/model-architecture-v2.md](../specs/model-architecture-v2.md) 为战斗冷池新增零初始化热区条件投影 `cold_pool_ctx`（保持固定 4 槽/堆与 CUDA Graph 静态桶形状不变），并将 `DEFAULT_NONCOMBAT_MAP_DEPTH` 及模型配置提升至 `5`。

# 修改边界

- `vendor/spire-sim/spire_native/src/training/{scene.rs,static_pack.rs}`（仅 `CompiledGraph`、`pack_dynamic_scene`、`pack_static_scene_into`）
- `vendor/spire-sim/spire_native/src/py_ext.rs`（仅 `pack_dynamic_scene` / `pack_static_scene_into` 绑定）
- `src/autospire/representation/scene_layout.py`
- `src/autospire/torch_model/{scene_encoder.py,actor_graph.py}`
- `src/autospire/config.py`（`DEFAULT_NONCOMBAT_MAP_DEPTH = 5`）
- `configs/models/scene-l16-d384-a100.yaml`
- `tests/autospire/test_scene_encoder.py`

# 验收条件

- [x] `MA-1`：零初始化等价性、动态/静态/Python 三路径等价性与 `cold_pool_ctx` 梯度回传通过
- [x] `MA-2`：`DEFAULT_NONCOMBAT_MAP_DEPTH == 5` 且配置同步
