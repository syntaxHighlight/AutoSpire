---
id: perf-015
title: 让场景打包和动作路由消费已建立的不变量
status: done
category: enhancement
triage: ready-for-agent
depends_on: []
parent: perf-013
---

已验收 · 2026-11-26。

相同关系边目前在模型几何构造和场景打包各验一次。动作准备也会对已建立的有限动作集合复查唯一性，组合路由重复搜索同一候选。由几何和动作域拥有各自的保证，热路径直接消费这些结果。原始布局入口负责裸输入，聚合包边界负责新形成的索引容量。 [B2 与 A2](../specs/release-path-cleanup-20261126.md#a2-可信几何与动作路由) · [场景装配](../src/autospire/mlx_model/geometry.py#L80) · [动作路由](../src/autospire/mlx_model/policy.py#L448)

- [x] 精确核对布局数组、合法批边界、场景前向与逐边关系梯度，覆盖空段、重复位置与多类型关系、紧凑偏置和聚合索引容量。真实的原始输入错误在入口仍被拒绝。
- [x] 组合和有限动作保持根唯一性、合法前缀、候选顺序、所选位置和概率语义，覆盖单选展开、取消和有序多选。证明内部逐边和同候选查找不再重复。

## 验证证据

基线和候选的物理包、布局数组、紧凑偏置索引一致。裸输入拒绝、聚合容量、Metal 前向及逐边梯度用例通过。动作回归覆盖有限根、组合分支顺序、所选位置、完整评分及已结算动作一次绑定。合法候选仍由共享前缀检查器生成。 [固定回放](../.local/release-path-implementation-20261126/fixed-comparison.json) · [布局回归](../tests/kernels/test_scene_layout.py) · [Metal 前向和梯度](../tests/kernels/test_mlx_scene_attention.py) · [动作路由回归](../tests/autospire/test_online.py#L476)
