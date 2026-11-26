---
id: bridge-017
title: 移植原版等价的地图剪枝去重
status: done
category: enhancement
triage: ready-for-agent
depends_on: []
parent: perf-006
---

已发布 · 2026-11-24

**直接实施。** 移植 AlphaDefect v0.111.0 的地图剪枝重复子段消除思路。按实际加载的游戏程序集匹配所支持的入口，保留原版遍历和首次命中顺序。测生成耗时，区分地图发布的既有静态缓存。 [规格 B4、A3](../specs/engine-model-throughput-20261124.md#b4-原生热路径与强制结算) · [上游代码](https://github.com/hmty-CHEN/AlphaDefect-Public/blob/068953d3f62278ab36cac62850b437f33a5ad3b3/game-v0.111.0/engine/Sts2Headless/MapGenPatch.cs)

- [x] 复用 `Observation.Checks` 及原生开局样本，在同程序集上对照地图节点、边、顺序、可达性、地图覆盖钩子和后续 RNG 状态。覆盖支持的幕池、A10 双 Boss 与至少一个换幕局面。
- [x] 记录本地 A/B 的生成耗时及分配，验证开关或原版路径能重现参考结果。仅对匹配版本和已验范围启用补丁。

`Observation.Checks map_pruning`、`map_quests` 和 `profile_acts` 通过。10 个开局和换幕快照覆盖三个幕池、A10 双 Boss、Spoils Map 和后续 RNG，启用与独立原版进程的摘要一致。固定 48 张地图生成从 1,919.91 ms 降至 699.10 ms，调用线程分配 2.43→0.48 GB。已加载的原版程序集需同时匹配版本摘要和 MVID，`AUTOSPIRE_DISABLE_MAP_PRUNING=1` 可回到原版。 [原生检查](../vendor/sts2-cli/tests/Observation.Checks/NativeMapPruningChecks.cs) · [本机逐项结果](/private/tmp/autospire-map-pruning.lMGUVO)
