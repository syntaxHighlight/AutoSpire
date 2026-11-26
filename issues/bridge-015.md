---
id: bridge-015
title: 发布精确 RNG 模式及运行身份
status: done
category: enhancement
triage: ready-for-agent
depends_on: []
parent: perf-006
---

已发布 · 2026-11-24

**直接实施。** 将当前原生玩法随机路径设为可显式选择的精确 RNG 模式，并作为默认。有效模式在冷启动和续开生效，进入组计划、轨迹和恢复校验。分布等价实现按 [后续实验](perf-007.md) 逐项进入支持范围。 [规格 B1、A1](../specs/engine-model-throughput-20261124.md#b1-精确-rng-与分布等价-rng) · [架构决定](../docs/adr/0007-engine-rng-modes.md)

- [x] 复用原版参考，运行固定有效开局、动作及支持的存档边界，用适用的 `Observation.Checks profile_acts` 和操作夹具比对候选、后继、终局及玩法 RNG 状态。覆盖开局预算、特殊候选和暖开隔离。
- [x] Python 会话、组计划和恢复校验生效模式。覆盖模式缺省、精确请求、不支持模式在原生启动前失败、跨模式恢复不匹配和同槽有条件冷回退。游戏 RNG 信息只从测试或受控诊断入口读取。

原版 `profile_acts` 对照 160 个种子及 3 种开局配置。Node 5 项覆盖冷暖开、可信终局、两个存档边界及完整 run/player RNG 状态。原生 `reuse_map`、`reward_cauldron`、`event_wongo_leave` 通过。Python 定向 45 项和真实 Protobuf 1 项通过。Swift 归档及内存轨迹 25 项通过，原生构建入口成功链接 Swift 训练 CLI。默认 Swift 全套测试仍受本机 MLX Metal 依赖构建影响。
