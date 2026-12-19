---
id: perf-067
title: 新增可选流式组池开关（rolloutSchedule: streaming）与组级策略版本滞后控制
status: cancelled
category: enhancement
triage: ready-for-agent
depends_on: [perf-062]
---

[原生 Rollout 与全链路融合训练规格](../specs/native-rollout-and-fused-training-20261214.md#第-4-轮phase-4perf-067perf-068-可选优化开关与中程收敛对照b1--b3)

## 背景与现状

当前按轮同步栅栏（16 组 × 4 局 = 64 并发）必须等待每轮最慢的 1 局（最长 196 步）终局才能提交更新，导致轮末 ~20% 时间仅剩 1–10 局存活、批宽必然跌至 1–4。同时 [online.py](../src/autospire/training/online.py#L531-L533) 将行为策略版本挂在整轮 `_OnlineBatch` 上，尚不支持同一更新批次内混入不同 `lag ∈ [0, maxPolicyLag]` 的小组。

## 改造范围

1. **组级策略版本与行为滞后校验**：
   - 将 `behavior_version` 下沉至每个 Group（同组 4 局严格使用同一策略版本，确保 RLOO 组内相对优势公平）；允许单个更新批次包含 `lag ∈ [0, maxPolicyLag]` 的合格小组。
   - 严格行为 logP 一致性审计仅作用于 `group.lag == 0` 的小组；PPO 裁剪继续逐决策消费每步记录的 `behavior_logps`。
2. **可选流式组池开关（B1）**：
   - 在训练配置新增 `rolloutSchedule: "round" | "streaming"`（默认先保留 `"round"`，待 `perf-068` 实测决定是否切换默认）。
   - 在 Rust 原生 Rollout Engine 中实现 `streaming` 调度：保持每次更新仍为 `groupsPerRound`（默认 16 组，不缩减为 4 组）；任意 4 局小组终局即进入待训练队列并立刻在空闲槽位以最新策略补开新组；凑满 16 个合格组即刻提交 Learner。
   - **零长度偏差护栏**：内置 `lag == maxPolicyLag` 旧组软栅栏——触发下一次更新前若仍有达到滞后上限的在途旧组，优先等待这些旧组收尾而不丢弃长局（期间其余槽位继续满宽采集），支持 `maxPolicyLag = 1` 与 `2`。
- **非目标**：不丢弃慢组/长局；不缩小单次更新组数（不改为 4 组）。

## 验收条件

- [x] 单元测试覆盖组级策略版本、混合 `lag` 更新、`lag == 0` 行为审计、`streaming` 模式零丢局软栅栏与 `maxPolicyLag = 1/2` 边界，全部通过。
- [x] `rolloutSchedule: "round"` 默认路径行为完全不变；本地 Rust 测试、`ruff`、`ty`、`pytest` 全通过。

## 第 4 轮 · 2026-12-14

两项本地验收通过。Rust 原生补组、软栅栏、组级版本与混合审计、H 跨批读取及回收均已接入。Metal 16×4 三档共 960 个终局，开局一致，零失败、重试、截断、丢局。Rust 测试和 release 重建、Ruff、ty 通过，Python 971 通过、95 跳过。前置 [perf-062](perf-062.md) 仍在进行，按现有依赖保留 blocked。当时尚缺 CUDA 多流实机验证。 [报告](../reports/native-rollout-round4-20261214.md) · [逐轮摘要](../reports/native-rollout-round4-20261214.json)

### 重新授权后的 L4 验收

SM89 目标测试 116 通过、1 项 MPS 专用跳过，含 VisibleRound 双流快照、ActorGraphs 和流式软栅栏。18 点全部排空，22,080 局终局，零失败、重试、截断、丢局。未发现需修复的 CUDA 调度缺陷。测试退出时有 Triton nanobind 引用泄漏警告。专项验收完成，perf-062 仍为 in-progress，保留 blocked。

2026-12-19：自身专项验收已通过；因上游性能门槛 `perf-062` 取消且旧路线已被后续演进取代，按维护者确认随同取消。
