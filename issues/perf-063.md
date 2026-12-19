---
id: perf-063
title: 实现槽位常驻 GPU History 池与 Whole-Actor Single CUDA Graph 及 Ping-Pong 双缓冲
status: cancelled
category: enhancement
triage: ready-for-agent
depends_on: [perf-062]
---

[原生 Rollout 与全链路融合训练规格](../specs/native-rollout-and-fused-training-20261214.md#第-2-轮phase-2perf-063perf-064-whole-actor-single-cuda-graph-与主线-b2-gpu-驻留-h-复用)

## 背景与现状

R4 `bench_root.py` 显示，30 决策根批的真实 GPU 计算仅 **1.37–1.74 ms**，但热态 CUDA Graph 墙钟仍达 **5.84 ms**（Lag 1 升至 8.7 ms），因为目前 CUDA Graph 仅覆盖 8 层 Transformer 主干，主干外的 `history`（2.06 ms）、`scene`（1.39 ms）、`actions`（0.85 ms）、`embedding`（0.28 ms）、`root_sample`（0.26 ms）仍在 eager Python 中每批发起 ~75 次微核并高频争抢 `CUDACachingAllocator` 全局锁；同时按局分散持有 `CausalCache` 导致每批 `cat`/`unbind`，图重放仍保留 `static_tokens.copy_()`、`static_output.clone()` 与独立 H2D。

## 改造范围

1. **槽位常驻 GPU History 状态池**：
   - 在 Actor CUDA 路径中预分配 `[concurrency, layers, slots, width]` 与 `[concurrency, slots, output_width]` 常驻 GPU 缓冲，按槽位 ID 原地读写，消除按局 `CausalCache` 的 `cat`/`unbind` 碎片张量。
2. **Whole-Actor Single CUDA Graph**：
   - 新增定长分桶 Triton 加权 CSR `embedding_bag`（支持静态缓冲零动态形状）。
   - 将 `History + EntityEncoder + SceneEncoder（定长最大深度/跳数 + sentinel 掩码）+ 8 层 TransformerStack + final_norm + ActionHead + sample_roots` 整条根前向收进单张静态分桶 CUDA Graph，消除 `static_tokens.copy_()`、`static_output.clone()` 与分散 H2D。
   - 保持首轮预热、并行期封存（只重放不捕获）与原址权重刷新不变式；未命中分桶保留安全直接回退。
3. **Ping-Pong 双缓冲**：
   - 维护 A/B 两组静态锁页 Slab 与 CUDA Event，使 GPU 重放 Batch A 与 Rust 打包 Batch B 完全重叠，每次 Actor 采样退化为 `1 H2D → 1 Graph Replay → 1 D2H`。
- **非目标**：不改变采样随机流、合法动作分布、前缀选择顺序或 Metal/CPU 完整参考路径。

## 验收条件

- [x] 固定根批对照（含单角色、混合角色、尾批、多选根决策与原址权重刷新）采样动作完全一致，最大 logP 误差 ≤ 0.005。
- [x] CUDA Graph 捕获/封存/回退与 Ping-Pong 双缓冲单测全通过（`tests/autospire/test_cuda_graph.py` 等）。
- [x] 本地 `ruff check`、`ty check`、`pytest -q tests/kernels tests/autospire`（含 Metal 路径）全通过。

## 第 2 轮进度 · 2026-12-14

已接入槽位 History、Triton 加权 CSR、两档整图和双缓冲。已修复并发补局早于旧局结算完成时的槽位耗尽。前置 perf-062 仍为 in-progress。

初版本地 ruff、ty 通过，pytest 939 通过、80 跳过，Metal 续训、评估和恢复通过。前次 L4 运行时 HTTP 404，已释放。

### 替代 L4 实测

独立诊断中 499 个根批有 122 个未通过 History 容量检查。扩大静态 History 缓冲后，固定根批整图热态命中由 3/24 升至 24/24，平均 2.339 ms。固定输入对各自参考动作 100% 一致，最大 logP 绝对差 0.00010562。单角色、混合、尾批、多选、双缓冲、捕获封存、回退和原址刷新通过。专项条件已满足，受 perf-062 阻塞。

修复后 L4 目标测试 114 通过。本地 ruff、ty 通过，pytest 941 通过、80 跳过，Metal 续训、五角色评估和恢复通过。替代首台 404 已释放，换名重试成功，验收后已停机并确认无活动会话。[报告](../reports/native-rollout-round2-20261214.md) · [JSON](../reports/native-rollout-round2-20261214.json)

2026-12-19：自身专项验收已通过；因上游性能门槛 `perf-062` 取消且旧路线已被后续演进取代，按维护者确认随同取消。
