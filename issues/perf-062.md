---
id: perf-062
title: 落地 Rust 原生 Rollout Engine、RoundArena 与 Direct-to-Pinned-Slab 打包器并完成第 1 轮 L4 验收
status: cancelled
category: enhancement
triage: ready-for-agent
depends_on: [perf-061]
---

[原生 Rollout 与全链路融合训练规格](../specs/native-rollout-and-fused-training-20261214.md#第-1-轮phase-1perf-061perf-062-rust-原生场景表示rollout-engineroundarena-与-direct-to-pinned-slab)

## 背景与现状

即使将单个决策的布局计算下沉到 Rust（`perf-061`），只要热路径仍由 Python `asyncio` 逐局协程、线程池往返与百万 Python `RecipeStep`/`NativeFrame` 对象驱动，采集与 Learner 打包（`targets.history.pack` 268 ms、`plan` 178 ms、Critic/Policy 重复打包）以及 CPython 3.14t 自由线程析构停顿仍会严重限制端到端吞吐。`vendor/spire-sim/spire_native/src/pool/batcher.rs` 已有 `SlabWriters` 直接写入锁页主机内存的工程先例，可与 [ADR-0012](../docs/adr/0012-rust-training-batches.md) 对齐彻底收口采集与打包热路径。

## 改造范围

1. **Rust 原生 Rollout Engine 与 `RoundArena`（`vendor/spire-sim/spire_native/src/training/`）**：
   - 在 Rust 中实现多线程原生 Rollout 调度器（管理并发槽位、多选前缀、强制步、终局校验与自动重试）和整轮 `RoundArena`（轮末单次 `drop` < 1 ms 释放整轮帧，消灭逐帧 Python `__del__` 与 GC/析构停顿）。
   - 实现 Direct-to-Pinned-Slab 打包器：将 Actor 根批与 Learner 历史/场景/动作/Critic 微批索引及权重直接零拷贝写入调用方提供的锁页/连续主机缓冲，同时输出设备无关视图兼容 CPU、Metal 与 CUDA。
2. **Python 热路径精简与 Learner CPU 规划提速**：
   - 撤掉在线采集热路径中的逐决策 Python `asyncio` 协程与大量短命 Python 包装对象；保留离线/单测与诊断采集所需接口。
   - 向量化 `src/autospire/training/rloo.py` 中的 `_plan_recipe_update`（消除 52 万次 Python 调用与 `dataclasses.replace`），将规划耗时从 ~178 ms 压至 < 10 ms。
   - 批量化每轮开局准备（替代 `online.py` 16 次串行 `prepare_grpo`），并将轮末非关键 `summary.json`/`metrics.json` 卸载至后台单线程异步写盘（checkpoint 保持同步落盘）。
   - 经 L4 基准验证有效的主机线程配比与配置默认值同步落回代码（`src/autospire/host_workers.py` 等）并补单测。
3. **第 1 轮 L4 + Metal 端到端实机验收**：
   - 在单台 Colab L4 上执行无探针多种子同机对照（20M BF16、16 组 × 4 局、3 预热 + 6 计量 + 1 排空、Lag 0/1 各 ≥ 3 独立种子），并跑 `bench_gpu.py learner --fusion --sync-stages` 与 `bench_root.py`。
   - 用毕释放 L4 实例并执行 `colab sessions` 核实无活动会话；完成本地 Metal 短轮 + 5 角色评估 + `scripts/check_batch_restore.py` 检查点恢复验证。

## 验收条件

- [ ] **端到端硬验收（L4 无探针多种子）**：Lag 1 有效提交从 849.1 提升至 **≥ 1,400 决策/s**（冲刺 1,800+），Lag 0 提升至 **≥ 900 决策/s**；全部轮次零失败、重试、截断或 `RecursionError`，峰值活跃显存 ≤ 8 GiB，10 轮 RSS 稳定。
- [ ] **诊断参考（不阻断全局更优方案）**：Actor 均宽 ≥ 18、Learner `plan` ≤ 15 ms、`targets.history.pack` ≤ 40 ms。
- [x] 经验证有效的线程配比/开关已收敛到代码默认值并有单测覆盖；本地 Rust 测试、`ruff`、`ty`、`pytest` 与 Metal 短轮恢复全通过。
- [x] 远端 L4 实例已释放且 `colab sessions` 确认无活动会话；报告与机器可读摘要写入 `reports/native-rollout-round1-20261214.md` 与 `reports/native-rollout-round1-20261214.json`。

## 2026-12-14 第 1 轮结果

[验收报告](../reports/native-rollout-round1-20261214.md) · [逐轮数据](../reports/native-rollout-round1-20261214.json)

- 已接入原生槽位调度、RoundArena、Actor 与 Learner 主机 slab、向量化规划、批量开局和有界后台 JSON 写入。保留最多四个半批独立推进，六个点均优于首版。12 vCPU 继续使用 2/2/1，未验证出新线程配比。见[原生采集测试](../tests/autospire/test_native_rollout.py)与[线程预算测试](../tests/autospire/test_host_workers.py)。
- 最终版 Lag 1 为 803.0 决策/s，同机基线 812.8。Lag 0 为 607.5，同机基线 576.4。3,840 局全部终局，零失败、重试、截断或递归异常，峰值 5.30 GiB。10 轮首末 RSS 增加 202–279 MiB，稳定性未证实。预热失败及修复另见报告。
- 均宽 9.52 / 9.24，L4 同步分段 plan 20.32 ms、targets.history.pack 107.27 ms。仍需缩短采集和打包等待，消除剩余逐步包装成本。Arena 仅确认交接耗时低于 1 ms，物理回收耗时未证实。
- Rust 37 项通过并重建 release，ruff、ty 通过，pytest 902 通过、65 跳过。Metal 两进程续训、五角色评估和恢复验证通过。唯一 L4 已停止，`colab sessions` 确认零活动会话。

## 2026-12-14 第 1.5 轮复测

[本轮实现与同机对照](../reports/native-rollout-round1-20261214.md#round-1-5) · [逐轮证据](../reports/native-rollout-round1-20261214.json) 的 `round_1_5`。

- 硬验收未通过，保持 `in-progress`。Lag 1 为 1,057.7 决策/s（同机基线 850.2，+24.4%），Lag 0 为 768.6（基线 611.4，+25.7%）。候选 60 轮、3,840 局全部终局，零失败、重试、截断或递归异常，峰值 5.27 GiB。10 轮 RSS 净增 247.6–296.5 MiB，预热后仍有锁页分配。
- 等待与前缀执行期间释放状态锁，普通根和多选独立交还。移除四个半批限制。八组短扫后 12 vCPU 默认改为 3/4/1，等待 2 ms。均宽 15.53 / 13.28，打包重叠率 56.1% / 80.2%，仍低于目标。
- 按设备与容量分桶复用锁页槽，保护异步读和 Graph 捕获。64 槽四路物理回收 3.91–5.37 ms，未达到 1 ms。历史打包 39.75 ms 达标，规划 15.72 ms 仍超标。
- Rust 38 项通过并重建 release，ruff、ty 通过，pytest 914 通过、66 跳过。Metal 两进程续训、五角色评估与恢复通过。已停止唯一 L4 并核实零活动会话。排除项、基线专项补测和剩余风险见报告。

2026-12-19：12-14 旧 20M 吞吐预估门槛未达标且已被后续架构演进取代，按维护者确认取消。
