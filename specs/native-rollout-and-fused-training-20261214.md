# 原生 Rollout 引擎与全链路融合训练规格

[第四轮同机验收](../reports/cuda-end-to-end-training-round4-20261213.md) · [旧全链路优化规格](cuda-end-to-end-training-20261213.md) · [ADR-0012 Rust 训练批次](../docs/adr/0012-rust-training-batches.md) · [ADR-0008 动作与后继前向](../docs/adr/0008-recipe-action-and-successor-passes.md) · [ADR-0011 场景可见域与交互动作头](../docs/adr/0011-visible-scene-interactive-policy.md) · [领域术语表](../GLOSSARY.md)

## 问题陈述

在第四轮 L4 同机对照（20M BF16、16 组 × 4 局、约 3,850 决策/轮、并发 64、批宽上限 32、12 vCPU、`2/2/1` 主机线程）中，端到端训练吞吐仍远低于硬件算力上限：

- **端到端基线（实测事实）**：
  - Lag 1 有效提交 **849.1 决策/s**（采集 **4.51 s/轮** = 858.7 决策/s，更新 **2.90 s/轮**，重叠 100%），`nvidia-smi` GPU 活动均值仅 **39.6%**，CUDA 分配器活动峰值 **5.45 GiB**（预算 8 GiB，L4 总显存 23 GiB）。
  - Lag 0 有效提交 **623.1 决策/s**（采集 **3.48 s/轮** = 1,175.9 决策/s，更新 **2.34 s/轮**），GPU 活动均值 **29.2%**。
- **GPU 真实算力下限（R4 Kineto 实测事实）**：
  - **Actor**：30 决策根批真实 GPU 执行时间仅 **1.37–1.74 ms**（整轮 ~0.21 s），但热态 CUDA Graph `_sample` 墙钟仍达 **5.84 ms**（Lag 1 在线升至 **8.7 ms**），其中 CUDA Graph 之外的 5 个阶段（`history` 2.06 ms、`scene` 1.39 ms、`actions` 0.85 ms、`embedding` 0.28 ms、`root_sample` 0.26 ms）占 **4.84 ms（83%）** 的 Python 逐算子发射开销。
  - **Learner**：单个 8× 融合策略微批 Kineto 记录 `covered = 69.0 ms / span = 148.0 ms`（GPU 空闲 **53%**），含 **1,500 个 CUDA 活动（802 个 < 5 µs）**，其中 `227× add`、`195× memset`、`146× FP32↔BF16 cast`、`67× cat`、`25× H2D`；同时单轮存在 **~0.9–1.0 s 纯单线程 CPU 串行开销**（`targets.history.pack` 268 ms、`plan` 178 ms、`update.actor` 独占段 184 ms，以及 `targets.critic_inputs` 397 ms 与 `update.actor.forward` 396 ms 的重复 CPU 打包）。
- **事件循环阻塞、Python 对象往返与批宽坍缩（本机 M4 Pro `cProfile` + R4 逐轮指标）**：
  - `RustEngineSession.send_recipe_action` 在单线程 asyncio 事件循环上同步执行 `frame.decision()`、`frame.continuity()`、`frame.critic()`（本机 M4 Pro ~193 µs/步，推断折合 L4 Xeon 每轮 ~1.2–1.8 s 单线程占用），直接引发 R4 Lag 1 `dev - smp` 464–589 ms/轮与 `pack_await` 尖峰。
  - Rust 扁平列被解包为每步 ~150 个 Python `RecipeRelation`/`RecipeAction` 对象，经纯 Python `scene_layout`/`_leaf_folds`/`_encoding`/`remap`（414 步达 106.7 万次 Python 调用）后再由 `precompile()` 转回 NumPy 数组，轮末在 CPython 3.14t 自由线程下集中析构。
  - `RecipeActor._schedule` 的 `refill = max(0, sample_time - pack_time - 0.5ms)` 叠加 `first.queued < deadline` 触发窄批正反馈，Lag 1 均宽仅 **10.71**（Lag 0 仅 **9.23**），每轮 375–430 批、宽 1 批占 **14.8%**、宽 ≤ 4 占 **32.7%**。

## 解决方案

本规格按四轮垂直演进，将 **A1–A4、B2 与 B4(BF16)** 纳入主线默认架构，将 **B1（流式组池）与 B3（规模超参档位）** 设计为可选配置开关，按 [AGENTS.md](../AGENTS.md#开发阶段的兼容策略) 直接演进现行契约并同步更新调用方、测试与文档：

### 第 1 轮（Phase 1：`perf-061`、`perf-062`）— Rust 原生场景表示、Rollout Engine、`RoundArena` 与 Direct-to-Pinned-Slab
1. **Rust 表示下沉与事件循环解阻塞（`perf-061`）**：将 `scene_layout`（可见域过滤、`_leaf_folds`、`_owner_tags`、地图传播）、`actor_encoding`/`target_encoding` 边重映射与边编译数组、`build_action_routes`、每步紧凑历史 CSR 全部下沉至 `vendor/spire-sim/spire_native/src/training/`，与 Python 参考实现逐字段零误差对拍；移除事件循环上的同步 `frame.decision/continuity/critic`；给 Actor `DeviceExecutor` 设置高优先级 CUDA Stream（`priority=-1`）；修正 `_schedule` 窄批正反馈（消除 `first.queued < deadline` 瞬发宽 1 批）；把 `ColumnTransfer` 的多数组拼接与 dtype 转换移出 Actor GPU 线程。
2. **Rust 原生 Rollout Engine、`RoundArena` 与 Direct-to-Pinned-Slab（`perf-062`）**：在 `spire_native/src/training/` 实现多线程原生 Rollout 状态机、`RoundArena`（整轮帧驻留单一 Rust Arena，轮末单次 `drop` < 1 ms 释放）与 Direct-to-Pinned-Slab 零拷贝打包器（借鉴 `vendor/spire-sim/spire_native/src/pool/batcher.rs` 的 `SlabWriters` 模式，同时产出设备无关主机缓冲视图以服务 CPU/Metal/CUDA 的 Actor 根批与 Learner 微批）；撤掉采集热路径的逐决策 Python `asyncio` 协程与百万对象；向量化 `_plan_recipe_update`（178 ms → < 10 ms）；批量开局初始化并异步后台写非关键轮末 JSON（checkpoint 保持同步落盘）。

### 第 2 轮（Phase 2：`perf-063`、`perf-064`）— Whole-Actor Single CUDA Graph 与主线 B2 GPU 驻留 `H` 复用
1. **Whole-Actor Single CUDA Graph + 槽位常驻 GPU History + Ping-Pong 双缓冲（`perf-063`）**：Actor 预分配 `[concurrency, layers, slots, width]` 槽位常驻 GPU History 状态池；新增定长分桶 Triton 加权 `embedding_bag`；将 `History + EntityEncoder + SceneEncoder + 8 层 TransformerStack + final_norm + ActionHead + sample_roots` 整条根前向收进单张静态分桶 CUDA Graph，消除 `static_tokens.copy_()`、`static_output.clone()`、独立 H2D 与 `CUDACachingAllocator` 锁争用；配合 Ping-Pong A/B 双缓冲锁页 Slab 实现 `1 H2D → 1 Graph Replay → 1 D2H`。
2. **主线 B2：Actor GPU 驻留 `H` 复用给 Learner Critic（`perf-064`）**：Actor 整图出口将已归一化的 `context_packed` 可见切片（`summary + visible_entities`，每轮 ~108 MB BF16 或 ~216 MB FP32）直接 D2D 写入预分配 GPU 环形缓冲；Learner Critic 按步索引直接消费该 `H`（保留 `room_hidden_batch` 隐藏房间编码，并保留离线/单测与 `debug_validation` 下的重算对照路径）。

### 第 3 轮（Phase 3：`perf-065`、`perf-066`）— Learner 深度融合与高显存吃满
1. **单遍合并 Critic + 物理合并 QKV/FFN 与轮级 BF16 计算副本（`perf-065`）**：`updateEpochs == 1` 时合并 Critic Pass 1/2 为单遍前向 + 读回算 `td_targets` + 立即反传释放（零数学变化）；物理合并注意力 QKV 为单张 `(3W, W)`（Muon `step()` 按 3 个 `(W, W)` 视图独立做 Newton-Schulz，数学等价）并维护轮级 BF16 计算权重副本 + FP32 优化器主副本，消除微批内 146 次 FP32↔BF16 cast 与 67 次 `cat`。
2. **融合内核、Varlen 注意力升级与高显存预算扩容（`perf-066`）**：新增可反传 Triton 融合 `Residual Add (FP32) + RMSNorm -> (fp32_residual, bf16_norm)` 与融合 `_PCGradSplit.backward`（保留逻辑 `pcgrad_stops`）；实测评估并接入 PyTorch 2.15 原生 Varlen FlashAttention / cuDNN SDPA 或 SM89 调优 Triton 注意力（融合反向 `delta`）；按设备实际显存校准 CUDA 默认 `trainingMemoryBudgetMiB`（如 L4 15–16 GiB）并放宽物理合批上限至 2–4 策略微批、单 History cohort。

### 第 4 轮（Phase 4：`perf-067`、`perf-068`）— 可选优化开关与中程收敛对照（B1 + B3）
1. **可选流式组池开关（`perf-067`）**：将行为策略版本与滞后校验下沉至 Group 粒度（同组 4 局严格同策略版本，保证组内 RLOO 优势公平；仅 `lag == 0` 组做严格行为 logP 审计）；在 Rust Rollout Engine 中新增 `rolloutSchedule: "round" | "streaming"` 配置开关（先默认 `"round"`），`streaming` 保持每次 16 组更新（不缩减为 4 组），槽位组完即补开并内置 `lag == maxPolicyLag` 旧组软栅栏（保证零丢局、零长度偏差），支持 `maxPolicyLag = 1` 与 `2`。
2. **B1/B2/B3 端到端与中程收敛对照验收（`perf-068`）**：在 L4 上同机对照 `round` vs `streaming`（`lag=1/2`）与 B3 规模档位（如 `16×4` vs `24×4`/`32×4`），并执行 50–80 轮中程训练对照核验 B2 与 B1 下的 `critic_explained_variance`、loss 与进展曲线，收敛最终默认配置。

## 调用场景

1. **US-1（原生高吞吐采集与零对象抖动）**：作为在线训练执行器，我希望 Rust 原生 Rollout Engine 直接推进对局、计算场景布局并零拷贝写入锁页 Slab，彻底消除事件循环阻塞与 CPython 3.14t 百万对象析构停顿。
2. **US-2（单图低发射 Actor 与跨流零抢占）**：作为 CUDA Actor，我希望整条根前向在单张静态 CUDA Graph 上以高优先级 Stream 和 Ping-Pong 双缓冲重放，并将可见表征 `H` 零开销留驻 GPU 供 Critic 复用。
3. **US-3（低发射高利用率 Learner）**：作为 RLOO Learner，我希望在 L4 23 GiB 显存上以单遍 Critic、轮级 BF16 权重、合并 QKV/FFN、融合 Residual/RMSNorm/PCGrad 与 2–4 个大微批完成每轮更新，使 GPU 活动率显著抬升。
4. **US-4（可选流式去尾局与规模档位）**：作为训练研究者，我希望通过配置开关自由切换 `round` / `streaming`（`lag=1/2`）与轮规模档位，在不丢弃长局的前提下消除轮末尾局并对照收敛等价性。
5. **US-5（跨后端与算法不变式）**：作为项目维护者，我希望全部改造保持 RLOO/PPO/HL-Gauss/PCGrad 逻辑边界、原子回滚、行为审计（`lag == 0`）、Metal 完整训练/评估与检查点恢复能力。

## 实现决策

- **算法与数值不变式**：
  - 整局 RLOO、PPO 裁剪（`ppoClipEpsilon`）、分域熵正则、双时间尺度 HL-Gauss Critic、非对称 PCGrad 逻辑边界（`pcgrad_stops`）、EMA 场景教师更新频率、Moonlight Muon（Q/K/V 各自独立 5 步 Newton-Schulz）+ Companion AdamW、非有限更新原子回滚均保持原义。
  - **B2 语义边界**：Lag 0 下复用 Actor `context_packed` 切片与重算 `H` 数学严格等价；Lag 1 下 Critic 消费 `H(\theta_{t-1})`（与行为策略同版本），Critic 自身 3 层参数与 HistoryEncoder 仍用最新 $\theta_t$ 训练，且保留离线/调试重算对照路径。
  - **B1 语义边界**：同组 4 局严格使用同一策略版本；`streaming` 模式必须通过 `lag == maxPolicyLag` 旧组软栅栏保证零丢局、零长度偏差；不取消 16 组更新（不降为 4 组）。
- **契约与兼容策略**：遵循 [AGENTS.md](../AGENTS.md#开发阶段的兼容策略)，物理合并 QKV/FFN 权重与新 Rust Slab ABI 直接采用现行契约，同步更新检查点读写、调用方与测试，不保留旧布局兼容分支。
- **跨后端隔离**：Rust `RoundArena` 与 Slab 输出设备无关主机数组，CPU/Metal/CUDA 共用；Whole-Actor CUDA Graph、高优先级 CUDA Stream 与 Triton/cuDNN 融合核隔离在 CUDA 设备分支内，Metal 保持完整训练、评估与检查点恢复回归。
- **默认值收敛**：每轮经 L4 正式多种子基准验证有效的线程配比、显存预算、融合上限或开关，须同步更新代码默认值并补对应单元测试。

## 测试与验收

### 公共验证入口
- Rust 原生测试与构建：`python3 vendor/spire-sim/tools/build_campaign.py --offline --test` 及 release 重建
- 本地静态与单测：`uv run --project . --locked ruff check`、`uv run --project . --locked ty check`、`uv run --project . --locked python -m pytest -q tests/kernels tests/autospire`
- 本地 Metal 回归与恢复：小模型两进程续训 + 5 角色评估 + `scripts/check_batch_restore.py`
- CUDA L4 专项与端到端基准（无探针、20M BF16、16×4、3 预热 + 6 计量 + 1 排空、Lag 0/1 各 ≥ 3 独立种子）：`scripts/bench_gpu.py online`、`scripts/bench_gpu.py learner --fusion --sync-stages`、`scripts/bench_root.py`

### 验收清单（端到端主指标为硬门禁，局部子指标为诊断参考）

[第 1 轮实测报告](../reports/native-rollout-round1-20261214.md) · [逐轮摘要](../reports/native-rollout-round1-20261214.json)。2026-12-14 已通过 perf-061。perf-062 最终版 Lag 1 / Lag 0 为 803.0 / 607.5 决策/s，未过硬门槛，10 轮 RSS 稳定性与 Arena 实际释放耗时也未证实。Metal 恢复通过，L4 已释放并核实无活动会话。

- [x] **US-1 / `perf-061`**：Rust 场景布局、边编译、动作路由与紧凑历史 CSR 与 Python 参考逐字段零误差对拍通过（覆盖 6 角色、战斗/非战斗/地图/多选/强制步）；事件循环移除同步 `NativeFrame` 解码；Actor 启用高优先级 CUDA Stream（`priority=-1`）；`_schedule` 消除宽 1 瞬发坍缩；`ColumnTransfer` 拼接移出 GPU 线程；本地静态检查、Rust 与 Python 单测全通过。
- [ ] **US-1 / `perf-062`**：Rust 原生 Rollout Engine、`RoundArena` 与 Direct-to-Pinned-Slab 落地并接入 Actor 与 Learner；`_plan_recipe_update` 向量化；轮末非关键 JSON 异步落盘；L4 无探针多种子验收达成 **Lag 1 有效提交 ≥ 1,400 决策/s**（冲刺 1,800+）、**Lag 0 ≥ 900 决策/s**，零失败/重试/递归异常，RSS 稳定；Metal 回归与恢复通过；产出 `reports/native-rollout-round1-20261214.md` 与 `.json`。
- [ ] **US-2 / `perf-063`**：槽位常驻 GPU History 池 + 定长 Triton `embedding_bag` + Whole-Actor Single CUDA Graph + Ping-Pong 双缓冲落地；固定根批动作完全一致、最大 logP 误差 ≤ 0.005；Metal/CPU 参考路径完整通过。
- [ ] **US-2 / `perf-064`**：主线接入 Actor GPU 驻留 `H` 缓冲供 Critic 直接复用（含隐藏房间编码与调试重算回退）；L4 无探针多种子验收达成 **Lag 1 有效提交 ≥ 2,200 决策/s**（冲刺 2,800+），Lag 0 `H` 数值严格等价、Lag 1 `critic_explained_variance` 正常；诊断参考 `bench_root.py` 热态整批 ≤ 2.5 ms；Metal 回归与恢复通过；产出 `reports/native-rollout-round2-20261214.md` 与 `.json`。
- [ ] **US-3 / `perf-065`**：`updateEpochs == 1` 合并 Critic 单遍前向反传（零数学误差）；物理合并 QKV `(3W, W)`（保持 Muon 分矩阵 NS5 等价）与轮级 BF16 计算权重副本 + FP32 优化器主副本；检查点与单测同步更新通过。
- [ ] **US-3 / `perf-066`**：Triton 融合 `Residual+RMSNorm` 与 `_PCGradSplit.backward`、Varlen 注意力升级/调优及高显存预算（L4 15–16 GiB）微批扩容落地；L4 无探针多种子验收达成 **Lag 1 有效提交 ≥ 3,200 决策/s**（冲刺 4,000+）、固定 Learner 回放 ≤ 1.0 s；裁剪前梯度相对差 ≤ 0.05%、余弦 ≥ 0.99999；行为审计与 Metal 恢复全通过；产出 `reports/native-rollout-round3-20261214.md` 与 `.json`。
[第 4 轮报告](../reports/native-rollout-round4-20261214.md) · [本地与 L4 逐轮证据](../reports/native-rollout-round4-20261214.json)。重新授权后完成 CUDA 专项、15 个短程点及三档 50 轮对照。L4 固定开局推荐 16×4 streaming/2，通用默认保留 round。短程最高 1,863.0 决策/s，未达目标，前置工单仍未关闭。

- [x] **US-4 / `perf-067`**：策略版本与滞后校验下沉至 Group 粒度；Rust Rollout Engine 新增可选开关 `rolloutSchedule: "round" | "streaming"` 及 `lag == maxPolicyLag` 旧组软栅栏（零丢局、零长度偏差），支持 `maxPolicyLag = 1` 与 `2`，单测覆盖全通过。
- [ ] **US-4 & US-5 / `perf-068`**：L4 同机对照 `round` vs `streaming`（`lag=1/2`）与 B3 规模档位（`16×4` vs `24×4`/`32×4`），并完成 50–80 轮中程收敛对照（核对 `critic_explained_variance`、loss、progress）；收敛经验证默认配置，确认零活动云端会话，产出 `reports/native-rollout-round4-20261214.md` 与 `.json`。

## 范围之外

- **FP8 线性层（B4-FP8）**：当前 20M 模型 `width=256` 矩阵偏小，FP8 收益受限于 scale 与发射开销，留作 Phase 4 宽模型（53M/80M，`width >= 384/512`）的可选扩展。
- 不引入多机分布式训练；不缩小单次更新组数（保持 ≥ 16 组，不降为 4 组）。

## 补充说明

- **实施就绪状态**：全部 8 张工单（`perf-061` ~ `perf-068`）已就绪，按 Round 1 → Round 4 顺序经 `/codex-loop` 逐轮实现、实机验收与主代理审查收敛。
- **远端资源约束**：用户已授权每轮使用单台计费 Colab L4 额度进行同机多种子对照验收；每轮结束必须停止云端实例并执行 `colab sessions` 核实无活动会话。未获提交授权前保留工作区改动供审阅。
