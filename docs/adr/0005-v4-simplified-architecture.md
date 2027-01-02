---
id: ADR-0005
date: 2026-12-27
status: superseded
deciders: [项目维护者]
supersedes: [ADR-0004]
superseded_by: ADR-0006
---

# AutoSpire V4：架构减法、统一 StaticMoEBranch、采样期异步 Critic 估值与离线软标签 Bootstrap

## 状态

已采纳（V4 主线简化与现代化契约，承接并演进 [ADR-0002](0002-stateless-markov-recipe-policy.md)、[ADR-0003](0003-rloo-combat-gae-and-privileged-critic.md) 与 [ADR-0004](0004-v3-scene-moe-and-distillation.md)；全部核心架构决策与目标卡 L4 实测调优数据已于 `task-064` 验收闭合）。

## 背景与问题

V3（`L8·D256·H4`）完成了轻量化场景 MoE、确定性后果特征、4 头 A10 平稳奖励与双环自适应训练，但只读代码审计与设计专项审查暴露出六个限制吞吐、显存与长期可维护性的系统性瓶颈：

1. **历史兼容、停用后继链与在线双模型蒸馏包袱过重**：V3 已默认关闭后继预测，但 `SuccessorHead`（420 行）、`PCGrad`、EMA Scene Teacher、`auxiliary` 以及 Rust `Settlement::Proof`（每步构造并排序 `pairs`/`removed`）仍深嵌全栈；V2 教师只读兼容（3 头 Critic、单域 readout、单 ActionHead、1D `scalar_weight`）与 2,074 行在线双模型 `distill.py` 在热路径制造大量组合分支。
2. **非常规双轴 MoE 与多层静默降级栈**：全 11 层将 `Shared(256)` 物理复制 6 份拼入角色专家再叠加场景专家，迫使 `layers.py`（1,386 行）维护 `FrozenFFN`/`FrozenSceneFFN` 双类与 4 套平行 FFN 引擎；一旦上游排序或参数透传出现缺口（如 `CriticHead.plan_batch` 键序未按 `(character, scene)` 规范排序、Critic 第 3 层 `readout` 漏传路由元数据），测试全绿却在线上静默跌回 `split + torch.cat` 的 `_mixed_character_ffn`。
3. **4 套完整独立 `ActionHead` 造成严重碎片化与 padding 浪费**：`combat` 占约 75% 而 `map`/`card_select`/`meta` 占比极低，却实例化了 4 套完整 `CrossActionAttention + SwiGLU + Scorer`；Actor 侧尾部填 `0` 导致 55%–80% padding 行跑完 5 个 grouped GEMM，Learner 侧则退化为 4 路顺序循环与低利用率小核启动。
4. **`VisibleRound` + Phase A 的显存开销、重复计算与 Lag-1 跨版本错位**：旧 Lag-1 流水线用双槽数 GB 的 GPU `VisibleRound` 缓存上一轮权重 $\theta_{r-1}$ 算出的 Policy 主干可见行，再在 Phase A 用最新权重 $\theta_r$ 的 Critic 读出（形成跨版本 `Critic(θ_r) ∘ Policy(θ_{r-1})` 错位），且 Critic 锚点扫描、私有批打包、H2D 与 `hidden_map` 编码在多阶段重复 2–3 遍。
5. **外围算子零散、重复数值转换与全量阻塞同步**：`EntityRecipeEncoder` 与 20+ 外围 `FrozenLinear` 在每微批触发多次全表/全权重 FP32↔BF16 cast；Phase B 报告张量在 GPU 主线程同步构造并走非 Pinned 上传；生产期每轮 `optimizer.step()` 后对约 1,200+ 个参数与优化器状态张量执行 `_all_finite().item()` 阻塞同步。
6. **Rust 原生热路径冗余深拷贝与 FFI 包装浪费**：`next_turn_draw_count` 在约 99.9% 战斗步深拷贝整个 `CombatState`；敌招查表每怪每步堆分配格式化字符串；`SectionCache::map` 含动态访问态导致每次切房重建整张幕地图 JSON 与全图 DP；`CompiledLayout::root` 每步预构建无人消费的 `layout_graph`；`materialize_steps` 产出约 75% 立即丢弃的 PyO3 包装。

## 决定

推进允许破坏 V3 checkpoint 权重与格式契约的 **AutoSpire V4** 架构减法与现代化重构，沿用主线单一现行契约原则（见仓库 `AGENTS.md`）：

1. **彻底移除 V2/V3 兼容、后继预测链与在线双模型蒸馏，改用架构无关的离线软标签 Bootstrap**：
   - 删除全部 V2/V3 跨版本兼容分支（3 头 Critic、单域 readout、单 ActionHead、1D `scalar_weight` 等）、2,074 行在线双模型 `distill.py` 以及全栈后继预测链（`SuccessorHead`、`PCGrad`、EMA Scene Teacher、`RecipeTargets`、`auxiliary` 及 Rust `Settlement::Proof` 连续性证明）。
   - 检查点契约升级至 `autospire-checkpoint-v6`，移除旧版本探测与静默适配逻辑。
   - 确立架构无关的离线软标签语料契约 **`autospire-bootstrap-v1`**（头部含 `format_version`、`sim_version`、`rng_mode="exact"` 与源检查点溯源，逐局记录 `(seed, character, ascension, outcome, cleared_act3_first_boss)` 及每步 `chosen_ordinal: u16`、`action_counts: u16`、`log_probs: fp16[K]`、`q_probs: fp16[4]`）。预热入口（`autospire bootstrap`，约 250–400 行）经 Rust `spire-sim` 满核确定性重放生成 V4 原生帧（严格 Fail-Fast 校验 `len(legal_actions) == K` 与 `chosen_ordinal < K`），直接复用主线打包、按 `combatPolicyShare` 均衡的 Forward-KL + 4 头按幕掩码 Critic 软 BCE 与 `commit_gradient_step` 产出标准 `autospire-checkpoint-v6`，再通过 `autospire train --init-from` 无缝接力在线 RL。
   - 删旧前已于 `task-056` 完成离线语料导出、归档与确定性重放验证（来源 `g4-l8-d384-64x4-4096-20261226` `round-8192`，6 角色 A0–A9 共 **`12,000` 局 / `7,271,181` 步 / `126.80 MB` / 50 分片**，已合并归档至 `s3://autospire/bootstrap/v2-r8192-a0a9-12000/`；实测单分片 2 epoch L4 GPU 预热即令 Policy KL 从 `0.7389` 降至 `0.5485`、4 头 Critic BCE 从 `0.4752` 降至 `0.3235`，峰值显存 `7.82 GB`，且 `--init-from` 无缝接力 V4 在线 RL）。

2. **统一 `StaticMoEBranch`：独立 `Shared` 整批 GEMM + 角色与场景共享 3D 静态路由引擎**：
   - 彻底删除 `Shared+Char` 物理拼合（`_fuse_ffn_parameters`）、`FrozenFFN`/`FrozenSceneFFN` 双类分裂与 `_mixed_character_ffn` 静默降级分支。
   - `Shared` FFN 改为独立整批标准 GEMM + SwiGLU；角色专家（6）与场景专家（4）统一抽象为 `StaticMoEBranch(num_experts, width, hidden)`，共用同一套 3D 权重张量 `[E, ...]` 与单一静态路由执行引擎。
   - 依据 `task-056` 在目标卡 L4（SM89、`CPython 3.14.10t` `PYTHON_GIL=0`、`torch==2.15.0+cu132`）的实测微基准：**Learner 训练前反向采用原生 `F.grouped_mm`**（BF16 fwd+bwd 较循环 `torch.mm` 实测加速 **`1.70×–2.02×`**，如 `M=4096, E=6, 256→768` 从 `1.298 ms` 降至 `0.642 ms`、`M=4096, E=4, 256→512` 从 `0.951 ms` 降至 `0.559 ms`，并保证 contiguous `grad_out`）；因 SM89 下 `F.grouped_mm` 在 CUDA Graph 捕获期触发内部 CPU→GPU 拷贝报错，**Actor CUDA Graph 沿用无 CPU 拷贝的 Triton grouped kernel**。
   - 修复 `CriticHead.plan_batch` 键序按 `(character, scene)` 规范排序，使 Critic 全 3 层（含第 3 层 `readout`）与 Actor 主干统一经由 `Shared` + `StaticMoEBranch` 执行，不满足静态路由前提时 Fail-Fast 抛错。

3. **共享条件化 `ActionHead`**：
   - 以 **1 套共享 `CrossActionAttention` + 场景条件调制（Scene Embedding / FiLM）+ 4 路轻量线性输出头**（按 `scene_kind` 查权重/偏置执行 FP32 点积与 `logitSoftcap`）替换 V3 的 4 套完整独立 `ActionHead`。
   - 保留 2D 角色条件标量投影 `scalar_weight[role]` 与 FP64 动作采样 CDF；彻底删除 `scene_buckets`、`FrozenSceneActionHeads`、`triton_grouped_linear_by_row` / `triton_grouped_linear_swiglu_by_row` 与 `fill_static_action_scene_kinds` 尾部填 `0` 引发的 padding GEMM 浪费。

4. **采样期异步攒批 Critic 估值与精简双域 Critic 读出（消灭 `VisibleRound` 与 Phase A）**：
   - 利用原生帧在采样时刻已 100% 持有特权列且待估值步 100% 经过 Actor 采样的事实：训练采样中，公开策略前向产出 `action_ordinal` 后**立即回传 Rust 推进下一步**，同时将 `context.detach()` 与当前帧特权列推送至独立 CUDA 流异步攒批（L4 初始基线为 6 批窗口，G4 调优后默认放大至最多 32 个 Actor 批 / 2048 步、`max_inflight=4`，或轮末排空），直接复用 Learner 同款 V4 Critic 前向一次性算出每步 4 个 float `q1..q4`（16 字节/步）随轨迹回传。
   - 彻底删除 `visible_round.py`（双槽数 GB GPU 缓存与跨流事件同步）以及整个 Phase A GPU 前向循环（`plan.critic_batches`、`_prefetch_critic`、`_frozen_credit`），彻底消除 Lag-1 下 `Critic(θ_r) ∘ Policy(θ_{r-1})` 的跨版本错位，实现严格自洽的 `Critic(θ_{r-1}) ∘ Policy(θ_{r-1})` 1-step lag 目标；同步刷新 3 层 Critic 权重至采样副本，离线/单测路径保留显式 `critic_forward` 补算入口，信用分配全程以列式 NumPy 数组贯穿。
   - 公开与特权维持严格单向隔离：`autospire eval` 与实机 `autospire play` 永不启用 Critic 估值或读取特权列。
   - Critic 读出将 `combat` / `between` 两套独立 readout MLP 合并为 **1 套共享 readout MLP + 2 路轻量域输出头（`combat` / `between`，各输出 `6 角色 × 4 条件 Boss 头`）**，消除混批拆分与 `index_copy`，完整保留 V3 的 4 头 A10 平稳里程碑奖励与严格因果步数自适应 GAE 语义。

5. **CUDA 训练单栈 BF16 + Pinned Slab + Fail-Fast，现代化算子栈与 Learner 热路径去阻塞**：
   - CUDA 训练强制 **BF16 + Pinned Slab + 融合算子单栈**，缺失必需前置条件时立即 Fail-Fast 抛错，严禁静默降级；CPU 路径精简为仅服务最小单测与实机 `autospire play` 推理。
   - 保留短序列实测占优的自研核心算子 `PackedSceneAttention` 与 `DualEmbeddingBag`；引入纯 Triton 外部库 **`liger-kernel`** 接管 SwiGLU、RMSNorm 与融合残差（`task-056` 已在 L4 / `CPython 3.14.10t` / `torch==2.15.0+cu132` 实测通过前反向与 CUDA Graph 捕获），删除被替代的自维护小核，并在实测通过的外围模块辅以区域 `torch.compile`。
   - 消除重复数值转换与零散同步：训练期 `_DualEmbeddingBag` 直接消费 FP32 权重并直出 FP32 梯度、`refresh_training_weights` 覆盖全部外围 `FrozenLinear`、合并 `cold_pool_k/v` 为单次 `[2W, W]` 投影、去除 `_gather_scene` 与 `output_norm` 多余 FP32 往返；Phase B 报告张量下沉 `host_executor` 与 Actor/Critic 列合并为单次 Pinned Slab H2D，`_actor_groups` 按 `(character, scene)` 聚簇切批；生产期将 `_step_and_validate` 的全量参数+优化器状态 `_all_finite().item()` 扫描门控至 `debug_validation=True` 与检查点发布前（保留梯度裁剪阶段有限性检查）；Moonlight Muon 与连续 pinned D2H 检查点快照同步适配 3D MoE 权重。

6. **Rust 原生引擎热路径减法：零克隆 `next_turn_draw_count`、动静地图拆分与单通打包**（已于 `task-057` 完成）：
   - 彻底删除 `Settlement::Proof` / `pairs` / `removed` 与 `Frame`/`View` 列 8/9，以及每步无人消费的 `CompiledLayout::layout_graph` 预构建（诊断接口按需构建）。
   - 特权 Critic 采集先判 `draw.is_empty()` 并重写 `next_turn_draw_count`，常规战斗步（约 99.9%）实现零 `CombatState::clone()` 计算下回合抽牌数（单测全覆盖 `Pocketwatch`、`PaleBlueDot` 等遗物/能力）；词表投影期预编译 `(canonical_monster_class, state_symbol) -> u32` 查找表，消除每怪每步堆字符串拼接。
   - 拆分 `SectionCache::map` 动静状态：幕级不变地图拓扑、反向 DP、`StaticRows` 与 `MapIndex` 按 `map_identity`（及翼靴余数）缓存复用，切房仅差分更新 `current`/`visited` 状态位。
   - 精简 FFI 与打包路径：`materialize_steps` 仅首步返回 `before_*` 并移除冗余 `after_layout`；`take_batch` 将 `sim_destroy` 移出锁交 `"rollout-reclaim"` 异步回收；`pack_static_into` 入口 O(N) 全容量预检并同通写入 `scene_experts` 路由；新增 Rust 单通 Critic 锚点与私有批打包（含帧级 `hidden_map` 缓存与 CSR 直拼），消除 Python/Rust 往返。

## 备选方案与拒绝理由

- **继续保留 V2/V3 兼容分支与在线双模型 `distill.py`**：历史开关在模型、打包、优化器与蒸馏路径形成组合爆炸（仅 `distill.py` 即达 2,074 行），且违背主线只维护单一现行契约的策略；`autospire-bootstrap-v1` 离线软标签语料以 17.4 B/step 的极低体积彻底解耦模型结构，一次导出即可服务 V4 及未来任意架构热启。
- **保留后继预测头及实体连续性追踪的可选开关**：V3 实践已证明无后继头可正常训练且默认关闭；继续保留开关迫使 Rust 每步构建/排序连续性证明、Python 全栈残留死分支与显存回归项，性价比远低于离线 Bootstrap。
- **维持 `Shared+Char` 物理拼合，或在 Actor CUDA Graph 中强行统一使用 `F.grouped_mm`**：物理拼合引入 6 份冗余拷贝与双类 FFN 分裂；SM89 下 `F.grouped_mm` 在 CUDA Graph 捕获期触发内部 CPU→GPU 拷贝报错，故在统一 3D `StaticMoEBranch` 内采用“Learner `F.grouped_mm` + Actor Triton grouped”兼顾训练加速与零拷贝 CUDA Graph。
- **保留 4 套完整独立 `ActionHead` 或按场景拆分独立微批**：4 套独立头在 75%/25% 场景偏斜下造成 55%–80% padding 浪费或 4 路低利用率小核循环；单套共享 `CrossActionAttention` + 场景条件调制 + 4 路轻量输出头在场景表达差异化与密集计算利用率间更均衡。
- **保留 `VisibleRound` 改做 FP8/CPU 卸载，或在 Phase A 重跑 Actor 主干**：卸载与缓存仍无法消除 `Critic(θ_r) ∘ Policy(θ_{r-1})` 跨版本错位与带宽开销，重跑主干则重复 8 层 Actor 计算；采样期异步攒批直接消费 `context.detach()` 并复用同款 Critic，零额外 Actor 前向、严格同版本自洽且彻底消灭 Phase A。
- **用标准算子替换 `PackedSceneAttention`/`DualEmbeddingBag`，或继续自维护全部 SwiGLU/RMSNorm 小核**：短序列下自研 `PackedSceneAttention` 实测显著快于 `varlen_attn`，必须保留；而通用 SwiGLU/RMSNorm/残差融合交由纯 Triton `liger-kernel` 维护能减少自研维护面且已实测兼容 CUDA Graph。
- **在 CUDA 训练路径保留自动 Eager / 非 Pinned 静默降级兜底**：静默降级会让单测全绿而线上吞吐大幅退化（如 V3 Critic 静默跌回 `_mixed_character_ffn`），Fail-Fast 是守住单栈性能不变量的必要约束。

## 影响与约束

- **兼容边界与跨代迁移**：V4 升级检查点格式至 `autospire-checkpoint-v6`，不兼容 V2/V3 权重与旧版 `optimizer.pt`。跨代成果统一通过 `autospire-bootstrap-v1` 离线语料经 `autospire bootstrap` 预热后再以 `autospire train --init-from` 接力在线 RL。
- **配置与观测同步**：新增 V4 模型与训练默认预设（`configs/models/scene-l8-d256-v4.yaml`、`configs/training/rloo-64x4-g4-v4.yaml`）；清理 `run_metrics`、控制台与仪表盘中的后继/PCGrad/旧在线蒸馏指标，接入 V4 RL 与 Bootstrap 预热指标。
- **目标卡端到端实测与调优结论（NVIDIA L4 / SM89 / `CPython 3.14.10t PYTHON_GIL=0` / `torch==2.15.0+cu132`）**：

| 序号 | 实测项 | 验证状态 | 实测结论与选型（`task-056` + `task-064`） |
| --- | --- | --- | --- |
| 1 | `liger-kernel` 与区域 `torch.compile` 端到端表现及 CUDA Graph 兼容性 | 已闭合 | `liger-kernel==0.8.7`（`+ packaging==26.3`）在 L4 / `3.14.10t` 下 RMSNorm（`8192×256` `0.570 ms`）、SwiGLU（`8192×384` `0.370 ms`）前反向与 CUDA Graph 全通；`[M, 2H]` 视图切片经零拷贝 `kernels._triton_cuda.swiglu` 避免 `@ensure_contiguous` 双拷贝；端到端 `v4-l4-verify` 达成 **1,470/1,470 次 CUDA Graph 重放（`0` 次 Eager 回退）**。 |
| 2 | `StaticMoEBranch`（`Shared` 独立 GEMM + 角色/场景 3D 路由）在 Actor 小桶与 Learner 大微批的延迟 | 已闭合 | Learner 侧 `F.grouped_mm` 较循环 `torch.mm` 加速 **`1.70×–2.02×`**（`M=4096, E=6`: `0.642 ms` vs `1.298 ms`）；Actor CUDA Graph 侧采用无 CPU 拷贝的 Triton grouped kernel，L4 实测 `B=4..64`（`T=128..2048`）单层延迟平坦维持在 `shared 0.136–0.150 ms`、`char_moe 0.144–0.171 ms`、`scene_moe 0.141–0.170 ms`（合计 `0.422–0.478 ms/层`），图重放权重原址刷新与重捕获位级误差 `0.0`。 |
| 3 | 采样期异步 Critic 估值对 Lag-1 Capture 关键路径的实际影响 | 已闭合 | 彻底删除 `VisibleRound` 与 Phase A 后，L4 8 轮 `bench online`（6 批窗口基线）稳态 4 轮实测 `capture=17.37s`（`3,317.8 dec/s`）完全隐藏在 `update=20.40s`（`2,825.3 dec/s`）之下，Lag-1 有效重叠率 **`95.1%`**（`interval=21.46s`），CPU 归集+规划仅 `70–135 ms/轮`，零跨版本错位；后续 G4 调优（`c2d9ee77`）进一步将其移至独立 CUDA 流并放大默认攒批窗口至 `32 批 / 2048 步`。 |
| 4 | Learner 按 `(character, scene)` 聚簇切批与 Phase B 单 Pinned Slab 合并后的端到端吞吐与显存峰值 | 已闭合 | L4（`60.6 W`）运行 `scene-l8-d256-v4`（含词表 `36.4M` 总参 / `13.7M` 活跃参；不含词表 `35.1M` / `12.4M`，`64×4=256` 并发）：稳态端到端 **`2,686.3 dec/s`**（轮次峰值 `2,806.3 dec/s`），`window_gpu=83.3%`，峰值分配显存 **`15.92 GiB`**（`vram=17,865 MiB`），进程峰值 RSS **`4.45 GiB`**，2,048/2,048 局正常终局，`0` budget exhausted，`0` Eager 回退，`0` 静默降级；离线 Bootstrap 预热峰值显存仅 `7.82 GB`。 |

- **与既有 ADR 的关系**：
  - 承接 [ADR-0001](0001-rust-sim-and-thin-csharp-bridge.md) 的 Rust 进程内模拟器与零拷贝数据面边界，进一步移除 `Proof`/`layout_graph` 冗余并下沉场景路由与单通 Critic 打包。
  - 承接 [ADR-0002](0002-stateless-markov-recipe-policy.md) 的无状态纯马尔可夫表示、Rust SSOT 场景策略、冷态牌堆池化与 FP64 CDF 采样，但**废除**其中的独立薄后继块（`SuccessorHead`）、EMA 场景目标与主干出口非对称 PCGrad，并将角色 MoE 统一重构为 `StaticMoEBranch`。
  - 承接 [ADR-0003](0003-rloo-combat-gae-and-privileged-critic.md) 的 Route B 分域信用分配、特权 Critic 隔离原则与 Lag-1 流水线，但**废除**双槽 `VisibleRound` 缓存与 Learner Phase A 冻结估值循环，改由采样期异步攒批产出严格同版本的 `Critic(θ_{r-1}) ∘ Policy(θ_{r-1})` 估值。
  - 承接 [ADR-0004](0004-v3-scene-moe-and-distillation.md) 的 `L8·D256·H4` 尺度、确定性 4 场景路由、公开确定性后果特征、4 头 A10 平稳里程碑奖励、严格因果步数自适应 GAE 与双环自适应优化，但**取代**其 `Shared+Char` 物理拼合 MoE、4 套独立 `ActionHead`、双独立 Critic readout MLP、V2 教师只读兼容与在线双模型 `autospire distill`。
