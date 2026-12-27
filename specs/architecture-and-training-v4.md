# AutoSpire V4 架构减法、现代化算子栈与离线 Bootstrap 规格

## 问题陈述

截至 AutoSpire V3（`HEAD = 2be48be6`，`L8·D256·H4`），尽管主干前 7 层与短查询注意力已完成多轮局部优化，但只读代码审计与设计专项审查暴露出以下系统性架构与维护瓶颈：

1. **非常规双轴 MoE 与多层静默降级栈**：全 11 层将 `Shared(256)` 物理复制 6 份拼入角色专家，再叠加正交轴的场景专家，迫使 `layers.py`（1,386 行）维护 4 套平行 FFN 引擎。一旦上游排序或参数透传出现缺口（如 `CriticHead.plan_batch` 键序未按 `(char, scene)` 规范排序、Critic 第 3 层 `readout` 漏传 `scene_perm_plan`/`grouped_meta`），测试全绿却在线上静默跌回 `split + torch.cat` 的 `_mixed_character_ffn`。
2. **4 套完整独立 `ActionHead` 造成严重碎片化与 padding 浪费**：`combat` 占约 75% 而 `map`/`card_select`/`meta` 占比极低，却复制了 4 套完整 `CrossActionAttention + SwiGLU + Scorer`；Actor 侧 `fill_static_action_scene_kinds` 用 `0` 填充尾部导致 55%–80% padding 行跑完 5 个 grouped GEMM，Learner 侧则退化为 4 次顺序循环与低利用率小核启动。
3. **`VisibleRound` + Phase A 的显存与重复计算开销，以及 Lag-1 隐性版本错位**：当前 Phase A 冻结 Critic 估值用双槽数 GB 的 GPU `VisibleRound` 缓存上一轮 `θ_{r-1}` 的 Policy 主干激活，再用最新 `θ_r` 的 Critic 读出（跨版本拼接），且 Critic 锚点扫描、私有批打包、H2D 与 `hidden_map` 编码在 `round_work`、Phase A、Phase B 间重复 2–3 遍。
4. **历史包袱与停用链路拖累性能与代码洁癖**：V3 已关闭后继预测头，但 `SuccessorHead`（420 行）、`PCGrad`、EMA Teacher、`auxiliary` 以及 Rust `Settlement::Proof`（每步构造并排序 `pairs`/`removed`）仍深嵌全栈；V2 只读/教师兼容（3 头 Critic、单域 readout、单 ActionHead、1D `scalar_weight`）与 2,074 行在线双模型 `distill.py` 在热路径制造大量组合分支。
5. **外围算子零散、全量同步阻塞与 Rust 热路径冗余**：`refresh_training_weights` 漏掉 `EntityRecipeEncoder`（每微批整表多次 FP32↔BF16 cast）与 20+ 外围 `FrozenLinear`；生产期每轮在 `optimizer.step()` 后对 ~1,200+ 个参数与优化器状态张量执行 `_all_finite().item()` 阻塞同步；Rust `next_turn_draw_count` 在 ~99.9% 战斗步深拷贝整个 `CombatState`，`CompiledLayout::root` 每步预构建无人消费的 `layout_graph`，`materialize_steps` 产生约 75% 立即丢弃的 PyO3 包装。

## 解决方案

推进允许破坏 V3 checkpoint 权重的 **AutoSpire V4** 架构减法与现代化重构，以单一现行契约替代历史兼容栈：

1. **彻底清除历史兼容与后继链路，改用极简离线软标签 Bootstrap**：
   - 删除全部 V2/V3 跨版本兼容分支、2,074 行在线双模型 `distill.py` 以及全部后继预测链（`SuccessorHead` / `PCGrad` / EMA / `auxiliary` / Rust `Settlement::Proof`）。
   - 在删除旧代码前，先通过极简导出器从现有强模型导出架构无关的 `autospire-bootstrap-v1` 离线软标签语料（`(seed, character, ascension, sim_version)` + 每步 `(chosen_ordinal: u16, log_probs: fp16[K], q_probs: fp16[4])`）；V4 侧提供轻量离线预热入口（目标 ~250–400 行），经 Rust 确定性重放生成 V4 帧并复用主线打包、Forward-KL + 4 头 Critic 软 BCE 与 `commit_gradient_step` 完成热启，随后无缝接力在线 RL。
2. **统一 `StaticMoEBranch`、共享条件化 `ActionHead` 与精简 Critic 读出**：
   - **MoE**：删除 `Shared+Char` 物理拼合、`FrozenFFN`/`FrozenSceneFFN` 双类分裂与 `_mixed_character_ffn` 静默降级；`Shared` 走独立整批 GEMM，角色（6）与场景（4）共用同一套 3D 权重 `[E, ...]` 与单一静态路由引擎（优先基于目标卡实测选用 `torch._grouped_mm` 或统一 L2-hot），并修复 Critic 键序与第 3 层 `readout`。
   - **`ActionHead`**：用 **1 套共享 `CrossActionAttention` + 场景条件调制（Embedding/FiLM）+ 4 路轻量线性输出头** 替换 4 套独立 `ActionHead`，消除 4 路循环、`scene_buckets`、`FrozenSceneActionHeads` 与 `triton_grouped_linear_by_row` padding 浪费。
   - **Critic 读出**：将双域独立 MLP 合并为 **单 MLP + 2 路轻量域输出头（`combat` / `between`）**，保留 4 条件 Boss 头与特权特征契约。
3. **采样期异步攒批算 Critic 估值，彻底消灭 `VisibleRound` 与 Phase A**：
   - Actor 采出公开 `action_ordinal` 后立刻回传 Rust 推进下一步，同时将 `context.detach()` 与当前帧特权列异步攒 4–8 个 Actor 批，直接复用 Learner 同款 Critic 路径算出每步 4 个 float `q1..q4`（实现严格自洽的 `Critic(θ_{r-1}) ∘ Policy(θ_{r-1})` 1-step lag 目标，公开推理路径 `eval`/`play` 零耦合）。
   - 彻底删除 `visible_round.py`（双槽数 GB BF16 显存缓冲与跨流事件同步）以及整个 Phase A GPU 循环（`plan.critic_batches`、`_prefetch_critic`、`_frozen_credit` 推理循环），并将 Critic 锚点扫描与私有打包下沉 Rust 单次完成。
4. **CUDA 单栈 Fail-Fast、外部纯 Triton 库与 Rust/Learner 热路径瘦身**：
   - CUDA 训练强制 **BF16 + Pinned Slab + Fail-Fast**（禁止静默降级），CPU 仅留最小单测与实机 `autospire play` 推理。
   - 保留短序列实测占优的 `PackedSceneAttention` 与 `DualEmbeddingBag`；引入纯 Triton 外部库（如 `liger-kernel`）接管 SwiGLU / RMSNorm / 融合残差，并在 `3.14t + torch 2.15` 实测通过处配合区域 `torch.compile`。
   - 消除 `EntityRecipeEncoder` 与外围 `FrozenLinear` 每微批重复 FP32↔BF16 转换、生产期每步全量 `_all_finite().item()` 阻塞同步、Phase B 主线程同步造报与双 Slab、Rust `next_turn_draw_count` 全量 `CombatState` 克隆、`SectionCache::map` 全图重建、`CompiledLayout::layout_graph` 预构建及 `materialize_steps` ~75% 丢弃包装。

## 调用场景

1. **US-1（架构无关的离线 Bootstrap 语料导出与 V4 预热）**：作为实验者，我希望在删除 V3 代码前能从现存 V3/V2 检查点导出紧凑的 `v0.115.0` 离线软标签语料，随后在全新的 V4 代码库中通过 Rust 确定性重放快速预热策略与 4 头 Critic 并无缝接力在线 RL，从而在彻底移除 2,074 行在线 `distill.py` 与旧模型兼容的同时复用既有训练成果。
2. **US-2（单栈无静默降级的 V4 模型训练与推理）**：作为训练者，我希望 V4 主干与 Critic 使用统一的 `StaticMoEBranch`、共享条件化 `ActionHead` 与精简双域输出头，任何未满足 CUDA BF16 / Pinned Slab / 静态路由契约的情况立即 Fail-Fast 报错而非静默跌回慢路径；实机观战 `autospire play` 与离线评估 `autospire eval` 仅消费公开策略且在 CPU/CUDA 均正常可用。
3. **US-3（零 `VisibleRound`、零 Phase A 的 Lag-1 在线 RL 训练）**：作为训练者，我希望训练采样在回传动作给 Rust 的同时异步攒批产出每步 4 个 float 的 Critic 估值 `q1..q4`，使 Learner 收到轨迹后无需重跑 Phase A 即可直接执行列式 NumPy 信用分配与 Phase B 联合更新，释放显存并消除 `Critic(θ_r) ∘ Policy(θ_{r-1})` 跨版本错位。
4. **US-4（高吞吐 Rust 原生边界与精简 Learner 提交）**：作为性能维护者，我希望 Rust 原生推进不再计算无用的实体连续性 `Proof`、不再在 ~99.9% 战斗步深拷贝 `CombatState`、不再构造无人消费的 `layout_graph` 与丢弃的 FFI 包装；Learner 不再每步全量阻塞校验全部优化器状态张量，Phase B 报告与模型列合并为单次后台 Pinned Slab H2D。
5. **US-5（可复现基准验证与架构文档同步）**：作为维护者，我希望 V4 先完成干净的单栈统一，再通过 `autospire bench online` 与 `nsys` 实测验证所有算子选型与攒批假设，并沉淀 `docs/adr/0005-v4-simplified-architecture.md` 及全仓文档更新。

## 实现决策

- **契约与兼容策略（依据 `AGENTS.md`）**：
  - 允许破坏 V3 checkpoint 权重与格式契约，升级检查点版本至 **`autospire-checkpoint-v6`**（仅支持 V4 4 头 Critic、统一 `StaticMoEBranch`、共享条件化 `ActionHead`、无 `SuccessorHead`）。
  - 彻底移除 V2/V3 历史适配分支、在线 `distill.py` 与后继预测链；旧实验成果仅通过架构无关的 **`autospire-bootstrap-v1`** 离线软标签语料跨代传递。
- **离线 Bootstrap 语料契约（`autospire-bootstrap-v1`）**：
  - 文件/分片元数据包含：`format_version`（`"autospire-bootstrap-v1"`）、`sim_version`（如 `"v0.115.0"`）、`rng_mode`（`"exact"`）、`episodes` 计数与源检查点溯源元数据。
  - 每局记录：`(seed, character, ascension, outcome, cleared_act3_first_boss)` 及按决策步序列存储的 `chosen_ordinal`（`uint16`）、`action_counts`（`uint16`，前缀和定位每步合法动作数 `K`）、扁平化教师全合法动作 `log_probs`（`float16`）与 4 头 `q_probs`（`float16[N, 4]`）。
  - 重放校验：重放时严格校验每步 `len(legal_actions) == K` 且 `chosen_ordinal < K`，不匹配即 Fail-Fast 报错（防止游戏版本漂移静默污染预热）。
- **V4 模型契约（`configs/models/scene-l8-d256-v4.yaml`）**：
  - 保持无状态纯马尔可夫公开表示、Rust SSOT 实长打包、`L8·D256·H4`（`head_dim=64`）、3 层特权 Critic、4 条件 Boss 头与 FP64 动作采样 CDF（承接 [ADR-0002](../docs/adr/0002-stateless-markov-recipe-policy.md)、[ADR-0003](../docs/adr/0003-rloo-combat-gae-and-privileged-critic.md) 与 [ADR-0004](../docs/adr/0004-v3-scene-moe-and-distillation.md)）。
  - **统一 `StaticMoEBranch`**：`Shared` 走独立整批 SwiGLU；角色专家（6）与场景专家（4）共用同一套 3D 权重张量与单一静态路由执行原语（由 `task-056` 实测决定底层用 `torch._grouped_mm` 还是统一 L2-hot）。
  - **共享条件化 `ActionHead`**：1 套共享 `CrossActionAttention` + 场景条件调制（Scene Embedding / FiLM）+ 4 路轻量线性输出头（保留 2D 角色条件标量投影 `scalar_weight[role]` 与 `logitSoftcap`）。
  - **精简 Critic 读出**：3 层 Critic 主干后接 **1 套共享 readout MLP + 2 路轻量域输出头（`combat` / `between`）**，各输出 `6 角色 × 4 条件 Boss 头`。
- **采样期 Critic 估值契约**：
  - 公开与特权严格单向隔离：`SamplingPolicy` 公开前向产出 `context` 与 `action_ordinal`；`eval` / `autospire play` 路径永不读取特权列；仅训练采样在回传动作给 Rust 后，以 `context.detach()` + 当前帧特权列异步攒 4–8 个 Actor 批，复用 Learner 同一套 Critic 前向产出 `q_probs[N, 4]` 随轨迹回传。
  - 离线/单测无采样器路径提供显式 `critic_forward` 补算入口。
- **CUDA Fail-Fast 与算子栈契约**：
  - CUDA 训练路径强制 BF16 + Pinned Slab + 单一融合路径，禁止静默跌回 `_mixed_character_ffn` / 非 Pinned 零散 `to_device` / 非预期 Eager 回退；CPU 路径仅保留最小单测与 `autospire play` 推理。
  - 保留实测占优的 `PackedSceneAttention` 与 `DualEmbeddingBag`；引入纯 Triton 外部库（`liger-kernel`）接管 SwiGLU / RMSNorm / 融合残差，按 `task-056` 在 `CPython 3.14t + torch 2.15` 上的实测结果决定是否叠加区域 `torch.compile`。
- **推进与实测仲裁策略**：
  - 先一次性完成干净的 V4 单栈重构，再在目标 GPU 上运行 `autospire bench online --timeline --nvtx --cpu-profile` 与 `nsys` 定向调优（延续 [lessons-learned.md](../docs/lessons-learned.md) 实测仲裁纪律）。
  - 新建 `docs/adr/0005-v4-simplified-architecture.md` 记录本次演进并与 `ADR-0002` / `ADR-0003` / `ADR-0004` 建立双向关联。

## 测试与验收

公共验证入口：
- Rust 原生构建与测试：`python3 vendor/spire-sim/tools/build_campaign.py --offline && python3 vendor/spire-sim/tools/build_campaign.py --test --offline`
- 静态与类型检查：`uv run --project . --locked ruff check`、`uv run --project . --locked ty check`
- Python 与算子测试：`uv run --project . --locked python -m pytest -q tests/autospire tests/kernels`
- 仪表盘 Worker/UI 测试：`bash deploy/dashboard-worker/sync-ui.sh && node --test deploy/dashboard-worker/test/*.test.mjs`
- 性能基准（GPU 目标机）：`uv run --project . --locked autospire bench online <name> --rounds 8 --warmup 3 --timeline --cpu-profile`

整体验收条件：
- [x] (`task-056`, US-1/US-5) 在删除 V3 代码前落地 `autospire-bootstrap-v1` 软标签导出器并验证与确定性重放的动作数/序号严格一致；完成 `CPython 3.14t + torch 2.15` 下 `liger-kernel`、`torch._grouped_mm` 与区域 `torch.compile` 的可行性实测并记录结论。
- [x] (`task-057`, US-4) Rust 原生引擎移除 `Settlement::Proof`/`pairs`/`removed` 与 `CompiledLayout::layout_graph`，优化 `next_turn_draw_count`（消除常规战斗步 `CombatState` 克隆）、招式 ID 预编译、`SectionCache::map` 动静分离、`materialize_steps` 包装去重与 `sim_destroy` 异步回收，并将 Actor 场景路由预检与 Critic 锚点/私有打包下沉 Rust；Rust 构建与全量单测通过。
- [x] (`task-058`, US-1/US-2) 彻底移除 `successor.py`、`PCGrad`、EMA Teacher、`auxiliary`、`RecipeTargets`、全部 V2 兼容分支与在线 `distill.py`；检查点格式升级至 `autospire-checkpoint-v6`，无遗留死路径。
- [x] (`task-059`, US-2/US-4) 完成算子栈现代化：集成 `liger-kernel`（及实测通过的区域 `torch.compile`）接管 SwiGLU/RMSNorm/残差融合，保留 `PackedSceneAttention` 与 `DualEmbeddingBag`，消除 `EntityRecipeEncoder`（含 `hidden_map`）与外围 `FrozenLinear` 每微批重复 FP32↔BF16 cast、`_gather_scene` 多余 FP32 往返与 `cold_pool_k/v` 双次 GEMM；CUDA 训练强制 BF16 + Pinned Slab + Fail-Fast，CPU 仅保留单测与 `autospire play` 推理。
- [x] (`task-060`, US-2) 落地 V4 模型架构：统一 `StaticMoEBranch`（`Shared` 独立整批 GEMM + 角色/场景共享 3D 静态路由引擎，彻底删除 `_mixed_character_ffn` 并修复 Critic 键序与第 3 层 `readout`）、共享条件化 `ActionHead`（单 `CrossActionAttention` + 场景调制 + 4 路轻量输出头，彻底消除 `fill(0)` padding 浪费）、精简 Critic 单 MLP + 2 路域输出头，并新增 `configs/models/scene-l8-d256-v4.yaml` 与同步 `model-info`/`preview`。
- [x] (`task-061`, US-3) 落地采样期异步攒批 Critic 估值（复用 Learner 同款 Critic，单向只读无特权泄露），彻底删除 `visible_round.py` 与整个 Phase A GPU 循环，实现列式 NumPy 信用分配贯穿与 3 层 Critic 权重快速刷新。
- [x] (`task-062`, US-3/US-4) Phase B 报告张量下沉 `host_executor` 并合并入单次 Pinned Slab H2D，`_actor_groups` 按 `(character, scene)` 聚簇切分，生产期跳过 `_step_and_validate` 全量 `_all_finite().item()` 阻塞同步，Muon 优化器与 `_cpu_snapshot` 适配 3D MoE 权重与连续 pinned D2H，新增默认 `configs/training/rloo-64x4-g4-v4.yaml`。
- [x] (`task-063`, US-1) 落地极简 V4 离线软标签 Bootstrap 预热入口（复用主线打包、Forward-KL + 4 头 Critic 软 BCE 与 `commit_gradient_step`），产出标准 `autospire-checkpoint-v6` 并验证 `--init-from` 无缝接力 V4 在线 RL；同步 `run_metrics` / 控制台 / Dashboard 指标。
- [ ] (`task-064`, US-5) 在目标卡运行 `autospire bench online` / `nsys` 验证吞吐、显存与零静默降级并完成定向调优；新增 `docs/adr/0005-v4-simplified-architecture.md` 并同步 `README.md`、`docs/architecture.md`、`docs/training-guide.md`、`docs/lessons-learned.md`、`GLOSSARY.md`；全仓校验与独立空白上下文 `reviewer` 审查通过。

## 范围之外

- 不在 V4 主线保留任何 V2 或 V3 模型权重读取、转换或在线双模型蒸馏兼容代码（跨代知识复用完全由 `autospire-bootstrap-v1` 离线软标签语料承担）。
- 不保留后继预测头及实体连续性追踪的按需配置开关。
- 不替换主干短序列 `PackedSceneAttention` 为标准 `varlen_attn`。
- 不引入推理期树搜索（MCTS / PIMC）或改动 STS2 `v0.115.0` 游戏规则语义。

## 补充说明

- **实施就绪状态**：**已确认规格（含 4 项实测验证门控假设）**。全部核心架构取舍已通过设计专项审查与 3 轮 `/grill-me` 敲定；以下 4 项待验证假设将在 `task-056`（依赖/算子微基准）与 `task-064`（端到端目标卡剖析）实测定案，不阻塞规格确认与 `task-056`/`task-057` 启动：
  1. `liger-kernel` 在 `CPython 3.14t + torch==2.15.0` 的安装与 CUDA Graph 兼容性，以及区域 `torch.compile` 在 3.14t 下的可用性；
  2. 目标卡上统一 `StaticMoEBranch` 选用 `torch._grouped_mm` vs L2-hot cuBLAS，以及 `Shared` 独立 GEMM 在 Actor 小桶（`B=4..64`）下的延迟；
  3. 采样期异步攒批 Critic 估值（4–8 Actor 批窗口）在 Lag-1 重叠下对 Capture 关键路径的实际影响；
  4. Learner 按 `(character, scene)` 聚簇切批与单 Slab 合并的端到端吞吐收益。
- **任务拆分**：`issues/task-056.md` – `issues/task-064.md`（共 9 张工单，全部归属 `parent: architecture-and-training-v4`，依赖图无环）。
- **操作顺序硬提醒**：在执行 `task-058` 删除 V3/V2 代码之前，须利用 `task-056` 的导出器从目标 V3（或 V2）检查点完成实际离线 Bootstrap 语料导出并妥善存档。
