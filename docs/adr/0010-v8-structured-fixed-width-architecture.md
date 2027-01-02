---
id: ADR-0010
date: 2026-12-31
status: accepted
deciders: [user, antigravity]
supersedes: [ADR-0009]
superseded_by: null
---

# ADR-0010：AutoSpire V8 定宽规整化输入契约、全稠密标准算子栈与单角色齐次 Learner

## 背景与问题诊断

Pure V7（[ADR-0009](0009-v7-dual-timescale-rl-and-plateau-escape.md)）在 RL 算法侧建立了双时间尺度 SMDP GAE、去中心化分场景 Softcap、截断尾屏障与解耦自适应 KL，但在系统吞吐与架构复杂度层面暴露出深层结构性摩擦：

1. **变长稀疏输入导致大量定制微核与内存搬运瓶颈**：
   - `EntityRecipeEncoder` 使用变长 CSR `DualEmbeddingBag` + `numeric_mask` 分支；
   - `SceneEncoder` 作为变长边表 GNN，需要多次 `fold_input` / `scatter_silu` / `owner_scatter_add_inplace`（含 FP32 原子加与重排）；
   - `ActionHead` 以变长压缩数组表示候选动作与操作数，导致 `root_pairs`、`scatter_reduce_`、`index_add_`、定制 `CrossActionAttention`、`searchsorted` 与 `_root_segment_log_softmax` 等十余个定制算子并存；
   - 每局中实测（6 角色 × A0/A10，29,120 个折叠后 Token）：非 Player Token 离散词项 `mean=9.40, p99=20, max=22`、数值词项 `mean=5.54, p99=15, max=17`（Player 仅因 37 个零值默认计数器超限）；归属标签 `mean=1.62, max=3`；每步合法动作数 `mean=5.09, p99=12, max=18`；动作分组数 `mean=1.98, max=4`；每个动作的引用操作数 `max=2`、标量分布在 15 个固定语义槽内。
2. **`sceneExperts` 在 4 场景间制造跨步碎片与全局重排**：
   - `sceneExperts` 需为 4 个场景构建全量 `_ScenePermPlan` 置换/逆置换，并维护 `fused_residual_norm_add2`；
   - 场景条件化本质上只需少量低成本偏置/FiLM，不必为 4 场景付出完整的 MoE 路由与重排成本。
3. **混角色 Learner 微批迫使 `characterExperts` 走低效 `grouped_mm` 路径**：
   - 当 6 角色在 Learner 侧拼接进同一微批时，每层 MoE 需调用多切片 `grouped_mm`；而每轮单角色已有数千决策步，完全具备按角色切分齐次微批、走纯稠密 GEMM 的条件。

---

## 核心决策

### 1. Rust 侧直接编译 V8 定宽矩形张量契约（`v8_pack.rs`）

在 `vendor/spire-sim/spire_native/src/training/v8_pack.rs` 中将所有公开实体、叶折叠、归属标签与合法动作直接编译为定宽矩形张量，由 `PyActorBatch::pack_static_v8_into`（Actor CUDA Graph 静态路径）与 `pack_v8_batch`（Learner / Eager / Live Play 动态路径）共享：

- **Token 特征定宽**：`V8_CAT_SLOTS = 32`（离散符号 ID，`0` 为 padding）、`V8_NUM_SLOTS = 32`（数值符号 ID + 权重），精准对齐 CUDA Warp 宽度；同时在 `rows.rs` 跳过零值默认 `PlayerCombatCounters`（保留 `player_turn_number`、`arrow_capacity`、`available_arrows`），确保所有实体零截断落入 `32+32`。
- **叶折叠前移至 Rust**：非 `TargetDamage` 叶节点（`Effect`、`Intent`、`Parameter`）在 Rust 打包期直接并入父 Token 的 `cat/num` 槽位，实测将进入 Token 编码器 FFN 的行数由均值 `48.72` 降至 `27.69`（约 `-43%`），彻底移除 `SceneEncoder` GNN 模块。
- **`PreviousIntent` 升级为 `OWNER_BIND_KINDS`**：从叶折叠迁入归属绑定，保证无 GNN 时敌人近 3 回合历史意图作为显式 Token 独立保留、零碰撞。
- **4 槽定宽归属绑定**：`V8_TAG_SLOTS = 4`（`owner_tags / owner_slots / owner_pos`），完全覆盖实测 `max=3`，以直接并行查表 + 掩码求和替代 `index_add_` 与 FP32 原子加。
- **按场景 CLS 摘要嵌入**：每个决策的第 0 个 Token 由 `summary_scene_kinds` 查表 `entities.scene_summary_embed` 直接生成，在进入主干前注入场景身份。
- **定宽矩形动作输入**：每个决策的候选动作规整为 `[B, K_max]`，含 `action_ops [B, K_max]`、`action_groups [B, K_max]`（`-1` 为 padding，组上限 `V8_ACTION_MAX_GROUPS = 12`）、`action_refs [B, K_max, 3]`（`[source, target, map_node]`）与 `action_scalars [B, K_max, 15]`（`[row, col, 9×PlayCardConsequence, 4×EndTurnConsequence]`，经 `signed_log1p` 变换）。`encode_public_json`（`autospire play`）同步从 `public_previews` 推导 `actual_damage_to_target` 填入稠密标量槽。
- **Critic 隐藏地图同步定宽化**：`PackedCriticBatchData.hidden_map_v8` 采用同样的 `32+32` 定宽格式，由 `entities.encode_flat` 直接编码。

### 2. 统一 `StructuredTokenEncoder` + 全稠密标准算子 `ActionHead`

- **删除** `EntityRecipeEncoder`（`recipe_embedding.py`）、`SceneEncoder`（`scene_encoder.py`）与 `static_actions.py`。
- **新增** `StructuredTokenEncoder`（`token_encoder.py`）与 2 个极简矩形 Triton 核（`src/kernels/_triton_v8.py` + `src/kernels/v8_ops.py`，现已重命名为 `src/kernels/token_action_ops.py`）：
  1. `structured_token_bag`：单核定宽 `32+32` FP32 累加（零 CSR 偏移、零 `numeric_mask` 分支）；
  2. `sample_dense_actions`：在 `[B, K_max]` 上执行严格 FP64 CDF 与贪心首次最大采样，零主机同步，原生兼容 CUDA Graph。
- **重写** `ActionHead`（`action_head.py`）：
  - 候选交互（2 层 `cross_attn`）与分组交互（`group_attn`）统一使用 `DenseActionAttention` + PyTorch 标准 `F.scaled_dot_product_attention`；
  - 分组池化改用 `[B, G_max, K_max]` 掩码 softmax + 标准 `torch.bmm`；
  - 保留 Pure V7 全部算法语义（分场景组内去中心化 Softcap、标准 `F.log_softmax`、战略组内截断尾屏障 `L_tail` 与诊断指标），彻底消除 `index_add_`、`scatter_reduce_` 与 `searchsorted`。

### 3. 保留 `characterExperts`、彻底移除 `sceneExperts`、Learner 单角色齐次批处理

- **移除 `sceneExperts`**：从 `ModelConfig`、`TransformerLayer`、`TransformerStack`、`optimizing.py` 与预览/仪表盘中彻底删除 `sceneExperts` 及 `_ScenePermPlan` / `fused_residual_norm_add2` 路径；场景差异由 `entities.scene_summary_embed` + `ActionHead` Scene FiLM 承担。
- **保留 32×32 Triton `PackedSceneAttention`**：主干自注意力继续复用已验证比 `varlen_attn` 快 `20.1%` 的 32×32 分块 Triton 注意力。
- **Learner 单角色齐次微批**：`rloo_plan._actor_groups` 在启用 `characterExperts` 时按 `(private, character)` 切分批组，确保每个 Learner 设备微批仅包含单一角色，从而使 `StaticMoEBranch.forward_routed` 在 Learner 侧始终走纯稠密 GEMM `forward_single`（零 `grouped_mm`）。

### 4. 兼容策略与主线预设

- 遵循 `AGENTS.md` 开发期主线契约原则，不保留 V7 旧检查点或旧配置探测分支：
  - 检查点格式升至 `autospire-checkpoint-v10`；
  - 默认模型预设切换为 `configs/models/scene-l12-d512-v8.yaml`（`L12·D512·H8`，`[A-H]` `characterExperts`，`[I-L]` 纯稠密；130.1M 已知参数 / 67.2M 激活参数）与 `configs/training/ppo-256x1-g4-v8.yaml`；
  - 同步提供单角色快速验证纯稠密小模型预设 `configs/models/scene-l8-d256-dense-v8.yaml`（`L8·D256·H4`，13.5M 参数，零 MoE）与 `configs/training/ppo-256x1-fool-fast-v8.yaml`。

---

## 影响与后续验证

- **端到端 CUDA 吞吐待实测**：本机为 Apple Silicon 无 CUDA GPU，已在 CPU 完成全量 Rust 测试（120 项）、全量 Python 单元测试、`ruff`、`ty` 及 CLI 冒烟验证；实际 GPU（Colab G4 / L4 / A100）上的 Actor/Learner 端到端吞吐需通过 `autospire bench online` 与 `autospire bench scale` 实测对比 V7 基线。
- **RL 算法语义完全继承 Pure V7**：ADR-0009 中的双时间尺度 SMDP GAE、纯通关奖励、去中心化分场景 Softcap、截断尾屏障 `L_tail` 与滞后近端策略解耦全部无损保留。
