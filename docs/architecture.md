# AutoSpire 系统架构

AutoSpire 面向 *Slay the Spire 2*（**v0.115.0**，含 6 角色与 330 项真实怪物招式词表）构建端到端在线强化学习与离线软标签预热系统。现行 **V8** 主线以进程内 Rust 模拟器 [`vendor/spire-sim`](../vendor/spire-sim) 作为训练、预热重放与评估引擎，在 Rust 侧将公开与特权状态直接编译为定宽矩形张量，通过零拷贝 PyO3 边界与 4-lane 非超订流水线驱动 PyTorch CUDA BF16 Fail-Fast 单栈训练；CPU 路径仅保留最小单测与实机 `autospire play` 推理；原版 `sts2.dll` 仅在本地目录导出、同种子对拍与实机观战时由轻量 C# 桥接 [`tools/sts2-bridge`](../tools/sts2-bridge/README.md) 接入。

相关文档：[训练指南](training-guide.md) · [关键问题与教训](lessons-learned.md) · [ADR-0001 引擎与桥接](adr/0001-rust-sim-and-thin-csharp-bridge.md) · [ADR-0002 无状态配方策略](adr/0002-stateless-markov-recipe-policy.md) · [ADR-0007 牌堆与运行记忆](adr/0007-direct-pile-groups.md) · [ADR-0008 V6 统一 RL](adr/0008-v6-from-scratch-rl.md) · [ADR-0009 V7 双时间尺度 RL](adr/0009-v7-dual-timescale-rl-and-plateau-escape.md) · [ADR-0010 V8 定宽规整化架构](adr/0010-v8-structured-fixed-width-architecture.md)

## 1. 端到端系统数据流

```mermaid
flowchart LR
    subgraph Train["主线训练与评估 (CUDA BF16 Fail-Fast 单栈)"]
        SIM["Rust spire-sim (v0.115.0)"]
        SSOT["PyO3 py_ext (零拷贝帧借用 + V8 定宽 32+32 & Critic 打包)"]
        ACTOR["Actor Lane (BF16 CUDA Graph 采样 + 异步攒批双头 Critic 估值)"]
        LEARNER["Learner Lane (Lag-1 / 连续流式解耦 PPO · Moonlight Muon + AdamW)"]
        HOST["Host Pool (物化 / 双时间尺度 SMDP GAE / 单 Pinned Slab 打包)"]
        HK["Housekeeper (RoundArena 回收 + 指标落盘)"]
        SIM <-->|"批量推进 / 定宽张量 / 候选序号"| SSOT
        SSOT -->|"零拷贝 int32 / float 视图"| ACTOR
        ACTOR -->|"整轮轨迹 + logP + 微观/宏观估值"| HOST
        HOST -->|"单次 Pinned Slab H2D"| LEARNER
        LEARNER -->|"刷新 Actor + 2 层 Critic 权重 + owner_tag_perm"| ACTOR
        LEARNER --> HK
    end

    subgraph Bootstrap["离线预热 (Actor 蒸馏 + Critic 预热)"]
        CORPUS["autospire-bootstrap-v2 语料"]
        BS["autospire bootstrap (Rust 重放 + 动作分布 Forward-KL + Critic 监督)"]
        CORPUS --> BS
    end

    subgraph Ops["持久化与观测"]
        S3["本地检查点 / S3 镜像 (autospire-checkpoint-v10 + ema_model.pt)"]
        DASH["Web Dashboard (events.jsonl + ECharts)"]
        LEARNER --> S3
        BS -->|"--init-from 热启"| S3
        HK --> DASH
    end

    subgraph Live["原版对拍与实机观战 (可选)"]
        BRIDGE["C# tools/sts2-bridge (sts2.dll v0.115.0)"]
        PLAY["autospire play (纯公开策略 HTTP 推理与 Top-K 观战)"]
        BRIDGE <-->|"Canonical JSON / JSONL"| PLAY
        S3 -->|"加载检查点"| PLAY
    end
```

## 2. Rust SSOT、定宽规整化打包与零拷贝帧借用

训练、离线预热重放与评估主线彻底脱离 `.NET 9` 与 `sts2.dll`，采用“控制面声明式编译 + 数据面零拷贝 PyO3”双平面契约：

- **单一权威信息源（SSOT）**：Rust [`schema/`](../vendor/spire-sim/spire_native/src/training/schema/mod.rs) 统一维护场景区块、角色/关系枚举、叶子折叠、卡牌分组与运行记忆配方，编译期绑定至 `V8RoleMap` 与帧编码器；[`training_vocabulary.py`](../src/autospire/engine/training_vocabulary.py) 合并原生注册表、公开模板、版本快照与 [`v115-mechanisms.json`](../data/static/v115-mechanisms.json)，启动时经 `install_recipe_vocabulary` 一次性下发至 Rust 并预编译 `(monster_class, state_symbol) -> u32` 招式查找表。
- **V8 定宽矩形张量编译（[`v8_pack.rs`](../vendor/spire-sim/spire_native/src/training/v8_pack.rs) & [`critic_pack.rs`](../vendor/spire-sim/spire_native/src/training/critic_pack.rs)）**：
  - **Token 特征定宽 `32 + 32`**：每个主干 Token 编译为 `V8_CAT_SLOTS = 32`（离散符号 ID，`0` 为 padding）与 `V8_NUM_SLOTS = 32`（数值符号 ID + 权重），跳过零值默认 `PlayerCombatCounters` 以零截断对齐 CUDA Warp 宽度；
  - **叶折叠前移 Rust & 移除 `TargetDamage` preview 发射**：`Effect` / `Intent` / `Parameter` 叶节点在打包期直接并入父 Token 的 `cat/num` 槽，彻底移除 Python 端 `SceneEncoder` GNN；`Frame` 不再发射 V8 已忽略的 `TargetDamage` preview 实体/边与 `target_preview` 操作数（保留词表符号 `"preview"` 以保现有检查点字节兼容），伤害预览由 `PlayCardConsequence` 稠密标量直接承载；
  - **4 槽归属绑定与零 Token 公开观察增强**：`PreviousIntent` 扩至最近 3 回合并升格为 `OWNER_BIND_KINDS` 经 `V8_TAG_SLOTS = 4`（`owner_tags / owner_slots / owner_pos`）直接绑定敌人节点；`map_summary` 增补下一跳房型标记与距最近火堆/精英跳数（含 WingedBoots），`run_memory` 原地记录本幕已遇精英与 `last_elite`；
  - **定宽矩形动作与特权隐藏地图**：候选动作打包为 `[B, K_max]`（含 `action_ops`、`action_groups`、`action_refs [B, K_max, 3]` 与 `action_scalars [B, K_max, 15]`，组上限 `12`）；Critic 的 `hidden_map_v8` 同步定宽 `32+32`；
  - **模块化 PyO3 与 Python 打包边界**：Rust [`py_ext/`](../vendor/spire-sim/spire_native/src/py_ext/mod.rs) 拆分为 `frame` / `rollout` / `v8` / `critic` / `vocab` / `numpy_borrow`，Python 侧由 [`v8_packing.py`](../src/autospire/representation/v8_packing.py) 与 [`critic_packing.py`](../src/autospire/representation/critic_packing.py) 对接，[`rollout.py`](../src/autospire/engine/rollout.py) 的 `RoundArena` 持有整轮帧生命周期；常规战斗步 `next_turn_draw_count` 零 `CombatState::clone()`，地图动静拆分按 `map_identity` 缓存反向 DP，`sim_destroy` 在锁外异步回收。
- **确定性与单栈 Fail-Fast**：默认采用 `standard_unlocked` 与精确 RNG 模式 `exact`（`native_v1`），单候选强制步由 Rust 自动推进；CUDA 训练强制 **BF16 + 自由线程 + Pinned Slab + 融合算子单栈**，缺失必需前提时 Fail-Fast 抛错，严禁静默降级。`AUTOSPIRE_RUST_FRAME_MIB` 默认自适应为 `min(16384, max(2048, 物理内存/4))` MiB。

## 3. V8 规整化模型结构与无状态马尔可夫表示

```mermaid
flowchart TD
    IN["V8 定宽矩形公开输入<br/>(cat/num 32+32 · owner 4-slot · actions [B, K_max])"] --> ENC["StructuredTokenEncoder<br/>(structured_token_bag + ReLU² 实体 FFN + fused_owner_tag_tail + scene_summary_embed)"]
    ENC --> TRUNK["Scene Transformer (12 层 · D512 · 8 头)<br/>32×32 PackedSceneAttention + 全 12 层角色 MoE (ReLU² 2-Matrix FFN)"]
    TRUNK --> ACT["稠密分层 ActionHead ([B, K_max])<br/>fused_action_refs + 2 层 DenseActionAttention (SDPA) + 掩码 bmm 分组池化 + Scene FiLM"]
    ACT --> JOINT["组内去中心化分场景 Softcap → 类别概率 × 类内条件概率<br/>(sample_dense_actions FP64 CDF)"]
    TRUNK -->|"按 trunkGradScale=0.2 缩放梯度"| CRIT["2 层 Cross-Attention 特权 Critic + 1 层 Readout"]
    PRIV["训练专用特权信息<br/>(含 32+32 hidden_map_v8)"] --> CRIT
    CRIT --> HEADS["4 读出头：微观 128-bin HL-Gauss · 宏观 128-bin HL-Gauss · win BCE · hp SmoothL1"]
```

- **无状态马尔可夫公开表示与[卡牌分组/运行记忆](adr/0007-direct-pile-groups.md)**：跨房公开运行态、全幕反向 DP `map_summary`、4 类 `scene_kind` 与确定性动作后果（`PlayCardConsequence` / `EndTurnConsequence`）直接随每步发布，策略零跨步递归状态。战斗中抽/弃/消耗堆卡牌分组直接进入主干（隐藏永久牌组、地图节点与 `run_memory`）；非战斗保留永久牌组、按 `noncombatMapDepth`（默认 `5`）截断前方地图深度与至多 4 行 `run_memory`。
- **[`StructuredTokenEncoder`](../src/autospire/torch_model/token_encoder.py)**：取代旧 CSR `DualEmbeddingBag` 与 `SceneEncoder` GNN。通过单核 `structured_token_bag` 对定宽 `32+32` 槽做 FP32 加权累加，经离散/数值双支 RMSNorm、无偏置 2 矩阵 `ReLU²` 实体 FFN、零原子加的 4 槽 `fused_owner_tag_tail` 关系绑定（每权重代置换 `owner_tag_perm`）以及按场景 CLS 摘要嵌入 `scene_summary_embed` 输出主干序列。
- **12 层全角色专家 MoE 主干（无 `sceneExperts`）**：默认模型 [`scene-l12-d512-v8.yaml`](../configs/models/scene-l12-d512-v8.yaml) 采用 `L12 · D512 · H8`（每头宽 `64`），全 12 层 `[A-L]` 配置 `StaticMoEBranch` 6 角色专家（`sharedWidth = 1024 + expertWidth = 1024`，每层激活 FFN 宽 `2048`），统一采用无偏置 2 矩阵 `ReLU²` FFN 与 32×32 分块 Triton `PackedSceneAttention`；彻底移除 `sceneExperts` 与 `_ScenePermPlan`，不含词表已知参数 `117.4M`（活跃 `54.5M`），含完整词表约 `120.1M`（活跃 `57.2M`）。
- **稠密分层 [`ActionHead`](../src/autospire/torch_model/action_head.py)**：直接在 `[B, K_max]` 矩形布局上通过 `fused_action_refs` 聚合 `[source, target, map_node]` 上下文与 15 维动作标量，经 2 层 `DenseActionAttention`（标准 `F.scaled_dot_product_attention` + QK-Norm）、`[B, G_max, K_max]` 掩码 softmax + `torch.bmm` 组池化、组间注意力与 Scene FiLM 调制，在组间与组内分别执行去中心化分场景 Softcap（默认 `combat=14.0`、`card_select=8.0`、`map=10.0`、`meta=10.0`、`group=10.0`），输出完整联合对数概率并由 `sample_dense_actions` 执行 FP64 CDF 采样。
- **2 层 Cross-Attention 双时间尺度 HL-Gauss [`CriticHead`](../src/autospire/torch_model/critic.py)**：Layer 0 仅以特权行（query + availability + private records）跨注意力查询 `[private + public]` 键值，免去对已编码公开主干 Token 重复做自注意力与 FFN；显式条件化角色、场景、连续/离散进阶（含零初始化 `(character, ascension)` 残差）与幕，经 1 层 readout MLP 输出 4 个头：微观 128-bin HL-Gauss 价值头、宏观战略 128-bin HL-Gauss 价值头（默认 `[-0.5, 9.5]`，`σ = 0.75·Δbin`）、终局胜率 BCE 辅助头与战斗结束血量 SmoothL1 辅助头。共享公开主干接收的 Critic 梯度经自定义 autograd 缩放器乘以 `trunkGradScale`（默认 `0.2`，设为 `0` 或 `stopGradient: true` 时阻断）。

## 4. 4-Lane 非超订并发、连续流式采集与有界 Policy Lag

系统在 [`host_workers.py`](../src/autospire/host_workers.py) 中按容器 cgroup 配额与宿主核心数计算无超订线程预算（`cpus >= 4` 时满足 `rust + host + 2 <= cpus`）：

| Lane | 线程 / 池 | 职责 | 预算规则 |
| --- | --- | --- | --- |
| **GPU Actor** | `autospire-torch`（CUDA 流优先级 `-1`） | BF16 CUDA Graph 解耦桶采样，回传动作后在独立 CUDA 流异步攒批计算双头 Critic 估值 | 固定 1 线程 |
| **GPU Learner** | `autospire-learner`（CUDA 流优先级 `0`） | 零 Phase A，执行近端策略 $\nu$ 评估与按 `(private, character, scene)` 聚簇的联合前反向、Moonlight Muon + AdamW 更新 | 固定 1 线程 |
| **Rust 推进池** | `workers.rust` | 批量开局、规则推进、强制链结算、V8 定宽打包与单通 Critic 私有打包 | `min(24, max(1, cpus - host - 2))` |
| **共享主机池** | `autospire-host`（`workers.host`） | 采集物化、终局汇总、单次列式 `CreditStepArrays` 信用分配与单 Pinned Slab 预取 | `min(4, max(2, cpus // 3))` |
| **后台维护** | `autospire-housekeeper` | `RoundArena` 分片轨迹回收与指标/事件顺序落盘 | 固定 1 低负载线程 |

[`online.py`](../src/autospire/training/online.py) 通过 `asyncPipelineLag` 统一编排三种同步/异步模式：
- **`asyncPipelineLag = 0`**：严格同策略同步采集与更新；
- **`asyncPipelineLag = 1`**（[`ppo-256x1-g4-v8.yaml`](../configs/training/ppo-256x1-g4-v8.yaml) 默认）：双缓冲流水线，`Capture(r+1)` 与 `Update(r)` 并发执行，`finalize_capture(r)` 后台重叠，每轮汇合后原地刷新 Actor + 2 层 Critic 权重与 `owner_tag_perm`；
- **`asyncPipelineLag >= 2`**（高并发流式档位 [`ppo-512x1-g4-v8.yaml`](../configs/training/ppo-512x1-g4-v8.yaml) 设为 `6`，要求 `groupSize == 1`）：启用 [`StreamingRolloutPool`](../src/autospire/rollouts/streaming_pool.py) 消除轮次长尾屏障。持久 Rust 池在任一局终局后立即回收槽位并拉起新局，每步记录采样 `WeightEpoch`（`policy_id`、`optimizer_updates`、`owner_tag_perm`），对超过最大 lag 的陈旧轨迹做有界驱逐并通过完成队列背压节流，评估轮前排空并强制 `identity_perm`。

## 5. 双时间尺度信用分配、解耦异步 PPO、FDR 与分角色课程

V8 完整继承 [ADR-0009](adr/0009-v7-dual-timescale-rl-and-plateau-escape.md) 的强化学习算法并默认采用独立种子 `groupSize = 1`（[`ppo-256x1-g4-v8.yaml`](../configs/training/ppo-256x1-g4-v8.yaml) 为 `256 × 1`，[`ppo-512x1-g4-v8.yaml`](../configs/training/ppo-512x1-g4-v8.yaml) 为 `512 × 1`）：

- **双时间尺度 SMDP GAE 与双尺度差异化奖励**：
  - 微观战斗链保持**跨战斗不截断连续 GAE**（$\gamma=1.0, \lambda=0.99$，使用微观 HL-Gauss 价值头）；非战斗战略节点子序列单独计算**宏观 SMDP GAE**（$\lambda_M=0.97$，混入 `strategicMonteCarloMix = 0.15`，使用宏观战略 HL-Gauss 价值头），优势按域稳健标准化（`advantageStdFloor = 0.1`）。
  - 主线奖励以通关为主导（`victoryReward = 8.00`，辅以双尺度温和里程碑进度 `progressScale = 0.5` / `macroProgressScale = 0.15`；纯胜率接力配置可将 `progressScale` 置 `0.0`，亦支持终止势为 0 的可选保守 PBRS）。
- **解耦异步 PPO（Hilton et al., 2022）与独立 Critic LR**：
  - 显式分离行为策略 $\mu$、本轮冻结近端策略 $\nu$ 与当前策略 $\pi_\theta$：以 $w_t = \operatorname{clip}(\nu/\mu, 0, w_{\max})$（`proximalWeightClip = 2.0`）修正行为滞后，PPO 比率与早停严格基于本轮更新步幅 $D_{\rm update} = D_{\rm KL}(\nu\|\pi_\theta)$，与异步滞后 $D_{\rm lag} = D_{\rm KL}(\mu\|\nu)$ 彻底隔离；触发 `targetKl` 早停时不提交该微批且不污染 KL EMA，同时可在冻结 Actor 后继续以 `critic_trunk_grad = False` 更新 Critic。
  - 默认 `adaptive_kl` 调度器仅按已接受微批的 $D_{\rm update}$ 执行慢升快降 Actor 学习率控制（`512×1` 档位亦可选 `cosine_restarts`）；Critic 保持独立学习率 `criticLearningRate`，不跟随 Actor KL 控制器波动。
- **防死锁正则与失败驱动重启（FDR）**：
  - 配合静态战斗/非战斗熵（`combatEntropyWeight` / `betweenCombatEntropyWeight`），在战略多候选组内施加静态截断对数屏障 `L_tail`（`tailBarrierWeight = 0.005, tailUniformMass = 0.02`）防止低概率选项灭绝；
  - [`FailureBank`](../src/autospire/training/failure_bank.py) 从第三幕败局提取单次消费的败北战开局与三幕入口书签，按 `restartFraction = 0.25` 注入后续同 `(character, ascension)` 补考局。
- **平滑相邻进阶分角色课程与 EMA 评测**：
  - 6 角色统一从 A0 起步并在 Round 0 定级，采用四档精确配额（常规 `55% frontier / 20% previous / 15% preview / 10% retention`，新晋冷却保护 `45/40/5/10`，触发回退保护 `35/55/0/10`）；晋级由留出贪心胜率驱动（常规连续 2 次 `≥ 55%`，或单次 `≥ 85%` 高速级联），取消旧 `minCriticEv` 硬门槛。
  - 维护偏置修正 EMA 阴影权重（`emaDecay = 0.999`）随 `autospire-checkpoint-v10` 持久化为 `ema_model.pt`，训练期留出评测与独立 `autospire eval` 默认优先使用 EMA 权重。

## 6. 算子分派与 BF16 / FP32 / FP64 精度边界

| 计算域 | 精度 | 说明 |
| --- | --- | --- |
| 层间残差、线性投影、角色专家分支、`ReLU²` FFN、Actor 整图与采样期异步 Critic 估值 | **BF16** | CUDA 训练强制 BF16。每次成功更新后从 FP32 主权重刷新计算副本（含外围 `FrozenLinear`），副本不写入存档。 |
| 主权重、优化器状态（Actor 隐藏矩阵 2D/3D Moonlight Muon + 编码器/动作头/Critic `AdamW(foreach=True, fused=False)`）、`structured_token_bag` 累加与梯度、RMSNorm 与注意力内部累加、主干输出、动作 logits、近端 `all_log_probs`、HL-Gauss / BCE / SmoothL1 损失归约 | **FP32** | Actor 与 Critic 分别按 `maxGradNorm = 1.2` 与 `criticMaxGradNorm = 1.5` 裁剪梯度；Critic 回传至主干的梯度额外乘以 `trunkGradScale`。 |
| 动作采样累计分布（CDF） | **FP64** | `sample_dense_actions` 在矩形 `[B, K_max]` 上执行严格 FP64 CDF 与贪心首次最大采样，零主机同步，原生兼容 CUDA Graph。 |

现行 CUDA / Triton 算子栈收敛在 [`nn_ops.py`](../src/kernels/nn_ops.py)、[`token_action_ops.py`](../src/kernels/token_action_ops.py) 与 [`_triton_v8.py`](../src/kernels/_triton_v8.py)：

- **定宽矩形前端与动作核（[`token_action_ops.py`](../src/kernels/token_action_ops.py)）**：`structured_token_bag`（零 CSR 偏移、零 `numeric_mask` 分支，反向大批次按 L2 友好条纹分片降热 ID 原子竞争）、`fused_owner_tag_tail`、`fused_action_refs` 与 `sample_dense_actions`。
- **MoE 与激活分派（[`nn_ops.py`](../src/kernels/nn_ops.py)）**：Learner 侧按设备架构自动分派 3D 角色专家矩阵乘——**SM89（L4）与 SM120（G4 / RTX PRO 6000）**走主机边界切片 `_SlicedMM`，避免 `F.grouped_mm` 的 D2H 同步回退；**SM90 / SM100**走设备端原生 `F.grouped_mm`。Actor CUDA Graph 全架构沿用 Triton 分组 `ReLU²` 投影（保留中间 BF16 舍入对齐）；RMSNorm 按输入/输出 dtype 匹配情况派发 `liger-kernel` 或零额外 DRAM 往返的融合 Triton 核。
- **注意力与静态图桶（[`static_buckets.py`](../src/autospire/torch_model/static_buckets.py)）**：主干自注意力复用 32×32 分块 Triton `PackedSceneAttention`（每头宽 64，静态图重放期在设备端重建分块表）；动作头交互直接使用 PyTorch 标准 `F.scaled_dot_product_attention`；Actor CUDA Graph 按 `(batch, backbone_cap, action_k_cap)` 解耦静态桶覆盖批宽 `4..256`。实测误差与性能边界见[关键问题与教训](lessons-learned.md)。

## 7. 轻量 C# 桥接边界（`tools/sts2-bridge`）

[`tools/sts2-bridge`](../tools/sts2-bridge/README.md) 是零 Protobuf、零 NuGet 依赖的精简 `.NET 9` 工作区，仅承担三项非训练热路径职责：

1. **静态目录导出（`Sts2Bridge.Headless --static-catalog`）**：从原版 `sts2.dll`（`v0.115.0`）提取卡牌、遗物、药水、敌人与招式静态元数据，供 Rust 模拟器与词表核对。
2. **无头同种子对拍（`Sts2Bridge.Headless`）**：通过标准输入/输出 JSONL 协议（`start_run` / `action` / `state` / `quit`）输出与 `spire_native::encode_public_frame` 对齐的规范化公开状态 JSON，验证 Rust 规则引擎与原版一致性（含 `map_summary` 下一跳、本幕已遇精英与敌人近 3 回合公开意图）。
3. **实机观战（`Sts2Bridge.LiveMod`）**：以单次 UTF-8 JSON 缓存（`LiveStateSnapshot`）将 Steam 原版实机对局桥接至 `autospire play`（默认 `http://127.0.0.1:8765`），仅使用公开策略权重（零特权 Critic 输入）实时展示 Top-K 动作概率，支持非阻塞暂停、单步许可令牌推演与同源 CSRF 校验。
