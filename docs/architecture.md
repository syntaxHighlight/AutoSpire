# AutoSpire V4 系统架构

AutoSpire 面向 *Slay the Spire 2*（**v0.115.0**，含 6 角色与 330 项真实怪物招式词表）构建端到端在线强化学习与离线软标签预热系统。系统以进程内 Rust 模拟器 [`vendor/spire-sim`](../vendor/spire-sim) 作为主线训练、预热重放与评估引擎，通过零拷贝 PyO3 边界与 4-lane 非超订流水线驱动 PyTorch CUDA BF16 Fail-Fast 单栈训练；CPU 路径仅保留最小单测与实机 `autospire play` 推理；原版 `sts2.dll` 仅在本地目录导出、同种子对拍与实机观战时由轻量 C# 桥接 [`tools/sts2-bridge`](../tools/sts2-bridge/README.md) 接入。

相关文档：[训练指南](training-guide.md) · [关键问题与教训](lessons-learned.md) · [ADR-0001 引擎与桥接](adr/0001-rust-sim-and-thin-csharp-bridge.md) · [ADR-0002 无状态配方策略](adr/0002-stateless-markov-recipe-policy.md) · [ADR-0003 信用分配与特权 Critic](adr/0003-rloo-combat-gae-and-privileged-critic.md) · [ADR-0004 V3 场景 MoE 与演进](adr/0004-v3-scene-moe-and-distillation.md) · [ADR-0005 V4 架构减法与离线 Bootstrap](adr/0005-v4-simplified-architecture.md)

## 1. 端到端系统数据流

```mermaid
flowchart LR
    subgraph Train["主线训练与评估 (CUDA BF16 Fail-Fast 单栈)"]
        SIM["Rust spire-sim (v0.115.0)"]
        SSOT["PyO3 SSOT (零拷贝帧借用 + 单通路由/Critic 打包)"]
        ACTOR["Actor Lane (BF16 CUDA Graph 采样 + 异步攒批 Critic 估值)"]
        LEARNER["Learner Lane (Lag-1 零 Phase A 联合更新 · liger-kernel + F.grouped_mm)"]
        HOST["Host Pool (物化 / 信用分配 / 单 Pinned Slab 打包)"]
        HK["Housekeeper (RoundArena 回收 + 指标落盘)"]
        SIM <-->|"批量推进 / 稀疏列 / 候选序号"| SSOT
        SSOT -->|"零拷贝 int32 / float 视图"| ACTOR
        ACTOR -->|"整轮轨迹 + logP + 4 头 q1..q4"| HOST
        HOST -->|"单次 Pinned Slab H2D"| LEARNER
        LEARNER -->|"刷新 Actor + 3 层 Critic 权重"| ACTOR
        LEARNER --> HK
    end

    subgraph Bootstrap["离线软标签预热 (跨代热启)"]
        CORPUS["autospire-bootstrap-v1 语料"]
        BS["autospire bootstrap (Rust 重放 + Forward-KL + 4 头软 BCE)"]
        CORPUS --> BS
    end

    subgraph Ops["持久化与观测"]
        S3["本地检查点 / S3 镜像 (autospire-checkpoint-v6)"]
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

## 2. Rust SSOT 与零拷贝帧借用

训练、离线预热重放与评估主线彻底脱离 `.NET 9` 与 `sts2.dll`，采用“控制面声明式编译 + 数据面零拷贝 PyO3”双平面契约：

- **单一权威信息源（SSOT）**：Rust [`spire_native`](../vendor/spire-sim/spire_native/src/training/) 统一维护场景区块、关系类型、叶子折叠、冷态池化与确定性场景路由规则；[`training_vocabulary.py`](../src/autospire/engine/training_vocabulary.py) 合并原生注册表、公开模板、版本快照与 [`v115-mechanisms.json`](../data/static/v115-mechanisms.json)，在启动时经 `install_recipe_vocabulary` 一次性下发至 Rust 并预编译 `(monster_class, state_symbol) -> u32` 招式查找表，会话共享不可变分配。
- **零拷贝帧借用与热路径减法**：[`spire_native`](../vendor/spire-sim/spire_native/src/training/) 直接在 Rust 工作线程中推进 Campaign、执行强制链与编码稀疏列。V4 移除了已退役的实体连续性 `Settlement::Proof`（`pairs`/`removed`）与每步无人消费的 `CompiledLayout::layout_graph` 预构建，重写常规战斗步零 `CombatState::clone()` 的 `next_turn_draw_count`，拆分 `SectionCache::map` 幕级静态拓扑与房级访问态，将 Actor `scene_experts` 路由预检与单通 Critic 锚点/私有批打包（含帧级 `hidden_map` 缓存与 CSR 直拼）下沉 Rust，并将 `sim_destroy` 移出锁交由后台线程异步回收。Python 侧按字节长度借用只读连续 `int32` / 浮点列，由 [`rollout.py`](../src/autospire/engine/rollout.py) 的 `RoundArena` 持有整轮帧生命周期。
- **确定性与精确 RNG**：训练与离线 Bootstrap 重放默认采用 `standard_unlocked` 与精确 RNG 模式 `exact`（`native_v1`）。每次实质动作（含 `SELECT_ONE` / `FINISH_SELECTION` / `CANCEL`）产生唯一已结算后继，单候选步由 Rust 自动推进。
- **单 Slab 打包与 CUDA Fail-Fast 单栈**：CUDA 训练强制 **BF16 + Pinned Slab + 融合算子单栈**，缺失必需前提（如非 Pinned 传输、未满足静态路由契约）时立即 Fail-Fast 抛错，严禁静默跌回慢路径。`AUTOSPIRE_RUST_FRAME_MIB` 默认自适应为 `min(16384, max(2048, 物理内存/4))` MiB，约束原生帧保留分配。

## 3. 模型前向与无状态马尔可夫表示（V4）

```mermaid
flowchart TD
    IN["公开帧稀疏记录 (无状态马尔可夫 + 4 类场景 + 确定性后果特征)"] --> ENC["EntityRecipeEncoder (DualEmbeddingBag + Entity SwiGLU)"]
    ENC --> SCENE["SceneEncoder (1 层叶子折叠 + 有向关系绑定 + 合并 cold_pool_k/v Cross-Attention)"]
    SCENE --> TRUNK["Scene Transformer (L8·D256·H4 · Pre-RMSNorm · PackedSceneAttention · Shared + StaticMoEBranch)"]
    TRUNK -->|"H + scene_summary"| ACT["共享条件化 ActionHead (单 CrossActionAttention + 场景调制 + 4 路轻量输出头 -> FP64 采样)"]
    TRUNK -->|"H (缩放 0.5 梯度回传)"| CRIT["Privileged Critic (3 层统一 StaticMoEBranch + 单 readout MLP + 2 路域输出头 -> 4 条件 Boss 头 q1..q4)"]
```

- **无状态马尔可夫公开状态与引擎确定性后果**：所有跨房间的确定性公开运行状态（生命、金币、遗物计数、全幕静态地图反向 DP 摘要 `map_summary`、牌组与选择上下文等）直接随每步观察发布，策略无需维护跨步递归状态，天然消除在线采样与离线重算之间的时序偏移。Rust `spire-sim` 确定性输出 4 类 `scene_kind`（`combat` / `card_select` / `map` / `meta`）、`PLAY_CARD` 候选精确后果（伤害/破甲/击杀/AOE/格挡/回费/抽牌/自伤回血）、`END_TURN` 承伤/致死预览与局外牌库/路径摘要；实机 Bridge 缺失字段平滑按 `Absent` 退化。
- **冷态牌堆池化与可见性**：
  - 战斗场景保留手牌、敌人、能力、药水、遗物、充能球与宠物，将 `draw_pile` / `discard_pile` / `exhaust_pile` 折入冷池（每堆 4 个固定摘要槽），隐藏 `map_nodes`、永久 `deck` 与 `run_memory`（被当前合法动作引用的实体自动提升为 `hot` token 保留精确行地址）。
  - 地图旅行场景保留全部可达 `map_nodes`；其余非战斗场景保留永久 `deck`、`noncombatMapDepth`（默认 `5`）跳前方地图节点，并将 `run_memory` 折入冷池（4 个槽位）；同时支持 Crystal Sphere 原生挖掘交互。
- **统一 `StaticMoEBranch`、共享条件化 `ActionHead` 与精简 Critic 读出**：
  - 默认主力配置 [`configs/models/scene-l8-d256-v4.yaml`](../configs/models/scene-l8-d256-v4.yaml)（`L8·D256·H4`，不含词表总参约 **35.1M** / 激活参约 **12.4M**；含完整词表约 **36.4M** / **13.7M**），彻底移除 `SuccessorHead`、`PCGrad`、EMA Scene Teacher 与全部 V2/V3 兼容分支。
  - **统一 `StaticMoEBranch`**：全 8 层 Actor 与 3 层 Critic FFN 放弃旧 `Shared+Char` 物理拼合与 `_mixed_character_ffn` 静默降级，改为 `Shared(256)` 独立整批 GEMM + SwiGLU，叠加角色专家（`384×6`）与场景专家（`256×4`）共用的 3D 权重 `[E, ...]` 静态路由分支（活跃前馈宽 `896`）。Learner 训练前反向使用原生 `F.grouped_mm`，Actor CUDA Graph 沿用无 CPU 拷贝的 Triton grouped kernel；Critic 批规划按 `(character, scene)` 规范排序，全 3 层统一经由静态路由执行。
  - **共享条件化 `ActionHead`**：以 **1 套共享 `CrossActionAttention` + 场景条件调制（Scene Embedding / FiLM）+ 4 路轻量线性输出头** 替换旧 4 套独立 `ActionHead`，保留 2D 角色条件标量投影 `scalar_weight[role]` 与 `logitSoftcap`（`24.0`），彻底消除 4 路循环与 Actor 侧尾部填 `0` padding 的 GEMM 浪费。
  - **精简双域 4 头 Critic**：3 层特权 Critic 主干后接 **1 套共享 readout MLP + 2 路轻量域输出头（`combat` / `between`）**，各输出 `6 角色 × 4 条件 Boss 头`。
- **现代化算子栈**：保留短序列实测占优的 `PackedSceneAttention` 与 `DualEmbeddingBag`（训练期直接消费 FP32 权重并直出 FP32 梯度）；引入纯 Triton 外部库 **`liger-kernel`** 接管 SwiGLU、RMSNorm 与融合残差；合并 `cold_pool_k/v` 为单次 `[2W, W]` 投影，`refresh_training_weights` 覆盖全部外围 `FrozenLinear` 并消除多余的 FP32↔BF16 往返。

## 4. 4-Lane 非超订并发、采样期异步 Critic 估值与 Lag-1 零 Phase A 流水线

系统在 [`host_workers.py`](../src/autospire/host_workers.py) 中按容器 cgroup 配额与宿主核心数计算无超订线程预算（`cpus >= 4` 时满足 `rust + host + 2 <= cpus`）：

| Lane | 线程 / 池 | 职责 | 预算规则 |
| --- | --- | --- | --- |
| **GPU Actor** | `autospire-torch`（CUDA 流优先级 `-1`） | BF16 CUDA Graph 常规桶（`4..64`，按需 `128`）实时采样，并在回传动作后异步攒批执行 Critic 估值 | 固定 1 线程 |
| **GPU Learner** | `autospire-learner`（CUDA 流优先级 `0`） | 零 Phase A，直接执行按 `(character, scene)` 聚簇的 Phase B 联合前反向与 Moonlight Muon + AdamW 更新 | 固定 1 线程 |
| **Rust 推进池** | `workers.rust` | 批量开局、规则推进、强制链结算、场景路由预检与单通 Critic 私有打包 | `min(24, max(1, cpus - host - 2))` |
| **共享主机池** | `autospire-host`（`workers.host`） | 采集物化、终局汇总、列式 NumPy 信用分配、报告张量构造与单 Pinned Slab 预取 | `min(4, max(2, cpus // 3))` |
| **后台维护** | `autospire-housekeeper` | `RoundArena` 分片轨迹回收与指标/事件顺序落盘 | 固定 1 低负载线程 |

[`online.py`](../src/autospire/training/online.py) 采用锁定 `lag = 1` 的流水线：`Capture(r+1)` 与 `Update(r)` 并发执行，且纯 CPU 阶段的 `finalize_capture(r)` 在 `Capture(r)` 结束即刻后台派发以重叠下一轮采样，消除轮末 GPU 气泡；每轮汇合后同步刷新 Actor 与 3 层 Critic 权重，评估轮前干净排空。

- **采样期异步攒批 Critic 估值（消灭 `VisibleRound` 与 Phase A）**：训练采样中，Actor 完成公开策略前向并将 `action_ordinal` **立刻回传 Rust 推进下一步**，同时将 `context.detach()` 与当前帧特权列推送至独立 CUDA 流（`_critic_executor`）异步攒批（默认最多 32 个 Actor 批 / 2048 步、`max_inflight=4`，或轮末排空），直接复用 Learner 同款 V4 Critic 前向一次性算出每步 4 个 float `q1..q4`（16 字节/步）随轨迹回传。该机制彻底删除双槽数 GB 的 `VisibleRound` GPU 缓存与整个 Phase A 冻结推理循环，消除旧 Lag-1 下 `Critic(θ_r) ∘ Policy(θ_{r-1})` 的跨版本错位，实现严格同版本的 `Critic(θ_{r-1}) ∘ Policy(θ_{r-1})` 1-step lag 目标；公开评估（`eval`）与实机观战（`play`）永不启用 Critic 估值或读取特权列。
- **Learner 单 Slab 合并与去阻塞提交**：Host 预取线程将 Actor、Critic 稀疏列与策略/价值报告张量合并进同一块 Pinned Slab 一次完成 H2D；微批规划先按 `(character, scene)` 规范聚簇再按显存预算切分，降低跨专家碎片；生产期（`debug_validation=False`）跳过每步提交后对千余参数与优化器状态张量的全量 `_all_finite().item()` 阻塞同步（保留梯度裁剪阶段有限性检查，全量校验门控至 `--debug-validation` 与检查点发布前）；Moonlight Muon 与连续 pinned D2H 检查点快照原生适配 3D `StaticMoEBranch` 权重。
- **留出评估与审计**：留出评估在同一原生池交错调度待评估角色，共享帧预算和 Actor 批宽，按角色恢复原种子顺序并独立保存收据。普通评估只回传动作编号，采样端将异常概率标为无效动作；评估期触发 `decisionBudget` 步数耗尽时视为策略败局（`ArchiveOutcome("defeat", "budget")`）计入胜率分母，而真正的引擎异常或超时仍严格拦截；审计模式保留完整轨迹与行为概率核对。

## 5. Route B 信用分配、特权 Critic 与离线软标签 Bootstrap

Critic 规划在 Rust 侧单通将 `hidden_map` 裁剪为本幕剩余可达节点（扣除已有特权问号房预览），按帧级不可变地图版本与局部行号复用隐藏节点的无梯度编码；公开策略永不读取这些特权行。

- **同种子整局组与平稳里程碑回报**：每轮采样多组同种子、同角色、同进阶的整局轨迹（各局独立动作随机流）。原生进度得分（`mean_native_progress`）定义为各幕加权（一/二/三幕权重 `1.0 / 1.5 / 2.0`）的 `实际进入新楼层数 + 10 × Boss 胜场` 之和除以 `115`（A10 双 Boss 为 `137`）。训练回报（`mean_return`）采用平稳里程碑权重（A0–A9 有效前 3 头 `(0.03, 0.07, 0.90)`，A10 四头 `(0.03, 0.07, 0.18, 0.72)`，`floor_scale = 0.02`，零 `efficiency_penalty`），在终局处与 Critic `state_value` 严格同构（启用 `pureVictory: true` 时 `floor_scale = 0`）；每组至少 2 局合格才参与策略更新。
- **分域优势（Between-Combat RLOO + In-Combat GAE）与因果步数自适应**：
  - **局外决策**：采用同种子组内残差因果基线（RLOO 控制变量 $A_i = (Y_i - \bar Y_{-i}) - \beta_b (V_i - \bar V_{-i})$），分进度桶由上一轮经验最优协方差/方差比 $\beta^*_b$ 经 EMA 更新；信用分配全程在 CPU 端以列式 NumPy 数组贯穿，直接消费采样期产出的 `q1..q4`。
  - **战斗决策**：在单场战斗内基于采样期冻结 Critic 预测计算 GAE，战斗末步衔接战后紧邻决策预测，真实终局衔接最终回报；支持通过 `combatTerminalMix`（$\alpha \in [0, 1]$）混入无自举终局残差。
  - **严格因果步数自适应 GAE**：`criticLambda` / `combatLambda` 省略时默认 `0.985`，显式设为 `null` 时按 `(角色, 进阶)` 滚动统计单幕非战斗步数与单场战斗步数 EMA，严格使用第 $r-1$ 轮已提交冻结值因果计算 $\lambda_{\text{critic}}(c, a)$ 与 $\lambda_{\text{combat}}(c, a)$（夹紧至 `[0.92, 0.995]`）。
  - **双环自适应优化与动态熵地板**：默认按 `combatPolicyShare = 0.65` 分配两阶段策略损失权重。支持 `adaptiveLr` 双环控制（内环按 `approx_kl` EMA 调整 `lr_scale`，外环按完整留出评估平台期同步降温 `lr_cap` 与 `desiredKl`，课程晋升自动重置），并联动 `adaptiveEntropy` 的 `[start, min]` 区间平滑降低后期目标熵地板。
- **特权 4 头双域 Critic 与分离梯度控制**：仅价值头可读取特权列（真实抽牌序列、升级等级与下回合必抽标记 `next_turn_draw`、普通/精英遭遇前缀、确定性敌招推演以及带事件定义 ID 的合法问号房预览），输出 4 个条件 Boss 通关概率头 $(q_1, q_2, q_3, q_4)$（A0–A9 自动掩码 `q4`，A10 区分三幕第一与第二首领），经宏观步 TD($\lambda$) 掩码软 BCE 监督。价值梯度回传至主干（含共享实体嵌入查表）时乘以 `0.5`，整轮累积后主干/策略按 `maxGradNorm = 1.2`、Critic 头按 `criticMaxGradNorm = 1.5` 分别裁剪。
- **离线软标签 Bootstrap 预热与无损 RL 接力（[`bootstrap.py`](../src/autospire/training/bootstrap.py)）**：
  - V4 彻底移除 2,074 行在线双模型蒸馏与 V2/V3 跨代兼容，改用架构无关的 **`autospire-bootstrap-v1`** 离线软标签语料契约。
  - `autospire export-bootstrap` 从冻结检查点导出分片语料（头部含 `sim_version="v0.115.0"`、`rng_mode="exact"` 与溯源元数据，逐局记录 `(seed, character, ascension, outcome, cleared_act3_first_boss)` 与每步 `chosen_ordinal: u16`、`action_counts: u16`、`log_probs: fp16[K]`、`q_probs: fp16[4]`，约 17.4 B/step）并默认对第 0 分片做确定性重放核对。
  - `autospire bootstrap` 消费一个或多个本地/S3 语料，经 Rust `spire-sim` 满核确定性重放生成 V4 原生帧（严格校验 `len(legal_actions) == K` 与 `chosen_ordinal < K`，不匹配即 Fail-Fast），直接复用主线打包、按 `combatPolicyShare` 均衡的策略 Forward-KL + 4 头按幕掩码 Critic 软 BCE 与 `commit_gradient_step` 完成热启，产出标准 **`autospire-checkpoint-v6`**（标记 `experimentKind: "bootstrap"`，禁止 `autospire resume`，可通过 `--init-curriculum-ascension` 写入 6 角色初始进阶）。后续通过 `autospire train --init-from <bootstrap-exp>` 载入权重与继承进阶，以全新 RL 优化器从第 0 轮全速起跑。

## 6. BF16 / FP32 / FP64 精度边界

| 计算域 | 精度 | 说明 |
| --- | --- | --- |
| 层间残差、重型线性投影、`StaticMoEBranch`（Learner `F.grouped_mm` / Actor Triton grouped）、`liger-kernel` SwiGLU、Actor 整图与采样期异步 Critic 估值 | **BF16** | CUDA 训练强制默认路径（Fail-Fast 禁止静默降级）；更新成功后从 FP32 主权重刷新副本（含全部外围 `FrozenLinear`，副本不落盘） |
| 主权重、优化器状态（Moonlight Muon + AdamW）、`DualEmbeddingBag` 训练权重/梯度、`liger-kernel` RMSNorm、注意力内部累加、主干最终输出、最终 logits、4 头软 BCE 与损失归约 | **FP32** | 保证数值稳定与梯度累积精度；按 `maxGradNorm` / `criticMaxGradNorm` 分组裁剪 |
| 动作采样累计分布（CDF） | **FP64** | 配合 `log1p` 稳定化归一化，防止强偏好下尾部合法候选因浮点舍入丢失 |

## 7. 轻量 C# 桥接边界（`tools/sts2-bridge`）

[`tools/sts2-bridge`](../tools/sts2-bridge/README.md) 是零 Protobuf、零 NuGet 依赖的精简 `.NET 9` 工作区，仅承担三项非训练热路径职责：

1. **静态目录导出（`Sts2Bridge.Headless --static-catalog`）**：从原版 `sts2.dll`（`v0.115.0`）提取卡牌、遗物、药水、敌人与招式静态元数据，供 Rust 模拟器与词表核对。
2. **无头同种子对拍（`Sts2Bridge.Headless`）**：通过标准输入/输出 JSONL 协议（`start_run` / `action` / `state` / `quit`）输出与 `spire_native::encode_public_frame` 对齐的规范化公开状态 JSON，验证 Rust 规则引擎与原版一致性。
3. **实机观战（`Sts2Bridge.LiveMod`）**：将 Steam 原版实机对局（含中途读档）桥接至 `autospire play`（默认 `http://127.0.0.1:8765`），通过仅采样策略权重（无特权 Critic 输入，估值栏无值时显示 `—`）实时展示 Top-K 动作概率，并支持游戏线程暂停与单步许可令牌推演；尚未接入的阶段明确暂停并上报原因。
