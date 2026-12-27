# AutoSpire v1.0.0 系统架构

AutoSpire 面向 *Slay the Spire 2*（**v0.115.0**，含 6 角色与 330 项真实怪物招式词表）构建端到端在线强化学习系统。系统以进程内 Rust 模拟器 [`vendor/spire-sim`](../vendor/spire-sim) 作为主线训练与评估引擎，通过零拷贝 PyO3 边界与 4-lane 非超订流水线驱动 PyTorch CUDA/CPU 训练；原版 `sts2.dll` 仅在本地目录导出、同种子对拍与实机观战时由轻量 C# 桥接 [`tools/sts2-bridge`](../tools/sts2-bridge/README.md) 接入。

相关文档：[训练指南](training-guide.md) · [关键问题与教训](lessons-learned.md) · [ADR-0001 引擎与桥接](adr/0001-rust-sim-and-thin-csharp-bridge.md) · [ADR-0002 无状态配方策略](adr/0002-stateless-markov-recipe-policy.md) · [ADR-0003 信用分配与特权 Critic](adr/0003-rloo-combat-gae-and-privileged-critic.md) · [ADR-0004 V3 场景 MoE 与独立蒸馏](adr/0004-v3-scene-moe-and-distillation.md)

## 1. 端到端系统数据流

```mermaid
flowchart LR
    subgraph Train["主线训练与评估 (CUDA / CPU)"]
        SIM["Rust spire-sim (v0.115.0)"]
        SSOT["PyO3 SSOT (零拷贝帧借用 + 词表/Schema)"]
        ACTOR["Actor Lane (BF16 CUDA Graph 采样)"]
        LEARNER["Learner Lane (Lag-1 双缓冲联合更新)"]
        HOST["Host Pool (物化 / 终局汇总 / Critic 打包)"]
        HK["Housekeeper (RoundArena 回收 + 指标落盘)"]
        SIM <-->|"批量推进 / 稀疏列 / 候选序号"| SSOT
        SSOT -->|"零拷贝 int32 / float 视图"| ACTOR
        SSOT --> HOST
        HOST --> LEARNER
        ACTOR -->|"install_actor_weights"| LEARNER
        LEARNER --> HK
    end

    subgraph Ops["持久化与观测"]
        S3["本地检查点 / S3 镜像 (autospire-checkpoint-v5)"]
        DASH["Web Dashboard (events.jsonl + ECharts)"]
        LEARNER --> S3
        HK --> DASH
    end

    subgraph Live["原版对拍与实机观战 (可选)"]
        BRIDGE["C# tools/sts2-bridge (sts2.dll v0.115.0)"]
        PLAY["autospire play (HTTP 推理与 Top-K 观战)"]
        BRIDGE <-->|"Canonical JSON / JSONL"| PLAY
        S3 -->|"加载检查点"| PLAY
    end
```

## 2. Rust SSOT 与零拷贝帧借用

训练与评估主线彻底脱离 `.NET 9` 与 `sts2.dll`，采用“控制面声明式编译 + 数据面零拷贝 PyO3”双平面契约：

- **单一权威信息源（SSOT）**：Rust [`spire_native`](../vendor/spire-sim/spire_native/src/training/) 统一维护场景区块、关系类型、叶子折叠与冷态池化规则；[`training_vocabulary.py`](../src/autospire/engine/training_vocabulary.py) 合并原生注册表、公开模板、版本快照与 [`v115-mechanisms.json`](../data/static/v115-mechanisms.json)，在启动时经 `install_recipe_vocabulary` 一次性下发至 Rust，会话共享不可变分配。
- **零拷贝帧借用**：[`spire_native`](../vendor/spire-sim/spire_native/src/training/) 直接在 Rust 工作线程中推进 Campaign、执行强制链与编码稀疏列。Python 侧通过数组接口按字节长度借用只读连续 `int32` / 浮点列（无逐帧 JSON 序列化），由 [`rollout.py`](../src/autospire/engine/rollout.py) 的 `RoundArena` 持有整轮帧生命周期，最后一个视图释放后交由后台线程分片回收。
- **确定性与精确 RNG**：训练默认采用 `standard_unlocked` 与精确 RNG 模式 `exact`（`native_v1`）。每次实质动作（含 `SELECT_ONE` / `FINISH_SELECTION` / `CANCEL`）产生唯一已结算后继，单候选步由 Rust 自动推进；`StaticMap` 与永久 `deck` 按模拟器版本缓存复用。
- **Slab 打包与主机预算**：Slab 打包器将整数列与权重写入 PyTorch 连续主机内存，CUDA 按设备和 2 的幂容量复用锁页槽。`AUTOSPIRE_RUST_FRAME_MIB` 默认自适应为 `min(16384, max(2048, 物理内存/4))` MiB，约束原生帧保留分配。

## 3. 模型前向与无状态马尔可夫表示

```mermaid
flowchart TD
    IN["公开帧稀疏记录 (无状态马尔可夫 + 4 类场景 + 确定性后果特征)"] --> ENC["EntityRecipeEncoder (双路符号/数值嵌入 + Entity SwiGLU)"]
    ENC --> SCENE["SceneEncoder (1 层叶子折叠 + 有向关系绑定 + 冷池 Cross-Attention)"]
    SCENE --> TRUNK["Scene Transformer (Pre-RMSNorm + 三路加性 MoE: 共享 + 角色 + 场景)"]
    TRUNK -->|"H + scene_summary"| ACT["ActionHead (V3: 4 套同构分场景头 + CrossActionAttention -> FP64 采样)"]
    TRUNK -->|"H (缩放 0.5 梯度回传)"| CRIT["Privileged Critic (V3: 3 层同构 + 双域读出 -> 4 条件 Boss 头 q1..q4)"]
    TRUNK -.->|"可选 (sceneLayers 含 '|')"| SUCC["Optional Thin Successor Block (非对称 PCGrad + cap=0.2)"]
```

- **无状态马尔可夫公开状态与引擎确定性后果**：所有跨房间的确定性公开运行状态（生命、金币、遗物计数、全幕静态地图反向 DP 摘要 `map_summary`、牌组与选择上下文等）直接随每步观察发布，策略无需维护跨步递归状态，天然消除在线采样与离线重算之间的时序偏移。V3 进一步由 Rust `spire-sim` 确定性输出 4 类 `scene_kind`（`combat` / `card_select` / `map` / `meta`）、`PLAY_CARD` 候选精确后果（伤害/破甲/击杀/AOE/格挡/回费/抽牌/自伤回血）、`END_TURN` 承伤/致死预览与局外牌库/路径摘要；实机 Bridge 缺失字段平滑按 `Absent` 退化。
- **冷态牌堆池化与可见性**：
  - 战斗场景保留手牌、敌人、能力、药水、遗物、充能球与宠物，将 `draw_pile` / `discard_pile` / `exhaust_pile` 折入冷池（每堆 4 个固定摘要槽），隐藏 `map_nodes`、永久 `deck` 与 `run_memory`（被当前合法动作引用的实体自动提升为 `hot` token 保留精确行地址）。
  - 地图旅行场景保留全部可达 `map_nodes`；其余非战斗场景保留永久 `deck`、`noncombatMapDepth`（默认 `5`）跳前方地图节点，并将 `run_memory` 折入冷池（4 个槽位）；同时支持 Crystal Sphere 原生挖掘交互。
- **叶子折叠、三路加性 MoE 与分场景动作头**：`effect`、`intent`、`parameter`、`previous_intent` 与战斗 `target_damage` 预览执行 1 层度归一化叶子折叠；11 类关系采用有向、分类型、保序绑定；[`recipe_policy.py`](../src/autospire/torch_model/recipe_policy.py) 在 V3 主力（`L8·D256·H4`，活跃参 ~13.6M / 总参 ~38.9M）全 8 层 Actor 与 3 层 Critic FFN 上采用三路加性 MoE（`Shared(256) + Character(384×6) + Scene(256×4)`，活跃前馈宽 `896`），并配置 4 套同构 `ActionHead`（`sceneActionHeads: true`，按 `scene_kind` 路由，各含独立 `CrossActionAttention`、评分层及按操作数角色独立的 2D 标量投影 `scalar_weight[role]`，确保多标量确定性后果互不串扰）；V2 三头配置（`sceneExperts=None, sceneActionHeads=False`，1D 标量权重）仅作只读推理与冻结教师兼容，不再用于新训练。
- **可选独立薄后继块与非对称 PCGrad**：`sceneLayers` 支持纯主干（如 V3 `"[A-H]"`，零开销关闭后继头）或主干加独立薄后继块（如 V2 `"[A-H] | I"`）。启用后继块时，后继目标采用 EMA 场景编码器的无参逐行单位 RMS 归一化输出，并在主干出口对后继梯度相对策略梯度施加非对称 PCGrad 与相对范数截断（`differenceGradCap = 0.2`）。

## 4. 4-Lane 非超订并发与 Lag-1 流水线

系统在 [`host_workers.py`](../src/autospire/host_workers.py) 中按容器 cgroup 配额与宿主核心数计算无超订线程预算（`cpus >= 4` 时满足 `rust + host + 2 <= cpus`）：

| Lane | 线程 / 池 | 职责 | 预算规则 |
| --- | --- | --- | --- |
| **GPU Actor** | `autospire-torch`（CUDA 流优先级 `-1`） | BF16 CUDA Graph 常规桶（`4..64`，按需 `128`）实时采样 | 固定 1 线程 |
| **GPU Learner** | `autospire-learner`（CUDA 流优先级 `0`） | 冻结估值、微批次联合前反向、Moonlight Muon + AdamW 更新 | 固定 1 线程 |
| **Rust 推进池** | `workers.rust` | 批量开局、规则推进、强制链结算与原生帧编码 | `min(24, max(1, cpus - host - 2))` |
| **共享主机池** | `autospire-host`（`workers.host`） | 采集物化、终局汇总、RLOO 预取与 4 路并行 `critic_batches` 打包 | `min(4, max(2, cpus // 3))` |
| **后台维护** | `autospire-housekeeper` | `RoundArena` 分片轨迹回收与指标/事件顺序落盘 | 固定 1 低负载线程 |

[`online.py`](../src/autospire/training/online.py) 采用锁定 `lag = 1` 的双缓冲整轮流水线：`Capture(r+1)` 与 `Update(r)` 并发执行，交替使用双槽 [`VisibleRound`](../src/autospire/torch_model/visible_round.py)，每轮汇合后刷新 Actor 权重；评估轮前干净排空。主机池将已完成的训练槽一次性转换成步骤序列。Learner 在显存预算允许时按 `private` 分组自适应合并多角色微批次。

训练通过采集前的损失配置决定是否生成后继目标。若上一轮在途更新可能触发退火，采集仍保留目标，提交前再按生效配置规划。留出评估在同一原生池交错调度待评估角色，共享帧预算和 Actor 批宽，按角色恢复原种子顺序并独立保存收据。普通评估只回传动作编号，采样端将异常概率标为无效动作。引擎保留活跃帧、终局和步数统计。审计模式保留完整轨迹、行为概率和后继校验。

## 5. Route B 信用分配、特权 Critic 与独立蒸馏

Critic 规划将 `hidden_map` 裁剪为本幕剩余可达节点，扣除已有特权问号房预览的节点。每个打包批次按不可变地图版本与局部行号复用隐藏节点的无梯度编码，再按各步的位置恢复上下文。不同局或不同地图版本独立编码，公开策略不读取这些特权行。

- **同种子整局组与平稳里程碑回报**：每轮采样多组同种子、同角色、同进阶的整局轨迹（各局独立动作随机流）。原生进度得分（`mean_native_progress`）定义为各幕加权（一/二/三幕权重 `1.0 / 1.5 / 2.0`）的 `实际进入新楼层数 + 10 × Boss 胜场` 之和除以 `115`（A10 双 Boss 为 `137`）。训练回报（`mean_return`）采用平稳里程碑权重（A0–A9 有效前 3 头 `(0.03, 0.07, 0.90)`，A10 四头 `(0.03, 0.07, 0.18, 0.72)`，`floor_scale = 0.02`，零 `efficiency_penalty`），在终局处与 Critic `state_value` 严格同构（过程态以当幕进度加剩余进度乘通关概率近似；若启用 `pureVictory: true` 纯通关模式则 `floor_scale = 0`，全过程与终局完全无偏）；训练入口仅允许 4 头模型，每组至少 2 局合格才参与策略更新。
- **分域优势（Between-Combat RLOO + In-Combat GAE）与因果步数自适应**：
  - **局外决策**：采用同种子组内残差因果基线（RLOO 控制变量 $A_i = (Y_i - \bar Y_{-i}) - \beta_b (V_i - \bar V_{-i})$），分进度桶由上一轮经验最优协方差/方差比 $\beta^*_b$ 经 EMA 更新；在进度起点（组内同开局、冻结价值相等）退化为本局终局回报减去同组其余合格局均分；当组内终局平局但各局路径冻结价值不同时，仍保留 $-\beta_b (V_i - \bar V_{-i})$ 残差信号，同时战斗步保留自身 GAE 信号。
  - **战斗决策**：在单场战斗内基于冻结 Critic 预测计算 GAE，战斗末步衔接战后紧邻决策预测，真实终局衔接最终回报；支持通过 `combatTerminalMix`（$\alpha \in [0, 1]$）按 $(1-\alpha)A^{\text{combat-GAE}} + \alpha A^{\text{between-MC}}$ 混入无自举终局残差。
  - **严格因果步数自适应 GAE**：`criticLambda` / `combatLambda` 省略时默认 `0.985`，显式设为 `null` 时按 `(角色, 进阶)` 滚动统计单幕非战斗步数 EMA 与单场战斗步数 EMA，在提交侧（Phase A）严格使用第 $r-1$ 轮已提交冻结值因果计算 $\lambda_{\text{critic}}(c, a)$ 与 $\lambda_{\text{combat}}(c, a)$（夹紧至 `[0.92, 0.995]`）；显式数值配置原样生效。
  - **双环自适应优化与动态熵地板**：默认按 `combatPolicyShare = 0.65` 分配两阶段策略损失权重。V3 支持 `adaptiveLr` 双环控制（内环按 `approx_kl` EMA 调整 `lr_scale`，外环按完整留出评估平台期同步降温 `lr_cap` 与 `desiredKl`，课程晋升自动重置），并联动 `adaptiveEntropy` 的 `[start, min]` 区间平滑降低后期目标熵地板。
- **特权 4 头双域 Critic 与分离梯度控制**：仅价值头可读取特权列（真实抽牌序列、升级等级与下回合必抽标记 `next_turn_draw`、普通/精英遭遇前缀、确定性敌招推演以及带事件定义 ID 的合法问号房预览）。V3 Critic 配置 3 层同构主干与双域读出头（`combat` / `between_combat`），输出 4 个条件 Boss 通关概率头 $(q_1, q_2, q_3, q_4)$（A0–A9 自动掩码 `q4`，A10 区分三幕第一与第二首领），经宏观步 TD($\lambda$) 掩码软 BCE 监督。价值梯度回传至主干（含共享实体嵌入查表）时乘以 `0.5`（Critic 头自身保持原尺度），整轮累积后主干/策略/后继按 `maxGradNorm = 1.2`、Critic 头按 `criticMaxGradNorm = 1.5` 分别裁剪。
- **独立在线蒸馏与无损 RL 接力（[`distill.py`](../src/autospire/training/distill.py)）**：`autospire distill` 只读加载冻结教师的 `checkpoint.json` + `model.pt`（通过一次性跨词表/跨动作角色/跨招式投影兼容 V2 `L8·D384` 教师与 V3 `L8·D256` 学生，未知招式同步过滤而不回退到第 0 招，免二次模拟），默认课程上限 `A9`（A0–A9 下 V2 与 V3 前三头事件完全等价；3 头教师遇 A10 步时自动屏蔽 `q3` 与 `q4` 防止跨事件监督）。先由教师采集 `teacher_rollout_rounds` 轮再切入学生 DAgger，联合拟合 Forward-KL 策略损失与按幕掩码的 Critic 软 BCE，复用与 RL 同源的原子梯度提交与中断排空机制，产出继承教师进阶（清空评估与采样计数器）的标准 `autospire-checkpoint-v5`（标记 `experimentKind: "distill"`，禁止 `autospire resume`）。后续实验通过 `autospire train --init-from <distilled>` 直接载入权重与进阶，以全新 RL 优化器从第 0 轮全速起跑。

## 6. BF16 / FP32 / FP64 精度边界

| 计算域 | 精度 | 说明 |
| --- | --- | --- |
| 层间残差、重型线性投影、Actor 整图、EMA 教师、`VisibleRound` 缓存 | **BF16** | CUDA 默认加速路径，降低显存带宽压力；更新成功后从 FP32 主权重刷新副本（副本不落盘） |
| 主权重、优化器状态（Muon + AdamW）、RMSNorm、注意力内部累加、主干最终输出、最终 logits、3/4 头软 BCE、损失与 PCGrad 归约 | **FP32** | 保证数值稳定与梯度投影精度；按坐标 FP32 舍入精度判定 PCGrad 可分辨性 |
| 动作采样累计分布（CDF） | **FP64** | 配合 `log1p` 稳定化归一化，防止强偏好下尾部合法候选因浮点舍入丢失 |

## 7. 轻量 C# 桥接边界（`tools/sts2-bridge`）

[`tools/sts2-bridge`](../tools/sts2-bridge/README.md) 是零 Protobuf、零 NuGet 依赖的精简 `.NET 9` 工作区，仅承担三项非训练热路径职责：

1. **静态目录导出（`Sts2Bridge.Headless --static-catalog`）**：从原版 `sts2.dll`（`v0.115.0`）提取卡牌、遗物、药水、敌人与招式静态元数据，供 Rust 模拟器与词表核对。
2. **无头同种子对拍（`Sts2Bridge.Headless`）**：通过标准输入/输出 JSONL 协议（`start_run` / `action` / `state` / `quit`）输出与 `spire_native::encode_public_frame` 对齐的规范化公开状态 JSON，验证 Rust 规则引擎与原版一致性。
3. **实机观战（`Sts2Bridge.LiveMod`）**：将 Steam 原版实机对局（含中途读档）桥接至 `autospire play`（默认 `http://127.0.0.1:8765`），通过仅采样策略权重（无特权 Critic 输入，估值栏无值时显示 `—`）实时展示 Top-K 动作概率，并支持游戏线程暂停与单步许可令牌推演；尚未接入的阶段明确暂停并上报原因。
