# AutoSpire v1.0.0 系统架构

AutoSpire 面向 *Slay the Spire 2*（**v0.115.0**，含 6 角色与 330 项真实怪物招式词表）构建端到端在线强化学习系统。系统以进程内 Rust 模拟器 [`vendor/spire-sim`](../vendor/spire-sim) 作为主线训练与评估引擎，通过零拷贝 PyO3 边界与 4-lane 非超订流水线驱动 PyTorch CUDA/CPU 训练；原版 `sts2.dll` 仅在本地目录导出、同种子对拍与实机观战时由轻量 C# 桥接 [`tools/sts2-bridge`](../tools/sts2-bridge/README.md) 接入。

相关文档：[训练指南](training-guide.md) · [关键问题与教训](lessons-learned.md) · [ADR-0001 引擎与桥接](adr/0001-rust-sim-and-thin-csharp-bridge.md) · [ADR-0002 无状态配方策略](adr/0002-stateless-markov-recipe-policy.md) · [ADR-0003 信用分配与特权 Critic](adr/0003-rloo-combat-gae-and-privileged-critic.md)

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
    IN["公开帧稀疏记录 (无状态马尔可夫 + 跨房运行态)"] --> ENC["EntityRecipeEncoder (符号/数值/机制嵌入)"]
    ENC --> SCENE["SceneEncoder (1 层叶子折叠 + 有向关系绑定 + 冷池 Cross-Attention)"]
    SCENE --> TRUNK["Scene Transformer (Pre-RMSNorm + SwiGLU + 角色 MoE)"]
    TRUNK -->|"H + scene_summary"| ACT["ActionHead (2 层 SwiGLU + CrossActionAttention -> FP64 采样)"]
    TRUNK -->|"H (缩放 0.5 梯度回传)"| CRIT["Privileged 3-Head Critic (公开实体 + 特权列 -> q1/q2/q3 条件 Boss 通关概率)"]
    TRUNK -->|"H (非对称 PCGrad + cap=0.2)"| SUCC["Independent Thin Successor Block (独立 1 层块 -> EMA 单位 RMS 目标)"]
```

- **无状态马尔可夫公开状态**：所有跨房间的确定性公开运行状态（生命、金币、遗物计数、全幕静态地图反向 DP 摘要 `map_summary`、牌组与选择上下文等）直接随每步观察发布，策略无需维护跨步递归状态，天然消除在线采样与离线重算之间的时序偏移。
- **声明式 `sceneVisibility` 与冷态牌堆池化**：
  - 战斗场景保留手牌、敌人、能力、药水、遗物、充能球与宠物，将 `draw_pile` / `discard_pile` / `exhaust_pile` 折入冷池（每堆 2 个固定摘要槽），默认隐藏 `map_nodes`、永久 `deck` 与 `run_memory`（被当前合法动作引用的实体自动提升为 `hot` token 保留精确行地址）。
  - 地图旅行场景保留全部可达 `map_nodes`；其余非战斗场景保留永久 `deck`、`noncombatMapDepth`（默认 `5`）跳前方地图节点，并将 `run_memory` 折入冷池（4 个槽位）；同时支持 Crystal Sphere 原生挖掘交互。
  - 模型配置可通过 `sceneVisibility` 块按需覆盖战斗/非战斗隐藏与冷池分组。
- **叶子折叠、关系绑定与动作交互**：`effect`、`intent`、`parameter`、`previous_intent` 与战斗 `target_damage` 预览执行 1 层度归一化叶子折叠；11 类关系采用有向、分类型、保序绑定；[`recipe_policy.py`](../src/autospire/torch_model/recipe_policy.py) 主干采用 Pre-RMSNorm + SwiGLU 与后段角色 MoE；动作头读取主干输出 `H` 与单槽 `scene_summary`，经 2 层 SwiGLU 与零初始化残差 `CrossActionAttention` 评分。
- **独立薄后继块与非对称 PCGrad**：`sceneLayers`（如 `"[A-L] | M"`）将主干与独立 1 层薄后继块隔离，后继目标采用 EMA 场景编码器的无参逐行单位 RMS 归一化输出；在主干出口对后继梯度相对策略梯度施加非对称 PCGrad 与相对范数截断（`differenceGradCap = 0.2`），确保辅助监督绝不反向压制策略更新。

## 4. 4-Lane 非超订并发与 Lag-1 流水线

系统在 [`host_workers.py`](../src/autospire/host_workers.py) 中按容器 cgroup 配额与宿主核心数计算无超订线程预算（`cpus >= 4` 时满足 `rust + host + 2 <= cpus`）：

| Lane | 线程 / 池 | 职责 | 预算规则 |
| --- | --- | --- | --- |
| **GPU Actor** | `autospire-torch`（CUDA 流优先级 `-1`） | BF16 CUDA Graph 常规桶（`4..64`，按需 `128`）实时采样 | 固定 1 线程 |
| **GPU Learner** | `autospire-learner`（CUDA 流优先级 `0`） | 冻结估值、微批次联合前反向、Moonlight Muon + AdamW 更新 | 固定 1 线程 |
| **Rust 推进池** | `workers.rust` | 批量开局、规则推进、强制链结算与原生帧编码 | `min(24, max(1, cpus - host - 2))` |
| **共享主机池** | `autospire-host`（`workers.host`） | 采集物化、终局汇总、RLOO 预取与 4 路并行 `critic_batches` 打包 | `min(4, max(2, cpus // 3))` |
| **后台维护** | `autospire-housekeeper` | `RoundArena` 分片轨迹回收与指标/事件顺序落盘 | 固定 1 低负载线程 |

[`online.py`](../src/autospire/training/online.py) 采用锁定 `lag = 1` 的双缓冲整轮流水线：`Capture(r+1)` 与 `Update(r)` 并发执行，交替使用双槽 [`VisibleRound`](../src/autospire/torch_model/visible_round.py)，每轮汇合后刷新 Actor 权重；评估轮前干净排空。训练侧通过 `NativeEpisodeSteps` 懒加载 `PyCompletedSlot` 步数据，并在显存预算允许时按 `private` 分组自适应合并多角色微批次。

## 5. Route B 信用分配与特权 Critic

- **同种子整局组与进度标量**：每轮采样多组同种子、同角色、同进阶的整局轨迹（各局独立动作随机流）。进度得分定义为各幕 `幕次 × (实际进入新楼层数 + 10 × Boss 胜场)` 之和除以 `191`，每组至少 2 局合格才参与策略更新。
- **分域优势（Between-Combat RLOO + In-Combat GAE）**：
  - **局外决策**：采用组内留一法（RLOO），本局终局进度减去同组其余合格局均分；平局时局外优势归零，但战斗步仍保留训练信号。
  - **战斗决策**：在单场战斗内基于「当前进度 + 冻结 Critic 预测剩余进度」计算 GAE（`combatLambda = 0.95`），战斗末步衔接战后紧邻决策预测，真实终局衔接最终分数。
  - **阶段平衡**：战斗与局外优势分别按整轮 RMS 归一化，`balancedByPhase` 为两阶段策略损失各分配 50% 权重，并支持分域精确熵正则与 Lag-1 场景下的 PPO-Clip 代理目标。
- **特权 3 头 Critic 与双时间尺度信用**：仅价值头可读取特权列（真实抽牌序列及升级等级、普通/精英遭遇前缀、确定性敌招推演与合法问号房预览），输出 3 个条件 Boss 通关概率头 $(q_1, q_2, q_3)$，经宏观步 GAE（`criticLambda=0.92`）掩码软 BCE 与组内相对损失 $L_{\text{rel}}$（`criticRelativeLossWeight=0.5`）联合监督。Actor 采用战斗内单场 GAE 与非战斗残差因果基线（`betaDecayProgress=0.65`），配合 SAC 风格自适应目标熵与后继头线性退火短路。价值梯度回传至主干时乘以 `0.5`（Critic 头自身保持原尺度），整轮累积后主干/策略/后继按 `3.0`、Critic 头按 `1.5` 分别裁剪。

## 6. BF16 / FP32 / FP64 精度边界

| 计算域 | 精度 | 说明 |
| --- | --- | --- |
| 层间残差、重型线性投影、Actor 整图、EMA 教师、`VisibleRound` 缓存 | **BF16** | CUDA 默认加速路径，降低显存带宽压力；更新成功后从 FP32 主权重刷新副本（副本不落盘） |
| 主权重、优化器状态（Muon + AdamW）、RMSNorm、注意力内部累加、主干最终输出、最终 logits、3 头软 BCE / $L_{\text{rel}}$、损失与 PCGrad 归约 | **FP32** | 保证数值稳定与梯度投影精度；按坐标 FP32 舍入精度判定 PCGrad 可分辨性 |
| 动作采样累计分布（CDF） | **FP64** | 配合 `log1p` 稳定化归一化，防止强偏好下尾部合法候选因浮点舍入丢失 |

## 7. 轻量 C# 桥接边界（`tools/sts2-bridge`）

[`tools/sts2-bridge`](../tools/sts2-bridge/README.md) 是零 Protobuf、零 NuGet 依赖的精简 `.NET 9` 工作区，仅承担三项非训练热路径职责：

1. **静态目录导出（`Sts2Bridge.Headless --static-catalog`）**：从原版 `sts2.dll`（`v0.115.0`）提取卡牌、遗物、药水、敌人与招式静态元数据，供 Rust 模拟器与词表核对。
2. **无头同种子对拍（`Sts2Bridge.Headless`）**：通过标准输入/输出 JSONL 协议（`start_run` / `action` / `state` / `quit`）输出与 `spire_native::encode_public_frame` 对齐的规范化公开状态 JSON，验证 Rust 规则引擎与原版一致性。
3. **实机观战（`Sts2Bridge.LiveMod`）**：将 Steam 原版实机对局（含中途读档）桥接至 `autospire play`（默认 `http://127.0.0.1:8765`），实时展示策略 Top-K 动作概率、Critic 估值，并支持暂停与单步推演。
