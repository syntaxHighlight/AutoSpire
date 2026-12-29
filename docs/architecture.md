# AutoSpire 系统架构

AutoSpire 面向 *Slay the Spire 2*（**v0.115.0**，含 6 角色与 330 项真实怪物招式词表）构建端到端在线强化学习与离线软标签预热系统。系统以进程内 Rust 模拟器 [`vendor/spire-sim`](../vendor/spire-sim) 作为主线训练、预热重放与评估引擎，通过零拷贝 PyO3 边界与 4-lane 非超订流水线驱动 PyTorch CUDA BF16 Fail-Fast 单栈训练；CPU 路径仅保留最小单测与实机 `autospire play` 推理；原版 `sts2.dll` 仅在本地目录导出、同种子对拍与实机观战时由轻量 C# 桥接 [`tools/sts2-bridge`](../tools/sts2-bridge/README.md) 接入。

相关文档：[训练指南](training-guide.md) · [关键问题与教训](lessons-learned.md) · [ADR-0001 引擎与桥接](adr/0001-rust-sim-and-thin-csharp-bridge.md) · [ADR-0002 无状态配方策略](adr/0002-stateless-markov-recipe-policy.md) · [ADR-0003 信用分配与特权 Critic](adr/0003-rloo-combat-gae-and-privileged-critic.md) · [ADR-0004 V3 场景 MoE 与演进](adr/0004-v3-scene-moe-and-distillation.md) · [ADR-0005 V4 架构减法与离线 Bootstrap](adr/0005-v4-simplified-architecture.md) · [ADR-0006 V5 训练设计](adr/0006-v5-rloo-and-value-design.md) · [ADR-0007 牌堆与运行记忆](adr/0007-direct-pile-groups.md)

## 1. 端到端系统数据流

```mermaid
flowchart LR
    subgraph Train["主线训练与评估 (CUDA BF16 Fail-Fast 单栈)"]
        SIM["Rust spire-sim (v0.115.0)"]
        SSOT["PyO3 SSOT (零拷贝帧借用 + 单通路由/Critic 打包)"]
        ACTOR["Actor Lane (BF16 CUDA Graph 采样 + 异步攒批 Critic 估值)"]
        LEARNER["Learner Lane (Lag-1 零 Phase A 联合更新 · liger-kernel + 分组矩阵乘)"]
        HOST["Host Pool (物化 / 信用分配 / 单 Pinned Slab 打包)"]
        HK["Housekeeper (RoundArena 回收 + 指标落盘)"]
        SIM <-->|"批量推进 / 稀疏列 / 候选序号"| SSOT
        SSOT -->|"零拷贝 int32 / float 视图"| ACTOR
        ACTOR -->|"整轮轨迹 + logP + 单步胜率"| HOST
        HOST -->|"单次 Pinned Slab H2D"| LEARNER
        LEARNER -->|"刷新 Actor + 4 层 Critic 权重"| ACTOR
        LEARNER --> HK
    end

    subgraph Bootstrap["离线预热 (Actor 蒸馏 + Critic 预热)"]
        CORPUS["autospire-bootstrap-v2 语料"]
        BS["autospire bootstrap (Rust 重放 + 动作分布 Forward-KL + 终局 Critic BCE)"]
        CORPUS --> BS
    end

    subgraph Ops["持久化与观测"]
        S3["本地检查点 / S3 镜像 (autospire-checkpoint-v7)"]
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

- **单一权威信息源（SSOT）**：Rust [`spire_native`](../vendor/spire-sim/spire_native/src/training/) 统一维护场景区块、关系类型、叶子折叠、卡牌分组和运行记忆配方与确定性场景路由规则；[`training_vocabulary.py`](../src/autospire/engine/training_vocabulary.py) 合并原生注册表、公开模板、版本快照与 [`v115-mechanisms.json`](../data/static/v115-mechanisms.json)，在启动时经 `install_recipe_vocabulary` 一次性下发至 Rust 并预编译 `(monster_class, state_symbol) -> u32` 招式查找表，会话共享不可变分配。
- **零拷贝帧借用与热路径减法**：[`spire_native`](../vendor/spire-sim/spire_native/src/training/) 直接在 Rust 工作线程中推进 Campaign、执行强制链与编码稀疏列。V4 移除了已退役的实体连续性 `Settlement::Proof`（`pairs`/`removed`）与每步无人消费的 `CompiledLayout::layout_graph` 预构建，重写常规战斗步零 `CombatState::clone()` 的 `next_turn_draw_count`，拆分 `SectionCache::map` 幕级静态拓扑与房级访问态，将 Actor `scene_experts` 路由预检与单通 Critic 锚点/私有批打包（含帧级 `hidden_map` 缓存与 CSR 直拼）下沉 Rust，并将 `sim_destroy` 移出锁交由后台线程异步回收。Python 侧按字节长度借用只读连续 `int32` / 浮点列，由 [`rollout.py`](../src/autospire/engine/rollout.py) 的 `RoundArena` 持有整轮帧生命周期。
- **确定性与精确 RNG**：训练与离线 Bootstrap 重放默认采用 `standard_unlocked` 与精确 RNG 模式 `exact`（`native_v1`）。每次实质动作（含 `SELECT_ONE` / `FINISH_SELECTION` / `CANCEL`）产生唯一已结算后继，单候选步由 Rust 自动推进。
- **单 Slab 打包与 CUDA Fail-Fast 单栈**：CUDA 训练强制 **BF16 + Pinned Slab + 融合算子单栈**，缺失必需前提（如非 Pinned 传输、未满足静态路由契约）时立即 Fail-Fast 抛错，严禁静默跌回慢路径。`AUTOSPIRE_RUST_FRAME_MIB` 默认自适应为 `min(16384, max(2048, 物理内存/4))` MiB，约束原生帧保留分配。

## 3. 模型前向与无状态马尔可夫表示

```mermaid
flowchart TD
    IN["公开帧稀疏记录 (无状态马尔可夫 + 4 类场景 + 确定性后果特征)"] --> ENC["EntityRecipeEncoder (DualEmbeddingBag + Entity SwiGLU)"]
    ENC --> SCENE["SceneEncoder (1 层叶子折叠 + 有向关系绑定)"]
    SCENE --> TRUNK["Scene Transformer (12 层 · 宽 384 · 6 头)"]
    TRUNK --> ACT["2 层候选交互 → 可学习分组池化 → 类别交互"]
    ACT --> JOINT["类别概率 × 类内条件概率"]
    TRUNK -->|"停止梯度"| CRIT["4 层 Dense Critic → 最终胜率"]
    PRIV["训练专用特权信息"] --> CRIT
```

- **无状态马尔可夫公开状态与引擎确定性后果**：所有跨房间的确定性公开运行状态（生命、金币、遗物计数、全幕静态地图反向 DP 摘要 `map_summary`、牌组与选择上下文等）直接随每步观察发布，策略无需维护跨步递归状态，天然消除在线采样与离线重算之间的时序偏移。Rust `spire-sim` 确定性输出 4 类 `scene_kind`（`combat` / `card_select` / `map` / `meta`）、`PLAY_CARD` 候选精确后果（伤害/破甲/击杀/AOE/格挡/回费/抽牌/自伤回血）、`END_TURN` 承伤/致死预览与局外牌库/路径摘要；实机 Bridge 缺失字段平滑按 `Absent` 退化。
- **[卡牌分组与运行记忆](adr/0007-direct-pile-groups.md)**
  - 战斗中，抽牌堆、弃牌堆和消耗堆的各个卡牌分组直接进入主干。保留张数、已知顺序以及合法动作所引用实例的精确地址。默认隐藏地图节点、永久牌组与运行记忆。
  - 非战斗场景保留永久牌组。地图旅行保留全部可达节点，其余场景按 `noncombatMapDepth`（默认 5）限制地图前瞻深度。完整的 `run_memory` 包含四行，分别记录药水掉落率、允许商店和禁止商店时的两套问号房分布、其他运行状态。
- **特化与共享**　[默认模型](../configs/models/scene-l12-d384-v5.yaml)的前四层按角色路由（共享 640 + 角色 512），中间四层全共享（1152），后四层按场景路由（共享 896 + 场景 256）。Critic 全部使用宽 1152 的共享前馈层。
- **独立分层动作头**　原生引擎给每个候选分配决策内的组号。战斗和奖励按操作区分，地图移动细分到目的地公开房型，商店购买细分到卡牌、遗物、药水和删牌服务。无明确类别时归为单组。候选先经 2 层 `CrossActionAttention` 交互，再按场景可学习注意力池化聚合同组动作，随后做类别间注意力。两个读出分别归一化，最终对数概率相加。采样、贪心、PPO 与离线蒸馏共用同一联合分布和原生候选序号。
- **胜率 Critic**　以当前公开主干、训练专用特权信息及角色、场景、进阶和幕为输入。四层共享 Transformer 和单读出给出胜率 logit。公开表示与实体嵌入均阻断价值损失的反向梯度。

## 4. 4-Lane 非超订并发、采样期异步 Critic 估值与 Lag-1 零 Phase A 流水线

系统在 [`host_workers.py`](../src/autospire/host_workers.py) 中按容器 cgroup 配额与宿主核心数计算无超订线程预算（`cpus >= 4` 时满足 `rust + host + 2 <= cpus`）：

| Lane | 线程 / 池 | 职责 | 预算规则 |
| --- | --- | --- | --- |
| **GPU Actor** | `autospire-torch`（CUDA 流优先级 `-1`） | BF16 CUDA Graph 常规桶（`4..64`，按需 `128`）实时采样，并在回传动作后异步攒批执行 Critic 估值 | 固定 1 线程 |
| **GPU Learner** | `autospire-learner`（CUDA 流优先级 `0`） | 零 Phase A，直接执行按 `(character, scene)` 聚簇的 Phase B 联合前反向与 Moonlight Muon + AdamW 更新 | 固定 1 线程 |
| **Rust 推进池** | `workers.rust` | 批量开局、规则推进、强制链结算、场景路由预检与单通 Critic 私有打包 | `min(24, max(1, cpus - host - 2))` |
| **共享主机池** | `autospire-host`（`workers.host`） | 采集物化、终局汇总、列式 NumPy 信用分配、报告张量构造与单 Pinned Slab 预取 | `min(4, max(2, cpus // 3))` |
| **后台维护** | `autospire-housekeeper` | `RoundArena` 分片轨迹回收与指标/事件顺序落盘 | 固定 1 低负载线程 |

[`online.py`](../src/autospire/training/online.py) 采用锁定 `lag = 1` 的流水线：`Capture(r+1)` 与 `Update(r)` 并发执行，且纯 CPU 阶段的 `finalize_capture(r)` 在 `Capture(r)` 结束即刻后台派发以重叠下一轮采样，消除轮末 GPU 气泡；每轮汇合后同步刷新 Actor 与 4 层 Critic 权重，评估轮前干净排空。

- 采样时先把动作交给 Rust 结算，再用同版本 Critic 异步攒批估值。冻结的采样值与决策键一一对应。评估和实机推理不请求特权输入。
- Learner 在主机完成信用分配与显存预算分批，使用 Pinned Slab 传送列数据。Lag-1 下首个小批也要检查 KL，超限时停止本轮剩余更新。
- 评估按角色保留收据，只有完整面板才汇总角色等权整局胜率。训练按当前课程进阶评估，独立评估使用固定对照难度。超预算或引擎失败的轨迹不作为失败标签。

## 5. 分角色课程与离线预热

[ADR-0006](adr/0006-v5-rloo-and-value-design.md) 说明算法选择和证据边界。[默认训练配置](../configs/training/rloo-192x2-g4-v5.yaml)每轮 192 组，每组 2 局（共 384 局/轮）。同组共享角色、种子与进阶，各局独立采样。至少两个合格终局才能使用该组。

- 角色固定均分，统一从 A0 起步并在 Round 0 初始定级，按角色独立升阶。当前进阶、历史轮转与按胜率加权的份额为 70%、10%、20%。满足条件后从当前进阶名额中预览下一进阶。常规晋级使用连续两期完整贪心评估和等局权重的采样期 Critic EV、BSS；完整贪心胜率 ≥ 85% 时单次免除连续期数与 Critic 门控并自动级联续测 $A_{n+1}$，详见[训练指南](training-guide.md#课程与升阶)。
- 终局胜负 `Y` 取 1 或 0。每个状态以 `Y` 做 `1/sqrt(L_i)` 温和逆局长加权的 Monte Carlo 二元交叉熵监督。楼层、首领和剩余生命只用于诊断。
- 局外优势为 `Yᵢ − Vᵢₜ − 0.20 × (Ȳ₋ᵢ − Vᵢ₀)`。战斗使用同场 GAE，λ 为 0.985，末步衔接战后估值或真实终局。优势按战斗与局外分域 RMS 归一化。
- PPO 每轮 1 个 epoch、4 个小批，战斗与局外份额为 65% 和 35%。Actor 与 Critic 的学习率分别按实际更新次数预热（Critic 倍率 2.0），调度状态随优化器保存。
- `autospire-bootstrap-v2` 通过种子与动作序号重放教师对局，以全体合法动作联合对数概率蒸馏 Actor，并同步使用真实终局 `Y` 预热停止梯度的特权 Critic。随后在线前 8 轮对齐学生策略分布。

## 6. BF16 / FP32 / FP64 精度边界

| 计算域 | 精度 | 说明 |
| --- | --- | --- |
| 层间残差、线性投影、专家分支、SwiGLU、Actor 整图与采样期异步 Critic 估值 | **BF16** | CUDA 训练要求 BF16 计算。每次成功更新后，从 FP32 主权重刷新计算副本，包括外围 `FrozenLinear`。副本不写入存档。 |
| 主权重、优化器状态（Moonlight Muon + AdamW）、CUDA `DualEmbeddingBag` 的权重、系数、累加与权重梯度、RMSNorm 和注意力内部累加、主干最终输出、归一化前的动作向量、最终 logits、胜率 BCE 与损失归约 | **FP32** | 场景摘要和动作头场景 FiLM 的重复行梯度在 FP32 中汇总。Actor 和 Critic 分别按 `maxGradNorm` 和 `criticMaxGradNorm` 裁剪梯度。 |
| 动作采样累计分布（CDF） | **FP64** | 配合 `log1p` 稳定化归一化，防止强偏好下尾部合法候选因浮点舍入丢失 |

Actor [静态采样](../src/autospire/torch_model/static_actions.py)与 Learner 都以 FP32 累加动作和操作数，经过动作 RMSNorm 后再舍入到 BF16，供动作头投影使用。

CUDA 采样和训练都从实体嵌入主权重按行取值，在双通道加权和完成后转为计算精度。CUDA 静态 Actor 在每头宽 64、BF16 且启用 Triton 时复用训练主干的 32 × 32 注意力分块。每次图重放都用设备上的当前场景边界重建分块表，各层共用，空闲分块在核内提前返回。动作头沿用原有分段注意力。实测误差与已知精度边界见[关键问题与教训](lessons-learned.md)。

CUDA Learner 在 SM89 上按主机已有的专家边界切片做矩阵乘（`_SlicedMM` + `liger_swiglu`），SM90+ 等其他 CUDA 设备用原生 `F.grouped_mm`。Actor 静态图使用 Triton 分组投影。

SM89 的[共享前馈层](../src/kernels/v4_ops.py)在输入与权重均为连续 BF16 矩阵、模型宽度为 256 或 384、隐藏宽度为 64 的倍数时，按批次大小选择融合路径。需要梯度时，至少 2,048 行才把 SwiGLU 的前向和反向分别与相邻的矩阵乘融合，保留中间 BF16 舍入。无需梯度时，从 1,024 行开始融合前向，省去保存门控和上投影的中间张量。

打包自注意力使用 32 × 32 分块且每头宽度为 64 时，长度不超过 32 的场景由一个线程块计算 Q、K、V 三组梯度。长场景与 Critic 的跨序列读出继续分开计算查询梯度和键值梯度。

## 7. 轻量 C# 桥接边界（`tools/sts2-bridge`）

[`tools/sts2-bridge`](../tools/sts2-bridge/README.md) 是零 Protobuf、零 NuGet 依赖的精简 `.NET 9` 工作区，仅承担三项非训练热路径职责：

1. **静态目录导出（`Sts2Bridge.Headless --static-catalog`）**：从原版 `sts2.dll`（`v0.115.0`）提取卡牌、遗物、药水、敌人与招式静态元数据，供 Rust 模拟器与词表核对。
2. **无头同种子对拍（`Sts2Bridge.Headless`）**：通过标准输入/输出 JSONL 协议（`start_run` / `action` / `state` / `quit`）输出与 `spire_native::encode_public_frame` 对齐的规范化公开状态 JSON，验证 Rust 规则引擎与原版一致性。
3. **实机观战（`Sts2Bridge.LiveMod`）**：将 Steam 原版实机对局（含中途读档）桥接至 `autospire play`（默认 `http://127.0.0.1:8765`），通过仅采样策略权重（无特权 Critic 输入，估值栏无值时显示 `—`）实时展示 Top-K 动作概率，并支持游戏线程暂停与单步许可令牌推演；尚未接入的阶段明确暂停并上报原因。
