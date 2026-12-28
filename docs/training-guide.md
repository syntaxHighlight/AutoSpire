# 训练与运维指南

本指南面向 AutoSpire V4 的日常在线训练、离线软标签预热（Bootstrap）、续训、评估、基准测试与实机观战操作，涵盖硬件档位选择、完整 CLI 速查、YAML 配置参考、检查点与存储策略以及训练诊断指标解读。

相关文档：[系统架构](architecture.md) · [本机与 Colab 训练](colab.md) · [Docker 与服务器部署](docker.md) · [R2 存储与在线面板](r2-dashboard.md) · [性能剖析](profiling.md) · [关键问题与教训](lessons-learned.md) · [RLOO + 战斗 GAE 与特权 Critic 决策](adr/0003-rloo-combat-gae-and-privileged-critic.md) · [V4 架构减法与离线 Bootstrap 决策](adr/0005-v4-simplified-architecture.md)

---

## 硬件档位对比

默认入口 [`configs/autospire.yaml`](../configs/autospire.yaml) 指向 **Colab G4 V4 精悍主力档位**（`scene-l8-d256-v4.yaml` + `rloo-64x4-g4-v4.yaml`），`autospire bootstrap` 默认使用 `scene-l8-d256-v4.yaml` 消费架构无关的 `autospire-bootstrap-v1` 离线软标签语料。V4 主线采用单一现行契约，已彻底移除旧 V2 3 头教师兼容、`SuccessorHead`/`PCGrad` 与在线双模型 `autospire distill`。在线 RL 配置继承 [`configs/training/base.yaml`](../configs/training/base.yaml)（`groupSize: 4`、`rolloutBatchSize: 64`、六角色 `Ironclad / Silent / Defect / Regent / Necrobinder / Fool`、WSD `constant` 学习率 + 32 步预热、每 128 轮 256 种子贪心评估）。

| 工作流 / 档位 | 模型配置 | 架构（层 / 宽 / 头 / MoE / 动作头 / Critic） | MoE 宽（共享 / 角色 / 场景） | 训练配置 / 默认参数 | 规模 | 并发 / 工作量上限 | 基础学习率 / Critic 倍率 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **Colab G4 V4 精悍主力**（默认在线 RL） | [`scene-l8-d256-v4.yaml`](../configs/models/scene-l8-d256-v4.yaml) | `[A-H]`（8 层）· `256` · `4` 头 · 统一 3D `StaticMoEBranch` + 共享条件化 `ActionHead`（4 路轻量输出头）+ 3 层单 MLP 双域 4 头 Critic | `256` / `384` / `256` | [`rloo-64x4-g4-v4.yaml`](../configs/training/rloo-64x4-g4-v4.yaml) | `8192` 轮 · 每轮 `256` 局（`64×4`）· `ppoEpochs: 1` | `256` / `131072` | `0.0009`（双环自适应 LR） / `1.0` |
| **V4 离线软标签预热**（Bootstrap） | [`scene-l8-d256-v4.yaml`](../configs/models/scene-l8-d256-v4.yaml) | 同上（消费 `autospire-bootstrap-v1` 离线语料，经 Rust 确定性重放热启策略与 4 头 Critic） | `256` / `384` / `256` | `autospire bootstrap` CLI 参数 | 默认 `2` epochs · `batch=4096` / `microbatch=512` | Rust 满核重放 | `0.001`（cosine 退火） / `1.0` |

> **说明**：V4 模型 `scene-l8-d256-v4.yaml`（不含词表总参约 **35.1M** / 激活参约 **12.4M**；含完整词表约 **36.4M** / **13.7M**）采用统一 `StaticMoEBranch`（`Shared` 独立整批 GEMM + 角色/场景共享 3D 静态路由，Learner 走 `F.grouped_mm`、Actor CUDA Graph 走 Triton grouped kernel）、共享条件化 `ActionHead` + 4 路轻量线性输出头、单 MLP + 2 路域输出头 Critic、`liger-kernel` 融合 SwiGLU/RMSNorm 与 CUDA BF16 + Pinned Slab + Fail-Fast 单栈；采样期通过独立 CUDA 流异步攒批 Critic 估值直接产出每步 `q1..q4`，彻底取消 `VisibleRound` 与 Phase A。

---

## CLI 速查表

从仓库根目录统一通过 `uv run autospire <子命令>` 执行；纯控制端（申请 Colab、查看 R2 存储、打开本地面板）可加 `--no-default-groups` 跳过 PyTorch 依赖。

| 任务 | 常用命令 | 说明 |
| --- | --- | --- |
| **新训（V4 默认）** | `uv run autospire train R1 --gpu local --model configs/models/scene-l8-d256-v4.yaml --training configs/training/rloo-64x4-g4-v4.yaml` | 启动新在线 RL 实验；拒绝覆盖已有检查点。支持 `--init-curriculum-ascension {0..10}` 指定初始课程前沿、`--critic-warmup-rounds` 覆盖 Critic 校准预热轮数，加 `--debug-validation` 开启逐决策 logP 核对与全量参数有限性校验。 |
| **导出离线 Bootstrap 语料** | `uv run autospire export-bootstrap v4-corpus --teacher <ckpt-or-exp> --storage s3://autospire` | 从冻结检查点导出架构无关的 `autospire-bootstrap-v1` 分片（支持 `--character`、`--min-ascension` / `--max-ascension`、`--episodes-per-pair`、`--shard-size`、`--greedy`），默认自动对第 0 分片做 Rust 确定性重放核对并上传至 `s3://.../bootstrap/<name>`。 |
| **离线软标签预热（Bootstrap）** | `uv run autospire bootstrap v4-bs --dataset v2-r8192-a0a9-12000 --epochs 2 --init-curriculum-ascension 4 --storage s3://autospire` | 默认使用 `scene-l8-d256-v4.yaml`；可重复传入 `--dataset` 合并多个 S3 或本地语料，支持 `--lr`（默认 `0.001`）、`--combat-policy-share`（默认 `0.65`）、`--microbatch-decisions`（默认 `512`）、`--batch-decisions`（默认 `4096`）、`--report-every-shards`（默认 `5`，每 5 分片上报一次窗口指标，`0` 表示仅每 epoch 末上报）、`--init-curriculum-ascension`、`--debug-validation`、`--note` 与 `--dashboard-storage`，产出带 `experimentKind: "bootstrap"` 的 `autospire-checkpoint-v6`。 |
| **从预热检查点接力 RL** | `uv run autospire train v4-rl --model configs/models/scene-l8-d256-v4.yaml --training configs/training/rloo-64x4-g4-v4.yaml --init-from v4-bs --storage s3://autospire` | 仅只读载入 `--init-from` 的模型权重与继承课程进阶，以全新 RL 优化器从第 0 轮起跑（不可与 `resume` 或已有检查点目录混用）；未显式配置 `criticWarmupRounds` 时 CLI 默认自动启用 `8` 轮 Critic 校准预热（`--critic-warmup-rounds` 可覆盖）。 |
| **续训 / 延长轮数** | `uv run autospire resume R1 --gpu local --rounds 8192` | 复用已保存的 `model.json` / `training.json` 与最新完整检查点；`--rounds` 可拉长目标总轮数，`--training` 可替换训练配置并记录调整日志。 |
| **Colab 远端训练 / 预热** | `uv run --no-default-groups autospire train R1 --gpu G4,A100,L4 --max-retries 6 --request-timeout 60` | 按优先级抢占 Colab GPU；`train` / `resume` / `bootstrap` / `export-bootstrap` / `eval` 均支持 `--gpu` / `-s` 远端分发。详见 [本机与 Colab 训练](colab.md)。 |
| **独立评估** | `uv run autospire eval R1 --count 32 --greedy --ascension 0` | 读取最新完整检查点，仅运行公开策略评估全部训练角色（可重复 `--character Ironclad` 指定子集），结果写入独立输出目录，不修改检查点与课程状态。 |
| **在线基准测试** | `uv run autospire bench online bench-01 --rounds 8 --warmup 3 --gpu-telemetry` | 测量端到端在线吞吐与显存；支持 `--checkpoint`、`--timeline`、`--nvtx`、`--cpu-profile`、`--memory-snapshot`。详见 [性能剖析](profiling.md)。 |
| **实机推理与观战** | `uv run autospire play R1 --host 127.0.0.1 --port 8765` | 启动本地 HTTP 推理与人类观战面板（暂停/单步/调速/Top-K 候选展示），配合 `tools/sts2-bridge/Sts2Bridge.LiveMod` 使用。 |
| **本地训练面板** | `uv run --no-default-groups autospire dashboard --open --host 127.0.0.1 --port 7860` | 按偏移量增量直读 `events.jsonl` 并渲染 ECharts 图表（支持 RL 与 Bootstrap 实验）；可用 `--dir` 指向单个或多个实验目录。 |
| **存储管理** | `uv run --no-default-groups autospire storage ls`<br>`uv run --no-default-groups autospire storage watch R1 --storage s3://autospire`<br>`uv run --no-default-groups autospire storage rm R1` | 列出、实时监控或清理本地 / S3 / R2 实验产物。详见 [R2 存储与在线面板](r2-dashboard.md)。 |
| **模型参数面板** | `uv run autospire model-info --vocabulary-from .local/runs/train/R1/checkpoints/round-0` | 只读打印模型结构与各模块参数占比；传入 `--vocabulary-from` 后计入完整词表嵌入参数量。 |
| **导出模型结构 JSON** | `uv run autospire preview` | 无需训练权重（需已构建本地 Rust 原生扩展），导出 `.local/previews/<模型名>-training.json`（加 `--view sampling` 查看在线采样路径），在线与本地面板均内置交互式模型结构图。 |
| **轻量采集冒烟** | `uv run autospire collect smoke-01 EXAMPLE-SEED --budget 120` | 用均匀随机合法策略跑通 Rust 引擎、词表安装与终局闭环，输出 JSON 摘要。可用 `AUTOSPIRE_CHARACTER` / `AUTOSPIRE_ASCENSION` 覆盖开局。 |

### `.local/runs/` 目录约定

当位置参数只传裸名称（如 `R1`）时，命令自动归入 `.local/runs/`；传入带 `/` 的相对路径（如 `./R1`）或绝对路径时，直接使用指定目录：

| 命令 | 默认运行目录 |
| --- | --- |
| `autospire train <名称>` | `.local/runs/train/<名称>` |
| `autospire bootstrap <名称> --dataset <语料>…` | `.local/runs/train/<名称>`（本地 `train --init-from <名称>` 可直接按裸名引用） |
| `autospire export-bootstrap <名称> --teacher <来源>` | `.local/runs/bootstrap/<名称>`（可用 `--output` 覆盖） |
| `autospire resume <名称>` | 复用 `.local/runs/train/<名称>` 下的配置与最新完整检查点 |
| `autospire eval <名称>` | `.local/runs/train/<名称>/eval/<评估编号>/`（可用 `--output` 覆盖） |
| `autospire collect <名称> <种子>…` | `.local/runs/collect/<名称>` |

---

## 模型与训练 YAML 配置参考

支持配置的命令可通过 `--config PATH` 替换默认入口 [`configs/autospire.yaml`](../configs/autospire.yaml)，或通过 `--model PATH`、`--training PATH` 独立覆盖。

### 模型配置（`configs/models/scene-l8-d256-v4.yaml`）

| 字段 | 默认值（V4 主力） | 含义 |
| --- | --- | --- |
| `width` / `heads` | `256` / `4` | 公共场景 Transformer 特征宽度与注意力头数（每头 64 维匹配 Triton `PackedSceneAttention` `BLOCK_D=64`）。 |
| `sceneLayers` | `"[A-H]"` | 8 层独立策略主干（V4 已移除后继块语法与 `SuccessorHead`）。 |
| `precision` | `bfloat16` | 统一两层混合精度：FP32 主权重/状态/Loss/Head/RMSNorm + BF16 激活与矩阵计算（CUDA 训练强制 BF16 + Pinned Slab + Fail-Fast 单栈）。 |
| `characterExperts` | `layers: "[A-H]"`、`sharedWidth: 256`、`expertWidth: 384`、6 角色 | 全 8 层 Actor + 3 层 Critic 启用统一 `StaticMoEBranch`：独立 `Shared(256)` 整批 GEMM 叠加 3D 角色专家 `[6, ...]`。 |
| `sceneExperts` | `layers: "[A-H]"`、`expertWidth: 256`、`scenes: [combat, card_select, map, meta]` | 全 8 层 Actor + 3 层 Critic 叠加 3D 场景专家 `[4, ...]`（活跃前馈宽 `256+384+256=896`），由引擎 `scene_kind` 确定性路由。 |
| `noncombatMapDepth` | `5` | 非战斗场景（商店/篝火/奖励/事件）保留的前方可达地图跳数；`0` 表示隐藏。 |
| `logitSoftcap` | `24.0` | 在共享条件化 `ActionHead` 4 路轻量输出头的 `log_softmax` 前施加 $C\tanh(z/C)$，采样与训练对称生效，防止策略过度尖锐。 |
| `critic` | `layers: 3`、`readoutLayers: 1` | 特权 Critic 深度与共享读出 MLP 层数；V4 固定接 2 路轻量域输出头（`combat` / `between`），每路输出 `6 角色 × 4 条件 Boss 头`。 |

### 训练配置（`configs/training/base.yaml` 与 `rloo-64x4-g4-v4.yaml`）

| 字段 | 默认值（`base.yaml` / `rloo-64x4-g4-v4.yaml`） | 含义 |
| --- | --- | --- |
| `rounds` / `groupsPerRound` / `groupSize` | `8192` / `64` / `4` | 总训练轮数、每轮同种子组数、每组局数。每组至少 2 局合格才参与局外 RLOO 更新。 |
| `ppoEpochs` / `targetKl` | `1` / `0.02` | 每轮在同批数据上的重算 epoch 数与（多 epoch 时的）KL 早停阈值。 |
| `rolloutConcurrency` / `rolloutBatchSize` / `rolloutBatchWorkLimit` | `256` / `64` / `131072` | Rust 原生采集并发局数、Actor 凑批目标宽度与单批工作量上限。 |
| `trainingMemoryBudgetMiB` | 省略（CUDA 取 `max(总显存 85% - 1 GiB, 总显存 - 8 GiB)`，CPU 取 `12288`） | 联合前反向的设备活跃显存规划上限，可由环境变量 `AUTOSPIRE_TRAINING_MEMORY_BUDGET_MIB` 覆盖。 |
| `learningRate` / `learningRateSchedule` / `warmupUpdates` / `weightDecay` | `0.0009` / `constant` / `32` / `0.01` | Moonlight Muon（仅作用于 Actor 场景主干 Transformer 隐藏层 `scene.blocks.*`，原生支持 3D `StaticMoEBranch`）+ 伴随 AdamW（覆盖输入编码器、动作头及全部 Critic 参数，其中 Critic 3D 专家按活跃切片稀疏更新）的基础学习率、调度策略、预热步数与解耦权重衰减。 |
| `adaptiveLr` | `true`（亦支持对象细调） | 双环自适应学习率：内环跟踪 `approx_kl` EMA（默认目标 `0.004`）微调 `lr_scale`，外环按留出评估平台（`patience=3`）逐级降温 `lr_cap` 与 `desiredKl`，课程晋升自动重置。 |
| `criticLearningRateMultiplier` / `maxGradNorm` / `criticMaxGradNorm` / `criticTrunkGradScale` | `1.0` / `1.2` / `1.5` / `0.5` | Critic 学习率倍率（Critic 全量走 AdamW）、主干/策略梯度裁剪上限、Critic 头独立裁剪上限，以及价值梯度回传主干的缩放系数（RL 4 头 Critic 损失已按活跃头数归一化）。 |
| `criticWarmupRounds` | `0`（`--init-from` 时 CLI 默认 `8`） | 在线 RL 开局的 Critic 校准预热轮数：预热轮内冻结 Actor 参数更新并临时阻断 Critic 梯度回传主干（`criticTrunkGradScale = 0`），同时跳过 `adaptiveLr` 与 `adaptiveEntropy` 统计更新，仅让 Critic 适应策略在线分布并预热 AdamW 矩，随后无缝解冻联合训练。 |
| `combatPolicyShare` / `adaptiveEntropy` | `0.65` / `{combatTarget: [0.40, 0.22], betweenCombatTarget: [0.35, 0.20]}` | 战斗与局外策略损失占比，以及分阶段 SAC 风格目标熵对偶控制；目标支持单值或 `[start, min]` 区间（联动 `adaptiveLr` 降温进度平滑收紧）。 |
| `criticLambda` / `combatLambda` / `combatTerminalMix` | `null` / `null` / `0.15` | 宏观步 TD($\lambda$) 与战斗内 GAE $\lambda$；省略时默认固定 `0.985`，显式设 `null` 时按 `(角色, 进阶)` 严格使用上一轮已提交的单幕非战斗步数与单场战斗步数 EMA 因果自适应计算（范围 `[0.92, 0.995]`）；`combatTerminalMix` 控制战斗内混入无自举终局残差的比例 $\alpha \in [0, 1]$。 |
| `pureVictory` | `false` | 设为 `true` 切入纯通关终局回报模式（`floor_scale = 0`，仅按最终胜利打分），关闭时使用平稳里程碑权重（A0–A9 `(0.03, 0.07, 0.90)` / A10 `(0.03, 0.07, 0.18, 0.72)`，`floor_scale = 0.02`）。 |
| `rolloutCharacters` / `curriculum` / `evaluation` | 六角色 / `maxAscension: 10`, `promotionWinRate: 0.6`, `roleExplorationFraction: 0.25` / 每 `128` 轮 `256` 种子贪心 | 多角色轮转、按留出胜率逐级晋升进阶（连续 2 次 256 种子合并胜率 ≥ 60% 且单次 ≥ 55%）与角色自适应抽样配置；评估中触发 `decisionBudget` 步数耗尽计作败局（真正引擎异常或超时仍严格拦截）。 |

---

## 检查点、存储与跨机恢复

### 检查点格式与校验（`autospire-checkpoint-v6`）

- **发布时机**：第 0 轮初始化、周期性检查点（`--checkpoint-every-rounds` 或配置 `checkpointEveryRounds`，默认每 `64` 轮）、S3 里程碑归档（`--checkpoint-archive-every-rounds` 或配置 `checkpointArchiveEveryRounds`，默认每 `1024` 轮，设为 `0` 关闭）、评估触发课程晋升、离线 Bootstrap 完成，以及正常结束或 `Ctrl+C`（`SIGINT`，等待在途更新完成并以状态码 `130` 退出）时原子发布。本地 `checkpoints/` 仅保留最新一份完整的 `round-N/`（待上传归档在确认前持续受保护）；S3/R2 远端除滚动保留最近 2 份完整检查点外，持久化并永久保留已标记永久归档资格的里程碑检查点（不会因后续修改归档间隔而被撤销）。
- **格式契约**：检查点格式升级为 **`autospire-checkpoint-v6`**，仅服务 V4 单一契约（统一 3D `StaticMoEBranch`、共享条件化 `ActionHead`、单 MLP 双域 4 头 Critic，不兼容历史 V2/V3 检查点；跨代成果统一经 `autospire-bootstrap-v1` 语料传递）。`checkpoint.json` 以明文记录不可变 `trainingConfiguration`、模型结构、优化器类型、词表身份（含嵌入 `symbols` / `moves`）、显式 `archived` 标志、`evaluated_openings`、`experimentKind`（离线预热检查点标为 `"bootstrap"`，禁止 `autospire resume` 续训，仅供 `autospire train --init-from` 接力 RL）以及 `adaptiveEntropyState`、`adaptiveScheduleState`（含因果步数 EMA）和 `adaptiveLrState`。续训与发布阶段由 `verify_checkpoint_tensors` 严格校验全局 `optimizer.step`、主权重、3D 专家与共享参数的 AdamW 矩、稀疏活跃专家步数、Muon 动量以及所有张量的形状、dtype 与数值有限性。`autospire export-bootstrap --teacher`、`autospire train --init-from` 与 `autospire play` 仅只读读取 `checkpoint.json` 与 `model.pt`，不依赖 `optimizer.pt`。
- 周期保存通过连续 pinned buffer 合并大块 D2H 将主权重与优化器状态复制到独立 CPU 快照，再交给后台写盘；归档轮一经入队即受保护，仅在远端上传确认成功后才解除，损坏或资格未知的目录一律保留现场不清理。自动选轮按用途区分：**续训与评估**要求 `model.pt`、`optimizer.pt` 与 `checkpoint.json` 三件齐全；**只读加载**（`--teacher` / `--init-from` / 观战）本地与 S3 统一仅要求 `model.pt` 与 `checkpoint.json` 两件齐全。恢复时优先采用选中清单内绑定的 `trainingConfiguration`。
- **评估断点续跑**：若评估中途失败或被中断，已完成的角色摘要会随 `evaluation_receipts` 写入清单；恢复后自动校验策略、轮次、角色、进阶、随机数实现与留出种子，仅补齐缺失角色后再推进课程状态。

### 三类存储参数的区别

| 参数 | 作用范围 | 典型用途 |
| --- | --- | --- |
| `--storage <根目录>`（或环境变量 `AUTOSPIRE_STORAGE`） | 统一管理多个跨机实验与离线 Bootstrap 语料的根目录，实验映射到 `<根目录>/experiments/<实验名>/`（本地为 `<根目录>/<实验名>/`），语料映射到 `bootstrap/<语料名>/`。 | Colab / 远端训练与离线预热一键同步到 R2/S3（如 `s3://autospire`）或挂载盘。 |
| `--checkpoint-store <持久目录>` | 仅对单个实验单向镜像 `round-N/`（保留最近 2 份完整目录），新会话可通过 `resume <名称> --checkpoint-store <持久目录>` 恢复。 | 临时机器或本地磁盘与独立挂载盘之间的单实验检查点持久化。 |
| `--dashboard-storage <目标>` | 仅同步轻量训练面板数据（`events.jsonl` 与汇总），不上传大体积模型与优化器权重。 | 搭配公开或私有在线面板实时查看 RL 与 Bootstrap 曲线。详见 [R2 存储与在线面板](r2-dashboard.md)。 |

---

## 解读训练诊断指标

训练与预热过程中的每轮指标写入实验目录下的 `events.jsonl` 与 `rollouts/attempt-*/metrics.json`，可在终端面板或 `autospire dashboard` 中实时查看：

每次训练采集将组证据原子写入 `rollouts/attempt-*/groups.json`，其中 `groups` 数组按计划顺序排列。`rloo_group.path` 指向这份文件，事件中的 `group` 从 1 开始编号。若中断时已收到部分对局结果，清单只保留已完成组，未完成组为 `null`。在线基准仅接受无失败、无重试且组、槽位与步数一致的完整清单。

- **`rloo_group`**：记录同种子组的合格局数、胜场、平均楼层、原生进度（`mean_native_progress`，各幕按权重 `1.0 / 1.5 / 2.0` 对 `楼层数 + 10 × Boss 胜场` 求和后除以 `115`，A10 为 `137`）与训练回报（`mean_return`，平稳里程碑或 `pureVictory` 回报）。整轮批处理、CUDA Graph 命中与采样期异步 Critic 攒批统计查看 `metrics.json` 中的 `onlineRecipeBatching`。
- **`credit_diagnostics` 与 4 头 Critic**：分别统计战斗与局外在归一化前的 `advantage_rms` 与 Critic 价值预测质量；`by_progress` 按决策前进度分桶统计，解释方差以整局回报 $Y_i$ 为基准，并汇报逐桶经验最优控制变量权重 `optimal_beta`。4 头 Critic 额外汇报三幕第二首领指标 `critic_q4_loss` / `critic_q4_ev` / `critic_q4_mc_ev`（仅在 A10 激活）以及步数自适应产生的 `effective_critic_lambda` / `effective_combat_lambda`。
- **自适应优化与离线 Bootstrap 指标**：启用双环自适应学习率与动态熵地板时，每轮摘要记录 `lr_scale`、`lr_cap`、`desired_kl` 与实时目标熵 `combat_entropy_target` / `between_combat_entropy_target`；`autospire bootstrap` 实时发出 `bootstrap_started` / `bootstrap_epoch_committed` / `bootstrap_completed` 面板事件，记录 `bootstrap_policy_kl`、`bootstrap_combat_policy_kl`、`bootstrap_between_combat_policy_kl`、`bootstrap_critic_bce`、`learning_rate`、`replay_seconds` 与 `update_seconds`，并在终端与 Dashboard 自动展示对应曲线。
- **梯度裁剪指标**：分别通过 `actor_gradient_norm` / `actor_gradient_clip_scale` 与 `critic_gradient_norm` / `critic_gradient_clip_scale` 报告主干/策略与 Critic 头的裁剪前范数及缩放系数。
- **`max_behavior_log_probability_error`**：开启 `train --debug-validation` 后，按训练批次重算每步动作的 logP 并与在线采样记录逐一核对（默认内置容差 `0.005`），同时启用每步全量参数与优化器状态有限性检查，用于快速定位采样路径与训练路径的数值漂移。
- **GPU 遥测（`summary.gpu` 与 `gpu-summary.json`）**：在 CUDA 环境下（Colab 或设置 `AUTOSPIRE_REVISION` 时默认开启），按设备 UUID 采样利用率、功耗与显存；`AUTOSPIRE_GPU_TELEMETRY=0` 可关闭，`=1` 强制要求监控可用。
