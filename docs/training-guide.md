# 训练与运维指南

本指南面向 AutoSpire v1.0.0 的日常训练、续训、评估、基准测试与实机观战操作，涵盖硬件档位选择、完整 CLI 速查、YAML 配置参考、检查点与存储策略以及训练诊断指标解读。

相关文档：[系统架构](architecture.md) · [本机与 Colab 训练](colab.md) · [Docker 与服务器部署](docker.md) · [R2 存储与在线面板](r2-dashboard.md) · [性能剖析](profiling.md) · [关键问题与教训](lessons-learned.md) · [RLOO + 战斗 GAE 与特权 Critic 决策](adr/0003-rloo-combat-gae-and-privileged-critic.md)

---

## 硬件档位对比

默认入口 [`configs/autospire.yaml`](../configs/autospire.yaml) 指向 L4 档位（`scene-l8-d256-l4.yaml` + `rloo-32x4-l4.yaml`）。所有训练配置均继承 [`configs/training/base.yaml`](../configs/training/base.yaml)（`groupSize: 4`、`rolloutBatchSize: 64`、六角色 `Ironclad / Silent / Defect / Regent / Necrobinder / Fool`、WSD `constant` 学习率 + 32 步预热、每 128 轮 64 种子贪心评估）。

| 硬件档位 | 模型配置 | 架构（层 / 宽 / 头 / MoE 层） | MoE 宽（共享 / 专家） | 训练配置 | 轮数 | 每轮局数（组×局） | `ppoEpochs` / `targetKl` | 并发 / 在途上限 | 凑批等待 / 工作量上限 | 基础学习率 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **L4 24G**（默认 / Colab 12 vCPU） | [`scene-l8-d256-l4.yaml`](../configs/models/scene-l8-d256-l4.yaml) | `[A-H] \| I` · `256` · `8` 头（每头 32）· `[E-H]` | `224` / `448` | [`rloo-32x4-l4.yaml`](../configs/training/rloo-32x4-l4.yaml) | `2560` | `128`（`32×4`） | `1` / — | `128` / `128` | `4 ms` / `65536` | `0.00045` |
| **A100 40/80G**（Colab 12 vCPU） | [`scene-l16-d384-a100.yaml`](../configs/models/scene-l16-d384-a100.yaml) | `[A-P] \| Q` · `384` · `6` 头（每头 64）· `[I-P]` | `320` / `640` | [`rloo-32x4-a100.yaml`](../configs/training/rloo-32x4-a100.yaml) | `2560` | `128`（`32×4`） | `1` / — | `128` / `128` | `4 ms` / `98304` | `0.00038` |
| **RTX 5090 32G**（25 核 Xeon 8470Q） | [`scene-l12-d384-5090.yaml`](../configs/models/scene-l12-d384-5090.yaml) | `[A-L] \| M` · `384` · `6` 头（每头 64）· `[G-L]` | `320` / `640` | [`rloo-48x4-5090.yaml`](../configs/training/rloo-48x4-5090.yaml) | `2560` | `192`（`48×4`） | `2` / `0.015` | `144` / `144` | `2 ms` / `98304` | `0.00045` |
| **Colab G4**（RTX PRO 6000 96G / 48 vCPU） | [`scene-l16-d512-pro6000.yaml`](../configs/models/scene-l16-d512-pro6000.yaml) | `[A-P] \| Q` · `512` · `8` 头（每头 64）· `[I-P]` | `448` / `896` | [`rloo-48x4-g4.yaml`](../configs/training/rloo-48x4-g4.yaml) | `4096` | `192`（`48×4`） | `2` / `0.015` | `192` / `192` | `2 ms` / `131072` | `0.00042` |
| **RTX PRO 6000 96G**（9950X3D 旗舰） | [`scene-l16-d512-pro6000.yaml`](../configs/models/scene-l16-d512-pro6000.yaml) | `[A-P] \| Q` · `512` · `8` 头（每头 64）· `[I-P]` | `448` / `896` | [`rloo-64x4-pro6000.yaml`](../configs/training/rloo-64x4-pro6000.yaml) | `2560` | `256`（`64×4`） | `2` / `0.015` | `192` / `192` | `2 ms` / `131072` | `0.00040` |

> **说明**：所有模型档位统一使用 `precision: bfloat16`、`noncombatMapDepth: 5`、`logitSoftcap: 15.0` 以及 4 层特权 3 头 Critic（`readoutLayers: 2`）。

---

## CLI 速查表

从仓库根目录统一通过 `uv run autospire <子命令>` 执行；纯控制端（申请 Colab、查看 R2 存储、打开本地面板）可加 `--no-default-groups` 跳过 PyTorch 依赖。

| 任务 | 常用命令 | 说明 |
| --- | --- | --- |
| **新训** | `uv run autospire --gpu local train R1 --model configs/models/scene-l12-d384-5090.yaml --training configs/training/rloo-48x4-5090.yaml` | 启动新实验；拒绝覆盖已有检查点。加 `--debug-validation` 开启逐决策 logP 核对。 |
| **续训 / 延长轮数** | `uv run autospire --gpu local resume R1 --rounds 8192` | 复用已保存的 `model.json` / `training.json` 与最新完整检查点；`--rounds` 可拉长目标总轮数。 |
| **Colab 远端训练** | `uv run --no-default-groups autospire --gpu G4,A100,L4 --max-retries 6 --request-timeout 60 train R1` | 按优先级抢占 Colab GPU；配置 `.env` 后自动同步 R2/S3。详见 [本机与 Colab 训练](colab.md)。 |
| **独立评估** | `uv run autospire eval R1 --count 32 --greedy --ascension 0` | 读取最新完整检查点，默认评估全部训练角色（可重复 `--character Ironclad` 指定子集），结果写入独立输出目录，不修改检查点与课程状态。 |
| **在线基准测试** | `uv run autospire bench online bench-01 --rounds 8 --warmup 3 --gpu-telemetry` | 测量端到端在线吞吐与显存；支持 `--checkpoint`、`--timeline`、`--nvtx`、`--cpu-profile`、`--memory-snapshot`。详见 [性能剖析](profiling.md)。 |
| **实机推理与观战** | `uv run autospire play R1 --host 127.0.0.1 --port 8765` | 启动本地 HTTP 推理与人类观战面板（暂停/单步/调速/Top-K 候选展示），配合 `tools/sts2-bridge/Sts2Bridge.LiveMod` 使用。 |
| **本地训练面板** | `uv run --no-default-groups autospire dashboard --open --host 127.0.0.1 --port 7860` | 按偏移量增量直读 `events.jsonl` 并渲染 ECharts 图表；可用 `--dir` 指向单个或多个实验目录。 |
| **存储管理** | `uv run --no-default-groups autospire storage ls`<br>`uv run --no-default-groups autospire storage watch R1 --storage s3://autospire`<br>`uv run --no-default-groups autospire storage rm R1` | 列出、实时监控或清理本地 / S3 / R2 实验产物。详见 [R2 存储与在线面板](r2-dashboard.md)。 |
| **模型参数面板** | `uv run autospire model-info --vocabulary-from .local/runs/train/R1/checkpoints/round-0` | 只读打印模型结构与各模块参数占比；传入 `--vocabulary-from` 后计入完整词表嵌入参数量。 |
| **导出模型结构 JSON** | `uv run autospire preview` | 无需引擎与权重，导出 `.local/previews/<模型名>-training.json`（加 `--view sampling` 查看在线采样路径），在线与本地面板均内置交互式模型结构图。 |
| **轻量采集冒烟** | `uv run autospire collect smoke-01 EXAMPLE-SEED --budget 120` | 用均匀随机合法策略跑通 Rust 引擎、词表安装与终局闭环，输出 JSON 摘要。可用 `AUTOSPIRE_CHARACTER` / `AUTOSPIRE_ASCENSION` 覆盖开局。 |

### `.local/runs/` 目录约定

当位置参数只传裸名称（如 `R1`）时，命令自动归入 `.local/runs/`；传入带 `/` 的相对路径（如 `./R1`）或绝对路径时，直接使用指定目录：

| 命令 | 默认运行目录 |
| --- | --- |
| `autospire train <名称>` | `.local/runs/train/<名称>` |
| `autospire resume <名称>` | 复用 `.local/runs/train/<名称>` 下的配置与最新完整检查点 |
| `autospire eval <名称>` | `.local/runs/train/<名称>/eval/<评估编号>/`（可用 `--output` 覆盖） |
| `autospire collect <名称> <种子>…` | `.local/runs/collect/<名称>` |

---

## 模型与训练 YAML 配置参考

支持配置的命令可通过 `--config PATH` 替换默认入口 [`configs/autospire.yaml`](../configs/autospire.yaml)，或通过 `--model PATH`、`--training PATH` 独立覆盖。

### 模型配置（`configs/models/*.yaml`）

| 字段 | 默认值 / 示例 | 含义 |
| --- | --- | --- |
| `width` / `heads` | `256` / `8`（L4）；`512` / `8`（PRO 6000） | 公共场景 Transformer 特征宽度与注意力头数（推荐每头 64 维以匹配 Triton FlashAttention `BLOCK_D=64`）。 |
| `sceneLayers` | `"[A-H] \| I"` | 竖线左侧为主干策略层，右侧为独立薄后继预测块；同字母共享权重，两侧不可复用同一字母。 |
| `precision` | `bfloat16` | 场景主干与嵌入默认计算精度；RMSNorm、注意力累加、最终 logits、3 头软 BCE / $L_{\text{rel}}$、损失与 PCGrad 归约保持 FP32，主参数与优化器状态保持 FP32。 |
| `characterExperts` | `layers` / `sharedWidth` / `expertWidth` / `characters` | 指定后半部分层将 FFN 拆分为共享分支（约 1/3）与按角色激活的并行专家分支（约 2/3）。 |
| `noncombatMapDepth` | `5` | 非战斗场景（商店/篝火/奖励/事件）保留的前方可达地图跳数；`0` 表示隐藏。 |
| `sceneVisibility` | 可选块 | 覆盖战斗/非战斗隐藏段与冷池段（`combatHiddenSections`、`noncombatHiddenSections`、`combatColdSections`、`noncombatColdSections`）；默认非战斗将 `run_memory` 折入冷池。 |
| `logitSoftcap` | `15.0`（默认关闭） | 设为正数 $C$ 后在 `log_softmax` 前施加 $C\tanh(z/C)$，采样与训练对称生效，防止策略过度尖锐。 |
| `critic` | `layers: 4`、`readoutLayers: 2` | 特权 3 头条件 Boss 通关概率 Critic 深度与读出隐藏层数。 |

### 训练配置（`configs/training/base.yaml` 与 `rloo-*.yaml`）

| 字段 | 默认值（`base.yaml`） | 含义 |
| --- | --- | --- |
| `rounds` / `groupsPerRound` / `groupSize` | `2560` / 按档位 / `4` | 总训练轮数、每轮同种子组数、每组局数。每组至少 2 局合格才参与局外 RLOO 更新。 |
| `ppoEpochs` / `targetKl` | `1` / 关闭（大卡档位 `2` / `0.015`） | 每轮在同批数据上的重算 epoch 数与 KL 早停阈值。 |
| `rolloutConcurrency` / `onlineMaximumInFlight` | 按档位（`128`–`192`） | Rust 原生采集并发局数与在线在途请求上限。 |
| `rolloutBatchSize` / `rolloutBatchWaitMilliseconds` / `rolloutBatchWorkLimit` | `64` / `2`–`4 ms` / `65536`–`131072` | Actor 凑批目标宽度、队首等待上限与单批工作量上限。 |
| `trainingMemoryBudgetMiB` | 省略（CUDA 取总显存 85% - 1024 MiB，CPU 取 `12288`） | 联合前反向的设备活跃显存规划上限，可由环境变量 `AUTOSPIRE_TRAINING_MEMORY_BUDGET_MIB` 覆盖。 |
| `learningRate` / `learningRateSchedule` / `warmupUpdates` / `weightDecay` | 按档位 / `constant` / `32` / `0.01` | Moonlight Muon + 伴随 AdamW 基础学习率、WSD 调度策略、预热步数与解耦权重衰减。 |
| `criticLearningRateMultiplier` / `maxGradNorm` / `criticMaxGradNorm` / `criticTrunkGradScale` | `2.0` / `3.0` / `1.5` / `0.5` | Critic 学习率倍率、主干/策略梯度裁剪上限、Critic 头独立裁剪上限，以及价值梯度回传主干的缩放系数。 |
| `advantageNormFloor` / `combatEntropyWeight` / `betweenCombatEntropyWeight` | `0.02` / `0.0025` / `0.006` | 按阶段 RMS 优势归一化下限，以及战斗/局外分域精确熵正则权重。 |
| `criticValueWeight` / `criticLambda` / `criticRelativeLossWeight` / `combatLambda` / `betaDecayProgress` / `floorAnnealThreshold` / `efficiencyPenalty` | `1.0` / `0.92` / `0.5` / `0.95` / `0.65` / `0.45` / `0.03` | 3 头软 BCE 价值权重、宏观步 GAE $\lambda$、组内相对损失 $L_{\text{rel}}$ 权重、战斗内 GAE $\lambda$、非战斗因果基线衰减进度、楼层退火阈值与步数效率惩罚；配合 `adaptiveEntropy` 自适应目标熵、`differenceAnnealStartRound/EndRound` 后继退火与课程 v2（`frontierPreviewFraction`、`ascensionGapWeight`）。 |
| `differenceWeight` / `differenceGradCap` / `sceneEncoderEmaDecay` | `1.0` / `0.2` / `0.98` | 动作条件化后继预测损失权重（`0` 关闭）、主干出口非对称 PCGrad 截断上限与目标编码器 EMA 衰减率。 |
| `rolloutCharacters` / `curriculum` / `evaluation` | 六角色 / `maxAscension: 10` / 每 `128` 轮 `64` 种子贪心 | 多角色轮转、按留出胜率逐级晋升进阶与角色自适应抽样配置。 |

---

## 检查点、存储与跨机恢复

### 检查点格式与校验（`autospire-checkpoint-v5`）

- **发布时机**：第 0 轮初始化、周期性检查点（`--checkpoint-every-rounds`，默认每 `64` 轮）、S3 里程碑归档（`--checkpoint-archive-every-rounds`，默认每 `512` 轮，支持环境变量 `AUTOSPIRE_CHECKPOINT_ARCHIVE_EVERY_ROUNDS`，设为 `0` 关闭）、评估触发课程晋升、以及正常结束或 `Ctrl+C`（`SIGINT`，等待在途更新完成并以状态码 `130` 退出）时原子发布。本地 `checkpoints/` 仅保留最新一份完整的 `round-N/`；S3/R2 远端除滚动保留最近 2 份完整检查点外，永久保留所有完整的里程碑检查点（`round % 512 == 0`）。
- **格式契约**：检查点格式为 `autospire-checkpoint-v5`。`checkpoint.json` 以明文记录模型结构、优化器类型、词表身份以及 `actClearRates` 和 `adaptiveEntropyState`。续训阶段仅做版本号校验（`format == "autospire-checkpoint-v5"`），不再对元数据做深层结构 diff；张量加载阶段由 `verify_checkpoint_tensors` 严格校验全局 `optimizer.step`、主权重、完整后继 EMA、AdamW 矩与局部步数、Muon 动量以及所有张量的形状、dtype 与数值有限性（且 AdamW 二阶矩非负）。
- **评估断点续跑**：若评估中途失败或被中断，已完成的角色摘要会随 `evaluation_receipts` 写入清单；恢复后自动校验策略、轮次、角色、进阶、随机数实现与留出种子，仅补齐缺失角色后再推进课程状态。

### 三类存储参数的区别

| 参数 | 作用范围 | 典型用途 |
| --- | --- | --- |
| `--storage <根目录>`（或环境变量 `AUTOSPIRE_STORAGE`） | 统一管理多个跨机实验的根目录，每个实验自动映射到 `<根目录>/<实验名>/checkpoints/` 与独立 `runs/`。 | Colab / 远端训练一键同步到 R2/S3（如 `s3://autospire`）或 Google Drive。 |
| `--checkpoint-store <持久目录>` | 仅对单个实验单向镜像 `round-N/`（保留最近 2 份完整目录），新会话可通过 `resume <名称> --checkpoint-store <持久目录>` 恢复。 | 临时机器或本地磁盘与独立挂载盘之间的单实验检查点持久化。 |
| `--dashboard-storage <目标>` | 仅同步轻量训练面板数据（`events.jsonl` 与汇总），不上传大体积模型与优化器权重。 | 搭配公开或私有在线面板实时查看训练曲线。详见 [R2 存储与在线面板](r2-dashboard.md)。 |

---

## 解读训练诊断指标

训练过程中的每轮指标写入实验目录下的 `events.jsonl` 与 `rollouts/attempt-*/metrics.json`，可在终端面板或 `autospire dashboard` 中实时查看：

- **`rloo_group`**：记录同种子组的合格局数、胜场、平均楼层与进度得分（各幕 `幕次 × (楼层数 + 10 × Boss 胜场)` 之和除以 `191`）。整轮批处理与 CUDA Graph 命中情况查看 `metrics.json` 中的 `onlineRecipeBatching`。
- **`credit_diagnostics`**：分别统计战斗与局外在归一化前的 `advantage_rms` 与 Critic 价值预测质量；`by_progress` 按决策前进度分桶统计，解释方差以整局真实 MC 目标 `clip(终局分数 - 当前进度, 0, 1)` 为基准。
- **`critic_trunk_grad_cos` 与 `critic_trunk_grad_ratio`**：度量主干出口处缩放后的 Critic 梯度与策略梯度的余弦相似度及幅值比，用于判断价值回传是否干扰策略更新；裁剪前范数与裁剪系数分别见 `actor_gradient_norm` / `actor_gradient_clip_scale` 与 `critic_gradient_norm` / `critic_gradient_clip_scale`。
- **`max_behavior_log_probability_error`**：开启 `train --debug-validation` 后，按训练批次重算每步动作的 logP 并与在线采样记录逐一核对，默认容差 `behaviorLogProbabilityTolerance: 0.005`，用于快速发现采样路径与训练路径的数值漂移。
- **GPU 遥测（`summary.gpu` 与 `gpu-summary.json`）**：在 CUDA 环境下（Colab 或设置 `AUTOSPIRE_REVISION` 时默认开启），按设备 UUID 采样利用率、功耗与显存；`AUTOSPIRE_GPU_TELEMETRY=0` 可关闭，`=1` 强制要求监控可用。
