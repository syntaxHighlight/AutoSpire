# 训练与运维指南

本指南面向 AutoSpire v1.0.0 的日常训练、续训、评估、基准测试与实机观战操作，涵盖硬件档位选择、完整 CLI 速查、YAML 配置参考、检查点与存储策略以及训练诊断指标解读。

相关文档：[系统架构](architecture.md) · [本机与 Colab 训练](colab.md) · [Docker 与服务器部署](docker.md) · [R2 存储与在线面板](r2-dashboard.md) · [性能剖析](profiling.md) · [关键问题与教训](lessons-learned.md) · [RLOO + 战斗 GAE 与特权 Critic 决策](adr/0003-rloo-combat-gae-and-privileged-critic.md)

---

## 硬件档位对比

默认入口 [`configs/autospire.yaml`](../configs/autospire.yaml) 指向 Colab G4 V2 高吞吐主力档位（`scene-l8-d384-v2.yaml` + `rloo-64x4-g4-v2.yaml`）。所有训练配置均继承 [`configs/training/base.yaml`](../configs/training/base.yaml)（`groupSize: 4`、`rolloutBatchSize: 64`、六角色 `Ironclad / Silent / Defect / Regent / Necrobinder / Fool`、WSD `constant` 学习率 + 32 步预热、每 128 轮 256 种子贪心评估）。

| 硬件档位 | 模型配置 | 架构（层 / 宽 / 头 / MoE 层） | MoE 宽（共享 / 专家） | 训练配置 | 轮数 | 每轮局数（组×局） | `ppoEpochs` | 并发 / 工作量上限 | 基础学习率 / Critic 倍率 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **Colab G4 高吞吐主力**（默认） | [`scene-l8-d384-v2.yaml`](../configs/models/scene-l8-d384-v2.yaml) | `[A-H] \| I` · `384` · `6` 头（每头 64）· 全 8 层 `[A-H]` | `384` / `640` | [`rloo-64x4-g4-v2.yaml`](../configs/training/rloo-64x4-g4-v2.yaml) | `4096` | `256`（`64×4`） | `1` | `256` / `131072` | `0.00075` / `2.5` |
| **Colab G4 / H100 深层版** | [`scene-l12-d384-v2.yaml`](../configs/models/scene-l12-d384-v2.yaml) | `[A-L] \| M` · `384` · `6` 头（每头 64）· 全 12 层 `[A-L]` | `384` / `640` | [`rloo-48x4-g4-v2.yaml`](../configs/training/rloo-48x4-g4-v2.yaml) | `4096` | `192`（`48×4`） | `1` | `192` / `131072` | `0.00065` / `2.5` |
| **RTX PRO 6000 / H100 大宽版** | [`scene-l12-d512-v2.yaml`](../configs/models/scene-l12-d512-v2.yaml) | `[A-L] \| M` · `512` · `8` 头（每头 64）· 全 12 层 `[A-L]` | `384` / `896` | [`rloo-64x4-pro6000.yaml`](../configs/training/rloo-64x4-pro6000.yaml) | `2560` | `256`（`64×4`） | `1` | `192` / `131072` | `0.00075` / `2.5` |

> **说明**：V2 架构统一使用 `precision: bfloat16`、全层角色 MoE（Actor 8/12 层 + Critic 4 层）、无偏置 SwiGLU FFN、每头 QK-Norm、双路离散/数值实体编码与实体 SwiGLU、`noncombatMapDepth: 5`、`logitSoftcap: 24.0` 以及 4 层特权 3 头 Critic（`readoutLayers: 1`）。

---

## CLI 速查表

从仓库根目录统一通过 `uv run autospire <子命令>` 执行；纯控制端（申请 Colab、查看 R2 存储、打开本地面板）可加 `--no-default-groups` 跳过 PyTorch 依赖。

| 任务 | 常用命令 | 说明 |
| --- | --- | --- |
| **新训** | `uv run autospire train R1 --gpu local --model configs/models/scene-l12-d384-v2.yaml --training configs/training/rloo-48x4-g4-v2.yaml` | 启动新实验；拒绝覆盖已有检查点。加 `--debug-validation` 开启逐决策 logP 核对。 |
| **续训 / 延长轮数** | `uv run autospire resume R1 --gpu local --rounds 8192` | 复用已保存的 `model.json` / `training.json` 与最新完整检查点；`--rounds` 可拉长目标总轮数。 |
| **Colab 远端训练** | `uv run --no-default-groups autospire train R1 --gpu G4,A100,L4 --max-retries 6 --request-timeout 60` | 按优先级抢占 Colab GPU；配置 `.env` 后自动同步 R2/S3。详见 [本机与 Colab 训练](colab.md)。 |
| **独立评估** | `uv run autospire eval R1 --count 32 --greedy --ascension 0` | 读取最新完整检查点，默认评估全部训练角色（可重复 `--character Ironclad` 指定子集），结果写入独立输出目录，不修改检查点与课程状态。 |
| **在线基准测试** | `uv run autospire bench online bench-01 --rounds 8 --warmup 3 --gpu-telemetry` | 测量端到端在线吞吐与显存；支持 `--checkpoint`、`--timeline`、`--nvtx`、`--cpu-profile`、`--memory-snapshot`。详见 [性能剖析](profiling.md)。 |
| **实机推理与观战** | `uv run autospire play R1 --host 127.0.0.1 --port 8765` | 启动本地 HTTP 推理与人类观战面板（暂停/单步/调速/Top-K 候选展示），配合 `tools/sts2-bridge/Sts2Bridge.LiveMod` 使用。 |
| **本地训练面板** | `uv run --no-default-groups autospire dashboard --open --host 127.0.0.1 --port 7860` | 按偏移量增量直读 `events.jsonl` 并渲染 ECharts 图表；可用 `--dir` 指向单个或多个实验目录。 |
| **存储管理** | `uv run --no-default-groups autospire storage ls`<br>`uv run --no-default-groups autospire storage watch R1 --storage s3://autospire`<br>`uv run --no-default-groups autospire storage rm R1` | 列出、实时监控或清理本地 / S3 / R2 实验产物。详见 [R2 存储与在线面板](r2-dashboard.md)。 |
| **模型参数面板** | `uv run autospire model-info --vocabulary-from .local/runs/train/R1/checkpoints/round-0` | 只读打印模型结构与各模块参数占比；传入 `--vocabulary-from` 后计入完整词表嵌入参数量。 |
| **导出模型结构 JSON** | `uv run autospire preview` | 无需训练权重（需已构建本地 Rust 原生扩展），导出 `.local/previews/<模型名>-training.json`（加 `--view sampling` 查看在线采样路径），在线与本地面板均内置交互式模型结构图。 |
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
| `width` / `heads` | `384` / `6`（主力）；`512` / `8`（大宽版） | 公共场景 Transformer 特征宽度与注意力头数（每头 64 维匹配 Triton SceneAttention `BLOCK_D=64`）。 |
| `sceneLayers` | `"[A-L] \| M"` | 竖线左侧为主干策略层，右侧为独立薄后继预测块；同字母共享权重，两侧不可复用同一字母。 |
| `precision` | `bfloat16` | 统一两层混合精度：FP32 状态/Loss/Head/RMSNorm + BF16 激活与矩阵计算。 |
| `characterExperts` | `layers` / `sharedWidth` / `expertWidth` / `characters` | 指定角色 MoE 层及共享/专家 SwiGLU 宽度（V2 全 12 层 Actor 与 4 层 Critic 启用）。 |
| `noncombatMapDepth` | `5` | 非战斗场景（商店/篝火/奖励/事件）保留的前方可达地图跳数；`0` 表示隐藏。 |
| `logitSoftcap` | `24.0`（模型字段默认关闭，V2 预设设为 `24.0`） | 设为正数 $C$ 后在 `log_softmax` 前施加 $C\tanh(z/C)$，采样与训练对称生效，防止策略过度尖锐。 |
| `critic` | `layers: 4`、`readoutLayers: 1` | 特权 3 头条件 Boss 通关概率 Critic 深度与 SwiGLU 读出块层数。 |

### 训练配置（`configs/training/base.yaml` 与 `rloo-*.yaml`）

| 字段 | 默认值（`base.yaml`） | 含义 |
| --- | --- | --- |
| `rounds` / `groupsPerRound` / `groupSize` | `2560` / 按档位 / `4` | 总训练轮数、每轮同种子组数、每组局数。每组至少 2 局合格才参与局外 RLOO 更新。 |
| `ppoEpochs` / `targetKl` | `1` / 关闭 | 每轮在同批数据上的重算 epoch 数与（多 epoch 时的）KL 早停阈值。 |
| `rolloutConcurrency` / `rolloutBatchSize` / `rolloutBatchWorkLimit` | 按档位 / `64` / `65536`–`131072` | Rust 原生采集并发局数、Actor 凑批目标宽度与单批工作量上限。 |
| `trainingMemoryBudgetMiB` | 省略（CUDA 取总显存 85% - 1024 MiB，CPU 取 `12288`） | 联合前反向的设备活跃显存规划上限，可由环境变量 `AUTOSPIRE_TRAINING_MEMORY_BUDGET_MIB` 覆盖。 |
| `learningRate` / `learningRateSchedule` / `warmupUpdates` / `weightDecay` | 按档位 / `constant` / `32` / `0.01` | Moonlight Muon + 伴随 AdamW 基础学习率、WSD 调度策略、预热步数与解耦权重衰减。 |
| `criticLearningRateMultiplier` / `maxGradNorm` / `criticMaxGradNorm` / `criticTrunkGradScale` | `2.0`（主力预设 `2.5`） / `1.2` / `1.5` / `0.5` | Critic 学习率倍率、主干/策略梯度裁剪上限、Critic 头独立裁剪上限，以及价值梯度回传主干的缩放系数。 |
| `combatPolicyShare` / `adaptiveEntropy` | `0.65` / `{combatTarget: 0.42, betweenCombatTarget: 0.35}` | 战斗与局外策略损失占比，以及分阶段 SAC 风格目标熵对偶控制。 |
| `criticLambda` / `combatLambda` / `combatTerminalMix` | `0.985` / `0.985` / `0.0`（G4 主力 `0.15`） | 宏观步 GAE $\lambda$、战斗内 GAE $\lambda$，以及战斗内混入无自举终局残差优势的比例 $\alpha \in [0, 1]$（`0` 为纯单场截断 GAE，`1` 为全量零自举终局 MC+RLOO 基线）；非战斗局外控制变量权重 $\beta^*_b$ 按进度分桶由批内最优协方差/方差比经 EMA 自适应更新。 |
| `differenceGradCap` / `differenceMinColdStartRounds` / `differenceAnnealRounds` | `0.2` / `128` / `256` | 后继预测主干 PCGrad 截断上限（`0` 关闭；退火阶段直接线性退火至 `0`）、冷启动最小轮数与退火轮数。 |
| `rolloutCharacters` / `curriculum` / `evaluation` | 六角色 / `maxAscension: 10`, `roleExplorationFraction: 0.25` / 每 `128` 轮 `256` 种子贪心 | 多角色轮转、按留出胜率逐级晋升进阶与角色自适应抽样配置。 |

---

## 检查点、存储与跨机恢复

### 检查点格式与校验（`autospire-checkpoint-v5`）

- **发布时机**：第 0 轮初始化、周期性检查点（`--checkpoint-every-rounds` 或配置 `checkpointEveryRounds`，默认每 `64` 轮）、S3 里程碑归档（`--checkpoint-archive-every-rounds` 或配置 `checkpointArchiveEveryRounds`，默认每 `512` 轮，设为 `0` 关闭）、评估触发课程晋升、以及正常结束或 `Ctrl+C`（`SIGINT`，等待在途更新完成并以状态码 `130` 退出）时原子发布。本地 `checkpoints/` 仅保留最新一份完整的 `round-N/`（待上传归档在确认前持续受保护）；S3/R2 远端除滚动保留最近 2 份完整检查点外，持久化并永久保留已标记永久归档资格的里程碑检查点（不会因后续修改归档间隔而被撤销）。
- **格式契约**：检查点格式为 `autospire-checkpoint-v5`。`checkpoint.json` 以明文记录模型结构、优化器类型、词表身份（含嵌入 `symbols` / `moves`）以及 `actClearRates` 和 `adaptiveEntropyState`。续训阶段严格校验格式版本、模型配置一致性与词表兼容性（词表变更时必须具备嵌入式 `symbols` / `moves` 以执行重映射）；张量加载阶段由 `verify_checkpoint_tensors` 严格校验全局 `optimizer.step`、主权重、完整后继 EMA、AdamW 矩与局部步数、Muon 动量以及所有张量的形状、dtype 与数值有限性（且 AdamW 二阶矩非负）。
- 周期保存将主权重、优化器与教师状态直接复制到独立 CPU 快照，再交给后台写盘。自动选轮仍要求模型、优化器与清单三个文件齐全。远端观战只取 `model.pt` 和 `checkpoint.json`，评估另取 `training.json`，续训下载全部张量与两份配置。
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

每次训练采集将组证据原子写入 `rollouts/attempt-*/groups.json`，其中 `groups` 数组按计划顺序排列。`rloo_group.path` 指向这份文件，事件中的 `group` 从 1 开始编号。若中断时已收到部分对局结果，清单只保留已完成组，未完成组为 `null`。在线基准仅接受无失败、无重试且组、槽位与步数一致的完整清单。

- **`rloo_group`**：记录同种子组的合格局数、胜场、平均楼层、原生进度（`mean_native_progress`，各幕按权重 `1.0 / 1.5 / 2.0` 对 `楼层数 + 10 × Boss 胜场` 求和后除以 `115`，A10 为 `137`）与训练动态回报（`mean_return`）。整轮批处理与 CUDA Graph 命中情况查看 `metrics.json` 中的 `onlineRecipeBatching`。
- **`credit_diagnostics`**：分别统计战斗与局外在归一化前的 `advantage_rms` 与 Critic 价值预测质量；`by_progress` 按决策前进度分桶统计，解释方差以整局动态回报 $Y_i$ 为基准，并汇报逐桶经验最优控制变量权重 `optimal_beta`。
- **梯度裁剪指标**：分别通过 `actor_gradient_norm` / `actor_gradient_clip_scale` 与 `critic_gradient_norm` / `critic_gradient_clip_scale` 报告主干/策略/后继与 Critic 头的裁剪前范数及缩放系数。
- **`max_behavior_log_probability_error`**：开启 `train --debug-validation` 后，按训练批次重算每步动作的 logP 并与在线采样记录逐一核对，默认内置容差 `0.005`，用于快速发现采样路径与训练路径的数值漂移。
- **GPU 遥测（`summary.gpu` 与 `gpu-summary.json`）**：在 CUDA 环境下（Colab 或设置 `AUTOSPIRE_REVISION` 时默认开启），按设备 UUID 采样利用率、功耗与显存；`AUTOSPIRE_GPU_TELEMETRY=0` 可关闭，`=1` 强制要求监控可用。
