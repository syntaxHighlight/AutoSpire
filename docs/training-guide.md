# 训练与运维指南

AutoSpire **V8** 默认采用定宽规整化架构（[ADR-0010](adr/0010-v8-structured-fixed-width-architecture.md)）与双时间尺度解耦异步 PPO（[ADR-0009](adr/0009-v7-dual-timescale-rl-and-plateau-escape.md)），按角色执行平滑相邻进阶课程，并另设固定 A10 对照评估。牌堆与运行记忆公开表示见 [ADR-0007](adr/0007-direct-pile-groups.md)。

默认入口为 [configs/autospire.yaml](../configs/autospire.yaml)，指向 12 层全角色专家 MoE 主线模型 [scene-l12-d512-v8.yaml](../configs/models/scene-l12-d512-v8.yaml) 与 `256×1` 解耦异步 PPO 训练计划 [ppo-256x1-g4-v8.yaml](../configs/training/ppo-256x1-g4-v8.yaml)。在 G4 / H100 等高显存多核卡上，可直接切换到高并发连续流式档位 [ppo-512x1-g4-v8.yaml](../configs/training/ppo-512x1-g4-v8.yaml)（`512×1`、`asyncPipelineLag: 6`、`updateMinibatches: 8`）。

相关文档：[系统架构](architecture.md) · [本机与 Colab 训练](colab.md) · [Docker 与服务器部署](docker.md) · [R2 存储与在线面板](r2-dashboard.md) · [性能剖析](profiling.md) · [关键问题与教训](lessons-learned.md) · [ADR-0009 V7 双时间尺度 RL](adr/0009-v7-dual-timescale-rl-and-plateau-escape.md) · [ADR-0010 V8 定宽规整化架构](adr/0010-v8-structured-fixed-width-architecture.md)

---

## 首次运行与现行 V8 预设

1. 在仓库根目录运行 `uv sync --locked`，再运行 `python3 vendor/spire-sim/tools/build_campaign.py --python "$PWD/.venv/bin/python"` 构建 Rust 原生扩展。
2. 现行检查点格式为 **`autospire-checkpoint-v10`**（不兼容历史 V4–V7 旧检查点；启动新实验请使用新实验名）。已有现行 V8 教师时可通过 `export-bootstrap` / `bootstrap` 预热再 `--init-from` 接力；从零冷启动直接运行 `autospire train` 即可（默认 `progressScale: 0.5` / `macroProgressScale: 0.15` 温和里程碑引导防止零胜破冰停滞，默认 `criticWarmupRounds: 0`）。
3. 建议在目标 GPU 上先用 `autospire bench online` 或 `autospire bench scale --dry-run` 核对峰值显存、吞吐与静态图桶命中率。

### 现行 V8 模型与训练预设一览

| 类别 | 配置文件 | 适用场景 |
| --- | --- | --- |
| **主线模型** | [scene-l12-d512-v8.yaml](../configs/models/scene-l12-d512-v8.yaml) | 默认主线：`L12·D512·H8`，全 12 层 `[A-L]` 角色 MoE（`shared 1024 + expert 1024`），2 层 Cross-Attention 4 头 Critic；已知参数 `117.4M`（活跃 `54.5M`），含词表约 `120.1M`（活跃 `57.2M`）。 |
| **中型均衡** | [scene-l8-d384-v8.yaml](../configs/models/scene-l8-d384-v8.yaml) | `L8·D384·H6`，全 8 层角色 MoE（`shared 768 + expert 768`），G4 Learner 吞吐较主线约快 `1.5×`。 |
| **快速全角色** | [scene-l8-d256-moe-v8.yaml](../configs/models/scene-l8-d256-moe-v8.yaml) | `L8·D256·H4`，全 8 层角色 MoE（`shared 512 + expert 512`），快速全 6 角色消融。 |
| **单角色纯稠密** | [scene-l8-d256-dense-v8.yaml](../configs/models/scene-l8-d256-dense-v8.yaml) | `L8·D256·H4` 纯稠密无 MoE，适合单角色算法快速验证。 |
| **默认训练（256×1）** | [ppo-256x1-g4-v8.yaml](../configs/training/ppo-256x1-g4-v8.yaml) | 6 角色 `256×1`、4 minibatch（64 局/步）、`asyncPipelineLag: 1`、`adaptive_kl`、双尺度奖励 + FDR（`restartFraction: 0.25`）。 |
| **高并发流式（512×1）** | [ppo-512x1-g4-v8.yaml](../configs/training/ppo-512x1-g4-v8.yaml) | 6 角色 `512×1`、8 minibatch（保持 64 局/步）、连续流式池 `asyncPipelineLag: 6`、`cosine_restarts`、双尺度奖励 + FDR。 |
| **愚者快速破冰 / 纯胜率接力** | [ppo-256x1-fool-fast-v8.yaml](../configs/training/ppo-256x1-fool-fast-v8.yaml)<br>[ppo-256x1-fool-pure-win-v8.yaml](../configs/training/ppo-256x1-fool-pure-win-v8.yaml) | 单角色快速实验：`fool-fast` 用 `progressScale: 0.5` 破冰；`fool-pure-win` 从破冰检查点 `--init-from` 接力，前 8 轮校准 Critic 后切入 `progressScale: 0.0` 纯通关目标。 |

---

## CLI 速查表

从仓库根目录统一通过 `uv run autospire <子命令>` 执行；纯控制端（申请 Colab、查看 R2 存储）可加 `--no-default-groups` 跳过 PyTorch 依赖。

| 任务 | 常用命令 | 说明 |
| --- | --- | --- |
| **新训（默认 256×1）** | `uv run autospire train R1 --gpu local` | 从零训练（默认 `scene-l12-d512-v8.yaml` + `ppo-256x1-g4-v8.yaml`）。可用 `--critic-warmup-rounds` 覆盖校准轮数。 |
| **高并发连续流式训练（512×1）** | `uv run autospire train R2 --gpu local --training configs/training/ppo-512x1-g4-v8.yaml` | 启用 `StreamingRolloutPool`（`asyncPipelineLag: 6`）与 8 minibatch 更新。 |
| **导出离线语料** | `uv run autospire export-bootstrap v8-corpus --teacher R1 --storage s3://autospire` | 使用 `autospire-bootstrap-v2`，记录教师来源、轮次、终局和完整合法动作的联合对数概率。 |
| **离线预热与接力 RL** | `uv run autospire bootstrap v8-bs --dataset v8-corpus --epochs 2 --storage s3://autospire`<br>`uv run autospire train v8-rl --init-from v8-bs --storage s3://autospire` | 联合动作分布 Forward-KL 蒸馏公开策略并同步预热 Critic；`--init-from` 只读加载权重并以新优化器从第 0 轮接力在线 RL。 |
| **续训 / 延长轮数** | `uv run autospire resume R1 --gpu local --rounds 8192` | 复用已保存的 `model.json` / `training.json` 与最新完整检查点；`--rounds` 可拉长目标总轮数，`--training` 可替换训练配置并记录调整日志。 |
| **Colab 远端训练 / 预热** | `uv run --no-default-groups autospire train R1 --gpu G4,A100,L4 --max-retries 6 --request-timeout 60` | 按优先级抢占 Colab GPU；`train` / `resume` / `bootstrap` / `export-bootstrap` / `eval` 均支持 `--gpu` / `-s` 远端分发。详见 [本机与 Colab 训练](colab.md)。 |
| **独立评估** | `uv run autospire eval R1 --count 32 --greedy` | 默认加载检查点中的 EMA 权重（`ema_model.pt`，若存在）并按 `rolloutAscensions`（默认全 6 角色 A10）贪心评估，独立于训练课程。可用 `--ascension`、`--no-greedy` 或重复 `--character` 覆盖。 |
| **在线与规模基准** | `uv run autospire bench online bench-01 --rounds 8 --warmup 3 --gpu-telemetry`<br>`uv run autospire bench scale g4-v8-01 --dry-run`<br>`uv run --project . --locked python -m autospire.bench.operator_ab --quick --device cpu` | 测量端到端吞吐、显存与静态图填充率，或进行 V8 架构规模对照与算子 A/B 基准；支持 `--lag`、`--timeline`、`--nvtx`、`--cpu-profile`、`--memory-snapshot`。详见 [性能剖析](profiling.md)。 |
| **实机推理与观战** | `uv run autospire play R1 --host 127.0.0.1 --port 8765` | 支持传入 `<实验名>` 或 `<实验名>/round-N`，启动本地 HTTP 推理与人类观战面板（暂停/单步/调速/Top-K 候选展示），配合 `tools/sts2-bridge/Sts2Bridge.LiveMod` 使用。 |
| **在线训练面板** | `cd dashboard && npm run dev` | 独立 React + Vite + Worker 子包，通过 Cloudflare R2 实时展示 RL 与 Bootstrap 曲线；详见 [R2 存储与在线面板](r2-dashboard.md)。 |
| **存储管理** | `uv run --no-default-groups autospire storage ls`<br>`uv run --no-default-groups autospire storage watch R1 --storage s3://autospire`<br>`uv run --no-default-groups autospire storage rm R1` | 列出、实时监控或清理本地 / S3 / R2 实验产物（同步校验含 `ema_model.pt` 的检查点完整度）。详见 [R2 存储与在线面板](r2-dashboard.md)。 |
| **模型参数与结构预览** | `uv run autospire model-info`<br>`uv run autospire preview` | `model-info` 只读打印模块参数占比（加 `--vocabulary-from <检查点>` 计入词表嵌入）；`preview` 导出 `.local/previews/<模型名>-training.json`（加 `--view sampling` 查看采样路径）。 |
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

默认入口为 [configs/autospire.yaml](../configs/autospire.yaml)。用 `--config` 指定入口文件，或用 `--model` 和 `--training` 分别指定模型和训练配置。

### 模型（[`scene-l12-d512-v8.yaml`](../configs/models/scene-l12-d512-v8.yaml)）

| 字段 | 默认值 | 作用 |
| --- | --- | --- |
| `width` / `heads` / `sceneLayers` | `512` / `8` / `"[A-L]"` | 12 层公开场景主干，每头宽 `64`，无偏置 2 矩阵 `ReLU²` FFN。 |
| `characterExperts` | `layers: "[A-L]"`<br>`sharedWidth: 1024`, `expertWidth: 1024` | 全 12 层 6 角色静态专家 MoE（每层激活 FFN 宽 `2048`）；V8 已移除 `sceneExperts`，场景差异由按场景 CLS 摘要嵌入与 ActionHead Scene FiLM 提供。设为省略/`null` 即退化为纯稠密模型。 |
| `noncombatMapDepth` | `5` | 局外保留的前方可达地图跳数。 |
| `logitSoftcap` / `sceneLogitSoftcaps` / `groupLogitSoftcap` | `24.0` / `combat: 14, card_select: 8, map: 10, meta: 10` / `10.0` | 在组间与组内分别先减均值再按场景执行 `c_d * tanh(u / c_d)` 限幅，防止整体漂移导致单侧饱和或低概率选项灭绝。 |
| `critic` | `layers: 2`, `readoutLayers: 1`<br>`hlGaussBins: 128` (`[-0.5, 9.5]`, `σ=0.75`)<br>`stopGradient: false`, `trunkGradScale: 0.2`<br>`valueLossWeight: 0.5`, `macroValueLossWeight: 0.5`<br>`winAuxWeight: 0.25`, `hpAuxWeight: 0.10` | 2 层 Cross-Attention 特权 Critic + 1 层 readout，并联输出微观 HL-Gauss、宏观战略 HL-Gauss、终局胜率 BCE 与战斗结束血量 SmoothL1 四头；共享主干梯度按 `trunkGradScale` 缩放回传。 |
| `precision` | `bfloat16` | CUDA 训练强制 BF16、锁页内存与融合算子单栈；主权重、累加、logits 与损失归约保留 FP32，采样 CDF 为 FP64。 |

### 在线训练（[`ppo-256x1-g4-v8.yaml`](../configs/training/ppo-256x1-g4-v8.yaml) / [`ppo-512x1-g4-v8.yaml`](../configs/training/ppo-512x1-g4-v8.yaml)）

| 字段 | 默认 `256×1`（`512×1` 流式） | 作用 |
| --- | --- | --- |
| `rounds` / `groupsPerRound` / `groupSize` | `4096` / `256` / `1`（`8192` / `512` / `1`） | 独立种子单局组；每轮产出 `256` 局（流式档位 `512` 局）。 |
| `asyncPipelineLag` | `1`（流式档位 `6`） | `0` 为同步，`1` 为双缓冲 Lag-1，`>= 2` 启用 `StreamingRolloutPool` 连续流式采集与有界 lag 驱逐（要求 `groupSize == 1`）。 |
| `rolloutCharacters` / `rolloutAscensions` | 6 角色均分 / 全 A10 | 关闭课程（`curriculum: null`）时的训练难度，也作为独立 `autospire eval` 的默认固定对照进阶。 |
| `rolloutConcurrency` / `rolloutBatchSize` / `rolloutBatchWorkLimit` | `256` / `128` / `262144`（`512` / `256` / `524288`） | 并发局数、Actor 采样目标批宽与单批工作量上限。 |
| `rewards` | `victoryReward: 8.00`, `floorReward: 0.02`, `act1/2/3Boss: 0.10/0.50/1.50`<br>`progressScale: 0.5`, `macroProgressScale: 0.15`<br>`pbrsScale: 0.0`, `withholdProgressUntilWin: false` | 双尺度差异化通关主导奖励：微观战斗与宏观战略分别按 `progressScale` 与 `macroProgressScale` 缩放里程碑进度；纯胜率阶段可将 `progressScale` 设为 `0.0`，或开启终止势为 0 的保守 PBRS（`pbrsScale > 0`）。 |
| `restartFraction` | `0.25` | 失败驱动重启（FDR）：每轮最多将各 `(character, ascension)` 桶中 25% 的开局替换为第三幕败局的单次消费书签（败北战开局或三幕入口）。 |
| `criticWarmupRounds` / `learningRate` / `criticLearningRate` / `learningRateSchedule` | `0` / `4e-5` / `6e-5` / `adaptive_kl`（流式：`1e-4` / `6e-5` / `cosine_restarts`） | Critic 保持独立学习率不受 Actor 调度波动影响。`adaptive_kl` 由已接受微批的 $D_{\rm update}$ 驱动慢升快降（`adaptiveKlTarget: 0.0035`、冷却 `8` 轮、连续 `4` 轮耐心、`×1.03` / `÷1.08`）。 |
| `ppoEpochs` / `updateMinibatches` / `ppoClipEps` / `targetKl` / `proximalWeightClip` | `1` / `4`（流式 `8`） / `0.2` / `0.015` / `2.0` | 解耦异步 PPO：每步更新 `64` 局，行为滞后权重 $w_t = \operatorname{clip}(\nu/\mu, 0, 2.0)$；仅按 $D_{\rm update} > \text{targetKl}$ 早停 Actor（拒绝的微批不提交、不污染 KL EMA，且 Critic 仍可继续独立更新）。 |
| `gamma` / `gaeLambda` / `macroGaeLambda` / `monteCarloMix` / `strategicMonteCarloMix` / `advantageStdFloor` | `1.0` / `0.99` / `0.97` / `0.0` / `0.15` / `0.1` | 双时间尺度 SMDP GAE：战斗步沿完整轨迹跨战不截断递推（$\lambda=0.99$），非战斗战略节点沿战略子序列递推（$\lambda_M=0.97$）并与终局回报混入 `15%` MC 成分；优势按域稳健标准化。 |
| `combatEntropyWeight` / `betweenCombatEntropyWeight` / `tailBarrierWeight` / `tailUniformMass` | `0.005` / `0.003`（流式 `0.0045` / `0.0065`） / `0.005` / `0.02` | 静态战斗/非战斗熵与战略多候选组内截断对数屏障 `L_tail`，无需动态熵控制器即可防死锁。 |
| `emaDecay` | `0.999` | 偏置修正 EMA 阴影权重衰减系数，持久化为 `ema_model.pt` 并默认用于留出评测。 |
| `engine.decisionBudget` / `evaluation` | `1500` / 每 `64` 轮（流式 `32` 轮），`256` 种子贪心 | 超预算或引擎失败不作为正常败局标签；按角色当前课程进阶执行完整留出贪心评测并判定晋级。 |

### 课程与升阶

默认从 A0 起步并在 Round 0 执行初始定级，最高 A10。将 `curriculum` 设为 `null` 可关闭课程，改用 `rolloutAscensions`。

| `curriculum` 字段 | 默认值 | 作用 |
| --- | --- | --- |
| `initialAscension` / `maxAscension` | `0` / `10` | 统一从 A0 起步，Round 0 自动把强角色级联定级至对应前沿。 |
| `frontierFraction` / `previousFraction` / `previewFraction` / `retentionFraction` | `0.55` / `0.20` / `0.15` / `0.10` | 常规状态下按四档确定性配额分配采样开局（边界进阶缺失桶自动并入 `frontier`）。 |
| `promotionWinRate` / `forcePromotionWinRate` / `consecutivePasses` | `0.55` / `0.85` / `2` | 常规晋级要求连续两期完整贪心评估胜率 `≥ 55%`（已取消旧 `minCriticEv` 硬门槛）；单次完整贪心胜率 `≥ 85%` 直接免连续期数立即升 1 阶并自动级联续测 $A_{n+1}$ 直至 `< 85%` 或达 `maxAscension`。 |
| `cooldownRounds` | `32`（流式 `16`） | 新晋级后的稳定保护窗，配额自动切换为 `45% frontier / 40% previous / 5% preview / 10% retention`。 |
| `backoffWinRate` / `backoffRecoveryWinRate` / `backoffEvalDrop` / `backoffMinVerified` | `0.10` / `0.18` / `0.25` / `64` | 若 `frontier > 0` 近期窗口（`≥ 64` 局）采样胜率跌破 `10%`，或贪心评测较该阶峰值下跌超 `25pp`，自动切入健康回退配额 `35/55/0/10` 直至恢复至 `≥ 18%`。 |

可通过 `rloo_curriculum.characters` 查看各角色当前前沿进阶、配额模式（常规/冷却/回退）、连续达标次数与 `preview_*` 诊断。

---

## 检查点、存储与跨机恢复

### 检查点格式与校验（`autospire-checkpoint-v10`）

- 原子保存 `model.pt`、`optimizer.pt`、`checkpoint.json` 以及启用 EMA 时的 `ema_model.pt`（清单记录 `has_ema` 与 `ema_step`），连同模型/训练配置、词表元数据、Actor/Critic 分支步数、自适应 LR 控制器状态、课程状态与评估回执。跨 STS2 小版本词表变动时，高层加载入口自动经 `vocab_migration` 完成权重与优化器状态重映射。
- **发布时机**：第 0 轮初始化、周期检查点（`checkpointEveryRounds`，默认 `64` 轮，流式 `32` 轮）、S3 里程碑归档（`checkpointArchiveEveryRounds`，默认 `1024` 轮，流式 `512` 轮，设为 `0` 关闭）、角色升阶、离线 Bootstrap 完成，以及正常结束或 `Ctrl+C`（`SIGINT`，等待在途更新完成并以状态码 `130` 退出）时原子发布。本地 `checkpoints/` 仅保留最新一份完整 `round-N/`（待上传归档在确认前受 `_protected_archives` 保护）；S3/R2 滚动保留最近 2 份完整检查点并永久保留已标记里程碑归档。
- **完整性校验**：自动选轮与 `storage ls`/`watch` 共用统一检查点完整性契约——**续训与完整检查点校验**要求 `model.pt`、`optimizer.pt`、`checkpoint.json` 齐全，且当 `has_ema: true` 时必须同时包含 `ema_model.pt`；**只读加载**（`--teacher` / `--init-from` / `autospire play`）仅要求 `model.pt` 与 `checkpoint.json`（存在 `ema_model.pt` 时评测默认优先加载 EMA 权重）。
- **评估断点续跑**：若评估中途失败或被中断，已完成角色摘要随 `evaluation_receipts` 写入清单；恢复后核对策略、轮次、角色、进阶、RNG 与留出种子，仅补齐缺失角色并重算面板摘要。

### 三类存储参数的区别

| 参数 | 作用范围 | 典型用途 |
| --- | --- | --- |
| `--storage <根目录>`（或环境变量 `AUTOSPIRE_STORAGE`） | 统一管理多个跨机实验与离线 Bootstrap 语料的根目录，实验映射到 `<根目录>/experiments/<实验名>/`（本地为 `<根目录>/<实验名>/`），语料映射到 `bootstrap/<语料名>/`。 | Colab / 远端训练与离线预热一键同步到 R2/S3（如 `s3://autospire`）或挂载盘。 |
| `--checkpoint-store <持久目录>` | 仅对单个实验单向镜像 `round-N/`（保留最近 2 份完整目录），新会话可通过 `resume <名称> --checkpoint-store <持久目录>` 恢复。 | 临时机器或本地磁盘与独立挂载盘之间的单实验检查点持久化。 |
| `--dashboard-storage <目标>` | 仅同步轻量训练面板数据（`events.jsonl` 与汇总），不上传大体积模型与优化器权重。 | 搭配公开或私有在线面板实时查看 RL 与 Bootstrap 曲线。详见 [R2 存储与在线面板](r2-dashboard.md)。 |

---

## 解读训练诊断指标

每轮汇总指标写入实验目录下的 `events.jsonl` 与 `rollouts/attempt-*/metrics.json`，可在终端面板或在线面板中实时查看：

- **组证据与日志瘦身**：每次采集仍将完整组结果原子写入 `rollouts/attempt-*/groups.json`；为降低磁盘与解析开销，`events.jsonl` 默认**不再逐组写入 `rloo_group` 事件**（仅在 `--debug-validation` 模式下输出），主事件以 `rloo_started`、`rloo_round_committed`、`rloo_evaluation`、`rloo_completed` 为准。
- **评估胜率**：见 `rloo_evaluation_summary.mean_win_rate`。带 `panel=curriculum` 的曲线会随课程升阶改变难度，跨轮绝对强度比较以独立固定 A10 面板为准。先按角色计算贪心整局胜率，再等权平均。
- **双时间尺度 Critic 拟合**：关注 `critic_value_loss`（总体 HL-Gauss 交叉熵）、`critic_combat_value_loss`（微观战斗）、`critic_between_combat_value_loss`（宏观战略）、`critic_win_loss`（终局胜率 BCE）、`critic_hp_loss`（战后血量 SmoothL1）、`critic_brier_score` 与 `critic_explained_variance`，配合 `credit_diagnostics` 查看优势分布。
- **解耦异步更新与防死锁监控**：
  - `lag_kl`（$D_{\rm lag} = D_{\rm KL}(\mu\|\nu)$）衡量异步采集滞后，`update_kl`（$D_{\rm update} = D_{\rm KL}(\nu\|\pi_\theta)$）衡量本轮更新步幅并驱动 `kl_early_stop` 与 `adaptive_kl`；
  - `raw_max_gap`、`softcap_sat_frac`、`dead_option_frac` 与 `dead_option_by_character` 监控动作头饱和与战略选项灭绝风险；
  - `restart_runs` 与 `restart_win_rate` 反映 FDR 三幕补考局的占比与转化率。
- **梯度裁剪与数值核对**：`actor_gradient_norm` / `actor_gradient_clip_scale` 与 `critic_gradient_norm` / `critic_gradient_clip_scale` 分别监控主干/策略与 Critic 头；开启 `train --debug-validation` 会按训练批次核对 `max_behavior_log_probability_error`（默认容差 `0.005`）并启用全量参数/优化器有限性检查。
- **GPU 遥测（`summary.gpu` 与 `gpu-summary.json`）**：在 CUDA 环境下按设备 UUID 采样利用率、功耗与显存；`AUTOSPIRE_GPU_TELEMETRY=0` 可关闭，`=1` 强制要求监控可用。
