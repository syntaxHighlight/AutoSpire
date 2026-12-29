# 训练与运维指南

V5 默认按角色独立升阶，另设固定难度对照评估。算法取舍和 V4 证据见 [ADR-0006](adr/0006-v5-rloo-and-value-design.md)，牌堆和运行记忆的输入变更见 [ADR-0007](adr/0007-direct-pile-groups.md)。

**首轮训练只采用 [默认入口](../configs/autospire.yaml) 的一套配置。** 用已有教师语料轻蒸馏 12 层、宽 384 的 Actor 并同步用终局标签预热特权 Critic，随后从 A0 启动并在 Round 0 完成各角色初始高速级联定级，前 8 轮冻结 Actor 对齐学生分布校准 Critic，再按每轮 192 组 × 2 局联合训练。规模基准中的 D 只用于对照。首个完整评测周期看固定难度、角色等权的整局贪心胜率，各角色另看 Critic EV、BSS 和历史进阶胜率。课程面板用于升阶，跨轮比较时保持评测难度和种子不变。

**已知数值风险**　在 L4（SM89）联合训练复测中，默认模型的三轮联合训练完成；另载入第 79 轮基准权重后，同版本行为对数概率核对仍有 1/2,340 个动作超过 0.005（最大 0.008485），触发严格调试校验（详情见[关键问题与教训](lessons-learned.md)）。本次保留 0.005 阈值，尚未验证长训稳定性和策略收益。

相关文档：[系统架构](architecture.md) · [本机与 Colab 训练](colab.md) · [Docker 与服务器部署](docker.md) · [R2 存储与在线面板](r2-dashboard.md) · [性能剖析](profiling.md) · [关键问题与教训](lessons-learned.md) · [RLOO + 战斗 GAE 与特权 Critic 决策](adr/0003-rloo-combat-gae-and-privileged-critic.md) · [V4 架构减法与离线 Bootstrap 决策](adr/0005-v4-simplified-architecture.md)

---

## 首次运行

1. 在仓库根目录运行 `uv sync --locked`，再运行 `python3 vendor/spire-sim/tools/build_campaign.py --python "$PWD/.venv/bin/python"` 更新原生扩展。V5 需要配套的场景词表、动作分组和特权帧。
2. 使用新实验名。V4 权重、优化器与旧版离线语料不能直接使用。两类专家都位于前四层的旧模型也不能直接加载到新布局。没有现行教师时可以从随机初始化开始，但要先检查胜利样本是否足够。
3. 默认配置为 [12 层 Actor](../configs/models/scene-l12-d384-v5.yaml) 和 [每轮 192 组的训练计划](../configs/training/rloo-192x2-g4-v5.yaml)。旧版显存与吞吐数据无法预测本版开销。建议在目标 GPU 上先用短基准检查峰值显存、吞吐和静态桶命中率。

**已有教师语料**　V2 R8192 的 12,000 局、7,271,181 步已转换为 `autospire-bootstrap-v2`，可用 `uv run autospire bootstrap v5-bs --dataset v2-r8192-a0a9-12000-actor --epochs 2 --storage s3://autospire` 蒸馏 Actor。新目录保留所有合法动作的联合对数概率，移除旧价值头标签。S3 中 [ADR-0005](adr/0005-v4-simplified-architecture.md) 提及的旧目录已清理。转换时校验全部 50 个分片，按角色与进阶抽样重放 60 局共 36,100 步。原档不含逐项候选身份，无法单靠重放核对所有未选动作的顺序。语料只覆盖 A0–A9。

**冷启动风险**　默认从 A0 起步并在 Round 0 做初始定级，强角色会沿 ≥85% 胜率高速级联到各自合适进阶，弱角色则留在低阶保持正样本密度。若从随机初始化且不经蒸馏直接开始，采用纯胜负奖励时可能长时间没有胜利。默认 8 轮校准共计划 3,072 局。若各角色全部零胜，Critic 只见过负标签，局外 RLOO 也缺少同组胜负差异。此时应先检查分角色有效终局数、胜场和估值分布，再决定是否继续长跑。校准损失下降本身不能说明策略已经学会通关。`bench online` 跳过校准，不能用来验证冷启动效果。

## CLI 速查表

从仓库根目录统一通过 `uv run autospire <子命令>` 执行；纯控制端（申请 Colab、查看 R2 存储、打开本地面板）可加 `--no-default-groups` 跳过 PyTorch 依赖。

| 任务 | 常用命令 | 说明 |
| --- | --- | --- |
| **新训** | `uv run autospire train R1 --gpu local` | 默认前 8 轮只校准 Critic，随后联合训练。可用 `--critic-warmup-rounds` 覆盖。 |
| **导出离线语料** | `uv run autospire export-bootstrap v5-corpus --teacher R1 --storage s3://autospire` | 需要可加载的教师。使用 `autospire-bootstrap-v2`，记录来源、轮次、终局和完整合法动作的联合对数概率。 |
| **蒸馏 Actor 与预热 Critic** | `uv run autospire bootstrap v5-bs --dataset v5-corpus --epochs 2 --storage s3://autospire` | 可重复指定 `--dataset`。联合动作分布 Forward-KL 蒸馏公开策略，同时用真实终局 `Y` 预热停止梯度的特权 Critic。 |
| **接力 RL** | `uv run autospire train v5-rl --init-from v5-bs --storage s3://autospire` | 只读加载模型权重，从第 0 轮启用新优化器，按在线配置校准 Critic。 |
| **续训 / 延长轮数** | `uv run autospire resume R1 --gpu local --rounds 8192` | 复用已保存的 `model.json` / `training.json` 与最新完整检查点；`--rounds` 可拉长目标总轮数，`--training` 可替换训练配置并记录调整日志。 |
| **Colab 远端训练 / 预热** | `uv run --no-default-groups autospire train R1 --gpu G4,A100,L4 --max-retries 6 --request-timeout 60` | 按优先级抢占 Colab GPU；`train` / `resume` / `bootstrap` / `export-bootstrap` / `eval` 均支持 `--gpu` / `-s` 远端分发。详见 [本机与 Colab 训练](colab.md)。 |
| **独立评估** | `uv run autospire eval R1 --count 32` | 默认按固定对照难度贪心评估，独立于当前课程进度。可用 `--ascension 10` 统一进阶，`--no-greedy` 改用采样，或重复 `--character` 限定角色。结果独立保存。 |
| **在线基准测试** | `uv run autospire bench online bench-01 --rounds 8 --warmup 3 --gpu-telemetry` | 跳过 Critic 单独校准，测量联合训练的端到端吞吐与显存；支持 `--checkpoint`、`--timeline`、`--nvtx`、`--cpu-profile`、`--memory-snapshot`。详见 [性能剖析](profiling.md)。 |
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

默认入口为 [configs/autospire.yaml](../configs/autospire.yaml)。用 `--config` 指定入口文件，或用 `--model` 和 `--training` 分别指定模型和训练配置。

### 模型

| 字段 | 默认值 | 作用 |
| --- | --- | --- |
| `width` / `heads` / `sceneLayers` | 384 / 6 / `[A-L]` | 12 层公开场景主干，每头宽 64。 |
| `characterExperts` / `sceneExperts` | `[A-D]` / `[I-L]` | 前 4 层共享 640、角色专家 512，中间 4 层全共享 1152，后 4 层共享 896、场景专家 256。 |
| `noncombatMapDepth` | 5 | 局外保留的前方可达地图跳数。 |
| `logitSoftcap` | 24 | 类别和类内分数分别限幅并归一化，采样、贪心、蒸馏、PPO 都使用联合概率。 |
| `critic` | 4 层 / 1 层读出 | 特权分支输出一个最终胜率。对公开主干和共享实体嵌入停止梯度。 |
| `precision` | bfloat16 | CUDA 训练使用 BF16、锁页内存与融合算子。主权重、损失归约保留 FP32。 |

### 在线训练

| 字段 | 默认值 | 作用 |
| --- | --- | --- |
| `rounds` / `groupsPerRound` / `groupSize` | 2048 / 192 / 2 | 每轮 384 局（每角色 32 个独立种子）。同组共享开局并独立采样动作，至少两局合格才能计算留一基线。 |
| `rolloutCharacters` / `rolloutAscensions` | 每角色 32 组 | 角色等额轮转。独立评估和关闭课程时按固定难度运行，Defect 和 Regent 为 A10，其余四角色为 A9。 |
| `rolloutConcurrency` / `rolloutBatchSize` / `rolloutBatchWorkLimit` | 256 / 64 / 131072 | 并发局数、采样目标批宽、单批工作量上限。 |
| `engine.decisionBudget` | 1500 | 超预算或引擎失败的局没有胜负标签。 |
| `criticWarmupRounds` / `learningRate` / `criticLearningRateMultiplier` / `warmupUpdates` | 8 / 0.00009 / 2.0 / 32 | 前 8 轮冻结 Actor 对齐校准 Critic。两个分支从各自首次更新开始预热，之后学习率固定。 |
| `ppoEpochs` / `updateMinibatches` / `ppoClipEps` / `targetKl` | 1 / 4 / 0.2 / 0.02 | 每轮一次遍历，分四个小批更新。滞后策略的首批也检查 KL，超限时停止且不提交该批。 |
| `combatPolicyShare` / `combatLambda` / `betweenCausalBeta` | 0.65 / 0.985 / 0.20 | 战斗内单场 GAE，局外 RLOO 修正。优势按战斗与局外分域 RMS 归一化。 |
| `combatEntropyWeight` / `betweenCombatEntropyWeight` | 0.0025 / 0.006 | 战斗与局外各自的固定原始熵系数。 |
| `evaluation` | 每 64 轮，每角色 256 个种子 | 按角色当前进阶进行贪心留出评估，并判断是否晋级。 |
| `forking` | 主线 [rloo-192x2-g4-v5.yaml](../configs/training/rloo-192x2-g4-v5.yaml) 默认启用自动门控（`groupRate: 0.5`、`minWinRate: 0.15`、`maxWinRate: 0.78`）；全量对照见 [rloo-160x2-fork-v5.yaml](../configs/training/rloo-160x2-fork-v5.yaml) | Y 型共享前缀无放回反事实分叉（自动跳过 Critic warmup，按 `(character, ascension)` 近期胜率区间自动启停、事前可测触发、Rao-Blackwellized 四段信用与 Critic 成对排序监督）。 |

### 课程与升阶

默认从 A0 开始并在 Round 0 执行初始定级，最高 A10。每个角色独立计算下列比例，单轮会有取整及抽样波动。将 `curriculum` 设为 `null` 可关闭课程，训练使用 `rolloutAscensions`。

| `curriculum` 字段 | 默认值 | 作用 |
| --- | --- | --- |
| `initialAscension` / `maxAscension` | 0 / 10 | 统一从 A0 起步，Round 0 初始定级自动把强角色级联到各自合适进阶。 |
| `frontierMinFraction` / `retentionFraction` | 0.70 / 0.10 | 当前进阶预留 70%，历史进阶从 A0 起均匀轮转 10%。余下 20% 按各级近期胜率 p 的 4p(1−p) 加权，包含当前进阶。 |
| `frontierPreviewFraction` | 0.10 | 当前进阶最近 8 个合格组累计至少 16 局、平滑胜率 ≥ 35% 时，从当前名额中抽约一成训练下一进阶。达到上限后不再预览。 |
| `promotionWinRate` / `forcePromotionWinRate` / `minCriticEv` / `consecutivePasses` | 0.55 / 0.85 / 0.15 / 2 | 常规升阶需连续两期完整评估胜率 ≥ 55%，且两期各自的当前进阶 Critic EV ≥ 0.15、BSS > 0；完整贪心胜率 ≥ 85% 时单次免除连续期数与 Critic 门控立刻升 1 阶，并对触发升阶的角色自动级联续测 $A_{n+1}$ 直到低于 85% 或达到 `maxAscension`。 |

看 `rloo_curriculum.characters` 里的 `reasons`、`critic_runs`、`critic_ev`、`critic_bss` 和 `consecutive_passes` 判断停留原因。EV 和 BSS 使用本周期冻结的训练采样预测，每局等权。BSS 的基准是该角色在该进阶本周期的常数胜率。缺少胜局或败局时两项均为空，本期不达标。下一进阶的 `preview_*` 只作诊断。公式与决策依据见 [ADR-0006](adr/0006-v5-rloo-and-value-design.md)。

## 检查点、存储与跨机恢复

### 检查点格式与校验（`autospire-checkpoint-v7`）

- 保存模型、优化器、Actor 和 Critic 各自的实际更新步数与评估回执。恢复时保持各分支的预热进度。启用课程时同时保存各角色进阶、近期胜负、周期内的预测误差统计与连续达标次数。升阶后立即保存，恢复时不会用同一面板重复晋级。
- **发布时机**：第 0 轮初始化、周期性检查点（`--checkpoint-every-rounds` 或配置 `checkpointEveryRounds`，默认每 `64` 轮）、S3 里程碑归档（`--checkpoint-archive-every-rounds` 或配置 `checkpointArchiveEveryRounds`，默认每 `1024` 轮，设为 `0` 关闭）、离线 Bootstrap 完成，以及正常结束或 `Ctrl+C`（`SIGINT`，等待在途更新完成并以状态码 `130` 退出）时原子发布。本地 `checkpoints/` 仅保留最新一份完整的 `round-N/`（待上传归档在确认前持续受保护）；S3/R2 远端除滚动保留最近 2 份完整检查点外，持久化并永久保留已标记永久归档资格的里程碑检查点（不会因后续修改归档间隔而被撤销）。
- 周期保存通过连续 pinned buffer 合并大块 D2H 将主权重与优化器状态复制到独立 CPU 快照，再交给后台写盘；归档轮一经入队即受保护，仅在远端上传确认成功后才解除，损坏或资格未知的目录一律保留现场不清理。自动选轮按用途区分：**续训与评估**要求 `model.pt`、`optimizer.pt` 与 `checkpoint.json` 三件齐全；**只读加载**（`--teacher` / `--init-from` / 观战）本地与 S3 统一仅要求 `model.pt` 与 `checkpoint.json` 两件齐全。恢复时优先采用选中清单内绑定的 `trainingConfiguration`。
- **评估断点续跑**：若评估中途失败或被中断，已完成的角色摘要会随 `evaluation_receipts` 写入清单；恢复后自动校验策略、轮次、角色、进阶、随机数实现与留出种子，仅补齐缺失角色并重算面板摘要。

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

- **评估胜率**见 `rloo_evaluation_summary.mean_win_rate`。带有 `panel=curriculum` 的曲线会随升阶改变难度，跨轮主指标使用独立固定面板。先按角色计算贪心整局胜率，再等权平均。任一角色缺少真实终局时主指标留空，查分角色结果与失败数。不同难度、采样方式或角色子集的面板应分开比较。
- **奖励与进度**分开记录。`rloo_group` 中胜利得 1，失败得 0。楼层、Boss 和 `mean_native_progress` 只用于诊断。
- **价值拟合**看 `critic_value_loss`（终局 BCE）、`critic_brier_score`、`critic_explained_variance` 及各自的 `critic_combat_*` 和 `critic_between_combat_*` 分项。长局贡献更多决策，应结合留出集胜率判断。用 `credit_diagnostics` 查看优势分布。
- **更新稳定性**看 `approx_kl`、`clip_fraction`、`kl_early_stop` 和 `optimizer_steps_performed`。校准期间 `actor_steps_performed` 应为零。若联合训练频繁首批早停，先检查采样版本和行为概率一致性。
- **梯度裁剪指标**：分别通过 `actor_gradient_norm` / `actor_gradient_clip_scale` 与 `critic_gradient_norm` / `critic_gradient_clip_scale` 报告主干/策略与 Critic 头的裁剪前范数及缩放系数。
- **`max_behavior_log_probability_error`**：开启 `train --debug-validation` 后，按训练批次重算每步动作的 logP 并与在线采样记录逐一核对（默认内置容差 `0.005`），同时启用每步全量参数与优化器状态有限性检查，用于快速定位采样路径与训练路径的数值漂移。
- **GPU 遥测（`summary.gpu` 与 `gpu-summary.json`）**：在 CUDA 环境下（Colab 或设置 `AUTOSPIRE_REVISION` 时默认开启），按设备 UUID 采样利用率、功耗与显存；`AUTOSPIRE_GPU_TELEMETRY=0` 可关闭，`=1` 强制要求监控可用。
