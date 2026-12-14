# 本地引擎

AutoSpire 默认使用进程内 Rust 模拟器 [`vendor/spire-sim`](../vendor/spire-sim)（STS2 **v0.114.0**，支持含愚者在内的 6 角色与 330 项真实怪物招式词表）作为高速训练与评估主线引擎，通过 `ctypes` 直接调用 `libspire_native.{dylib,so}`，零 `.NET 9` / `sts2.dll` 依赖。构建命令：

```sh
python3 vendor/spire-sim/tools/build_campaign.py
```

当 `engine.fork` 指向 `vendor/spire-sim` 时，[`EngineSession.launch`](../src/autospire/engine/session.py) 与 `EnginePool` 自动分派至 [`RustEngineSession`](../src/autospire/engine/rust_session.py)。 [Colab 与跨机运行说明](colab.md) · [Rust 模拟器集成规格](../specs/rust-simulator-v0114-20261211.md)

## Rust 训练边界

[编译器](../src/autospire/engine/training_vocabulary.py) 合并原生注册表、公开模板、版本快照与[审核效果](../data/static/v114-mechanisms.json)。词表由采集器安装一次，会话共享同一份不可变分配。定义索引从 1 开始，0 供特权列未知定义占位。规则、字段变换、有效绑定、操作和角色进入检查点身份。仅切换设备、并发数或批宽可沿用同一词表。

[原生模块](../vendor/spire-sim/spire_native/src/training/) 从分段公开帧生成稀疏记录、关系、候选和特权列。地图和牌组按模拟器版本缓存。Python 通过[只读数组](../src/autospire/engine/native_frame.py)保留轨迹、选择可见域并驱动异步任务。Rust 就绪队列按容量、工作量和等待截止时间返回请求 ID，主机打包重定位行索引。PyTorch 在设备上生成可学习表示。旧读者持有原生分配，后续局不会覆盖其数组。

更新原生库后按上方命令重新构建。当前训练 ABI 和规则指纹已变化，旧检查点不能续训。Rust 在开局和完整动作后自动执行唯一合法结果，直至出现选择或可信终局。强制步骤不占策略预算。超时或取消在步骤之间检查，失败的局不能作为终局。Python 仍管理组与槽位、采样键、设备传输和更新。Rust 在[采集池](../src/autospire/engine/native_pool.py)中批量推进会话，保留动作路径、联合概率和相邻边界，供训练核对。

- `rolloutConcurrency` 限制并发局数。`AUTOSPIRE_RUST_WORKERS` 控制池内线程数，默认取池容量、8 和进程可用 CPU 数的最小值，显式设置也受池容量限制。
- `AUTOSPIRE_RUST_FRAME_MIB` 默认 2048，按池估算已发布帧、共享静态列和强制事件等保留分配，最后一个持有者释放才归还额度。单项超限直接失败，暂时不足最多等一秒，受请求超时和取消约束。该值不限制整个进程、模拟器实例、临时打包或显存。设备批量仍受 `rolloutBatchWorkLimit` 和训练内存计划约束。
- 冻结基准读取 `native_pool`，在线逐轮读取 `actor.native_pool_cumulative`。同一池的累计值不能跨轮相加。`peak_jobs` 是提交到取回期间的作业峰值，Actor 的 `peak_ready_requests` 是等待采样的请求峰值。对照命令和测量限制见[采集池报告](../reports/native-collection-pool-20261213.md)。

开启 `--debug-validation` 后，诊断摘要的 `native_recipe_advance_ms` 包括规则推进和公开帧生成，`native_recipe_encode_ms` 包括训练编码与连续性。两者已包含在 `native_recipe_ffi_ms` 中。`native_response_bytes` 是列长度之和。并发累计服务时间可重叠。详见[验收报告](../reports/training-batch-validation-20261212.md)。

## 轻量原版 DLL 对拍工具（Oracle）

原 C# 引擎 [`vendor/sts2-cli`](../vendor/sts2-cli) 仅作为本地轻量 Oracle 保留，用于目录导出与同种子规则对拍（不再作为高速训练并发主线或 Colab 依赖）。原生游戏版本为 Steam public-beta build `24724944`（`v0.111.0+41cef1ea`），`vendor/sts2-cli/lib/` 存放隔离的原版游戏 DLL 副本。

### C# 构建与执行（仅本地对拍需要）

新环境需要 .NET 9 SDK 和固定版本的游戏文件。运行 `vendor/sts2-cli/setup.sh /path/to/game/data` 将原版 `sts2.dll` 及其依赖复制到 `vendor/sts2-cli/lib/`。可将 `9.0.20` 运行时安装到项目内（`--runtime dotnet --version 9.0.20 --install-dir "$PWD/.local/runtime/dotnet" --no-path`），或省略训练配置中的 `engine.dotnet` 自动使用 `PATH` 中的 `dotnet`。

从主仓库根目录执行构建：

```sh
engine="$PWD/vendor/sts2-cli"
export DOTNET_CLI_HOME="$PWD/.local/runtime/dotnet-home"
export NUGET_PACKAGES="$PWD/.local/cache/nuget"

dotnet build -c Release "$engine/src/Sts2Headless/Sts2Headless.csproj"
```

C# 对拍引擎采用 Protobuf 协议，由 Python 会话传入 `--protobuf --public-decisions` 启动。stdin 命令使用 `google.protobuf.Struct`，stdout 回复使用 `PublicReply`（控制面 `control` 与在线配方 `recipe`，另可携带 `critic_inputs`）。双向帧均以 varint32 为长度前缀，消息体上限为 64 MiB。 [传输契约](../specs/scene-action-schema-20261117/protobuf.md) · [配方契约](../specs/rust-training-batches-20261212.md)

## 实际运行的游戏程序集与计时

新安装直接复制 Steam 原版 `sts2.dll` 至 `vendor/sts2-cli/lib/sts2.dll`。原版的回合等待保留父动作出队、回合末效果和死亡发生的次序，由 [GameLibrary.cs](../vendor/sts2-cli/src/Sts2Headless/Runtime/GameLibrary.cs) 解析加载，地图路径剪枝优化由 [MapPruning.cs](../vendor/sts2-cli/src/Sts2Headless/Headless/Compatibility/MapPruning.cs) 在 macOS 与 Linux 统一安装。

设置 `AUTOSPIRE_COMMAND_TIMING=1` 后，CLI 在 stderr 为每次命令记录分段墙钟，覆盖等待原生队列、基础展示、地图生成、自动推进与输入等待。 [分项及实测](../issues/schema-015.md#协议线程的等待与基础展示)

## 开局与精确 RNG

所有开局均使用 `standard_unlocked` 独立空档模式，按种子从全解锁幕池选择首幕；`start_run` 与 `autospire_grpo_start` 使用精确 RNG 模式 `exact`（实现身份 `native_v1`）。引擎拒绝不支持的 RNG 模式。首个成功回复的顶层 `run_start` 返回实际种子、角色、进阶、幕池和 RNG 模式。 [RNG 架构决定](adr/0007-engine-rng-modes.md)

## 命令配置

从仓库根目录运行 `autospire`。[`configs/autospire.yaml`](../configs/autospire.yaml) 中的 `model` 和 `training` 路径相对于该文件，分别指向 `models/` 和 `training/` 下的默认配置。用 `autospire --config PATH <子命令>` 可指定另一份入口文件。子命令的 `--model PATH` 和 `--training PATH` 独立覆盖各自默认值，显式路径相对于工作目录。

## 运行目录

从仓库根目录执行以下命令时，单独给出的运行名按命令归入 `.local/runs/`。传入 `./name`、其他带 `/` 的相对路径或绝对路径时，命令使用指定位置。

| 命令 | 运行名对应的目录 |
|---|---|
| `autospire train <运行名>` | `.local/runs/train/<运行名>` |
| `autospire restore-checkpoint <持久目录> <运行名>` | `.local/runs/train/<运行名>` |
| `autospire collect <运行名> <种子>…` | `.local/runs/collect/<运行名>` |

## 在线策略与采集

`autospire collect` 是轻量诊断冒烟命令，按训练配置中的 `engine` 启动对应模拟器，使用均匀随机合法策略跑通指定种子，核实引擎会话、词表安装、合法动作路由与真实终局，并在 stdout 输出 JSON 摘要。可用 `AUTOSPIRE_CHARACTER` 和 `AUTOSPIRE_ASCENSION` 覆盖开局角色与进阶。 [采集入口](../src/autospire/cli.py) · [采集实现](../src/autospire/rollouts/recipe_collection.py)

```sh
uv run --project . --locked autospire collect smoke-01 EXAMPLE-SEED --budget 120
```

`--lanes` 默认为 1，`--budget` 默认为训练配置中的 `engine.decisionBudget`。

C# 对拍引擎声明 `ready.run_reuse_version=2`、`ready.automatic_advance_version=2` 与 `ready.run_progress_scope="per_run_v1"`。上一局停在已知原生命令边界时，下一局可以用 `start_run` 的 `reuse_process:true` 请求清场续开，沿用同一进程的静态目录与已安装配方词表。若暖启回执为 `reuse_unavailable` 且证明 `start_attempted:false`，采集器退役该进程并允许同一槽冷开一次。未确认动作、失联或启动结果不明会退役进程并保留原槽结果。 [结算与复用规格](../specs/grpo-engine-lifecycle-20261122.md)

## 整局 RLOO 训练

主线在线采样和训练重算共用 Rust 生成的数值记录。模型在启动时绑定原生定义目录和配方词表（`install_recipe_vocabulary` 一次握手确认），并按 `trainingSeed` 初始化第 0 轮检查点。内存中保留正在更新的一轮轨迹，启用流水线时额外保留至多一轮待更新轨迹。训练落盘轮次指标、事件流与检查点。 [当前配方契约](../specs/rust-training-batches-20261212.md)

`autospire model-info` 只读显示模型面板，包括精度、模型结构及各模块的参数量和占比。添加 `--vocabulary-from <检查点目录>` 可从权重文件头读取词表大小，计算完整参数量。

`autospire preview` 从 YAML 或 JSON 导出 Netron 可读的模块结构图，默认保存到 `.local/previews/<模型名>-training.netron`。用 `--view sampling` 查看在线采样路径，加 `--extra preview` 和 `--open` 在浏览器打开本机 Netron，导出可独立于引擎和 MLX 完成。 [Netron](https://github.com/lutzroeder/netron)

```sh
uv run --project . --locked --extra preview autospire preview --open
```

`autospire train` 接收实验名或目录，可加 `--model`、`--training`、`--debug-validation` 和 `--checkpoint-store`。默认使用五角色配置：

```sh
uv run --project . --locked autospire train rloo-all-characters-adaptive
```

每轮冻结采样权重，同组各槽使用相同开局和独立策略随机流。未取得资格的槽使用原计划重试一次。封组后，每个合格槽用自己的 `remaining-progress-v1` 得分减去同组其他合格槽的平均得分。策略组至少需要两个合格槽。 [槽级资格](../specs/online-training-performance-20261126.md#b4-槽级资格一次重试与封组)

策略损失使用当前策略计算每个完整动作的 logP 与精确熵，并按 RL v2 契约结合双向 PPO 比率裁剪（`ppoClipEpsilon`）、分域策略规约（`policyReduction`，默认 `balancedByPhase`）、分域熵正则与无偏凸混合优势更新；`maxPolicyLag > 0` 或 `updateEpochs > 1` 时必须配置正的 `ppoClipEpsilon`。确立终局且有监督目标的轨迹继续供后继预测。每轮按设备批累积梯度，由 Moonlight Muon（隐藏线性矩阵）与伴随 AdamW（其余参数）更新，更新后的权重作为内存快照供在线采样与留出评估使用。 [RL 算法 v2 规格](../specs/rl-algorithm-v2-20261208.md) · [训练调度](../src/autospire/training/online.py)

Python 配方场景主干在注意力和 SwiGLU 前馈各自的残差分支前应用 RMSNorm，末层残差后再应用一次 RMSNorm。BF16 模式下，全场景矩阵乘法使用 BF16，按需读出的末层使用 FP32。每次设备调用把多个场景的有效 token 连续打包，由 `int32` 偏移标记场景边界并隔离注意力。 [模型实现](../src/autospire/torch_model/recipe_policy.py) · [注意力实现](../src/kernels/torch_scene_attention.py) · [现行架构决定](adr/0011-visible-scene-interactive-policy.md)

场景按当前决策类型划分可见域：战斗场景隐藏 `map_nodes` 与永久 `deck`，保留活牌堆、敌人、能力、药水、遗物、充能球与宠物；地图旅行场景保留全部可达 `map_nodes`；其余非战斗场景保留永久 `deck` 与 `noncombatMapDepth`（默认 `2`，`0` 表示隐藏）控制的前方可达地图节点。所有场景以度归一化与有界位置调制将 10 类纯叶子属性折叠进宿主实体；动作根与选择前缀直接读取主干归一化输出 `H` 与单 `scene_summary` 槽，经 2 层 SwiGLU 交互头评分。后继段使用主干外独立薄块（如 `"[A-L] | M"`，竖线两侧不可复用同一字母块）及独立 `successor_norm`/`successor_out`，在主干出口经非对称 PCGrad + `differenceGradCap` 平衡辅助梯度。 [架构决定](adr/0011-visible-scene-interactive-policy.md)

`autospire_recipe_prefix` 接收场景修订、原动作路由、已选前缀及可选待添加目标，返回新前缀、选中行和合法后继。原生结算后推进一次 MinGRU 历史。 [前缀接口](../src/autospire/engine/session.py)

### 特权 Critic 与主要配置

模型必须启用特权 `critic`（`layers >= 1`）。独立的价值 Transformer 复用经 `stop_gradient` 截断的 Actor 主干归一化出口 `H`（含 `h_summary` 与可见场景实体表征）、MinGRU 历史和特权列（真实抽牌序列、遭遇前缀、敌招与合法问号房预览），读出层为 `[0, 1]` 区间上的 HL-Gauss 分类分布头（默认 `bins=51`，$\sigma=0.75\Delta$），以交叉熵拟合双时间尺度 $\text{TD}(\lambda)$ 剩余进度目标。 [模型配置](../configs/models/scene-20m-mingru-critic.yaml) · [训练配置](../configs/training/rloo-all-characters.yaml)

| 配置位置 | 字段 | 默认值与含义 |
| --- | --- | --- |
| 模型 | `sceneLayers` | 场景层执行顺序，如 `"[A-L] \| M"`。左侧为主干，右侧为独立薄后继块，两侧不可共享字母。 |
| 模型 | `noncombatMapDepth` | 非战斗场景保留的前方可达地图跳数，默认 `2`，`0` 表示隐藏。 |
| 模型 | `logitSoftcap` | 默认关闭。设为正数 $C$ 后在动作与多选前缀打分 `log_softmax` 前施加 $C\tanh(z/C)$，采样与训练对称生效。 |
| 模型 | `embeddingWidth`、`embeddingPrecision`、`embeddingNormalization` | 词表宽度与加权聚合精度默认跟随场景，归一化默认 `rmsnorm`，也可设 `none`。 |
| 模型 | `historySlots`、`historyLayers`、`historyWidth`、`historyHeads` | 各历史槽独立递推，共享 MinGRU 权重，出口经 `RMSNorm + Linear` 投影到场景宽度。 |
| 模型 `critic` | `layers`、`bins`、`readoutHiddenWidth`、`readoutLayers` | 必填特权价值头：`layers >= 1`，HL-Gauss 桶数默认 `51`，读出默认 1 层隐藏层。 |
| 训练 | `groupsPerRound`、`groupSize`、`rolloutConcurrency` | 每轮开局数、每组计划槽数、同时运行的模拟器会话数。 |
| 训练 | `maxPolicyLag` | 已提交优化器更新数的滞后上限，默认 0，设为 1 启用下一轮预取；正值时须配置 `ppoClipEpsilon`。 |
| 训练 | `rolloutBatchSize`、`rolloutBatchWorkLimit`、`rolloutBatchWaitMilliseconds` | 就绪决策的目标批宽、工作量上限和凑批等待。 |
| 训练 | `trainingMemoryBudgetMiB`、`mlxCacheLimitMiB` | RLOO 更新的设备活跃内存估算上限（默认 12288 MiB，五角色配置为 8192 MiB）与空闲缓存上限。 |
| 训练 | `optimizer`、`learningRate`、`weightDecay`、`maxGradNorm` | 统一使用 Moonlight Muon + 伴随 AdamW，共用基础学习率、解耦权重衰减（默认 0.01）、学习率调度与全局梯度裁剪。 |
| 训练 | `ppoClipEpsilon`、`updateEpochs` | 双向 PPO 比率裁剪 $\epsilon$ 与同轮更新 Epoch 数（默认 `1`；`updateEpochs > 1` 须启用 `ppoClipEpsilon`）。 |
| 训练 | `policyReduction`、`advantageNormFloor`、`combatEntropyWeight`、`betweenCombatEntropyWeight` | 策略损失规约（默认 `balancedByPhase`）、按阶段保底 RMS 优势缩放下限与分域精确熵权重。 |
| 训练 | `criticValueWeight`、`criticValueReduction`、`criticWarmupRounds` | HL-Gauss 价值交叉熵权重（0.5）、价值规约（默认 `balancedByPhase`）与 Critic 预热轮数。 |
| 训练 | `criticCreditWeight`、`combatCreditWeight`、`betweenCombatCreditWeight`、`combatLambda`、`betweenCombatLambda` | 无偏凸混合优势权重 `(1 - w) * A_RLOO + w * A_GAE` 与双时间尺度 $\text{TD}(\lambda)$ / GAE 系数（0.95、0.9）。 |
| 训练 | `differenceWeight`、`differenceGradCap`、`sceneEncoderEmaDecay` | 后继预测损失权重（1.0）、主干出口非对称 PCGrad 截断上限（0.2）与目标编码器 EMA 衰减率（0.98）。 |
| 训练 | `rolloutCharacters`、`curriculum`、`evaluation` | 多角色轮转、按角色留出胜率逐级晋升进阶与角色自适应抽样配置。 |

### 训练面板、调试与检查点恢复

交互终端在 stderr 显示中文训练面板，历次训练和评估事件写入实验目录下的 `events.jsonl`。运行内置零依赖本地 Web 面板（按偏移量增量直读 `events.jsonl`）：

```sh
uv run --project . --locked autospire dashboard --host 127.0.0.1 --port 7860
```

`train --debug-validation` 会在同版轮次按训练批次重算完整动作的 logP 并与在线采样记录比较（默认容差 `0.005`）。正常训练在更新前验证归约目标、累积梯度和候选优化器状态的有限性。

训练在初始化、距上次保存满 10 分钟后的第一个完整轮次、评估触发课程晋升以及正常结束时原子发布检查点（`ExperimentLock` 独占锁 + 临时目录 `fsync` + `os.replace`），每个实验只保留最新一份 `round-N/`。按 `Ctrl+C` 或发送 `SIGINT` 会收尾当前更新、保存最近完整轮次并以状态码 `130` 退出。

`checkpoint.json` 以明文记录模型结构、优化器类型与词表身份。续训时核对模型结构、优化器类型、实体词表与 Critic 招式词表一致性（`model.load_weights(..., strict=True)`），不匹配时直接指出具体差异字段；调整 `engine.dotnet` 路径、`rounds` 或学习率等非结构项不会阻断续训。使用 `--checkpoint-store <持久目录>` 时，每次本地发布后单向镜像 `round-N/` 到持久目录（保留最近 2 份有效目录，忽略 `.DS_Store` 等无关文件），新会话通过 `autospire restore-checkpoint <持久目录> <新实验>` 恢复。

离线校验批次切点可运行 `uv run --project . --locked --group planning-oracle python -m pytest -q tests/autospire/test_batch_planning_z3.py`。

## 自动推进与原生进度

Rust 按局核对修订、合法候选与前缀。选牌以原生确认完成一次动作，空提交和取消有独立的完成控制。采集器按实质决策计入 `decisionBudget` 并派生采样随机键。Rust 的 `training_advance` 每批执行提交动作并附带最多 32 个唯一合法的完整后继。满批仍无分支时自动续批，最后一次决策也结算到下一选择或可信终局。强制链没有总步数上限，每次续批前按 `timeoutSeconds` 检查本次结算的累计时间，超时保留已有证据并退役会话。模型只接收决策、完整动作和折叠后的公开结果。选取后仍需确认的步骤走前缀协议，唯一合法前缀不调度模型，照常推进随机键。每个确认动作保留独立修订、公开变化、实体连续性和进度，只有最终实质决策提供下一份 Critic 输入。续行失败保留已确认前缀并停用该会话。[第二轮实测与提取计划](../reports/rollout-and-mechanisms-20261212.md)可信终局须有原生胜负记录。轨迹只使用有证据的跨步对应，敌人以战斗编号及 UID 关联。

C# 对拍路径用 `recipe_route` 提交当前修订的动作，并按同一批容量请求自动续行。Protobuf 回执 `RecipeReply.successors` 按原生顺序记录显式动作和已确认的续行后继，并附带 `execution_progress`（按幕记录正式进入的地图节点数与 Boss 胜场）。续行故障时，采集器保留已确认前缀并退役该会话。 [原生推进](../vendor/sts2-cli/src/Sts2Headless/AutoSpireAutomaticAdvance.cs) · [原生进度](../vendor/sts2-cli/src/Sts2Headless/AutoSpireProgress.cs) · [会话入口](../src/autospire/engine/session.py)

战斗中手牌、牌堆与战斗候选的实例键仅在当前决策有效，跨修订关联来自引擎发布的实体连续性证据。 [原生洗牌和引用](../specs/scene-action-schema-20261117/native-audit/ordered-continuity.md)

## 原生检查

先构建引擎，再从子仓库构建并运行原生检查（`Observation.Checks` 与 `Operations.Checks` 不传参数时默认执行全部不启动原生对局的纯内存检查）：

```sh
engine="$PWD/vendor/sts2-cli"
runtime="$PWD/.local/runtime/dotnet/dotnet"
export DOTNET_CLI_HOME="$PWD/.local/runtime/dotnet-home"
export NUGET_PACKAGES="$PWD/.local/cache/nuget"

cd "$engine"
dotnet build -c Release tests/GodotStubs.Smoke/GodotStubs.Smoke.csproj
"$runtime" tests/GodotStubs.Smoke/bin/Release/net9.0/GodotStubs.Smoke.dll

dotnet build -c Release tests/Output.Checks/Output.Checks.csproj
"$runtime" tests/Output.Checks/bin/Release/net9.0/Sts2Headless.dll

dotnet build -c Release tests/Observation.Checks/Observation.Checks.csproj
"$runtime" tests/Observation.Checks/bin/Release/net9.0/Observation.Checks.dll
"$runtime" tests/Observation.Checks/bin/Release/net9.0/Observation.Checks.dll "$engine" map_pruning

dotnet build -c Release tests/Operations.Checks/Operations.Checks.csproj
"$runtime" tests/Operations.Checks/bin/Release/net9.0/Operations.Checks.dll
"$runtime" tests/Operations.Checks/bin/Release/net9.0/Operations.Checks.dll "$engine" run_reuse
"$runtime" tests/Operations.Checks/bin/Release/net9.0/Operations.Checks.dll "$engine" hover_cards
```

跨进程 Python 原生配方与会话回归从主仓根运行：

```sh
AUTOSPIRE_NATIVE_TESTS=1 uv run --project . --locked python -m pytest -q tests/autospire/test_native_recipe_session.py tests/autospire/test_engine.py
```

## 子模块迁移

[`.gitmodules`](../.gitmodules) 指向私有仓库 `syntaxHighlight/sts2-cli`。有访问权限且主仓库记录的 gitlink 已可从远端获取时，使用 `git submodule update --init vendor/sts2-cli`。离线迁移先用 `git ls-tree HEAD vendor/sts2-cli` 核对 gitlink，再通过 Git bundle 迁移选定分支的提交历史（游戏 DLL 单独从本地安装准备）：

```sh
bundle=/absolute/path/sts2-cli.bundle
branch=$(git -C vendor/sts2-cli symbolic-ref --short HEAD)
git -C vendor/sts2-cli bundle create "$bundle" "refs/heads/$branch"
git -C vendor/sts2-cli bundle verify "$bundle"
```

在匹配主仓库 gitlink 的新工作区，用同一个 `bundle` 和 `branch` 值执行：

```sh
git submodule init
git clone -b "$branch" "$bundle" vendor/sts2-cli
git submodule absorbgitdirs vendor/sts2-cli
git submodule update --no-fetch vendor/sts2-cli
```
