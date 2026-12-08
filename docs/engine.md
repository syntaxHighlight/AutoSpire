# 本地引擎

AutoSpire 的 C# 引擎位于 [`vendor/sts2-cli`](../vendor/sts2-cli)。原生游戏版本为 Steam public-beta build `24724944`（`v0.111.0+41cef1ea`）。Mac 使用 .NET 运行时 `9.0.20`，Colab Linux 使用 `9.0.23`。`vendor/sts2-cli/lib/` 使用隔离的游戏 DLL 副本。 [Colab 运行说明](colab.md)

## 构建与执行

新环境需要 .NET 9 SDK 和固定版本的游戏文件。运行 `vendor/sts2-cli/setup.sh /path/to/game/data` 准备隔离副本。可以用 dotnet-install 将 `9.0.20` 运行时安装到项目内，参数为 `--runtime dotnet --version 9.0.20 --install-dir "$PWD/.local/runtime/dotnet" --no-path`。

从主仓库根目录执行：

```sh
engine="$PWD/vendor/sts2-cli"
runtime="$PWD/.local/runtime/dotnet/dotnet"
export DOTNET_CLI_HOME="$PWD/.local/runtime/dotnet-home"
export NUGET_PACKAGES="$PWD/.local/cache/nuget"

dotnet build -c Release "$engine/src/Sts2Headless/Sts2Headless.csproj"
printf '%s\n' '{"cmd":"quit"}' | STS2_LIB="$engine/lib" \
  "$runtime" "$engine/src/Sts2Headless/bin/Release/net9.0/Sts2Headless.dll"
```

上面的手工诊断命令使用 UTF-8 JSON 行。启动输出 `ready`，退出命令返回 `quit_result`。Python 会话传入 `--protobuf --public-decisions`。stdin 命令使用 `google.protobuf.Struct`，stdout 回复使用 `PublicReply`。双向帧均以 varint32 为长度前缀，消息体上限为 64 MiB。 [传输契约](../specs/scene-action-schema-20261117/protobuf.md) · [场景与动作规格](../specs/scene-action-schema-20261117/schema.md)

## 实际运行的游戏程序集

新安装复制 Steam 原版游戏 DLL。已有安装优先读取保存的 `lib/sts2.dll.original`，也可从配置的 Steam 游戏目录获取原版。原版的回合等待保留父动作出队、回合末效果和死亡发生的次序。只剩已识别的旧队列补丁时，启动局会提示恢复原版。

诊断客户端可发送 `{"cmd":"autospire_runtime_identity"}` 查询当前 headless 和游戏程序集的实际路径、MVID 与 SHA-256。已读取 `autospire_static_catalog` 的采集器可直接复用目录里的同一身份。轨迹记录实际加载的游戏哈希，旧轨迹继续按其原始身份解释。[原版选择和迁移](../vendor/sts2-cli/src/Sts2Headless/Runtime/GameLibrary.cs) · [队列差异](../specs/scene-action-schema-20261117/native-audit/assembly-diff/queue-wait.md)

设置 `AUTOSPIRE_COMMAND_TIMING=1` 后，CLI 在 stderr 为每次命令记录分段墙钟。处理阶段包含协议线程进入 `Monitor.Wait` 的时间、战斗及地图基础展示的构造时间，以及旧账本的 `handler_unattributed_ms`。旧余量继续细分为其他场景的基础决策展示、`advance` 内部的观察和快照，以及 `handler_remaining_ms`。地图生成、原生推进与命令簿记留在最后一项。普通命令在处理阶段结束后单独计时结构化观察。等待包括重新取得锁，后台原生任务可能同时执行。`input_wait_ms` 计读取下一条命令的墙钟。 [分项及实测](../issues/schema-015.md#协议线程的等待与基础展示)

## 档案来源

默认进程以独立空档启动。按已有档案的解锁进度开局时，将 `AUTOSPIRE_PROGRESS_FILE` 指向当前游戏版本的进度 JSON 副本。引擎用原生存档读取器解析这份进度，每局从同一基线生成独立副本。运行身份中的 `progress_profile` 记录实际来源和指定文件原始字节的 SHA-256。

省略 `start_run.act_pool` 或 `autospire_grpo_start.act_pool` 时使用 `standard_unlocked`，按种子从全解锁幕池选择首幕。需要按照档案开局时，发送 `{"cmd":"start_run","act_pool":"native_profile","character":"Ironclad"}`。角色须已解锁。省略进阶时采用该角色可用的偏好，显式进阶按角色与档案上限约束。省略或留空种子时原生生成种子，显式种子经原生标准化。首个成功回复的顶层 `run_start` 返回实际种子、角色、进阶和模式，供采集端计算开局身份。下一局复用进程时仍从同一份初始档案派生。[开局依据](../specs/scene-action-schema-20261117/native-audit/run-generation/profile-start/README.md)

## 精确 RNG

`start_run`、`autospire_grpo_start` 和 `load_save` 默认使用 `exact`，也接受显式的 `"rng_mode":"exact"`。引擎在初始化开局、清理前局或读取存档前拒绝不支持的模式。成功回执的 `run_start` 包含 `rng_mode` 和 `rng_implementation`，当前实现身份为 `native_v1`。存档续开回执从原生存档恢复种子、角色和进阶，开局专用的 `act_pool` 只随新局回执发布。两种回执都在首次回复交付，后续观察不重复发布。 [RNG 架构决定](adr/0007-engine-rng-modes.md)

Python 采集可通过 `autospire collect --rng-mode exact` 显式选择，训练配置使用 `engine.rngMode`。轨迹、组计划和检查点实验身份都绑定生效模式与实现版本。正式留出评估使用精确模式。同一组的策略随机流仍由各槽的行为策略身份独立确定。原生 RNG 内部状态仅从测试或受控诊断读取。

## 命令配置

从仓库根目录运行 `autospire`。`configs/autospire.yaml` 中的 `model` 和 `training` 路径相对于该文件，分别指向 `models/` 和 `training/` 下的配置。用 `autospire --config PATH <子命令>` 可指定另一份入口文件。子命令的 `--model PATH` 和 `--training PATH` 独立覆盖各自的默认值，显式路径相对于工作目录。

`replay` 和 `inspect-frame` 直接读取各自产物，无需项目配置。

## 运行目录

从仓库根目录执行以下命令时，单独给出的运行名按命令归入 `.local/runs/`。

| 命令 | 运行名对应的目录 |
|---|---|
| `autospire train <运行名>` | `.local/runs/train/<运行名>` |
| `autospire profile <运行名>` | `.local/runs/profile/<运行名>` |
| `autospire record <检查点> <运行名>` | `.local/runs/replay/<运行名>` |
| `autospire replay <检查点> <运行名>` | `.local/runs/replay/<运行名>` |
| `autospire collect <运行名> <种子>…` | `.local/runs/collect/<运行名>` |

传入 `./name`、其他带 `/` 的相对路径或绝对路径时，命令使用指定位置。检查点始终按指定路径读取。uv 使用用户级默认缓存，可用 `uv cache dir` 查看位置。

## 在线策略与采集

`autospire collect` 按默认训练配置中的 `engine` 启动 C# headless，继承引擎路径、.NET 运行时、角色、进阶、幕池、语言、超时、RNG 模式和决策预算。`--training PATH` 可选择另一份训练配置，`--rng-mode` 可覆盖 RNG 模式。输出目录须为空。 [采集入口](../src/autospire/cli.py)

可用 `AUTOSPIRE_ACT_POOL`、`AUTOSPIRE_CHARACTER` 和 `AUTOSPIRE_ASCENSION` 覆盖开局设置。用 `AUTOSPIRE_ACT_POOL=native_profile` 切到档案模式时，可用 `AUTOSPIRE_PROGRESS_FILE` 指定档案副本。此时若未通过环境变量指定进阶，采用档案偏好。档案模式把引擎回执的生效值与档案来源一起绑定到 CPU 账本的 `start_id`。模型从当步观察读取实际可见的角色、进阶、当前幕和选项。

```sh
uv run --project . --locked autospire collect online-run-01 EXAMPLE-SEED --budget 300
```

`--lanes` 默认为 1，`--budget` 默认为训练配置中的 `engine.decisionBudget`。示例用一个通道运行一个种子，每局最多记录 300 个动作后继，含自动推进。默认诊断策略在各通道按给定顺序运行所有种子，均匀采样合法动作根和所选前缀的合法后继。用 `--checkpoint` 可加载冻结的训练策略，种子列表中的每项只分配给一个可用通道。 [采集实现](../src/autospire/rollouts/recipe_collection.py)

手工诊断的公开观察使用 `autospire-observation-v5`。用 `autospire inspect-frame <帧文件>` 从保存的 JSON 帧读取修订、观察和合法动作。决策的基础事实在顶层，`autospire` 保存结构化扩展、修订和合法动作 IR。Python 策略会话从公开事实派生的嵌入配方读取模型输入，并按原生动作路由提交完整动作。 [Python 配方契约](../specs/typed-decision-embedding-20261129.md)

引擎声明 `ready.run_reuse_version=2`。上一局停在已知原生命令边界时，下一局可以用 `start_run` 的 `reuse_process:true` 请求清场续开。C# 负责验证旧局所有权并清理原生任务、动作和选择器。安静的地图、普通商店、战斗决策以及已确认完成的 Trial 弃局可以在没有胜负时清场。新局沿用该进程的静态目录，从修订 0 和空动作历史开始。`ready.run_progress_scope="per_run_v1"` 表示每次开局都从初始档案创建独立副本，前局的发现和胜场属于前局。

若暖启回执为 `reuse_unavailable` 且明确证明 `start_attempted:false`，采集器退役该进程并允许同一槽冷开一次。未确认动作、失联或启动结果不明会退役进程并保留原槽结果。失败暖尝试和最终冷开分别计时。样本资格取决于原局的连续回执、完整合法动作和可信原生终局。 [结算与复用规格](../specs/grpo-engine-lifecycle-20261122.md)

### 从完整局读出胜败和按幕进度

C# 将精确公开观察、同次发布的配方和动作见证写入 `lane-N-run-M.public.pb`，Python 保存对应的 `lane-N-run-M.public.actions.json` 行为证据。采集目录还包含 `catalog.json`、`recipe-vocabulary.pb` 和 `summary.json`。 [采集实现](../src/autospire/rollouts/recipe_collection.py)

留存可信 `summary.json` 的 SHA-256 和各局 `run_id`。回放核对清单、原生归档和行为证据，并从已确认的动作和后继重建轨迹。完整局提供原生终局结果，分幕进度缺证时保留未知。 [回放实现](../src/autospire/rollouts/recipe_replay.py)

<a name="整局-grpo-训练"></a>

### 整局 RLOO 训练

Python 的在线采样和训练共用 C# 生成的嵌入配方。模型在启动时绑定原生定义目录和配方词表，并按 `trainingSeed` 初始化第 0 轮检查点。内存中保留正在更新的一轮轨迹，启用流水线时额外保留至多一轮待更新轨迹。训练落盘计划、组摘要、更新指标与检查点。 [当前配方契约](../specs/typed-decision-embedding-20261129.md)

`autospire model-info` 只读显示模型面板，包括精度、模型结构及各模块的参数量和占比。默认读取入口配置中的模型。使用 `--model PATH` 覆盖模型，或通过全局 `--config PATH` 选择入口配置。默认统计配置可确定的参数。添加 `--vocabulary-from <检查点目录>` 可从权重文件头读取词表大小，计算完整参数量。

`preview` 从 YAML 或 JSON 导出 Netron 可读的模块结构图，默认保存到 `.local/previews/<模型名>-training.netron`。用 `--model PATH` 预览其他模型，用 `--view sampling` 查看在线采样路径，用 `--output` 指定 `.netron` 文件位置。模型属性显示参数总量，各模块显示独立参数量及其在当前视图中的占比。循环执行的层和跨分支复用的权重只计一次。加上 `--extra preview` 和 `--open` 会在浏览器打开本机 Netron，按 Ctrl+C 停止查看器。 [Netron](https://github.com/lutzroeder/netron)

只提供模型配置时，占比基于配置可确定的参数，预览标出仍待绑定的词表项。加 `--vocabulary-from <检查点目录>` 可从权重文件头读取实体词表和招式词表大小，按指定模型配置计算完整参数量。用于对照的检查点应绑定将用于训练的原生目录。导出可独立于引擎和 MLX 完成。

```sh
uv run --project . --locked --extra preview autospire preview --open
```

`train` 接收实验名或目录，可加 `--model` 和 `--training` 选择配置。下例显式选择逐槽 MinGRU 和 Critic，每轮采集 16 个不同开局、每组 8 局。 [示例训练配置](../configs/training/rloo-critic.yaml)

```sh
uv run --project . --locked autospire train py-rloo-critic-slot-mingru \
  --model configs/models/scene-20m-mingru-critic.yaml \
  --training configs/training/rloo-critic.yaml
```

每轮冻结采样权重，同组各槽使用相同开局和独立策略随机流。未取得资格的槽使用原计划重试一次。封组后，每个合格槽用自己的 `remaining-progress-v1` 得分减去同组其他合格槽的平均得分。策略组至少需要两个合格槽。留一优势保留奖励原有尺度，同分组的留一优势为零。 [槽级资格](../specs/online-training-performance-20261126.md#b4-槽级资格一次重试与封组)

策略损失使用当前策略计算每个完整动作的 logP，按局求和，乘以负优势，再依次按组内合格槽和策略组取平均。只有强制动作的合格槽也计入基线与平均，其策略损失为零。滞后批次按完整动作乘以停止梯度的 `min(2, exp(learner_logP - behavior_logP))`。轨迹继续保留行为 logP。确立了终局且有监督目标的轨迹继续供后继预测。每轮按设备批累积梯度，整轮最多成功更新一次，更新后的权重作为内存快照供在线采样使用。

C# 发布嵌入索引、系数、行偏移、行关系、合法动作路由和已确认回执。词表归会话。未变化的永久牌组和地图行由轨迹持有只读段。CPU 在接收回执的协程完成配方绑定和数值准备，已准备决策与轨迹直接交给后续消费者。Actor 和 learner 各自持有模型、常驻线程与 MLX stream，共享本机设备。正的 `maxPolicyLag` 允许在更新本轮时，用上一个策略快照采集下一轮。留出评估使用对应轮次提交的内存快照。 [训练调度](../src/autospire/training/online.py)

Python 配方场景主干在注意力和 SwiGLU 前馈各自的残差分支前应用 RMSNorm，末层残差后再应用一次 RMSNorm。BF16 模式下，全场景矩阵乘法使用 BF16，按需读出的末层使用 FP32。残差流、归一化统计、场景最终输出和注意力的跨 tile QKV 梯度归并也使用 FP32。手写 Metal 内核融合嵌入查表、加权和分段聚合。 [模型实现](../src/autospire/mlx_model/recipe_policy.py)

每次设备调用把多个场景的有效 token 连续打包，由 `int32` 偏移标记各场景边界并隔离注意力。容量分桶只在整包末尾预留填充，场景段之间直接相接。QKV 投影、RMSNorm 和 SwiGLU 都在打包缓冲区执行。全场景路径使用分块 SIMD Metal 注意力，支持 8 到 64 的 8 的倍数头宽。按需读出只投影请求行的 Q，同一场景的全部 token 仍提供 K/V。 [注意力实现](../src/kernels/mlx_scene_attention.py) · [现行架构决定](adr/0011-visible-scene-interactive-policy.md)

场景按当前决策类型划分可见域，不再使用压缩 Transformer：战斗场景隐藏 `map_nodes` 与永久 `deck`，完整保留活牌堆（`hand`/`draw`/`discard`/`exhaust`）、敌人、能力、药水、遗物、充能球与宠物；地图旅行场景保留全部可达 `map_nodes`；其余非战斗场景保留永久 `deck` 以及由 `noncombatMapDepth`（默认 `2`，`0` 表示隐藏）控制的前方可达地图节点。所有场景统一以度归一化（`1 / sqrt(deg)`）和有界位置调制将 `intent`、`parameter`、`upgrade_preview` 等 10 类纯叶子属性折叠进宿主实体；`power`/`orb`/`relic`/`potion`/`pet` 保持独立 token 并以局部正弦 `owner_tag` + 双向度归一化关系绑定归属；可见 `map_child` 子图执行多跳双向图传播，编码器出口应用 `output_norm`（`RMSNorm`）。

场景首部使用单个 `scene_summary` 槽与经 `RMSNorm + Linear` 投影的 MinGRU 历史槽。动作根与选择前缀均直接读取主干最终归一化输出 `H` 上的实体表征与 `h_summary`（战斗逐目标预览行读取 `preview_keys`），经 2 层 SwiGLU 交互头在合法域内评分；选择前缀另以专用线性层编码 `(min, max, picked)` 边界。

后继段使用独立薄块（默认 `sceneLayers: "[A-L] | M"`）及独立 `successor_norm` / `successor_out`，从主干输出 `base` 续算动作条件化后继，仅监督前后态均可见的实体与已证移除。目标由真实后态的场景编码器 EMA 生成并做无参逐行单位 RMS 归一化。在主干出口 `H` 处通过单次反传内的非对称 PCGrad + 相对梯度范数截断（`differenceGradCap`，默认 `0.2`）平衡辅助梯度；`differenceGradCap: 0` 跳过后继前向与 EMA 推进。Critic 复用经 `stop_gradient` 截断的可见关系编码视图、MinGRU 历史和同修订特权列（隐藏的问号房地图节点按需查表补齐锚点）。 [架构决定](adr/0011-visible-scene-interactive-policy.md)

`autospire_recipe_prefix` 接收场景修订、原动作路由、已选前缀及可选的待添加目标，返回新前缀、选中行和合法后继。训练和回放使用当时发布的合法后继。添加只更新选择前缀，确认或取消通过 `action` 执行一次完整动作；该动作的 logP 是根和各选择步的 logP 之和。原生结算后推进一次 MinGRU 历史。 [前缀接口](../src/autospire/engine/session.py)

| 配置 | 作用 |
| --- | --- |
| `sceneLayers` | 场景层执行顺序，如 `"[A-L] \| M"`。左侧为主干，右侧为薄后继块。同一字母共用权重，空格仅用于阅读。`[A-L]` 按字母顺序展开，在 YAML 中用引号包住整个值。 |
| `noncombatMapDepth` | 非战斗场景（商店、篝火、奖励、事件等）保留的前方可达地图跳数，默认 `2`，`0` 表示隐藏。 |
| `groupsPerRound`、`groupSize`、`rolloutConcurrency` | 每轮开局数、每个开局的计划槽数、同时运行的引擎数。 |
| `maxPolicyLag` | 已提交优化器更新数的滞后上限，默认 0，采集与更新串行。设为 1 启用下一轮预取。当前只有一轮预取，实际最大滞后为 1。可在续训时修改。 |
| `differenceWeight`、`differenceGradCap` | 后继预测损失权重（默认 `1.0`）与主干出口 `H` 处非对称 PCGrad 的相对梯度范数截断上限（默认 `0.2`）。任一设为 `0` 均跳过后继前向与 EMA 推进。 |
| `sceneEncoderEmaDecay` | 后继目标编码器的 EMA 衰减率，默认 0.98。每次成功更新后推进，检查点保存其权重。 |
| `rolloutBatchSize`、`rolloutBatchWorkLimit`、`rolloutBatchWaitMilliseconds` | 就绪决策的目标批宽、工作量上限和凑批等待。工作量包含根决策的场景关系编码，选择前缀复用根状态。 |
| `trainingMemoryBudgetMiB` | RLOO 更新的 MLX 活跃内存峰值估算上限，默认 12288 MiB。约 16 GiB 的总内存目标另外预留 4 GiB 给缓存、主机数据和引擎。 |
| `mlxCacheLimitMiB` | MLX 空闲缓冲的缓存上限。 |
| `adaptiveRollout` | 可选的引擎并发搜索。使用固定配置时设为 `null`。 |
| `profileDeviceMemory` | 同步记录设备包的耗时和峰值。正式吞吐测量关闭该选项。 |
| `evaluation.seeds` | 可填写种子列表，或用 `{prefix: EVAL, count: 64}` 从 `EVAL01` 依次生成到 `EVAL64`。编号从 1 开始，至少两位。 |

训练解算器保持轨迹和决策顺序，先切历史批，再在每批历史内切场景批。相邻轨迹以短策略场景为主时，历史规划更倾向合批。两次动态规划都以同一个预算筛选候选批，按估算工作量选切点。峰值估算从更新入口的 MLX 活跃字节出发，分别计入逐槽历史反传、历史读出与场景反传的重叠、以及优化器更新。单局历史、单个决策或优化器更新超预算时，训练会在发出反传前报错。在线采样、分配器缓存和 C# 引擎各有独立的执行开销。要按 8 GiB 预算划分更新批，可设 `trainingMemoryBudgetMiB: 8192`。

`train --debug-validation` 会在同版轮次按训练批次重算完整动作的 logP，并与在线采样记录比较。BF16 样例的误差阈值为 `0.005`。滞后轮次校验记录的行为 logP，并用它计算策略损失的权重。正常训练在更新前验证归约目标、累积梯度和候选优化器状态的有限性。

`metrics.json` 记录采集和资格墙钟、更新墙钟、实际批宽、训练内存估算峰值 `estimatedPeakActiveBytes`、CPU 准备及设备服务时间，以及非对称 PCGrad 遥测（`differenceGradCos`、`differenceGradConflictFraction`、`differenceGradRawRatio`、`differenceGradEffectiveRatio`）。`rloo_round_committed` 给出有效策略决策数、提交间隔、重叠时长、实际滞后和 MLX 活跃峰值。实验与检查点身份绑定现行架构 `recipe-swiglu-rmsnorm-mingru-visible-scene-v8` 及模型配置。此次架构使用新实验目录。归档行为分数随采样时的策略身份一起保存。

每组记录计划与有效局数、胜局数、第一幕 Boss 击败数、平均进度和组内分数标准差。每轮另记录同分组数、留一优势的平均绝对值和非零比例，以及实际进入策略损失的决策比例。本节示例的训练和评估都用 `standard_unlocked` 按种子选择第一幕，每 32 轮在同一组 64 个留出开局上评估。

#### 多角色与自适应进阶

训练配置的 `rolloutCharacters` 默认按列表顺序轮转分配 RLOO 组。每组共享角色、进阶和开局种子，组内各局使用独立的策略随机流。模型和引擎进程池由各组共享。下例使用 8×8 时，每轮有 4 组 Ironclad 和 4 组 Silent。省略 `rolloutCharacters` 时，训练使用 `engine.character`。

把下列字段合入训练 YAML，并将 `engine.actPool` 设为 `standard_unlocked`、`engine.ascension` 设为起始进阶，例如 0。只需要固定进阶混训时，添加 `rolloutCharacters` 即可。

```yaml
rolloutCharacters: [Ironclad, Silent]
curriculum:
  maxAscension: 10
  promotionWinRate: 0.5
  consecutivePasses: 2
  frontierMinFraction: 0.5
  retentionFraction: 0.25
evaluation:
  everyRounds: 32
  seeds: {prefix: EVAL, count: 64}
```

每个角色单独在当前最高进阶做留出评估。该角色在两次连续评估中都确认了全部 64 局的原生终局、且每次至少胜出 32 局时，下一轮开放高一级。旧难度的采样权重来自训练局，评估局数由 `evaluation` 配置决定。

有多个已开放进阶后，示例把 50% 的组保留给当前最高进阶，把 25% 在练过的较低进阶间轮转，其余 25% 在全部已开放进阶之间加权分配。每个角色和进阶使用最近 8 个合格训练组的胜负估计胜率，接近 50% 的档位权重较高。新档位用均衡先验起步，采到训练结果后再更新。分配按角色跨组累计，检查点保存胜负窗口。恢复时使用同轮次、同在线策略和目标进阶的评估结果重建该轮的晋级。开启该课程时使用新的实验目录。

五角色训练预设使用 8×8，每轮采集 64 局，并启用 `curriculum.roleSampling`。每个角色从 A0 起步，按自己的留出胜率逐级解锁。预设每 32 轮评估各角色的当前最高进阶，每角色 32 局，共 160 局。 [五角色训练 YAML](../configs/training/rloo-all-characters.yaml)

角色抽样用各角色当前最高进阶的训练成绩。分别取最近 8 个和前 8 个合格开局组的平均层数，两段均值差的绝对值减去按组估计的标准误，再把负值截为零，得到角色权重。样本不足的角色权重为零，权重全为零时均分这一部分。默认 75% 的概率按权重分配，25% 偏向久未采样的角色。每轮的角色组数可以变化，各角色的最高进阶和旧进阶配额分别在自己的开局组中累计。角色抽样历史随检查点恢复，留出评估的频率和局数由 `evaluation` 指定。启用此策略时使用新的训练目录。

```sh
uv run --project . --locked autospire train rloo-all-characters-adaptive \
  --training configs/training/rloo-all-characters.yaml
```

`collect` 和 `record` 的单次采集开局由选中的训练配置里的 `engine.character` 和 `engine.ascension` 指定。

#### 特权 Critic

模型配置中加入 `critic` 即可启用特权价值头。每轮的计划局数由训练配置中的 `groupsPerRound × groupSize` 决定。 [模型 YAML](../configs/models/scene-20m-mingru-critic.yaml) · [训练 YAML](../configs/training/rloo-critic.yaml)

独立的价值 Transformer 复用经 `stop_gradient` 截断的可见关系编码场景视图、MinGRU 历史和特权摘要。真实抽牌序列、普通和精英遭遇前缀、敌招和合法问号房预览各最多使用一个 token（战斗中隐藏的问号房地图节点按需查表生成锚点）。价值与策略共用公开实体嵌入及历史编码。特权卡牌和遭遇的定义嵌入在等宽时直接进入价值编码，异宽时做线性投影。读出层为 `[0, 1]` 区间上的 HL-Gauss 分类分布头（默认 `bins=51`，$\sigma=0.75\Delta$），以交叉熵拟合双时间尺度 $\text{TD}(\lambda)$ 剩余进度目标；解释方差仍以期望值对照真实剩余进度 MC 目标汇报。

更新前用冻结权重做一次无梯度前向计算期望价值，据此同时构造 $\text{TD}(\lambda)$ 价值目标与两时间尺度逐决策优势：战斗区间内以 `combatLambda` 逐决策递推并在战斗出口引导至下一状态价值；非战斗区间内以 `betweenCombatLambda` 逐决策递推，跨越中间战斗按 1 步宏观跃迁衔接下一非战斗入口；最终优势以无偏凸混合 `(1 - w) * A_RLOO + w * A_GAE` 组合，可选配按阶段保底 RMS 归一化（`advantageNormFloor`）、分域策略规约（`policyReduction`）、分域熵正则、模型前向 `logitSoftcap` 以及双向 PPO 比率裁剪（`ppoClipEpsilon`）与多 Epoch 复用（`updateEpochs`）。 [RL 算法 v2 规格](../specs/rl-algorithm-v2-20261208.md)

| 配置位置 | 字段 | 默认值与含义 |
| --- | --- | --- |
| 模型 | `embeddingWidth`、`embeddingPrecision`、`embeddingNormalization` | 词表的宽度与加权聚合精度默认跟随场景，归一化默认 `rmsnorm`，也可设 `none`。聚合后按需投影到场景宽度。 |
| 模型 | `noncombatMapDepth` | 非战斗场景保留的前方可达地图跳数，默认 `2`，`0` 表示隐藏。 |
| 模型 | `logitSoftcap` | 默认关闭。设为正数 $C$ 后在动作与多选前缀打分 `log_softmax` 前施加 $C\tanh(z/C)$，采样与训练对称生效。 |
| 模型 | `feedForwardWidth` | 场景 SwiGLU 前馈宽度，默认按场景宽度自动计算。 |
| 模型 | `historySlots`、`historyLayers` | 每个历史槽独立递推，所有槽共用同一套 MinGRU 权重，出口统一经 `RMSNorm + Linear` 投影到场景宽度。 |
| 模型 | `historyWidth`、`historyHeads` | MinGRU 宽度和池化头数默认跟随场景。 |
| 模型 `critic` | `layers` | 默认 1 层，设为 0 使用池化。每层继承主干的宽度、头数、SwiGLU 宽度和计算精度。 |
| 模型 `critic` | `bins` | 默认 `51`（$\ge 2$）。`[0, 1]` 剩余进度 HL-Gauss 分布的桶数。 |
| 模型 `critic` | `readoutHiddenWidth`、`readoutLayers` | 价值读出默认使用主干 SwiGLU 宽度和一层隐藏层。将 `readoutLayers` 设为 0 使用线性读出。 |
| 训练 | `learningRateSchedule`、`warmupUpdates`、`decayUpdates`、`minLearningRateRatio` | 默认恒定且无预热。线性或余弦调度需要指定衰减长度。按实际优化器更新计数，续训从检查点步数恢复。 |
| 训练 | `maxGradNorm` | 默认关闭。设为正值后，对整轮累积的梯度做一次全局裁剪。 |
| 训练 | `optimizer`、`learningRate`、`weightDecay` | `optimizer: muon` 使用 Moonlight Muon 和 AdamW，二者共用基础学习率、解耦权重衰减（默认 0.01）及调度。 |
| 训练 | `adamBetas`、`adamEpsilon`、`adamBiasCorrection` | 用于 Adam 和 Muon 模式下的 AdamW。Muon 可单独配置动量、Nesterov 和 Newton–Schulz 步数。 |
| 训练 | `ppoClipEpsilon`、`updateEpochs` | 双向 PPO 比率裁剪 $\epsilon$ 与同轮更新 Epoch 数（默认 `1`；`updateEpochs > 1` 须启用 `ppoClipEpsilon`）。 |
| 训练 | `policyReduction`、`advantageNormFloor` | 策略损失规约（`episodeSum \| perDecision \| balancedByPhase`）及可选按阶段保底 RMS 优势缩放下限。 |
| 训练 | `combatEntropyWeight`、`betweenCombatEntropyWeight` | 战斗与非战斗策略精确熵奖励权重，默认 `0.0`。 |
| 训练 | `criticValueWeight` | 0.5。HL-Gauss 价值交叉熵的损失权重，启用时须为正。 |
| 训练 | `criticValueReduction` | 默认 `perDecision`，按决策平均误差。`balancedByPhase` 先计算战斗内和局外各自的平均误差，再对有样本的阶段取平均。 |
| 训练 | `criticCreditWeight`、`combatCreditWeight`、`betweenCombatCreditWeight` | 共享默认值为 0.5，两个阶段可各自覆盖，范围 `[0, 1]`，按 `(1 - w) * A_RLOO + w * A_GAE` 无偏凸混合。 |
| 训练 | `combatLambda`、`betweenCombatLambda` | 0.95、0.9。分别控制战斗内逐决策与非战斗逐决策（跨战斗宏观 1 步）的 GAE 与 $\text{TD}(\lambda)$ 目标。 |
| 训练 | `criticWarmupRounds` | 默认 0。前 N 轮训练 Critic 分布拟合，策略沿用原始留一优势。 |

Moonlight Muon 更新隐藏线性矩阵，包括策略与 Critic 的注意力和前馈层。嵌入表、学习查询、归一化权重、偏置、标量投影和 Critic 分类读出头由 AdamW 更新。各参数在整轮梯度累积后由对应优化器更新一次。

检查点保存招式词表 ID 和大小，续训时与原生引擎核对。轮次指标记录整体及战斗内外的价值损失、解释方差与样本数。解释方差用更新前的预测计算，目标恒定时留空。离线测试通过专用录制保留 Critic 输入。 [录制与回放](#录制与回放)

交互终端在 stderr 显示中文训练面板。面板更新训练、采集和评估进度，显示最近一轮的平均层数、最高层数、通关率和首幕 Boss 胜场，按角色与进阶给出采样明细，并保留最近一次分角色评估。损失和吞吐列在训练指标中。终端空间不足时优先显示进度和结果摘要。

层数取已确认进入的各幕地图节点之和。训练取合格局，评估取已确认终局且进度已知的局。历次训练和评估事件写入各实验目录下的 `events.jsonl`，管道中的 stdout 输出 JSONL。从仓库根目录运行内置的零依赖本地 Web 面板（按文件偏移量增量直读 `.local/runs/train/*/events.jsonl`，不引入额外数据库或第三方追踪依赖）：

```sh
uv run --project . --locked autospire dashboard --host 127.0.0.1 --port 7860
```

可用 `--dir`（或环境变量 `AUTOSPIRE_RUNS_DIR`）指定其他实验根目录或单个实验目录。面板支持多实验叠加对比、EMA 平滑滑块、拖拽同步缩放、最新 5 角色留出评估对照表，并分为 `总览`、`核心进展`、`留出评估`、`分角色训练`、`优化与损失`、`Critic`、`信号质量`、`系统监控` 标签页。完整原始细项仍全部保存在 `events.jsonl` 和 `metrics.json` 中。

短测在线训练吞吐使用 `autospire profile`。该命令支持 Critic，默认先跑预热轮，再汇总测量轮。 [在线 RLOO 吞吐](profiling.md#在线-rloo-吞吐)

训练在初始化、距上次保存满 10 分钟后的第一个完整轮次以及正常结束时保存。新检查点原子落盘后清理旧轮次，每个实验只保留最新一份。在线轮次和评估记录使用策略快照 ID，检查点另外保留基于文件内容的权重和优化器身份。

按 `Ctrl+C` 或发送 `SIGINT` 会停止采集、等已经开始的更新收尾，并在退出前保存最近完整轮次。该轮已经保存时直接沿用，命令以状态码 `130` 退出。用相同配置和实验目录可从最近的完整检查点继续。进程被强制终止时，检查点之后的轮次会按原计划种子重采，历史指标仍可在日志中查看。

RLOO 使用独立的训练实验身份和新的优化器状态。切换优化器、组数、组大小、评估开局、场景或历史架构时，使用新实验目录。

#### 录制与回放

`record` 接收检查点和新的录制目录，按 `groupSize` 采集同一开局的一组轨迹，至少两局须有可信终局和得分。仅当默认训练配置的实验身份与检查点的 `experiment_id` 匹配时才可省略 `--training`。显式指定训练配置时仍会核对优化器。开局默认沿用检查点下一轮的第一个种子，可用 `--seed` 指定。录制目录保存训练配置、选中局、公开归档摘要，以及 Critic 启用时的私有数值列。公开归档位于 `public/`，权限受限的 `critic-inputs.json` 留在录制根目录。

```sh
checkpoint=.local/runs/train/py-rloo-critic-slot-mingru/checkpoints/round-1
recording=critic-round-1
uv run --project . --locked autospire record "$checkpoint" "$recording" \
  --training configs/training/rloo-critic.yaml
uv run --project . --locked autospire replay "$checkpoint" "$recording"
```

`replay` 使用录制时的原检查点和训练配置，核对归档与词表，从确认回执重新计算战斗内外的信用边界。每个优化器先用相同设置预热一次。正式更新恢复起始状态，输出读入、准备和更新耗时、MLX 峰值与训练指标。加 `--device-memory` 可统计同步设备阶段，加 `--debug-validation` 可审计行为 logP。`--optimizer-comparison <含 Muon 的训练配置>` 从相同权重和各自的新优化器状态对照 Adam 与 Moonlight Muon。 [性能剖析](profiling.md)

离线校验批次切点可运行 `uv run --project . --locked --group planning-oracle python -m pytest -q tests/autospire/test_batch_planning_z3.py`。Z3 比对在 CPU 上独立求解同一批候选区间。

## 自动推进

`ready.automatic_advance_version` 为 `2`。持有决策的调用方可发送 `{"cmd":"advance","revision":"<当前 revision>","max_steps":4}`。请求中的 `version` 不参与分派。一次零步响应的形状如下。

```json
{"type":"advance_result","version":2,"start_revision":"<当前 revision>","steps":[],"stop":"external"}
```

每个已执行步骤包含 `command`、`completed` 和唯一的 `after` 决策，有途中披露时另含 `disclosures`。单步和批次使用同一套原生后继发布和训练端校验。读取批次时沿用手中的起点作为第一步的前态，把每个后继交给下一步。零步保持原决策。只自动推进唯一目的地、空奖励页离开或唯一标为继续的事件选项。查询 `get_state` 能读回最终决策。 [原生推进](../vendor/sts2-cli/src/Sts2Headless/AutoSpireAutomaticAdvance.cs) · [Python 回执解析](../src/autospire/publication.py#L461)

诊断 JSON 批次若在已有确认步骤之后发生故障，响应以 `stop: "interrupted"` 交付已确认的前缀及 `failure`。诊断调用也可在 `action` 上附带 `advance` 预算。融合响应 `action_advance_result` 用 `action_after` 记录显式动作的后继，并用 `advance` 记录随后的 v2 批次。 [原生续行实现](../vendor/sts2-cli/src/Sts2Headless/AutoSpireAutomaticAdvance.cs) · [断点验收](../vendor/sts2-cli/tests/Operations.Checks/NativeAutomaticAdvanceFaultChecks.cs)

Python 在线采集用 `recipe_route` 提交当前修订的动作，并在剩余决策预算内请求自动续行。Protobuf 回执的 `successors` 按原生顺序记录显式动作和已确认的续行后继。它们共用命令序号，行为概率归第一个后继，后续步骤按自动推进序号记录。续行故障时，采集器保留已确认的前缀并停止复用该会话。 [会话入口](../src/autospire/engine/session.py#L616) · [采集和归档](../src/autospire/rollouts/recipe_collection.py)

Slippery Bridge 的 Overcome 由玩家提交，完成页跟随那次动作返回，随后查询地图时不会重发。已核实的战斗单牌预览也按实际执行归属。玩家持有 Sozu 时仍可以尝试购买商店药水，原生的禁止购买反馈随该次购买返回，并保留可以继续购物的后继。选择器尚未提交时，只有原生队列能当场结算的用药或弃药才会作为当前合法动作发布。 [事件回执](../vendor/sts2-cli/tests/Operations.Checks/NativeEventChecks.cs) · [战斗披露](../vendor/sts2-cli/tests/Operations.Checks/NativeCardPileDisclosureChecks.cs) · [药水操作](../vendor/sts2-cli/tests/Operations.Checks/NativeRewardChecks.cs)

单人受支持的三幕里，普通动作在响应顶层发布 `execution_progress`，自动推进在实际执行的那一步发布。整数 `0` 表示已核实没有进度。其余已知值按 `floors_by_act`、`bosses_by_act` 分别给出三个计数，缺席时保留未知。普通地图旅行按正式进入的格计数，Boss 按在自然进入的对应房间实际获胜计数。开局与重复查询只返回当前决策。 [原生进度](../vendor/sts2-cli/src/Sts2Headless/AutoSpireProgress.cs) · [Python 端到端对照](../tests/autospire/test_public_noncombat_native.py)

战斗中 `autospire.card_ref_scope = "combat_decision_v1"` 表明手牌、牌堆与战斗候选的实例键仅在当前决策有效。可用这些键提交本步动作，读缓存仍得到同一批键。新决策重新分配键，永久牌组保留其独立引用。配方使用本修订的实体行定位动作参数，跨修订的关联来自引擎发布的实体连续性证据。 [原生洗牌和引用](../specs/scene-action-schema-20261117/native-audit/ordered-continuity.md) · [配方契约](../specs/typed-decision-embedding-20261129.md)

## 水晶球格子可见性

在 macOS Metal 上可用固定 Steam build 的本机原版可执行文件与 PCK，一次生成并验证离线缓存。缓存来自物件场景、原生材质及遮罩着色器，保存在本机。

```sh
python3 vendor/sts2-cli/scripts/prepare_crystal_appearance.py \
  "$game_executable" "$game_pck" "$PWD/.local/cache/crystal-appearance.zip"
export AUTOSPIRE_CRYSTAL_APPEARANCE="$PWD/.local/cache/crystal-appearance.zip"
```

首次使用时，引擎核对提取器、PCK 及缓存条目摘要，从离线素材读取透明度，并通过原版遮罩与前景边框判断已揭格内是否有可见物件。该来源标记为 `native_mask_border_clipped`，能确认已知空格。缺少匹配缓存时，`fully_revealed_items` 只发布完整揭示的物件，其余已揭格为未知。两种 wire 均发布逐格状态与合法落点。 [原生遮罩证据](../issues/bridge-006.md)

## 原生检查

先构建引擎，再从子仓库运行分项检查。示例分别验证公开观察和自动结束回合时的稳定决策边界。

```sh
cd "$engine"
dotnet build -c Release tests/Observation.Checks/Observation.Checks.csproj
"$runtime" tests/Observation.Checks/bin/Release/net9.0/Observation.Checks.dll "$engine" public

dotnet build -c Release tests/Operations.Checks/Operations.Checks.csproj
"$runtime" tests/Operations.Checks/bin/Release/net9.0/Operations.Checks.dll "$engine" automatic_turn_selection
```

公开观察检查覆盖重复投影时的 live preview、RNG、HP 和能量。操作检查另有 `automatic_turn_death` 及 [选择顺序场景](../vendor/sts2-cli/docs/selection-order.md)。代表性场景的既有测量和 v4 当前缺口见 [重建证据](../reports/rebuild-evidence.md#公开接口覆盖与缺口)。

切换 `Operations.Checks` 的末尾参数可执行 `card_cost_stardust`、`card_cost_dirge`、`card_pile_disclosures`、`event_completion_sources`、`event_completion_sources_zh`、`potion_hover_locale_reuse` 和 `crystal_visibility`。水晶球检查默认使用无缓存可见性。提供本节前述的 `AUTOSPIRE_CRYSTAL_APPEARANCE` 可检查遮罩可见性。跨进程消费端对照从主仓根运行 `AUTOSPIRE_NATIVE_TESTS=1 uv run --project . --locked python -m pytest -q tests/autospire/test_public_noncombat_native.py`。 [审计重算入口](../specs/scene-action-schema-20261117/native-audit/README.md)

## 子模块迁移

[`.gitmodules`](../.gitmodules) 指向私有仓库 `syntaxHighlight/sts2-cli`。有访问权限且主仓库记录的 gitlink 已可从远端获取时，使用 `git submodule update --init vendor/sts2-cli`。本地提交可通过下面的 bundle 迁移。迁移前用 `git ls-tree HEAD vendor/sts2-cli` 核对 gitlink，再用 `git -C vendor/sts2-cli status --short --branch` 检查子模块工作树。

离线迁移先保存需要带走的修改，并核对主仓库 gitlink 与目标源码快照。Git bundle 包含选定分支的提交历史。未提交的改动需另行保存，游戏 DLL 通过本地游戏安装单独准备。用当前分支创建 bundle：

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
