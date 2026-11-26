# 本地引擎

AutoSpire 的 C# 引擎位于 [`vendor/sts2-cli`](../vendor/sts2-cli)。当前验证环境为 Steam public-beta build `24724944`（`v0.111.0+41cef1ea`）和 .NET 运行时 `9.0.20`。`vendor/sts2-cli/lib/` 使用隔离的游戏 DLL 副本。游戏二进制和构建产物留在本机。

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

上面的手工诊断命令使用 UTF-8 JSON 行。启动输出 `ready`，退出命令返回 `quit_result`。Swift 启动引擎时传入 `--protobuf`，在 stdin 和 stdout 上双向传递带 varint32 长度的二进制 `google.protobuf.Struct`，单帧上限为 64 MiB。[传输契约](../specs/scene-action-schema-20261117/protobuf.md) · [场景与动作规格](../specs/scene-action-schema-20261117/schema.md)

## 实际运行的游戏程序集

新安装复制 Steam 原版游戏 DLL。已有安装优先读取保存的 `lib/sts2.dll.original`，也可从配置的 Steam 游戏目录获取原版。原版的回合等待保留父动作出队、回合末效果和死亡发生的次序。只剩已识别的旧队列补丁时，启动局会提示恢复原版。

诊断客户端可发送 `{"cmd":"autospire_runtime_identity"}` 查询当前 headless 和游戏程序集的实际路径、MVID 与 SHA-256。已读取 `autospire_static_catalog` 的采集器可直接复用目录里的同一身份。轨迹记录实际加载的游戏哈希，旧轨迹继续按其原始身份解释。[原版选择和迁移](../vendor/sts2-cli/src/Sts2Headless/Runtime/GameLibrary.cs) · [队列差异](../specs/scene-action-schema-20261117/native-audit/assembly-diff/queue-wait.md)

设置 `AUTOSPIRE_COMMAND_TIMING=1` 后，CLI 在 stderr 为每次命令记录分段墙钟。处理阶段包含协议线程进入 `Monitor.Wait` 的时间、战斗及地图基础展示的构造时间，以及旧账本的 `handler_unattributed_ms`。旧余量继续细分为其他场景的基础决策展示、`advance` 内部的观察和快照，以及 `handler_remaining_ms`。地图生成、原生推进与命令簿记留在最后一项。普通命令在处理阶段结束后单独计时结构化观察。等待包括重新取得锁，后台原生任务可能同时执行。`input_wait_ms` 计读取下一条命令的墙钟。 [分项及实测](../issues/schema-015.md#协议线程的等待与基础展示)

## 档案来源

默认进程以独立空档启动。按已有档案的解锁进度开局时，将 `AUTOSPIRE_PROGRESS_FILE` 指向原版进度 JSON 副本。引擎在隔离档案内读取这份进度。运行身份中的 `progress_profile` 记录实际来源和指定副本的 SHA-256。

需要按照档案开局时，发送 `{"cmd":"start_run","act_pool":"native_profile","character":"Ironclad"}`。角色须已解锁。省略进阶时采用该角色可用的偏好，显式进阶按角色与档案上限约束。省略或留空种子时原生生成种子，显式种子经原生标准化。首个成功回复的顶层 `run_start` 返回实际种子、角色、进阶和模式，供采集端计算开局身份。下一局复用进程时仍从同一份初始档案派生。默认模式与 `standard_unlocked` 保留各自的旧开局规则。[开局依据](../specs/scene-action-schema-20261117/native-audit/run-generation/profile-start/README.md)

## 精确 RNG

`start_run`、`autospire_grpo_start` 和 `load_save` 默认使用 `exact`，也接受显式的 `"rng_mode":"exact"`。引擎在初始化开局、清理前局或读取存档前拒绝不支持的模式。成功回执的 `run_start` 包含 `rng_mode` 和 `rng_implementation`，当前实现身份为 `native_v1`。存档续开回执从原生存档恢复种子、角色和进阶，开局专用的 `act_pool` 只随新局回执发布。两种回执都在首次回复交付，后续观察不重复发布。 [RNG 架构决定](adr/0007-engine-rng-modes.md)

Python 采集可通过 `autospire collect --rng-mode exact` 显式选择，训练配置使用 `engine.rngMode`。轨迹、组计划和检查点实验身份都绑定生效模式与实现版本。正式留出评估使用精确模式。同一组的策略随机流仍由各槽的行为策略身份独立确定。原生 RNG 内部状态仅从测试或受控诊断读取。

## 在线策略与采集

Swift 采集器直接启动 C# headless。以下命令在项目根目录运行，输出目录使用新路径。[Swift 采集规格](../specs/node-to-swift-20261120.md)

采集工具支持 `AUTOSPIRE_ACT_POOL=native_profile`，配合可选的 `AUTOSPIRE_PROGRESS_FILE`、`AUTOSPIRE_CHARACTER` 和 `AUTOSPIRE_ASCENSION`。档案模式把引擎回执的生效值与档案来源一起绑定到 CPU 账本的 `start_id`。模型从当步观察读取实际可见的角色、进阶、当前幕和选项。

```sh
swift run --package-path swift autospire collect \
  vendor/sts2-cli .local/runtime/dotnet/dotnet .local/online-run-01 1 300 EXAMPLE-SEED
```

示例用一个通道运行一个种子，每局至多提交 300 步。可以增加通道或在命令末尾追加种子。每条通道各有一个游戏进程，按给定顺序运行种子。各局有独立的运行身份、决策、历史和采样，共享一个策略实例。组内静态目录验证一次，其他进程核对自己加载的程序集和进度来源。

CLI 发布 `autospire-observation-v5`。决策的基础事实在顶层，`autospire` 保存结构化扩展、修订和合法动作 IR。合法动作行由原生命令与带角色的参数组成。在线策略、历史和训练使用同一份 `scene-action-model-v1` 投影。导出时移除卡面、标题、提示语以及只承载这些正文的包装，保留公开定义、封闭枚举、引用和结构化数值。供查阅的原生响应与公开人读投影保留显示文字。训练从已提交决策的因果历史读取观察和动作，从原生终局取得胜败。 [训练观察范围](../issues/schema-017.md#首版之外)

Python 正常会话使用 `--public-decisions` 的类型化公开决策通道，牌面参数列与战斗动作 IR 随当前协议启用，不再由采集命令或训练配置分别打开。Swift 现行 `--protobuf` 与原生 UTF-8 诊断通道仍有独立调用者；Python 正常路径不探测或回退到它们。领域消息与公开值、引用、合法域的验收见 [场景列工单](../issues/bridge-018.md)。

命令行默认使用固定诊断策略。Swift 调用方可将 `OnlinePolicy` 传给 `OnlineCollector.collect`。MLX 模型通过 `OnlineScenePolicy` 提供这一接口。策略收到当步公开观察、合法动作域、已结算历史和采样种子，返回完整动作与其对数概率。原生修订、自动动作和唯一合法动作留在执行记录中，后续场景反映其结算结果。[采集策略接口](../swift/Sources/AutoSpireBridge/PolicyBatcher.swift) · [MLX 策略接口](../swift/Sources/AutoSpireModel/OnlineScenePolicy.swift)

引擎声明 `ready.run_reuse_version=2`。上一局停在已知原生命令边界时，下一局可以用 `start_run` 的 `reuse_process:true` 请求清场续开。C# 负责验证旧局所有权并清理原生任务、动作和选择器。安静的地图、普通商店、战斗决策以及已确认完成的 Trial 弃局可以在没有胜负时清场。新局沿用该进程的静态目录，从修订 0 和空动作历史开始。`ready.run_progress_scope="per_run_v1"` 表示三种开局模式均从初始档案创建独立副本，前局的发现和胜场属于前局。

若暖启回执为 `reuse_unavailable` 且明确证明 `start_attempted:false`，采集器退役该进程并允许同一槽冷开一次。未确认动作、失联或启动结果不明会退役进程并保留原槽结果。失败暖尝试和最终冷开分别计时。样本资格取决于原局的连续回执、完整合法动作和可信原生终局。 [结算与复用规格](../specs/grpo-engine-lifecycle-20261122.md)

独立的 Swift `autospire collect` 入口支持 `OnlinePolicy.chooseBatch`。局部失败只结束对应局，批调用失败结束该批相应的局，后续批次继续。`AUTOSPIRE_MAX_BATCH` 设置批宽上限，默认取并发通道数。`AUTOSPIRE_BATCH_WAIT_MS` 设置凑批等待，默认立即分发。只提供逐项策略时，实际批宽为 1。[Swift 采集入口](../swift/Sources/AutoSpireCLI/AutoSpire.swift) · [批调度](../swift/Sources/AutoSpireBridge/PolicyBatcher.swift)

显式运行 `autospire collect` 会导出诊断轨迹。目录的 `catalog.json` 保存完整定义目录，`assets.jsonl` 每行是一条带内容哈希的共享资产。通道 N 的首局使用 `lane-N.jsonl`，后续使用 `lane-N-run-M.jsonl`。每局均包含目录引用、初帧、提交和后继。冷读时同组可复用 `LiveArchiveReader`，由读取端按 ID 提供被引用的资产。组摘要记录整组墙钟、实质提交数、可信后继数和训练合格数。[采集实现](../swift/Sources/AutoSpireBridge/OnlineCollector.swift) · [冷读验收](../swift/Tests/AutoSpireBridgeTests/ArchiveTests.swift)

每局账本按决策修订和原生命令序号关联耗时。组摘要记录开局、采集、策略墙钟、IPC 往返、原生分段计时和缺报数。`collection_wall_ms` 截止于采集循环，`close_wall_ms` 单独记录进程退出。自动推进批内多个后继共用一次命令计时。组墙钟包含无摘要的失败局。[分段口径](../issues/schema-015.md)

### 从完整局读出胜败和按幕进度

采集完成后，留存可信 `summary.json` 的 SHA-256 和合格局的 `run_id`。`terminal_qualification` 给出该局的来源、开局和终局身份。归档前缀摘要覆盖从首条身份到最后一步的原始 UTF-8 JSONL 字节及行尾 LF。局内摘要、受信组清单和实际前缀字节须相符。复用进程的开局还须有每局档案隔离证据。[存取接口](../swift/Sources/AutoSpireBridge/LiveArchive.swift)

```sh
swift run --package-path swift autospire-model train-step \
  .local/online-run-01 "$trusted_manifest_sha256" "$run_id"
```

`train-step` 校验所选轨迹并执行一次 MLX 参数更新，然后用同一权重核对整段和逐步计算的完整动作对数概率。可在命令末尾追加同一清单中的其他合格局 ID 进行批量训练。`VerifiedLiveRun` 还提供策略输入、实际动作、采集时的行为概率，以及 `victory-binary-v1` 和 `remaining-progress-v1` 得分。逐步进度缺证时，`remaining-progress-v1` 返回未知。[训练验证入口](../swift/Sources/AutoSpireModelCLI/Train.swift) · [归档模型接口](../swift/Sources/AutoSpireBridge/ArchiveRecords.swift)

### 整局 GRPO 训练

本节命令和资格规则对应当前实现。下一版 Python 在线训练的全量数值列、槽级资格与设备调度见[已发布的性能规格](../specs/online-training-performance-20261126.md)。

在项目根目录运行。首次训练在开局前从引擎读取已验证的定义目录。编码器从 schema 声明取得字段与封闭枚举，为目录中的每个定义 ID 分配独立嵌入行。实体按自身公开定义从同一目录读取已复核的机制标签，去重后平均标签嵌入并加到实体向量。无已知正向标签时附加项为零。模型按 `trainingSeed` 初始化并保存第 0 轮检查点，随后开始在线采样。首次启动只需要两份配置和实验目录。[模型配置](../configs/models/scene.json) · [训练配置](../configs/training/grpo.json)

```sh
uv run --locked autospire-model train \
  configs/models/scene.json configs/training/grpo.json .local/grpo-01
```

Swift 命令 `swift run --package-path swift autospire-model train` 也接受模型配置、训练配置和实验目录。共享配置中的 `rolloutBatchSize` 仅供 Swift GRPO 使用，其单批请求数上限取 `min(groupSize, rolloutBatchSize ?? rolloutConcurrency)`。基础和 256 局样例省略该选项，Swift 分别取 2 和 32。48 局样例保留 12，以维持 Swift 原有发批时机。其 8 个引擎都送来决策时，调度器仍可在等待期限内凑批。[Swift GRPO 入口](../swift/Sources/AutoSpireModelCLI/GRPOExperiment.swift) · [Swift 批调度](../swift/Sources/AutoSpireBridge/PolicyBatcher.swift)

每轮冻结策略，再为每组预先分配同一开局的成员和独立策略随机流。默认归档模式将预承诺计划写入 `grpo-plan.json`。引擎完成上一局清场后可在同一进程接下一个槽，组摘要记录各槽的进程、实际开局及复用状态。整组达到可信原生终局且每局进度分数已知时，按 `remaining-progress-v1` 计算组内优势，对实际采样的完整动作做 GRPO 更新。同分组的策略优势为零。经验证的完整局可提供覆盖范围内的差分辅助标签。每组摘要保留逐槽局长、终局结果和失败原因。[奖励及分组规则](../specs/scene-action-schema-20261117/reference.md#grpo-采样组) · [结算与复用规格](../specs/grpo-engine-lifecycle-20261122.md) · [模型输入输出优化](../specs/grpo-runtime-io-20261122.md)

`groupSize` 决定优势计算使用多少完整局，`rolloutConcurrency` 控制同时运行的引擎数。Python 按就绪顺序把请求加入逻辑批，直到达到估算工作量预算，或下一项需要留给下一批。单个请求的工作量已超预算时独立执行。等待新请求的期限从本批最老请求就绪时算起，设为零时仍可合并队列中已就绪的请求。BF16 场景前向按 token 数量和注意力位置对的数量，将同一逻辑批装入一个或多个物理包。[Python 调度](../src/autospire/mlx_model/online.py) · [BF16 场景前向](../src/autospire/mlx_model/scene.py)

`decisionsPerGradientBlock` 控制每次反传包含多少个同局决策。训练用完整组计算各局优势，对每局的策略损失取平均。各块求出的 FP32 梯度累加后，每个训练 epoch 提交一次优化器更新。

在线的 CPU 工作者生成可传递的张量输入，设备调度器按工作量合批并返回原请求的完整动作。单局结束后，CPU 工作者可在其余引擎运行期间核验本局并准备训练列。整组就绪后才归约优势。 [流水线规格](../specs/grpo-cpu-gpu-pipeline-20261122.md)

| 配置 | 控制的阶段 |
| --- | --- |
| `onlinePreparationConcurrency` | 在线主机准备的 worker 数。并发为 `0` 时走内联路径。 |
| `onlineMaximumInFlight` | 保护在线资源，限制同时处于主机准备、就绪排队和设备处理阶段的请求总数。 |
| `rolloutBatchWorkLimit`、`rolloutBatchWaitMilliseconds` | Python 在线逻辑批的估算工作量预算和最老就绪请求的最长凑批等待。 |
| `trajectoryPreparationConcurrency` | 局后资格核验和训练准备的 worker 数。并发为 `0` 时在组尾串行处理。 |
| `episodePreparationCacheEntries` | 每个在线采样会话共享的准备端点留存上限，默认 `256`，训练时由一组内所有局共用；`0` 关闭额外端点留存。按条数驱逐，不遍历对象树估算内存。当前活跃状态另行持有。 |
| `onlineHistoryCacheMiB` | 冻结策略的在线历史状态张量逻辑字节预算，默认 64 MiB，并非进程或 MLX 实际内存上限。Transformer 保存增量 K/V，GRU 保存逐层递归状态；活跃状态不因预算而淘汰，超过预算时中止采集。每局结束时释放，组结束时清理剩余状态。 |
| `hostColumnCacheMiB` | 一轮内所有组共享的可重建主机列缓存，默认 `0`。仅按已知列数组大小维护 LRU，超出预算时淘汰或在消费窗口重建；不逐批扫描全部缓存或为 Python 对象计费。活动窗口另持有当前输入。 |
| `hostPreparationBackend` | 字段去重使用 `numpy` 或可选的 `numba`，默认 numpy。Numba 后端需安装 `cpu-jit` extra，首次使用会导入并编译，冷启动与暖态分别计量。 |
| `nativeModelColumns` | 显式启用 C# 源端数值列，默认 `false`。一次安装词表和静态目录参数；每步沿现有回复传输二进制列及缓存引用。真实对照及48槽更新通过，但当前整轮未获净收益，保留实验配置。 |
| `multiEpisodeDeviceBatches`、`deviceBatchBudget` | 控制跨局设备包。可显式指定设备包局数、场景 token 和 attention pair 等工作量预算。 |
| `scenePhysicalBudget` | 场景物理包的 `maximumTokens`、`maximumAttentionPairs`、`maximumSegments` 和 `maximumEdges` 上限；逻辑批可以包含多个物理包。 |
| `sceneExecution`、`numericCompileCacheEntries` | 场景数值段使用 `eager` 或可缓存的 `compiled`，默认 eager；编译容量缓存默认最多保留 16 项。首次追踪及 Metal 求值与暖态命中分别计量。 |
| `prefetchTrainingBatches` | [本机 48 槽配置](../configs/training/grpo-local-48.json)设为 `true`，省略时为 `false`。一个 CPU worker 在设备执行当前批时提前准备下一批，保持计划和梯度累积顺序。调试校验和 `profileDeviceMemory` 使用串行准备。 |
| `compactSceneRelationBias` | 默认 `false`。可为 BF16 eager 训练启用 FP32 关系偏置表和整数索引，复用段内注意力及逐边反向。在线采样使用密集偏置。 |
| `compileHistoryAdjoint` | 可选的 GRU 训练路径，跨场景块累积历史读出的余切，然后调用可缓存的历史反向。默认 `false`。 |
| `profileDeviceMemory` | 同步记录每个训练设备包的工作量、内存峰值及分段耗时。用于单独诊断，正式吞吐对照关闭。 |
| `adaptiveRollout` | 可选的组边界引擎并发搜索，使用 `peakMLXBudgetMiB` 与 `queueWaitBudgetMilliseconds`。固定配置使用 `null`。 |

`mlxCacheLimitMiB` 控制 MLX 空闲缓冲区的缓存预算，样例设为 2048 MiB。可用 `null` 采用 MLX 默认预算，或设为 `0` 关闭缓存。`mlxMemoryLimitMiB` 是可选的 MLX 分配器软上限。估计统一内存占用时还要观察训练进程和引擎进程的内存。

Python 已删除轨迹、准备证据及 worker 对象的递归内存记账，不提供 Python 堆硬上限。共享配置中的 `onlinePreparationBudgetMiB`、`trajectoryPreparationBudgetMiB`、`trajectoryMemoryBudgetMiB` 仍由实际 Swift 入口使用，Python 不读取它们；已退役的 `preparedEvidenceBudgetMiB` 也不生效。这些执行键不影响已有实验和检查点的语义身份。

`maximumSceneActivationBytes` 允许配置为 `8589934592`（8 GiB），提供[实验配置](../configs/training/grpo-local-48-8g-experimental.json)。这是训练激活的估算准入上限，不是整个进程的实际内存上限；参数、优化器、历史、瞬时数组及编译缓存另计。8 GiB 改变逻辑包后，固定样本的梯度和 Muon 更新额外差异尚未充分解释，因此常用 48/256 槽配置继续用已验证的 1.5 GiB，省略该字段时为 1 GiB。工作量和物理包预算仍可先触发拆批，证据及支持规模见[本轮验收](../reports/model-input-pipeline-20261124.md)。

在线准备、局后监督和训练复用无权重列与路由。实际训练批在求导前完成字段合并、稳定去重、聚合和场景布局，预算读取同一计划的实际行数。嵌入、投影、目标向量及其 stop-gradient、历史和场景前反向仍使用当前权重。后继标签只在可信结算后准备，不进入本步在线策略输入。 [准备与执行规格](../specs/model-input-pipeline-20261124.md)

工作量计数与必要的动作/差分绑定计划随训练步骤保留；弱引用索引不强持有轨迹。预算预扫只查计数，不读取字段树或列 LRU。局后只交接在线已经生成的根、历史和实体列，其余大列在实际训练窗口生成，避免整局预热后反复淘汰。失败组只保留有差分消费者的记录；最后消费者结束后清理步骤索引、原始依据和列缓存。已发布字段按只读数据共享，投影和引用解析仅复制发生变化的路径，执行绑定仍逐步独立。

源端列覆盖玩家/战斗摘要、球、地图和节点，以及主要公开牌区、卡牌候选和内联卡牌；其余实体、外层场景、动作、历史和差分仍由 Python 生成。列是15个数组共用的 little-endian blob，目录给出 dtype、shape、offset 和 byte length，接收端仅对新资产验证并用 `np.frombuffer` 包装。单次安装 `autospire_install_encoding_plan` 后，相同列按修订引用复用；源缓存达到4096个token时在命令边界换代。旧 NumPy 视图由消费者保活，源缓存不是整个进程的硬内存上限。该附件不进入公开事实、诊断存档、模型身份或无进展判断。

原生覆盖行的在线缓存键来自词表绑定的逐token数值内容，不再构造Python字段JSON；未命中片段与动作根在编码器内合并一次。缓存以弱引用核对来源，只保留实际独立持有的数值列。自动推进只为可能交给策略的最后边界准备列，终局跳过。已有 IPC 与 protobuf 解码仍会复制数据，视图交接不代表整条管线零复制。[源端取舍与测量](../reports/model-input-pipeline-20261124.md#c-源端二进制列生产接入2026-11-25)

显式选用 `hostPreparationBackend: "numba"` 时，用 `uv sync --locked --extra cpu-jit` 安装，并使用 `uv run --project . --locked --extra cpu-jit autospire-model train …` 保留该 extra。请求后端而未安装依赖会明确失败；普通 numpy 路径不导入 Numba。后端及桶容量是执行选择，不因它们重命名模型或已有轨迹。

模型样例使用 BF16 实体编码和自研场景注意力。动作和差分各自是打包张量中的独立变长序列。场景注意力按段读取，并沿公开关系边回传偏置梯度。主权重、优化器状态、完整动作对数概率和损失归约使用 FP32。

模型配置的 `fieldProjection` 可设为 `dense` 或 `gather`，省略时使用 `dense`。`gather` 只编码存在的字段，用 MLX `gather_mm` 选择各字段的权重块，并在 FP32 中归并投影结果。在线采样和训练共用检查点中的同一模式。此选项参与模型身份计算，使用不同模式时应创建新的实验目录。

在线设备批分别编码新结算历史，以及未命中的场景实体和合法动作根。BF16 或 gather 模式的字段批在重复行较多时，按数值位模式和缺席掩码在批内去重。拥有相同有序字段序列的实体共享一次 FP32 聚合，再各自叠加机制标签。训练使用当前权重求出可微的投影。场景注意力的 Q、K、V 共用一次矩阵乘法，并在同一次前向的各个打包段复用合并后的权重。

冻结策略在同一采样会话内按规范化模型字段复用实体编码向量，键生成与字段准备共用同一个模型 token。执行引用和行路由仍绑定各自决策。键内容和向量表各有 16 MiB 预算。超出预算的新实体只在当前批编码，采样会话结束时释放驻留向量。`batching.scene_entity_cache` 记录请求行数、实际编码行数和驻留字节。

模型配置的 `historyArchitecture` 支持 `transformer` 和 `gru`，省略时使用 Transformer。两种历史网络共用已结算动作和真实观测差分、查询汇聚及场景读出接口。GRU 采样逐步推进递归状态。启用 `compileHistoryAdjoint` 后，训练先恢复一组完整历史读出，各场景包将梯度累加到读出，再用当前权重、步向量和余切调用编译后的 GRU 反向。缓存最多保留 16 种形状和精度组合。首次追踪需要编译，重复形状可以跨训练更新复用。

BF16 训练将历史汇聚按记录数分宽桶。Transformer 单局路径在满足历史规模预算且至少跨三个有训练信号的块时，先生成本局的全部所需历史读出，各块回传到读出的梯度相加后统一做一次历史反传。较长的历史继续按块读取完整因果前缀。

正常采集在外部协议和原生执行边界核对来源、回执、修订连续性及终局资格；内部增量账本直接消费已结算结果，不再逐次重建完整执行链或整段重放。外部归档冷读仍验证摘要、时间线和资格。

`train --debug-validation` 才执行深度输入/历史核对、逐批数值审计，以及首个 epoch 的采样行为 logP 重评分。BF16 样例的 `behaviorLogProbabilityTolerance` 为 `0.005`，超限在更新前中止。普通训练的 `maxBehaviorLogProbabilityError` 为 `null`，表示没有执行审计。诊断归档采集也可显式加 `collect --debug-validation`。

正常训练把损失指标合并到更新末尾读回，保留最终目标和累积梯度的有限值检查；优化器算出候选结果后检查下一参数与状态，失败时不发布部分更新。逐批深校验及其同步读回只在 debug。同步性能剖析单独记录场景块的前向、反传、FP32 梯度累积及诊断耗时。

训练配置的 `optimizer` 默认是 `adam`。选 `muon` 时显式设置 `muonLearningRate`，隐藏层矩阵由 Muon 更新。嵌入、归一化、偏置和输出头使用 AdamW，学习率取 `learningRate`，`adamWWeightDecay` 默认是 `0.01`。

检查点保存模型权重、词表及其定义目录身份、优化器超参和状态，以及轮次。若上一轮中断，训练从最近完整检查点和原采样种子恢复，重采未提交轮次的所有组，并将新的诊断写入空闲目录。恢复时可调整 `rounds`、采样并发和设备包预算、`decisionsPerGradientBlock`、MLX 内存预算及 `behaviorLogProbabilityTolerance`。设置正值 `klWeight` 时，KL 参照本次实验的初始检查点。

训练和定期评估通过有界请求数及 worker 队列交接类型化证据，只写摘要、轮次诊断和检查点；组内完整轨迹随消费者保留，大小取决于实际局长。训练证据在来源边界验证预承诺槽、动作和修订连续性、原生终局及分数。样例配置每两轮在固定留出种子上报告胜局和已知进度分数，设 `evaluation` 为 `null` 可关闭评估。

本机 48 局性能档采用 8 个引擎、3 个轨迹准备 worker，使用 [GRU 模型](../configs/models/scene-20m-gru.json) 和 [48 局配置](../configs/training/grpo-local-48.json)。Python 正常会话直接投影领域消息，规范诊断记录按需生成。组摘要的 `batching` 记录主机准备、队列和响应延迟；轮次 `metrics.json` 的 `hostPreparation` 分别报告预算/训练查找、损失内重建、驻留缓存及活动批计划。Swift 入口仍使用其 Struct 语义树与原有统计字段，两端字段不能混作同一测量。

可用约 20M 或 40M 的 BF16 配置做规模对照，两种配置使用相同的历史、场景和动作解码层数。启动日志给出实际参数量和 MLX 缓存预算，组摘要的 `wall_ms` 包含采样和轨迹资格校验。`grpo_pipeline` 的尾部是墙钟，核验和准备的服务耗时则跨 worker 累加。`batching` 记录实际批宽、队列和响应延迟。提交日志的 `committed_policy_decisions` 按本轮实际参与策略目标的决策计一次，另记录轮次墙钟、检查点耗时及 MLX 活跃和缓存内存。 [20M 配置](../configs/models/scene-20m.json) · [40M 配置](../configs/models/scene-40m.json)

固定输入性能对照可用 `autospire-model profile-grpo <checkpoint> <group-directory> <trusted-manifest-sha256> <run-id> <run-id> ...`。选择少量已验证的局及其采样时的冻结检查点。同一比较使用相同权重和已准备的数据，输出 JSONL 事件。`profile-grpo --device-batches` 在相同输入上交替比较单局和多局反传。`profile-grpo --optimizer-comparison training.json` 比较 Adam 和三档 Muon 学习率，记录更新耗时和两臂在同一组隐藏权重上的更新 RMS。`profile-grpo --device-memory training.json` 同步测量设备包内存，要求训练配置的优化器与检查点一致。正式吞吐使用无同步诊断的实局提交指标。

### 优化开发构建

性能对照在 Apple silicon Mac 上从项目根目录运行。构建入口使用已解析的依赖、独立的 `.local/swift-build-performance` 缓存和 SwiftPM 原生构建系统。性能配置保留 `DEBUG` 与调试符号，Swift 使用 `-O -assert-config Debug`，`AutoSpireModel` 额外启用整模块优化（WMO），C/C++ 使用 `-O2 -UNDEBUG`。普通 SwiftPM 开发构建继续使用增量编译。可用 `--jobs N` 按机器负载调整构建并行度。 [构建入口](../swift/build-performance.sh)

```sh
model_bin="$(swift/build-performance.sh)"
"$model_bin" train configs/models/scene-20m.json configs/training/grpo.json .local/grpo-perf-01
```

构建入口按当前 macOS 版本从与 Cmlx 锁定源码同版本的官方 `mlx-metal` 发布包提取着色器，校验发布包及库文件的 SHA-256，并将 `mlx.metallib` 放在可执行文件旁。已有库经同一哈希校验后复用。着色器由发布方预编译，本机构建只需 Xcode 的 Swift 和 Clang 工具链。 [MLX Metal 发布包](https://pypi.org/project/mlx-metal/0.32.4/)

每次构建输出独立的 `provenance.*` 目录，保留源文件哈希、依赖锁、构建计划、编译日志、Xcode 与 SDK 身份，以及可执行文件与着色器摘要。保存对照样本时同时留存该目录、模型和训练配置、实际引擎加载身份及训练摘要。要跨次重构保留某一版可执行文件，需一并保留它旁边的 `mlx.metallib` 和 `AutoSpire_AutoSpireModel.bundle`。

## 自动推进

`ready.automatic_advance_version` 为 `2`。持有决策的调用方可发送 `{"cmd":"advance","revision":"<当前 revision>","max_steps":4}`。请求中的 `version` 不参与分派。一次零步响应的形状如下。

```json
{"type":"advance_result","version":2,"start_revision":"<当前 revision>","steps":[],"stop":"external"}
```

每个已执行步骤包含 `command`、`completed` 和唯一的 `after` 决策，有途中披露时另含 `disclosures`。单步和批次使用同一套原生后继发布和训练端校验。读取批次时沿用手中的起点作为第一步的前态，把每个后继交给下一步。零步保持原决策。只自动推进唯一目的地、空奖励页离开或唯一标为继续的事件选项。查询 `get_state` 能读回最终决策。[实现](../vendor/sts2-cli/src/Sts2Headless/AutoSpireAutomaticAdvance.cs) · [接收端](../src/schema/cli-publication.mjs)

批次若在已有确认步骤之后发生故障，响应以 `stop: "interrupted"` 交付已确认的前缀及 `failure`。该通道随即失去推进和复用资格。在线采集器用会话的 `advance` 在策略调用前处理自动路线，自动步骤以空行为概率存档。会话仍把每一步的公开披露、进度和可信后继交给历史。归档按 `sequence` 和批内的 `automatic_index` 关联，批次协议耗时只计一次。 [会话入口](../src/schema/cli-session.mjs) · [在线验收](../issues/bridge-008.md#在线训练接入)

Python 在线采集可在 `action` 上附带 `"advance":{"revision":"<当步 revision>","max_steps":4}`。引擎先校验修订和预算，再执行显式动作。后继允许自动续行时，回复 `action_advance_result`，其中 `action_after` 保存显式动作的后继，`advance` 保存从该后继起算的 v2 批次。显式动作和自动步骤共用命令序号，行为概率只归显式动作。续行发生故障时，回复仍交付显式动作已确认的后继，进程退役。显式动作直接到达的选择及终局使用普通动作回复。 [采集入口](../src/autospire/collector.py) · [续行实现](../vendor/sts2-cli/src/Sts2Headless/AutoSpireAutomaticAdvance.cs)

Slippery Bridge 的 Overcome 由玩家提交，完成页跟随那次动作返回，随后查询地图时不会重发。已核实的战斗单牌预览也按实际执行归属。玩家持有 Sozu 时仍可以尝试购买商店药水，原生的禁止购买反馈随该次购买返回，并保留可以继续购物的后继。选择器尚未提交时，只有原生队列能当场结算的用药或弃药才会作为当前合法动作发布。采集器可以用 `createCliHistory` 在可信回执返回后提交历史，下一次决策才能读到这些内容。[回执和时序](../tests/schema/cli-session.mjs) · [历史读写](../src/schema/cli-history.mjs)

单人受支持的三幕里，普通动作在响应顶层发布 `execution_progress`，自动推进在实际执行的那一步发布。整数 `0` 表示已核实没有进度。其余已知值按 `floors_by_act`、`bosses_by_act` 分别给出三个计数，缺席时保留未知。普通地图旅行按正式进入的格计数，Boss 按在自然进入的对应房间实际获胜计数。开局与重复查询只返回当前决策。[原生采集](../vendor/sts2-cli/src/Sts2Headless/AutoSpireProgress.cs) · [协议验收](../tests/schema/native-progress.mjs)

战斗中 `autospire.card_ref_scope = "combat_decision_v1"` 表明手牌、牌堆与战斗候选的实例键仅在当前决策有效。可用这些键提交本步动作，读缓存仍得到同一批键。新决策重新分配键，永久牌组保留其独立引用。跨步训练要求当步战斗引用具备这个作用域。特征编码器通过 `history.policyInputSource()` 取得当前观察、合法动作和历史。[原版洗牌和引用](../specs/scene-action-schema-20261117/native-audit/ordered-continuity.md)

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
