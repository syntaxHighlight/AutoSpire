# 本地引擎

AutoSpire 默认使用进程内 Rust 模拟器 [`vendor/spire-sim`](../vendor/spire-sim)（STS2 **v0.114.0**，支持含愚者在内的 6 角色与 330 项真实怪物招式词表）作为高速训练与评估主线引擎，通过 `ctypes` 直接调用 `libspire_native.{dylib,so}`，零 `.NET 9` / `sts2.dll` 依赖。构建命令：

```sh
python3 vendor/spire-sim/tools/build_campaign.py
```

当 `engine.fork` 指向 `vendor/spire-sim` 时，[`EngineSession.launch`](../src/autospire/engine/session.py) 与 `EnginePool` 自动分派至 [`RustEngineSession`](../src/autospire/engine/rust_session.py)。 [Colab 与跨机运行说明](colab.md) · [Rust 模拟器集成规格](../specs/rust-simulator-v0114-20261211.md)

## Rust 训练边界

[编译器](../src/autospire/engine/training_vocabulary.py) 合并原生注册表、公开模板、版本快照与[审核效果](../data/static/v114-mechanisms.json)。词表由采集器安装一次，会话共享同一份不可变分配。定义索引从 1 开始，0 供特权列未知定义占位。规则、字段变换、有效绑定、操作和角色进入检查点身份。仅切换设备、并发数或批宽可沿用同一词表。

[原生模块](../vendor/spire-sim/spire_native/src/training/) 从分段公开帧生成稀疏记录、关系、候选和特权列。地图和牌组按模拟器版本缓存。[原生 Rollout](../vendor/spire-sim/spire_native/src/training/rollout.rs) 按并发上限批量开局，在 Rust 工作线程中执行动作、强制步骤和失败重试。每个槽位同时只借出一个决策，反馈绑定原生帧和槽位。等待工作池、执行多选前缀时释放调度状态锁。Actor 按设备读回顺序交还普通根与失败根，多选槽位各自推进合法前缀，只有完整提交才追加训练步。Python 保留组计划、采样键、策略版本和设备调度，按批交接，检查训练步与原生执行路径和联合概率的一致性。GAE 分段、诊断采集和独立会话使用[采集池](../src/autospire/engine/native_pool.py)。

[原生帧](../src/autospire/engine/native_frame.py)按需暴露关系和动作。Rust 计算可见域、叶子折叠、归属、地图传播和边地址，给策略、后继监督和价值路径提供同源列。每个已发布帧持有派生的场景布局、编码和紧凑历史 CSR。这些分配都计入原生帧的主机内存预算，NumPy 切片通过底层缓冲区保留所属帧。

- GAE 需要跨轮保留部分对局。采集池把每帧的 Rust 引用交给 PyCapsule，轨迹也由独立的 PyCapsule 持有。最后一个引用释放时由 Rust 回收，避免跨线程批量销毁时逐项执行 Python 析构函数。
- GAE 将动作回执解码、结算和下一次决策的准备交给同一个后台任务。[引擎会话](../src/autospire/engine/rust_session.py)只在任务成功后确认新的轨迹边界。取消时，即使重复收到取消请求，也会等后台任务结束后再交还会话。失败或取消的会话不能复用，也不能交出未确认的轨迹。
- RLOO 用 `RoundArena` 持有整轮帧。最后一个借用视图释放后，后台线程回收整轮，队列最多额外容纳一轮。32 槽及以上分四路析构，`reclaim_stats` 记录从开始回收到所有分片释放完毕的耗时，不计排队。

[Slab 打包器](../src/autospire/engine/native_slab.py)将整数列和权重写入 PyTorch 分配的连续主机内存，CPU 使用普通主机内存。CUDA 按设备和 2 的幂容量复用锁页槽，传输对象和主机视图均已释放且最后一次异步拷贝的事件已完成才可覆盖。CUDA Graph 捕获与锁页分配、池内事件查询互斥。设备线程只绑定已准备好的列，Actor 的 CUDA 流优先级为 -1，Learner 为 0。

CUDA 原生训练按并发数预留 FP32 MinGRU 状态和读出，重试、终局和片段结束时回收槽位。BF16 [Actor 整图](../src/autospire/torch_model/actor_graph.py)按 4、8、16、24、32、48、64 个根决策分桶。[运行时](../src/autospire/torch_model/recipe_runtime.py)为每桶分配的主机缓冲槽数为准备线程数加 2，最少 4 个。打包线程可在设备重放上一批时写下一批。图内使用定长 CSR、最多三级折叠和三跳地图传播。超出容量或需要重建多步历史的批次通过同一状态池直接执行。仅需继续多选的决策复制上下文与实体键。独立评估和 CPU 训练按局持有历史。

更新原生库后按上方命令重新构建。当前训练 ABI 和规则指纹已变化，旧检查点不能续训。强制步骤不占策略预算，超时或取消在步骤之间检查，失败的局不能作为终局。在线训练的组摘要和轮末指标由单个后台线程按顺序写入，提交事件可能早于文件可读，退出训练前排空。检查点仍同步落盘。

- `rolloutConcurrency` 限制并发局数。主机线程数由 [host_workers.py](../src/autospire/host_workers.py) 根据 CPU 预算分配，12 个逻辑 CPU 默认使用 8 个 Rust 推进线程、4 个结算线程和 2 个准备线程。可以通过 `AUTOSPIRE_RUST_WORKERS`、`AUTOSPIRE_SETTLE_WORKERS`、`AUTOSPIRE_PREPARE_WORKERS` 分别指定，Rust 推进线程数受池容量限制。
- `AUTOSPIRE_RUST_FRAME_MIB` 默认为 `min(8192, max(2048, 物理内存/4))` MiB（按宿主物理内存自适应，大内存主机上限 8 GiB），按池估算已发布帧、共享静态列、强制事件及在线派生列的保留分配。新帧超限最多等一秒，受请求超时和取消约束。已发布帧追加布局、编码和历史时若预算不足直接失败，避免等待本轮自身释放。该值不限制整个进程、模拟器实例、临时打包或显存。设备批量仍受 `rolloutBatchWorkLimit` 和训练内存计划约束。
- 冻结基准读取 `native_pool`，在线逐轮读取 `actor.native_pool_cumulative`。在线每轮独立建池，累计值覆盖本轮。`peak_jobs` 是提交到取回期间的作业峰值，Actor 的 `peak_ready_requests` 是等待采样的请求峰值。对照命令和测量限制见[采集池报告](../reports/native-collection-pool-20261213.md)。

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
| `autospire resume <运行名>` | 复用 `.local/runs/train/<运行名>` 的最新完整检查点和原配置 |
| `autospire eval <运行名>` | 新建 `.local/runs/train/<运行名>/eval/<评估编号>/`，可用 `--output` 覆盖 |
| `autospire collect <运行名> <种子>…` | `.local/runs/collect/<运行名>` |

## 在线策略与采集

`autospire collect` 是轻量诊断冒烟命令，按训练配置中的 `engine` 启动对应模拟器，使用均匀随机合法策略跑通指定种子，核实引擎会话、词表安装、合法动作路由与真实终局，并在 stdout 输出 JSON 摘要。可用 `AUTOSPIRE_CHARACTER` 和 `AUTOSPIRE_ASCENSION` 覆盖开局角色与进阶。 [采集入口](../src/autospire/cli.py) · [采集实现](../src/autospire/rollouts/recipe_collection.py)

```sh
uv run --project . --locked autospire collect smoke-01 EXAMPLE-SEED --budget 120
```

`--lanes` 默认为 1，`--budget` 默认为训练配置中的 `engine.decisionBudget`。

C# 对拍引擎声明 `ready.run_reuse_version=2`、`ready.automatic_advance_version=2` 与 `ready.run_progress_scope="per_run_v1"`。上一局停在已知原生命令边界时，下一局可以用 `start_run` 的 `reuse_process:true` 请求清场续开，沿用同一进程的静态目录与已安装配方词表。若暖启回执为 `reuse_unavailable` 且证明 `start_attempted:false`，采集器退役该进程并允许同一槽冷开一次。未确认动作、失联或启动结果不明会退役进程并保留原槽结果。 [结算与复用规格](../specs/grpo-engine-lifecycle-20261122.md)

## 同步 RLOO 与 GAE 训练

训练和评估[仅维护 CUDA 与 CPU](adr/0012-rust-training-batches.md#设备支持)。不设置 `AUTOSPIRE_DEVICE` 时优先使用 CUDA，CUDA 不可用时使用 CPU。显式设备名由 PyTorch 解析，例如 `cpu`、`cuda` 或 `cuda:1`。

主线在线采样和训练重算共用 Rust 生成的数值记录。模型在启动时绑定原生定义目录和配方词表（`install_recipe_vocabulary` 一次握手确认），并按 `trainingSeed` 初始化第 0 轮检查点。每轮用一个冻结版本采样，收齐后根据整批统计量分批累积梯度，最多推进一次优化器。训练落盘轮次指标、事件流与检查点。 [当前配方契约](../specs/rust-training-batches-20261212.md)

`autospire model-info` 只读显示模型面板，包括精度、模型结构及各模块的参数量和占比。添加 `--vocabulary-from <检查点目录>` 可从权重文件头读取词表大小，计算完整参数量。未提供词表时，面板只统计形状已知的参数。

默认模型 [scene-l12-d256](../configs/models/scene-l12-d256.yaml) 的策略主干有 12 层，宽度 256，8 个注意力头。前六层共享，后六层的前馈网络各有宽度 224 的共享分支和宽度 448 的角色分支。六个角色各有一套专家，每个样本只激活对应角色。独立后继块、2 层 MinGRU 和 3 层 Critic 均单独计数。按 3,723 行实体词表和 330 项敌招词表计算，训练模型共 26,355,029 个参数，单角色激活 15,998,549 个。

`autospire preview` 从 YAML 或 JSON 导出 Netron 可读的模块结构图，默认保存到 `.local/previews/<模型名>-training.netron`。用 `--view sampling` 查看在线采样路径，加 `--extra preview` 和 `--open` 在浏览器打开本机 Netron，导出无需启动引擎或加载模型权重。 [Netron](https://github.com/lutzroeder/netron)

```sh
uv run --project . --locked --extra preview autospire preview --open
```

`autospire train` 接收实验名或目录，可加 `--model`、`--training`、`--debug-validation` 和 `--checkpoint-store`。默认使用六角色配置。新训拒绝覆盖已有检查点。续训用 `autospire resume <实验名>`，加载保存的模型和训练配置，不再传入 `--model` 或 `--training`。

```sh
uv run --project . --locked autospire train scene-l12-d256
```

[六角色模板](../configs/training/rloo-all-characters.yaml)先完成 32 轮 RLOO，再重复 7 轮 GAE 和 1 轮 RLOO。第 33–39 轮用 GAE，第 40 轮用 RLOO。调度按已提交轮号推进，与每轮实际决策数无关。两条路径共用模型和优化器。训练期间每 128 轮用相同的 64 个留出种子对每个角色做贪心评估，共 384 局。 [行为规格](../specs/synchronous-rloo-gae-20261217.md)

**RLOO** 每组共享开局、角色和进阶，各槽使用独立动作随机流。至少两局合格才参与策略更新。优势为自己的终局进度分数减去同组其他合格局的均分，平局为零。Critic 直接拟合各步到终局的真实剩余进度。组内明细保存在 `rollouts/attempt-*/group-*/summary.json`。遇到整局预算耗尽时，单独计入 `budget_exhausted`，该局不参与组内对照。

**GAE** 在独立的 Rust 会话池中为每个并发槽收集固定数量的实质决策。终局用零剩余价值，余量用新局补足。普通截断保存游戏，到下一个 GAE 轮次才继续。评估、RLOO 和更新均不会替它走步。片段末尾用当前冻结模型评估下一个真实决策，按最近 32 个已结算动作重建历史。新版本重新编码同一段历史，前缀不重复计入策略或价值目标。达到整局 `decisionBudget` 仍未结束时在该状态自举并退役，异常中断不作终局。

默认训练铁甲战士、静默猎手、故障机器人、储君、亡灵契约师和愚者（`Fool`）。两种模式共享课程信息。`roleSampling` 开启时根据学习进度和距上次分配的间隔抽样，每轮各角色名额可以不同。关闭时，RLOO 按整局组序号轮换，GAE 按实际开局序号轮换。跨轮继续的游戏保留开局角色和进阶，检查点记录 GAE 已开局数。

战斗优势在本场内递推，非战斗优势跨过战斗，使用下一次非战斗决策作为宏观后继。片段截断同时结束两条递推。Critic 拟合截到 [0, 1] 的 TD(λ) 剩余进度。每个批次仅用一种优势，以完整动作的负对数概率乘停止梯度的优势，另加分阶段熵正则和价值损失。启用调试时核对行为概率。

Python 配方场景主干在注意力和 SwiGLU 前馈各自的残差分支前应用 RMSNorm，末层残差后再应用一次 RMSNorm。BF16 模式下，全场景矩阵乘法使用 BF16，按需读出的末层使用 FP32。每次设备调用把多个场景的有效 token 连续打包，由 `int32` 偏移标记场景边界并隔离注意力。 [模型实现](../src/autospire/torch_model/recipe_policy.py) · [注意力实现](../src/kernels/torch_scene_attention.py) · [现行架构决定](adr/0011-visible-scene-interactive-policy.md)

场景按当前决策类型划分可见域：战斗场景隐藏 `map_nodes` 与永久 `deck`，保留活牌堆、敌人、能力、药水、遗物、充能球与宠物；地图旅行场景保留全部可达 `map_nodes`；其余非战斗场景保留永久 `deck` 与 `noncombatMapDepth`（默认 `2`，`0` 表示隐藏）控制的前方可达地图节点。所有场景以度归一化与有界位置调制将 10 类纯叶子属性折叠进宿主实体；动作根与选择前缀直接读取主干归一化输出 `H` 与单 `scene_summary` 槽，经 2 层 SwiGLU 交互头评分。后继段使用主干外独立薄块（如 `"[A-L] | M"`，竖线两侧不可复用同一字母块）及独立 `successor_norm`/`successor_out`，在主干出口经非对称 PCGrad + `differenceGradCap` 平衡辅助梯度。 [架构决定](adr/0011-visible-scene-interactive-policy.md)

`autospire_recipe_prefix` 接收场景修订、原动作路由、已选前缀及可选待添加目标，返回新前缀、选中行和合法后继。原生结算后推进一次 MinGRU 历史。 [前缀接口](../src/autospire/engine/session.py)

### 特权 Critic 与主要配置

模型必须启用特权 `critic`（`layers >= 1`）。独立的价值 Transformer 复用经 `stop_gradient` 截断的 Actor 主干归一化出口 `H`（含 `h_summary` 与可见场景实体表征）、MinGRU 历史和特权列（真实抽牌序列、遭遇前缀、敌招与合法问号房预览），读出层为 `[0, 1]` 区间上的 HL-Gauss 分类分布头（默认 `bins=51`，$\sigma=0.75\Delta$），以交叉熵拟合对应批次的剩余进度目标。 [模型配置](../configs/models/scene-l12-d256.yaml) · [训练配置](../configs/training/rloo-all-characters.yaml)

CUDA 在线训练将行为策略的摘要和可见实体写入[单轮缓冲](../src/autospire/torch_model/visible_round.py)，按模型计算精度存储，超出容量时在 Actor 流扩容。Learner 通过 CUDA 事件等待写入完成，按决策复用特征，批次退役后才能覆盖。在线摘要的 `critic_visible` 记录保存、复用与对拍行数。

| 配置位置 | 字段 | 默认值与含义 |
| --- | --- | --- |
| 模型 | `sceneLayers` | 场景层执行顺序，如 `"[A-L] \| M"`。左侧为主干，右侧为独立薄后继块，两侧不可共享字母。 |
| 模型 | `noncombatMapDepth` | 非战斗场景保留的前方可达地图跳数，默认 `2`，`0` 表示隐藏。 |
| 模型 | `logitSoftcap` | 默认关闭。设为正数 $C$ 后在动作与多选前缀打分 `log_softmax` 前施加 $C\tanh(z/C)$，采样与训练对称生效。 |
| 模型 | `embeddingWidth`、`embeddingPrecision`、`embeddingNormalization` | 词表宽度与加权聚合精度默认跟随场景，归一化默认 `rmsnorm`，也可设 `none`。 |
| 模型 | `historySlots`、`historyLayers`、`historyWidth`、`historyHeads` | 各历史槽独立递推，共享 MinGRU 权重，出口经 `RMSNorm + Linear` 投影到场景宽度。 |
| 模型 `critic` | `layers`、`bins`、`readoutHiddenWidth`、`readoutLayers` | 必填特权价值头：`layers >= 1`，HL-Gauss 桶数默认 `51`，读出默认 1 层隐藏层。 |
| 训练 | `groupsPerRound`、`groupSize`、`rolloutConcurrency` | RLOO 开局数、每组局数、采样并发上限。GAE 使用并发数作为持续环境槽数。 |
| 训练 | `bootstrapRounds`、`rlooEveryRounds` | 从 1 起算的前多少轮全用 RLOO，之后每多少轮的最后一轮用 RLOO。省略时为 0、1。周期 0 表示冷启动后全 GAE，周期 1 表示全 RLOO。 |
| 训练 | `gaeHorizon` | GAE 每槽每轮的实质决策数，默认 192。 |
| 训练 | `rolloutBatchSize`、`rolloutBatchWorkLimit`、`rolloutBatchWaitMilliseconds` | 就绪决策的目标批宽、工作量上限和凑批等待。 |
| 训练 | `trainingMemoryBudgetMiB` | 两类更新的设备活跃内存估算上限（CUDA 默认取设备总显存的 85%，CPU 默认 12288 MiB）。 |
| 训练 | `optimizer`、`learningRate`、`weightDecay`、`maxGradNorm` | 统一使用 Moonlight Muon + 伴随 AdamW，共用基础学习率、解耦权重衰减（默认 0.01）、学习率调度与全局梯度裁剪。 |
| 训练 | `criticLearningRateMultiplier` | Critic 参数相对基础学习率的倍率，默认 1。 |
| 训练 | `policyReduction`、`advantageNormFloor`、`combatEntropyWeight`、`betweenCombatEntropyWeight` | 策略损失规约（默认 `balancedByPhase`）、按阶段保底 RMS 优势缩放下限与分域精确熵权重。 |
| 训练 | `criticValueWeight`、`criticValueReduction` | HL-Gauss 价值交叉熵权重（默认 0.5）与价值规约（默认 `balancedByPhase`）。 |
| 训练 | `combatLambda`、`betweenCombatLambda` | GAE 战斗和非战斗递推系数（默认 0.95、0.9）。 |
| 训练 | `differenceWeight`、`differenceGradCap`、`sceneEncoderEmaDecay` | 后继预测损失权重（默认 0，关闭）、主干出口非对称 PCGrad 截断上限（0.2）与目标编码器 EMA 衰减率（0.98）。 |
| 训练 | `rolloutCharacters`、`curriculum`、`evaluation` | 多角色轮转、按角色留出胜率逐级晋升进阶与角色自适应抽样配置。 |

### 训练面板、调试与检查点恢复

交互终端在 stderr 显示中文训练面板，历次训练和评估事件写入实验目录下的 `events.jsonl`。本地 Web 面板按偏移量增量直读 `events.jsonl`，浏览器通过 CDN 加载 ECharts。

```sh
uv run --project . --locked autospire dashboard --host 127.0.0.1 --port 7860
```

面板还可以用 `--dir` 指向单个实验或包含多个实验的目录。独立评估从实验的检查点目录读取最新完整检查点和训练配置，默认使用训练角色、进阶 0、每角色相同的 32 个留出种子和固定动作采样种子 0。六角色完整评估共 192 局。结果写入新目录的 `summary.json`、`events.jsonl` 和分角色评估证据，检查点与课程状态保持不变。

```sh
uv run --project . --locked autospire eval scene-l12-d256 --output held-out --count 32 --ascension 0 --character Ironclad --character Silent
```

#### 如何读取训练诊断

按提交事件的 `credit_mode` 区分两类批次。轮次事件和 `rollouts/attempt-*/metrics.json` 共用 `summary`。对比吞吐时按模式分别汇总决策数与墙钟时间。

- RLOO 保留 `rloo_group`，可比较同种子各局。GAE 的 `segments` 明细记录种子、局 ID、历史长度、片段长度、真实终局、预算耗尽和边界估值。
- GAE 的 `terminal_runs`、胜率和平均楼层只使用真实终局。没有终局时均值为空。`truncated_segments` 包括触及整局预算的非终局片段，后者另计 `budget_exhausted`。
- 只有 GAE 填充 `credit_diagnostics`，按战斗和非战斗记录归一化前的优势 RMS 和价值预测统计。`by_progress` 按决策前进度分桶。
- RLOO 的价值解释方差参照完整剩余回报。GAE 截断片段的参照含边界估值，不宜直接与整局解释方差比较。
- Colab 正式训练和续训用 `AUTOSPIRE_GPU_TELEMETRY=1` 启用 NVIDIA 采样。`summary.gpu` 覆盖上一次采样汇总至本轮提交之间的时间，首轮包含初始化。`gpu-summary.json` 汇总整个训练进程的样本。基准的 GPU 均值沿用其测量窗口。

`train --debug-validation` 会在同版轮次按训练批次重算完整动作的 logP 并与在线采样记录比较（默认容差 `0.005`）。正常训练在更新前验证归约目标、累积梯度和候选优化器状态的有限性。

训练在初始化、距上次保存满 10 分钟后的第一个完整轮次、评估触发课程晋升以及正常结束时原子发布检查点（`ExperimentLock` 独占锁 + 临时目录 `fsync` + `os.replace`），每个实验只保留最新一份 `round-N/`。按 `Ctrl+C` 或发送 `SIGINT` 会收尾当前更新、保存最近完整轮次并以状态码 `130` 退出。

检查点格式为 `autospire-checkpoint-v3`。自注意力的 `qkv_proj.weight` 与 Muon 动量均按 Q、K、V 顺序存为 `(3W, W)`，Newton–Schulz 迭代和缩放仍逐个方阵计算。CUDA BF16 训练从 FP32 主参数生成投影和共享／角色合并的 FFN 副本，更新成功后刷新。副本不写入检查点。历史交叉注意力保留独立投影。

`AUTOSPIRE_TRAINING_MEMORY_BUDGET_MIB` 优先于配置的 `trainingMemoryBudgetMiB`。训练根据显存预算分别规划历史、策略和 Critic 的分批，累积梯度后统一裁剪。GAE 在历史和 Critic 都可整批计算时可保留冻结预测的计算图，否则分两遍计算。RLOO 直接使用终局目标。

`checkpoint.json` 以明文记录模型结构、优化器类型与词表身份。续训时核对模型结构、优化器类型、实体词表与 Critic 招式词表一致性（`model.load_weights(..., strict=True)`），不匹配时直接指出具体差异字段；恢复从下一轮重新计算模式，沿用当前课程状态。未完成游戏不写入检查点，恢复后 GAE 从新种子开始。调整模型形状应使用新实验目录。使用 `--checkpoint-store <持久目录>` 时，每次本地发布后单向镜像 `round-N/` 到持久目录（保留最近 2 份有效目录，忽略 `.DS_Store` 等无关文件），新会话通过 `autospire resume <运行名> --checkpoint-store <持久目录>` 在新工作目录恢复。本地原地续训直接使用 `checkpoints/` 中的检查点及 `model.json`、`training.json`，无需复制权重。

若要管理多个跨机实验，可在子命令前指定 `--storage <根目录>`，为每个实验使用 `<根目录>/<实验名>/checkpoints/` 和独立的 `runs/`。Colab 启动器会自动传入 Drive 上的根目录。 [存储与跨机恢复](colab.md#持久化与跨机续训)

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
