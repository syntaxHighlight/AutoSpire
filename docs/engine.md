# 本地引擎

AutoSpire 默认使用进程内 Rust 模拟器 [`vendor/spire-sim`](../vendor/spire-sim)（STS2 **v0.114.0**，支持含愚者在内的 6 角色与 330 项真实怪物招式词表）作为高速训练与评估主线引擎，通过 `ctypes` 直接调用 `libspire_native.{dylib,so}`，零 `.NET 9` / `sts2.dll` 依赖。构建命令：

```sh
python3 vendor/spire-sim/tools/build_campaign.py
```

`engine.fork` 指向含已编译库和版本资料的模拟器目录，默认是 `vendor/spire-sim`。[`EngineSession.launch`](../src/autospire/engine/session.py) 与 `EnginePool` 均使用 [`RustEngineSession`](../src/autospire/engine/rust_session.py)。 [Colab 与跨机运行说明](colab.md) · [Rust 模拟器集成规格](../specs/rust-simulator-v0114-20261211.md)

## Rust 训练边界

[编译器](../src/autospire/engine/training_vocabulary.py) 合并原生注册表、公开模板、版本快照与[审核效果](../data/static/v114-mechanisms.json)。词表由采集器安装一次，会话共享同一份不可变分配。定义索引从 1 开始，0 供特权列未知定义占位。规则、字段变换、有效绑定、操作和角色进入检查点身份。仅切换设备、并发数或批宽可沿用同一词表。

[原生模块](../vendor/spire-sim/spire_native/src/training/) 直接推进 Campaign，将候选、版本、战斗牌堆、物品与特权事实交给训练编码器，生成稀疏记录、关系、候选和特权列。训练步不再构造 JSON 命令、整帧响应或分段帧。词表所需的动态公开字段、部分房间细节和强制事件保留原有值表示。诊断入口仍可单独获取公开帧。地图和牌组按模拟器版本缓存。[原生 Rollout](../vendor/spire-sim/spire_native/src/training/rollout.rs) 按并发上限批量开局，在 Rust 工作线程中执行动作、强制步骤和失败重试。每个槽位同时只借出一个决策，反馈绑定原生帧和槽位。Actor 将每次采样的候选序号和 logP 交回 Rust 核对。多选中的每次实质选择都产生一个独立训练步。`selection` 实体记录上下限、是否允许取消或结束、已选数等约束，`selected` 边保留已选实体及顺序。诊断和独立会话使用[采集池](../src/autospire/engine/native_pool.py)。

[原生帧](../src/autospire/engine/native_frame.py)按需暴露关系和动作。Rust 计算可见域、叶子折叠、归属、地图传播和边地址，给策略、后继监督和价值路径提供同源列。每个已发布帧持有派生的场景布局、编码和紧凑历史 CSR。只读 NumPy 数组通过数组接口借用原生列，按字节长度创建视图。这些分配都计入原生帧的主机内存预算，NumPy 切片通过底层缓冲区保留所属帧。

场景布局同时缓存动作路由和选行 CSR，结算后的下一次根决策复用这些列。场景边和动作路由使用 Rust 导出的只读连续 `int32` 列。Python 侧和原生扩展须同步更新。在线训练用 `RoundArena` 持有整轮帧。上轮提交后，Learner 线程可在下一轮采集期间释放 CPU 轨迹。最后一个借用视图释放后，后台线程回收整轮，队列最多额外容纳一轮。32 槽及以上分四路析构，`reclaim_stats` 记录从开始回收到所有分片释放完毕的耗时，不计排队。

[Slab 打包器](../src/autospire/engine/native_slab.py)将整数列和权重写入 PyTorch 分配的连续主机内存，CPU 使用普通主机内存。CUDA 按设备和 2 的幂容量复用锁页槽，传输对象和主机视图均已释放且最后一次异步拷贝的事件已完成才可覆盖。CUDA Graph 捕获与锁页分配、池内事件查询互斥。设备线程只绑定已准备好的列，Actor 的 CUDA 流优先级为 -1，Learner 为 0。

CUDA 原生训练按并发数预留 FP32 MinGRU 状态和读出，重试和终局时回收槽位。BF16 [Actor 整图](../src/autospire/torch_model/actor_graph.py)常规桶容量为 4、8、16、24、32、48、64 个根决策。密集批次超过常规列容量或单个决策超过 64 个候选动作时，按需启用 128 容量的图桶。该桶按整列 2,048 个动作位置预留单个决策的采样宽度，填充段也占用位置。整图实际请求数仍不超过 64，采样批宽受 `rolloutBatchSize` 限制。[运行时](../src/autospire/torch_model/recipe_runtime.py)为每桶分配的主机缓冲槽数为准备线程数加 2，最少 4 个。打包线程可在设备重放上一批时写下一批。图内使用定长 CSR、单层叶子折叠和最多三跳地图传播。超出容量或需要重建多步历史的批次通过同一状态池直接执行。多选与其他动作共用同一采样图。独立评估和 CPU 训练按局持有历史。

更新原生库后按上方命令重新构建。当前训练 ABI 和规则指纹已变化，旧检查点不能续训。强制步骤不占策略预算，超时或取消在步骤之间检查，失败的局不能作为终局。在线训练的组摘要和轮末指标由单个后台线程按顺序写入，提交事件可能早于文件可读，退出训练前排空。检查点仍同步落盘。

- `rolloutConcurrency` 限制并发局数。主机线程数由 [host_workers.py](../src/autospire/host_workers.py) 根据 CPU 预算分配，12 个逻辑 CPU 默认使用 8 个 Rust 推进线程、10 个结算线程和 2 个准备线程。可以通过 `AUTOSPIRE_RUST_WORKERS`、`AUTOSPIRE_SETTLE_WORKERS`、`AUTOSPIRE_PREPARE_WORKERS` 分别指定，Rust 推进线程数受池容量限制。
- Actor 默认在凑齐 48 个请求时尝试发批，仍受批宽、活跃局数、等待时限和工作量约束。设备重放期间若下一批尚未打包或就绪，调度器按队首截止时间唤醒。所有可用的活跃局到齐后直接发批。常驻 Actor 对已准备的地图请求按最大常规图桶每跳可容纳的边数折算最低工作量，避免集中旅行时地图列超限。主机可并行准备多个批次，设备最多同时重放两批。在线指标 `onlineRecipeBatching.resident_eager_batches` 统计使用常驻历史池但未重放整图的批次，包含未进入图缓存的容量超限批次。
- `AUTOSPIRE_RUST_FRAME_MIB` 默认为 `min(8192, max(2048, 物理内存/4))` MiB（按宿主物理内存自适应，大内存主机上限 8 GiB），按池估算已发布帧、共享静态列、强制事件及在线派生列的保留分配。新帧超限最多等一秒，受请求超时和取消约束。已发布帧追加布局、编码和历史时若预算不足直接失败，避免等待本轮自身释放。该值不限制整个进程、模拟器实例、临时打包或显存。设备批量仍受 `rolloutBatchWorkLimit` 和训练内存计划约束。
- 冻结基准读取 `native_pool`，在线逐轮读取 `actor.native_pool_cumulative`。在线每轮独立建池，累计值覆盖本轮。`peak_jobs` 是提交到取回期间的作业峰值，Actor 的 `peak_ready_requests` 是等待采样的请求峰值。对照命令和测量限制见[采集池报告](../reports/native-collection-pool-20261213.md)。

开启 `--debug-validation` 后，诊断摘要的 `native_recipe_advance_ms` 包括规则推进和公开帧生成，`native_recipe_encode_ms` 包括训练编码与连续性。两者已包含在 `native_recipe_ffi_ms` 中。`native_response_bytes` 是列长度之和。并发累计服务时间可重叠。详见[验收报告](../reports/training-batch-validation-20261212.md)。

## 轻量原版 DLL 对拍工具（Oracle）

原 C# 引擎 [`vendor/sts2-cli`](../vendor/sts2-cli) 仅作为本地轻量 Oracle 保留，用于目录导出与同种子规则对拍（不再作为高速训练并发主线或 Colab 依赖）。原生游戏版本为 Steam public-beta build `24724944`（`v0.111.0+41cef1ea`），`vendor/sts2-cli/lib/` 存放隔离的原版游戏 DLL 副本。

### C# 构建与执行（仅本地对拍需要）

新环境需要 .NET 9 SDK 和固定版本的游戏文件。运行 `vendor/sts2-cli/setup.sh /path/to/game/data` 将原版 `sts2.dll` 及其依赖复制到 `vendor/sts2-cli/lib/`。可将 `9.0.20` 运行时安装到项目内（`--runtime dotnet --version 9.0.20 --install-dir "$PWD/.local/runtime/dotnet" --no-path`），也可在下方检查命令中直接指定已安装的 `dotnet` 运行时。

从主仓库根目录执行构建：

```sh
engine="$PWD/vendor/sts2-cli"
export DOTNET_CLI_HOME="$PWD/.local/runtime/dotnet-home"
export NUGET_PACKAGES="$PWD/.local/cache/nuget"

dotnet build -c Release "$engine/src/Sts2Headless/Sts2Headless.csproj"
```

C# 对拍引擎采用 Protobuf 协议，独立检查程序可传入 `--protobuf --public-decisions` 启动。stdin 命令使用 `google.protobuf.Struct`，stdout 回复使用 `PublicReply`（控制面 `control` 与在线配方 `recipe`，另可携带 `critic_inputs`）。双向帧均以 varint32 为长度前缀，消息体上限为 64 MiB。 [传输契约](../specs/scene-action-schema-20261117/protobuf.md) · [配方契约](../specs/rust-training-batches-20261212.md)

## 实际运行的游戏程序集与计时

新安装直接复制 Steam 原版 `sts2.dll` 至 `vendor/sts2-cli/lib/sts2.dll`。原版的回合等待保留父动作出队、回合末效果和死亡发生的次序，由 [GameLibrary.cs](../vendor/sts2-cli/src/Sts2Headless/Runtime/GameLibrary.cs) 解析加载，地图路径剪枝优化由 [MapPruning.cs](../vendor/sts2-cli/src/Sts2Headless/Headless/Compatibility/MapPruning.cs) 在 macOS 与 Linux 统一安装。

设置 `AUTOSPIRE_COMMAND_TIMING=1` 后，CLI 在 stderr 为每次命令记录分段墙钟，覆盖等待原生队列、基础展示、地图生成、自动推进与输入等待。 [分项及实测](../issues/schema-015.md#协议线程的等待与基础展示)

## 开局与精确 RNG

训练使用 `standard_unlocked` 和精确 RNG 模式 `exact`（实现身份 `native_v1`）。每局按种子从全解锁幕池选择首幕。独立会话在 `StartedRecipeRun.effective` 返回实际种子、角色、进阶、幕池和 RNG 模式。每次开局或提交一个动作只产生一个[结算后继](../src/autospire/recipe_wire.py)。 [RNG 架构决定](adr/0007-engine-rng-modes.md)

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

C# 对拍引擎声明 `ready.run_reuse_version=2`、`ready.automatic_advance_version=2` 与 `ready.run_progress_scope="per_run_v1"`。对拍端可在已知命令边界通过 `start_run` 的 `reuse_process:true` 请求复用进程。训练和评估直接调用 Rust，会话与批采集共享[原生帧解码](../src/autospire/engine/native_frame.py)，均无 C# 暖启或冷开重试。

## 同步 RLOO 与 GAE 训练

训练和评估[仅维护 CUDA 与 CPU](adr/0012-rust-training-batches.md#设备支持)。不设置 `AUTOSPIRE_DEVICE` 时优先使用 CUDA，CUDA 不可用时使用 CPU。显式设备名由 PyTorch 解析，例如 `cpu`、`cuda` 或 `cuda:1`。

主线在线采样和训练重算共用 Rust 生成的数值记录。模型在启动时绑定原生定义目录和配方词表（`install_recipe_vocabulary` 一次握手确认），并按 `trainingSeed` 初始化第 0 轮检查点。每轮用一个冻结版本采样，收齐后根据整批统计量分批累积梯度，最多推进一次优化器。训练落盘轮次指标、事件流与检查点。 [当前配方契约](../specs/rust-training-batches-20261212.md)

`autospire model-info` 只读显示模型面板，包括精度、模型结构及各模块的参数量和占比。添加 `--vocabulary-from <检查点目录>` 可从权重文件头读取词表大小，计算完整参数量。未提供词表时，面板只统计形状已知的参数。

默认模型 [scene-l12-d256](../configs/models/scene-l12-d256.yaml) 的策略主干有 12 层，宽度 256，8 个注意力头。前六层共享，后六层的前馈网络各有宽度 224 的共享分支和宽度 448 的角色分支。六个角色各有一套专家，每个样本只激活对应角色。独立后继块、2 层 MinGRU 和 4 层 Critic 均单独计数。按当前 4,909 行实体词表和 330 项敌招词表计算，训练模型共 27,026,324 个参数，单角色激活 16,669,844 个。

`autospire preview` 从 YAML 或 JSON 导出 Netron 可读的模块结构图，默认保存到 `.local/previews/<模型名>-training.netron`。用 `--view sampling` 查看在线采样路径，加 `--extra preview` 和 `--open` 在浏览器打开本机 Netron，导出无需启动引擎或加载模型权重。 [Netron](https://github.com/lutzroeder/netron)

```sh
uv run --project . --locked --extra preview autospire preview --open
```

`autospire train` 接收实验名或目录，可加 `--model`、`--training`、`--debug-validation` 和 `--checkpoint-store`。默认使用六角色配置。新训拒绝覆盖已有检查点。续训用 `autospire resume <实验名>`，加载保存的模型和训练配置，不再传入 `--model` 或 `--training`。

```sh
uv run --project . --locked autospire train scene-l12-d256
```

[六角色模板](../configs/training/rloo-all-characters.yaml)每轮采 32 组，每组 4 局。组内共享初始种子、角色和进阶，各局使用独立动作随机流。每 128 轮对六个角色分别用相同的 64 个留出种子做贪心评估。启用 `roleSampling` 时按学习进度和距上次分配的间隔抽样，关闭时按组序号轮换角色。[Route B 规格](../specs/unified-architecture-route-b-20261218.md)

每组至少两局合格才参与策略更新。组内明细保存在 `rollouts/attempt-*/group-*/summary.json`。耗尽 `decisionBudget` 的局计入 `budget_exhausted`，不参与组内对照。已有可靠后继证据的辅助轨迹仍可训练独立后继头。

- 局外 RLOO 优势为本局终局进度减去同组其余合格局的均分。平局时局外优势为零，战斗步仍参与策略训练。
- 战斗 GAE 使用当前进度与冻结 Critic 剩余进度之和。相邻决策的预测总进度差只在同场战斗内向前递推。战斗末步使用紧邻战后决策的预测，真实终局使用最终分数。
- 战斗和局外优势分别按 RMS 归一化。两阶段都有选择时，`balancedByPhase` 给各阶段的策略损失各分配一半权重。Critic 用所有合格步的真实剩余进度 `clip(终局分数 - 当前进度, 0, 1)` 作为 MC 目标。

Python 配方场景主干在注意力和 SwiGLU 前馈各自的残差分支前应用 RMSNorm，末层残差后再应用一次 RMSNorm。CUDA BF16 模式下，层间残差、按需读出层、场景及 EMA 教师、历史、动作和价值头的重型投影采用 BF16。RMSNorm 和注意力内部累加、主干最终输出、最终 logits、HL-Gauss、损失和 PCGrad 归约保留 FP32。MinGRU 的投影和层间序列采用 BF16，递推和反向累加使用 FP32，带梯度的扫描保留未舍入前态。主参数与优化器状态保持 FP32。每次设备调用把多个场景的有效 token 连续打包，由 `int32` 偏移标记场景边界并隔离注意力。 [模型实现](../src/autospire/torch_model/recipe_policy.py) · [注意力实现](../src/kernels/torch_scene_attention.py) · [现行架构决定](adr/0013-unified-route-b.md)

战斗场景保留活牌堆、敌人、能力、药水、遗物、充能球与宠物。默认隐藏 `map_nodes`、永久 `deck` 和 `run_memory`，但保留动作引用所需的行。目标预览仅供打分。地图旅行场景保留全部可达的 `map_nodes`。其他非战斗场景保留永久 `deck`，用 `noncombatMapDepth` 控制前方可达地图节点的深度，默认为 2，设为 0 时隐藏。

`effect`、`intent`、`parameter` 和 `previous_intent` 四类叶子只折叠一层。归属关系使用共享的局部标签，地图沿可见的 `map_child` 边双向传播。动作按操作、行引用和标量编码，读取主干归一化输出 `H` 与单个 `scene_summary` 槽，经两层 SwiGLU 交互头评分。归一化时单独保留一个最大项，用 `log1p` 计算其余项的贡献。采样使用 FP64 累计分布，避免强偏好下的尾部候选因舍入而丢失。

后继段使用主干外独立薄块（如 `"[A-L] | M"`，竖线两侧不可复用同一字母块）及独立 `successor_norm`/`successor_out`，在主干出口经非对称 PCGrad + `differenceGradCap` 平衡辅助梯度。 [架构决定](adr/0013-unified-route-b.md)

### 特权 Critic 与主要配置

启用角色专家时，Critic 把角色嵌入加到价值查询。它读取公开摘要、可见实体、历史和特权列（真实抽牌序列、遭遇前缀、敌招与合法问号房预览），通过 HL-Gauss 分类分布预测剩余进度。特权列不进入策略。抽牌保留真实升级等级，已知空牌堆与未知状态分开编码。普通和精英遭遇各取本幕将要抽取的前缀。下一招和眩晕后的确定招式在隔离的随机状态中推演，无法确定时留空。问号房只预览当前合法的标准地图选项。

在线采样将行为策略的摘要和可见实体按 BF16 写入[单轮缓冲](../src/autospire/torch_model/visible_round.py)。Learner 按历史长度规划 cohort，用冻结权重、缓存的可见行和因果历史估值。整轮优势和尺度就绪后释放缓冲，再跨 cohort 按角色合批。每批主干输出同时用于动作、价值和可选后继监督。每个联合微批次内，后继梯度只相对策略梯度做非对称 PCGrad 和限幅，随后合并缩放后的 Critic 梯度。Critic 头自身梯度保持原尺度。单组 PCGrad 直接使用元素数，多组在前向准备分段边界。策略和价值梯度的内积及平方范数与后继投影统计共享一次扫描。

后继梯度与有效策略梯度内积为负时，先移除平行分量，再做一次正交化，避免两者量级相差很大时舍入残差占满限额。按各坐标 FP32 舍入精度判断整组投影是否可分辨，独立坐标上的微小正交信号仍参与限幅。策略决策数中，只有实际 FP32 优势乘以阶段权重非零，或该阶段熵系数非零的决策，才计入 `policy_objective_decision_count`。

历史图按实测工作区估价。在有校准样本且没有分配压力时，最多使用总预算的五分之一，同时预留必要阶段和最大单例的空间。未保留的历史按原批次重算。L4 上 256 宽、32 维注意力头的 BF16 训练以 28,672 行为目标，按完整场景切块，短尾并入末块。连续输入且中间宽度为 672 的 FFN 在最多 35,840 行时融合输入投影与 SwiGLU，同时融合输出投影的输入梯度、SwiGLU 反向和偏置分块求和。

| 配置位置 | 字段 | 默认值与含义 |
| --- | --- | --- |
| 模型 | `sceneLayers` | 场景层执行顺序，如 `"[A-L] \| M"`。左侧为主干，右侧为独立薄后继块，两侧不可共享字母。 |
| 模型 | `noncombatMapDepth` | 非战斗场景保留的前方可达地图跳数，默认 `2`，`0` 表示隐藏。 |
| 模型 | `logitSoftcap` | 默认关闭。设为正数 $C$ 后在单步动作打分 `log_softmax` 前施加 $C\tanh(z/C)$，采样与训练对称生效。 |
| 模型 | `embeddingWidth`、`embeddingPrecision` | 词表宽度与加权聚合精度默认跟随场景，输出使用 RMSNorm。 |
| 模型 | `historySlots`、`historyLayers`、`historyWidth`、`historyHeads` | 各历史槽独立递推，共享 MinGRU 权重，出口经 `RMSNorm + Linear` 投影到场景宽度。 |
| 模型 `critic` | `layers`、`bins`、`hlGaussSigmaRatio`、`readoutHiddenWidth`、`readoutLayers` | 默认 4 层、51 桶，高斯标准差为桶宽的 1.25 倍。六角色模板读出用 2 个隐藏层。 |
| 训练 | `groupsPerRound`、`groupSize`、`rolloutConcurrency` | 开局数、每组局数、采样并发上限。 |
| 训练 | `rolloutBatchSize`、`rolloutBatchWorkLimit`、`rolloutBatchWaitMilliseconds` | 就绪决策的目标批宽、工作量上限和凑批等待上限。六角色配置为 4 ms。满批阈值为 48 时，原可达到阈值的批次在剩余生产者少于 48 后最多等 2 ms，全部就绪则立即打包。 |
| 训练 | `trainingMemoryBudgetMiB` | 联合更新的设备活跃内存估算上限（CUDA 默认取设备总显存的 85%，CPU 默认 12288 MiB）。 |
| 训练 | `optimizer`、`learningRate`、`weightDecay` | 统一使用 Moonlight Muon + 伴随 AdamW，共用基础学习率、解耦权重衰减（默认 0.01）与学习率调度。六角色模板预热 32 次更新，余弦衰减至基础学习率的 10%。 |
| 训练 | `maxGradNorm`、`criticMaxGradNorm`、`criticTrunkGradScale` | Actor、主干、历史与后继共用上限 3.0，Critic 头独立上限 1.5。价值梯度传给主干时默认乘以 0.5。 |
| 训练 | `criticLearningRateMultiplier` | Critic 参数相对基础学习率的倍率，省略时为 1，六角色模板设为 2。 |
| 训练 | `policyReduction`、`advantageNormFloor`、`combatEntropyWeight`、`betweenCombatEntropyWeight` | 策略损失规约（默认 `balancedByPhase`）、按阶段保底 RMS 优势缩放下限与分域精确熵权重。 |
| 训练 | `criticValueWeight`、`criticValueReduction` | HL-Gauss 价值交叉熵权重（省略时为 0.5，六角色模板设为 1.0）与价值规约（默认 `balancedByPhase`）。 |
| 训练 | `combatLambda` | 每场战斗内的 GAE 递推系数，默认 0.95。 |
| 训练 | `differenceWeight`、`differenceGradCap`、`sceneEncoderEmaDecay` | 后继预测损失权重（六角色模板为 1.0，设为 0 关闭）、主干出口非对称 PCGrad 截断上限（0.2）与目标编码器 EMA 衰减率（0.98）。 |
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

轮次事件和 `rollouts/attempt-*/metrics.json` 共用 `summary`。按提交决策总数与提交间隔总和计算吞吐。

- `rloo_group` 记录同种子组的局数、胜场、楼层和进度。整轮批处理统计在 `metrics.json` 的 `onlineRecipeBatching` 中查看。
- 面板按轮次和角色合并 `rloo_evaluation_restored` 与 `rloo_evaluation`。通关率按已确认的终局数加权，楼层、进度和首领胜场按有分数的局数加权。
- `credit_diagnostics` 按战斗和局外记录归一化前的 `advantage_rms` 和价值预测统计。`by_progress` 按决策前进度分桶，解释方差参照整局 MC 目标。
- `critic_visible` 记录保存、复用与对拍行数。`critic_trunk_grad_cos` 和 `critic_trunk_grad_ratio` 比较主干出口处缩放后的价值梯度与策略梯度。两组梯度的裁剪前范数及裁剪系数分别见 `actor_gradient_norm`、`actor_gradient_clip_scale` 和 `critic_gradient_norm`、`critic_gradient_clip_scale`。
- Colab 或镜像设置 `AUTOSPIRE_REVISION` 且训练设备为 CUDA 时，默认按设备 UUID 采样。自动监控无法启动时会告警并继续训练。`AUTOSPIRE_GPU_TELEMETRY=0` 关闭采样，设为 1 时要求监控可用。`summary.gpu` 覆盖上一次汇总至本轮提交的时间，首轮包含初始化。`gpu-summary.json` 汇总整个训练进程的样本。基准单独采样，只比较测量窗口一致的结果。

`train --debug-validation` 会在同版轮次按训练批次重算每个单步动作的 logP 并与在线采样记录比较（六角色模板容差为 `0.005`），并记录 `max_behavior_log_probability_error` 与 `selection_action_counts`。所有训练都检查归约目标、累积梯度及更新后的参数和优化器状态是否有限。只有调试模式在优化器步前复制参数和优化器状态用于内存回滚。正常训练若更新失败会中止，不发布该轮，续训须使用最近的有效检查点。

[在线训练](../src/autospire/training/online.py)由 Learner 线程执行整轮更新，[发布器](../src/autospire/training/publication.py)记录本地保存和镜像确认。初始化、距上次保存满 10 分钟后的第一个完整轮次、评估触发课程晋升以及正常结束时发布检查点。新轮在 `ExperimentLock` 下先写临时目录，完成 `fsync` 后原子发布。已发布的同轮同策略只替换 `checkpoint.json`，保留模型与优化器张量。本地只保留最新一份完整的 `round-N/`。

按 `Ctrl+C` 或发送 `SIGINT` 会等待在途更新、保存最近完整轮次并以状态码 130 退出。镜像上次因限流未确认时，用已保存的文件补传。S3 跳过第 0 轮随机权重。镜像遇到缺件轮次时回退到上一完整版本，重新同步缺件轮次前先撤下已失效的清单，新清单最后发布。

[训练内与独立评估](../src/autospire/training/evaluate.py)共用角色调度。训练在评估失败或被中断时保存已提交策略，保留上次完整的 `evaluated_round`。本轮完成的角色摘要随 `evaluation_receipts` 写入清单，无需复制轨迹。原目录或镜像恢复时，按策略、轮次、角色、进阶、随机数实现及留出种子、采样设置与决策预算核对，只补齐缺失目标。整轮评估完成后推进评估轮次与课程，并清除临时摘要。独立评估始终写入自己的输出目录。

检查点格式为 `autospire-checkpoint-v3`。自注意力的 `qkv_proj.weight` 与 Muon 动量均按 Q、K、V 顺序存为 `(3W, W)`，Newton–Schulz 迭代和缩放仍逐个方阵计算。CUDA BF16 训练从 FP32 主参数生成投影和共享／角色合并的 FFN 副本，更新成功后刷新。副本不写入检查点。历史交叉注意力保留独立投影。

`AUTOSPIRE_TRAINING_MEMORY_BUDGET_MIB` 优先于配置的 `trainingMemoryBudgetMiB`。训练按预算规划历史、冻结估值和联合前反向，联合批次同时计入主干、各头和候选动作的激活内存。CPU 历史池按最长序列估算填充后的 FP32 K/V。预算用于选择分批切点，实际进程峰值还受临时分配和缓存影响。整轮累积完毕后分别裁剪两组梯度。

`checkpoint.json` 以明文记录模型结构、优化器类型与词表身份。续训时核对模型结构、优化器类型、实体词表与 Critic 招式词表一致性（`model.load_weights(..., strict=True)`），不匹配时直接指出具体差异字段。在写入恢复状态和裁剪旧轮之前，还会核对全局 `optimizer.step` 与清单的更新次数、主权重、完整的后继 EMA、AdamW 的两个矩和局部步数、Muon 动量及各张量的形状、类型和数值有效性。浮点张量必须有限，AdamW 二阶矩还必须非负。局部步数可以小于全局步数。专家模型按角色名排序保存 `optimizer.active_experts`，未激活的专家可以没有槽。原生规则指纹、动作参数和检查点状态均有变更，旧实验不迁移。

补齐到期评估后从下一轮开始采集，沿用课程、优化器和后继 EMA 状态。调整模型形状应使用新实验目录。使用 `--checkpoint-store <持久目录>` 时，每次本地发布后单向镜像 `round-N/` 到持久目录（保留最近 2 份有效目录，忽略 `.DS_Store` 等无关文件），新会话通过 `autospire resume <运行名> --checkpoint-store <持久目录>` 在新工作目录恢复。本地原地续训直接使用 `checkpoints/` 中的检查点及 `model.json`、`training.json`，无需复制权重。

若要管理多个跨机实验，可在子命令前指定 `--storage <根目录>`，为每个实验使用 `<根目录>/<实验名>/checkpoints/` 和独立的 `runs/`。Colab 启动器会自动传入 Drive 上的根目录。 [存储与跨机恢复](colab.md#持久化与跨机续训)

离线校验批次切点可运行 `uv run --project . --locked --group planning-oracle python -m pytest -q tests/autospire/test_batch_planning_z3.py`。

## 自动推进与原生进度

Rust 按局核对决策修订和合法候选。每次 `SELECT_ONE`、`FINISH_SELECTION` 或 `CANCEL` 都是独立原生命令。非终局只有一个候选时自动推进，包括选满后唯一的确认动作。存在多个候选时发布新决策并独立采样。每个实质决策计入 `decisionBudget`，动作与强制结算后的公开变化共同推进 MinGRU 历史。

Rust 在强制链中逐步检查超时和取消，每个实质动作只返回一个已结算的后继。种子与预算按实质动作推进。引擎依据区间内持续可见的原生证据生成连续性和移除记录，按前后公开帧提供观测变化。只有确认原生胜负的终局提供完整回报。

取消整轮采集时，Python 停止接收新任务和反馈，调用 `training_rollout_stop` 唤醒等待首个结果的线程。借用的帧描述符归还后关闭原生池，等待在途结算和 Actor 回调完成，再清理各局历史与槽位。更新 Python 采集器时须同步重建包含该入口的原生库。

训练进度分别累计每幕实际进入的新地图节点和原生 Boss 胜场。首个决策前已进入的 Neow 不计楼层，后续实际旅行包括进入后两幕的起点。战斗胜利本身不增加楼层。A10 第三幕两次 Boss 胜利各计一次，击败第一位后再战败仍保留第一次胜场。一次策略动作含自动结算时，各步的里程碑都归到该动作。进度得分为各幕 `幕次 × (楼层数 + 10 × Boss 胜场)` 之和除以 191。

C# 对拍使用 `recipe_route` 并按协议请求自动续行。`RecipeReply.successors` 依次记录显式动作与已确认的续行后继，附带分幕 `execution_progress`。多段回执仅用于独立 C# 对拍。 [原生推进](../vendor/sts2-cli/src/Sts2Headless/AutoSpireAutomaticAdvance.cs) · [原生进度](../vendor/sts2-cli/src/Sts2Headless/AutoSpireProgress.cs)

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

回到主仓根目录，使用已构建的 Rust 扩展核对会话、采集池和整轮调度。

```sh
uv run --project . --locked python -m pytest -q tests/autospire/test_rust_engine.py tests/autospire/test_native_pool.py tests/autospire/test_native_rollout.py tests/autospire/test_recipe_collection.py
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
