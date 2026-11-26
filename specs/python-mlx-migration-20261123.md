# AutoSpire 全量迁移到 Python MLX

已确认 · 2026-11-23 · 实施中

## 1. 目标与范围

将 AutoSpire 从接收原生决策到提交训练更新的整条正式链路迁到 CPython 3.14t 和 Python MLX。Python 直接管理 C# 引擎进程和 Protobuf 会话，在同一 Python 进程中提供投影、采集、策略和 MLX 训练。优先用成熟框架和标准库承接通用能力，把项目自维护代码集中到游戏语义、训练目标和已证实的性能缺口。通过替代和验收后，仓库只保有一套活动的 AutoSpire 采集及训练实现。

| 范围 | 迁移结果 |
| --- | --- |
| 命令与配置 | Python 提供 `inspect-frame`、`collect`、`train-step`、`train`、`profile-grpo` 的对应能力。仓库现用的模型和训练配置全部可经现行入口使用，配置变化同步更新所有调用者。 |
| 引擎与采集 | 直接消费现行 C# 协议，承接会话与复用、场景与动作、策略历史、诊断采集、归档和受信回放、整组训练资格及有界内存轨迹。 |
| 模型与训练 | 承接记录嵌入、场景主干和动作/差分读出、Transformer 与 GRU 历史、增量策略、批调度、固定轨迹训练、在线 GRPO、评估、剖析和恢复。 |
| 收尾 | 移除 Swift 实现、SwiftPM 构建接线和已替代的 Node 采集/模型桥。迁走仍用的 Metal 源码和只由旧用例覆盖的有效断言，更新现行文档、项目验证入口及工单引用。 |
| 原生边界与资料 | C# 继续拥有游戏规则、合法动作和执行回执。Metal 内核继续由 MLX 执行。保留有出处的历史样本、实验结果、历史任务和原生审计证据。 |

这次迁移以现行游戏语义、协议和训练目标为基线。激活检查点、更改 GRPO 目标、此前未采纳的训练包流水线、备选领域消息协议、其他硬件后端属于独立改动。切换时只维护主线现行契约，既有 Swift 检查点的生产续训沿用项目默认兼容规则。固定回放所需的参考权重和轨迹可通过受控测试物料交接。 [现行项目规则](../AGENTS.md) · [现行用户入口](../docs/engine.md#在线策略与采集) · [拟议 ADR](../docs/adr/0006-csharp-engine-python-mlx.md)

## 2. 使用场景

| 编号 | 场景 | 验收 |
| --- | --- | --- |
| S1 | 开发者检查原生决策帧，以诊断策略采集实局，并从受信归档选择合格局做固定回放。 | A1、A2、A3、A5 |
| S2 | 模型开发者用相同观测、动作和权重运行推理、数值检查、单步训练和整组更新剖析。 | A1、A4、A6 |
| S3 | 训练者用示例配置启动在线 GRPO，查看资格与吞吐，运行留出评估，或在失败和中断后恢复。 | A2、A5、A6、A7、A8、A9 |
| S4 | 维护者切换正式入口，清除旧运行接线，在无旧工具链的新环境运行并追溯历史证据。 | A1、A9、A10 |

## 3. 行为契约

### B0. Python 3.14t 和成熟组件

- 正式环境使用 free-threaded CPython 3.14t，首个基线用已验证的 `3.14.10t`。环境、程序入口和验收均核对 `Py_GIL_DISABLED` 构建标志及 `sys._is_gil_enabled()`。在自然启动环境下导入实际依赖及执行代表性工作后，GIL 保持关闭。锁定可重建的环境与发行物，优先使用现成 wheel。每条可变引擎会话和模型/设备状态有明确所有者，CPU 工作者以有界队列交接数据，防止对共享缓冲或模型参数的无保护写入。 [CPython free-threading](https://docs.python.org/3.14/howto/free-threading-python.html)
- 按下表优先采用成熟接口。实施记录采用项及实际替代的旧代码。需要自写的部分记录现行契约缺口，涉及性能时附固定输入或整轮实测依据。新增依赖进入 3.14t 导入与 GIL 验证，并核对其维护成本。

| 用途 | 优先评估并复用 |
| --- | --- |
| 工程、命令与测试 | 借鉴旧版 uv、Hatchling 和 pytest 的最小配置。命令入口可用 `argparse`，包数据用 `importlib.resources`。按现行用途确定依赖和锁文件，旧依赖逐项按需求重选。 |
| 进程与并发 | 用 `asyncio` 的二进制子进程 I/O、任务取消和有界队列，CPU 工作使用 `concurrent.futures` 等标准接口。需要按字节预算、按完成顺序合批或绑定租约时，由项目层补齐对应约束。 [子进程 API](https://docs.python.org/3.14/library/asyncio-subprocess.html) · [执行器 API](https://docs.python.org/3.14/library/concurrent.futures.html) |
| 传输、归档与身份 | 首选官方 `google.protobuf.Struct`，项目层负责现行分帧、身份及回执契约。归档用二进制流与 `hashlib`，JCS 优先验证 `rfc8785` 等成熟实现。覆盖现行双精度整数边界、负零、指数表示和 UTF-16 键序。 [JCS 候选实现](https://github.com/trailofbits/rfc8785.py/blob/main/src/rfc8785/_impl.py) |
| 模型、优化器与持久化 | 优先用 NumPy 和 MLX 公共 `core`、`nn`、自动微分、Adam、AdamW、Muon、`MultiOptimizer` 及 SafeTensors 接口。用固定权重复核现行 BF16/FP32 边界、参数路由、单步更新和恢复。保留有实测价值的 Metal 路径、整局目标和原子发布语义。 [MLX 优化器](https://ml-explore.github.io/mlx/build/html/python/optimizers/common_optimizers.html) · [状态存取](https://ml-explore.github.io/mlx/build/html/python/optimizers.html) |

完整训练框架的适配成本也纳入比较。TRL 的 GRPO 入口面向 PyTorch 语言模型生成，MLX LM 的常规训练入口面向语言模型微调。两者都需要另接原生引擎、合法完整动作概率、整局分组与差分监督。本草案优先复用 MLX 的训练原语，并保留承载这部分游戏语义的项目逻辑。 [TRL GRPO](https://huggingface.co/docs/trl/grpo_trainer) · [MLX LM 训练入口](https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/LORA.md)

### B1. 原生协议与会话

- Python 直接启动现行 C# 引擎，沿用 `--protobuf` 的双向无符号 varint32 长度前缀与 `google.protobuf.Struct` 信封。保留 64 MiB 帧体上限、数值和 UTF-8 语义、原生诊断与命令相关性，初始化时校验加载程序集、发布配置、定义目录及档案来源。现行协议与真实样本优先于迁移前的 JSONL 文档。 [传输契约](scene-action-schema-20261117/protobuf.md) · [C# 进程复用](grpo-engine-lifecycle-20261122.md)
- 各引擎一次只执行一条命令。保留种子、角色、进阶、开局模式、档案隔离、决策修订、便于归因的阶段计时及由原生完成的强制结算。运行超时、取消、短帧、进程退出和未知结果时保留对应槽及原生阶段信息，及时退役进程。只有明确证明 `start_attempted:false` 的复用不可用结果允许同槽冷开一次。已提交且结果未知的动作或开局必须止于原槽。 [会话测试基线](../swift/Tests/AutoSpireBridgeTests/SessionTests.swift) · [引擎文档](../docs/engine.md#在线策略与采集)

### B2. 投影、动作和历史

- `inspect-frame` 和在线链路共用现行原生帧解释及场景 schema。保留人读视图及去展示文本的模型投影，公开定义、可见结构值、缺席掩码、实体与动作角色按现行语义解释。区分定义身份、卡牌分组与决策内实例引用。定义目录和机制标签在开局前核验并绑定模型词表。复用结构差分和记录布局能力，分别保存缺席与显式值。 [场景 schema](scene-action-schema-20261117/schema.md) · [结构差分](../swift/Sources/AutoSpireCore/StructuralDiff.swift) · [词表和场景输入](scene-policy-20261120.md)
- 完整游戏动作可由多个 token 生成，根和每个合法后继在该前缀下归一，输出完整动作对数概率。覆盖有限动作、有序选择、集合选择、取消、零步自动推进及强制结算。历史只追加已执行完整动作和实际后继的观测差分。预测差分以前向已选动作作为条件，其训练标签服从既有覆盖和来源规则。 [因果历史](../docs/adr/0003-action-before-difference.md) · [关系和动作读出](scene-relations-and-action-readouts-20261121.md)

### B3. 采集、核验和证据保存

- 诊断 `collect` 保留种子/通道/预算入口和能冷读的权威档案。读取使用独立受信的组清单摘要与所选 `run_id`，校验真实前缀字节、资产和目录身份、前后修订、动作回执、原生终局、胜败与分幕进度。可区分中断、弃局、截断、未知进度和未知引擎结果。跨语言对照保留原槽身份和真实样本来源。 [归档与资格说明](../docs/engine.md#从完整局读出胜败和按幕进度) · [资格依据](scene-action-schema-20261117/reference.md#grpo-采样组)
- 内容身份按现行 JCS 规则校验，包括 Unicode 键排序和数值边界。归档前缀摘要使用实际 JSONL 字节与行尾 LF。生产验收使用 Python 入口生成的现行诊断归档。固定跨语言对照可把现有轨迹和权重作为测试物料交接，保留原始证据及映射依据。 [规范序列化](../swift/Sources/AutoSpireCore/CanonicalJSON.swift) · [受信回放校验](../swift/Sources/AutoSpireModelCLI/Train.swift)
- 在线训练和定期评估使用当前实现的有界内存证据路径。每局完成后可以交回进程，同时验真及准备训练列，整轮写组摘要、诊断和检查点。诊断归档是显式入口。单局只正常执行一次，采集时留足验收证据，重复全量读回须遵守项目数据管线规则。 [当前训练收集实现](../swift/Sources/AutoSpireBridge/OnlineCollector.swift) · [流水线语义](grpo-cpu-gpu-pipeline-20261122.md)

### B4. MLX 模型、训练与调度

- 保留现行 FP32/BF16、Transformer/GRU、共享场景主干、分离的策略/差分视图、合法前缀解码、关系边偏置及梯度、定义/记录嵌入。将原生 Metal 资源移入去 Swift 后仍能安装和执行的 Python 包位置。CPU 准备同型列、索引、掩码和关系边，设备包按就绪请求和工作量调度，冻结策略历史缓存按策略和局隔离并可从真实历史重建。数值对照区分 CPU 输入、GPU 前反向和设备读回。 [Python 内核入口](../src/kernels/mlx_scene_attention.py) · [现行模型配置](../configs/models/) · [历史与设备包](../reports/grpo-gru-muon-20261122.md)
- `train-step` 在已经核验的局上执行当前诊断更新并比较批量与逐步完整动作 logP。`profile-grpo` 读取可信固定样本和匹配的冻结权重，能够分别对照历史策略、设备批、优化器和同步内存。训练芯片后端以当前有实测的 Apple Silicon / Metal 为验收环境。同步诊断和正式吞吐分别计量。 [现行诊断入口](../swift/Sources/AutoSpireModelCLI/Train.swift) · [固定输入剖析](../swift/Sources/AutoSpireModelCLI/GRPOBenchmark.swift)
- 每轮从已提交权重冻结行为策略，完整组使用同一开局和每槽独立策略随机流，并保留计划、原槽、决策修订与训练输入绑定。完整组按 `remaining-progress-v1` 算优势，组内同分时为零。合格完整局在现行条件下可贡献差分辅助监督，策略项、差分项与可选的初始检查点 KL 分别按各自分母归约。保留 Adam 和 Muon/AdamW 参数路由与训练状态、FP32 梯度累加及每 epoch 一次优化器更新，分块保留完整因果梯度。审计失败、梯度非有限或轨迹预算用尽时中止受影响轮次，保留诊断和最新可恢复检查点。 [现行 GRPO 更新](../swift/Sources/AutoSpireModel/GRPOTraining.swift) · [原生奖励/分组](scene-action-schema-20261117/reference.md#grpo-采样组)
- 保留引擎、就绪请求、CPU 准备、轨迹、历史与主机列缓存、训练设备包和 MLX 内存的有界调度语义。评估从已提交权重运行并具备独立诊断。恢复只消费最近已完整提交的检查点，校验模型/目录/策略及优化器身份，沿原采样计划重采未提交轮次并使用新诊断位置。实验目录互斥，检查点完整发布且不得覆盖已提交轮次，发布失败仍可读取上一次已提交状态。 [检查点实现](../swift/Sources/AutoSpireModel/TrainingCheckpoint.swift) · [在线轮次实现](../swift/Sources/AutoSpireModelCLI/GRPOExperiment.swift)

### B5. 切换与清理

- 切换以 Python 实局、固定回放、恢复和性能验收通过为前置。迁移期间 Swift 参考仅用于对照。将 Metal 主文件与现有间接引用、断言有独立价值的 Node 原生用例、现行 CLI/config 消费方和项目验证入口迁完后，删除活动 Swift 和已替代的 Node 实现、旧依赖、构建入口和安装接线。对历史文档标明当时工具链与出处，活动说明指向可用 Python 入口。 [上一轮迁移约定](node-to-swift-20261120.md) · [当前项目验证入口](../.gnosis/project.json)
- 清理清单区分跟踪源码、可重建缓存、生效资料和实验/运行资产，记录替代入口或保留理由。当前工作区有未跟踪实现，验收前确认实际基线和证据可复核。本地删除只覆盖清单上经确认可重建的旧产物，保留引擎/SDK、受信归档、权重与度量证据及用户数据。一个不含 Swift 树与旧构建产物的环境可从安装包执行现行入口，并通过 Python 与 C# 原生检查。

## 4. 决定、事实与假设

| 性质 | 内容 |
| --- | --- |
| 用户已确认 | 全量迁到 Python MLX，使用 CPython 3.14t，尽可能利用成熟框架以降低维护量，并清理被替代的残留。迁移涵盖模型、训练和采集整层。 |
| 现行事实 | C# 提供原生事实。Python 原有自研 attention 和记录嵌入可复用，但还没有现行采集与 GRPO 实现。Python 场景内核读 `swift/` 的 Metal 资源，共享头还通过链接供其他内核使用。 |
| 已确认边界 | 保留 C# 游戏引擎、现行 wire 契约和 Metal 计算。同一服务进程内用 Python 主机代码直接调用 MLX。现有五项命令能力迁齐，脚本和文档从同一 Python 包进入。 |
| 验收口径 | 用相同已验输入和相同冻结权重比较数值。用冻结配置、引擎和资源、同采样计划的真实运行比较吞吐，记录 BF16 或调度引起的实局工作量差异。发现可复现的整轮吞吐下降或尾延迟/内存上升时，先定位并处理或提交明确的切换取舍。 |

拟议分工将在切换验收后替代 ADR-0004 的 Swift 职责，公开观察与因果历史的决定继续适用。 [现行分工](../docs/adr/0004-csharp-engine-swift-training.md) · [拟议分工](../docs/adr/0006-csharp-engine-python-mlx.md)

### 旧版 Python 复用清单

三个并行调查覆盖引擎与调度、模型与训练、归档与验证。本地可达的重建前生产树见 `ac78dc8`。下表使用可直接传给 `git show` 的 `提交:路径`。当前可达历史中未发现旧 Python GRPO 实现，现行 Swift 更新和固定参考样本仍是这个环节的行为基线。

| 旧提交中的候选 | 可复用的内容和适用边界 | 工单 |
| --- | --- | --- |
| `ac78dc8:.python-version`、`ac78dc8:pyproject.toml`、`ac78dc8:docs/guides/setup.md` | 借鉴 3.14.10t、uv/Hatchling 打包和 CPU/真引擎测试分层。按最小依赖重建，旧可选业务包和源码构建开关按本次需求选用。 | 001 |
| `5e3fb31:src/game/engine.py`、`8cfb263:tests/replay/playback/test_native_pool.py` | 保留单命令所有权、超时回收、并发启动、旧租约取消和迟到归还用例。现行 Protobuf、暖启与原生证明优先，旧 JSONL、额外清场 RPC 和私有重放协议只留历史出处。 | 002 |
| `5e3fb31:tests/game/engine/test_automatic.py`、`ac78dc8:tests/policy/test_mlx_sampling_identity.py` | 把唯一合法确认、零步、不可继续的 pending、引用重命名和随机流隔离转成现行回执和动作前缀用例。 | 003、006 |
| `ac78dc8:src/policy/host_packed_scene_layout.py`、`ac78dc8:tests/policy/test_host_relation_routes.py` | 评估提取纯 NumPy 的关系路由、稳定排序、重复关系边和索引回填。重新绑定现行词表、场景布局及策略/差分双视图。 | 004、006 |
| `ac78dc8:src/policy/mlx_gradients.py`、`ac78dc8:tests/policy/test_mlx_staged_gradients.py`、`ac78dc8:src/training/optimizers.py` | 借鉴显式传可微参数、逐块 cotangent 与整图对照、优化器参数归属测试。旧 OWBC、FlowIQL、MinGRU 和私有 Moonlight Muon 的目标、状态和参数更新公式与现行训练不同。 | 006、007 |
| `5e3fb31:src/replay/ingestion/journal.py`、`5e3fb31:tests/replay/ingestion/test_archive.py` | 复用单遍字节摘要的方法与跨块、截断、坏尾部反例。当前诊断归档按可信组摘要、所选局、原始 LF 和摘要覆盖边界验收。 | 005 |
| `5e3fb31:tests/training/test_mlx_checkpoint_storage.py`、`5e3fb31:tests/training/test_evaluation_pipeline.py` | 复用截断、原子发布故障、恢复后下一步更新、陈旧或取消请求回归。按现行不可覆盖的轮次目录和就绪队列条件移植。 | 008 |
| `3080820:experiments/replay-throughput-20261112/README.experiment.md` | 仅复用工作量与构建身份、交替顺序、冷暖和阶段计时方法。旧测量为短动作前缀，整轮性能以现行 GRPO 为准。 | 009 |

## 5. 验收条件

- [x] **A1 可复现实验与工程入口。** 从明确的 CPython 3.14t、MLX/Metal、Protobuf 与引擎工具链重建环境。正常启动下核对依赖导入及代表性执行后 GIL 关闭，记录通用组件替代的代码和需保留的项目逻辑。CPU 级测试可在无可用 Metal 时运行，设备测试在 Apple Silicon 上真实执行。冻结 Swift 基线的实际源身份、引擎、配置、检查点与样本身份，具备可复核的参考输出。 [001](../issues/pymlx-001.md)
- [x] **A2 真引擎与故障边界。** Python 与真实 C# 引擎完成冷开、同进程续开、独立档案和可信后继。定向原生检查加最小通信夹具覆盖超时、无效帧或回执、未知结果、关闭和有条件冷回退。 [002](../issues/pymlx-002.md)
- [x] **A3 投影和完整动作证据。** 同一批真实原生公开帧的场景结构、合法域、完整动作绑定、差分覆盖和历史输入通过现行语义对照。复用小样本及专门的选择顺序、自动推进、终局进度反例。 [003](../issues/pymlx-003.md)
- [ ] **A4 内核与模型。** 安装产物中的 Metal 资源足以运行现行支持的自研路径。固定权重验证 CPU 列、动作和差分前向、关系边梯度、批量/逐步及在线增量历史。小模型覆盖 FP32，BF16 样例覆盖 Transformer 和 GRU、普通和多选动作及变长序列。 [004](../issues/pymlx-004.md) · [006](../issues/pymlx-006.md)
- [x] **A5 诊断往返与资格。** 正常采集留存真实归档，Python 能用可信清单只消费所选局；发现缺帧、篡改、跨局/跨档案身份错配与未知终局或分数。正常轨迹一次采集，保持训练资格、胜败与进度语义。 [005](../issues/pymlx-005.md)
- [ ] **A6 固定更新与审计。** 同样本和冻结权重比较完整动作 logP、各损失项、参数梯度、一次优化器状态与参数更新。沿用适用的审计门槛，现行 BF16 样例为 `0.005`，诊断 FP32 批量/逐步比较为 `1e-4`。其他数值按精度、算子参考及基线重复误差建立容差并留档。覆盖同分、幸存差分样本、KL、Adam、Muon/AdamW、非有限梯度和审计失败。 [007](../issues/pymlx-007.md)
- [x] **A7 在线训练与评估。** Python 从零初始化，提交至少一次有策略信号的完整组更新，定期评估绑定已提交策略。核对并发故障隔离、每槽种子与结果、内存背压、缓存重建及训练统计的来源。 [008](../issues/pymlx-008.md)
- [x] **A8 中断恢复。** 在组完成与检查点发布边界制造中断，核对原轮权重、诊断和未提交数据的再采。可重启继续提交并独立重试评估。预算用尽、状态校验失败和重复启动都有可查证结果。 [008](../issues/pymlx-008.md)
- [ ] **A9 性能对照。** 以固定少量回放先对齐必要工作量，再用本机 48 局/8 引擎/20M BF16 GRU 性能配置做代表性实局，报告进程与热轮、已提交决策/秒、合格组、策略 p95、阶段墙钟和实际统一内存。固定配置、机器与引擎身份，可比的配对或已采集且可追溯的基线优先复用。有持续差距时补最小有区分力的对照。不同规模的代表性 40M 配置做正确性与预算检查。 [009](../issues/pymlx-009.md)
- [ ] **A10 切换和清理验收。** Python 安装包和项目验证入口覆盖五项命令、原生测试和 MLX 测试，完成无 Swift/Node 依赖的实局、恢复及归档冷读验收。活动文档、配置、资源和工单引用均可解析，旧代码及经确认的生成产物按清单退役。有效历史证据仍可追溯。 [010](../issues/pymlx-010.md)

### 证据与限制

- 既有 8 局同步回放有匹配的冻结权重、可信清单摘要与所选局身份，可用于固定回放。最新 48 局 fast Protobuf 只有内存训练的摘要，可作为吞吐和资格基线。 [固定回放清单](../.local/grpo-gru-muon.9s8MVu/best-device-memory/invocation.json) · [48 局基线](../.local/grpo-protobuf.lbr1xF/fast/matrix-summary.json) · [恢复证据](../.local/grpo-protobuf.lbr1xF/final-restart/summary.json)
- 本机 arm64 在临时 3.14.10t 环境以 wheel 安装 MLX/MLX Metal 0.32.4、NumPy 2.5.5、官方 Protobuf 7.36.2、rfc8785 0.1.4 和 pytest 9.2.0。实际通过 `Struct` 往返、基础 JCS 规范化、Metal 梯度、Muon/AdamW 一次更新和 SafeTensors 状态往返，GIL 全程关闭。官方 Protobuf 在这次试验选到纯 Python 后端。其后通过现行引擎测试的数据对照，将正式运行依赖锁定为 Buf Rust 后端。 [MLX 3.14t wheel](https://pypi.org/project/mlx/0.32.4/#files) · [Protobuf 发布物](https://pypi.org/project/protobuf/7.36.2/#files)
- 同一环境下，现有记录嵌入和矩形注意力测试共 **77 项通过**，运行后 GIL 仍关闭。JCS 探针确认 `rfc8785` 可规范化来自 `Struct.Value.number_value` 的双精度 `2**53`，而将同值作为 Python `int` 会被拒绝。归档输入与线协议输入的数值边界分别对照。 [记录嵌入测试](../tests/model/test_record_embedding.py) · [注意力测试](../tests/kernels/test_mlx_cross_attention.py) · [现行规范序列化](../swift/Sources/AutoSpireCore/CanonicalJSON.swift)
- Python 现已跑通真实 20M 在线训练、留出评估和独立归档冷读。固定更新损失及 logP 已与 Swift 对齐。40M 四槽预算已验。48 局冷轮提交完整组，首个热轮由原门槛拦下，随后从同一检查点恢复并提交第 2 轮。端到端 Muon 更新差异和 48 局性能不足仍阻塞切换。 [实测记录](../reports/python-mlx-migration-20261123.md)

## 6. 未决项与就绪状态

- 采用项目默认规则处理旧 Swift 检查点。本轮将有来源的权重与轨迹作为对照证据保留。
- 性能先按可比基线的重复波动验收。可复现的吞吐退步、p95 拉长或统一内存抬升由实施者报告，切换取舍由维护者确认。
- 组件版本与最小闭包在 001 锁定。Buf 0.7.0 的 Rust Protobuf 后端通过现行 C# 回归样本，并在冷启动和真实 Metal 工作负载保持 GIL 关闭。标准线协议和严格 JSON 值约束沿用。Buf 的 Python 包仍为 Alpha，锁定版本及测试覆盖用于控制升级影响。 [Buf 发布物](https://pypi.org/project/protobuf-py-ext/0.7.0/#files)
- 最后一阶段提交明确的清理清单。实际可删除的旧源码、活动引用和可重建缓存由实施者核实，归属不明或含唯一证据的文件先保留。
- 工作按“建立参考 → 分段替代 → 集成验收 → 移除旧路径”推进。工单已发布到本地追踪器，完成状态由各切片的验收证据确定。 [父工单与依赖图](../issues/pymlx-000.md)
