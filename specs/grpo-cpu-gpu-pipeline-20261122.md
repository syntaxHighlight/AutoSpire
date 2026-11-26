# GRPO 的 CPU/GPU 解耦与端到端流水线

已发布，主流水线已完成实局对照 · 2026-11-22

## 1. 目标与现有证据

提高真实在线训练中**每秒进入已提交 GRPO 更新的策略决策数**。同时报告合格组/分钟、完整组成功率和实际参数更新次数。分母覆盖采样、资格核验、准备、更新、保存以及失败尝试消耗的墙钟。每个实际参与策略更新的决策按原槽计一次，重复 epoch 和只参与差分监督的决策各自报告。强制推进计入原生状态转移的辅助指标。基准沿用 C# 引擎、Swift/MLX、约 40M BF16、当前公开场景与动作、真实差分及现行奖励。 [C# 与 Swift 职责](../docs/adr/0004-csharp-engine-swift-training.md) · [模型结构](../docs/adr/0005-shared-scene-and-transformer-history.md) · [整局 GRPO](scene-action-schema-20261117/reference.md#grpo-采样组)

| 已核实 | 对设计的约束 |
| --- | --- |
| 32 局 × 3 轮的第三轮，2,521 个策略决策，305.4 秒，端到端 8.25 决策/秒。采样与核验 160.6 秒，准备 77.1 秒，更新 67.1 秒。31 次暖开和 1 次同槽冷回退。 | 优先缩短采样、尾部核验和准备的临界路径，持续保留已验收的引擎生命周期。 |
| 第三轮 2,451 批中只有 70 批宽度为 2。在线 actor 串行构造输入及读回。采样路径还有单独的历史 `eval` 和每步全历史时序前缀计算。 | CPU 准备与设备执行分离，按实际工作量调度。批宽与 GPU 忙闲各自测量。 |
| 固定 315 个决策，只重编 `AutoSpireModel` 的小样本 `-Onone` → `-O`，CPU 准备 9.20 → 2.20 秒。固定 159 个决策的单请求策略回放，6.79 → 3.66 秒；把历史独立同步并入概率读回后为 3.32 秒。 | 先建立优化开发构建的完整基线。局部测量说明值得实施，整轮收益由实局验收。 |
| 固定 4 局的离线归档读取约 3.9 秒。正式采集确实在所有通道完成后才串行重读。组墙钟的尾部约 31 秒缺少独立核验计时。 | 先把唯一一次核验移入采样期间，再按归档读回等价性决定是否合并写入和核验。 |

历史三轮实测采用临时行为概率容差 `0.01`。现行默认 `0.005` 的运行在第三轮发现 `0.00552` 误差后中断。比较构建、流水线和调度时使用同一显式容差，记录审计结果。默认值及同权重审计归属现行训练契约。过期策略采样、不同目标函数和改变模型历史语义属于独立的算法决定。 [三轮数据](../.local/grpo-warm-rounds-audited.iZ9vBa/throughput.json) · [默认门槛日志](../.local/grpo-warm-rounds.QtbSN1/run.log) · [局部对照](../.local/grpo-cost-attribution.Smy6yr/summary.json) · [生命周期验收](grpo-engine-lifecycle-20261122.md)

## 2. 使用场景

| 编号 | 调用方和关键流程 |
| --- | --- |
| S1 | 若干引擎并发采集。部分引擎等待策略时，CPU 继续处理其他已就绪决策、完成局证据及训练输入。GPU 从就绪任务取下一批。 |
| S2 | 某局完成后，先释放可续开的引擎。该局独立核验和准备，其他槽同时继续运行。完整组到齐后尽快启动模型更新。 |
| S3 | 在变长场景、历史、多选和长局下，调度器维持有界工作量和公平性。训练器在相同目标下消费足够大的设备批。 |
| S4 | 开发者用优化构建验证冷启动和第三轮稳态，并根据端到端指标选择引擎数、CPU 线程预算、批形状、等待及缓存策略。 |

## 3. 行为与错误处理

### B1. CPU/GPU 交接和资源所有权

```mermaid
flowchart LR
    E[常驻引擎] --> C[CPU 解码、投影与打包]
    C --> Q[有界就绪队列]
    Q -->|在线请求| G[GPU 调度与设备执行]
    G -->|完整动作| E
    E --> W[交接内存轨迹并释放引擎]
    W --> V[CPU 核验与训练打包]
    V --> B[按槽归集完整组]
    B -->|本轮训练批| G
```

- CPU 任务接收真实公开观察、实际动作、覆盖证据、不可变词表和布局。输出 `Sendable` 的主机数值列、偏移量、掩码、关系边、动作路由和目标索引。场景、历史、候选根及差分标签共用字段布局和定义索引。把这些操作从持有 MLX 参数的模块拆出，在线与训练复用。CPU 任务可单独测试，数据边界不要求访问设备。GPU 侧负责 MLX 数组构造、权重相关计算、K/V 状态、采样分布、梯度和 Adam。纯 CPU 准备与 GPU 提交分属独立执行者，同一训练进程共享资料身份和生命周期。 [当前输入准备](../swift/Sources/AutoSpireModel/ScenePolicy.swift#L460) · [现行实体列](../swift/Sources/AutoSpireModel/EntityTokenEncoder.swift#L283)
- 在线交接绑定 `policyID`、`runID` 和决策修订，训练交接另绑定计划槽、真实动作及输入布局身份。局内后继需要本局上一步的真实原生回执。装配和完成顺序可跨局变化，结果仍按原请求归属。完整动作采样继续使用每槽每修订的独立随机流。重排、合批和恢复都保留动作归一化、差分覆盖及现行审计。 [预承诺槽](../swift/Sources/AutoSpireBridge/GRPOGroup.swift#L26) · [历史顺序](../docs/adr/0003-action-before-difference.md)
- 引擎并发、CPU 准备 worker 数、设备批上限、未完成设备批、读写缓冲和在途内存分别有预算。准备队列同时按件数和字节或实际记录规模计账，设备批另约束有效 token、场景 attention pair、历史访问量及缓存驻留。在途总量触限施加背压，长尾合法请求用单项低内存路径并公平排队。单项仍超出实际支持能力时，报告原槽失败。取消时停止为相关工作补发，迟到结果按身份处理，GPU 已提交资源在用完前保持有效。恢复从最近完整检查点重采未提交组。预算及调度旋钮仅改变执行方式，排除在实验语义身份之外。 [现行运行配置](../swift/Sources/AutoSpireModelCLI/GRPOConfiguration.swift) · [原生回退契约](grpo-engine-lifecycle-20261122.md#b3-独立记账与冷回退)

### B2. 同轮逐局采集、核验与准备

- 一个槽完成后，交接该局的类型化终局证据，及时归还可复用引擎。独立且有界的 CPU 工作者在其他槽运行期间核验预承诺槽与分数，再生成每局训练列。最终按计划槽归集，整组资格确认后统一计算优势、策略与差分归约权重。`klWeight > 0` 的冻结参考打分进入设备任务并独立计时。 [采集流水线](../swift/Sources/AutoSpireBridge/GRPOPipeline.swift) · [训练入口](../swift/Sources/AutoSpireModelCLI/GRPOExperiment.swift)
- 类型化轨迹在内存中验证与保留，预算拒绝时停止接纳新原生轨迹，本轮在更新前退出。组摘要保留原槽结果。重启沿用轮次尝试原种子，重采未提交组。 [数据管线约定](../AGENTS.md#数据管线与验收成本) · [内存证据记录器](../swift/Sources/AutoSpireBridge/MemoryTrajectory.swift)
- 当前场景和动作根可在决策发布后准备。已执行动作的差分及历史列须等下一实质决策或可信终局，包含中间强制结算的公开事实。训练可复用与本次执行的内容、修订及布局匹配的不可变主机列。 [策略历史](../swift/Sources/AutoSpireBridge/PolicyHistory.swift#L237)
- 常驻引擎池复用经过验证的共享目录，轨迹中重复地图布局和牌组数据由有界存储共享。IPC 使用带长度前缀的 Protobuf，迟到计时按命令序号异步归并。每个引擎独占一条命令通道，保留原生回退契约。 [传输入口](../swift/Sources/AutoSpireBridge/EngineTransport.swift) · [传输契约](scene-action-schema-20261117/protobuf.md)

### B3. 在线设备调度、历史缓存与可度量的异步

- CPU 工作者按局独立准备后交付就绪请求。一个逻辑设备调度器管理 GPU 提交、完成和概率读回。设备运行当前批时，CPU 可以准备下一批及消费已完成的结果。MLX Swift 固定版本存在求值锁，trace 内的异步求值和跨执行者对象所有权以 vendored API 为准。先以 CPU/GPU 交叠实现收益，再用时间线验证异步提交、设备流或双缓冲带来的真实重叠。批完成后释放其占用，控制统一内存和排队尾延迟。 [MLX 求值实现](../.local/swift-build/checkouts/mlx-swift/Source/MLX/Transforms+Eval.swift) · [现行在线 actor](../swift/Sources/AutoSpireModel/OnlineScenePolicy.swift#L40)
- 使用就绪请求的场景行数、有效 attention pair、历史长度和组合后继深度评估工作量。支持少量经实测的近邻形状桶和变长路径。达到工作量上限、最早排队请求到达发批期限或其余引擎暂时无法供给时及时派发。根评分和组合动作继续阶段可在各自就绪队列合批，优先避免已执行前缀长期饥饿。每个决策只提交一个完整合法动作，相关分数与随机流按原请求返回。 [现行批器](../swift/Sources/AutoSpireBridge/PolicyBatcher.swift#L137) · [现行组合读回](../swift/Sources/AutoSpireModel/ScenePolicy.swift#L232)
- 首先将新增历史步的独立 `eval` 并入已有结果依赖。随后试用按冻结 `policyID` 和 `runID` 隔离的逐层增量 K/V 缓存，只补算新的时序位置，保留完整因果前缀、原位置和最新读出。支持首次空历史、一次补多个结算步、普通/组合决策、缓存驱逐后从真实前缀重建、正常终局和换权失效。缓存容量按活跃局和历史体积预算。可将冻结权重的已验证 BF16 视图缓存到本轮，用相同身份的独立可读快照复用冻结策略。 [现行全前缀读取](../swift/Sources/AutoSpireModel/PolicyTraining.swift#L218) · [因果历史实现](../swift/Sources/AutoSpireModel/HistoryTransformer.swift)
- 约 40M 配置是 8 个头、每头宽 64。在线短查询先做原生注意力和仓库 decode 内核对照，按真实长度遮罩。保留当前 CPU `Double` 分类采样及抽样顺序，设备侧抽样路径只有能保有同一分布和随机流时才进入本规格的等价优化。 [40M 配置](../configs/models/scene-40m.json) · [decode 原型](../src/kernels/mlx_decode_attention.py)

### B4. 满组后提高 GPU 更新有效工作量

- 在固定整组优势、动作概率、差分覆盖与归约权重后，将多个独立 episode 的决策块组成按 token 和 pair 预算约束的设备批。打包场景及历史各自保持因果和段边界，逐局历史 VJP 的 cotangent 按原位置回填。共享编码器的梯度相加，权重、梯度累积、损失归约与 Adam 按现行 FP32 路径，模型计算按现行 BF16。整个 epoch 通过有限值和行为概率审计后提交一次 Adam。合批按实际维度选择，过长的历史可走现行低内存路径。 [当前按局梯度块](../swift/Sources/AutoSpireModel/GRPOTraining.swift#L169) · [梯度累积](../swift/Sources/AutoSpireModel/GRPOTraining.swift#L301)
- GPU 与 CPU 消费准备列可用固定小容量缓冲交叠，分别测实际上传、构图、计算和同步。统一内存上的中间列仍按实际拷贝、布局转换和对齐成本计量，复用缓冲以设备完成为回收依据。先用普通原生因果、现行变长打包及矩形历史 VJP 路径做形状对照，再按热点验证固定容量张量编译、字段 gather/mask 与段聚合融合、概率读回合并、梯度物化与有限值检查合并。限定编译变体，报告冷编译和稳态、padding、kernel dispatch、活跃内存和数值。启用次序由真实收益决定，既有正确路径可处理长尾及预算不足。 [打包场景内核](../swift/Sources/AutoSpireModel/PackedSceneAttention.swift) · [因果内核原型](../src/kernels/mlx_causal_attention.py) · [矩形内核原型](../src/kernels/mlx_cross_attention.py)
- 多组同轮时可独立试验，在已完整组的优势已知后，按冻结的同一参数提前累积梯度。全轮合并时，策略项与启用的 KL 按最终有效组数归一，差分按最终有覆盖的决策数归一，纳入现行辅助轨迹贡献。仍整体通过审计并提交一次 Adam。实施价值取决于同一 GPU 上采样尾延迟、额外累积缓冲和整轮吞吐。每轮一组的基准直接走组齐后更新路径。
- 跨轮可以提前做纯 CPU 计划工作、健全性预检和下一阶段缓存准备。下一轮对外采样绑定已提交检查点及其冻结权重。可试验从提交态建立独立内存采样快照，只有重建身份及恢复验证等价且确有收益时替代热轮磁盘重载。过期策略并行、改变 checkpoint 恢复保证或在未齐组时执行参数更新，需各自算法与恢复契约。 [当前检查点和审计边界](../swift/Sources/AutoSpireModelCLI/GRPOExperiment.swift#L187) · [现行冻结策略加载](../swift/Sources/AutoSpireModel/TrainingCheckpoint.swift#L109)

### B5. 优化开发构建、可观测性与自适应资源分配

- 性能基线使用可复现的优化开发构建。Swift `-O`、C/C++ `-O2`，保留 `DEBUG`、调试符号和显式断言配置。记录 Swift/Xcode、MLX/Metal、引擎与本机构建、有效编译参数、模型/训练配置、行为审计容差及内存预算。正式计时与额外设备同步的剖析分开。 [本机编译验证](../.local/grpo-dev-build-check.hzNhLe/flags.json)
- 给每个阶段记录工作量、就绪等待、服务时间、水位和关键墙钟，并可关联组/槽/修订。重点包括原生执行及 IPC、CPU 准备与归档写入、完成槽核验、GPU 排队/提交/完成/回读、实际批宽与形状、梯度块、保存和整轮尾部。区分各槽累计耗时、各阶段重叠、全程墙钟及统一内存。报告 p50/p95 策略响应、缓存命中/驱逐、热启动、失败回退和节流原因。设备闲置需有时间线证据。
- 保留固定参数模式作为对照和可复现材料。先实测 2／4／8 引擎、独立的 CPU worker 数、桶批宽/工作量及等待窗口，再比较有界自适应策略。GPU 缺就绪工作且 CPU/内存有余量时，提高适当的供给阶段并发。就绪队列长期积压时按采样时延和设备效率调批与期限。内存压力或长尾上升时收紧在途预算并保留空闲 worker 的既有暖开价值。配置变化在可比较窗口内评估，保留滞后和回退，输出每次调整的证据。调度器保持预承诺槽和现行训练资格，实际自动策略以端到端合格吞吐、尾延迟及内存对照决定采用。

## 4. 已确认方向与方案选择

用户确认以端到端有效决策吞吐为目标，优化开发构建，按 CPU 与 GPU 职责拆分并启用流水线。现行 C#/Swift 分工、真实观察语义和完整 GRPO 资格继续适用。工作区只维护现行契约。 [引擎与训练决定](../docs/adr/0004-csharp-engine-swift-training.md) · [主线兼容策略](../AGENTS.md#开发阶段的兼容策略)

草案将**优化构建、独立主机列、逐局流水线、单逻辑设备调度、独立并发参数**作为首批可联合验证的交付。增量历史、多局反传合批和动态预算调度进入后续可独立验收切片。归档写验融合、冻结视图、形状编译、融合内核及更深设备并行以局部等价与实际整轮收益采用。下一轮刷新冻结策略以及资源限制始终使用当前支持的边界。 [已验收的引擎和模型优化](grpo-runtime-io-20261122.md)

## 5. 验收与测量

- [x] A1（S1、S4／B1、B5）。主机布局用无 Metal 单元测试运行，固定观察、动作、目标和历史的列、偏移量、掩码与现行入口等价。不同准备顺序或并发度输出槽和修订绑定一致。验证有效构建参数以及纯 CPU、读回和 GPU 事件分段。使用可控 CPU/GPU 测试替身观察实际交叠、队列饱和、取消和长尾进展。
- [x] A2（S1、S2／B1、B2）。在 `CollectorTests`、`SessionTests`、`ArchiveTests` 中，挂住第一个槽的核验时能启动后续槽。最终槽顺序、真实分数、摘要、训练资格和故障证据与串行路径一致。验证连续 warm 进程、资产读写范围、短写、失联、错误提示、取消及恢复。确认每个正式动作至多一次执行，每槽只写一次权威轨迹。若采用写验融合，额外验证实际写入字节、完成证据和恢复读回的等价性，以热轮回读计数验证整局回读为零。 [现行采集测试](../swift/Tests/AutoSpireBridgeTests/CollectorTests.swift) · [归档测试](../swift/Tests/AutoSpireBridgeTests/ArchiveTests.swift)
- [ ] A3（S1、S3／B1、B3）。用少量长度分层的既有样本，在同一冻结检查点下重放真实场景，验证有限动作、多选前缀、原槽随机流、概率审计、空历史、续多个历史步和冷热缓存一致性。验证及时发批、拥塞下长尾进展、预算内驻留、换权及会话退出。用实际单请求/合批路径计时，并另存带 GPU 同步的归因对照。 [场景策略检查](../swift/Tests/AutoSpireModelTests/ScenePolicyTests.swift) · [Transformer 检查](../swift/Tests/AutoSpireModelTests/TransformerTests.swift)
- [x] A4（S3／B4）。相同固定组和检查点，对比现行单局块与候选多局批。核对目标权重、有效场景和差分、历史 VJP、完成动作的 logP、梯度归约、FP32 Adam 状态及唯一一次提交。覆盖不完整组、同分组、行为审计偏差、长历史、长尾场景及内存回退。沿用同精度和既有公差，涉及测量路径的内核保留相称的数值回归。 [GRPO 检查](../swift/Tests/AutoSpireModelTests/GRPOTests.swift) · [打包注意力检查](../swift/Tests/AutoSpireModelTests/PackedSceneAttentionTests.swift)
- [x] A5（S4／B1–B5）。优化开发构建与现行调度建立配对基线，再分别验证流水线、引擎/CPU/GPU 参数及试验性优化。固定模型、组宽 32、同一审计和评估配置，先用少量既有输入及短实局分辨候选。正式比较用新计划在同一进程跑三轮，报告第三轮和全部墙钟、实际已提交决策/秒、完整组通过率、队列与统一内存，并报告局长、场景和历史规模、有效动作和强制推进数。报告容量和耗时的变化，端到端收益超过基线波动才纳入默认。重测仅覆盖证据出现波动或失败的必要组合。正常采集同时保存对照证据。

## 6. 切片与待验证决定

| 工单 | 交付 | 验收 |
| --- | --- | --- |
| [perf-004](../issues/perf-004.md) | 优化开发构建及分阶段基线 | A1、A5 基线 |
| [model-012](../issues/model-012.md) | 可跨任务的主机列及交接契约 | A1 |
| [bridge-014](../issues/bridge-014.md) | 逐局归档核验与 CPU 流水线 | A2 |
| [model-013](../issues/model-013.md) | 在线设备任务队列与成本合批，合并历史同步 | A3 调度与同步 |
| [model-014](../issues/model-014.md) | 冻结策略的增量时序历史 | A3 缓存 |
| [model-015](../issues/model-015.md) | 多局批更新与 GPU 输入和内核实验 | A4 |
| [perf-005](../issues/perf-005.md) | 资源控制对照及整轮验收 | A5 |

## 7. 实现与实测

Apple M4 Pro、24 GB，模型 40,224,417 参数，BF16。两个版本均使用优化开发构建、每轮 32 局、相同开局和逐槽随机种子、相同奖励和 `0.01` 行为概率审计容差。固定对照为旧调度、两个引擎。候选采用四个引擎、两个在线 CPU worker、两个归档准备 worker 和请求上限四。增量历史、多局设备批和自适应关闭。单次端到端配对同时衡量流水线和并发选择的联合收益。原调度运行后两轮期间另有增量编译任务。 [构建计划](../.local/swift-build-performance/provenance.dxyyaI/toolchain.txt) · [基线事件](../.local/grpo-pipeline-baseline.Wi0FQB/events.jsonl) · [候选配置](../.local/grpo-pipeline-validation.hJJ29d/candidate/training.json) · [原始统计](../.local/grpo-pipeline-validation.hJJ29d/throughput.json)

| 指标 | 优化构建旧调度 | CPU/GPU 流水线 |
| --- | ---: | ---: |
| 第三轮有效策略决策 | 2,500 | 2,504 |
| 第三轮墙钟 | 167.37 秒 | 94.61 秒 |
| 第三轮有效决策/秒 | 14.94 | 26.47 |
| 第三轮合格组/分钟 | 0.36 | 0.63 |
| 第三轮采集及资格墙钟 | 81.25 秒 | 35.58 秒 |
| 第三轮组尾训练输入准备 | 22.84 秒 | 0.001 秒 |
| 第三轮 GPU 更新 | 62.73 秒 | 58.56 秒 |
| 第三轮 MLX 活跃峰值 | 5.13 GB | 5.13 GB |
| 全程墙钟 | 410.77 秒 | 240.52 秒 |
| 全程有效决策/秒 | 15.40 | 26.32 |
| 合格组、更新 | 3/3、3 次 | 3/3、3 次 |

第三轮两边各有 3,202 个原生后继。候选流水线在最后一局结束前完成 30/32 局的核验和准备，尾部为 1.26 秒。第三轮平均在线设备批宽由 1.05 升至 1.36，读回由 2,392 次降至 1,842 次。候选响应 p95 的直方图上界为 53.82 ms。第三轮场景实体数 p50/p95 为 85/94，历史新增记录数 p95 为 41。两边均有 31 次暖开和 1 次成功冷回退。最大行为误差为 `0.00642` 和 `0.00663`，正式配置的 `0.005` 仍适用。 [候选组摘要](../.local/grpo-pipeline-validation.hJJ29d/candidate/experiment/rollouts/attempt-3/group-1/summary.json) · [候选提交事件](../.local/grpo-pipeline-validation.hJJ29d/candidate/events.jsonl)

同样用流水线跑两轮、每轮八局时，2／4／8 引擎的第二轮分别为 20.06、23.18 和 24.20 有效决策/秒，响应 p95 上界分别为 38.05、45.25 和 76.11 ms。正式对照选择四引擎，达到八引擎短跑热轮约 96% 的吞吐，同时缩短策略响应尾延迟。配置自适应已用固定统计序列验证冷组排除、探测、阈值降档和回退。 [短跑数据](../.local/grpo-pipeline-validation.hJJ29d/throughput.json)

同一冻结权重及四局历史的 213 个固定决策在串行、合批和增量缓存三种路径上选中相同动作。合批与串行的最大 logP 差为 `0.0007005`，开启缓存后为 `0.0014323`。热回放分别耗时 3.58、2.44、2.44 秒。本样本均为有限动作。组合动作、冷缓存、驱逐、短查询和换权另由 Metal 回归覆盖。缓存增加约 80 MB 在线活跃峰值，继续按需开启。 [在线回放](../.local/grpo-pipeline-validation.hJJ29d/frozen-online.jsonl) · [历史与动作回归](../swift/Tests/AutoSpireModelTests/IncrementalHistoryTests.swift)

同一四局三次交替训练，单局和多局设备批的中位耗时为 4.96 和 4.77 秒，行为审计最大误差均为 `0.0011845`。多局设备批将 MLX 活跃峰值从 4.51 GB 提高到 6.01 GB，因此仍是显式试验开关。优化构建完整 Swift 测试通过 168 项，涵盖主机布局、调度取消、归档资格、BF16 历史及 FP32 Adam 事务。 [固定训练对照](../.local/grpo-pipeline-validation.hJJ29d/multi-episode-update.jsonl) · [测试日志](../.local/grpo-pipeline-validation.hJJ29d/swift-tests.log)

自适应和固定四引擎各跑四组、共 16 局。两边均获得四个合格组并提交 940 个有效决策。自适应从两个引擎扩到四个，单轮墙钟为 49.79 秒，固定四引擎为 43.93 秒。样例继续采用固定调度。后续性能切片包括真实组合动作的冻结回放、独立 CPU worker 与批窗口扫描、以及降低 GPU 更新耗时。 [自适应事件](../.local/grpo-pipeline-validation.hJJ29d/adaptive-4/events.jsonl) · [固定四引擎事件](../.local/grpo-pipeline-validation.hJJ29d/fixed-4/events.jsonl)
