# GRPO 引擎结算与进程复用

已实施并验收 · 2026-11-22

## 1. 问题与目标

优先解除引擎对在线训练的两类限制。第一，已实际结算的出牌应及时得到原生结果，避免单局假超时淘汰整组。第二，进程复用依据上一局能否清场和隔离，旧局是否发生原生胜负只参与样本资格。训练效率按端到端合格组和合格策略决策吞吐衡量。范围为 C# 引擎与 Swift 在线采集和轨迹核验，现行奖励、GRPO 分组目标和模型接口继续作为验收基准。 [上一轮规格](grpo-runtime-io-20261122.md#b1-引擎进程与样本资格) · [完整在线局定义](../GLOSSARY.md#术语) · [C# 与 Swift 职责](../docs/adr/0004-csharp-engine-swift-training.md)

| 证据 | 已核实结果 |
| --- | --- |
| 真实 16 局组 | 两组各有一局 `result_unconfirmed`，均耗尽 10 秒原生等待，整组失去 GRPO 资格。一局是冷进程打 `BREAKTHROUGH`，出牌前 1 HP、扣 1 HP。另一局是热进程打 `BLOOD_WALL`，出牌前 2 HP、扣 2 HP。 |
| 最小原生复现 | 固定引擎构建，Ironclad、`FUZZY_WURM_CRAWLER_WEAK`、手牌为待测卡、无遗物和药水。两张牌均在出牌任务结束、执行器空闲、原生死亡已记录后，卡在 `DetectDecisionPoint` 的旧战斗回合任务等待，分别约 10.03 秒。`BLOOD_WALL` 加 `FAIRY_IN_A_BOTTLE` 对照在 26 ms 返回 `combat_play`，HP 为 24。单独的诊断探针对确认死亡的 `BREAKTHROUGH` 调用原生 `CombatManager.Reset(true)` 后，旧任务正常取消，检测返回原生失败终局。 |
| 原生复用探针 | 同一构建上，分别从地图、商店、无等待选择的 `combat_play` 用同一原生清场路径清理，再启动同种子局。三例重新开局的原始初帧一致。战斗用例中旧回合任务被原生清场取消。探针直接调用原生接口，尚未覆盖生产协议、进度隔离矩阵及房间退出回调。 |
| 40M BF16 实训 | 22 次暖开 `start_run` 往返中位约 27.5 ms，原生清理中位约 0.10 ms，范围 0.073–3.320 ms。一次未预热冷开往返约 909 ms，另有约 100 ms 的进程到 `ready`。两组 16 局实验中的三次直接冷开往返约 922–1177 ms。冷暖数据说明值得减少误退役，端到端收益待测。 |

[第一次超时](../.local/grpo-runtime-io.BPCEyA/experiment/rollouts/attempt-1/group-1/lane-1.jsonl) · [第二次超时](../.local/grpo-runtime-io.BPCEyA/experiment/rollouts/attempt-2/group-1/lane-10.jsonl) · [原生探针摘要](../.local/grpo-engine-lifecycle-spec.jn556p/native-probes.jsonl) · [40M 实训](../.local/grpo-runtime-io.BPCEyA/qualified-throughput.json)

## 2. 使用场景

| 编号 | 调用方与场景 |
| --- | --- |
| S1 | 在线采集器提交一次完整游戏动作。出牌造成真实死亡时，该动作结算为终局。复活、下一选择和执行故障分别得到原生事实对应的回执。 |
| S2 | 采集因决策预算、策略错误、明确拒绝或本地归档错误而结束。适合清场的进程留给下一槽。预定槽、采样流和归档资格由原局证据决定。 |
| S3 | 训练器在常驻进程池上运行完整组。可判定的新局启动前失败走有界冷回退，未知执行或清场失败可追踪，统计量反映每轮实际获得的训练信号。 |

## 3. 行为与修改边界

### B1. 结算已确认的死亡

- 在 `DetectDecisionPoint` 的原生失败终局路径区分仍在执行业务的任务和战斗已结束后留存的原生回合任务。对原生死亡、动作及死亡效果、最终进度和披露都已能确认的稳定边界，直接保全并发布一次可信终局，旧回合任务的清理交给 B2。若该任务还阻碍取得稳定终局，且已确认原生死亡、战斗已退出、执行器及操作队列空闲、任务确属本局，则使用原生战斗重置解除等待，并核对同一任务由该次重置完成或正常取消。避免在终局与续开路径分别执行相同的额外重置。保持 `action` 和 `advance` 的现行回执及修订绑定，终局发布时 RunState 仍由本局持有。 [决策分发](../vendor/sts2-cli/src/Sts2Headless/Simulation/RunSimulator.Decisions.cs#L12) · [出牌任务](../vendor/sts2-cli/src/Sts2Headless/Simulation/RunSimulator.CombatActions.cs#L67) · [原生重置的所有权记录](../vendor/sts2-cli/src/Sts2Headless/AutoSpireRunReuse.cs#L54)
- 零 HP、未完成的死亡回调、未知任务取消及异常不足以确认胜负。保留原生复活、正常敌方致死和原生胜利路径。真正卡住或结果不明时在现有有界等待内返回错误，保留首次故障和已执行动作的归属。超时诊断至少给出等待阶段、动作定义、原生胜负是否已确认、回合任务与执行器状态。诊断字段只进入故障证据和指标，正常动作无需额外诊断调用、全量 trace 或重复提交。 [原生胜负来源](../vendor/sts2-cli/src/Sts2Headless/AutoSpireRunOutcome.cs) · [超时及任务泵](../vendor/sts2-cli/src/Sts2Headless/AutoSpireOperations.cs#L51) · [未确认执行](../vendor/sts2-cli/src/Sts2Headless/Runtime/RunSimulator.ExecutionBoundary.cs)

### B2. 以原生清场判定复用

- 将现行终局续开扩为串行的“清理已知旧局并启动新局”。Swift 在最后一条原生命令边界已知且传输仍可信时可以保留候选 worker，C# 在下一条 `start_run` 内验证和清理，成功后才附加全新 `RunSimulator` 和每局初始档案副本。阶段仍由同一进程独占所有权和顺序命令约束。旧局胜负、采集预算、策略状态及档案写入结果不充当 C# 清场门禁。现行能力声明、Swift 调用方及文档随协议一起更新。已有可靠的预检继续在池内做纯开局解析，保留真实开局回执与组计划核对。 [当前 C# 协议](../vendor/sts2-cli/src/Sts2Headless/Program.cs#L145) · [当前 Swift 门禁](../swift/Sources/AutoSpireBridge/OnlineCollector.swift#L705) · [当前预检](../vendor/sts2-cli/src/Sts2Headless/AutoSpireStaticCatalog.cs#L15)
- 原生前置检查围绕实质状态。旧 `RunState` 与模拟器匹配，执行器、动作队列、托管操作和同步上下文静止，旧选择器及订阅可以独占释放。地图和普通商店作为首批已验证接缝。无挂起动作或选项的玩家战斗决策允许由原生清场取消已有归属的回合任务。保存旧任务句柄，在建立新局前核对原生清场完成、旧任务确实结束或由该次重置正常取消，以及旧状态及全局选择器退出。遇到已证明清理过的前一局回合句柄，按句柄归属处理。复用资格以这些实质条件表达，界面名仅用于识别需要额外退出语义的原生房间。 [清场与回合任务](../vendor/sts2-cli/src/Sts2Headless/AutoSpireRunReuse.cs#L119) · [资源所有权](../vendor/sts2-cli/src/Sts2Headless/AutoSpireSimulatorLifetime.cs#L28)
- 真实挂起的选择、奖励、原生故障和尚未查明的房间退出语义应给出具体原因，清理或隔离结果不明时退役该 worker。原生 `RunManager.CleanUp` 在固定构建中没有调用 `CurrentRoom.Exit`，而普通事件、营地和宝箱存在各自的原生退出工作。对于确已完成的主动弃局，可以用绑定到旧局的弃局完成回执验证相同清场条件，并检查原生房间退出语义。`IsAbandoned` 在死亡效果结束前即可置位，单独使用不足以确认清场。预算截断直接走清场，避免额外提交游戏内弃局动作或为争取复用把旧局打完。 [主动弃局回执](../vendor/sts2-cli/src/Sts2Headless/AutoSpireTrial.cs#L63) · [选择与奖励待办](../vendor/sts2-cli/src/Sts2Headless/AutoSpireAutomaticAdvance.cs#L109)

### B3. 独立记账与冷回退

- Swift 先记录最后一条已验证的原生回执边界，再执行可能失败的归档写入。预算截断、策略在提交前退出以及已证明零执行的拒绝都可进入 B2 的候选路径。明确拒绝仅证明这次没有提交，原生还需核对旧局是否有待办。自动推进已经执行过部分动作时，保留实际前缀及中断证据。传输超时、EOF、失序或结果未知时退役进程并记录原槽结果。确认旧局有效终局并完成归档后，后续清场失败不撤销旧局资格。归档证据缺失的槽仍按现行样本资格处理。 [自动推进与归档顺序](../swift/Sources/AutoSpireBridge/OnlineCollector.swift#L626) · [终局资格](../swift/Sources/AutoSpireBridge/LiveArchive.swift#L200)
- 暖开因 worker 无法清场而失败时，只有绑定本次 `start_run`、由 C# 证明尚未调用新局启动的回执才允许一次同槽冷回退。保持已计划的 `run_id`、种子、冻结策略和随机流，记录失败暖尝试及最终冷开。启动参数无效时直接报告。新局一旦可能启动，保留原槽结果，冷 worker 只领取尚未启动的槽。确认不可复用的进程使用有界退役，以免一次故障消耗完整命令超时和退出等待两段时间。正常关闭继续走协作路径。 [当前 warm start 调用](../swift/Sources/AutoSpireBridge/OnlineCollector.swift#L550) · [当前关闭路径](../swift/Sources/AutoSpireBridge/EngineTransport.swift#L213)
- 暖路径默认将检查和清场合入下一局启动，沿用驻留目录和进程级初始化。优先利用现有受校验的命令序号、原生回执和身份检查，避免为复用增加每步轮询、每局完整目录查询或额外清场往返。区分清场不满足、传输未知和资源调度回收的实际成本，据此决定后续扩大可清场范围。 [进程级初始化](../vendor/sts2-cli/src/Sts2Headless/Runtime/RunSimulator.Initialization.cs) · [现行进程池](../swift/Sources/AutoSpireBridge/OnlineCollector.swift#L173)

## 4. 已确认决定与拟定路线

- 已确认先处理引擎可靠性和效率，独立调查超时与进程复用，避免把便于检查的条件演变为训练热路径的额外门禁。引擎负责原生执行与隔离，Swift 负责保留原始记录和判定训练资格。现行主线统一升级协议。 [架构决定](../docs/adr/0004-csharp-engine-swift-training.md) · [项目兼容策略](../AGENTS.md#开发阶段的兼容策略)
- 草案采用原生 `Reset` 解除已证实的残留回合任务，默认在下一条 `start_run` 内按需清场。依据是定向原生证据和现有暖开成本。保留原生结算、样本资格和物理进程复用三个独立结果。房间退出边界不能从一次同种子初帧一致推断为全局安全。

## 5. 验收与测量

- [x] A1（S1／B1）。扩展 `Operations.Checks` 原生生命周期用例，复现两张自伤牌及复活对照。未注入阻塞时，致死出牌直接得到可信失败终局，避免原有 10 秒等待。验证终局的原生进度、动作披露和唯一结算，同时覆盖敌方致死、正常胜利、迟到死亡回调、真正挂起、故障和非预期取消。至少沿协议核对一条动作或自动推进会话，确保 Swift 把可信终局当作原槽的最后一步。
- [x] A2（S2／B2）。`Operations.Checks` 和正式 Swift 采集覆盖地图、普通商店、安静战斗中截断后同 PID 开下一局。对照冷开验证有效开局、修订 0、空历史、基线档案及新局首个后续动作。覆盖战斗清场 → 未进战斗的短局 → 再开局，验证正常取消的旧句柄不会造成误退役。挂起选择、奖励、退出回调、未结算任务及清场抛错确实隔离旧局。已确认的主动弃局用例补测其原生退出路径，并按实测固化支持范围及退役原因。
- [x] A3（S2、S3／B3）。Swift `SessionTests`、`CollectorTests`、`ArchiveTests` 验证明确拒绝、归档错误、预算截断、终局后清场失败、暖启尚未开始的冷回退，以及启动后失联与回执歧义。核对同槽冷回退恰好一次，截断、弃局和归档不全的局仍排除于完整局 GRPO，后置清场失败不影响先前独立可验证的完整归档，未知动作或启动不得重试。故障退役不等待完整的协作关闭预算。
- [x] A4（S3／B1–B3）。先用固定原生小样本分测冷开、常规暖开、非终局续开、清场失败回退及真正超时。有配对开局的场景使用同配置与种子，核对暖开优于相应冷开，常规暖开无额外每局 IPC 或整目录读取。再以约 40M BF16、现行奖励和固定采样计划跑一段五分钟内的正式训练，优先验证 16 局组，预算允许时覆盖 32 局组。验收至少一次含策略信号的 GRPO 更新，组分数全部同值时单独记录。报告计划与合格组数、实际策略更新、合格决策/秒、合格组/分钟、采集和整轮墙钟、冷暖及关闭分段耗时、各类退役和未知结果数。区分固定输入耗时与不同实局的整体吞吐。正常采集同时留存证据，无需额外全量解压或引擎重放。

[原生检查入口](../docs/engine.md#原生检查) · [现有生命周期检查](../vendor/sts2-cli/tests/Operations.Checks/NativeLifecycleChecks.cs) · [Swift 采集检查](../swift/Tests/AutoSpireBridgeTests/CollectorTests.swift) · [Swift 会话检查](../swift/Tests/AutoSpireBridgeTests/SessionTests.swift) · [Swift 归档检查](../swift/Tests/AutoSpireBridgeTests/ArchiveTests.swift)

## 6. 实施顺序与待验证范围

| 工单 | 交付 | 前置 |
| --- | --- | --- |
| [bridge-012](../issues/bridge-012.md) | 修复自伤致死的终局等待，补失败诊断 | — |
| [bridge-013](../issues/bridge-013.md) | 以原生清场确认进程复用，独立处理归档与冷回退 | — |
| [perf-003](../issues/perf-003.md) | 验收清场、误退役和真实训练吞吐 | `bridge-012`、`bridge-013` |

两项引擎工作共用原生回合任务归属和重置证明。已验证 Trial 弃局只退出所属房间一次，回调故障导致退役。32 局组完成采样和资格核验，参数更新未在本轮五分钟总预算内提交。普通事件、营地、宝箱等房间仍按原生退出证据决定是否退役，保留具体原因。

### 验收结果

- 两张致死牌在同进程的冷、暖局分别约 24 ms、2 ms 发出真实败北。Swift 确认每次只有一个终局步骤及实际进度证据。两种注入阻塞仍在约 10 秒给出未确认回执。最终 Release 构建通过，34 项原生分项检查、151 项 Swift 测试、6 项 Python CLI 测试通过。 [原生终局协议](../.local/grpo-engine-verify.isYLUH/native-terminal-protocol.log) · [Swift 终局回执](../.local/grpo-engine-verify.isYLUH/swift-native-terminal.log) · [Swift 测试](../.local/grpo-engine-verify.isYLUH/swift-full-final.log) · [CLI 测试](../.local/grpo-engine-verify.isYLUH/pytest-protocol-final.log)
- 同配置的原生配对中，地图、商店、安静战斗和终局的暖开往返为 18.5–32.3 ms，冷开往返为 885.6–898.3 ms，另需 101.6–103.1 ms 到 `ready`。正式 Swift 采集的三个预算截断局验证了同进程续开，以及遇到挂起操作后只冷补第三槽一次。旧进程退役约 4.7 ms，第三槽只留下一个独立身份和一条原生步骤。 [原生开局计时](../.local/grpo-engine-verify.isYLUH/native-start-timing.jsonl) · [Swift 原槽回退](../.local/grpo-engine-verify.isYLUH/swift-fallback/summary.json)
- 40,224,417 参数 BF16 共用 295.7 秒。16 局组在 117.6 秒内提交一次 GRPO 更新，951 个策略决策，端到端 8.09 决策/秒和 0.51 已提交组/分钟。采样 59.8 秒、准备 26.4 秒、更新 29.0 秒，暖开 14 次，冷开 2 次。32 局组在 93.1 秒内采集并确认全部 1,636 决策，暖开 30 次、冷开 2 次，随后达到剩余预算上限。两组合计零次未确认原生结果。实训计时采自在最终归档诊断字段和阶段计时修正前构建的相同训练及生命周期逻辑。之前两次 16 局实验均无合格组，耗时只覆盖差分更新，整轮耗时的变化须按不同工作量理解。 [训练吞吐与阶段计时](../.local/grpo-engine-verify.isYLUH/throughput.json)
