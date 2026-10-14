# 04：复用健康终局训练引擎进程

**What to build:** 在训练与评估的整局运行边界上，让健康终局后的下一局复用常驻引擎进程，减少重复启动和预热；以明确的跨局清理契约保证与每局新进程的语义结果一致。

**Blocked by:** [01：固定代表集合与优化基线](01-baseline-and-regression-set.md)、[02：改进原生操作调度与选择续延](02-event-driven-operations.md)

**Status:** ready-for-agent

规格：[引擎优化：自动推进、IR 简化与调用性能](../spec.md)

## 实施范围

- 从 Python `GameSession` 当前每局 `close` / factory 的生命周期入手，在训练与评估入口复用现有客户端和进程管理能力；C# 已有重复 `start_run` 入口和 owned lifetime，但不能据此假定 `RunManager` 已完成跨局清理。
- 定义健康终局、可重新开局状态与进程退役条件，核实正常胜利和死亡后的退出、清理和重启顺序。逐项验证 `RunManager`、owned lifetime、待执行操作、事件订阅、选择状态和有关静态状态的跨局隔离。
- 保留训练轮次与游戏局数的区别：固定完整游戏动作量的采样边界不自动终止当前游戏，也不触发跨局清理；训练轨迹、奖励和后续状态不能串局。
- 对引擎错误、挂起、超时和真正的游戏截断建立安全处理，不能把异常记为正常死亡或将未确认清理的进程直接交给下一局。说明何时退役进程、如何保留结束原因和如何重新建立健康会话。
- 回放的 checkpoint 与恢复会话继续保持隔离。训练进程复用不能复用或重置另一恢复会话的 checkpoint、引用绑定和恢复次数预算，也不能破坏现有恢复 epoch 的失效语义；回放恢复期间不因训练复用逻辑擅自重启进程。
- 可按规格对 C# / Python 生命周期接口做破坏性的版本化重构，说明调用方与产物身份变化，保留旧产物而不删除。固定游戏构建 `24724944` 和 .NET 9，不升级游戏，不创建提交或外部发布。
- 复用 01 的当前工作区 fresh baseline、固定输入和性能分项，测量启动、预热、整局墙钟及适量内存证据；若规则纠偏改变结果，独立列出差异和依据，不把动作减少解释为性能提升。

## 验收标准

- [x] 领取前核对 01、02 的验收及完成记录；`ready-for-agent` 本身不表示依赖已解除。
- [x] 固定种子、启动/解锁配置和完整动作序列下，连续 N 局健康终局使用同一个引擎 PID；明确 N 和选择理由，覆盖多次跨局转换及正常胜利、死亡的清理边界。
- [x] 同一组 N 局与每局新进程的对照结果语义一致，包括合法选择、观察、完整游戏动作、结束原因和必要状态摘要；规范化随机 ref、revision、checkpoint 等运行时标识时保留对象身份、关联关系及作用域，不能忽略有意义的状态差异。
- [x] 定向检查证明待执行操作、事件回调、选择、owned lifetime、`RunManager` 和有关静态状态不串局；下一局没有上一局遗留回调、引用或结果。
- [x] 错误、挂起、超时和游戏截断具有明确结束原因与进程去留行为；故障后的下一局可安全开始，未完成轨迹不污染正常终局或下一局，训练轮次边界仍能接续同一局。
- [x] 代表性 checkpoint 恢复与恢复会话隔离检查通过，旧 epoch 的引用仍失效，恢复预算没有跨会话串接；未证明安全的回放路径继续采用隔离生命周期。
- [x] 报告相同语义工作量下每局新进程和常驻进程的墙钟、启动/预热拆分及必要内存变化，记录采样方法和实际收益或退化；不以少计完整游戏动作、漏执行或跳过验证宣称加速。
- [x] 与改动相称的生命周期、故障和真实引擎最小检查通过；实现、协议和产物版本可辨认，旧产物保留，最终固定回归子集对照交由 06 汇总验收。

## 完成记录

2026-10-14 完成本切片。默认 `reuse_engine=false` 保持每局新进程及既有 resume 签名；配置为 true 时纳入签名，训练与评估各 lane 仅在成功完成正常终局后保留 client，下一次 start_run 显式携带 reuse_completed_run=true。引擎 ready 能力版本必须是整数 1，不接受旧引擎默默忽略新字段。每局重新建立 run 与 simulator wrapper，保留同一个 PID；原生 owned lifetime、选择器、回调和 RunManager 均经空闲/所有权检查再清理。任何协议或原生失败永久禁用该进程的复用，Python 关闭客户端，不隐式重试同 seed。真正预算截断退役，采样轮次尾保持同一局；单局计数重置、累计动作指标保留。

- 最终原生候选 v3：71 文件源码 snapshot `9eed17262b622548889d865f9243d43c05f30de98682f6fc2445fbc55f91795f`，引擎 DLL `1919d24c7c7db558e8301909746f9d8fbf0d50b369e987d08ac8fe8fe576a716`，游戏 DLL `6e142d54e4abc39298b7f5df292905c4ef4c261d6b51afbde90e61f447c05711`，runtimeconfig `c910c613e67c34df6cc6895fc403058074a52e8c09f278ca30b61cad952d020b`，.NET 9.0.20/net9/LatestPatch/JIT delay 0。隔离构建 0 errors/16 既有 warnings；工作区原 DLL/obj 未覆盖。可用候选 `.local/diagnostics/native-run-reuse/engine-v3-portable` 与上述有效 DLL 字节完全相同，lib/localization 为实体文件，支持冻结和独立复播；正式 vendor 引擎需重建后再开启新配置。
- 原生新模块先 28/28，再补跨局引用/旧 revision 的受改及新增两项 2/2（共 29 个独立场景，未将两轮重复相加）。覆盖五角色同 PID 的正常死亡、真实 WinRun、正常 Reset 取消、任意/提前取消和 fault/pending 保留旧状态、SMITH 真选牌挂起、人工 HP0、typed flag、私有/checkpoint/诊断拒绝与永久 poison。先取消 task 或 native token 后再 Reset 的两反例在 v2 明确失败，v3 通过；不会事后给未知取消补正常结束证明。新增 metadata 使用弱引用，避免额外强保留上一 run 图。
- Python 相关 unit 89 passed/1 skipped；最后修复无状态 ObservationAdapter 被重建覆盖调用方 encode hook 的回归后，crystal 全文件（含原失败两 native 路径）、reuse 和 rollout 42/42 通过。适配器只有固定 build/ascension，无跨局缓存，保留其原实例及调用方 hook；新增检查确认 hook 跨两局读取的是新角色/seed/decision/floor。EngineClient 实际 transport mock 与 replay-control unit 63/63；修改文件 Ruff、strict mypy 通过。
- v3 既有操作生命周期、replay-control、simulator lifetime、reconstruction bookmark 和 Crystal Sphere 边界 84/84 通过，包括旧 epoch 失效、失败加载和恢复归属。私有恢复路径保持独立，未放宽 capture/checkpoint/restore 契约。五角色各五局 fresh 随机回归 25/25，0 crash/stuck/timeout，35.422s；正常死亡不计胜利覆盖。
- 同 DLL 三轮交替 paired 对照，N=6：一条 590 合法动作正常完整胜利（591 响应）后接五角色各一条固定 debug 死亡短局（每局 5 请求、2 end_turn），覆盖五次跨局转换、胜利至死亡以及角色切换。每轮 reuse 1 PID、fresh 6 PID；完整帧序列、请求/动作数量和终局全部一致，逐动作 guard 与固定 IR 一致。规范化使用跨整条局内 trace 的一一对象/revision 映射，仅重排原本按随机 ref 排序的隐藏 draw 实体，保留真实 deck/hand 顺序、实例关联和 revision 字段。此为固定正常命令路径对照，不冒充对旧包绑定实现的正式独立 audit。
- 三轮墙钟：reuse 5.9012/5.9044/5.5918s（均值±样本标准差 **5.7991±0.1795s**），fresh 11.1722/11.2857/11.0272s（**11.1617±0.1296s**），该固定六局工作量减少约 **48.0%**。正常胜利路径约 3.43–3.48s；后续 debug 死亡路径仅用于生命周期与启动成本检查，不能外推正式训练吞吐。ready/start/路径分项及计时代码身份见 `run-reuse-validation/v3/round-*.json` 与 `identity.json`。计时只调用 EngineClient/固定命令，随后训练侧 adapter 修正不在该路径；原测量源码身份保持原值，未重新标记当前完整工作区为已测。
- 每轮子进程高水位 RSS（macOS RUSAGE_CHILDREN 最大值，不是累计和）：reuse 157.81/170.97/166.90MB，fresh 164.81/166.46/164.40MB。没有稳定的内存下降结论，也未测长训练的内存趋势。另一次不计时同 PID N=6 trace 中，各局 UUID 对象 ref 和 revision 集合与所有此前局交集均 0；真实 EngineClient 对新局仍合法的旧 prefix 配旧 revision 提交，验证 stdin 零写入、当前 frame/原生状态和动作计数不变。
- 完整 pytest 曾对早期 v1 候选运行：1300 passed/5 failed/2 skipped（22m24s）。两项是本轮 adapter 回归，已修复且原失败测试通过；一项是验证副本的 lib/localization 使用目录 symlink，冻结时未枚举依赖，缺 0Harmony，改用字节相同的实体文件副本后 batch 的编译/缓存/来源移除后独立复播测试通过（19.89s）。两项 nested_begin/entropy 是上一切片已还原起点证明的非 Discard 元数据 dirty 差异，未混作本轮回归、未回退用户源码。本轮未将 v1 全量结果写成 v3 全量绿色；v3 的相关充分补查如上，未重复整套无关检查。
- 规范与规格双轴审查完成，主代理核对最终差异、取消因果和完整证据。按本票约定不创建 Git 提交或外部发布，既有其他 dirty 改动保留。03 自动推进与 06 固定代表集合最终验收仍未完成；不启动正式训练、不扩大至 40/399 来源。

主要可复核记录：`.local/diagnostics/native-run-reuse/`（v1/v2/v3 身份、原生测试和胜局重开）与 `.local/diagnostics/run-reuse-validation/`（分版本性能、跨局身份、随机回归、v1 全量及 v3 定向、portable 依赖布局和 batch 验收）。

## Comments

- 2026-10-13：仅发布任务，未实施、未运行引擎或基准。`ready-for-agent` 是 triage 状态，不代表完成或依赖已解除；后续完成时核对验收项并记录验证结果与完成日期。
- 2026-10-13：继续实施 04。首段按用户要求仅修改源码及轻量 fake/static checks，不运行真实引擎或覆盖后台使用的 DLL；用户随后解除测试限制，开始隔离构建与定向原生验收。新增 `reuse_engine=false` 配置，默认仍每局新进程；启用时要求 ready 中 `run_reuse_version=1`，下一局使用 typed `start_run.reuse_completed_run=true`。正常终局且无原生/协议失败才允许释放旧 owned lifetime、原生清理并创建新 simulator wrapper；错误、挂起、真正预算截断与私有回放/恢复路径不复用。采样轮次尾部不重开游戏，局内动作计数重置、训练累计动作计数保留。未验证的跨局语义/性能项目不预先填写完成。
- 定向原生检查发现两项真实差异并按来源适配：TestMode 会跳过死亡时的 OnEnded(false)，因此新增独立弱 NativeDefeats 证明，仅在真实玩家 Kill 成功完成、仍属同一 run 且原生已终局时记录，不修改既有胜利/终局投影或 evidence；正常战斗 Reset 会取消回合循环，不能将所有 TaskCanceledException 视为故障。取消适配要求具体 task、turn state、run、token 和成功完成的原生 Reset 关联，未知取消、真正异常或未完成任务仍拒绝。最初 v1 五死亡跨角色复用通过，但正常 590 动作胜局后的复用遭取消门禁拒绝，记录于 `run-reuse-validation/round-1-reuse-repro.*`；不以早期短路径成功掩盖该失败。修正使用新的隔离候选，旧候选源码/DLL 保持原身份。
