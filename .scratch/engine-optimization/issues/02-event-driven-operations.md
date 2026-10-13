# 02：改进原生操作调度与选择续延

**What to build:** 统一现有原生操作的推进、挂起、唤醒和失败传播，减少靠固定等待推测完成的成本，并保证连续选择与恢复边界正确。

**Blocked by:** [01：固定代表集合与优化基线](01-baseline-and-regression-set.md)

**Status:** ready-for-agent

规格：[引擎优化](../spec.md)。

## 实施范围

- 核实 AutoSpireOperations、Runtime 的同步上下文/等待/Yield 适配、选择器和奖励请求的调用关系。当前仍有 Task.Run、Sleep 轮询及共享奖励选择状态，不能机械删除线程切换或所有等待。
- 在现有协调入口上收敛操作生命周期，通过任务完成、待选择、队列工作或原生稳定事件唤醒；处理跨线程队列、重入及丢失唤醒。可重构实现，但不并存竞争的调度器。
- 从事件操作到选牌再到后续事件/奖励的窄路径验证，再扩展到实际受影响路径。先清理旧选择状态再恢复执行，保留父操作、嵌套选择和下一次请求。
- 超时、挂起、非法输入与原生失败可区分；未确认完成不能发布稳定决策、伪终局或调用完成回调。失败、取消和重试不重复执行资源效果。
- 保留 Task.Yield/Harmony、游戏同步上下文和回调顺序的真实要求；不通过省略游戏规则、扩大超时或静默默认选择提速。

## 验收标准

- [x] 已修改路径以可解释的事件/任务信号推进，必要剩余轮询有明确原因；同步队列与选择交接的线程安全和重入边界已验证。
- [x] 连续两次以上选牌、事件后续奖励、商店删牌或奖励嵌套代表路径保持选择归属，效果仅执行一次且下一决策稳定。
- [x] 原生异常、操作未完成、非法选择、挂起期间不相容动作以及必要超时/丢失唤醒反例得到明确处理，不能伪装成功。
- [x] 检查点保存与加载生命周期未放宽；等待变化不跳过恢复机会，不将后台任务结果补证早先未完成的边界。
- [x] 相关 C# 构建、操作/选择测试及真实代表回放通过；提供相同条件的等待/路径耗时对照，不预先宣称事件驱动一定提速。
- [x] 记录完成日期、验证范围和剩余适配限制。

## 完成记录

2026-10-13 完成操作调度切片。01 冻结源码仍使用 Sleep 轮询及未同步的队列；本次继续实施开始时，工作区已经有部分 signal/publication/原生动作跟踪代码。保留并验收这些已有实现，本轮新增修复为跨线程 drain 安装并恢复 SynchronizationContext.Current，以及索引验证、取卡、解绑对同一 CardRequest 原子交接。开始时源码备份位于 `.local/data/engine-optimization/continuation-start/files/`；本轮增量与相对 01 的整个 02 改动分开核对。

- 使用 versioned OperationSignal 观察操作与原生动作任务完成、选择发布、同步队列及原生 turn/combat/reward 事件；统一 PumpUntil 的有界等待。固定 25ms fallback 保留，仅补偿 pinned 原生 executor idle/phase 等未发布每次变化的旗标。同步奖励选择的原生 API 仍是阻塞签名，保留 Task.Run 入口与最长 5 分钟 TCS 输入等待，不用静默默认选择替代。
- 同步队列锁内取得唯一执行权、锁外运行回调；选择 publication scope 完成来源 metadata handoff 才发布。选择先清理旧请求及其 evidence，再完成旧 TCS，保护下一次选择。publication 内部锁释放后才发 changed，未引入反向锁序。
- C# checks 覆盖并发 Post/Send、重入、回调异常与队列保留、500 并发 posts、check/wait 间通知、嵌套及失败的 publication。新增 Current 反例先失败再通过；正常及异常退出均恢复调用线程原 context。真实 Burst + Survivor 连续两次选牌，选项 3→2，完成后 block=16/手牌=1，重复选择拒绝，父操作仅执行 Burst 原生规则要求的两次 Survivor 效果且 lifetime 可正常释放。
- 真实相关 pytest `test_operation_lifecycle.py`、`test_crystal_sphere.py`、`test_engine_integration.py`、`test_engine_replay_control.py`、`test_reconstruction_bookmark.py` 共 95 passed（79.87s）。包括非法选择保留原请求、挂起期间不相容动作拒绝、来源归属 metadata、商店删牌仅收费/执行一次、事件连续奖励，以及检查点 ownership/epoch/代次/失败加载边界。未放宽任何 checkpoint schema 或校验。
- 原生选择续延 failure/canceled/hang 反例均明确 error，并拒绝释放未完成 lifetime。适配限制：游戏 build 24724944 会记录 inner TaskCanceledException，却既不完成外层 GameAction，也不发布 Exception；此情形按未完成 timeout 拒绝成功，无法即时辨认隐藏取消原因，不靠私有状态猜测补证。已知异常仍按原异常传播。
- 当前工作区 C# 构建 9 警告/0 错误；仅 02 必要源码的 vendor HEAD 隔离候选构建 16 警告/0 错误；Operations.Checks 构建 0 警告/0 错误，三类 checks 全通过。完整 pytest 与五角色全局随机回归由主代理在整合输出切片后另行验收，不将它们预写为已通过。

同条件原生路径比较使用冻结 Python、相同 590 条完整合法命令包 `6f7d841fbdf0bb23`，正常首次开局、每轮新进程、串行各 3 次；保留所有 guard、命令数及健康胜利终局，不读来源或搜索。两侧均无 DelayMs=0 参数、仍用原 writer。重新测量基线墙钟均值/样本标准差 **5.581±0.075s**，02 候选 **4.355±0.022s**，此固定路径耗时减少约 **22.0%**；请求往返累计 **3.650±0.071→2.465±0.019s**，Python guard/循环 **1.931→1.891s**。ready 均值 **0.064→0.089s**，没有启动提速结论。子进程最大高水位 RSS **158.0→157.3MB**，不是并发 RSS 总和。两侧健康终局后的第二次 start_run 仍为 `State is already set`，脚本因此返回 1；该拒绝延迟不计作成功复用，留给 04。原始记录为 `.local/data/engine-optimization/task02/{baseline,candidate}-protocol-timing.json`、`protocol-comparison.json`，候选源码与 01 差异身份为 `candidate-source-diff.json`。不把此单路径收益外推到固定 40 来源或正式训练。

从 01 固定性能子集按原顺序取前三条长局来源 `47dd89c69061c173`、`eac0a9b9ef5496f5`、`e7bf60e773297572`，冻结 Python 与 02+05（UTF-8 writer、LatestPatch、DelayMs=0）组合候选完成新编译/内置验证及额外独立 audit：**3 原生完整胜利、3/3 内置验证、3/3 audit passed、0 audit error、75 战斗**。三来源动作数、IR 各类型指令数、搜索次数、coverage 与 01 完全一致，不因提早中止减少工作量。预算仍 64/40/240s、3 workers、reuse=false、failures diagnostics；batch 墙钟 38.445s、audit 墙钟 20.345s，仅作整合正确性证据，不与历史不同运行窗口估算收益。产物及绑定快照位于 `.local/data/engine-optimization/task02/integrated-run/`，快照 ID `1aa0530adc132946acf5a73af497dd117aad19c665d8a23daa0766b5860a366a`；`integrated-comparison.json` 保存逐来源工作量对照及快照逐文件重验。40 来源最终前后对照及迁移验收仍属 06，03 自动推进与 04 复用未由此完成。

## Comments

- 2026-10-13：仅发布任务，尚未实施。作为自动推进和健康终局进程复用的生命周期前置；现有先清理旧选择再恢复的修复必须保留。

- 2026-10-13：继续核实工作区已有 02 部分实现并补齐跨线程 context 与选择原子交接；实际验证及固定路径结果见上述完成记录。保留 triage 状态，不提交其他 replay-rewrite dirty 改动。

- 2026-10-13 整合回归补充：完整 pytest 暴露已有 choice-context probe 依赖的兼容入口。本轮删除 `ResolvePending(collection)` 导致 gate 的 NullReferenceException；已有部分实现的 Action 构造器缺失公开零参入口，foreign probe 得到 MissingMethodException。已恢复公开零参构造（foreign selector 无 signal owner）及安全集合 Resolve：在同一 CardRequest 锁内按 ReferenceEquals 确认成员、拒绝重复与不合法数量，先清 metadata/解绑再锁外完成。原 probe 的 overlap/direct_begin 还实证需要已退出失败 publication 后的 native cleanup；可信集合 API 因此只拒绝仍 active 的 publication，外部 ByIndices 继续要求完整 IsReady，公共 dispatcher 仍传播 publication failure，不能用集合 API替代协议输入。
- 补修后仅 02 的 vendor HEAD 隔离候选 choice-context 全文件 **24 passed（24.45s）**；当前工作区相关 operation-lifecycle **11 passed（32.93s）**。当前工作区 choice-context 为 **22 passed/2 failed**，剩余 nested_begin/entropy 均为本轮开始前已存在的非 Discard 来源 metadata 扩展，02 候选保留 HEAD 的 Discard 条件；未回退该其他 dirty 改动。日志及源码身份见 `.local/data/engine-optimization/task02/compatibility-*.log`、`compatibility-source-identity.json`。新增兼容入口不改变已测 owned ByIndices 方法，已逐字节确认其方法体一致；原计时及绑定产物快照保持原身份，不将补修后的不同源码伪写成已测构建。

### 主代理最终整合记录

- 2026-10-13：完整 pytest 在正确 .NET 缓存环境下运行，原始结果 1216 passed / 19 failed / 2 skipped。首轮漏设 `DOTNET_CLI_HOME`、`NUGET_PACKAGES` 后已中止；最小复现是 CLI 首次使用尝试创建受限的用户目录，未据该错误配置判断产品行为。最终检查环境使用 `.local/runtime/dotnet-home` 与 `.local/cache/nuget`。
- 自家选牌兼容问题补修后，HEAD 任务候选 choice-context 24/24、当前工作区 operation-lifecycle 11/11 通过。旧生命周期夹具反射已替换字段，改用真实 Post/Send 阻塞并保留队列不被释放过程消费、恢复后仅执行一次的断言；RNG 夹具按当前与旧版本的实际 DLL 分别编译，保留原轨迹比较。两文件定向 15/15 与新增 guards 单项通过。
- listener_throw 故障后通过 SetPlayer(empty) 申请稳定帧的旧观测方式与新错误契约冲突；不能清除原生 action failure 伪造成功。验证改用原生 append-only timeline/pending snapshot 与既有 projector 读取纯诊断证据，不创建 decision 或保存帧；新增原 play 与被拒绝观察均传播原始异常的断言，保留 faulted incomplete、无 complete、pending 空及游标连续检查，整文件 16/16 通过。生产失败门控未放宽。
- 子仓库要求的五角色各五局随机回归完成 25/25，均正常死亡/game_over，无崩溃、卡死或协议超时；不将随机策略结果当作胜利覆盖。Ruff 与基准/本轮新增两个公开协议测试的 strict mypy 通过；修改前全项目 mypy 已有 242 errors / 22 files，未将局部类型检查当全项目通过。
- Standards 与 Spec 双轴审查包括兼容补修和三份夹具，无实质发现。全量原始结果不是补修后的新全量绿色结果；定向补查仅支持上述范围。两项非 Discard metadata 工作区差异没有混入本次任务候选，也没有回退用户的相关源码。全部测试与归因日志位于 `.local/data/engine-optimization/final-checks/logs/`。

- 元数据差异的实际起点对照：隔离还原 `continuation-start` 的 8 个生产文件，保留当时 `frame != null` 扩展与 `LatestPatch`、移除本轮 DelayMs 参数，71 个源码文件身份可校验。两 owned 节点 nested_begin/entropy 同样 2 failed（3.45s），原错一致，证明确实本轮开始即存在。还原副本构建 16 warnings / 0 errors，不修改用户源码或冻结 01；详见 `task02/before-continuation-source-identity.json` 和 `before-continuation-choice-context.log`。
