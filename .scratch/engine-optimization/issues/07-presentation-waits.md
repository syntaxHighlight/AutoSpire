# 07：消除已确认的纯表现等待

**What to build:** 核查 pinned 原生游戏的动画等待，消除 headless 下仍实际等待、且只服务表现的延时，保留等待前后的游戏效果和操作边界。

**Blocked by:** [02：改进原生操作调度与选择续延](02-event-driven-operations.md)（已完成）

**Status:** ready-for-agent

规格：[引擎优化](../spec.md)。

## 实施范围

- 现有 Cmd.Wait 重载补丁、Godot timer/tween stub 已省掉主要表现等待，不把已有适配重复计为新收益。
- 对 Amalgamator.CombineStrikes/CombineDefends 中各一处 Task.Delay(300) 做精确适配：仅 TestMode 跳过这段表现等待，保持原生选牌、删牌、加牌、事件完成顺序。
- 校验 pinned async state machine 中的调用和延时常量，匹配漂移明确失败；不全局改写 Task.Delay，也不改暂停、超时、重试和输入等待。
- VFX 的 fire-and-forget 清理等待、循环动画和 RNG 消耗分别核查。未证实可达或没有吞吐收益的候选不强行加入补丁。

## 验收标准

- [x] 两条合成路径的选择边界、牌实例变化和完成决策保持一致，效果只执行一次。
- [x] 精确两处表现延时被替换；非 TestMode 行为保留，其他 Task.Delay 不受影响。
- [x] 同种子、同命令计时证据区分启动和选择后原生结算；不外推到全局吞吐。
- [x] 相关构建、定向原生测试和规定的五角色回归完成，差异经过审查。
- [x] 记录已排除及未确认的等待候选、实际验证范围和完成日期。

## 完成记录

2026-10-13 完成本切片。复用现有事件震屏适配的安装入口，将 transpiler 改为精确处理事件表现：仅在 Amalgamator 的两个合成状态机各替换一处 Task.Delay(int)，并要求调用前的常量恰为 300。原生 IL 除既有震屏适配及这两处调用外保持不变，保留指令标签和异步效果顺序。TestMode 返回 CompletedTask，非 TestMode 继续使用原 Task.Delay；缺失、重复或 301ms 常量均明确拒绝。不引入全局 Delay 补丁或新调度器。

- C# 构建通过；新增测试 3/3、既有 event_screen_shake 测试 3/3 通过。覆盖两条真实选牌边界、最少/最多两张且不可取消、删除所选物理 ref、保留同类未选实例、仅新增一张 Ultimate、事件完成至 map_select，以及原生 selection evidence 的同一实例关系。结构 probe 验证精确两处已安装替换、IL 保留、漂移拒绝、PunchOff 未扩散、普通 Task.Delay 及非 TestMode helper 仍等待。
- 新增 Python 测试的 Ruff 与 strict mypy 通过。采用最小相关补查，未再次运行上一切片已运行的全项目 pytest；不能将这些定向结果写成全项目绿色。规范与规格双轴审查均无实质发现；主代理核对完整生产差异、测试与计时结果。
- 有身份的重建对照：独立 baseline 副本保留当前其余源文件，仅恢复本切片文件到 vendor b44fb0d；两侧完整源码 manifest 仅该文件不同，runtimeconfig 相同（net9/LatestPatch/CallCountingDelayMs=0），有效 host .NET 9.0.20。候选 DLL `728df79809e312444948ec399887daa17087922f446ba448cfea905e7ea6bdc9`，baseline DLL `a9a4e318e3abaa8665e740bdb7397a33bbb4fd56b15e98341d10238b66bc414c`；原生 sts2.dll `6e142d54e4abc39298b7f5df292905c4ef4c261d6b51afbde90e61f447c05711`。候选有效 DLL 在测量前后未变，重建不覆盖工作区候选。
- 同 seed=presentation-waits、Ironclad、replay_evidence=true、allow_debug=true，每条事件路径每侧三个新进程；启动单独测量，不作启动收益结论。选择后的原生结算均值±样本标准差：CombineStrikes **314.354±4.159→8.141±0.309ms**，CombineDefends **313.957±2.948→8.709±0.626ms**，分别节省约 306/305ms。收益只适用于这两条合成续执行路径，不代表整局吞吐。六组 before/boundary/after 完整帧及原生证据经整条记录内统一一一 ref/revision 映射后完全相同；没有仅删除身份字段来掩盖关系变化。
- 可复核记录：`.local/diagnostics/presentation-waits/rebuilt-{baseline,candidate,comparison,identities}.json` 及测量/比较脚本。首轮未捕获旧 baseline DLL hash 后构建覆盖了该 DLL，原 `comparison.json` 保留这个限制；交付的性能结论采用随后有完整身份记录的重建对照，不给首轮数据补造 DLL 身份。

## Comments

- 2026-10-13：用户要求继续考虑消除纯动画延时。静态核查发现 Amalgamator 直接使用 Task.Delay(300)，绕过 Cmd.Wait；新切片只适配此确认路径。其他场景 VFX 的运行可达性另用隔离计数探针观察，不将探针计时当优化收益。
- 静态核查范围为当前游戏 DLL 的 Task.Delay/Thread.Sleep 调用。ActionExecutor.WaitForUnpause、CombatState 的取 creature 超时、网络和文件重试保留。NHellraiserVfx、NNightmareHandsVfx 及另九个有 Task.Delay 的 VFX 类型，其可见 Create 入口在 TestMode 返回 null；这些入口中的后台回收延时不是当前吞吐优化点。NSpriteAnimator 的循环动画不能通过清零 Delay 消除；NDecimillipedeRocksVfx 的播放链还消费 Rng.Chaotic，不能整个跳过。NGainEpochVfx 延后启动解锁动画且没有同样的 Create guard，需检查实际运行可达性；未证实这些场景节点会拖住当前操作前，不加入适配。
- 隔离的无行为变更 Harmony 计数探针跑两次固定 590 action / 637 IR instruction 胜利路径，均抵达 game_over 且 native_victory=true。每进程 NSpriteAnimator._Ready、NGainEpochVfx._Ready、NDecimillipedeRocksVfx._Ready 各 0 次，Cmd.Wait(float,bool) 23 次，带 CancellationToken 重载 0 次。仅证明这条样本未触达三个节点，不能外推其他遭遇/解锁路径；仍不加入这些候选补丁。其后健康终局的第二次 start_run 均报 State is already set，benchmark 因此记录 protocol_errors=2，此项属于未完成的 04，不能把重启失败写作完整协议通过。探针源与 DLL 身份、运行记录在 `.local/diagnostics/presentation-wait-probe-2026-10-13/report-final.json`，不使用计数探针计时估算收益。
- 候选五角色各五局原生随机回归：25/25 正常 game_over/死亡，0 crash/stuck/timeout；耗时 35.9s。日志 `.local/diagnostics/presentation-waits/native-random-25.log`；随机策略正常死亡不算胜利覆盖。
