# 05 地图构造与同观察判断复用

**What to build:** 复用不变地图拓扑及同一观察构造内已经计算的无目标CanPlay结果，减少每动作重复构造和查询。

**Blocked by:** 01 冻结基线与分解真实成本

**Status:** ready-for-agent

规格：[路径重放器后续性能优化与搜索回退复用](../spec.md)

## 实施范围

- current/visited保持即时；显式处理地图变化、幕切换、来源恢复、run和会话变化。
- 逐目标判断保留独立语义，不跨动作缓存可出牌判断。

## 验收标准

- [x] 相关变化边界下全观察及合法动作与原实现相同。
- [x] A→B→A会话、恢复后状态不使用陈旧缓存。
- [x] 核实判断无副作用且参数一致，不能证明时明确保留原行为。
- [x] 分配/构造或真实路径计时有对照；无收益变体不默认启用。

## Comments

- 2026-10-17：依据用户要求建立，测试边界已由用户确认。尚未实施；领取前核对阻塞任务的完成记录，完成时补验证结果与日期。
- 2026-10-17：实施完成。`AutoSpireObservation.cs` 与新 `ObservationMapProjection.cs` 复用地图行；每次检查实际节点类型、坐标和有序子节点，动态更新 current/visited，run/map 身份或 act 改变即失效，删除消失节点。owner 使用弱引用，避免缓存保留已结束的完整 run；返回过的行保持不可变。`Observation.Checks` 独立差分检查覆盖 A→B→A、幕变化、恢复、原位拓扑修改、节点增删及 owner GC，构建零警告、检查通过。60 节点、1000 次稳定投影分配从 55,358,264 降到 624,000 字节。
- 2026-10-17：同观察 CanPlay 复用仅在 replayEvidence 内启用，使用该次手牌投影已计算的原始结果；逐目标仍调用 IsValidTarget，普通 CLI 的 CanPlayTargeting 及 CombatState 查询保持原行为。对固定游戏 DLL（SHA256 `6e142d54e4abc39298b7f5df292905c4ef4c261d6b51afbde90e61f447c05711`）反编译核对 CanPlayTargeting 等于 IsValidTarget 后 CanPlay，并检查所有 ShouldPlay、IsPlayable、费用 modifier overrides 与所调用 helper，没有状态写入或 RNG；证据适用于当前固定版本，未来游戏/模组更新需重审。
- 2026-10-17：隔离 native 构建成功（已有项目警告，无本任务新增警告）。最终弱引用版本用冻结 Python/运行时顺序验证 ab86→4e53→ab86→6c56，858/1100/858/867 个完整逐指令观察摘要均与 01 基线相同，覆盖同进程来源切换、20 次恢复和 transfer；动作/战斗计数也一致。证据在 `.local/replay-performance-next/issue05/final-session-restores.json`、`final-native-sha256.json`，纯读审计在同目录 `*-audit.cs`。生产 vendor DLL 尚未统一重建。
- 2026-10-17：初版三轮 ab86 端到端 old 为 6.013/5.159/5.132 秒，new 为 5.009/5.402/4.871 秒；有噪声和单轮回退，不宣称稳定全局收益，也不宣称 CanPlay 独立收益。保留依据是明确的地图分配减少与冗余纯查询消除；最终版本完成正确性复验，未将初版计时当作最终版本精确性能基线。
