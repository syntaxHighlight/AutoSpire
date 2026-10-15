# v0.111.0 解锁依赖 DAG

2026-10-15。依据本地实际游戏 DLL 的只读反编译：SHA256 `6e142d54e4abc39298b7f5df292905c4ef4c261d6b51afbde90e61f447c05711`。不以网页章节排列或内部数字编号推断依赖。无生产代码修改、无游戏回归批次；反编译最多 4 并发。

## 1. 槽位展开：实际 57 节点、56 条边

边 A→B 的含义仅为：揭示 A 时，`GetTimelineExpansion()` 展开 B 的槽位。**不是完成 A 的挑战才允许统计 B，也不是 B 自动解锁。** 条件可以先达成，进入 `ObtainedNoSlot` 状态。图由全部 57 个 Epoch 类提取；唯一根 Neow、所有节点可拓扑排序，未发现环。角色组的 2～7 是六个并列叶节点，没有 2→3→4→5→6→7 的槽位链。

```mermaid
flowchart TD
    Colorless1Epoch --> Potion1Epoch
    Colorless1Epoch --> Relic1Epoch
    Colorless1Epoch --> UnderdocksEpoch
    Defect1Epoch --> Defect2Epoch
    Defect1Epoch --> Defect3Epoch
    Defect1Epoch --> Defect4Epoch
    Defect1Epoch --> Defect5Epoch
    Defect1Epoch --> Defect6Epoch
    Defect1Epoch --> Defect7Epoch
    Necrobinder1Epoch --> Necrobinder2Epoch
    Necrobinder1Epoch --> Necrobinder3Epoch
    Necrobinder1Epoch --> Necrobinder4Epoch
    Necrobinder1Epoch --> Necrobinder5Epoch
    Necrobinder1Epoch --> Necrobinder6Epoch
    Necrobinder1Epoch --> Necrobinder7Epoch
    Necrobinder1Epoch --> Defect1Epoch
    NeowEpoch --> Colorless1Epoch
    NeowEpoch --> CustomAndSeedsEpoch
    NeowEpoch --> DailyRunEpoch
    NeowEpoch --> DarvEpoch
    NeowEpoch --> Ironclad2Epoch
    NeowEpoch --> Ironclad3Epoch
    NeowEpoch --> Ironclad4Epoch
    NeowEpoch --> Ironclad5Epoch
    NeowEpoch --> Ironclad6Epoch
    NeowEpoch --> Ironclad7Epoch
    NeowEpoch --> OrobasEpoch
    NeowEpoch --> Silent1Epoch
    Potion2Epoch --> Act2BEpoch
    Potion2Epoch --> Colorless3Epoch
    Potion2Epoch --> Relic3Epoch
    Regent1Epoch --> Regent2Epoch
    Regent1Epoch --> Regent3Epoch
    Regent1Epoch --> Regent4Epoch
    Regent1Epoch --> Regent5Epoch
    Regent1Epoch --> Regent6Epoch
    Regent1Epoch --> Regent7Epoch
    Regent1Epoch --> Necrobinder1Epoch
    Relic3Epoch --> Act3BEpoch
    Relic3Epoch --> Colorless4Epoch
    Relic3Epoch --> Relic4Epoch
    Relic4Epoch --> Event1Epoch
    Relic4Epoch --> Colorless5Epoch
    Relic4Epoch --> Relic5Epoch
    Relic5Epoch --> Event2Epoch
    Relic5Epoch --> Event3Epoch
    Silent1Epoch --> Regent1Epoch
    Silent1Epoch --> Silent2Epoch
    Silent1Epoch --> Silent3Epoch
    Silent1Epoch --> Silent4Epoch
    Silent1Epoch --> Silent5Epoch
    Silent1Epoch --> Silent6Epoch
    Silent1Epoch --> Silent7Epoch
    UnderdocksEpoch --> Colorless2Epoch
    UnderdocksEpoch --> Relic2Epoch
    UnderdocksEpoch --> Potion2Epoch
```

## 2. 角色挑战条件：各自统计，流程可导出部分约束

对每个角色 X，实际获得条件如下。Ironclad 没有 X1 节点，默认可用；其他四个 X1 是角色解锁。

| 内部标识 | 获得条件 | 对内容池的影响 |
| --- | --- | --- |
| X2 | 击败第一幕首领 | 第一组角色卡牌 |
| X3 | 击败第二幕首领 | 第一组角色遗物 |
| X4 | 击败第三幕首领 | 角色药水 |
| X5 | 该角色累计击败 15 个精英 | 第二组角色卡牌 |
| X6 | 该角色累计击败 15 个首领 | 第二组角色遗物 |
| X7 | 该角色在 Ascension **恰为 1** 的对局胜利 | 第三组角色卡牌 |

原生按幕首领胜利、累计战斗统计和结算条件分别触发，不要求先检查 X3 已揭示才允许获得 X6。所有触发入口排除锁定成就/Epoch 的游戏模式。

下面是正常 Standard 流程的先后关系，**不是额外的槽位边**：

```mermaid
flowchart LR
    C[角色可用] --> B1[击败第一幕首领：X2]
    B1 --> B2[击败第二幕首领：X3]
    B2 --> B3[击败第三幕首领：X4]
    B3 --> A1[后续 A1 胜利：X7]
    C --> E15[累计 15 精英：X5]
    B1 --> B15[累计 15 首领：X6]
```

X3 和 X6 **没有固定先后关系**：可通关第二幕而未打满 15 首领；也可以反复打第一幕首领、从未通关第二幕。不能把两个遗物节点压成“零阶段/第一阶段/第二阶段”三态。挑战先后只在正常游戏、没有导入/控制台/修改进度等前提下约束获得历史；不能无条件套到原始 revealed 位集合。

角色槽位主链是 `Neow → Silent1 → Regent1 → Necrobinder1 → Defect1`。Neow 的揭示会把 Silent1 标为已获得并展开槽位；后面分别通过结束 Silent、Regent、Necrobinder 的一局来获得下一角色节点。对应角色节点还各自展开其 X2～X7。

## 3. 共享积分：18 项固定获得顺序

`ProgressState.GrantNextUnlock()` 总是获得 `AgnosticUnlockOrder` 中第一个尚未获得的节点。因此正常获得进度可表示为 0～18 的前缀，而不是 18 个独立开关。下面的边是**积分获得顺序**，与第 1 节槽位树的边不同。

```mermaid
flowchart LR
    Colorless1Epoch --> Relic1Epoch
    Relic1Epoch --> Potion1Epoch
    Potion1Epoch --> UnderdocksEpoch
    UnderdocksEpoch --> Colorless2Epoch
    Colorless2Epoch --> Relic2Epoch
    Relic2Epoch --> Potion2Epoch
    Potion2Epoch --> Act2BEpoch
    Act2BEpoch --> Colorless3Epoch
    Colorless3Epoch --> Relic3Epoch
    Relic3Epoch --> Act3BEpoch
    Act3BEpoch --> Colorless4Epoch
    Colorless4Epoch --> Relic4Epoch
    Relic4Epoch --> Event1Epoch
    Event1Epoch --> Colorless5Epoch
    Colorless5Epoch --> Relic5Epoch
    Relic5Epoch --> Event2Epoch
    Event2Epoch --> Event3Epoch
```

| 顺序 | 节点 | 本档分数阈值 |
| --- | --- | --- |
| 1 | Colorless1Epoch | 200 |
| 2 | Relic1Epoch | 500 |
| 3 | Potion1Epoch | 750 |
| 4 | UnderdocksEpoch | 1000 |
| 5 | Colorless2Epoch | 1250 |
| 6 | Relic2Epoch | 1500 |
| 7 | Potion2Epoch | 1600 |
| 8 | Act2BEpoch | 1700 |
| 9 | Colorless3Epoch | 1800 |
| 10 | Relic3Epoch | 1900 |
| 11 | Act3BEpoch | 2000 |
| 12 | Colorless4Epoch | 2100 |
| 13 | Relic4Epoch | 2200 |
| 14 | Event1Epoch | 2300 |
| 15 | Colorless5Epoch | 2400 |
| 16 | Relic5Epoch | 2500 |
| 17 | Event2Epoch | 2500 |
| 18 | Event3Epoch | 2500 |

这些是每档阈值，不是累计总分门槛。当前 `NGameOverScreen.AnimateScoreBar` 还限制一次结算最多推进一档，并将超过下一档的溢出截到阈值减 1。因此不能简单累加来源总分推断账号阶段。前缀约束首先适用于 obtained；实际内容池读取 revealed，还要结合时间线揭示流程。

## 4. 条件、槽位、实际生效必须分开

```mermaid
flowchart LR
    T[挑战达成或积分获得] --> O[Obtained / ObtainedNoSlot]
    P[父节点揭示] --> S[目标槽位可用]
    O --> J{已获得且槽位可达}
    S --> J
    J --> R[时间线揭示：Revealed]
    R --> U[下一局构建 UnlockState]
    U --> G[候选池、生成与 RNG 消费]
```

`UnlockState(ProgressState)` 仅取 `EpochState.Revealed` 的 ID，同时保存 `encounters_seen` 和 `number_of_runs`。获得节点不等于当前正在运行的对局立刻改变候选池。未知来源只给 seed/最终计数时，不能自动把挑战推断、槽位存在和已生效混成同一布尔值。

## 5. 其他分支及对初始化求解的含义

Neow 直接展开 CustomAndSeeds、DailyRun、Darv、Orobas。其获得条件分别是：胜利结算时账号累计胜利至少 3；胜利结算且所有角色有统计记录；所有其他 Ancient 都有统计记录；所有角色都有统计记录。Daily 与 Orobas 条件有关联，但槽位上是并列节点。统计记录条件来自代码，不能替换为单纯“角色已经解锁”。

用于候选剪枝时：先区分当前角色的两组遗物（4 个组合），共享积分用合法前缀建模，再处理相关揭示状态和独立 Ancient 条件。角色是否可用又会影响可用角色卡池，不能把全部账号解锁只简化成两组遗物。`encounters_seen`、`number_of_runs` 不属于这 57 个节点，仍可能影响发现顺序修正。不要把 obtained 的前缀、挑战逻辑蕴含或内部编号错误地当作 revealed 集合的无条件约束。

依据：`EpochModel.AllEpochs/AgnosticUnlocks`；各 Epoch 的 `GetTimelineExpansion/QueueUnlocks`；`ProgressState.ObtainEpoch/GrantNextUnlock/UnlockSlot/RevealEpoch`；`ProgressSaveManager.ObtainCharUnlockEpoch/CheckFifteenElitesDefeatedEpoch/CheckFifteenBossesDefeatedEpoch/CheckAscensionOneCompleted/UpdateEpochsPostRun/GetRevealableEpochs`；`UnlockState(ProgressState)`；`NGameOverScreen.AnimateScoreBar`。临时反编译资料在忽略目录 `.local/diagnostics/unlock-dag/`，不随仓库提交。
