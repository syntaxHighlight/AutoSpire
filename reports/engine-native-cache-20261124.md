# 原生跨决策缓存实验

2026-11-24 · [perf-009](../issues/perf-009.md)

建议把 `CombatState.Creatures`、`PlayerCreatures` 和 `Players` 的只读快照列为下一项候选。固定战斗里，快照减少约 19% 的动作阶段调用线程分配和 7% 的公开观察分配。照搬上游的可变列表会污染后续读取。字符串归一在这段战斗很少发生，独立缓存未测得稳定收益。监听者池化有独立成本，但原版枚举的候选捕获时机和逐项检查有可复现的语义差异，暂缓。 [上游三个候选及公开存根](https://github.com/hmty-CHEN/AlphaDefect-Public/blob/068953d3f62278ab36cac62850b437f33a5ad3b3/engine/Sts2Headless/PerfPatches.cs#L31-L119)

## 样本和计量

在 arm64 macOS 用 .NET SDK 11.0.100 构建隔离 Release，用 .NET 9.0.20 运行。Headless DLL SHA-256 为 `3709a4370f78b6b160514d2adb682d847354c61dda6b3bb0d4fc4e675e555cad`，取自 bridge-016 查询复用改动前的工作树。各对照使用同一 headless DLL 和 Steam 24724944 的原版游戏 DLL，其 MVID 为 `57785517-0b16-42b9-8b36-bad6fb28384b`，SHA-256 为 `9cb4f1ad8c9f284aa8fec3122ffd6d780bbf543d875c817abdd12ff63fbf12b4`。

固定存活环境为 Ironclad、A0、种子 `perf-009-native`，按 `BASH, STRIKE_IRONCLAD, STRIKE_IRONCLAD, DEFEND_IRONCLAD, WHIRLWIND, DISMANTLE, DEFEND_IRONCLAD, STRIKE_IRONCLAD, WOUND` 设置牌组，进入 `NIBBITS_NORMAL`。行动循环按当前手牌顺序选择第一张可打出的非 Wound 牌，单体敌方目标取首个；每次打牌后结束回合。第 16 步到达终局。动作阶段计 `RunSimulator.ExecuteAction`，包括原生结算和基础决策展示。公开观察计同一后继的 `AddAutoSpireObservation`。各对照使用五个独立进程，交替正序和逆序运行，各丢弃前四步计时。字节数用 `GC.GetAllocatedBytesForCurrentThread`，异步线程分配不计。单独的计数进程安装 Harmony 前置计数器，启用探针的计时不参与对照。

所有 25 次回放逐步保存动作、公开后继及序列化 run/player RNG，规范化不透明引用，并按内容比较本来无序的抽牌堆卡片行。回放摘要全部为 `a36b45ac6a891add2e81167a720ab27f41ce7a50a6fc10431b06bb0d857c0688`。这是固定原版 headless 回放，选择、商店、跨局复用及 Godot 实机未覆盖。

## 调用与局部成本

计数为全部 16 步中探针观察到的方法入口。列表三行是嵌套调用，原版 `Players → PlayerCreatures → Creatures`，不能叠加三行成本。监听者是枚举器创建次数，run+combat 可能另起 combat 枚举，不能与 combat 行相加。微测从同一固定战斗起点，在一个敌人身上加 Vulnerable，预热 20,000 次后执行 100,000 次。数值为原版该方法的包含式成本，监听者微测完整消费枚举且不调用监听者回调。

| 原生入口 | 动作次数 | 观察次数 | ns/次 | B/次 |
| --- | ---: | ---: | ---: | ---: |
| `CombatState.Creatures` | 3,354 | 582 | 155 | 136 |
| `CombatState.PlayerCreatures` | 3,331 | 582 | 320 | 272 |
| `CombatState.Players` | 3,283 | 582 | 364 | 408 |
| `CombatState.HittableEnemies` | 0 | 0 | 5,461 | 2,368 |
| `Creature.IsHittable` | 75 | 75 | — | — |
| `StringHelper.Slugify` | 52 | 0 | 1,428 | 112 |
| `ModelId.ToString` | 307 | 376 | 8 | 64 |
| `CombatState.IterateHookListeners` | 2,367 | 582 | 854 | 1,056 |
| `RunState.IterateHookListeners` | 980 | 0 | 981 / 850 | 976 / 1,760 |

run 枚举的两项局部测量分别用 null child 与当前 combat child，完整枚举得到 13 与 25 个监听者。combat 枚举得到 16 个。开局、建模和首次观察合计另外调用 14,856 次 `Slugify`，其中包括原生模型库初始化，未单独测冷启动缓存。列表命中时只读快照约 61 ns、零分配。它把 combat 完整监听者遍历从 1,056 降到 648 B/次，无需缓存监听者。字符串缓存将 `Slugify("VulnerablePower")` 从约 1,428 ns、112 B 降到 21 ns、0 B。

原版 IL 中 `CombatState.IterateHookListeners` 的状态机读取 `Players`，其他读取来自回合进入、结束、死亡等引擎入口。基础战斗展示还直接读 `PlayerCreatures`。这里的公开展示用 `Enemies` 过滤存活，再按卡和目标的实际条件读 `Creature.IsHittable`。以纯列表对照测得 `Enemies.Where(IsAlive).ToList()` 约 63 ns、144 B/次。该列表与原生 `HittableEnemies` 具有不同规则。 [基础战斗展示](../vendor/sts2-cli/src/Sts2Headless/Presentation/RunSimulator.CombatState.cs) · [目标资格](../specs/scene-action-schema-20261117/native-audit/action-permissions/is-hittable.md)

`ModelDb.GetId` 走 `GetCategory → ModelId.SlugifyCategory → Slugify` 与 `GetEntry → Slugify`。原版 `Slugify` 调用 Trim、三次正则替换和 ToUpperInvariant。`ModelId.ToString` 仅拼接 Category、点和 Entry。该格式化是公开构造卡、敌人、效果和物品行时的另一处成本，独立于归一缓存。测得 `ModelDb.Power<VulnerablePower>().Id.ToString()` 为约 2,894 ns、344 B/次，Slug 缓存后为 1,178 ns、136 B/次。 [公开字段调用点](../vendor/sts2-cli/src/Sts2Headless/AutoSpireObservation.cs)

## 固定动作对照

每行是同一组 12 步的五次中位数。合计墙钟单独计算中位数，括号里为五次范围。缓存按 `CombatState` 弱键保存快照，每次命中按 `Allies`、`Enemies` 的引用与顺序核对；变化时构造新快照。只读版用 `AsReadOnly` 包装每个新列表。字符串版按原输入、Ordinal 比较、每线程 4,096 项封顶。

| 对照 | 动作 ms | 动作分配 B | 观察 ms | 观察分配 B | 合计 ms（范围） |
| --- | ---: | ---: | ---: | ---: | ---: |
| 原版 | 20.69 | 5,307,008 | 4.61 | 2,347,608 | 25.31（23.87–27.90） |
| 可变列表 | 18.73 | 4,275,624 | 4.14 | 2,177,544 | 22.74（21.00–37.47） |
| 只读列表 | 18.85 | 4,276,680 | 4.02 | 2,177,544 | 22.87（20.98–24.24） |
| 字符串归一 | 21.15 | 5,272,312 | 4.27 | 2,347,448 | 25.30（23.91–28.17） |
| 可变列表加字符串归一 | 18.32 | 4,271,648 | 4.18 | 2,177,544 | 22.38（21.65–24.08） |

只读快照在该单进程固定样本减少约 1.03 MB 动作分配及 0.17 MB 观察分配。合计墙钟中位数约少 2.44 ms，五次范围重叠。这测到 C# 采集命令内部的变化，未计 Protobuf、管道、宿主调度和模型，因此没有整局或训练吞吐结论。上一条收益也不能直接外推到帧内查询优化之后。

## 失效和取舍

- **生物列表。** 原版可将声明为 `IReadOnlyList<Creature>` 的返回值转换为 `IList<Creature>` 并清空，下一次读取仍有两个成员。上游式可变快照在同样操作后下一次读取为零。只读快照拒绝此次操作，后续仍有两个成员。两个缓存都能按对象身份和顺序识别原生添加、退场、解绑和敌方顺序变动，旧快照顺序保持。顺序夹具交换两个敌方槽名后走原版 `SortEnemiesBySlotName`。添加夹具走原版 `CreateCreature/AddCreature`，离开走 `CreatureEscaped`。零 HP 会令命中资格失效，生物和其监听者仍可留在清单中。采用只读快照前还需核对实际调用方对具体列表类型的假设、支持场景及热复用的行为，并在帧内基线上重复收益验收。本次实验未接入生产。 [原版实体连续性](../specs/scene-action-schema-20261117/native-audit/ordered-continuity.md)
- **字符串。** 局部归一明显提速，但这段真实战斗的稳定样本只有 36 次动作侧调用，观察侧零次，合计中位数持平。暂缓全局归一补丁。开局另有较大的调用次数，需单独区分一次模型库初始化、暖开和局内消费后才可判定收益。格式化为不同调用族，当前不引入跨决策注册表。
- **监听者。** 已开始的枚举仍会访问已经捕获、随后从附着生物移除的 power，新 power 只进入下一轮。移出生物且 `unattach=false` 时，旧枚举仍会访问其 monster，新枚举不再访问。使用 `unattach=true` 时，旧枚举也会跳过它。交换敌人顺序会改变后续枚举的监听者顺序。现有原版审计还覆盖跨异步暂停、run 加 child 的分段捕获和后续 Late 轮重新枚举。公开上游的池化是空安装存根，实作没有公开，且注释说明针对另一版本。共享或冻结整份监听者快照均不满足这些行为。暂缓池化，保留逐次构造及逐项检查。 [原版枚举边界](../specs/scene-action-schema-20261117/native-audit/rule-ledger/activation/README.md) · [公开存根](https://github.com/hmty-CHEN/AlphaDefect-Public/blob/068953d3f62278ab36cac62850b437f33a5ad3b3/engine/Sts2Headless/PerfPatches.cs#L79-L90)

## 复核入口

引擎基线从仓库根以 `dotnet build -c Release vendor/sts2-cli/src/Sts2Headless/Sts2Headless.csproj --artifacts-path "$scratch/engine" -p:NuGetAudit=false` 构建。隔离探针同样用 Release 和独立产物路径。记录时的本机探针位于 `/private/tmp/autospire-native-experiment.ja4WBh/probe`。以仓库内 `.local/runtime/dotnet/dotnet` 运行编译后的 `NativeProbe.dll`，参数为 `"$PWD/vendor/sts2-cli"` 和 `base`、`list`、`list-readonly`、`slug`、`both`、`counts`、`micro`、`micro-cached` 或 `micro-readonly`。探针只在其进程内装载补丁，当前工作树和活跃引擎构建没有变动。
