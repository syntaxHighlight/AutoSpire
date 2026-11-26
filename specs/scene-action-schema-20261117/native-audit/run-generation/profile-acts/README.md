# 原版档案选幕与房间生成

固定 Steam build 24724944。原版 `sts2.dll.original` SHA-256 为 `9cb4f1ad8c9f284aa8fec3122ffd6d780bbf543d875c817abdd12ff63fbf12b4`，MVID 为 `57785517-0b16-42b9-8b36-bad6fb28384b`。覆盖标准单人以档案解锁和发现记录自动选幕，再用本局真实解锁快照生成房间的路径。

## 候选与随机顺序

`StartRunLobby.BeginRunLocally` 用 seed 的 `StringHelper.GetDeterministicHashCode` 和流名 `act_selection` 构造原生 `Rng`。`ActModel.GetRandomList` 按 `ModelDb.ActsByIndex` 顺序访问槽和候选。`Overgrowth`、`Hive`、`Glory` 为所在幕的默认候选。`Underdocks` 另需 `UnderdocksEpoch` 已揭示。Obtained 与 Revealed 在该门槛下不同。单人找到可用、非默认且档案未发现的候选时，当幕立刻选它。没有这个优先候选时才从当前槽的所有已解锁候选均匀抽选。

| 首幕档案状态 | 首幕处理 | 三幕合计 `act_selection` 调用 |
| --- | --- | ---: |
| Underdocks 未解锁，含只取得 epoch 或仅有旧发现记录 | 从单项 Overgrowth 中抽选 | 3 |
| Underdocks 已解锁、未发现 | 直接选 Underdocks | 2 |
| Underdocks 已解锁、已发现 | 从 Overgrowth、Underdocks 依原生顺序抽选 | 3 |

原版 `Rng.NextItem` 对非空集合执行 `NextInt(0, count)`，单项也推进随机状态。第二、三幕各调用一次。CLI 档案路径复用原版模型、候选顺序、解锁谓词和 RNG 方法，在 TestMode 下执行原版标准单人的发现优先规则。选幕的结果留在运行状态内，由当前幕正常公开入口决定可见性。 [实现](../../../../../vendor/sts2-cli/src/Sts2Headless/AutoSpireProfileActs.cs)

## 出房间列表的原生顺序

`RunManager.SetUpNewSingleplayer` 先行初始化新局，然后只生成一次房间。`InitializeNewRun` 的 `StartedWithNeow` 取实际 `RunState.UnlockState` 中的 `NeowEpoch`。`GenerateRooms` 用同一个由玩家解锁聚合的快照选择事件、幕内与共享 Ancients。生成从 UpFront 随机流依序分配共享 Ancient、生成各幕房间并抽首个 Boss。随后 `ApplyDiscoveryOrderModifications` 用 `BossDiscoveryOrder` 的第一个未见项替换 Boss。`UnlockState.HasSeenEncounter` 查档案的有效遭遇键，零胜记录也足以跳过之前已见的 Boss。Overgrowth `NumberOfRuns == 0` 再给出原版 7 战斗、2 精英、2 事件前缀。A10 仅末幕另抽一个 Boss，候选排除已定案的第一 Boss。

TestMode 令 `RunManager.ShouldApplyTutorialModifications` 跳过上述发现调整，已决定的房间和第二 Boss 都可能因此不同。CLI 档案启动调用真实 `SetUpNewSingleplayer` 时暂置 RunManager 的原生 `ForceDiscoveryOrderModifications`，返回或抛出时恢复。`TestMode` 仍由正常运行时初始化拥有。房间顺序、随机操作、首局替换与双 Boss 均由原方法处理。`TryGetRoomTypeForTutorial` 有单独的条件，范围为 `MapPointType.Unassigned`，稳定地图问号的 Odds 路径独立。

## 对照方法

`Observation.Checks.dll <fork 目录> profile_acts` 使用上面身份的实际 DLL 和原生 `SaveManager` 内存档案。从 TestMode 默认关闭的进程调用原版 `ActModel.GetRandomList`，5 类档案状态各比较 32 个 seed。每次比较三个实际 ActModel 及完整 RNG 序列化状态，并验证已解锁、已发现档案能抽到两个首幕。

房间用三个种子覆盖初次运行的 Overgrowth、带已见 Boss 的 A10 Overgrowth 和 A10 Underdocks。原版 release 分支与正常初始化的 CLI TestMode 比较每幕的完整内部房间快照、UpFront RNG 和 Neow 标志。断言原版首跑前缀及二号 Boss 排除条件。快照只作测试内比较，输出只有通过记录。每组均止于生成，不进入完整局。 [专项验证](../../../../../vendor/sts2-cli/tests/Observation.Checks/NativeProfileActChecks.cs)
