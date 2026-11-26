# Rolling Boulder 的碰撞与伤害结算

Steam build `24724944` 的原版 Godot 进程实测了一波 Kaiser Crab 落石。两爪各有 1 HP、0 格挡和 Crab Rage，落石伤害为 1。原版先击杀 Crusher，随后 Rocket 在自己的碰撞前获得 99 格挡，最终以 1 HP、98 格挡存活。相同条件的 TestMode 批量伤害会先把两爪都打到 0 HP。现有采集继续用 `rolling_boulder_multi_target_batch_v1` 标记进入多目标批量分支的整局。 [原生来源](../../README.md) · [运行时取证](../../../../../vendor/sts2-cli/src/Sts2Headless/Headless/Compatibility/RollingBoulderFidelity.cs)

## 坐标和扫描顺序

`KaiserCrabBoss.GenerateMonsters` 按 Crusher、Rocket 创建两只敌人并赋予固定槽位。`NCombatRoom.PositionCreaturesWithSlots` 使用 Marker2D 的全局位置，`NCreature._Ready` 把战斗视觉根节点挂到对应的 creature 节点并归零其局部位置。两个敌人各自属于独立怪物类型，`RandomizeEnemyScalesAndHues` 不对它们使用同型多怪缩放。

| 槽位 | Marker2D 坐标 | Bounds 横向局部宽度 |
| --- | --- | ---: |
| Crusher | (136, 736) | 457 |
| Rocket | (1856, 712) | 431 |

`NRollingBoulderVfx.PlayAnim` 对每个实际过程帧累加 `velocity.X × delta`。水平初速为 `Lerp(600, 1000, d / (d + 40)) / Lerp(0.5, 0.25, d / (d + 40))`，其中 `d` 是伤害。比较门槛为当前 `Visuals.GlobalPosition.X − Bounds.Size.X / 2`。两爪使用共同父节点缩放且位置静止时，Rocket 的门槛比 Crusher 大 `1720 × s + 13`，其中 `s` 是父节点有效横向缩放。原版巨蟹相机倍率为 0.75，未触发视口缩窄时相差 1,303 逻辑单位。这个距离只给出静止布局的碰撞先后。若同一帧越过两个门槛，原版仍按 `HittableEnemies` 创建时的名单逐个发信号。某个节点已从 `NCombatRoom` 的活跃列表移除时，滚石略过该目标。

以上三个资源合计读取 2,153 字节正文。复算时运行 `node layout.mjs <固定版 PCK>`，工具检查原版目录 SHA-256 及各正文的 MD5，只读取上述场景。VFX 和战斗容器另对照 `scenes/vfx/vfx_rolling_boulder.tscn`、`scenes/rooms/combat_room.tscn`。 [PCK 节点复算](layout.mjs) · [TestMode 分支位置](../combat-models.tsv)

## 原生回调和对照

`RollingBoulderPower.AfterPlayerTurnStart` 的图形分支收到 `HitCreature` 后把单目标 `DoDamage` 的任务加入列表，然后继续扫描。收到 `Finished` 后才等待全部伤害任务。伤害先扣格挡及 HP，再走受击、伤害、死亡回调和移除。批量调用先处理所有目标的格挡和扣血，之后依次处理结果，最后才调用 `Kill`。

在两爪没有其他伤害效果的受控例中，单次受击的 `TriggerAnim` 等待参数为零。第一只爪死亡后，另一只爪的 `CrabRagePower.AfterDeath` 先等待 `PowerCmd.Apply<StrengthPower>`，再调用 `GainBlock`。新施加的可见 Strength 先记在存活爪上，随后按战斗速度等待 Normal 0.25 秒、Fast 0.1 秒或 Instant 立即继续。入格挡发生在 `GainBlock` 自身的等待之前。若第二次命中先把 Rocket 打到 0 HP，之后恢复的 `GainBlock` 会跳过已经死亡的目标。已有 Strength 的分支还会刷新原生意图。

聚焦原生检查从同一遭遇创建两只 1 HP、零格挡、各有 Crab Rage 的爪，使用与滚石一致的 1 点非强化伤害。让 Crusher 的单目标伤害任务先结算时，Rocket 先获得 6 力量和 99 格挡，随后扣 1 格挡，留在 1 HP。批量伤害则让两只爪都归零。用例运行原生 `CreatureCmd.Damage` 与死亡回调，固定夹具只给出两种结算端点。已有普通与紧凑传输夹具保留单目标不标记、实际多目标标记、末帧记号持续和新局隔离。 [原生检查 `rolling_boulder_fidelity`](../../../../../vendor/sts2-cli/tests/Observation.Checks/NativeRollingBoulderFidelityChecks.cs)

## Normal 单波原生实测

使用原版 macOS arm64 Godot `4.5.1-m.14 (custom_build)`、游戏 `v0.111.0`，`sts2.dll` SHA-256 为 `9cb4f1ad8c9f284aa8fec3122ffd6d780bbf543d875c817abdd12ff63fbf12b4`。Godot 用 `--headless --resolution 1440x900 --max-fps 60` 启动，`TestMode=false`、战斗速度为 Normal。原版 PCK 确实创建了 Kaiser Crab 的 `NCombatRoom`、两只敌方节点和 `NRollingBoulderVfx`。

[探针](Probe.cs)由游戏自身加载的本地 DLL 启动。它用原生开局入口创建 `shouldSave:false` 的单人局，通过 `EnterRoomDebug` 进入实际遭遇。在战斗进入可操作状态后，探针将两爪置为 1 HP，沿原生 `PowerCmd.Apply` 加一层落石，主动调用一次原生 `AfterPlayerTurnStart`。它订阅 `SceneTree.NodeAdded`、落石的 `HitCreature` 和 `Finished`，以及怪物的 HP 与格挡信号。原版 DLL、PCK、伤害处理和时钟均保留，记录达到波次结束即退出。此处是控制战斗初态后实测原版碰撞，未要求在自然牌序中取得低血量或从上一回合触发。

| 原版过程帧 | 观察 |
| ---: | --- |
| 436 | 波次开始。Crusher 的世界 X 为 342、宽度 457，Rocket 为 1,632、宽度 431。按源码换算，左边界相差 1,303。 |
| 437 | `HitCreature(CRUSHER)`，Crusher HP 从 1 到 0。 |
| 451 | Rocket 力量为 6，格挡从 0 到 99。 |
| 488 | `HitCreature(ROCKET)`，Rocket 格挡从 99 到 98，HP 仍为 1。 |
| 548 | VFX 发 `Finished`，原生波次任务汇合完成，落石从 1 增至 6，Rocket 保持 1 HP、98 格挡、6 力量。 |

两次实际命中间隔为 847.00 毫秒，Rocket 加格挡比第二次命中早 616.89 毫秒。[事件记录](normal-wave.jsonl)保留探针的 11 条原生事件，启动行只替换了临时档案路径前缀。SHA-256 为 `16b2cfd16bef7cd851635782aa6e44628adf6d626d86edafd0d856a46673a483`。执行 `node verify-wave.mjs` 可从保存的记录核对帧序、边界距离、格挡与最终状态。 [记录检查](verify-wave.mjs)

### 隔离与复现入口

实测只启动 APFS 写时复制的临时原版应用副本。另设临时 `HOME`、XDG 数据与配置目录、`TMPDIR`，通过 `--force-steam=off` 关闭 Steam。macOS 沙箱禁止网络和读取真实主目录，并将写入限制在临时副本所在目录。启动记录确认 Godot 的 `OS.GetUserDataDir()` 落在隔离 HOME 内。带夹具的成功进程退出码为 0。

沙箱模板如下。用 `sandbox-exec -f` 加载规则，`REAL_HOME` 和 `PROBE_ROOT` 分别传真实主目录和隔离根，再在沙箱内以空环境配置上述临时目录。Godot 日志也写到隔离根。

```scheme
(version 1)
(allow default)
(deny network*)
(deny file-read* (subpath (param "REAL_HOME")))
(deny file-write*)
(allow file-write* (subpath (param "PROBE_ROOT")))
```

1. 使用支持 .NET 9 的 SDK 构建 [BoulderProbe.csproj](BoulderProbe.csproj)，将 `-p:GameLibraries=<副本>/Contents/Resources/data_sts2_macos_arm64` 指向固定原版的托管库。保留构建产物中的探针 DLL。
2. 先用同一个隔离根和 `--headless --force-steam=off --nomods --quit-after 420` 初始化临时档案。在临时 `OS.GetUserDataDir()/default/1/settings.save` 中设置 `mod_settings.mods_enabled=true`、`skip_intro_logo=true`、`seen_ea_disclaimer=true`，窗口大小设为 1440×900。在副本的 `Contents/MacOS/mods/BoulderProbe/` 中放入探针 DLL 和游戏的 DLL 模组清单。清单使用 `"id":"BoulderProbe"`、`"version":"0.0.1"`、`"has_dll":true`、`"has_pck":false` 和 `"affects_gameplay":false`。
3. 用同样的隔离策略和 `--headless --force-steam=off --resolution 1440x900 --max-fps 60 --quit-after 2400` 启动临时副本。探针发出一组 `BOULDER_PROBE` 行并退出。检查实测事件的因果顺序和两爪终态，逐帧编号及耗时会随运行变化。

### 结论范围

这次现场为一场受控战斗、一次 Normal 波次。无窗口运行使用原版场景、过程帧和碰撞信号，未采集渲染像素、逐帧增量或每次命中现场的精确碰撞 X。其他速度模式、视口缩放、受击震屏、节点移除、同一帧跨过双门槛以及并存的异步伤害效果仍可能改变顺序。按静态坐标逐个等待伤害或设置固定间隔都无法恢复这些时序。该用例证实原版与批量分支存在可见后继差异，整局采集隔离继续适用。

当前 CLI 的 Godot 替身对 `Connect`、`CallDeferred` 和 `ToSignal` 提供 ABI；连接不派发原生碰撞，信号等待器初始已完成。`NodeUtil.AwaitProcessFrame` 的原版实现需要真实 SceneTree 的过程帧和实际 delta，碰撞所用的敌方子节点也来自加载的 PackedScene。仅关闭 TestMode 会同时失去真实命中与完成时点。现有正控使用的原版 Godot 无窗口进程保留了这些条件，若采用该执行方式采集，需要从开局维持同一原生运行，再在稳定决策上接入动作及收据。当前整局训练资格仍按实际进入多目标批量路径判定。[连接与延迟调用](../../../../../vendor/sts2-cli/src/GodotStubs/Core.cs) · [信号等待器](../../../../../vendor/sts2-cli/src/GodotStubs/Types.cs)
