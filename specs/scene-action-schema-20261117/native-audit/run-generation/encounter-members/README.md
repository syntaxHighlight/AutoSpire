# 遭遇与怪物的登记、取得和初始构成

本文中的 `src/schema/` 和 `tests/schema/` 指向历史实现与用例，可从退役前的提交定位。 [历史证据与提交](../../../../../reports/rebuild-evidence.md#node-诊断与历史用例)

固定原版 Steam build `24724944`，程序集 SHA-256 `9cb4f1ad8c9f284aa8fec3122ffd6d780bbf543d875c817abdd12ff63fbf12b4`，MVID `57785517-0b16-42b9-8b36-bad6fb28384b`。范围为可自然创建的普通单人局，各幕、A0–A10、无 modifier。保存的旧版或外部 ID 可经存档解析，另列边界。逐条的原版身份、入口、生成次序与引用偏移在 [成员表](members.tsv)。

共享的战斗激活、金币与奖励、保存以及可查阅内容见 [遭遇方法审计](encounter-rules.md) 和 [原版方法及调用索引](rules.tsv)。

| 登记类别 | 核对结果 |
| --- | --- |
| 98 个遭遇 | 80 个幕内战斗，7 个事件战斗，1 个终章布景，1 个存档占位，8 个 Mock，1 个仅有登记的常规命名定义。 |
| 87 个实战初始构成 | 66 项按固定顺序生成且无列出的实例设置，14 项固定构成并设置首招、角色或初始生命，7 项随机组合或排列。 |
| 126 个怪物 | 97 个能由实战的初始生成器产生，另有 10 个在对应实战的 `AllPossibleMonsters` 中但不由初始生成器产生。1 个是终章布景，6 个属于 `Monsters.Mocks`，余 12 个无普通遭遇初始入口。 |

## 普通遭遇怎样真正进入战斗

四个幕具体类型的 `GenerateAllEncounters` 提供 Overgrowth 22、Underdocks 20、Hive 20、Glory 18 个互不重名的候选。该成员范围包括首次运行覆盖所用的全部遭遇。弱怪、常规怪、精英、Boss 分别沿幕池、袋及选 Boss 的原生规则取得。原版初始档案强制顺序、Boss 发现优先、A10 第二 Boss、问号消费普通怪及不推进精英计数的根房间规则见 [共同生成规则](../README.md#全部幕池遭遇)。12 个 Boss 初始生成体全部固定；3 个 Glory Boss 也是 A10 第二 Boss 的候选，排除首 Boss。跨两场不共享敌人实例和初始构成。Boss 内部转阶段属于当场战斗，不能等同于 A10 的第二场。

`RunManager.EnterMapPointInternal` 先按点种类、教学门和问号规则得到实际房间，再由 `CreateRoom` 从 `State.Act.PullNextEncounter` 取得可变副本。普通根房间才消费对应的幕队列。活跃战斗事件从真实选项调用 `EventModel.EnterCombatWithoutExitingEvent<T>`，绕过幕队列并保留父事件关系。五个事件的七场实战由 Battleworn Dummy 三档、Dense Vegetation 的 Fight、Fake Merchant 的 Attack、Punch Off 的 Fight，以及 The Lantern Key 的后续 Fight 取得。The Architect 使用自己的 `CanonicalEncounter` 生成一个 Architect 布景角色，其终章推进调用独立胜利入口。四幕加 `ModelDb.EventEncounters` 只有 85 个遭遇。Dense Vegetation、Punch Off 和终章的 ID 由各自事件直接引用，均不在这个目录。原版 Bestiary 走该目录，图鉴缺席不说明战斗不可取得。 [事件入口与后继](../README.md#事件遭遇与终局)

`EncounterModel.GenerateMonstersWithSlots` 默认用 run seed、总楼层和遭遇 ID 的确定性散列建立专用 Rng，然后运行各个 `GenerateMonsters`。在普通 `CombatRoom.StartCombat` 中，生成序列的每个可变怪物用给定 slot 建立敌方 Creature，并把该开场序列写入当前房间历史。事件可能先建立舞台所需怪物，随后激活同一场战斗。存档的预完成房间会重建背景与奖励，不重放一场活跃战斗。当前实战动作仍取当步活跃、可被该动作选中的原生目标。表中的位置来自生成元组或声明槽位，不能替代屏幕坐标或动作地址。

其余十个遭遇的具体入口如下。

- `DeprecatedEncounter` 由 `SaveUtil.EncounterOrDeprecated @ IL_000a` 在查不到存档 ID 时取得，生成空队列。 `RoomSet.FromSave` 从普通队列和精英队列过滤该占位类，`ActModel.ValidateRoomsAfterLoad` 另修复第一或第二 Boss。它不进入新局池。
- 八个 Mock 均声明 `IsMock=true`，四幕、当前事件战斗、目录与注册器之外的实际具体类型调用均未引用。
- `TunnelerNormal` 仍有可执行生成体。首个 Chomper 设 `ScreamFirst`，随后是 Tunneler。固定 build 的登记器外无具体 IL 类型或规范 ID 引用，活跃池使用 `TunnelerWeak` 和 `ChompersNormal`。带有已知该 ID 的外部存档或调试输入是另一取得渠道。

## 决策会看到的差别

七项随机构成已在表中逐场表示。BowlbugsNormal 从最多一只的三种 worker 中依次取两只，固定 Rock 在 first。BowlbugsWeak 保留 Rock 在 odd，even 只有 Egg 或 Nectar。RubyRaiders 依次取五种中的三种，每种最多一只。SlimesNormal 的两只小史莱姆只交换相对次序，SlimesWeak 依次取两只不同小史莱姆并把随机中史莱姆插在中间。Flyconid 的同伴从两种中型史莱姆选一只。Slithering Strangler 的同伴分为 Jaxfruit、单只中史莱姆或两只独立抽取的小史莱姆，最后加入本体。两只小史莱姆可以同种。静态候选集合不能推出该次实际阵容、个体数或左右次序。

固定阵容也可以在生成时改变可见动作和生命。Decimillipede、两种 Scrolls of Biting 和 Two-Tailed Rats 按实例分配首招索引。两种 Corpse Slugs 走共享的首招排重辅助方法。Punch Off 给两只 Punch Construct 各自投 starting HP reduction，并让第一只从 Fast Punch 开始。表以方法和偏移列出设置位置。Dense Vegetation 从同一构造调用生成四只 Wriggler，逐一写其显式槽位并清除初始眩晕。Kaiser Crab 两个同场实体、The Kin 三个同场实体以及 Queen 两个同场实体均属于固定阵容，不能只从 Boss 主名生成单一目标。

`AllPossibleMonsters` 能包含初始空槽的未来敌人。Fabricator 开场只在 fabricator 槽出现，四类 bot 从 `Fabricator.defenseSpawns` 与 `aggroSpawns` 进入候选，之后才使用预留槽。Ovicopter 的蛋位、Fogmog 的 Eye with Teeth、The Obscura 的 Parafright、Living Fog 的 Gas Bomb、Gremlin Merc 的后续 Gremlins 均在成员表区分。战斗中还有不经过初始生成器的制造、召唤、增援和复活。表的怪物引用列只索引实际 `CreatureCmd.Add<T>` 与非遭遇的具体 `ModelDb.Monster<T>` 调用；后者也可能是图鉴、迁移和目录。未用这些静态参照宣告怪物招式或后续可达性已经完成。

Decimillipede 曾有一处呈现缺口。首节死亡且别的节段仍活时，`ReattachPower.AfterDeath` 将其切到 DeadState 并关闭 hitbox，`ShouldCreatureBeRemovedFromCombatAfterDeath` 保留实体。原版 `NCreature.AnimDie` 在需移除时才走淡出，`DecimillipedeSegment.ShouldFadeAfterDeath` 恒假，Phobia 模式还专门切换死亡贴图。原有 CLI 观察按 `IsAlive` 筛掉了稳定决策中可见但不可选的保留节段。 [实战动作回归](../../action-permissions/card-targets/README.md) · [身份连续性边界](../../ordered-continuity.md)

`native_visible_body_v1` 让已结算且队列为空的单人战斗另带 `retained_enemy_bodies`，只发布当前可见实体的引用、定义和槽位。原有 `enemies` 继续提供活敌索引与动作路由。范围还包含 Test Subject 活跃的 Adaptable 两阶段，以及有活主怪时被击倒的 Eye with Teeth 和 Parafright。前者的两次 Knocked Out 循环与后者的动画守门均保留原版节点，它们在此时也不会被 Doom 的独立动画移除。Waterfall Giant 的 Steam Eruption 死亡回调先把原对象恢复为无数字的无限血。Test Subject 最终阶段的 Painful Stabs 可以保留实体，但该次死亡会结束独怪战。DieForYou 属于玩家侧 Osty。其余三条均没有可发布的稳定敌方尸体。实际短回归用 `card_target_enemies` 一次走通首节击倒、不可选但可观察、中节继续保有目标索引 0、首次结束回合后仍留场、同实体复活。两种 wire 读回与冷存取复用该轨迹。Test Subject 和两种幻影已从固定原版动画与生命周期核实，实战回归只覆盖 Decimillipede。 [CLI 发布](../../../../../vendor/sts2-cli/src/Sts2Headless/AutoSpireRetainedEnemyBodies.cs) · 回归入口（`tests/schema/cli-observation.mjs`）

## 复验和仍待核实的义务

先按 [来源索引](../../README.md#重建) 生成同一原版的 `native-pool-roots.json`。使用 .NET SDK 和 Mono.Cecil 0.11.6 构建 [提取器](EncounterMembers.csproj)，用 .NET 9 运行 `EncounterMembers.dll <原版 DLL> <原版 pool roots JSON> <上级 members.tsv>`。stdout 应与本地 [成员表](members.tsv) 一致。本次验证将两类的 224 个 `id/full_type` 与中央 `registered-model` 行做双向比较，完全相同。只读程序集及现有池索引，未启动游戏或读取整个资源包。

表对 98 项遭遇的注册和普通新局入口完备。战斗行对照了初始实际工厂引用、元组次序及槽位，并以已核对的方法体解释七项随机构成和四槽循环。 `native_catalog` 对遭遇表示原版 `ModelDb.AllEncounters`，对怪物表示原版 `ModelDb.Monsters`。遭遇的 `declared_noninitial_or_all_possible` 列给全部声明怪物，怪物的同列给声明了它但不初始生成它的实战遭遇。怪物的 `variant_setup_or_other_encounters` 列给非普通实战遭遇来源。所有 126 行仍保留后续行为义务，尤其是行动状态机、初始生命与进阶、各阶段招式、受击与目标许可及原版遮蔽。对于无普通初始入口的 12 个，包含宠物、测试相关及存档兼容等线索，仍需沿各自构造确认。对 87 场的开始构成也不能外推到原版全部 UI 仍可见内容或 CLI 已完整发布。
