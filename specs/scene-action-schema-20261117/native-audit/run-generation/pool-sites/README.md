# 原版地图池引用的用途

复核 [运行生成索引](../README.md) 原有的 225 条 `pool-reference-site`。固定原版 Steam 24724944，MVID `57785517-0b16-42b9-8b36-bad6fb28384b`，DLL SHA-256 `9cb4f1ad8c9f284aa8fec3122ffd6d780bbf543d875c817abdd12ff63fbf12b4`。这个分母只含幕、事件、古神、遭遇及事件战斗相关成员的匹配引用。角色牌池和其他取得路径有[独立索引](../card-sources/)，无需从这 225 行推断。

[sites.tsv](sites.tsv) 每行保留完整调用方、IL 偏移、opcode 和实际目标签名。首列按总台账 `siteKey` 规则生成，可直接关联原 `pool-reference-site`。221 条的状态为 explained，说明该条引用本身的用途。3 条调试／控制台和 1 条测试 Mock 标 out_of_scope。该索引不声称每个引用在普通局、每个档案、每个种子都可到达。

| 规则 | 本批闭合的用途 |
|---|---|
| `011-POOL-ACT-SOURCE` | ModelDb 的幕顺序、按索引形成的批次、幕内遭遇／事件／古神名单、共享事件和共享古神目录。原生 `RunManager.GenerateRooms` 先为后续幕分配解锁后的共享古神子集。每幕再将事件与共享池合并，按 epoch 过滤，按遭遇类型与弱怪属性定序。查询到某个定义不构成对未来房间的揭示。 |
| `011-POOL-ACT-SELECT` | `ActModel.GetRandomList` 使用带解锁和档案已见状态的原生 seeded 首幕选择。默认列表按每幕索引取首项。`StartRunLobby.BeginRunLocally` 另用 `GetAct(Act1)` 对明确设置的第一幕作替换，再把整份实际幕列表交给 BeginRun。 |
| `011-POOL-EPOCH`、`011-POOL-DISCOVERY` | Neow、Orobas、Darv 的有条件入口，Event1–3 对三个事件的过滤，首见 Boss 优先顺序，以及指定角色累计 15 次 Boss 胜利的 epoch 检查。Boss 优先表和成就读取均复用实际幕定义，各自有独立运行条件。 |
| `011-POOL-ROOM-SUBMIT` | 具体战斗回调、寻找实参的同一回调、泛型委托包装，以及 `RunManager.EnterNextAct` 进入 Architect 终章事件房。事件战斗先向 synchronizer 提交实际遭遇、奖励、恢复标记，再由全员 ready 分支建设实际 CombatRoom。记录调用的功能，各回调何时合法由实际事件页决定。 |
| `011-POOL-LAYOUT`、`011-POOL-DISPLAY` | 事件战斗布局初始化、可选项数值缩放、没有 run 的界面兜底、奖品说明的来源标签。它们可影响展示或给真正战斗提供状态，但不等价于开始战斗。 |
| `011-POOL-CATALOG`、`011-POOL-SAVE` | ModelDb 汇总目录、Bestiary、古神遗物收藏和旧档已废弃的 ID。NullRunState 的 Overgrowth 是空状态替代。读档或显示旧死亡文字时选 fallback 不会新建该遭遇。 |
| `011-POOL-OVERRIDE`、`011-POOL-REWARD` | Lantern Key 的 `ModifyNextEvent` 可改下一事件为 WarHistorianRepy。Neow's Bones 读取 Neow 的遗物选项批次作为奖励来源。两处不能按普通事件名单的抽取处理。 |
| `011-POOL-DEBUG`、`011-POOL-TEST` | 调试地图、跳幕和标幕已发现的控制台入口、Mock 透传的开放泛型。归类不等于引擎无法在对应测试或调试配置调用。 |

## 容易误判的引用

- Battleworn Dummy 初始页面三次取 V1 遭遇，其中 Setting2 和 Setting3 仍用各自的怪物基础 HP。三个 V1 引用只把遭遇上下文传给 `Creature.ScaleHpForMultiplayer`。真正的 Setting1、2、3 分别取并提交 V1、V2、V3，要求战后恢复事件。
- `EventCombatSynchronizer.InitializeForEvent` 在 Combat 布局分支先检查 canonical，再克隆并构造布景状态。Punch Off 与 The Lantern Key 进入 Fight 时可复用它。Architect 同样构造 Combat 布景，终章回调走 `RunManager.WinRun`，没有提交该布景遭遇为战斗。
- `ModelDb.EventEncounters` 列出的五项是额外目录，`ModelDb.AllEncounters`、怪物汇总与图鉴可读取。Dense Vegetation 与 Punch Off 的实际提交各有直接入口，可出现在玩家路径，即使不在该五项目录。图鉴另为 Hive 的 Decimillipede 构造复合条目。
- `NeowsBones.AfterObtained` 物化 Neow 已声明的遗物候选，筛选该玩家可用且排除自身，再抽成奖励。该定义引用不是重进 Neow 的入口。`SwipePower.BeforeDeath` 只用 ThievingHopperWeak 的 ID 给返还牌的奖励说明标来源。
- `MapRoom.EnterInternal` 在非 TestMode、无 run 的 UI 分支才拿 Overgrowth 兜底。它不会开一个 Overgrowth 关卡。`StartRunLobby.GetAct` 的同一个定义 lookup 可用于真实设置覆盖，差别来自调用结果的去向。

## 复算

先按 [原生池根索引](../../pool-roots/) 从固定 DLL 生成 `native-pool-roots.json`，也可复用已经保存的同身份索引。使用 Mono.Cecil 0.11.6。工具将现成索引与该 DLL 独立扫描的 owner、调用方法、IL 偏移、opcode、目标、泛型实参双向对照，遇到遗漏、重复或未分类行即失败。

```sh
base=specs/scene-action-schema-20261117/native-audit/run-generation/pool-sites
scratch=$(mktemp -d)
dotnet build "$base/PoolSites.csproj" -p:AuditTarget=net11.0 \
  "-p:CecilDll=$CECIL_DLL" -o "$scratch/bin" -p:BaseIntermediateOutputPath="$scratch/obj/"
dotnet "$scratch/bin/PoolSites.dll" vendor/sts2-cli/lib/sts2.dll.original \
  "$pool_index" | cmp "$base/sites.tsv" -
```

该校验只读取固定 DLL 和现有池索引。房间的实际进入条件、奖励、后继与公开时间继续由对应来源审计。
