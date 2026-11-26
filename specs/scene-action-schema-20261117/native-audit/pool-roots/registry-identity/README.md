# 注册、模型身份与传输引用

固定 Steam build 24724944，原版 DLL SHA-256 `9cb4f1ad8c9f284aa8fec3122ffd6d780bbf543d875c817abdd12ff63fbf12b4`，MVID `57785517-0b16-42b9-8b36-bad6fb28384b`。[逐点表](sites.tsv)覆盖现有 `extras.json.modelDb` 的 71 项中剩余 40 项。按完整目标签名排除另一审计负责的 `Models.ModelDb::get_(AllCards|AllCardPools|AllPotions|AllPowers|DebugAfflictions|DebugEnchantments|All)()` 31 项。这里仍纳入这些 getter 方法体内对其他目标的直接操作数。索引中的方法引用也包括 `ldftn`。拿到方法地址和执行回调分别看调用者。

40 项现均已说明局部用途及在固定原版普通单人、无模组配置中的入口。原先待核的七项分为六个辅助调用点和一个模型 ID 数据包解码点。前六个在此配置没有执行来源。后一个在联网消息及显式加载回放文件时有实际消费者。这里核对调用点可达性，玩家可见字段仍由具体场景的展示来源决定。

## 实际依赖链

- **共享注册与身份。** 原版 `OneTimeInitialization.ExecuteEssential` 在 VeryEarly 后初始化资源、语言和程序集环境，调用 `ModelDb.Init`。没有显式类型数组时，`AllAbstractModelSubtypes` 合并代码生成的 `AbstractModelSubtypes.All` 与已载模组的实际子类。默认的单人无模组配置也经过这个枚举，模组分支当时没有额外类型。`GetId(Type)` 查找 AbstractModel 下最外层类别并生成类别与条目，`AbstractModel` 构造时防止已有 canonical ID 被另一实例占用，`Init` 将构造结果写入共享 canonical 字典。这些步骤不产生该玩家已获得的牌、已激活的生物能力或本次随机候选。常规无模组的池也可以经过 `ConcatModelsFromMods` 外层，只有明确加入了模组类型的池才会调用其 `GetId` 委托。Fork 启动显式逐个调用 Inject，原版正常启动此处调用 Init。 [fork 启动入口](../../../../../vendor/sts2-cli/src/Sts2Headless/Runtime/RunSimulator.Initialization.cs#L78) · [固定原版牌源](../../run-generation/card-sources/README.md)
- **预载与真实当局对象。** `ModelDb.Preload` 从 `ExecuteDeferred` 的非编辑器分支读取成就定义和 Powers 等目录。注册与预载不会把成就赋给玩家。`DebugEnchantments` 的两个被追踪内层位置也可经常规 `PreloadManager.GetRunAssetPaths` 到达，实际用于收集附魔资源。BadgeModels 的读取不同。`RunState.CreateShared` 对这批定义逐个建可变副本，普通开局及原版载入会走同一共享构造。RunState 和 CombatState 的监听链可枚举实际运行对象。终局 `NGameOverScreen.AnimateBadges` 另由 `ScoreUtility.GetBadges` 从 `BadgePool.CreateAll` 按胜负、人数和实际取得条件过滤，实际获章可显示并可写档案。这两个 badge 路径不能互相替代，更不能把整个 canonical 列表复制为公开终局奖励。 [原版监听者来源](../../rule-ledger/activation/README.md)
- **包序列。** 普通启动构建模型类别／条目 ID、动作及消息类型缓存。ID 映射同时服务写包和读包。下表沿读包入口核对反向映射。
- **调试对象。** `ApplyPowerConsoleCmd` 补全查询 canonical；命令实际施加能力要经过活战斗、参数和目标检查。`NDevConsole._Ready` 根据 editor、TestMode、运行模组或 FullConsole 设置注册 DebugOnly 命令。`MockSkillCard` 根据测试牌的 powerType 创建可变能力并调用原生命令。普通无调试发牌路径见[测试对象与原版池限制](../mock-operands/README.md)。

## 六处辅助操作的调用边界

六行来自五个静态方法。`ModelDb.Inject` 有两个行内调用，先 `Contains(type)`，仅在缺项时取 `GetId(type)`、构造类型并放入字典。`Contains` 自身用 `GetId` 查键。`Remove` 用同一键删除。`DebugOrb` 对请求的类型查 canonical 并转型。`ReflectionHelper.GetSubtypesFromAssembly` 过滤调用方传入的程序集。原版启动走 `ModelDb.Init` 与 `GetSubtypesFromList(AllTypes/ModTypes, …)`；fork 的 `RunSimulator.Initialization` 确实进入 `Inject`。[fork 引擎入口](../../../../../vendor/sts2-cli/src/Sts2Headless/Runtime/RunSimulator.Initialization.cs#L83)

[固定 DLL 反查](trace.csx)遍历所有方法体的成员操作数，包含直接调用、取函数地址及方法 token。五方法合计只有 `ModelDb.Inject@0001 → ModelDb.Contains(Type)` 一条入边。Steam arm64 同目录其余 185 个托管 DLL 的程序集引用表亦没有反向引用 sts2。再核实可绕过普通调用边的入口。

| 可能的入口 | 固定原版的实际分派 |
| --- | --- |
| 反射按名选方法 | 全程序集 `Type.GetMethod` 的 12 处操作数中，10 处在 `OneTimeInitialization.PrewarmJit`，对 IPacketSerializable、INetMessage、PacketReader、PacketWriter 的固定方法调用 `RuntimeHelpers.PrepareMethod`。另外两处由 `ModManager.CallModInitializer` 按模组初始化特性找方法，程序集唯一的 `MethodBase.Invoke` 就在此处。无模组配置没有这种初始化对象。 |
| 委托、运行时绑定 | 唯一的 `Delegate.DynamicInvoke` 在 `ModManager.InvokeOnModDetected` 通知订阅者。五方法没有取地址操作数。原版方法体无 `calli`、`Type.InvokeMember`、按名 `Delegate.CreateDelegate`、C# 运行时 binder 或 `Expression.Call` 指令目标。 |
| Godot 及序列化 | 两个声明类型均为继承 System.Object 的静态类，接口数为零，类与目标方法的注册特性只见 nullable 元数据。Godot 生成的同名字符串只有 `NPotionPopup.MethodName.Remove` 与 `NHoverTipSet.MethodName.Remove`，由各自节点处理。原版序列化器接收具体 DTO；预热的接口分母不含这两个静态类。 |

以上结论限定在固定无模组发行版的普通入口。外部测试可以直接调用公开 API，模组能注入任意新调用者。

## 单人磁盘读写、回放与校验和

目标是 `PacketReaderExtensions.ReadModelIdAssumingType<T>@0059 → ModelDb.GetCategoryType(typeof(T))`。29 处方法操作数直接指向该扩展，包括两个转发辅助以及存档 DTO、网络消息、战斗状态等类型的 `Deserialize(PacketReader)`。只有读到非 none 条目才执行目标指令。全 DLL 的 `PacketReader` 构造指令固定为下列六处。此类型的显式类型 token 仅预热使用。

| 构造入口（IL 偏移） | 实际负载及配置 |
| --- | --- |
| `SerializableMapDrawingsJsonConverter.Read@003c` | 普通单人继续局可以静默读包。`RunManager.ToSave` 从实际地图 UI 取笔迹；`NMapDrawings.GetSerializableMapDrawings` 连空笔迹也返回 DTO。`RunSaveManager.LoadRunSave@000c` 经 MigrationManager 读 JSON，源生成的 `MegaCritSerializerContext.SerializableRunPropInit@152f` 给这一个属性装 converter。已有属性时 base64／gzip 解包为 `SerializableMapDrawings → SerializablePlayerMapDrawings → SerializableMapDrawingLine`，分别读取列表、玩家 ulong、布尔标志、点数和坐标。整个分支无模型 ID。 |
| `SteamLeaderboardStrategy.UnpackScoreDetails@0027` | 提取 Steam 成绩详细信息时，把 32 位槽重新组成平台玩家 ID，reader 只读 ulong。 |
| `NetClientGameService..ctor@0001`、`NetHostGameService..ctor@0001` | 收包回调重置 reader，握手另行处理，其余经 `NetMessageBus.TryDeserializeMessage` 按已注册消息类型执行 Deserialize。含模型的数据可到达目标。普通开局和继续局的 `SetUpNewSingleplayer/SetUpSavedSingleplayer` 都构造 NetSingleplayerGameService，其发送与处理器注册方法为空。 |
| `NMultiplayerTest.LoadReplay@0026`、`WriteReplayAsSave@0026` | 调试界面注册“播放回放”和“转为存档”的文件选择回调。两者都在 @0039 读 `CombatReplay`，即使文件仅含一名玩家也会解模型。例如 `CombatReplay.Deserialize@00a2 → SerializableRun.Deserialize@0095 → SerializablePlayer.Deserialize@0010` 读角色 ID。原生回放启动另建 NetReplayGameService，普通载入存档没有打开此类回放文件的入边。 |

普通单人来源还包括两条真正执行的**写**路径。`RunManager.InitializeShared` 在 TestMode 关闭时启用校验和及回放。战斗内 `SendPostActionChecksum` 和若干回合／房间边界可产生校验和，`ChecksumTracker.GenerateChecksum(NetFullCombatState)` 通过 PacketWriter 写状态、补齐尾比特并对有效字节求 XXHash32。`CheckAgainstReplayChecksum` 仅在已经装入回放校验列表时比较内存条目，唯一设置该列表的调用者是 `NMultiplayerTest.RunReplay`。进入地图节点时可记录初态，动作、选择和校验和加入内存回放；`CleanUp` 对正在记录的回放调用 `WriteReplay`，以 PacketWriter 写匿名化数据到 `replays/latest.mcr`。上述流程不会把刚写的字节再次交给模型 ID 解码器。

## 复算

用[现有 NativeExtra](../../README.md#重建)从固定原版 DLL 生成 `extras.json`。在本目录运行下列命令，第一参数为生成文件。它按完整目标以及总账同样的调用者和十六进制偏移双向比对，不用方法名独立消重。

```sh
node --input-type=module - "$extras_json" <<'JS'
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
const { Mvid, modelDb } = JSON.parse(readFileSync(process.argv[2], 'utf8'));
assert.equal(Mvid, '57785517-0b16-42b9-8b36-bad6fb28384b');
assert.equal(modelDb.length, 71);
const other = /Models\.ModelDb::get_(AllCards|AllCardPools|AllPotions|AllPowers|DebugAfflictions|DebugEnchantments|All)\(\)$/;
const compact = text => text.replaceAll('MegaCrit.Sts2.Core.', '').replaceAll('System.Collections.Generic.', 'scg.');
const expected = modelDb.filter(row => !other.test(row.Target))
  .map(row => compact(row.Caller) + '@' + row.Offset.toString(16).padStart(4, '0') + '\t' + row.Target);
assert.equal(expected.length, 40);
assert.equal(new Set(expected).size, 40);
const rows = readFileSync('sites.tsv', 'utf8').trimEnd().split('\n').slice(1).map(line => line.split('\t'));
assert(rows.every(row => row.length === 5));
assert.deepEqual(rows.map(row => row.slice(0, 2).join('\t')).sort(), expected.sort());
assert(rows.every(row => row[4] === 'explained'));
JS
```

可在临时目录复查反射入口、类型与名称操作数、读包构造分母。`trace.csx` 是与现有 NativeExtra 共用 Mono.Cecil 依赖的 C# 顶层程序。保持源码扩展名可避免它被上一级 NativePoolRoots 项目自动编译。

```sh
work=$(mktemp -d)
cp ../../extras/NativeExtra.csproj "$work/Trace.csproj"
cp trace.csx "$work/Program.cs"
dotnet build "$work/Trace.csproj" -p:CecilDll="$cecil_dll" -o "$work/out"
dotnet "$work/out/Trace.dll" "$original_game_dll" "$steam_arm64_managed_dir"
```

复查数据流可用 ILSpy 的 `-t` 读取上表中的完整声明类型，`-il` 复核方法及偏移。本次只读取程序集、已有来源清单及固定代码，没有读取存档、回放文件或采集真实对局。
