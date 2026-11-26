# Ancient 遗物的原版取得根

Steam build `24724944` 的原版程序集注册了 299 个具体遗物模型，其中 102 个原生 `Rarity` 为 `Ancient`。其中 101 个有条件成立时可通过正常单人古神选项取得。Massive Scroll 是这一族内唯一在原版古神取得链查到的单人排除项，它要求局内玩家数大于一。Pandora’s Box 是正常 Darv 礼物，普通无修饰器的局满足其候选门。这里的计数仅说明取得根，遗物效果、媒体展示和每个种子实际抽取结果须另行取证。[102 个 ModelId 与完整原版成员](sites.tsv)

分母来自 `AbstractModelSubtypes::.cctor` 的实际注册类型及 `RelicModel` 继承链。逐项解析 `get_Rarity` 的 IL 常量和 `RelicRarity` 枚举，然后用同一 MVID 的原生索引匹配定义 ID，并与 299 项既有清单双向比较。100 项在 EventRelicPool，两项 Looming Fruit 和 Very Hot Cocoa 在 SharedRelicPool。二者仍通过各自真实古神发放。目录归属、图鉴展示和玩家可抽取的实际来源是彼此独立的证据。[固定定义库存](../../../../../data/static/definition-inventory.json)

## 古神如何发放

`AncientEventModel.GenerateInitialOptionsWrapper` 先应用 `Hook.ShouldAllowAncient`，再调用实局选项生产方法。设置 `DebugOption` 才会从广义 `AllPossibleOptions` 强行替换首项。实际礼物选项持有一件可变遗物，其选中回调在 `0600c97f@0023` 调用 `RelicCmd.Obtain`。该命令记录本格遗物选择、添加实际持有物、按是否可叠放移出袋子、登记本地已见并运行 `AfterObtained`。表中 `caller` 与 `target` 为完整签名，`offset` 是原版方法 token 加 IL 偏移。每个定义只选一条正常生产主来源，`qualifier` 是本次核实的个别条件，其余普通章程见下表。[古神和主幕分布的固定 IL](../../run-generation/pool-sites/sites.tsv)

| 原版古神 | Ancient 数量 | 实际取得条件 |
| --- | ---: | --- |
| Neow | 30 | 第一幕起点和相应 epoch。标准无修饰器的分支从 10 个负担选项抽一项，从 14 个正面选项及 6 个分支候选建立正面集合，再抽两项。分支候选各有可取值。负担可排除成对冲突，例如 Cursed Pearl 排除 Golden Pearl，Large Capsule 排除 Lava Rock 和 Small Capsule。两个列表均应用遗物实际的 `IsAllowedAtNeow`。 |
| Darv | 12 | DarvEpoch 将其加入共享古神，参与后来幕的实际选取。11 个静态候选组经 `GenerateInitialOptions` 按玩家过滤、逐组抽取后洗牌，再抽三项，或抽两项加已配置的 Dusty Tome。Pandora’s Box 的 `06003536@00ca` 属这一组，过滤条件是当前没有 `ClearsPlayerDeck` 修饰器。Ectoplasm 和 Sozu 仅在第二幕，Philosopher’s Stone 与 Velvet Choker 可在第二幕或更晚。 |
| Nonupeipe | 10 | Glory。九个普通候选，加上牌组至少有四张可附 Swift 的牌时启用 Beautiful Bracelet。洗牌取三。 |
| Orobas | 10 | Hive，受 OrobasEpoch 限定。三个分组各抽一个。Prismatic Gem 与按已解锁角色配置的 Sea Glass 作为随机分支加入第一组。第三组依据实际起始遗物或已持有的相应基础牌启用 Touch of Orobas 或 Archaic Tooth。两者都缺时是锁定占位，无法取得。持原始起始遗物与牌进入该路线可满足这些门槛。 |
| Pael | 10 | Hive，三个分组各抽一个。牌组至少三张可附 Goopy 时加入 Pael’s Claw，至少五张可移除牌时加入 Pael’s Tooth。第二组候选复制后加入 Pael’s Growth。无事件宠物才加入 Pael’s Legion。 |
| Tanx | 10 | Glory。九个普通候选，加上牌组至少有三张可附 Instinct 的牌时启用 Tri-Boomerang。洗牌取三。 |
| Tezcatara | 10 | Hive，分三组各抽一个。Nutritious Soup 需要牌组仍有 Basic Strike 标签的牌。同组还有 Very Hot Cocoa 和 Cookie。 |
| Vakuu | 10 | Glory，按三个分组各洗牌取首项。Sere Talon 选项标示九点最大生命代价。 |

Neow 的特殊门进一步区分档案与局状态。Kaleidoscope `06001f0c` 需要所有角色牌池已解锁，Scroll Boxes `060021f2` 需要当前解锁集合至少四张 Common 和两张 Uncommon 符合其取牌条件。Silver Crucible `0600223b` 与 Winged Boots `06002396` 通过本体 `IsAllowed` 要求单人。Massive Scroll 的相反门是 `06001fa6`。基类 `IsAllowedAtNeow` `06001bc5` 转调这些虚槽，Neow 的两个筛选调用分别是 `060035cd@0012`、`060035ce@0012`。

Neow’s Bones 确实把广义选项目录用作另一个真实取得源。它在 `06009ce8@0014` 用同一个 `IsAllowedAtNeow(owner)` 筛选，排除自己，洗牌后将两件已选遗物包装为奖励 `06002008@0007`，要求领取，再结算诅咒。它因此不能绕开 Massive Scroll 的单人门。Massive Scroll 的外部具体类型或字面 ID 命中只有 EventRelicPool 的 `060023bd@0283` 与 Neow 正面选项的 `060035c0@0099`。表中 `multiplayer_only` 限定固定原版正常取得链，覆盖这两个实际选项来源及下段已证的旁路边界。

## 不同的供应和恢复入口

| 入口 | 它实际能产生的情况 |
| --- | --- |
| 新局持有物 | `Player.PopulateStartingRelics` `0600508e@0032` 只克隆角色的明确起始遗物。该批 Ancient 在角色类型上无入边。 |
| 战后奖、商人、事件随机取得、挖掘 | `RelicFactory.PullNextRelicFromFront/Back` `06004f21@0017`、`06004f23@0017` 消费个人袋，袋装入时只保留 Common、Uncommon、Rare、Shop。调用者可指定稀有度或过滤。无覆盖时抽签只给 Common、Uncommon、Rare，耗尽则走下一普通档或 Circlet。Relic Trader 的新物品取个人袋 `0600361e@0021`，交易时才取得 `0600a65f@00a8`。被卖出的已持有物不是新货根。 |
| 宝箱与备用队列 | `RunManager.InitializeNewRun` `06000c3b@0030` 的共享袋用另一重载，按 SharedRelicPool 的实际内容分桶，确可装入上述两件 Ancient。宝箱 `0600151e@0077`、`0600151e@0090` 只使用正常稀有度抽签及普通 fallback，首箱教学另用固定的 Gorget。多人落选转移 `0600bb6a@0892` 只把已经发放物的同 ID 物品从其他玩家的袋移动到备用队列，正常单人没有第二个玩家。 |
| 事件和固定奖励 | 选项可以用固定模型或已经绑定的实际遗物，`RelicReward.OnSelect` 的 `0600998b@007f` 只发放该包装项。Toy Box 与 Pael’s Wing 从普通袋取。Crystal Sphere 通过 `06004fc6@0001` 构造普通袋奖励并指定随机流。Fake Merchant 用其仿品库存及固定 Rug，Doll Room、Drowning Beacon、Trash Heap 各自用确定的小集合。Neow’s Bones 是本次查到的以 Ancient 具体候选作普通动态奖励的特殊入口。 |
| 替换 | `RelicCmd.Replace` 的两个直接业务调用是 Sword of Stone `06009dc4@006f` 与 Touch of Orobas `06009dd8@0089`。前者给 Sword of Jade。后者先从实际起始遗物取得五个固定升级映射或 Circlet，再按该结果的 ID 取值。它也有明确的测试配置和存档字段，应分别按来历判断。 |
| ID 和旧资料 | `SaveUtil.RelicOrDeprecated` `06000789@0001`、库存 `0600508f@0076`、已序列化奖励 `06000f9f@00a6`、袋 `06000b9c@006b` 与多人消息 `060013c6@007b` 从传入 ID 恢复并保存已有来源。图鉴、图标、规则标签、统计及历史也读取广义目录或已有 ID，这些读出不会自行发一个未持有的遗物。这里核的是正常原生数据来源，外部提供的存档、测试重放和值注入可载入其他注册对象。 |
| 开发和测试 | `RelicConsoleCmd.Process` `060053f7@00e1` 从 `ModelDb.AllRelics` 按 ID 确实能发放目录中的 Ancient，包括 Massive Scroll。`RelicConsoleCmd` 继承 `DebugOnly=true`，`DevConsole` 注册受 editor、TestMode、模组或设置 FullConsole 控制。`DebugOption` 的唯一直接外部赋值来自 AncientConsoleCmd。`TestRngInjector` 有显式物品与稀有度覆盖，固定原版无直接设置调用者。开启上述配置或调用调试入口属于此处的范围外。 |

这份负证的边界是固定版本的正常角色、原生池、普通古神以及已枚举的发放和恢复入口。它支持 Massive Scroll 的已证单人排除，也保留外部 ID、多人、模组、其他版本和测试构造的边界。静态取得证据不会确定某个 seed 的古神顺序、玩家选择或效果运行后的显示。

## 复算

使用原版 SHA-256 `9cb4f1ad8c9f284aa8fec3122ffd6d780bbf543d875c817abdd12ff63fbf12b4`，MVID `57785517-0b16-42b9-8b36-bad6fb28384b`。先复用同 MVID 的原版 `NativeIndex.dll` JSON 结果，再用 .NET 9、Mono.Cecil 0.11.6 和相邻项目模板构建提取器。以下从仓库根运行，`$native_index`、`$original_dll`、`$cecil_dll` 是三个输入路径。[原生索引生成方法](../../README.md)

```sh
audit=specs/scene-action-schema-20261117/native-audit/pool-roots/relic-acquisition
work=$(mktemp -d)
cp "$audit/../NativePoolRoots.csproj" "$work/Trace.csproj"
cp "$audit/trace.csx" "$work/Program.cs"
dotnet build "$work/Trace.csproj" -c Release "-p:CecilDll=$cecil_dll" -o "$work/out"
dotnet "$work/out/Trace.dll" "$original_dll" "$native_index" > "$work/trace.json"
node "$audit/recompute.mjs" "$work/trace.json" data/static/definition-inventory.json --verify
```

提取器读取固定程序集的托管元数据，输出 299 个注册遗物、252 个 Ancient 外部具体类型或字面 ID 命中与 155 个选定取得边界锚。重算检查 102 个实际古神生产主来源的双向集合，排除 Dusty Tome 与 Sea Glass 广义目录的重复根，验证两个共享池例外、Massive Scroll 的两个命中及双方门。可从输出的完整调用成员、目标和偏移查各候选实际方法体。本次未新开局或读取 PCK。
