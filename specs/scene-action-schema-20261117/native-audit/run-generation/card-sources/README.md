# 常规单人局的卡牌来源

固定 Steam build `24724944` 原版的常规单人局，无运行 modifiers。603 个具体卡牌类型与原版注册 ID、目标规则索引双向一致。常规局的卡牌来源由起始牌、实际使用的牌池、各调用方过滤以及个别效果共同决定。表中的随机候选均须满足实际角色、解锁、调用状态和原生抽取条件。 [逐牌来源](models.tsv) · [原生位置](sites.tsv) · [特殊分支](witnesses.tsv)

## 从开局到候选

`ModelDb.AllAbstractModelSubtypes` 以 `AbstractModelSubtypes.All` 为无模组注册根；注册键由 `ModelDb.GetId` 生成。`ModelDb.AllCards` 走另一路，汇总五个角色池、七个共享池及起始牌，共 596 个定义。该枚举也供预加载、图鉴和调试使用，其中包含特定效果专用牌和旧档兜底。所有 603 个定义各有原生池归属。七个 Mock 只在 `DeprivedCardPool` 经 `MockCard<T>` 出现，13 个测试变体对应 7 个 ID。名为 `MockCardPool` 的测试构造器可接收手工注入的成员。

起始牌从 `ModelDb.AllCharacters` 实际列出的五个 `StartingDeck` 构造。原生 `Player.PopulateStartingDeck` 把每项复制成可变实例并记入牌组。进度未打开四个角色的首个 epoch 时，`UnlockState.Characters` 仍可排除该角色。下表是五条开局分支共有的固定分母，无重复的定义数为 19，五条分支的实例数合计 52。

| 角色 | Strike | Defend | 其余起始牌 |
| --- | ---: | ---: | --- |
| Ironclad | 5 | 4 | Bash |
| Silent | 5 | 5 | Neutralize、Survivor |
| Regent | 4 | 4 | Falling Star、Venerate |
| Necrobinder | 4 | 4 | Bodyguard、Unleash |
| Defect | 4 | 4 | Zap、Dualcast |

五角色池有 454 张，含 425 张 Common／Uncommon／Rare、19 张 Basic 和 10 张 Ancient；Colorless 池有 65 张。20 个原生 epoch 各控制三张牌，`CardPoolModel.GetUnlockedCards` 在调用各池 `FilterThroughEpochs` 后处理当前人数限制。该方法的单人参数排除 37 张 `MultiplayerOnly`（25 张角色牌、12 张无色牌）。37 张中，已有目标索引证明 15 张的原生目标是 AnyAlly。多人限制也覆盖非 AnyAlly 的牌。牌池和解锁期的 getter 均落到对应牌行。 [目标及人数条件](../../action-permissions/card-targets/README.md)

## 谁消费池，何时成为可取得的结果

| 路径 | 原生候选与提交边界 |
| --- | --- |
| 普通商店 | `MerchantInventory` 从当前角色的已解锁池准备两格 Attack、两格 Skill、一格 Power，从无色池准备一格 Uncommon 和一格 Rare。`MerchantCardEntry.Populate` 先避开已有货位里的原定义。`CardFactory.CreateForMerchant` 调用池和稀有度 Hook，再限制人数、排除 Basic，并按实际货位的种类或稀有度选择。静态分母是 400 张角色牌及 53 张无色牌。把卡牌实例放入原生货位只建立报价，购买提交才把牌加入牌组。 |
| 普通战后奖励 | `RewardsSet.GenerateRewardsFor → CardCreationOptions.ForRoom` 用当前角色池，按普通怪、精英和 Boss 选择稀有度表。`GetPossibleCards` 合并实际池的已解锁成员并运行选项过滤器，`CreateForReward` 去重复、检查人数、按明确的赔率模式取稀有度并抽取。Uniform 模式排除 Basic 和 Ancient。然后由升级及奖励修改 Hook 更新当前候选，`CardReward.OnSelect` 处理领取。Dingy Rug 可在实际卡奖中并入 Colorless，Prismatic Gem 可并入已经解锁角色的池，两者都检查持有者及相应 flags。Lasting Candy 的追加选项也从当前 creation options 取牌。 |
| 战斗随机生成 | Discovery 使用当前角色的完整已解锁池，Colorless Potion 使用完整已解锁无色池，Attack／Skill／Power Potion 和 Orobic Acid 等还传入牌类条件。`GetDistinctForCombat/GetForCombat` 的常规分支检查人数、`CanBeGeneratedInCombat` 并跳过 Basic、Ancient、Event，取样后经 `CombatState.CreateCard` 构造当场实例。上述 453 个标准候选有 443 个通过这条通用战斗过滤，Feed、Alchemize 等十个仍可由普通取得入口出现。同一公式允许调用方给出更窄的牌。 |
| 随机变形 | `CardTransformation` 要求原牌可变形。`GetDefaultTransformationOptions` 对普通原牌用其 `Pool`，Quest 类型和 Event／Ancient／Token 稀有度则用已解锁 Colorless 池。通常目标限 Common／Uncommon／Rare，原牌为 Status 或 Curse 稀有度时保留不同的原生分支。战内另查 `CanBeGeneratedInCombat`，始终排除同定义与人数不符的选项。 |
| 指定替换和事件特例 | `CardTransformation.GetReplacement` 可直接采用原生提供的替换对象。古神、事件、牌效果与怪物可经 `RunState.CreateCard`、`CombatState.CreateCard`、`CardCmd.TransformTo` 或 Add/选择流程给出指定定义。Scroll Boxes 使用当前角色经过过滤的卡包源并等待实际选包。类型引用、构造可变对象、提示或预览分别可先于真正取得。 |

## 标准抽取之外的来源

剩余 94 张由特定入口表逐项覆盖，另有 37 张人数排除已记录在逐牌表。60 张有永久牌来源，22 张有战斗牌堆来源。Knowledge Demon 的 Disintegration、Mind Rot、Sloth 和 Waste Away 是另四个战斗选项。其实际回合索引决定候选，`ChooseCurse` 建立实例后等待选择，选中的 `OnChosen` 施加 Power。另有一个旧档兼容定义和七个 Mock。 [特定入口表](witnesses.tsv) · [逐牌表](models.tsv)

- **十张角色 Ancient 有两条互不重叠的入口。** Orobas 构造 Archaic Tooth 时检查仍存在的合格起始牌，实际领取后才按 Bash→Break 等五对关系变形。Darv 有一个 `Rng.NextBool` 分支加入 Dusty Tome。该遗物取当前角色的已解锁 Ancient，并排除 Archaic Tooth 的五张 TranscendenceCards。它在候选阶段先存实际 ID，用于预览及后续领取。普通 Ironclad 短链中，Darv 显示 Corruption+ 时牌组里没有 Corruption，选择对应动作后新增 1 张升级的 Corruption 并回到地图。牌名没有出现在 Dusty Tome 的泛型构造参数里。 [实帧摘要](branch-witness.json) · [原生位置](sites.tsv)
- **诅咒与任务牌各有取得条件。** Neow's Bones 和 Distinguished Cape 必须走已解锁 Curse 池与 `CanBeGeneratedByModifiers` 的交集，产生十个随机诅咒定义的候选；Ascender's Bane 由进阶效果直接给出，另外七个有事件或特定遗物分支。Byrdonis Egg、Dowsing、Lantern Key 和 Spoils Map 各来自特定入口，并可在持有后触发下一阶段。例如 Dowsing Rod 先提供 Dowsing，Dowsing 在牌组中记满五次符合条件的问号点，随后原生变为 Abundance。
- **战斗牌与永久牌由放入的位置区分。** Regent 普通池的 Refine Blade 可调用 `ForgeCmd.Forge` 产生 Sovereign Blade，Shiv、Soul 等同样有实际战斗生成入口。The Insatiable 的 Liquify 将六张 Frantic Escape 随机放入本场的抽牌和弃牌各三张。TinkerTime 中专用于卡面提示的 `CreateCard<MadScience>` 与选定 rider 后的实际永久添加是两个调用点。Mad Science 的 `Type` 取当步配置，基础构造时的 Attack 常量不能代替实际选项的类型。
- **单人排除证据各有范围。** 37 张多人牌通过商店、奖励、战斗生成和随机变形的共同人数过滤被排除，索引中的池外具体引用还包括既有 Power 的来源查阅。七个 Mock 位于普通角色列表及普通汇总池之外。Deprecated Card 有旧档未知 ID 的兼容入口及队列显示回退。

### Trash Heap 的十张旧牌

`Underdocks` 由 `UnderdocksEpoch` 解锁，其 `AllEvents` 包含 Trash Heap。`Event1Epoch.Events` 将该事件纳入 Cultists 进度解锁，`ActModel.GenerateRooms` 在未揭示该 epoch 时从事件表移除它。普通抽取经 `ActModel.PullNextEvent` 与 `RoomSet.EnsureNextEventIsValid` 检查当前候选的资格与已访问记录。`TrashHeap.IsAllowed` 要求每位玩家当前 HP 严格大于 5。事件队列遍历一圈仍无合格者时，原版会回退到队列起始位置。 [事件池和资格索引](../README.md)

`Grab Random Junk` 给 100 金币，从 `TrashHeap.Cards` 的固定十项数组调用 `Rng.NextItem`，随即以 `ICardScope.CreateCard` 和 `CardPileCmd.Add(Deck)` 创建并放入永久牌组。相邻的 `Dive In` 走另一长度为五的遗物数组并扣 8 HP。每张牌在固定版 IL 中有两处具名查找，分别来自 `EventCardPool` 和 `TrashHeap.Cards`。十张均为 `Event` 稀有度。`ModelDb.AllCards` 的外部消费者是预加载、图鉴、统计和开发命令，`UnlockState.Cards` 汇总共享池，固定版未见其 getter 的调用方。Colorful Philosophers、Kaleidoscope 和 Prismatic Gem 查角色池。Dusty Tome 的动态 ID 绑定来自当前已解锁角色的 Ancient，存档和统计中的动态 ID 读取已有数据。Distinguished Cape 和 Neow's Bones 查 Curse，Scroll Boxes 取特定卡包池，通用战斗过滤明确跳过 Event。 [逐牌和调用索引](sites.tsv) · [Wiki 来源线索](https://sts.wiki/events/trash-heap)

用固定程序集的 `RunRngSet` 和 `Rng.NextItem` 对最多 512 个固定种子检查首幕随机选择与首次 Trash Heap 抽取。首幕随机分支以两个首幕均已解锁、已发现为前提。归档的 10 个见证种子均抽到 Underdocks，且覆盖固定数组的全部索引。旧版 v0.107.0 beta 的公开 RNG 研究曾发现 Rebound 在该首幕约束下是零概率。Mega Crit 在 v0.107.1 发布了 RNG 重做，本次核对的 v0.111.0 原版使用 `MegaRandom`。 [原生种子表](trash-heap-seeds.tsv) · [旧版研究](https://tck.mn/blog/correlated-randomness-sts2/#trash-heap) · [Mega Crit 更新记录](https://store.steampowered.com/news/app/2868840/view/710026912607505280)

单人种子 `TRASH100007` 在正常首幕选择中进入 Underdocks，完成 Neow 后，用调试入口只安排 Trash Heap 房间。提交实际发布的 Grab 选项后，金币从 99 增为 199，永久牌组新增 1 张 Rebound 并回到地图。提交前只有随机牌的通用描述，选项未指明牌 ID。事件资格来自前述原生队列检查，给定种子自然走到哪一个问号点并遇见该事件，仍取决于地图路线和正常房间抽取。 [实测摘要](trash-heap-witness.json)

## 复算

生成器检查原版 SHA-256 与实际注册类型集合，输出构造、牌池、起始／epoch、人数与生成条件，以及有限的具体牌引用、工厂调用和相关遗物入口。下面用 .NET 11 SDK 构建，.NET 9 SDK 可省略 `-p:AuditTarget=net11.0`。比较默认核对已保存的原版注册表和目标索引。在 `models.tsv` 之后依次传入原始 `native.json` 与静态目录 JSONL，可一并核对类型、ID 与逐牌池归属。原版身份仍以生成器的 SHA-256 检查为准。

```sh
audit=specs/scene-action-schema-20261117/native-audit/run-generation/card-sources
out=$(mktemp -d)
dotnet build "$audit/CardSources.csproj" -p:AuditTarget=net11.0 -p:CecilDll="$CECIL_DLL" --artifacts-path "$out"
for part in models sites; do
  dotnet "$out/bin/CardSources/debug/CardSources.dll" vendor/sts2-cli/lib/sts2.dll.original "$part" > "$out/$part.tsv"
  diff -u "$audit/$part.tsv" "$out/$part.tsv"
done
node "$audit/verify.mjs" "$out/models.tsv"
```

用同一构建增加 `trash-heap` 模式，第三个参数传入 fork 已构建的 `GodotSharp.dll`。此模式从 Cecil 读取卡牌与首幕顺序，再直接调用原版随机方法，无需启动一局。

```sh
dotnet "$out/bin/CardSources/debug/CardSources.dll" vendor/sts2-cli/lib/sts2.dll.original trash-heap "$GODOT_SHARP_DLL" > "$out/trash-heap-seeds.tsv"
diff -u "$audit/trash-heap-seeds.tsv" "$out/trash-heap-seeds.tsv"
```

两个短链均在 .NET 9 的普通 CLI 中执行。Darv 按摘要的 `setup`、`entry`、`command` 依次运行，以 `autospire.cards` 中的 `zone=deck` 和 `kind=CARD.CORRUPTION` 核计增量。另一个种子 `astrolabe-native-confirm-0` 进入同一事件时，实帧走三个普通选项的分支。Trash Heap 在 `setup` 和 `entry` 间执行 `neow` 与 `neow_upgrade`，最后核计 `kind=CARD.REBOUND`。此处的静态索引和定向样本覆盖候选入口与已列条件，任意种子的房间顺序、资源内可能的额外间接入口以及多个 Hook 的组合另需证明。
