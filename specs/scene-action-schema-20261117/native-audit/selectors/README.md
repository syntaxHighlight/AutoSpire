# 011 原版选择器的调用、输入与后继

固定 Steam build 24724944、原版 MVID `57785517-0b16-42b9-8b36-bad6fb28384b`、单人常规局。两个命令类共有 29 个声明方法，含重载、属性访问器、辅助方法和静态构造。枚举本程序集所有 IL 方法操作数，得到 210 处引用，全部是直接 `call`。此范围没有指向这两个类型方法的 `ldftn` 等间接引用。字符串反射、其他选择 API 以及生成候选的任意回调另计。

[members.tsv](members.tsv) 逐项登记 29 个声明和 210 个调用点。选择器内部 5 处把请求委托给较具体的公共实现，83 处是获取选择器、重置、网络与本机判定、记录和自动选择器控制，其中 1 处属于 AutoSlayer。由命令类之外调用 122 处，其中 1 处属于 SealedDeck 运行 modifier。原版生产代码中的 WhisperingEarring.PushSelector 是强制自动出牌效果，确实会改变谁做决定。不能把所有非空 Selector 视作外部玩家。该遗物在作用域内压入 VakuuCardSelector 并于结束时恢复。

122 处外部调用均由实际方法体解析。106 处查到构造 CardSelectorPrefs 的表达式，1 处从 EventModel.SelectCardsToAddToDeckFromGrid 转递，13 处独立传 canSkip，另有手牌升级和整包选取各 1 处使用专用契约。121 个常规／待核实调用均有参数来源身份，是否从某次合法开局激活、各种局内值的完整取值范围、所有调用后副作用并未由这一步证明。表中 119 处有选择表达式以后的命令／工厂表达式。它们是可能的后续操作，分支、回调和循环保留在调用者中，不能当作每次选择后的必然轨迹。

## 共同实现决定的动作域

下表按目标签名归并直接调用点。相同方法名的重载仍能在成员表中区分。CardSelectorPrefs 的定数构造令 min=max，范围构造默认在 min 不等于 max 且 min 非负时要求手动确认。Cancelable 默认 false。调用者的显式初始化可以覆盖默认值。`n` 为按当前规则过滤后的候选实例数。

| 原生入口与直接调用数 | 候选、无选择条件与用户提交 | 后继或权限差异 |
|---|---|---|
| FromChooseACardScreen，13 | 超过 3 张抛出参数错误，0 张记录软锁并返回 null。1–3 张在普通本地选牌时等待玩家。固定版的 10 处可跳过，3 处必选，其中一个可跳过来源限多人。耳环自动出牌时由原生选择器直接取首项 | 提交一张或在允许时返回 null，两者可产生不同后继。接口 ICardSelector 总是收到 0..1，单看接口会误增动作。[逐项推导和实帧](choose-one/README.md) |
| FromSimpleGridForRewards，3。FromSimpleGrid，1 | 传入奖励创建结果或卡列表及 prefs。战斗结束中直接返回空。奖励版 0 张记录软锁。普通版可在 0 张时开启并关闭同步选择范围但不展示实际选牌。其余在 n≤min 且无需手动时返回全体，否则由网格提交 | 奖励网格可显示生成时修改实物牌的遗物提示。Gorge 与 Sea Glass 可按选中次序将多张牌收入永久牌组，具体入口见下。 |
| FromCombatPile，19，含 1 个内部转发 | 必须为战斗牌堆，按可选过滤器取实际实例。战斗结束中或 0 张返回空，n≤min 且无需手动时返回全体。抽牌堆供选择的展示顺序须按原生处理。GUI 的手动确认检查 min 与当前可展示数的较小者 | 有效选项与未过滤整堆可能不同。开放弹窗期间原生监听牌堆变化；表中列出各调用传入的 pile、filter 及原生恢复位置。 |
| FromDeckForUpgrade，7；FromDeckForTransformation，9 | 永久牌组选 IsUpgradable，或选非 Quest 且 IsTransformable 的牌。0 张返回空。n≤min 且无需手动时返回全体，否则遵循 prefs 开选择页 | 升级和转化各有预览。转化可以由调用者提供确定结果的预览函数。预览页返回重选与放弃整个选择是不同动作。 |
| FromDeckForEnchantment，19，含 2 个内部转发 | 玩家牌组按 CanEnchant 与额外过滤器取候选，直接列表重载验证牌堆和 CanEnchant。可选择者展示时按牌组顺序排列。n≤min 时原生直接返回传入列表，独立于 RequireManualConfirmation。真实 UI 在需要打开时还检查玩家存活 | UI 提供附魔种类、说明和玩家可见的数量。原始请求上限为一时使用单张效果预览，较大时显示所选原牌，即便实际只选了一张。正常提交经过非空守门；单独 Close 依赖 Cancelable。 |
| FromDeckForRemoval，16；FromDeckGeneric，4，含 1 个删除转发 | 删除要求 IsRemovable 且通过额外过滤器，诅咒优先，其余按牌组次序。通用版先应用 filter 和排序；玩家死亡或 0 张返回空，n≤min 且无需手动时返回全体 | 已选对象返回调用者，调用者决定是否删除、付费或结束事件。退出删除确认不能一概当作已支付。 |
| FromHand，24，含 1 个丢弃转发；FromHandForDiscard，10；FromHandForUpgrade，1 | 战斗已结束／正在结束时返回空。普通手牌使用过滤后的本玩家手牌，n=0 或 n≤min 且无需手动则直接返回。手牌升级只取 IsUpgradable，0 或 1 张免提交。多选手牌可按选择顺序提交 | FromHand 与手牌升级向选择上下文声明 CancelPlayCardActions，可能取消已排队后续牌，即使最终自动返回也需独立处理。丢弃在同一候选契约上增加符合 Sly 与可打／资源原因条件的金色提示。 |
| FromChooseABundleScreen，1 | ScrollBoxes 给出整包候选。战斗结束中返回空；0 包记录软锁。原生 TestMode 固定取首包，普通单人打开包选择页 | 预览页取消只恢复选包，原生玩家确认返回一个整包，随后逐张加入牌组。同步层能解码负下标不足以证明玩家有跳过整包的按钮。 |
| RelicSelectCmd.FromChooseARelicScreen，0 | 原版方法可打开本地遗物选择、将展示候选标记已见，并同步索引。该程序集没有命中目标的直接调用或取方法地址 | RelicSelectCmd 内有 1 处调用本地／回放判定，与玩家已经可以抵达该选择页是两个不同的命题。宝箱遗物有独立入口。 |

本次 210 个直接引用按原生用途和适用范围全部归类。204 个已有局部规则，6 个属于多人、测试、AutoSlayer 或运行 modifier。各组独立推导实际候选、零张／取消以及恢复后的顺序和副作用。[手牌](combat-hand/README.md) · [弃牌和升级](hand-discard-upgrade/README.md) · [战斗牌堆](combat-pile/README.md) · [永久删牌](deck-removal/README.md) · [附魔](deck-enchant/README.md) · [奖励及整包](reward-bundle/README.md)

### 奖励网格的三个直接调用

- `System.Void Models.EventModel/<SelectCardsToAddToDeckFromGrid>d__113::MoveNext()@003a` 的全部固定 DLL 上游是前两幕的两个共享事件。`System.Void Models.Events.BrainLeech/<ShareKnowledge>d__9::MoveNext()@0075` 按本角色牌池的普通奖励规则请求 5 张选 1。`System.Void Models.Events.RoomFullOfCheese/<Gorge>d__4::MoveNext()@007d` 按本角色普通稀有度牌的均匀奖励规则请求 8 张选 2。两者都是定数自动确认且无取消。公共 helper 先按返回次序逐张 await `CardPileCmd.Add(..., Deck)`，每次由实际结果发起预览，然后按原候选次序记未选牌，最后回各事件完成本页。
- `System.Void Models.Relics.SeaGlass/<AfterObtained>d__15::MoveNext()@019a` 来自 Hive 的 Orobas 实际 Sea Glass 选项。选项绑定另一个已解锁角色，无可用者才回退本角色。遗物先发放，再按绑定角色牌池各生成 5 张 Common、Uncommon、Rare 并依次拼接。网格按实际列表数量允许从零张到全部，手动 Confirm，整项无取消。调用方按返回次序逐张 await 入组并发起预览，再继续古神完成页。确认零张仍保留已领的遗物。
- `System.Void Models.Modifiers.SealedDeck/<ChooseCards>d__3::MoveNext()@00af` 是 `out_of_scope` 的运行 modifier。它从 Neow 的 modifier 选项请求 30 张选 10，按稀有度和本地化标题展示，手动 Confirm 且无取消。返回列表原样交给单次批量入组，按该次序结算，再按实际入组结果发起 GridLayout 预览和清除遗物袋中的 Pandora’s Box。 [原版成员](members.tsv) · [事件与古神来源](../run-generation/members.tsv)

原屏 `NSimpleCardSelectScreen.OnCardClicked` 用 `HashSet<CardModel>` 加选或删选。定数非手动调用在点够上限时直接提交，范围手动调用等 Confirm，Sea Glass 在零张时也可确认。`CompleteSelection` 返回该集合，奖励网格将其按枚举次序转成列表与索引。无删选的反向点击可构造两种同集次序。两次均获准入组时，Gorge 和 Sea Glass 依相应次序追加至永久牌组，`CardsGained` 亦按该次序写入并出现在原版地图旧格 hover 的获牌行。故策略提交须保留顺序。原屏也会在覆盖层出现后对当时可见且创建时已被修改的牌逐一闪示对应遗物，单凭入组顺序并不能确定这些闪示或后续入组动画的实际可见时点。

## 能推翻错误合并的规则

- **011-SELECT-GRID-ORDER**　NCardGridSelectionScreen.ConnectSignals 将实际卡牌点击路由到 OnCardClicked；NCombatPileCardSelectScreen 用 HashSet<CardModel> 逐次 Add 或 Remove，达到上限或手动确认后，CompleteSelection 原样返回集合，FromCombatPile 对它 ToList。随本机原版分发的 .NET 9.0.7 arm64 System.Private.CoreLib.dll SHA-256 为 `5d84b5fa48676ccea0620f9ed9ebb9884b0fd1080ddfb544968606c96989de31`。其 HashSet.AddIfNotPresent 在无删除空槽时按计数追加；Enumerator.MoveNext 按内部条目序号枚举，ICollection 快路径所用 CopyTo(array,index,count) 也按条目序号复制。故初始为空时点 A、B 与点 B、A 得到相反序列。删除后能复用空槽，不能把全部交互解释为最后一次点击顺序。ForegoneConclusion 默认给予 2 层；有至少三张抽牌候选时才会出现 2 张的实选，BeforeHandDraw 把选择序列原样交给 CardPileCmd.Add(cards,Hand)。Stratagem.AfterShuffle 在层数至少 2 时逐张 await Add 到手牌。Add 默认 Bottom，按序写入；手牌仅剩一格时先选者进手牌、后选者转弃牌。观察与动作若将这些网格只保留无序集合，会丢失玩家可有意实现的不同结果。其他选择器的后继是否可交换可分别证明；实时返回序列无需展开成全部排列。
- **011-SELECT-REQUIRED**　Toolbox（IL_00b5）、KnowledgeDemon（IL_0096）、Abundance（IL_00dc）在 FromChooseACardScreen 的最后操作数均压入 false；其余 10 处都压入 true。NChooseACardSelectionScreen 只在 true 时连接并显示跳过，false 时禁用且隐藏。卡牌点击返回一张，跳过才返回空。KnowledgeDemon 只有选中诅咒才调用 IChoosable.OnChosen。桥接必须保留原版参数，避免绕开诅咒。按普通真值对照，AttackPotion、Discovery 均允许空选。
- **011-SELECT-ENCHANT-NONEMPTY**　GnarledHammer 与 Kifuda 明确传 min=0、Cancelable=false、RequireManualConfirmation=true。存在候选且原版已打开附魔页时，Close 禁用，ConfirmSelection 要求当前选中数非零才能结束。预览页的 CancelSelection 只返回重选，基类退出树走任务取消。CLI 只检查 min=0 会让玩家放弃本应至少附魔一张的机会。0 个候选时由命令直接返回空，属于强制结算。对照 GamblingChip，手牌允许主动提交零张，随后真实弃抽数量为零。三种空结果的原因和权限分别记录。
- **011-SELECT-TRANSFORM-PREVIEW**　Claws 的调用显式传入 CreateMaulFromOriginal(c, forPreview:true)，确认后用 forPreview:false 真正创建卡。升级状态会影响预览所得 Maul。NDeckTransformSelectScreen.OpenPreviewScreen 在最终确认前将实际选择传给 NTransformPreview，允许返回重选。通用随机变形则用 ReplacementOptions 或原生默认集合循环展示，使用 Rng.Chaotic 决定展示次序，未来真正变出的随机牌仍隐藏。只发候选原牌和 after_upgrade 会遗漏可改变决策的预览。可在实际查阅时发布确定变形预览及已展示候选，避免提前展开所有随机结果。
- **011-SELECT-CANCEL**　Cook／Smith 均明确允许返回空，两个调用者见空均返回 false。奖励删除可取消，OneOffSynchronizer 的删除取传入 cancelable。Cook.IsEnabled 还检查可删数至少为 2；不能只靠注册构造出只剩一张仍必须删两张的反例。网格的预览返回、能提交零张、终止外层操作，以及全局弃局分别有各自的调用路径。
- **011-SELECT-FOLLOWUP**　三种真实后继不会表现为 Cmd 方法。TouchOfInsanity 给已选牌调用 SetToFreeThisCombat；KnowledgeDemon 调用所选诅咒的 IChoosable.OnChosen；SelfHelpBook 按额外类型过滤后调用 ApplyEnchantment，再完成当前事件。其他 119 处的命令名列在表中，同一选择可在外层继续触发 Hook 和新选择。

上述来源核对的是原版和桥接需要表达的契约。各切面已有独立语义和时间证据，不能用一项修复推出其他切面已闭合。Claws 已按原候选引用发布确定的 Maul 牌面，并能从当步观察读回。见[桥接工单](../../../../issues/schema-011.md)和[观察映射](../../cli-observation-fields.md)。尚待独立闭合的公开量包括其他附魔类型与完整预览、随机预览已经展示的候选和特定选择中的提示／高亮，以及动态过滤、候选变化和回调激活范围。UI 中间步骤若能无损折叠成查询加一次确认提交，可按 RL 的决策语义建模。

## 战斗中阻挡牌堆查阅的原版可达性

固定版原程序集 SHA-256 为 `9cb4f1ad8c9f284aa8fec3122ffd6d780bbf543d875c817abdd12ff63fbf12b4`。在无运行 modifier 的常规单人局内，从已核对的入口找不到玩家可在活战斗中稳定进入 Deck、CardReward 或 Bundle 阻挡页的路径。直接调用选择器可以制造活战斗阻挡页，足以检查桥接的访问门控，不能作为普通局可达的证据。

- 永久牌组页及整包页有 56 个直接调用点。DeckGeneric 4、Enchantment 19、Removal 16、Upgrade 7、Transformation 9、Bundle 1。按调用者分为 3 个选择器内部转发、2 个休息点选项、29 个事件回调、20 个遗物 `AfterObtained`、2 个商人和奖励移除同步入口。战斗卡、能力、怪物和药水没有直接命中。ScrollBoxes 是唯一 Bundle 调用，来源为 Neow 的遗物选项。[选择器入口记录](members.tsv) [药水及古神窗口审计](../potion-windows.md)
- 遗物回调还核对了 40 处 `RelicCmd.Obtain`（含泛型）和 2 处 `RelicCmd.Replace`。取得源为开局初始化、宝箱、商人、休息点、事件、奖励及取得后的连锁。单人 `NGame.StartRun` 在进入第一幕前完成起始遗物。RoundTeaParty 的 ContinueFight 实际只执行事件伤害和取得遗物。LargeCapsule 的连锁继承取得时点，PaelsWing 的 OnSacrifice 已在卡牌奖励页内。SwordOfStone 的 Replace 发生于 AfterCombatVictory，TouchOfOrobas 的 Replace 来自 AfterObtained。`CombatManager.EndCombatInternal` 在 AfterCombatEnd、AfterCombatVictory、CombatWon 和正常战斗奖励展示前已把 IsInProgress 设为 false。[阻挡页上游调用索引](blocked-combat-callers.tsv)
- `CardReward.OnSelect` 是原版卡牌奖励页和 ICardSelector 奖励选牌的唯一直接入口。常规奖励选择经 RewardsSetSynchronizer，另一条直接 SelectUnsynchronized 路径属于 Draft modifier。核对了 5 个 RewardsSet.Offer 调用、24 个 OfferCustom 调用、24 个 CardReward 构造点和 6 个 CombatRoom.AddExtraReward 调用。The Hunt、Heist、Swipe 的战斗效果把奖励暂存至 CombatRoom，AddExtraReward 只登记奖励。Forbidden Grimoire、Royalties 在战斗结束回调登记。PunchOff 等内嵌事件战由 EventCombatSynchronizer 暂存奖励，PunchOff.Nab 是进入战斗前的另一个选项。BattlewornDummy.Resume 则在 RunManager 退出战斗房并重置战斗后才提供事件奖励。[奖励及内嵌战调用索引](blocked-combat-callers.tsv)

另用真实 The Hunt 做了有界原生对照。Silent 的已解锁稀有牌池包含 The Hunt，起局后只为夹具设置了牌组、双 Nibbits 战斗和触发前敌人血量。用正常出牌命令让 The Hunt 击杀其中一只，仍在战斗状态，未打开选牌页，桥接仍发布 `combat_pile_inspection=available`，且 CombatRoom 实际保留一项额外 CardReward。再用正常 Strike 出牌击杀另一只。直到 IsInProgress 为 false 才进入普通奖励列表，并可经 take_reward 打开奖励选牌，此时已无活战斗查阅字段。验证输出为 `NATIVE_HUNT_DEFERRED_OK`。这证明该合法战斗效果延后展示，测试没有在正常局内取得 The Hunt。

[阻挡页上游调用索引](blocked-combat-callers.tsv) 包含 132 处原版 IL 方法操作数，逐行记录逻辑入口、实际调用者和偏移、操作码、完整目标签名。本结论覆盖已索引入口与上述原版时序。调试注入、modifier、字符串反射与其他未索引 API 留在范围之外。

## 复算

使用原版 DLL、Mono.Cecil 0.11.6 和 ILSpy 11.2.0.10050 的 ICSharpCode.Decompiler.dll。提取器只对 122 个带 From* 调用的外部方法解读语法树，其余入口读取 IL 元数据。产物只保存参数表达式、选定命令名和来源身份，不写出原版反编译正文。工作目录里的 rule-sites.json 由[父级规则审计](../rule-ledger/RULES.md)的独立提取器生成。

```sh
dotnet build extractor/SelectorAudit.csproj -p:CecilDll="$cecil_dll" -p:IlSpyDir="$ilspy_dir"
dotnet extractor/bin/Debug/net11.0/SelectorAudit.dll "$original_dll" > "$work/selector-index.json"
node selector-ledger.mjs "$work/selector-index.json" "$work/rule-sites.json" --check members.tsv
node selector-ledger.mjs "$work/selector-index.json" "$work/rule-sites.json" --summary
dotnet extractor/bin/Debug/net11.0/SelectorAudit.dll "$original_dll" --blocked-combat > "$work/blocked-combat-callers.tsv"
cmp blocked-combat-callers.tsv "$work/blocked-combat-callers.tsv"
```

两种实现先比较 210 条源记录的完整调用者、被调签名与原生 IL 偏移，再逐项比较归档成员、分类与参数。新建、陈旧和内容改变分别报告，均导致非零退出。更换 ILSpy 版本可能改变等价表达式的打印形式，需要复核图中是否真的出现新的参数或动作。固定版本的每个外部 owning method 只有一个直接 From* 调用；新版本若在同一方法放入多个，提取器会报出歧义，须用新的 IL 位置映射补足。

`inputs` 记录目标显式参数，省略的可选参数由原定义给定。转递局部变量保留其名称。表内 `prefs` 分别给出提示、上下界和确认／取消实参，`manual=ctor` 用本节之前的原生构造规则求值。`subsequentCommandExpressions` 提取外围表达式以及函数体随后出现的 Cmd 或 Factory 调用，不执行游戏，不预测具体抽样、费用或隐藏目标。
