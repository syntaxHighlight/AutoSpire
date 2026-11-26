# 奖励网格、回合开始网格与整包

固定 Steam build `24724944` 的原版 DLL SHA-256 为 `9cb4f1ad8c9f284aa8fec3122ffd6d780bbf543d875c817abdd12ff63fbf12b4`，MVID 为 `57785517-0b16-42b9-8b36-bad6fb28384b`。五个直接调用中四个可由常规本地单人局到达，余下 `System.Void Models.Modifiers.SealedDeck/<ChooseCards>d__3::MoveNext()@00af` 属于运行 modifier。以下 `explained` 表示能从原版解释来源、选择及恢复。展示时点和桥接剩余边界另列。 [四个局内调用](sites.tsv) · [完整原版索引](../members.tsv)

## 奖励网格的两个入口

`EventModel.SelectCardsToAddToDeckFromGrid` 只有两个实际调用者。前两幕共享事件的 `BrainLeech/<ShareKnowledge>d__9::MoveNext@0075` 从本角色牌池走普通非战斗奖励规则，请求 5 选 1。`RoomFullOfCheese/<Gorge>d__4::MoveNext@007d` 请求 8 张普通稀有度候选，使用均匀概率且禁止稀有度修改，定选 2。两个选择都从实际事件按钮启动，其程序不会使用另一选项的伤害或遗物效果。公共 helper 按实际返回顺序逐张等待 `CardPileCmd.Add(..., Deck)`，每次以实际入组结果发起预览。再按原始候选顺序记录被跳过的牌，最后回到相应完成页。强制空仍完成事件，没有可主动提交的空选。

Hive 的 Orobas 在实际 Sea Glass 选项中绑定另一位已解锁角色，无该候选时用当前角色。`AfterObtained` 按绑定角色的牌池，分别生成五张 Common、Uncommon、Rare，再按三档拼接，确认范围取实际列表长度。遗物已经取得。选中牌按返回顺序逐张尝试入组及预览，随后恢复 Orobas 原选项。主动确认零张仍保留已领遗物。此处没有公共事件 helper 的未选牌历史循环。

原版 `FromSimpleGridForRewards` 在战斗结束中强制返回空，未收到候选时记录软锁并返回空。定数请求候选不多于最少数时会自动返回全部，保留生成次序。真正本地网格用 `NSimpleCardSelectScreen`。Gorge 和 Share Knowledge 点满后直接提交，Sea Glass 需手动 Confirm，含零张。三项均无退出按钮。`CompleteSelection` 返回实际 HashSet，展开索引和结果时维持其枚举序列。无删除重加时，可用 A、B 或 B、A 点击得到两种确认序列。Gorge 与 Sea Glass 对获准入组的选中牌会留下不同牌组尾部及 `CardsGained` 顺序，原版地图旧格 hover 仍可查这一差异。单选和没有人工确认的自动分支没有排列动作。 [原屏与后继详证](../README.md#奖励网格的三个直接调用)

## Choices Paradox 的回合开始网格

Choices Paradox 是本组唯一真正的活战斗入口。它是 Glory 的 Vakuu Pool3 实际礼物之一。只在持有者第一个玩家回合响应。`CombatManager/<SetupPlayerTurn>d__102::MoveNext@0445` 先正常抽牌再调用 `Hook.AfterPlayerTurnStart`。Hook 按原生监听者顺序推入模型上下文并等待它恢复。选牌完成后，`RunAutoPrePlayPhase` 等待原 Setup 完成，接着做 AutoPrePlay 再进入 Play。

生成从本角色已解锁牌池按多人限制、可战斗生成、稀有度过滤，实际用 `RunState.Rng.CombatCardGeneration` 取最多五个不同定义并创建战斗实例。传给原屏前每张已加 Retain。零候选在遗物中已记错误并返回，未调用选择器。命令若遇战斗结束中也强制返回空。一般 `FromSimpleGrid` 在有同步上下文时即使无候选亦可能进入结束同步范围，Choices Paradox 的零候选短路发生在这之前。一张自动选，两张以上走普通网格，点一张立即完成，无跳过或取消。原版本地 GUI 路径的 `NPlayerHand.CancelAllCardPlay` 取消鼠标出牌交互及归还等待表现的牌 holder。它没有调用已提交动作的队列取消，原生上下文传 `PlayerChoiceOptions.None`。

最后等待 `AddGeneratedCardToCombat(..., Hand)`，沿真正牌堆加入及生成 Hook 恢复。正式卡只属于这一场战斗。手满时原生会放到弃牌堆，因此不能把任意真实后继写成增加一张手牌。

## Scroll Boxes 的整包确认

唯一已证自然取得源是 Neow 的正面礼物。遗物资格先检查解锁牌池至少四个 Common 和两个 Uncommon，再走基类允许条件。实际构造用玩家 Rewards RNG 生成两包，普通包两张 Common 加一张 Uncommon，常规抽样跨包排除先前按普通规则选中的定义。Defect 每包另有 1% 机会进入三张 Claw 分支，这个分支不登记去重 ID。构造当时就把两包的内容建成本局真实候选，选包和查阅不重新抽取。目录池的登记不另给自然取得路径，常规取得时药带为空。 [开局与保存来源](../../run-generation/README.md#scroll-boxes-整包确认前的药水)

原版 `FromChooseABundleScreen` 在战斗正在结束或无包时强制空，零包会记软锁。普通本地 `NChooseABundleSelectionScreen` 逐包允许预览，Back 还原包列表，Confirm 返回一个实际包并发起该包卡面的飞行。合法动作只提交一个整包。退出树取消等待，远程同步层另有负下标分支。确认后原生 `ScrollBoxes.AfterObtained` 按包内生成顺序逐张等待永久牌组添加，入组 Hook 与获牌历史各结算一次，再完成 Neow。选择本身只有包引用，不能在包内重排。TestMode 固定选首包。当前 A 的 `BundleScreenPrefix` 将实际待选包交给模拟器，等待玩家用合法索引确认，覆盖 TestMode 的首包短路。整个前缀也省略原命令的 `IsEnding`、软锁上报及多人同步，只在已证常规 Neow 的本地决策域核对其等价性。 [A 整包接管](../../../../../vendor/sts2-cli/src/Sts2Headless/Localization/RunSimulator.Localization.cs)

## 复算与剩余证据

在本目录用下面的比较复算四个外部完整键与唯一范围外的守恒。原版程序集可用既有 NativeIndex 查询三种命令、EventModel helper 和开局 Hook 确认真实调用者，精确偏移取原版 IL 或上级提取器。 [原版元数据工具](../../model-index/NativeIndex.csproj) · [提取器和复算](../README.md#复算)

```sh
diff -u \
  <(awk -F '\t' '$1 == "site" && $3 ~ /"rule":"(reward-grid|simple-grid|bundle)"/ { print $2 }' ../members.tsv | sort) \
  <({ tail -n +2 sites.tsv | cut -f1
      printf '%s\n' 'System.Void Models.Modifiers.SealedDeck/<ChooseCards>d__3::MoveNext()@00af'
    } | sort)
```

复用 Gorge 的定向真实奖励网格，房间由夹具指定，打开后有 8 张候选且尚未入组。提交 `[1,0]` 按序加入 `SETUP_STRIKE`、`CINDER` 并回到地图。原始记录为 `.local/bridge-20261118/native-observation/cheese-reward-order.json`。已有 Scroll Boxes 用普通 Neow 实据检查选中包带来的牌组增量，持药专例只证明调试状态结构。Sea Glass 的已持标题样本不证明其领取顺序。此次没有另跑游戏。原生奖励网格还会走 `FlashRelicsOnModifiedCards`，按实际已修改结果与已显示 holder 闪示对应遗物。现存桥接能保留修改后的牌面，未提供这一时序及逐牌来源回执。Choices Paradox 的首回合中断后续、Sea Glass 的主动零张与实际入组序列未新增动态样本。 [Gorge 原生夹具](../../../../../vendor/sts2-cli/tests/Operations.Checks/NativeRewardGridOrderChecks.cs) · [Scroll Boxes 既有检查](../../../../../vendor/sts2-cli/tests/test_event_continuation.py#L100)
