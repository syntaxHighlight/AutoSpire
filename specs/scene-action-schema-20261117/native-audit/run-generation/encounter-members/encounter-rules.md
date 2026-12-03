# 遭遇规则的共有入口与实际差异

本文中的 `src/schema/` 和 `tests/schema/` 指向历史实现与用例，可从退役前的提交定位。 [历史证据与提交](../../../../../reports/rebuild-evidence.md#node-诊断与历史用例)

Steam build `24724944` 的方法索引包括 `EncounterModel` 自己声明的 49 个方法和 489 个覆写。覆写来自四幕和事件的具体类型、调试与兼容成员，以及中间抽象类 `BattlewornDummyEventEncounter`。另有 256 个直接方法引用和 34 个相邻行动锚点。表中的方法用完整签名、metadata token 与 IL 偏移标识。虚调用按原版定义分类，表内的静态引用数量不表示运行时触发次数。 [方法索引](rules.tsv) · [具体遭遇与构成](members.tsv)

## 可按共有规则解释的最大范围

| 原版方法族 | 已核实的覆盖 | 差异与边界 |
| --- | --- | --- |
| 身份与生成入口 | 98 个具体遭遇范围。 `ToMutable` 保存规范实例，`RoomType`、`IsWeak`、`Tags` 绑定真实幕池和相邻排重。基类 `ShouldReceiveCombatHooks` 恒假，无遭遇覆写它。 | 实战开始之后的怪物模型、牌、遗物、Power 和其他 Hook 仍可改写过程。没有遭遇自身在此处实现的通用 Hook 生命周期。 |
| 初始构成 | 98 个 `GenerateMonsters` 与 98 个 `AllPossibleMonsters` 具体方法。87 个实战全部进入共同的一次性可变生成，开场实际构成见成员表。 | 组合、顺序、首招或生命设置差异逐项登记。声明 species 集合还可能包含未来召唤，不能读取为当前敌人。DebugRandomizeRng 的唯一直接调用是 FightConsoleCmd。 |
| 房间与战斗激活 | `CombatRoom.StartCombat` 构建实际敌人，`CombatManager.SetUpCombat` 复制战斗牌组并注册 Creature。真正开始由现有回合任务等待上一场、调用 AfterCreatureAdded 与 BeforeCombatStart 后进入第一回合。 | 事件布局可先生成并显示场景，再转为 active combat。预完成房间用独立路径重建背景与奖励，不调用上述有效战斗入口。原版 FTUE 可覆盖首轮入场显示。 |
| 槽位与增援 | 19 个 `Slots` 覆写。 `GetNextSlot` 找不被 `CombatState.Enemies` 中任一实体占据的第一槽，没有空槽返回空字符串。可见绘制在 encounter scene 的 marker 位置或无场景的自动排布。 | Fabricator、Living Fog、Ovicopter、Two-Tailed Rat 有真实分支。保留在场的死节段可占槽，但不获命中或手动动作资格。槽位字面值或数组索引不直接证明 UI 像素位置。 |
| 创建成员与结束结算 | `CombatState.CreateCreature` 调 `Encounter.OnCreatureSpawned`。它只记录敌方规范 MonsterModel，按规范定义去重；该集合也进入战后记录。胜利处理等待复活与 AfterCombatEnd，之后 `CombatRoom.OnCombatEnded` 写 GoldProportion，再记录胜利、保存预完成房间并通知 UI。 | 已生成定义数、当前存活数量、实际创建实体数和已逃走实体数有独立语义。胜利回调及房间推进之外的提前死亡仍走终局证据，不能用零生命代替已结束。 |
| 战利品资格 | 普通实战的 84 个遭遇继承 `ShouldGiveRewards=true`。三档 Battleworn Dummy 都覆写为 false。Common 奖励按实际 RoomType、档案、进阶与 Reward Hook 构建。 | 模拟域另有 MockNoRewards。原版最后一幕 Boss 的默认房间奖励先返回空基础集，双 Boss 的分流由实际地图节点与 Proceed 判定。最早档案的首批指定奖励走单独门槛。事件的 ExtraRewards、原生选择路径和离开仍各自有条件。 |
| 战利品金币 | 基类 A0–A2 怪物 10–20、精英 35–45、Boss 100。A3 Poverty 起乘 0.75 再截断为整数。普通 Monster 奖励再对最小值和最大值乘实际 GoldProportion，分别用 `Math.Round` 取整，恰半时取偶数，比例不大于零时省略金币行。Elite/Boss 基础金币不乘该比例。 | 86 个普通实战继承金范围，一个 Fake Merchant 直接固定为 300，绕过 Poverty 基类。86 个继承 `1 - escaped creature count / distinct spawned species count`，Gremlin Merc 覆写为 Fat Gremlin 未逃 1、逃但未盗金 0.5、逃且盗金 0。该比例从原生结算读取，初始成员不能推算真实金币。 |
| 保存与恢复 | 84 个普通实战从基类保存空的自定义状态，加载为空操作。三个 Battleworn Dummy 通过同一个抽象中间类读写 `RanOutOfTime`。活跃事件子战斗不能提前写为可恢复房间。 | 原版 `CombatRoom.FromSerializable` 还还原父事件、是否恢复父事件、GoldProportion 和具体 ExtraRewards。存档缺失或旧 ID 的兼容分支另见成员表，不重建未来随机选择。 |
| 公开标题与呈现 | `Title` 的直接可见调用包括地图历史 hover、Bestiary 和顶栏 Boss hover。 `GetLossMessageFor` 的实际调用是历史页面的败因文字。 `PositionEnemies` 对同一标题的调用只用于布局超出范围的日志。 | 音轨、相机、背景、自定义场景、地图图标等覆写在表中齐备。哪些图像或音频确实可区分、是否可交互、遮罩和历史文本的可见门仍是独立义务，不能从调用或资源路径闭合。 |

三条实际 Escape 调用已定位。Thieving Hopper 逃走时，无论原本有多少备选牌，只按已完成偷窃判本局后果。Fat Gremlin 的逃走影响 Gremlin Merc 的金币比例。Battleworn Dummy 的 TimeLimitPower 先设置 `RanOutOfTime=true` 再让假人逃走，这是挑战失利，玩家原生局仍可继续。源码分别从 `FatGremlin.FleeMove`、`ThievingHopper.EscapeMove` 和 `BattlewornDummyTimeLimitPower.AfterSideTurnEnd` 进入。 [逃走直接锚点](rules.tsv)

## 确切的公开缺口

1. **Thieving Hopper 的失物奖励行。** `SwipePower.BeforeDeath` 仅在事实存在 `StolenCard.DeckVersion` 时创建 `SpecialCardReward`。原版调用 `SetCustomDescriptionEncounterSource(ThievingHopperWeak.Id)`，后续从存档还原也恢复同一 ID。 `SpecialCardReward.Description` 查 `EncounterModel.CustomRewardDescription`；缺省时才取增加特殊牌的通用标签。 `NRewardButton` 直接格式化并显示原版该行。固定 EN/ZH 的遭遇资源只有此定义的自定义奖励标签，明确表示取回被偷的牌。在本轮发现时，CLI 的 special-card 行只提供通用奖励类型和实际牌面，模型无法区分该行的显示语义。发布实物奖励的标签即可补齐，无需发布失物的私有候选过程。 [原生来源锚点](rules.tsv)
2. **同一敌人展示的已扣留牌面。** `ThievingHopper.ThieveryMove` 从实际战斗牌区取走本地牌后，在目标敌人的 `%StolenCardPos` 构造 `NCard`，用 Deck 的 Normal 模式显示，随后安装对应实例的 `SwipePower`。定点读取原版 PCK 的 `scenes/creature_visuals/thieving_hopper.tscn`（2,701 B，MD5 `c0c172f43c07c005f155100ad30c68ba`），确认 marker 属于敌人视觉骨骼下的子节点。 `RemoveFromCombat` 移出牌堆并撤销战斗登记，但 Swipe 仍持有同一可展示对象。稳定前景中，`NPower.OnHovered` 在活持有者节点上使用 `PowerModel.HoverTips`。目标属本地且 Power 可见时，`SwipePower.ExtraHoverTips` 返回该真实 `StolenCard`。原有 CLI 只发普通牌区与通用 Power 状态。这条修复发布敌人的 `held_card_faces`，只用于无待决动作的本地可见 Hopper，要求实际已移出的牌及可见的匹配 Swipe。该列表没有牌堆位置、行动引用或后续奖励来源。 [原生取得与放置锚点](rules.tsv) · [公开读出实现](../../../../../vendor/sts2-cli/src/Sts2Headless/AutoSpireEnemyHeldCards.cs)
3. **Battleworn Dummy 的实际结果。** 三个设置均恢复父事件。时间超限给 DEFEAT 页，成功给 VICTORY，设置 1 另提供从已解锁角色和共享池选出的药水，设置 2 原生升级最多两张合格牌，设置 3 提供随机遗物。CLI 已用实际子战斗和父事件的同次恢复关系绑定完成页，在奖励和嵌套选择结束后首次打开可读正文时发布。设置 2 的真实升级牌面现在随触发父事件恢复的动作按序发布。 [完成页实现](../../../../../vendor/sts2-cli/src/Sts2Headless/AutoSpireDummyEventCompletion.cs) · 模型读回检查（`tests/schema/dummy-completion.mjs`）
4. **顶栏 Boss 的当前可查内容。** 稳定普通房间在 A10 的双名及联合说明来自 `NTopBarBossIcon.OnFocus`；实际站在第一 Boss 点时只显示第二 Boss。单 Boss 和当前第二 Boss 房间不开放顶栏图标，胜利房间会关停焦点。CLI 的 `context.boss` 恒为幕的首 Boss，地图查询可以读第二节点，但两者不能恢复该组件的当前提示或可用条件。过去已知的地图身份仍有其独立来源。 [标题实际调用](rules.tsv)

### Battleworn Dummy 设置 2 的即时升级

原版 `BattlewornDummy.Resume` (`<Resume>d__11.MoveNext`, `0600a578`) 对超时先设 DEFEAT 然后返回。设置 2 胜利时，从本地永久牌组按 `IsUpgradable` 筛出实际实例，用事件自己的 `Rng` 执行 `StableShuffle`，取至多两张，按所得顺序逐张调用 `CardCmd.Upgrade`。两次调用都先于额外奖励的 `RewardsCmd.OfferCustom`。默认 `HorizontalLayout` 在完成升级和 `FinalizeUpgradeInternal` 后，为仍在 Deck 且 `LocalContext.IsMine` 的牌在 `NRun.GlobalUi.CardPreviewContainer` 创建 `NCardUpgradeVfx`。动画读取的是已经升级的同一个实例，使用 `PileType.None` 与 `CardPreviewMode.Normal`。玩家真正死亡的终局未恢复这个父事件。

三个设置都不走普通战斗奖励页。`NCombatUi.ProceedWithoutRewards` 等待一秒后推进，`RunManager.ResumePreviousRoom` 清理旧叠层、退出子战斗、恢复父事件并 FadeIn。`NRun.SetCurrentRoom` 只替换 `RoomContainer`。定点核对原版 PCK 后，`run.tscn` 的横排预览容器确实晚于 `OverlayScreensContainer` 和地图同级绘制，普通 `NRewardsScreen` 挂在叠层容器内。`game.tscn` 的全局转场仍可暂时遮住两者。`NTransition.RoomFadeIn` 以 0.8 秒（普通）或 0.3 秒（快速）淡去遮罩，`NCardUpgradeVfx` 在 0.25 秒长至正常大小，等 1.75 秒才开始飞走。固定正常转场给未被其他界面遮挡、且仍在画面内的升级牌留出了可读窗口。资源目录摘要见 [原版资源审计](../../scene-closure/README.md)。

普通英文及紧凑中文的原生定向样本中，同一真实击杀动作的后继已将一张 Strike 和 Bash 由 0 升至 1。无额外奖励时该动作直达地图。有 Forbidden Grimoire 的额外奖励时，后继已升级但停在奖励页，随后还需选择永久删牌，完成页回执在提交删牌后才发出。超时对照没有升级。这些牌组差分确认了实际实例和执行归属，动画先后要从实际升级调用读取。 [原生复验](../../../../../vendor/sts2-cli/tests/Operations.Checks/NativeDummyCompletionChecks.cs)

- **逐张捕获。** `MoveNext` 的 `IL_013f` 调 `StableShuffle`，`IL_0163` 是该方法唯一的 `CardCmd.Upgrade(CardModel, CardPreviewStyle)` 调用，`IL_01ed` 才调用 `OfferCustom`。桥接在 `IL_0163` 使用同签名包装，保留原调用一次，并在返回后核对真实的本地设置 2 恢复范围、同一永久牌实例及等级加一，然后用 `CardDisclosureFace(card, PileType.None)` 读取升级后牌面。真实零张时回执缺席。一张或两张按调用顺序存实例引用及牌面，同定义的不同实例各占一项。原版决定资格和随机结果，桥接无需重复遍历、抽样或调用升级。即时牌面由真实击杀或完成战斗选择的直接动作回执发布，模型沿用 `card_result`，不暴露原牌引用。现行自动推进停在战斗操作及选牌边界。 [现有牌面收集器](../../../../../vendor/sts2-cli/src/Sts2Headless/AutoSpireCardDisclosures.cs)
- **可读边界。** `project.binary` 设视口 `1920×1080`、`canvas_items` 与 `expand`，`NGame.ApplyDisplaySettings` 已核实的固定比例宽度至少 1680，高度至少 1080。`NCardPreviewContainer` 将一个子节点放在 `(W/2,H/2+50)`，两个放在同高的 `W/2±162.5`。`card.tscn` 的框半宽 150、半高 211，名称横向在 `±105`，正文在 `-122..121`，星标最左 `-186`。标准视口内一张和两张的正文、名称和费用区域均可见。定点的两个额外 PCK 条目 MD5 分别是 `c575f9b25dcfc27317e18cb8d576bb65` 与 `9370e1b60fa415ed48468f94212b04fa`。 [原版资源审计](../../scene-closure/README.md)
- **占用门。** 首张前要求现有每局 `PreviewOccupancy.IsWithin(0)`，后继只允许上界等于本批实际捕获数。`ReserveUpgradeCards` 原本已为单卡包装的 `ICollection<CardModel>` 计一，无需再记。已核对四个全局预览容器 getter 的 55 个原版直接调用，写入走现有预览、升级、变形或已登记的保守上界挂点。其余引用属计数、显隐和序列化。由于 `CardCmd.Upgrade` 自身没有普通预览的数量与布局回退门，占用非零、未知写入或不能说明卡面无上层遮挡时都缺乏证明。快速/普通转场的时序和两张牌位置已有源码证据。其他叠层、窗口缩放变化及动画的实际可见期仍需定向读原生绘制节点验证。 [占用实现](../../../../../vendor/sts2-cli/src/Sts2Headless/AutoSpireCardDisclosures.cs)

九份二档短夹具均按普通与紧凑协议发布。原生击杀可用牌或火焰药水。空横排的两张同名 Strike+ 分别显示 17 和 9 点伤害，归档保留实际顺序。单项、零项、超时、原生败北和已有预览占用均单独核对。额外奖励页出现时，升级绑定击杀回执，删牌完成后才交付事件正文。真实同帧观察到了升级随后显示完成页；三批同帧只在结构测试中验证。用 `AUTOSPIRE_DUMMY_UPGRADE_FIXTURES` 指向已有 `.local/bridge-20261118/native-observation/dummy-upgrade-previews/` 可冷读实帧。执行与归档检查（`tests/schema/dummy-completion.mjs`）

## 复验

按上级说明构建同一份 [提取器](EncounterMembers.csproj)，再用 .NET 9 运行 `EncounterMembers.dll <固定原版 DLL> --rules`。旧成员模式继续逐字节重建 [成员表](members.tsv)。索引提取只读取固定程序集的 IL，不启动游戏。原生局内 Hook 的实际组合、所有敌人自己的行动状态机、各场景像素、描绘遮挡和当前客户端全量读回未由此覆盖。

Hopper 的定向原生 `reward_row_text` 检查在 Hive 进入指定战斗，提交真正的首次结束回合，验证 Hopper 的原生招式移出了战斗牌与对应永久牌。读取前后比较牌对象引用与运行、玩家两组 RNG。随后真实击杀并同时验证两张同升级牌面的专属返还与通用奖励标签。设 `AUTOSPIRE_REWARD_ROW_CAPTURE` 可在同一次检查输出两种协议的开始、扣留和奖励帧。历史 JS 用例通过 `AUTOSPIRE_HOPPER_HELD_FIXTURE` 读取同一份 JSON，核对普通英文、紧凑中文、合法动作、冷读及坏数据反例。 [共享原生入口](../../../../../vendor/sts2-cli/tests/Operations.Checks/NativeRewardRowTextChecks.cs) · 模型读回检查（`tests/schema/thieving-hopper.mjs`）
