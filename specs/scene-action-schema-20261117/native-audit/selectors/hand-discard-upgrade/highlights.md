# 丢弃手牌时的 Sly 金框

本文中的 `src/schema/` 和 `tests/schema/` 指向历史实现与用例，可从退役前的提交定位。 [历史证据与提交](../../../../../reports/rebuild-evidence.md#node-诊断与历史用例)

固定 Steam build `24724944`，原版 DLL SHA-256 `9cb4f1ad8c9f284aa8fec3122ffd6d780bbf543d875c817abdd12ff63fbf12b4`，MVID `57785517-0b16-42b9-8b36-bad6fb28384b`。范围是常规单人局中，原生已经打开的本地手牌丢弃选择。丢弃候选和手动出牌许可相同的两张 Sly 牌可以有不同的金框。金框提示的是当前窗口的原生呈现，其中资源判定大多可用已发布的当步牌面和资源复算。实际颜色还受原版红框优先级及当前窗口条件控制。[丢弃入口与候选分母](sites.tsv) · [手动出牌许可](../../action-permissions/card-targets/README.md)

## 绘制条件

- `CardSelectCmd.FromHandForDiscard` 在转发前设置 `prefs.ShouldGlowGold`。该谓词先要求 `card.IsSlyThisTurn`，再要求 `card.CanPlay(out reason, …)` 成功或 `reason` 含 `EnergyCostTooHigh`、`StarCostTooHigh` 中至少一位。临时 Sly 与固有 Sly 共用同一个 getter。原因是按位累加，资源位可以与 Hook、关键词或卡逻辑阻挡并存。固定程序集的十处调用均不提供筛选谓词，所以在该窗口进入候选的牌是实际手牌，金框不筛牌。战斗结束、空手或按数量短路时未开该窗口。转发位置为 `<FromHandForDiscard>d__29.MoveNext@0052`，谓词调用 `CanPlay` 位于 `<FromHandForDiscard>b__29_0@000f`。[原版调用索引](../members.tsv) · [谓词调用位置](../../action-permissions/card-targets/members.tsv)
- `NPlayerHand.SelectCards` 安装 `_prefs` 并刷新普通手牌 holder。玩家实际所见的稳态边框由 `NHandCardHolder.UpdateCard` 写进 `NCard.CardHighlight`。holder 必须 ready 且有牌，战斗必须处于 `IsInProgress`。显示优先级为红、金、普通可打的青色、无框。红要有 `card.ShouldGlowRed` 且持有者处于 `PlayerTurnPhase.Play`。有丢弃覆盖时，整个默认金框判定被覆盖，包括普通牌面自己的金框信号和默认的 Play 阶段限制。Gambling Chip 和 Tools of the Trade 在 `SetupPlayerTurn` 抽牌后的 `AfterPlayerTurnStart` 打开窗口，先于 `RunAutoPrePlayPhase` 进入 Play。前者可以在该阶段画出丢弃金框。普通的 `FromHand` 和 Armaments 升级没有这个丢弃覆盖。
- 原版节点绑定将 `player_hand.tscn` 的手牌及 Peek 接入战斗 UI，`card.tscn` 的 `CardContainer/Highlight` 挂 `NCardHighlight`。`UpdateCard@0041/0049` 查询红／金以判定显隐，`@0076/0094` 查询本次着色，随后 `AnimShow/AnimHide` 更新 shader 描边。固定 DLL 的 `CardModel.ShouldGlowRedInternal` 有 16 个卡牌覆盖，附魔 `ShouldGlowRed` 在此构建只有返回假的基类。应按本牌及阶段计算红是否盖金。`NHandCardHolder.Flash` 是另一个短暂节点，特定牌面变化时金可先于红，稳态选牌的证据取 `UpdateCard`。费用图标和颜色由 `NCard.UpdateEnergyCostVisuals/UpdateStarCostVisuals` 单独绘制。[原生场景实例绑定](../../scene-closure/members.tsv)

## Peek 与选择状态

`NPlayerHand._Ready` 把遮罩、升级预览、确认按钮、标题和已选卡容器注册给 `NPeekButton`。`SetPeeking(true)` 临时隐藏当前可见的目标，恢复时按登记复原。手牌接到 Toggled 后禁用确认并刷新，`OnHolderPressed` 在 Peek 期间先返回。未选的普通手牌 holder 复显，`PretendCardsCanBePlayed` 和 `ForceUnpoweredPreview` 预览标志临时关闭，选择模式、已选序列及 `_prefs.ShouldGlowGold` 继续存在。因此当普通手牌仍可见时，丢弃金框照常按当前状态刷新。Peek 不产生新的提交候选。十处丢弃调用均筛选为空，其他手牌选择在 Peek 复显的不可选牌不能据此归入丢弃候选。

正常多选点牌后，原 `NCard` 转给 `NSelectedHandCardHolder`。此 holder 不重新运行普通手牌的金／红框判定。选中项移到独立容器，开 Peek 时该容器隐藏。取消个别选中后退回普通手牌，确认或结束后 `AfterCardsSelected` 清除覆盖。这里核对的是进入选择时可查的普通手牌边框。已选容器的动画余色和打开独立牌堆界面后的新牌格不纳入此语义。[已有 Peek 与牌堆路径](../../potion-windows.md)

## 常规单人可达的原生反例

下表是按固定版方法体推导的常规单人可达条件。例子使用真实可获得的牌、遗物和药水。对应的定向原生夹具用受控手牌和真实效果进入这些判定分支。

| 原生窗口与状态 | 可区分的事实 |
| --- | --- |
| Silent 用初始 Survivor 后剩 2 能量，手上有普通牌与 3 费 Sly Tactician | Tactician 是可弃候选。其手动 `CanPlay=false` 仅含能量失败，实际仍为金框。另一张同样可弃、因关键词不可打的普通诅咒没有金框。2 费 Sly Untouchable 正常可打时仍是金框的另一分支。 |
| Silent 通过 Field of Man-Sized Holes 的 Resist 获得 Normality，持有 Gambler’s Brew。保留 Normality、Tactician 与 Untouchable 在手，先打三张零费牌（如 Neutralize、Slice、Deflect），再开 Brew | 在 3 能量时 Tactician 因 Normality 的 Hook 阻挡，`sly_this_turn=true`、`CanPlay=false` 且仍可选，但没有金框。若把其中一张零费攻击换成一费 Strike，剩 2 能量时 Tactician 两个失败位并存，重新显示金框。此时同手的 Untouchable 同样有 Sly、不可打、可弃，2 费够用所以没有金框。仅丢 Tactician 并保留 Normality 后，真实 `AutoPlay(SlyDiscard)` 仍受 Normality 阻挡。 |
| Silent 选 Orobas 的 Prismatic Gem，从加入的已解锁 Regent 卡池领 Particle Wall。战斗内用 Hand Trick 令其获得本回合 Sly，再开 Brew，且从未获得星数 | Particle Wall 0 能量费、2 星费，只产生星数不足的资源位，照样金框。Silent 此时星数 HUD 可以未显示。公开的是实际金框的阈值提示，模型字段无需补写星数或失败细目。 |
| Silent 经同一 Prismatic Gem 路径从已解锁的 Necrobinder 卡池领未升级 Sacrifice。无 Osty 时以 Hand Trick 给它临时 Sly，在 Play 阶段且至少余 1 能量开 Brew | Sacrifice 的 `CanPlay` 本身允许，丢弃金框谓词为真，但 `ShouldGlowRedInternal => Owner.IsOstyMissing` 使稳定边框为红。用候选、Sly、可打三个事实直出金色会误报。 |
| Defect 在本回合已完成出牌不足三张时，手持 0 费 FTL，使用 Brew 打开同一选择 | FTL 的普通金框条件 `CanDrawCard` 仍可满足，丢弃覆盖因它没有 Sly 而返回假。它仍可弃并显示普通可打边框。 |

Sly 自动出牌按实际丢弃顺序收集，先让丢弃 Hook 和可能的抽牌完成，再调用 `AutoPlay(..., SlyDiscard)`。后者检查原生的战斗／持有者状态、Unplayable、自动施放型 Hook、可成目标和此时的真实环境。手动 `CanPlay` 与丢弃金框取采样时的状态。金框不会承诺下一步效果，无金框也不会从本次候选中删掉牌。[固定卡牌来源与共池入口](../../run-generation/card-sources/README.md) · [丢弃到后继](README.md)

## 最小观察

现有 A/B 已发布候选实例、`sly_this_turn`、`can_play`、修正后的费用与当时可见资源。固定版的资源位出自 `PlayerCombatState.HasEnoughResourcesFor`。它比较非负修正费用，能量 X 的额度等于当前能量且不会单独造成不足，星 X 同理。能量用星代付的 Hook 槽在固定版无覆盖。因而资源足够／不足的大部分分支已有公开数据可推导。通用 `selection_ui: "hand"` 与外层 `source` 无法证明当前安装了丢弃覆盖。当前发布从原生选择器确认覆盖，直接表达实际金框。

普通和紧凑发布都使用可选 `prompt.sly_gold_candidates`，值只含初始普通手牌上实际画金的候选实例引用。已核实没有金框时发布空数组，旧帧或窗口无确证时字段缺席。A 识别实际安装的丢弃谓词并复用当帧原生 `CanPlay(out reason, …)` 结果，应用红框优先级。B 校验引用是当前 v3 手牌选择中按候选次序列出的 Sly 实例，保留已知空与未提供的区别。画框只提供观察，Peek 仍属免费查阅，提交依现有候选和约束执行。[原生发布](../../../../../vendor/sts2-cli/src/Sts2Headless/AutoSpireObservation.cs) · B 读出（`src/schema/cli-observation.mjs`）

两种格式各有五个原生决定帧。Gambling Chip 在 Play 前得到候选索引 `[1,2]`。Survivor 的候选索引 `[0,1,4]` 保留能量不足、可打和星数不足的三种金框，排除显示红框的 Sacrifice 和普通金框被覆盖的 FTL。Normality 的纯阻挡发布 `[]`，同时有资源失败的反例发布 `[0]`，通用手牌选择保持缺席。原生夹具确认采集不改变手牌或 RNG，被监视牌的单次观察只调用一次原生 `CanPlay`。B 在同一批运行帧验收冷读、模型输入与原索引路由，并以相同定义的不同实例校验引用不归并。[原生短链检查](../../../../../vendor/sts2-cli/tests/Operations.Checks/NativeSlyGoldChecks.cs) · B 定向检查（`tests/schema/sly-discard-highlights.mjs`）

可用固定 DLL 上的 `ilspycmd -il -t <类型名>` 核对 `Core.Commands.CardSelectCmd`、`Core.Nodes.Combat.NPlayerHand`、`Core.Nodes.Combat.NPeekButton`、`Core.Nodes.Cards.Holders.NHandCardHolder`、`Core.Entities.Players.PlayerCombatState` 及表中的模型。红框覆盖计数取固定程序集的虚方法 `get_ShouldGlowRedInternal`，去除 CardModel 基类项。UI 节点绑定、覆盖优先级、Peek 与已选容器时序由原版方法体核对。定向运行帧来自加载固定程序集的 headless 宿主，未采集 GUI 画面或实际动画余色。
