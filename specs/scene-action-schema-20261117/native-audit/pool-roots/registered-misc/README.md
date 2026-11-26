# Orb、Singleton、Badge 和 Achievement 的注册分母

Steam build 24724944 的 `sts2.dll.original` SHA-256 为 `9cb4f1ad8c9f284aa8fec3122ffd6d780bbf543d875c817abdd12ff63fbf12b4`，MVID 为 `57785517-0b16-42b9-8b36-bad6fb28384b`。按固定 `AbstractModelSubtypes`、ModelId 归属、具体类型操作数和两个原生监听者枚举核对 19 个身份。表中 `evidence` 以方法或类型 token 指明来源，`token@offset` 的 offset 是十六进制 IL 偏移。八个已说明的成员、两个测试专用成员和九个普通单人无监听入口的 Achievement 均以完整类型和 ID 单列。`explained` 表示固定单人路径已说明，其余覆盖边界随正文保留。[成员表](members.tsv) · [候选监听者枚举](../../rule-ledger/activation/README.md) · [运行根注册](../registered-roots/README.md)

## 实际战斗中的 Orb 与 Singleton

- `OrbCmd.Channel<T>` 克隆 canonical，给真实队列建立所属关系。无可用槽的零基础角色可获首槽，队列塞满时先激发最早的 Orb。写入战斗历史并触发 `AfterOrbChanneled`。原生 `OrbQueue` 按队列的快照运行两个回合回调。四个常规 Orb 出现在 `ModelDb.Orbs`，Glass 同样可显式生成，并在 `OrbModel._validOrbs` 的五项原生随机集合内。Mock 两类仅命中注册处的外部具体类型操作数，在原生随机集合、常规查找及显式 Channel 调用方均未出现。
- 本机球体 `NOrb.UpdateVisuals`（`06007fc8`）显示实际槽位和标签。Dark 普通视图同时显示每回合增长与当前激发量；Frost、Glass、Lightning 普通视图显示被动量，牌面预告针对被标记 Orb 的激发时切换激发量；Glass 零值还可变暗。Plasma 隐藏两种数字标签，球体 hover 的能量图标明示开始回合 1、激发 2 及不受 Focus。空槽自身也有公开 hover。悬停 `NOrb.OnFocus`（`06007fc9@001f`）从同一实际实例调用 `OrbModel.HoverTips`（`06001af2@004a,005b`），四种正文把实时 `PassiveVal` 与 `EvokeVal` 送入公开模板。不同上下文中的可见性不由块内数值存在推导。[英文模板](../../../../../vendor/sts2-cli/localization_eng/orbs.json) · [中文模板](../../../../../vendor/sts2-cli/localization_zhs/orbs.json)
- `PassiveVal` / `EvokeVal` 是公开提示量。Focus 和同一所有者的 Infused Core 按实际原生 getter 修饰相应的量。Gold-Plated Cables 增加首位触发次数，光看提示量无法预言一次完整执行。Lightning 的常规回合触发与激发在执行时用 `CombatTargets.NextItem` 选当前可打敌人，显式触发可传入目标。Dark 激发选择当时最低 HP 敌人，Glass 广播到当时可打目标并消耗自己的正被动基值。桥接已读当前队列、槽数及被动/激发量。原版活动球体与空槽 hover 是额外公开面，首次对照发现桥接缺少该面，补接另有专项。目标抽取、跨房/跨步完整可见性和渲染样式仍需各自证据。
- 唯一注册的 Singleton 是 `SINGLETON.MULTIPLAYER_SCALING_MODEL`。每局经 `RunState.CreateShared` 生成一个实际可变实例，普通、事件战斗接同一对象，进入与正常完成时各通知。固定单人中 `Creature.ScaleHpForMultiplayer` 对人数 1 返回原 HP，`PowerCmd.Apply` 只在人数大于 1 且合格敌方/Power 时调用倍乘。它的敌方 powered block 规则在人数 1 的倍数为 1。可见的是原版计算后的数值。多人缩放分支与故障清理未计入单人证明。

## 终局原生徽章

`CccComboModel` 与 `DebufferModel` 真正进入运行及战斗监听枚举。后者记录由所属施法者产生的真实 debuff 次数，显示层限定多人。前者在同一己方回合实际结算 20 张本机牌后写入序列化玩家的持久标记。固定单人战斗界面没有这两个计数的公开条，徽章显示身份由独立 `BadgePool` 提供。[原版监听入口](../../rule-ledger/activation/README.md)

`NGameOverScreen.AnimateBadges` 的协程（`0600c08b@003c,005c`）用终局 `SerializableRun`、本机 NetId 和原生胜负调用 `ScoreUtility.GetBadges`，依其返回次序创建徽章。鼠标或焦点免费可查 `NBadge` 说明。存在该稀有度标题时使用同稀有度标题及正文，否则用通用标题及正文。已记录的 run history 也经 `NRunHistory.LoadBadges`（`0600703e@0049`）绘制徽章。普通单人原版的实际显示分母为 `BadgePool.CreateAll` 23 项经 `MultiplayerOnly` 去除 `DAMAGE_LEADER`、`DEBUFFER`、`HEALER`、`TEAM_PLAYER`，并按胜负和达成条件筛选剩余 19 项。静态本地化还有从未入此池的键。 [英文模板](../../../../../vendor/sts2-cli/localization_eng/badges.json) · [中文模板](../../../../../vendor/sts2-cli/localization_zhs/badges.json)

| 原生已核输入 | 普通单人显示徽章 |
| --- | --- |
| 序列化玩家的实际组合标记、遗物 | `CCCCOMBO`、`DOUBLE_SNECKO`、`ILIKESHINY` |
| 胜利时的实际牌组、金币、最大生命、原生胜利锁定时间 | `CURSES`、`HIGHLANDER`、`HONED`、`BIG_DECK`、`TINY_DECK`、`MONEY_MONEY`、`FAMISHED`、`GLUTTON`、`TABLET`、`SPEEDY` |
| 原生路线/房间，及其已写入的玩家消费、受伤、休息选择 | `ELITE`、`MYSTERY_MACHINE`、`KACHING`、`PERFECT`、胜利时的 `RESTFUL` 与 `RESTLESS` |

胜利的 `RunManager.WinRun` 先调用 `OnEnded(true)`，再进行故事里的角色死亡。桥接复用原版同一次成功返回的 `SerializableRun`，在叙事死亡前调用原生评分。败北由现有 `CreatureCmd.Kill` 完成证据确认。同处原版 TestMode 跳过 `OnEnded(false)` 和结算画面，补读一次同局的原生 `ToSave(null)`。已核 19 项读取和 `ScoreUtility.GetElitesKilledCount`，`OnEnded` 在取快照前的额外地图写入 `CurrentGold`、`CurrentHp`、历史 `MaxHp` 及 `TurnsTaken` 没有徽章消费者。原生 `CreatureCmd.Damage` 的 `DamageTaken` 仍由各次伤害写入地图历史；`PERFECT` 与原版一样排除结束败北的最后 Boss 房；`SPEEDY` 读取原生最终战胜利时锁定的 `WinTime`（`0600b3b4@03f3`），不从步数估算。重读只用本局已算的摘要。跨档旧历史只按实际仍可用的原生序列化字段计算。任务不恢复此前缺写的源数据。 [胜负快照](../../../../../vendor/sts2-cli/src/Sts2Headless/AutoSpireRunOutcome.cs) · [原生评分投影](../../../../../vendor/sts2-cli/src/Sts2Headless/AutoSpireTerminalBadges.cs)

当时的标准单人 `game_over` 发布已获得的、有顺序的 ID、稀有度、可用本地化标题和说明。正常存取保留字段，已证空列表区别于旧页或无证据输入的缺席。局中累计器、未获得的未来徽章、主动弃局及恢复中间输出没有该列表。未改账号写入、成就网格、分数或胜负监督。

短专项 `terminal_badges_defeat` 实际结算 20 张本机防御牌，再经原生战斗死亡，普通英语发布唯一 Bronze C-c-c-Combo。`terminal_badges_empty` 走同一原生败北分支得到空数组。`terminal_badges_victory_zh` 用受控资源和计时进入原版 The Architect，中文紧凑模式保留 Gold、Silver、Bronze 三等级及完整顺序，两边均与原生评分对照。随后通过真实帧做共享资产冷读验证。[零局挂点](../../runtime-patches/README.md)

## 固定版的九项 Achievement

九个具体 `AchievementModel` 的固定原版外部具体 IL 操作数均只出现于 `AbstractModelSubtypes` canonical 注册。`RunState.Contains` 与 `CombatState.Contains` 的类型分支只筛查候选，两者的真实候选枚举均未添加成就族。额外订阅入口在固定程序集没有注册调用。另有本体 `Platform.AchievementsUtil.Unlock`（`06001000@0000`）直接返回。本地账号的 `NAchievementsGrid` 与 `NAchievementHolder` 显示独立的 `Achievement` 枚举和档案进度，已解条目可显示标题与时间，未解条目沿原版 LOCKED 标题和暗图。账号资料存在，并不为同名战斗阈值提供实时的可见披露。终局和模型没有依据从这些计数规则补出九种奖励。[已注册模型和回调](members.tsv) · [监听者证明](../../rule-ledger/activation/README.md)
