# `TalkCmd.Play` 的原版途中披露

Steam build `24724944` 的原版程序集 SHA-256 为 `9cb4f1ad8c9f284aa8fec3122ffd6d780bbf543d875c817abdd12ff63fbf12b4`。原版只有一个 `Play` 重载。全程序集精确命中 17 处调用，分布在 14 个类型中。16 处丢弃返回值，唯一例外是 TheArchitect 保存气泡以便下一行播放时收掉上一行。CLI 前缀继续抑制 Godot 气泡。TheArchitect 的当前对白和 Whispering Earring 的一次性停止提示各有单独的文本生产者。 [CLI 气泡入口](../../../../vendor/sts2-cli/src/Sts2Headless/Runtime/RunSimulator.Yield.cs) · [实际运行时注册](../runtime-patches/README.md)

[原版位点](sites.tsv)保存完整 IL 调用者和偏移。 [逐项判据](cases.tsv)覆盖全部 17 处，给出实际定位键、触发及其他公开来源。核对调用者、同一固定程序集的可见条件和随 CLI 保存的英中本地化键。其他对白 API 由各自入口维护。这次验证到达气泡显示路径，实际同帧遮挡与动态可读时长尚无窗口实测。

## 什么时候出现气泡

- `TalkCmd.Play(LocString, Creature, VfxColor, VfxDuration)` 同步执行。说话者死时直接返回空。其他情况会格式化本地化文字并算显示时长，Fast 可缩短时长，Instant 在该方法中沿用通常时长计算。`NSpeechBubbleVfx.Create` 在 TestMode 返回空，即使调用方已经选了台词。`Creature.GetVfxContainer` 要求战斗房或图鉴有该说话者的节点。没有容器时，得到的气泡对象进不了树。`NSpeechBubbleVfx._Ready` 以约 0.4 秒淡入显示文字，退出场景会终止动画。死者、TestMode 和无节点路径均无玩家可读文本。可见窗口更短的情况需要实测才能定性。
- `Play` 本身不推进战斗、开选择页或等待气泡结束。表中另列的 `Cmd.Wait`、`Cmd.CustomScaledWait`、`CreatureCmd.TriggerAnim` 是调用者的动作节拍；同一个调用里也可夹在气泡前后。`Task.WhenAll`、`IChoosable.OnChosen`、实际力量与效果应用、逃跑和胜利仍要等待原生操作完成。
- 死亡回调必须按**实际说话者**判断。活着的 Queen 可以针对 TorchHead Amalgam 死亡产生气泡。KinPriest 可针对最后一名活 KinFollower 的死亡产生气泡。单凭敌人终态消失，无法证明过程里有活着的对应说话者或触发了该气泡。固定原版两处反应没有独立的目标、层数或合法行动信息。

## 对决策有何影响

| 家族 | 位点 | 核对结论 |
| --- | ---: | --- |
| 出招和可见效果 | 10 | 怪物自己的气泡主要强调醒来、强化、降级、逃跑或攻击。相应机械事实可由原版动作、可见力量、牌堆、金币或仍存活的怪物获得。Chomper 使用原招式标题。Gremlin Merc 只在第一次执行 Gimme 时发气泡，之后执行 Gimme 也会偷金。 |
| 同一招的随机台词 | 1 | Fake Merchant 对四种出招用 `Rng.Chaotic` 选一条，变化只在实际表现。`ThrowRelicMove` 实际造成伤害与 Frail，单凭招式名或台词不能推断丢失遗物。 |
| 死亡反应 | 2 | 覆盖最后一名 Kin Follower 与 TorchHead Amalgam 两种反应。Queen 的反应是省略号；分支切换由原生死亡钩子完成，当前意图如果切换可以直接查到。原版现场能看到反应发生的顺序。 |
| 强制选择提示和确认 | 2 | Knowledge Demon 先提示、后展示真正的强制诅咒选择。目标死了会跳过该目标，仍可走到确认话语。走过真实选择时，原先的命令只到提示，确认在提交并执行选中项后。选择规格、已提交卡和公开效果保留决策所需内容。 |
| 胜利对白 | 1 | Architect 的持续气泡是当前继续按钮旁的正文。CLI 将原生行与说话者放入当前决策，最后的按钮完成原生胜利。每页有一个原生选项。 |
| 首回合自动出牌结果 | 1 | Whispering Earring 的两种气泡补充本轮自动出牌的停止类型。CLI 在经过核实的入战范围内随执行回执发布实际选中的一句。静态核对未给出气泡能改变下一步最优行动的样本。 |

## 现行文本发布范围

**Whispering Earring 的停止提示。** `CombatManager.RunAutoPrePlayPhase` 在开局设置与空手检查后调用 `Hook.AfterAutoPrePlayPhaseEntered`，等各 listener 的 Early、普通、Late 钩子完成才进入 `Play`。Whispering Earring 的 Late 钩子只处理持有者的第一个回合。其临时 `VakuuCardSelector` 自动提交内部卡组选项并在结束时还原。循环每次从手牌找首个可玩的卡，按原版成本与目标出牌，可能因战斗将结束、玩家已结束回合、回合号改变或无可打卡而提前停下。零次时没有气泡，完成 1–12 次使用 `approval`，达到 13 次使用 `warning`。两种实际台词在英、中本地化中均可区分。分支与上限的关系来自调用代码，原台词没有写出数字，也无法据此分辨提前停止的具体原因。

现行生产者观察该钩子的唯一 `TalkCmd.Play` 调用。采集限于无修饰器的本地单人局，实际 `select_map_node` 进入该格的普通战斗，且操作完成后停在同一存活玩家的首回合普通出牌决策。成功时发布 `disclosures.scope = whispering_earring_talk_v1`，含遗物、说话者、实际定位键、语言和正文。手工提交将它放在动作回执，自动推进将它放在对应的 completed step，后续 `get_state` 保持稳定决策。原生回归与普通及紧凑协议实帧核对了两种提示、零次和失效说话者的缺席，以及自动推进的逐步归属。尚无原版窗口的实际遮挡和可读时长测量。单凭终态或持有遗物仍无法补发气泡。 [原生观察入口](../../../../vendor/sts2-cli/src/Sts2Headless/AutoSpireWhisperingEarring.cs) · [原生回归](../../../../vendor/sts2-cli/tests/Operations.Checks/NativeWhisperingEarringChecks.cs) · [逐操作回执](../../../../vendor/sts2-cli/src/Sts2Headless/AutoSpireAutomaticAdvance.cs)

**TheArchitect 的终章当前对白。** 原版在最后一幕完成后进入 `EventRoom(TheArchitect)`。`NCombatEventLayout.SetEvent` 建展示用房间，`NEventLayout.SetEvent` 调 `OnRoomEnter`，由原生首行任务发布该行与按钮。TestMode 跳过图形房间创建，早期 CLI 只留下 `PROCEED.description` 和继续按钮。现行桥接复用事件同步器已有的展示用生物，运行同一个原生 `OnRoomEnter`，等待首行任务。局部恢复 Architect 键的实际本地化存在性后，原生 `PopulateLines` 决定当前行的说话者和变体。变体由原有角色、胜场进度和对白 RNG 选定。

执行原生 `choose_option` 时，`AdvanceDialogue` 推进行号，等待 `PlayCurrentLine` 后发布下一次决策。`autospire.event_page` 保存当前到达 `ShowSpeechBubble` 的一行正文和实际 `speaker_id`，该行的定位键与同一决策选项一致。普通模式另带顶层正文，`get_state` 可读回同一行。最后的原生 Proceed 执行 `WinRun` 并返回胜利终局。普通及紧凑实帧验证了默认 Ironclad 的两行与两名说话者。预配置一胜的中文原生夹具有三行，验证展示用角色的绑定没有额外消耗 RNG 或启动战斗，也核对了真实胜利。另有 Silent 单行直接继续到胜利的小样。 [终章桥接](../../../../vendor/sts2-cli/src/Sts2Headless/AutoSpireArchitect.cs) · [当前事件页](../../../../vendor/sts2-cli/src/Sts2Headless/Presentation/RunSimulator.EventState.cs) · [原生回归](../../../../vendor/sts2-cli/tests/Operations.Checks/NativeArchitectChecks.cs)

## 局部复算

在本目录用 .NET 9 与已有 Mono.Cecil 0.11.6，向命令传原版 `sts2.dll.original`。提取器在读方法体前校验程序集身份，只列精确的 `TalkCmd.Play` 方法引用和声明。核验器逐字比对 IL 表，并确认每个真实位点恰好对应一条归族记录。它不解析 PCK 和本地化资源。

```sh
dotnet build -c Release -p:CecilDll=/path/to/Mono.Cecil.dll TalkDisclosures.csproj
dotnet bin/Release/net9.0/TalkDisclosures.dll /path/to/sts2.dll.original > /tmp/talk-sites.tsv
node verify.mjs /tmp/talk-sites.tsv
```
