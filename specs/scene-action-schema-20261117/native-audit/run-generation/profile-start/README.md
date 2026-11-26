# 档案与常规单人开局

固定原版 Steam build 24724944，`sts2.dll.original` SHA-256 `9cb4f1ad8c9f284aa8fec3122ffd6d780bbf543d875c817abdd12ff63fbf12b4`，MVID `57785517-0b16-42b9-8b36-bad6fb28384b`。范围为 release 普通常规单人、无运行 modifiers、新局。原生读取与调用点见 [IL 索引](sites.tsv)。图鉴的档案门槛与本节的参与候选条件独立，见[图鉴入口审计](../../compendium/entry/README.md)。

## 从角色页到生成

| 决策或输入 | 固定原版路径与依赖 |
| --- | --- |
| 角色 | `NCharacterSelectScreen.InitializeSingleplayer` 用当前 profile 构造 lobby 的 `UnlockState`。`NCharacterSelectButton.Init` 再依档案的 `UnlockState.Characters` 决定是否锁住，`SelectCharacter` 只给解锁项启用 Embark。铁甲战士默认可用，静默猎手、储君、亡灵契约师、故障机器人分别需要相应的 1 级角色 epoch。Random 只有五个角色全部解锁时显示且可用。 |
| 进阶 | `StartRunLobby.SetSingleplayerAscensionAfterCharacterChanged` 取该角色档案统计和自己的 4 级角色 epoch。该 epoch 未揭示或角色统计的 MaxAscension ≤ 0 时，选择界面归零，否则恢复 `min(PreferredAscension, MaxAscension)`。Random 页初始用全角色最大值和 Random 偏好。`BeginRunLocally` 先解析 Random，再以实际角色的 MaxAscension 作最终上限。合法普通档案的进阶域为 A0–A10。UI 变更和 Embark 的 `UpdatePreferredAscension` 可写原版存档。 |
| 种子 | 普通 `NCharacterSelectScreen.SeedChanged` 明确拒绝 Standard seed 编辑。正常 Embark 未设 Seed，由 `StartRunLobby.BeginRunForAllPlayersIfAllReady` 交给原生 `SeedHelper.GetRandomSeed`，在长度 12 的字母数字串中通过 BadWordChecker 后使用。Lobby 有显式 seed 时用 `CanonicalizeSeed`，依次 invariant 大写、`O→0`、`I→1`、Trim，原版调试 override 则直传。允许外部显式 seed 的 CLI 是额外可重放入口，在支持该入口的模式应始终把同一有效 seed 交给全部原生生成器。 |
| 首幕 | `BeginRunLocally` 用 `new Rng(GetDeterministicHashCode(effectiveSeed), "act_selection")` 选幕，`ActModel.GetRandomList` 在各幕位按固定顺序遍历解锁项。首位 Overgrowth 总可用，Underdocks 须 `UNDERDOCKS_EPOCH`。在单人、TestMode 关闭、已解锁且档案尚无该非默认幕时直接取它，跳过首位的 RNG 抽取；否则按候选数取样，单元素槽也调用一次 NextItem。另两个幕位是 Hive、Glory。Random 角色再从同一 RNG 取样，发生在全部幕位之后。`GetAct(Act1)` 支持覆盖，但固定角色页 `ShouldShowActDropdown` 恒假，初始 `NActDropdown.CurrentOption` 为 random。 |
| 实际启动 | `NCharacterSelectScreen.StartNewSingleplayerRun` 调 `NGame.StartNewSingleplayerRun`，传实际角色、幕列表、seed、进阶、`GameMode.Standard`、空 modifiers 和 `shouldSave:true`。`NGame` 重新从 active profile 派生 unlock，构造 `Player.CreateForNewRun(character, unlockState, 1)`，以实际幕模型的可变副本调用 `RunState.CreateForNewRun`。该工厂为本局与每玩家各建 RNG/概率集，对每张起始卡运行 `AfterCreated`。随后 `SetUpNewSingleplayer` 内先填充解锁遗物袋、定 Neow 标志和应用进阶，再恰好生成一次房间队列。最后 `NGame.StartRun` 先完成起始遗物的 `AfterObtained`，再 Launch、挂载 NRun、EnterAct(0)。 |

`UnlockState(ProgressState)` 保留已揭示且识别的 epoch、已知 `EncounterStats.Keys` 和 `NumberOfRuns`。Boss 是否已发现来自遭遇键的存在，胜场并非其门槛。首幕首次发现优先顺序另读 `Progress.DiscoveredActs`，不能从仅有 `UnlockState` 的对象恢复。Profile 中的角色进阶、首次教程与地图选幕属于独立输入。正确启动所需的是活跃档案的实际内容；用全解锁集合或同一角色的旧局牌面来推导会跳过这些分支。

[种子实证](seeds.tsv)直接调用固定 DLL 的 canonicalize、deterministic hash 与二选一 draw，期间未构造 RunState。按 `ModelDb.Acts` 的明确顺序，已解锁且已发现 Underdocks 的档案用 `PROFILESTART0001`（有效 `PR0F1LESTART0001`）选 Overgrowth，同种子在未发现档案取 Underdocks 且不消费首位抽样。`PROFILESTART0002` 的已发现档案选 Underdocks。`" Aoi1 "` 和 `"A011"` 有同一有效 seed 与抽样。该证据只覆盖抽样入口，不恢复生成后的未来房间。

## 首次档案、Neow 与进阶的实际切点

- **房间与问号。** `RunManager.GenerateRooms` 用解锁后的池建立队列，再经 `ShouldApplyTutorialModifications` 给每幕应用首次未见 Boss 优先。`Overgrowth.ApplyActDiscoveryOrderModifications` 另在 run unlock 的 `NumberOfRuns == 0` 固定七普通遭遇、两精英和两事件前缀。[队列与成员审计](../README.md)已列每个前缀。进阶 A10 的末幕第二 Boss 在上述覆盖之后才抽，并排除最终第一 Boss，不能在事后只替换第一个。原版 `ShouldApplyTutorialModifications` 对 TestMode 默认返回假，`ForceDiscoveryOrderModifications` 在它之前。另一个 `UnknownMapPointOdds.Roll` 无 TestMode 检查，按 run unlock 的零完成数把头两个 Unknown 解析成事件、第三个解析成怪物，早于 RNG 和 Hook。还有一个 TestMode 关闭且活跃档案零完成数才生效的 `TryGetRoomTypeForTutorial`，只处理首次 `MapPointType.Unassigned`，不能将它用于普通地图的 Unknown。
- **打开地图还是 Neow。** `RunManager.InitializeNewRun → SetStartedWithNeowFlag` 从本局实际 `NEOW_EPOCH` 取值。开启时 `EnterAct(0)` 进入当前图的古神起点并创建 Neow 页，否则 `GenerateMap` 将起点改 Monster，`EnterAct(0)` 进入 MapRoom，先选地图点。零完成局数和 Neow epoch 是不同条件。Neow 的选项沿真实事件随机、角色与原生允许逻辑生成，不能从种子标签或首幕名派生。
- **空档铁甲战士可验证初态。** A0 为 80/80 HP、99 金、五张 Strike Ironclad、四张 Defend Ironclad、一张 Bash、Burning Blood、三个空药水槽，首幕 Overgrowth，未解锁 Neow 时打开地图。A2 Weary Traveler 下，Neow 的 `AncientEventModel.BeforeEventStarted` 先把当前 HP 置零，再按缺口 80% 回血，故进 Neow 的铁甲战士显示 64/80 HP。无 Neow 的相同角色先见地图仍为 80/80。A4 Tight Belt 减一药水槽，A5 Ascender’s Bane 加入一张同名诅咒并记入牌组楼层 1。A1、A3、A6–A9 的原生条件进一步影响地图和之后的房间或战斗，实际调用点列在 [IL 索引](sites.tsv)，无需在开局额外应用。
- **教程 UI。** 首次按 Embark 先检查 `SeenFtue("accept_tutorials_ftue")`。`NAcceptTutorialsFtue` 的两种确认均标记完成，拒绝教程还写 `EnableFtues=false`，然后执行 Embark callback。`SeenFtue` 在已禁用教程时直接返回已看过。另有角色页的单人进阶提示和 `NMapScreen.InitMapPrompt` 的地图教程。原版启用教程时，房间已生成也可能仍需确认 UI。简单跳过这些叠层可交付开局房间和决策路径，但不足以宣称真实首屏或首个合法 GUI 输入完整。禁用图文教程也不会绕过上面按完成局数或 epoch 的地图规则。
- **Neow 开场对白。** `NEventRoom.SetupLayout` 读取当前 Profile 的 `AncientStats` 中该古神的总访问数和该角色访问数，调用 `AncientDialogueSet.GetValidDialogues`、`Rng.Chaotic.NextItem` 选行，并填入当局的 `Act1Name`。首次实际进 Neow 的默认对白是一行，礼物按钮在该行已可用。铁甲战士在 Neow 已访问四次时有三行专属对白，前两行分别有 Continue，`NAncientEventLayout.SetDialogueLineAndAnimate` 到最后一行才启用礼物按钮。这些文本和点击是原生开场的公开信息。`native_profile` 在首个礼物决策交付本次实际选中的全段对白，按句记录说话者和中间的继续标签。同一局的后续读取复用该首发来源。局种子本身不能决定表现随机流选哪一段。[开场读出与依据](neow-dialogue.md)

## CLI 对照和复用约束

既有 `legacy_default` 从默认幕开始，`standard_unlocked` 在 `TestMode.IsOn` 使用全解锁且视为已发现的选幕路线。既有 `RunSimulator.StartConfiguredRun` 还用原始 seed（缺省使用 Unix 秒字符串）、允许直接提供角色和整数进阶、以 `CreateForTest` 而非 `CreateForNewRun` 构造局，强制 Neow，调用 `SetUpTest` 再手工 `GenerateRooms`，且先 Launch 再 FinalizeStartingRelics。两种 native setup 都有 `InitializeNewRun`，`SetUpTest` 缺少自动 GenerateRooms 并默认不写档。已确认五个常规角色的 19 种起始牌均未覆写 `AfterCreated`，这是当前数据范围的等价依据，不能将两套工厂视为通用等价。已有旧配置依赖其实参和原生生成结果，保持该配置身份有利于重放。 [CLI 开局调用点](../../../../../vendor/sts2-cli/src/Sts2Headless/RunSimulator.cs)

按真实档案生成时，启动层应在上局释放前校验配置类型与枚举、档案存在/可用、命名角色是否解锁、进阶范围和档案门槛。原版选择页可夹紧所选进阶；若 CLI 把越权值定义为输入拒绝，其错误必须保留上一帧 revision、合法的再次复用资格和未启动的 profile。既有 Program 先检查参数形态和角色，再在 `CreateAfterHealthyCompletion` 之前清空上一局发布和一次性资格；后续才发生的可预知参数拒绝无法恢复这些状态。修复点是把所有可预知的开局检查集为一个启动前置阶段，并把 RNG、局所有权、可变 profile 安装和释放放到它成功之后。原生运行故障仍维持既有毒化规则。 [协议入口](../../../../../vendor/sts2-cli/src/Sts2Headless/Program.cs)

`ShouldSave=false` 只屏蔽 `RunManager.OnEnded` 中的终局档案更新，不能隔绝进程内进度。原生 `CombatManager.EndCombat` 无条件调用 `SaveManager.UpdateProgressAfterCombatWon`，可增加遭遇键、敌人胜场及已获得的 epoch，且还请求保存进度。CLI 使用隔离内存档时不会改原文件，内存变化仍存在。对同一复制档、同一 seed 的下一局若直接从这个存活对象派生 unlocks，前局新击败的首选未见 Boss 已变为已见，足以让下一局开局队列不同。若宣称每局使用同一静态输入快照，已接受的开局必须装入隔离的新 baseline 实例；另一种有明确来源的策略是禁止该模式在同一进程复用。原版运行局中的 profile 变化可以继续供当局玩家查阅，来源身份仍应标识哪个初始快照。 [隔离图鉴档案说明](../../compendium/entry/README.md)

本轮新增 `native_profile` 入口在释放上一局前解析命名角色、复制进度并计算进阶；普通非法角色返回拒绝，可保留上一个发布。仅在真正启动时安装该副本，再走 `CreateForNewRun → SetUpNewSingleplayer → FinalizeStartingRelics → Launch → EnterAct`。选幕复用真实顺序与单人首次发现规则，生成房间时限定作用域打开 `ForceDiscoveryOrderModifications`，退出设置即复原；不改变全进程 TestMode。该入口优先镜像可执行游戏房间。Random 角色、原版 Embark 和地图 FTUE 仍无 CLI 选项，空白显式 seed 按 CLI 缺省语义由 native RNG 生成。 [档案开局实现](../../../../../vendor/sts2-cli/src/Sts2Headless/AutoSpireProfileStart.cs)

进阶的最终上限须独立核对。固定原版 `ProgressState.ParseCharacterStats` 对已知单条角色记录会将 Max 和 Preferred 约束在 0–10。重复角色先与已有记录做逐字段 Max，再只约束当次输入对象。用固定 DLL 注入铁甲战士模型并直接调用 `ProgressState.FromSerializable`，两条相同角色记录的 Max/Preferred 分别为 5 和 999 时，原版解析结果两字段均为 999。当前 `PrepareProfileRunStart` 已以 `AscensionManager.maxAscensionAllowed` 独立约束档案上限，再夹紧请求或默认进阶。

## 复算

空档初始化先由原版建立铁甲战士的初始发现记录，随后按进程保存一份不可变的档案文本。这里额外的一次序列化会经过原版临时 UID 的构造，后者读取进程级 Chaotic。它与局种子的选幕、房间及玩家随机流独立；同种子同档案不足以保证两次进程的表现随机内容相同。采集端保存本次实际展示的开场对白。

从项目根构建本目录的小工具，原版 DLL 作为数据读取。给第二个参数时才执行四个标量 RNG 例子。提供正常构建的 GodotSharp stub 以加载原版类签名，不创建 Godot 界面或启动一局。

```sh
entry=specs/scene-action-schema-20261117/native-audit/run-generation/profile-start
scratch=$(mktemp -d)
cecil="$PWD/.local/cache/nuget/mono.cecil/0.11.6/lib/netstandard2.0/Mono.Cecil.dll"
original=vendor/sts2-cli/lib/sts2.dll.original
MSBUILDUSESERVER=0 dotnet build "$entry/ProfileStart.csproj" -o "$scratch/bin" \
  -p:AuditTarget=net11.0 -p:CecilDll="$cecil" \
  -p:BaseIntermediateOutputPath="$scratch/obj/" -p:RestoreSources="$PWD/.local/cache/nuget"
dotnet "$scratch/bin/ProfileStart.dll" "$original" | cmp - "$entry/sites.tsv"
dotnet "$scratch/bin/ProfileStart.dll" "$original" "$godot_stub" \
  | sed -n '/^input_json/,$p' | cmp - "$entry/seeds.tsv"
```

未启动真实 CLI 游戏局及原版 GUI。没有验证图文教程中的完整按键路径、随机角色当前版本的 CLI 发布或多人/自定义/每日入口。镜像首幕队列和规则的正例还需以相同档案和有效 seed 的独立运行核对。
