# 顶栏 Boss 图标

本文中的 `src/schema/` 和 `tests/schema/` 指向历史实现与用例，可从退役前的提交定位。 [历史证据与提交](../../../../../reports/rebuild-evidence.md#node-诊断与历史用例)

证据绑定 Steam `24724944` 的原版 `sts2.dll.original`。SHA-256 `9cb4f1ad8c9f284aa8fec3122ffd6d780bbf543d875c817abdd12ff63fbf12b4`，MVID `57785517-0b16-42b9-8b36-bad6fb28384b`。控件类的原版命名空间写作 `MegaCrit.sts2.Core.Nodes.TopBar`，可从 Godot 程序集脚本注册表定位。[当前来源分母](../../rule-ledger/RULES.md#从原版注册补足界面类型) 资源目录 SHA-256 `5f3b15c4d01f6574ee4c450053ab29b3f4632f3868b214f321b7fe77dd7bfafe`。

## 当前控件

`MegaCrit.sts2.Core.Nodes.TopBar.NTopBarBossIcon` 在 `_Ready` 的 `IL_0032`、`IL_0048` 订阅当前 run 的 `ActEntered` 和 `RoomEntered`。`RefreshBossIcon` 的 `IL_0013`、`IL_0025` 读当前幕的主要和第二 Boss 遭遇，随后 `IL_0033`、`IL_0041` 通过 `ImageHelper` 按 Boss 类型与遭遇 ID 选纹理和轮廓。第二图标是第一图标的子控件，偏移 `(30, 22)`。其原生单独着色由 `RefreshSecondBossIconColor` 管理。当前公开字段保存图标定义身份及其顺序。

`get_ShouldOnlyShowSecondBossIcon` 在 `IL_000b` 查当前地图是否有第二 Boss 点，再用 `IL_0018`、`IL_0028` 取并比较当前点与第一 Boss 点。第一 Boss 坐标有第二场时，只显示第二 Boss。原生奖励页继续到地图时仍停留在同一点。`OnRoomEntered` 在 `IL_0014` 查基础房间，普通房间显示控件，Boss 基础房间仅在上述第一场允许显示。`IL_006e` 的 `AbstractRoom.IsVictoryRoom` 在 The Architect 房间强制藏起纹理并禁用输入。

`OnFocus` 只生成一个 `HoverTip`。双图标的 `BossName1`、`BossName2` 绑定 `EncounterModel.Title`，分别见 `IL_0032`、`IL_0047`。单图标用 `BossName`，见 `IL_009a`。`IL_00f9` 将一条提示交给 `NHoverTipSet.CreateAndShow`。`EncounterModel.Title` 为当前遭遇定义的 `encounters/<ID>.title`。该标识来自当前 `Act` 实例。固定构建的十二个 Boss 遭遇定义及对应幕记录于[遭遇根成员](../../run-generation/encounter-members/members.tsv)。`static_hover_tips` 的 `BOSS`、`DOUBLE_BOSS` 标题及说明在两个随引擎的 locale 中均存在。原版图标资源遵循 `images/ui/run_history/<id 小写>.png` 和相应的 `_outline.png` 命名。

`scenes/ui/top_bar.tscn`（19,347 字节，MD5 `838bafa404a2d875fb6f056d8920f7c2`）的 `BossIcon` 由上述脚本控制，父容器接收鼠标，内层纹理允许鼠标穿透。`NClickableControl.ConnectSignals` 接鼠标和焦点进入。[现有固定资源提取](../../compendium/entry/resources.json)显示 `Run` 的 TopBar 位于普通 MapScreen 和 OverlayScreens 容器之后。`NMapScreen.Open` 仍在同一 Run UI。`NCapstoneSubmenuStack.AfterCapstoneOpened` 主动调用 `TopBar.AnimHide`，禁用整树焦点并将其移至屏外，关闭再 `AnimShow`。调试隐藏、全局 hover 抑制和过场像素属于独立的可见性条件。

## 公开范围

[生产投影](../../../../../vendor/sts2-cli/src/Sts2Headless/AutoSpireTopBarBoss.cs)仅在已建当前地图的稳定普通本地单人决策读出。支持 `map_select`，以及原生应用动作成功排空后的普通 Monster、Elite、Boss `combat_play`。战斗中实时房间须与基础房一致。地图点和实际房型须吻合，问号点允许原生抽中的普通怪战。`EnterMapPointInternal` 在房间进入前写入该点与实际房间，投影直接核对当前幕最后一条历史的首房型及遭遇 ID。显式调试入口的房间以弱引用排除，普通行程无需登记房间或复制历史。[原生问号规则](../../run-generation/profile-discovery/README.md)

当最后一个 Boss 房的控件按原版规则隐藏时，`icons` 为已证空数组。若 CLI 合成 `MapRoom` 站在唯一或最后 Boss 坐标，旧基础房间无法由该结点重建，字段省略。恢复、奖励、事件、选择器、暂停及其他未证叠层同样缺该字段。投影仅读取本幕已选遭遇。

普通和紧凑共同使用唯一 `autospire.top_bar_boss`，其中有序 `icons` 保存完整遭遇 ID。可格式化的 `title`、`description` 保持一条原生悬停。缺失、空白或无法格式化的文案保留未知，图标仍可供读取。B 将身份存为 `scene.top_bar_bosses`，悬停复用 `inspections` 中的 `top_bar_boss` subject 和结构化 `PublicFace`。旧帧保持未提供，现有 `context.boss` 及独立地图查询各按其来源读取。A 仅按当前两遭遇引用与语言复用一条免费查阅结果，每步重读显隐与当步位置。

## 定向证据

`Operations.Checks` 的 `top_bar_boss`、`top_bar_boss_single` 以 Ironclad 和 `ADVANCE-PROBE` 运行原生生成。短夹具通过原生 `EnterAct` 和定向点进入采集房间，正式 Boss 由公开 `select_map_node` 进入。验证后继时用 Whirlwind 和受控 HP 缩短战斗。普通帧用英文，紧凑帧用简中。两个场景均保存实际普通怪战、地图与单 Boss 房。A10 另保存首 Boss、该场奖励、返回地图、第二 Boss 和 The Architect。A10 在公开旅行前将问号点的 Monster 概率设为 1，原生随机结算和房间生成实际进入 `(5, 2)` 的 `ENCOUNTER.DEVOTED_SCULPTOR_WEAK`。在同坐标显式调试重入同一遭遇后，历史仍在，原生字段省略。

| 实帧 | 顶栏 |
|---|---|
| A0 Act II 初始地图、普通战斗 | Kaiser Crab / 帝皇蟹 |
| A0 单 Boss 房 | 已知隐藏 |
| A10 Glory 初始地图、普通战斗 | Test Subject & Aeonglass / 实验体 & 永世沙漏 |
| A10 问号点原生怪战 | Test Subject & Aeonglass / 实验体 & 永世沙漏 |
| A10 首 Boss 房、离开首场奖励后的地图 | Aeonglass / 永世沙漏 |
| A10 第二 Boss 房 | 已知隐藏 |
| Neow、首场奖励页、The Architect、同坐标调试重入 | 无该字段 |

Glory 同一帧的兼容 `context.boss.name` 是 `Test Subject #C{Count}`，可具体区分原生顶栏悬停的文字及来源。英语测试将当前 Encounter 标题暂设为空白、当前说明暂设为无法格式化的模板，核对图标、可用文本和合法动作仍保留。两种 wire 各只保留一份字段，读取前后 RNG 相同，冷存取后的动作和提示一致。实帧来自 headless 引擎的 `SnapshotProtocolFrame` 和 `PolicyWireEncoder`。

A0 与 A10 分别循环调用缓存命中一万次。稳定地图约 437–457 ns/次，两批各累计 96 B。稳定战斗约 233–258 ns/次，两批各累计 0 B。该测量只含原生投影与缓存命中。实帧普通/紧凑新增 JSON 字段为 28–326 B，含分隔逗号及默认转义。

引擎 SHA-256 `80aa11d2680fdd97c4240991718195b707af487bfecb839c033d0e5c55f0b73d`。本地证据位于 `.local/bridge-20261118/native-observation/top-bar-boss/`。

| 文件 | SHA-256 |
|---|---|
| `dual.json` | `6f206808fb5db612acd6827dde48015fefed95c0ad5c52435bd3a4d629bd09c0` |
| `single.json` | `388274b821aef8f2b60f7e0f68d05584d22652143b7322aa3eabd21d0917cf4b` |

从 Release 原生检查复现，然后用 B 验收冷存取。

```sh
topbar_path=.local/bridge-20261118/native-observation/top-bar-boss
topbar_dll=vendor/sts2-cli/tests/Operations.Checks/bin/Release/net9.0/Operations.Checks.dll
AUTOSPIRE_TOP_BAR_BOSS_CAPTURE="$topbar_path/dual.json" \
  .local/runtime/dotnet/dotnet "$topbar_dll" "$PWD/vendor/sts2-cli" top_bar_boss
AUTOSPIRE_TOP_BAR_BOSS_CAPTURE="$topbar_path/single.json" \
  .local/runtime/dotnet/dotnet "$topbar_dll" "$PWD/vendor/sts2-cli" top_bar_boss_single
```

历史用例 `tests/schema/top-bar-boss.mjs` 通过 `AUTOSPIRE_TOP_BAR_BOSS_DUAL_FIXTURE` 和 `AUTOSPIRE_TOP_BAR_BOSS_SINGLE_FIXTURE` 分别读取双 Boss 与单 Boss 样本。
