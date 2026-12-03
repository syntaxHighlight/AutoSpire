# 顶栏楼层、资源与房间

本文中的 `src/schema/` 和 `tests/schema/` 指向历史实现与用例，可从退役前的提交定位。 [历史证据与提交](../../../../../reports/rebuild-evidence.md#node-诊断与历史用例)

固定 Steam build 24724944，原版程序集 SHA-256 为 `9cb4f1ad8c9f284aa8fec3122ffd6d780bbf543d875c817abdd12ff63fbf12b4`。Godot 注册的 `MegaCrit.sts2.Core.Nodes.TopBar` 下有八个控件，其中 Boss 图标已有独立的房间切换规则。可从固定 DLL 逐类型查看 `_Ready`、`Initialize`、`OnFocus` 和它们调用的 getter，再与 `scenes/ui/top_bar.tscn` 的实际绑定核对。[原版脚本分母](../../rule-ledger/RULES.md#从原版注册补足界面类型) · [Boss 图标](../top-bar-boss/README.md)

| 控件 | 固定原版的读出与边界 |
| --- | --- |
| `NTopBarFloorIcon` | `UpdateIcon` 在 IL_0006 取当前房间，有房间才在 IL_001a 读取 `RunState.TotalFloor`。该值是各幕地图历史条数之和。常规进局后楼层标签显示这个数；进入下一幕时，`ActFloor` 重置为零。Punch Off 和 Slippery Bridge 的事件资格分别要求累计楼层至少为 6 和大于 6，新资格仍取决于各事件的其他原生条件。 |
| `NTopBarHp`、`NTopBarGold` | 控件从本机玩家读当前／最大生命及金币；稳定数值已有模型输入。原版聚焦时分别显示 `HIT_POINTS`、`MONEY_POUCH` 固定说明。Neow 的血量插值和交易时的金币弹字有单独的显示时机。 |
| `NTopBarPortrait`、`NTopBarPortraitTip` | 头像取角色图像。普通局 A0 无头像提示，A1 以上可查看角色及从第一级到当前等级的本地化进阶名称；`AscensionHelper.GetHoverTip` 另按模式决定是否展示成就锁定说明。角色和进阶数已有模型字段，有序提示仍待接入。 |
| `NTopBarRoomIcon` | 图标更新从 `BaseRoom` 取房间；`GetHoverTipPrefixForUnknownRoomType` 再区分问号点实际进入的怪物、宝箱、商店或事件。嵌套事件战斗的前景可以是怪物房，而底层仍是事件。原版离开普通房打开地图时保留原房栈；CLI 的 `MapRoom` 可仅为承载地图的后继。当前两种场景都不能从单一 `context.room_type` 导出图标。 |
| `NTopBarModifier` | 已启用的运行 modifier 各有图标和提示。当前规格覆盖的常规开局传入空 modifier 表。 |
| `NTopBarBossIcon` | 当前幕、坐标和实际 Boss 房共同决定展示一枚、两枚或隐藏。末场 Boss 可以隐藏其图标并继续显示楼层。[源条件与实帧](../top-bar-boss/README.md) |

## 已发布的累计楼层

桥接在已确认的稳定地图和普通战斗从原版取得 `autospire.top_bar_floor`，模型读到 `player.total_floor`，原有 `player.floor` 保留幕内含义。缺席时无需从足迹、地图坐标或上一帧估算。顶栏隐藏、过渡、特殊叠层和其他房间的可见窗口仍须各自解释。地图无当前房间时原版不会更新楼层标签，场景文件内的占位字样不能建立一个当步数值。[引擎条件](../../../../../vendor/sts2-cli/src/Sts2Headless/AutoSpireTopBarBoss.cs) · 观察投影（`src/schema/cli-observation.mjs`）

普通英文与紧凑简中各读回首幕及跨幕地图。受控短路径跳过了若干坐标，进入新幕时幕内楼层为 0，累计仍为 1。A10 最终 Boss 的幕内楼层为 16，累计为 6，图标列表为空；这些累计数只描述实际走过的短路径。无当前房间、恢复、奖励页及终局均未发布该字段。将 `AUTOSPIRE_TOP_BAR_FLOOR_FIXTURES` 指向 `.local/bridge-20261118/native-observation/top-bar-floor` 可以从两种实帧复验。[定向原生链](../../../../../vendor/sts2-cli/tests/Operations.Checks/NativeTopBarBossChecks.cs) · 历史存取与策略输入（`tests/schema/top-bar-boss.mjs`）
