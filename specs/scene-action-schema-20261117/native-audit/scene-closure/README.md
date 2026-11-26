# 已审场景的静态实例依赖

Steam build 24724944 的 26 个已审场景包含 79 个显式节点实例绑定，指向 32 个不同场景，其中 2 个已在根集合。沿这些绑定递归，只新增读取 52 个场景、204,498 字节。本批证实哪些场景、脚本和控件被挂接。单人常规局下，控件能否使用、显示什么、动作如何结算，仍需沿其原生方法和当前条件判断。[原始 26 个场景与程序集身份](../README.md) · [原有成员和判定](../rule-ledger/RULES.md)

| 距根的最短实例深度 | 新场景 | 场景正文读取字节 |
|---|---:|---:|
| 1 | 30 | 125,817 |
| 2 | 17 | 64,778 |
| 3 | 5 | 13,903 |

三个层级取得 107 条脚本声明、125 个节点脚本绑定、70 个节点实例绑定。新增场景没有序列化的信号连接，运行时注册的信号仍需读方法体。68 个不同的脚本路径中，66 个首次出现在这批资源绑定，另 2 个是两批共有的 MegaLabel 和 MegaRichTextLabel。两批合计已读 78/1,037 个场景。其余 959 个在 PCK 目录有记录，本次没有读取正文。[52 个场景与审核方向](scenes.tsv) · [逐节点及资源身份](members.tsv)

## 与局内观察和动作有关的入口

固定 PCK 的 `scenes/screens/card_selection/` 目录共有九个屏幕。奖励与通用牌组选择的两个根已在首批读取，其余七个正文合计 40,717 B。沿实际节点实例新增附魔前后牌面容器、跳过按钮和卡牌预览持有器三个资源。本轮七个屏幕和三个子场景合计实读 47,145 B，新增 24 个脚本声明、25 个节点脚本绑定、46 个节点实例绑定。累计 88 个不同场景，余下 949 个尚未由这两次静态闭包读正文。[选牌的 105 条资源身份与绑定](card-selection-members.tsv)

| 已读范围 | C# 脚本声明 | 节点 C# 绑定 | 不同 C# 完整 URI |
| --- | ---: | ---: | ---: |
| 首批 26 个场景 | 64 | 105 | 47 |
| 实例依赖新增 52 个场景 | 107 | 125 | 68 |
| 选牌新增 10 个场景 | 24 | 25 | 15 |
| 合计 88 个场景 | 195 | 255 | 125 |

每个 C# 声明和节点绑定的完整 `res://` URI 都命中固定程序集相应类型的 `Godot.ScriptPathAttribute`，区分目录和大小写。每个绑定还必须能在本场景的外部脚本声明中找到。另有 `res://scenes/backgrounds/little_light_script.gd`，首批声明 1 次、绑定 10 次，归 GDScript。复核复用了 26 个根的缓存及后两批 TSV，未重读 PCK。该结果证明具体脚本的资源身份，节点的启用条件、玩家可查内容仍按各入口的方法体判断。[路径验证器](script-paths.mjs) · [程序集与资源对照结果](../comparison.json)

附魔选择的标题、说明绑定原生 `MegaLabel` 和 `MegaRichTextLabel`。单张确认容器实例化 `enchant_preview.tscn`，内有各自的 Before 和 After 卡牌持有器。多张确认容器另有 Confirm 和 Cancel。原版 `NDeckEnchantSelectScreen` 在原始上限为 1 时才初始化单张预览，其他情况在多选容器逐一展示所选原牌。玩家确认两张时，不能从单选场景的资源存在推出可知两张附魔后牌面。读取脚本和节点的目的在于定位真正的观察与动作来源。[选牌调用与后继](../selectors/README.md)

位置为原版程序集 MVID `57785517-0b16-42b9-8b36-bad6fb28384b` 中的方法及十六进制 IL 偏移。含 `MoveNext` 的位置属于对应异步方法的状态机。下表只断言列出的调用和可分辨的条件。[完整范围与场景规则](../../coverage.md)

| 入口 | 控件或动作的原生去向 | 对 RL 契约的意义 |
|---|---|---|
| 商店的卡牌、遗物、药水和移除卡牌格 | 卡牌、遗物、药水的 `OnTryPurchase` 状态机在 `001e` 调用 `MerchantEntry.OnTryPurchaseWrapper`。移除牌在 `001f` 调用自己的三参数重载。卡牌 `OnPreview@003e` 打开 `NInspectCardScreen`，遗物 `OnPreview@0049` 打开 `NInspectRelicScreen`。 | 查看和购买使用不同路径。查阅到的事实属于当前观察。购买、收费移除与后续选牌需要自己的合法域、费用和后继。 |
| 卡牌详情和升级勾选 | `NInspectCardScreen.ToggleShowUpgrade@0008` 刷新展示。`UpdateCardDisplay@0023/004e/0065/0075/00a0` 涉及克隆牌、条件升级、显示升级、降级和悬停说明。 | 公开的原牌、升级对照与提示可能不同。各条目的实际实例、所处界面和能否切换决定观察可用性。 |
| 战斗牌堆与叠层 peek | 三个牌堆按钮挂在 `combat_piles_container`。基类 `NCombatCardPile.OnRelease@0172` 打开牌堆界面，`NCardPileScreen.OnPileContentsChanged@003f/0079` 条件排序后送入牌格。`NCombatUi.OnPeekButtonReady` 运行时连接 Toggled。 | 分开处理可查阅的牌组、展示顺序、实际抽取顺序和当前叠层的查看权限。[牌组与查阅规则](../../reference.md) |
| 手牌、结束回合与战后结算 | `NPlayerHand.OnHolderPressed@006e` 进入打牌，选牌确认 `OnSelectModeConfirmButtonPressed@0011` 交付选中牌。`NEndTurnButton.CallReleaseLogic@00a1/00a6` 构造并排入结束回合动作，另一分支 `00bf/00c4` 构造并排入撤销。`NCombatUi.ShowRewards.MoveNext@0233` 请求房间结算，`ProceedWithoutRewards.MoveNext@0088` 直接继续。 | 队列可见性、可打、待确认选择、跳过结算须按状态分别裁定。撤销分支的存在仍需单人可达性证据。 |
| 星数 | `NStarCounter.RefreshVisibility@001b` 读取玩家星数，`000a/0043` 有可见性写入。 | 公开计数与显示条件是两项事实，零值不能替代字段可用性的推导。 |
| 宝箱、奖励和离开 | `NTreasureRoom.OnChestButtonReleased@0001` 开箱。`OpenChest.MoveNext@0077/00f9/015c/01f2` 分别处理常规奖励、额外奖励、初始化遗物和开始选择。`OnProceedButtonReleased@0006` 打开地图。 | 开箱和领取分别产生后继。正常奖励、额外奖励、遗物选择及离开的条件须在引擎侧保留。 |
| 水晶球工具 | 大、小工具都挂有 `NDivinationButton`。`NCrystalSphereScreen.SetBigDivination/SetSmallDivination@001f` 设置相应工具，`OnCellClicked.MoveNext@005f` 把选择的格子交给小游戏。 | 工具和格子共同决定后继。此绑定证据不涉及物品布局或图层像素。[水晶球发布与遮蔽](../../cli-publication-v4.md) |

## 已知排除与未解项

- 开局配置、排行榜、分享和远端玩家界面有节点绑定。其中局外配置和多人操作不进入单人常规局的当步动作域。若开局配置改变生成池或公开内容，保留在发布配置与局身份。通用按钮、滚动、投票容器或材质的存在不单独证明某个动作合法。
- 终局出现的本局结果、发现项和历史按钮需区分。`NRunHistory.DisplayRun` 读取楼层、模式、时间与历史，查看往局属于局外资料。本局终局实际公开的结算和发现应按终局观察或披露审核。字体、辉光、横幅、图标和 NPC 对话中的规则信息保留待查。图鉴导航按钮只能证明入口，条目解锁、遮蔽及实际内容需另查。
- 959 个未读场景中有三个具体例子。遗物详情 `scenes/screens/inspect_relic_screen/inspect_relic_screen.tscn`、牌堆界面 `scenes/screens/card_pile_screen.tscn`、提示 `scenes/ui/hover_tip_set.tscn` 均没有本批显式实例边，相关原生打开方法却能从商店或牌堆控件到达。所给 79 根边的静态实例闭包已经求完，动态创建、继承方法、运行时信号与代码加载的场景继续开放。这些结果用于游戏到 CLI 的读出审核；CLI 到观察和动作 schema 的字段存取另按发布契约核查。

## 复验

先按父目录步骤取得含节点绑定的 `pck.json` 与含 `uiTypes[].scriptPath` 的原版 `native.json`。从本目录复验完整 URI 时，以下两条均不打开 PCK 文件。负控分别修改脚本声明和节点绑定的目录，保留原文件名。[原生索引生成步骤](../README.md) · [提取器](extract.mjs)

```sh
node extract.mjs --cached-paths "$AUDIT_WORK/pck.json" "$AUDIT_WORK/native.json"
node --test script-paths.test.mjs
```

需要从原资源重建静态实例闭包时，先估算新增正文读取量，再运行相应分支。

```sh
node extract.mjs "$GAME_PCK" "$AUDIT_WORK/pck.json" --estimate
node extract.mjs "$GAME_PCK" "$AUDIT_WORK/pck.json" --check "$AUDIT_WORK/native.json"
node extract.mjs "$GAME_PCK" "$AUDIT_WORK/pck.json" --emit > "$AUDIT_WORK/scene-closure.tsv"
node extract.mjs "$GAME_PCK" "$AUDIT_WORK/pck.json" --check "$AUDIT_WORK/native.json" --card-selection
```

检查锁定 PCK 目录 SHA-256 `5f3b15c4d01f6574ee4c450053ab29b3f4632f3868b214f321b7fe77dd7bfafe`、26 个根路径及原成员表的 79 个实例绑定，核对全部场景目录路径，再按 PCK 目录中的 MD5 验证实际读取的子场景。354 行成员含 52 个场景的深度、字节量与 MD5，另有 302 条声明或绑定。新增和缺失均报错，分类表也须与全部新增场景双向一致。分类是人工审定的审核方向，成员身份由提取器重建。原有规则成员表继续独立统计。原生调用点可用 `ilspycmd -il -t 完整类型名 原版DLL` 核对，例如 `MegaCrit.Sts2.Core.Nodes.Screens.NInspectCardScreen`。[原有成员表](../rule-ledger/members.tsv)
