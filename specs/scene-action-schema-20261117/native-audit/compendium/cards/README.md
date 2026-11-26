# 原版 Card Library

本页保留原版行为与当时的验证记录。相关展示桥接及专项入口已退役。

固定 Steam build 24724944，原版 `sts2.dll.original` SHA-256 为 `9cb4f1ad8c9f284aa8fec3122ffd6d780bbf543d875c817abdd12ff63fbf12b4`，MVID 为 `57785517-0b16-42b9-8b36-bad6fb28384b`。从既有 PCK 目录定位三份小场景并逐份核对条目 MD5。目录 SHA-256 为 `5f3b15c4d01f6574ee4c450053ab29b3f4632f3868b214f321b7fe77dd7bfafe`。暂停和档案门槛见 [图鉴入口审计](../entry/README.md)。

| 原版资源 | SHA-256 |
| --- | --- |
| `scenes/screens/card_library/card_library.tscn` | `b7ad3049f4edced0e61b5277b86315e3516a2abd5c510cf0da0e75dc3c1e4610` |
| `scenes/cards/card.tscn` | `ca8f1cf93536b0d0d03daa7e9bd00073013316abcd158a82f6bfe4dc832b9cba` |
| `scenes/screens/compendium_submenu.tscn` | `0b81ff37b804ac94c8a047d9fcbb19a3343fbcd526422e95b0b25dfc76db70c7` |

## 纳入、筛选和顺序

`NCardLibraryGrid._Ready` 从 `ModelDb.AllCards` 只取 `ShouldShowInCardLibrary`。`AllCards` 是角色和公用牌池成员与角色起始牌组去重后的集合。固定版注册 603 张，7 张 mock 不在该集合，`CARD.DEPRECATED_CARD` 与 `CARD.MAD_SCIENCE` 在集合中但明确退出图鉴。参与查阅的 594 个身份全部能经至少一个筛选查到，共 604 个位置。10 张同时满足两个原生筛选谓词。测试记录重叠身份，发布按组保留。

`card_library.tscn` 的 `PoolFilters` 是四列网格，子节点顺序为 Ironclad、Silent、Regent、Necrobinder、Defect、Colorless、Ancients、Misc。`NCardLibrary._Ready` 只在档案 `UnlockState.Characters` 含对应角色时显示该角色按钮。五个角色和 Colorless 按 `card.Pool` 判定，Ancients 按 `Rarity == Ancient`，Misc 按 Status、Curse、Event、Quest、Token。这些按钮使用场景的纹理。Colorless、Ancients、Misc 另有 `card_library.POOL_*_TIP` 的悬浮说明。入口标签和说明另来自 `main_menu_ui.COMPENDIUM_CARD_LIBRARY.title` 与 `.description`。

首次打开按玩家角色选择单一池，无本地角色用 Ironclad。搜索为空，类型、稀有度、费用筛选及升级与统计均未开启，Multiplayer Cards 勾选，包括原版对应成员。每组投影这一默认筛选组合在免费选择该组后的结果。`NCardGrid.SetCards` 依稀有度、类型、解析能量、当前本地化标题、ModelId 排序，再稳定把 Locked 放到末尾。各组的固定版位置数依次为 90、91、91、91、91、65、19、66。中、英文排序分别使用 `zh-Hans` 与 `en`，与 `LocManager` 对应。

`NCardLibrary.UpdateFilter` 的可选条件包含类型、稀有度（Ancients／Misc 禁用稀有度控件）、基础耗能及能量或星费 X、多人专属过滤和已发现卡的搜索。排序按钮可改各键及次序。未发现卡排在已解锁部分的原位，默认搜索为空使其仍占位。发布只给默认排序与筛选状态的数据，保留玩家自己改变视图的空间。

## 遮蔽和可查牌面

`RefreshVisibility` 用档案的 `DiscoveredCards` 与原生各池 `GetUnlockedCards(profileUnlocks, CardMultiplayerConstraint.None)`。`GetCardVisibility` 判定 Locked、NotSeen、Visible。`NCard.UpdateVisuals` 在两个遮蔽分支使用 `card_library.LOCKED.*` 或 `UNKNOWN.*`，能量是问号，星费隐藏。`UpdateTypePlaque` 仍写入实际类型。类型位于 `card.tscn` 的 `CardContainer/TypePlaque/TypeLabel`，独立于施加模糊的 `PortraitCanvasGroup`。遮蔽输出只有锁定状态、公开文案和类型，不含卡 ID、真实费用、原画地址、牌面或升级。

`NCardLibrary.ShowCardDetail` 由卡格主键和副键触发，入口检查发现记录。`NGridCardHolder` 默认可点击，Card Library 没有对 Locked 另禁用。档案中已有发现但缺当前 epoch 的 `CARD.BLOOD_WALL` 在默认格仍为 Locked，玩家点击可查真实牌面及升级。投影同时保留这个格子的 `grid_face` 和可展开内容。选中仍未发现的卡不产生这项详情。

正常牌面来自 `NCard.UpdateVisuals(PileType.None, Normal)`。`NGridCardHolder.UpdateCardModel` 通过 `MutableClone` 和 `UpgradeInternal` 构造免费升级，`ShowUpgradePreview` 走 `GetDescriptionForUpgradePreview()`。已发现但锁定的卡来自 `NInspectCardScreen.UpdateCardDisplay`，其升级克隆先置 `UpgradePreviewType.Deck`。牌池模板无 owner、pile、附魔或活动战斗上下文，`UpdateDynamicVarPreview` 在 run 与 combat 均为空时直接返回。投影只清理独立克隆的 preview，原版格式化器在写 `EnergyVar.ColorPrefix` 时仍作用于克隆。定向检查对全部可见成员比较真正常态及升级格式化结果、中英文标题和费用图标值。

## 验证范围

引擎和 `Observation.Checks` 按原有本地项目构建后，以 `Observation.Checks.dll <fork 目录> compendium_cards` 运行。可用 `AUTOSPIRE_COMPENDIUM_CARD_FIXTURE=<输出路径>` 保留稀疏及完整发现的中英文卡牌册。测试用隔离档案准备已发现身份，执行固定版原生 `GetCardVisibility` 和 `SortingAlgorithms` 作逐项对照，再进入一场定点战斗复查作用域、已有牌面、发现和 RNG。未运行完整一局，也未使用玩家存档。 [原生专项](../../../../../vendor/sts2-cli/tests/Observation.Checks/NativeCompendiumCardChecks.cs)

卡牌册标为 `partial`。图鉴统计、额外卡牌或关键词提示、遮罩下的原生画面和自由组合筛选器未随此接口发布。稳定局内查询、权限以及数据保留由公共图鉴入口另行验证。
