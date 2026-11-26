# 遗物收藏和药水实验室

本页保留原版行为与当时的验证记录。相关展示桥接及专项入口已退役。

固定原版 Steam build `24724944`，游戏 DLL 的 SHA-256 为 `9cb4f1ad8c9f284aa8fec3122ffd6d780bbf543d875c817abdd12ff63fbf12b4`，MVID 为 `57785517-0b16-42b9-8b36-bad6fb28384b`。`NPauseMenu.OnCompendiumButtonPressed` 经 `NCompendiumSubmenu.OpenRelicCollection` 或 `OpenPotionLab` 推入对应册。两个子页走相同的 Release 父入口，均无独立的局数、当前角色或战斗阶段门槛。 [共享暂停入口、选择器条件和场景证据](../entry/README.md)

普通的手牌选择、牌组网格、卡奖和整包都不改变册内容的权限。本地输入仍取决于实际挂载的暂停按钮、挡板和按键消费。`NTopBarPauseButton.OnRelease` 打开 Capstone 时，普通选择叠层暂时隐藏，关闭后恢复待选择的实际叠层。可取消的选择可能先消费返回键。第一课引导、购买阻断、确认弹窗、选目标、牌或遗物详情等另有拦截，底层场景类型单独不能证明暂停按钮仍可点击。查阅端由共同入口判定是否能报告当前现场，两个册投影只读已传入的 `ProgressState` 与档案 `UnlockState`。 [输入来源表](../entry/entry.tsv)

## 页面成员和顺序

| 原版类型与方法 | 复核规则 |
| --- | --- |
| `NRelicCollection.LoadRelics` | 依序 Starter、Common、Uncommon、Rare、Shop、Ancient、Event。Starter 的第一块按 `ModelDb.AllCharacters` 展开实际 `StartingRelics`，第二块通过 `TouchOfOrobas.GetUpgradedStarterRelic` 按同序显示升级品，第二块没有标题。 |
| `NRelicCollectionCategory.LoadRelics` | 普通稀有度从 `ModelDb.AllRelics` 精确匹配。共享遗物用 `LocManager.StringComparer` 按渲染标题排序，随后逐角色池附上本册候选，组内保留 `AllRelics` 枚举顺序。 |
| `NRelicCollectionCategory.LoadRelics` 的 Ancient 分支 | `ModelDb.Acts.AllAncients` 后接共享 Ancient，保留首见次序和 profile 已解锁的 Ancient。候选来自 `AllPossibleOptions` 中实际关联遗物的 canonical 对象，与 Ancient 稀有度求交，再按本地化标题排序。该 Ancient 有统计记录，或任一关联遗物已见时，子组标 `visibility=visible` 并用实际名称，否则标 `concealed` 并用 `UNKNOWN_ANCIENT`。原版在两个标题分支都绘制古神图案，隐藏分组只保存匿名标题及行，避免从资源路径反推出身份。 |
| `NPotionLab.LoadPotions` / `NPotionLabCategory.LoadPotions` | 依序 Common、Uncommon、Rare、Special。最后组准确合并 Event 和 Token。各组从 `ModelDb.AllPotions` 限定稀有度，与普通遗物使用相同的共享排序和角色池尾部顺序。固定原版显示 20、20、20、4 行，共 64。Deprecated 兼容药及 Mock 测试药均在这四组之外。 |
| `LocManager.SetLanguageInternal` | 排序用当前语言 culture 和 `CompareOptions.None`，目前 headless 已接 `en` 和 `zh-hans`。共享块沿用原版 `List.Sort`，Ancient 子组沿用稳定 `OrderBy`。缺授权的本地化资源使输出标记为 `partial`。 |

## 公开面与遮蔽

`LoadRelics` 和 `LoadPotions` 对照当前 profile 的 `DiscoveredRelics` / `DiscoveredPotions` 与其解锁池。判定优先检查解锁，所以已见记录也不能打开当前还是 Locked 的条目。`NRelicCollectionEntry.OnFocus` 和 `NLabPotionHolder.OnFocus` 给 Locked 与 NotSeen 两套泛用提示。前者用共享锁图标，后者显示暗化剪影。两类均为 `visibility=concealed`，用 `concealment=locked|not_seen` 区分。匿名行保留原生可见的表格位置。投影不为匿名行发送模型 ID、可匹配资源路径、内部索引、实例引用或真实提示。

遗物表格点击都走 `NRelicCollectionCategory.OnRelicEntryPressed`，并可左右翻过本册当前列表。`NInspectRelicScreen.UpdateRelicDisplay` 在两类遮蔽状态使用独立的 `inspect_relic_screen` 泛用名字和说明，由 `detail` 提供。Visible 可读实际标题、动态说明、稀有度标签和风味文字。遗物公开表格图标用 `RelicModel.IconPath`。详情的大图需 Godot `ResourceLoader.Exists` 区分普通图、Beta 图或缺图，在 headless 无权威加载结果，所以未发布其资源名。异常的已有发现但当前锁定组合中，原版详情会另按 seen 条件尝试附加提示。投影仍尊重 Locked 身份遮蔽。

药水格由 `NPotionLabCategory` 传入 detached mutable 定义，`NLabPotionHolder` 用它的实际 `PotionModel.ImagePath` 作为公开图标所依据资源。药水册没有点击详情页，Visible 的标题、动态说明和附加提示来自 focus。药水具体角色描边属于原版外观，当前投影只提供主图标资源引用。图标字段为原生 `res://` 路径，未输出纹理字节。古神组图标只在显示真实名字时发出。 [原版提示渲染与实例检查](../../inspection/relic-potion.md)

药水附加提示直接从固定版的 `ExtraHoverTips` 读取。33 个原生覆盖共有 38 个 `HoverTipFactory` 调用点，只构造静态说明、Power、Orb、关联卡面及其延伸。药水说明复用已审核的分离式 formatter，`EnergyVar` 使用副本以避免改写实际药水。遗物沿用已审核的无附加提示和固定 Power 提示分支。其他可见遗物的提示暂以 `tips.complete=false` 和册 `partial` 标记，其已采到的公开标题、说明和属性仍照常给出。图片与提示缺采用缺项或 `partial` 表达，`locked` 和 `not_seen` 专用于原生遮蔽。MVID 无本次证据的游戏 DLL 返回 `unprovided`。 [药水附加提示 IL 位置](potion-extra-tips.tsv)

## 验证

用 .NET 9 SDK 从项目根构建并运行独立检查。检查使用一个正常初始化的原版短局和单独构造的 profile 数据，在内存内验证三类条目、锁定优先、profile 变更、实际古神标题和图标、药水四组全 64 个可见定义、实际牌提示与 Power 提示。对照运行 RNG、局内药槽和发现集合，重复查阅不改变它们。原生遗物附加提示未覆盖的正例保持 `visible`，册报告 `partial`。

```sh
checks=vendor/sts2-cli/tests/Compendium.Inventory.Checks
dotnet build "$checks/Compendium.Inventory.Checks.csproj" -c CompendiumInventory
dotnet "$checks/bin/CompendiumInventory/net9.0/Compendium.Inventory.Checks.dll" "$PWD/vendor/sts2-cli"
```

设置 `AUTOSPIRE_COMPENDIUM_INVENTORY_CAPTURE` 可输出结构化样本。运行成功标记为 `NATIVE_COMPENDIUM_INVENTORY_OK`。源码可用 ILSpy `-t` 对 `MegaCrit.Sts2.Core.Nodes.Screens.RelicCollection`、`Nodes.Screens.PotionLab`、`Nodes.Screens.InspectScreens.NInspectRelicScreen` 和 `Nodes.Screens.MainMenu.NCompendiumSubmenu` 中上列类型取方法体。用 Mono.Cecil 顺序检查 `MegaCrit.Sts2.Core.Models.Potions` 下有方法体的 `get_ExtraHoverTips`，保留所属类型为 `MegaCrit.Sts2.Core.HoverTips.HoverTipFactory` 的方法操作数，可重算药水提示表。检查没有实例化 Godot 原生 GUI，没有用真实玩家存档或展开资源包。
