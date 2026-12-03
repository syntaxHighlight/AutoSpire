# 动态场景中的交互控件

本文中的 `src/schema/` 和 `tests/schema/` 指向历史实现与用例，可从退役前的提交定位。 [历史证据与提交](../../../../../../../reports/rebuild-evidence.md#node-诊断与历史用例)

本表按上层路径表逐键复核其余 28 个交互候选和 19 个通用控件。固定 Steam build 24724944 的原版程序集 SHA-256 为 `9cb4f1ad8c9f284aa8fec3122ffd6d780bbf543d875c817abdd12ff63fbf12b4`，MVID 为 `57785517-0b16-42b9-8b36-bad6fb28384b`。固定 PCK 目录 SHA-256 为 `5f3b15c4d01f6574ee4c450053ab29b3f4632f3868b214f321b7fe77dd7bfafe`。上层候选表保持原样。[路径来源](../README.md)

[成员表](members.tsv) 为 47 个目录键分别记录来源与普通单人决策边界。31 项追到实际节点实例或导出的 `PackedScene` 绑定，9 项目前只在已读取的设置父场景前缀中声明，7 项保留加载入口未决。场景的类型、声明、实例和原版可操作条件各有自己的证据。`card_intent.tscn` 是一个例子。实际多人场景直接声明了 `CardIntent` 节点并挂脚本，当前已证明的消费入口没有经过这个独立资源。宝箱实际调用的 `treasure_relic_holder.tscn` 与这里未定位的 `relic_holder.tscn` 绑定同一脚本，路径仍是两个不同资源。[程序集与静态闭包](../../../README.md)

## 假商人的可查阅货架

本次发现了普通单人假商人货架的详情缺口。旧 `ShopState` 已经能在 `shop` 决策买入实际遗物，但 `relic_inspection` 门只接受 `MerchantRoom`。现行 `HasFakeMerchantRelicInspection` 另接受原版已证、普通单人无修饰器、尚未转战的实际事件库存。它核对本机存活的事件 Owner 与库存 Owner、当前原生同一库存及稳定窗口，再把已有详情结构挂到 `buy_relic` 对应货位。 [桥接 ShopState](../../../../../../../vendor/sts2-cli/src/Sts2Headless/Presentation/RunSimulator.RoomState.cs) · [当前详情门](../../../../../../../vendor/sts2-cli/src/Sts2Headless/AutoSpireShopRelicInspection.cs)

| 原版阶段 | 固定来源和条件 |
| --- | --- |
| 生成真实库存 | `FakeMerchant.IsAllowed` 要求 CurrentActIndex ≥ 1，单人并持有 Foul Potion 或至少 100 金币。`BeforeEventStarted` 用事件 Owner 建立独立 `MerchantInventory`，事件 RNG 从九个固定 Fake RelicModel 抽六。`06003583@004f` 将每个真实可变模型及 Owner 交给 `MerchantRelicEntry`。`SetModel` 计算原价，并在 `0600518f@001e` 标为已发现。事件资格中的 100 金币没有成为货架聚焦或详情门。 |
| 打开货架 | `fake_merchant.tscn` 实例化本机商人按钮与 `NFakeMerchantInventory`。`NFakeMerchant._Ready@007c` 按 `StartedFight` 决定是否接按钮，死者没有正常商人交互。它在 `0600842c@0176` 用该事件 Owner 的库存初始化 UI，库存仍关闭。按钮调用 `OpenInventory@001f` 的 `NMerchantInventory.Open`。先打开才能触及六槽，打开本身不支付、不抽取或替换遗物。欢迎对白另用表现 RNG，查阅投影不需要调用这段 GUI。 |
| 确认实例 | `fake_merchant_inventory.tscn` 六个 `SlotsContainer/Relics/MerchantRelic1…6` 均实例化普通店用的 `scenes/merchant/merchant_relic.tscn`。`NFakeMerchantInventory` 只覆写导航，基类 `Initialize@00d9` 把每个实际库存行交给 `NMerchantRelic.FillSlot`。它按当步 `Model` 显示和更新，Model 清空会隐藏槽。若原生补货换了实例，读新 Model。 |
| 免费看详情 | `NMerchantSlot._GuiInput@002c` 的 controller confirm 或 `OnMouseReleased@0033` 非左键分支调用 `OnPreview`。`NMerchantRelic.OnPreview` 把当前 `_relicNode.Model` 同时作为唯一列表元素和当前页传给 `NInspectRelicScreen.Open@0049`。该路径不用进入购买分支，也不检查售价和余额。正常聚焦另外走 `CreateHoverTip@000c`，读同一模型的 `HoverTips`。详情与短提示各有一份原生表现，不能套用详情的遮蔽到短提示。 |
| 主体与附加 | `NInspectRelicScreen.Open` 取当前档案解锁集合。`UpdateRelicDisplay` 分锁定、未发现和已发现，后者显示实际标题、原生稀有度、本地化动态说明与 flavor。它另查已发现并读 `HoverTipsExcludingRelic@0223`，这处门独立于详情主体的解锁。固定九个 Fake 定义都在 `EventRelicPool`，继承 `GetUnlockedRelics => AllRelics`，正常实际入架又已标发现，因此常规在售实例显示其自己的内容。 |
| 关闭或转战 | 地图、详情遮挡、库存关闭都要沿原生输入现场判断。Foul Potion 从同一事件触发挑衅，完成后 `StartedFight=true`，商人入口消失，余货和另一个 Fake Merchants Rug 进入战斗奖励路径。Rug 不属于六个可买候选。已售、当前未抽到与其他人的对象不属于这个货架。 |

九个商品的原生附加内容可按下表限定。已用 Fake 实例的 `Title` 和 `DynamicDescription` 取模型自身，不把 `Anchor???` 等名字回译成真物，也不从真遗物补出更有利的数值。常规店的详情桥接已有固定 Power 提示支持和一般说明格式化。下面两类 `Static` 与 `ForEnergy` 的文本均由实际货位实例读取。双协议夹具分别核对假锚的格挡、假茶具的能量和假蛇眼的混乱。能量图标仍有独立的实例来源。[遗物槽和动态属性的固定成员表](../../../../inspection/relic-potion-members.tsv)

| 实际 Fake 商品 | `ExtraHoverTips` |
| --- | --- |
| Fake Anchor、Fake Orichalcum | 各一个原生 `Static(Block)`。 |
| Fake Happy Flower、Fake Venerable Tea Set | 各一个 `ForEnergy(this)`，能量图标由这个实例的原生上下文决定。 |
| Fake Snecko Eye | 一个 `FromPower<ConfusedPower>`。 |
| Fake Blood Vial、Fake Lee’s Waffle、Fake Mango、Fake Strike Dummy | 继承空附加列表。 |

同一原生货架的普通与紧凑夹具覆盖余额不足、余额充足和购买后售空。生产程序集 SHA-256 为 `fbe98bafbc888be2968408ccb75f82e0412b853b2a661114b520f7fc0da578b3`，夹具为 `c5bdfb62532d0ac524ec6bc94aa2dc84df2a40b0f21b21b5a1a921eebf252c08`。假蛇眼、假锚和假茶具分别提供混乱、格挡和能量的原版提示。购买赝品芒果后只撤回已售货位的查阅。图形窗口过渡期间的可见性仍未测。归档冷读与购买（`tests/schema/shop-relic-inspection.mjs`）

## 其他可见边界

- `NDeckEnchantSelectScreen` 绑定单张 `NEnchantPreview`。它读本次选中的牌和实际附魔，决定采用单张预览还是多选确认；现有 `enchantment_selection` 已核这一来源。`NChoiceSelectionSkipButton` 在普通卡牌选取以及遗物屏都有实际节点，但后者的 `RelicSelectCmd.FromChooseARelicScreen` 在固定程序集没有上游调用或取址。Doll Room 虽然会产生遗物分支，使用的是事件页选项，不能据其名称把该选择服务变成可执行动作。[选择器调用分母](../../../../selectors/README.md)
- `NCreature` 绑定 `NCreatureStateDisplay` 与真实 `NHealthBar`。攻击目标箭头挂在 `NTargetManager`，只服务已经打开的目标输入。原版阵营、存活与队列守卫仍是实际的合法域。远端意图和反应轮已有多人门，`NMultiplayerTimeoutOverlay.Initialize` 只为 `NetClientGameService` 启轮询，不能替代普通单人执行超时判定。[目标守卫](../../../../action-permissions/card-targets/README.md) · [意图入口](../../../../intent-readout/README.md)
- `Run` 的 TopBar 确实挂原生牌组、地图、暂停与药水快捷按钮。牌组排序与 View Upgrades 改免费查阅视图。选择下一地图点、弃药及真实用药各走已有命令。现有顶栏楼层、Boss、头像进阶和原生房间图标的不同覆盖已在专审列明，这批成员绑定不证明顶栏在所有叠层上可操作。[顶栏公开范围](../../../../inspection/top-bar-controls/README.md) · [局内图鉴](../../../../compendium/entry/README.md)
- `VerticalPopup` 复用名称含 `abandon_run` 的两按钮，用途由 `NAbandonRunConfirmPopup` 或设置弹窗等外层传入。确认主动弃局需要真实原版入口且不等同自然败局。自定义开局、每日挑战、档案和报告菜单各有独立动作或配置，不纳入已开始的普通局策略。设置场景只读前 12,288 字节，目录和实际类型不足以闭合位于后半的具体实例。
- Hive 下普通烟雾与实际休息选项分开，弱烟雾仅见独立粒子本体，尚未定位运行父级。`hive_little_lights` 还有自身 GDScript，当前没有排除其所有载入或动作路径。名称类似测试、设置或派生脚本不能把剩余七项宣布全局不可达。[未决成员](members.tsv)

## 复验

[读取表](resources.tsv) 冻结 29 个新读取的正文，共 250,731 字节。另有设置前缀 12,288 字节，以及 Game、Run、TopBar 三份缓存正文，共 39,059 字节。合计使用 302,078 字节。只读取这些命名场景或此前已缓存的同字节正文。每份完整正文复核目录的 MD5 和所读内容 SHA-256，前缀则复核固定目录中的文件身份与精确前缀 SHA-256。没有展开包内其余场景、纹理或资源。

```sh
audit=specs/scene-action-schema-20261117/native-audit/scene-closure/dynamic/path-origins/interaction
node "$audit/verify.mjs" "$GAME_PCK"
node "$audit/verify.mjs" "$GAME_PCK" --emit | cmp "$audit/bindings.tsv" -
```

验证逐键比较上层 47 项与本表，核对固定 PCK 目录、正文和全部 57 条绑定记录。`AUTOSPIRE_INTERACTION_RESOURCE_CACHE` 可指向以目录键保存的文件树以复用已取内容，仍校验目录和内容摘要。原版方法可用 ILSpy 在相同程序集查看上表类型，异步方法看其 `MoveNext`。`declared` 只证明在精确前缀里存在资源声明，`open` 表示这组局部资源里尚无匹配的挂接。负例不解释为全包没有任何入口。
