# 普通商店药水货架

本文中的 `src/schema/` 和 `tests/schema/` 指向历史实现与用例，可从退役前的提交定位。 [历史证据与提交](../../../../../reports/rebuild-evidence.md#node-诊断与历史用例)

普通单人局在商人处可以免费展开货架，聚焦任一在售药水，读到这瓶药的本地化主说明和附加提示。缺钱、药带已满和禁止获得药水均不影响聚焦。此结论适用于可操作的货架，入店动画、自动购买期间、地图及其他覆盖货架的页面各有自己的输入条件。固定原版为 Steam arm64 build 24724944，`sts2.dll` SHA-256 为 `9cb4f1ad8c9f284aa8fec3122ffd6d780bbf543d875c817abdd12ff63fbf12b4`，MVID 为 `57785517-0b16-42b9-8b36-bad6fb28384b`。

## 从进入房间到读出一瓶药

| 阶段 | 原版方法与 IL 偏移（十六进制） | 对当步观察的含义 |
| --- | --- | --- |
| 生成库存 | `MerchantRoom.EnterInternal` 的状态机在 `0065` 为每一位玩家调用 `CreateForNormalMerchant`。其中 `PopulatePotionEntries` 在 `0018` 用该玩家的 Shops RNG 一次抽三瓶，`003b/0046` 将每项转为可变实例并建立货架行。 | 库存可以先于图形货架存在。实例构造时已经 `MarkPotionAsSeen`，这个写入地点不能证明玩家已经打开或聚焦过。复查已发布选择应复用实物，不得调用抽样器。 |
| 打开货架 | `NMerchantRoom._Ready@00fe` 取 `GetLocalInventory()`。该方法按 `LocalContext.GetMe` 的玩家序号选库存。存活玩家触发 `NMerchantButton.OnRelease@0051` 的 `MerchantOpened`，接到 `NMerchantRoom.OpenInventory@001f`、`NMerchantInventory.Open`。它设置 `IsOpen` 并更新当前输入界面。 | 正常进门时商品仍在收起的货架中。打开无购买费用、不改变商品候选。观察中的可查阅内容按打开后的实际库存解释；同房他人的库存没有这个本地入口。 |
| 首次教学 | 从未开店而直接点离开，`NMerchantRoom.HideScreen@0001` 才查 `merchant_ftue`，未见时加入模态并先标记完成。教学确认按钮只关闭，另一个命中区域经 `NMerchantFtue.CloseFtueAndOpenRug@0006/000d` 开货架后关教学。正常先点商人时，`NMerchantInventory.Open@001b` 自行标记该教学。 | 第一次正常开店同样能查。不必以进入本局之前的教学标记作为资格，已置位本身也不足以指认教学已经消失。 |
| 绑定实物 | `NMerchantInventory.Initialize@0129` 按库存序号调用 `NMerchantPotion.FillSlot`。`UpdateVisual@0051/005c` 比较节点和行的实际 Model，换货时重建节点；`0089` 用当前 Model 调用 `NPotion.Create`。 | 归属当前货架行、当前实物、当前决策。历史同名药、玩家已持有的同名药、静态目录与该实物的参数可以不同。 |
| 聚焦、离开焦点 | `NMerchantSlot.ConnectSignals@001d/005e` 将槽的 FocusEntered、命中区域的 MouseEntered 接到 `OnFocus`；`OnFocus@0024` 调用虚方法 `CreateHoverTip`。`NMerchantPotion.CreateHoverTip@0007/000c/0012` 从当前图标节点取 Model、读它的 `HoverTips`、交给 `NHoverTipSet.CreateAndShow`。离开焦点移除这组提示。 | 控制器和鼠标均有来源。尚未购买也可复查；`EnoughGold` 此时只决定价签颜色。 |
| 预览与购买 | `NMerchantSlot._GuiInput@002c` 与非购买鼠标释放 `OnMouseReleased@0033` 调用虚方法 `OnPreview`。原版 `NMerchantPotion` 沿用空的基类实现。购买输入另经 `OnSelected`、`NMerchantPotion.OnTryPurchase` 状态机 `001e` 进入 `OnTryPurchaseWrapper`。 | 药水没有遗物货架那样的右键检查弹层。药水的附加卡面是同一悬停提示集合的一部分，不应引入额外的检查或购买动作。 |

### 在售、缺货与交互阻断

- `MerchantEntry.OnTryPurchaseWrapper` 的状态机在 `001c/0032` 查有货及金币。实际采购在 `MerchantPotionEntry.OnTryPurchase` 的 `0038` 调用 `PotionCmd.TryToProcure`。Sozu 的同玩家获取否决和没有空药槽分别产生 `FailureForbidden` 与 `FailureSpace`，失败保持原商品。返回货架时只要指针仍在、仍有货，`NMerchantSlot.OnSelected` 的 `008c/009c` 就重新建立提示。购买行为与公共信息的判定分开。[采购虚槽及失败语义](../../action-permissions/callers/sites.tsv)
- 成功后通常清空 Model。`NMerchantPotion.UpdateVisual@0015/001d/003d` 隐藏槽、忽略鼠标、移除提示。The Courier 属于同一玩家时，原版在 `OnTryPurchaseWrapper@0108/0116` 改为补货，重新抽样并将新实例填入原行。固定版 `RestockAfterPurchase` 虽收集现有定义，实际调用 `FillSlot(Array.Empty<PotionModel>())`，可能抽回同一款。旧行引用、旧定义相等都不足以继承旧实例说明。[补货条件](../../action-permissions/conditions.tsv)
- Lord’s Parasol 的 `AfterRoomEntered` 启动 `PurchaseEverything` 后立即返回。原版图形路径在该状态机的 `014d/01c5` 先屏蔽输入再打开库存，`06d8` 开始遍历药水，`0822` 才解除屏蔽。`NMerchantInventory.BlockInput` 设置拦鼠标的挡层并拦截快捷键，默认控制器焦点落在挡层。能看见货架和能聚焦其中药水是两个时点。它在解除屏蔽后才请求同一货架的免费、不可取消删牌，成功返回时该货架的 CardRemovalEntry.SetUsed() 才置位。稳定商店决策可用同一库存的 `CardRemovalEntry.Used == true` 确认这段阻断已经结束；持有此遗物且完成状态尚无见证时仍缺此项。地图、目标选择、已打开的顶栏药水弹层以及调试隐藏提示也未作为普通货架证明。[全局提示阻断](../../event-options/focus/README.md)
- 普通多人商店在入场时为每人各建库存，只将本机玩家的库存接上这些控件；本范围限单人。死亡玩家触发商人按钮会播放死亡对白。Fake Merchant 是事件，`FakeMerchant.BeforeEventStarted@005c` 向独立库存填六件遗物，未填药水。可在事件使用携带的 Foul Potion 属于另一来源。

## 提示内容、显示与副作用

原版 `PotionModel.HoverTips@0009/0015/001a` 先放入此实例的主提示，再拼接虚属性 `ExtraHoverTips`。主提示读当前语言的标题和动态说明，给提示设置 canonical identity 用于原版显示及已见记录。它没有将当前实例替换为 canonical 再渲染。`NHoverTipSet.Init@0008` 按原生规则去重，再将文字和实际卡面送各自容器。升级 Shiv、基础 Soul、Forge 延伸的 Sovereign Blade，以及 Bone Brew 取自货架实例的 Summon，分别给出固定或实例化的附加内容。已核实继承空实现可以发布空列表。无法取得当前译文、模板或卡面时，已取得部分和缺项须保留区别。[提示工厂完整操作数](../../compendium/inventory/potion-extra-tips.tsv) · [渲染、卡面及已见写入](../potion-hover/sites.tsv)

原版 `NPotion.Reload@001d/0033` 读取当前实物的 Image 与 Outline。可选轮廓纹理不存在时由 `PotionModel.OutlinePath` 返回空。货架没有药水册的可见性参数。`NLabPotionHolder._Ready` 才按 Locked 换锁图并隐藏轮廓，按 NotSeen 压暗图像、染淡轮廓，`OnFocus` 也在这些分支使用通用占位文案。普通货架价格的红色是余额不足。稀有度分组、药水册锁定文案、阴影颜色、遗物详情的风味栏没有从货架药水提示取得。未实测各种 DPI、像素、动画遮盖及纹理回退。[药水册遮蔽](../../compendium/inventory/README.md)

在售普通药由规范模型生成可变实例，成功进入药带时 `Player.AddPotionInternal` 才设置持有者。`EnergyIconHelper.GetPool` 对未持有的药回退到药自身的池，用它渲染主说明能量标记。附加 Energy 提示的 `ForEnergyWithIconPath` 优先取本机角色的图标，独立于主说明。读取主说明时原版会写 `EnergyVar.ColorPrefix`，显示提示时还会把相关卡、遗物或药水标为已见。图形货架打开时另有 `NMerchantDialogue.ShowOnInventoryOpen → ShowRandom`，会为欢迎对白使用 Chaotic RNG。桥接可在独立的数值副本上格式化已证内容，避免调用这些 GUI 方法、改写实物或档案、推进 Shops 或 Chaotic RNG。缺失图标不能用私有属性填补。[实例变量的格式化边界](../inventory-values/README.md)

## 可复算的范围

普通商店调用 `PotionFactory.GetPotionOptions`，把角色已解锁池和已解锁的 Shared 池合并，再按 Rare / Uncommon / Common 抽取。首次一批三瓶在每次抽取后移除当次成员。固定池的跨角色并集为 60 个定义，45 个公共、五角色各 3 个专属；一个角色全解锁时最多 48 个候选。事件、Token、Deprecated、Mock 均有独立池。此 60 项中 28 项继承空附加提示，32 项覆写，37 个工厂调用点。注册全集的 33 个覆写、38 个调用点多出的一个是事件池的 Glowwater Potion。[原生池取得和时代条件](../../pool-roots/registered-roots/README.md) · [60 项的池身份](../../action-permissions/potions/models.tsv) · [真实定义上的虚槽归属](../relic-potion-members.tsv)

在项目根运行 `node specs/scene-action-schema-20261117/native-audit/inspection/shop-potion/verify.mjs` 可检查三份已固定来源的成员关系和上述分母。行为偏移以固定 DLL 为准。用 ILSpy 选择相应完整类型并检查 IL 及异步状态机的 `MoveNext` 即可复算，例如 `MegaCrit.Sts2.Core.Nodes.Screens.Shops.NMerchantPotion`、`MegaCrit.Sts2.Core.Nodes.Rooms.NMerchantRoom`、`MegaCrit.Sts2.Core.Entities.Merchant.MerchantEntry`。本专项使用已导出的原版 IL、程序集和先前的来源表；没有运行新对局或重新扫描 PCK。这里不据此认证与游戏的端到端读出、历史存取或正式策略编码。

普通和紧凑两种模式的实帧分别验证了余额不足、药槽已满、同定义不同数值、升级 Shiv 和售出后提示消失。持有 Lord’s Parasol 的实际删牌后继进一步验证，成功免费删牌后可以查看剩余三瓶药水，满槽时三瓶均不可购买。货架实帧与冷读（`tests/schema/shop-potion-inspection.mjs`） · 免费删牌后继（`tests/schema/parasol-shop.mjs`）
