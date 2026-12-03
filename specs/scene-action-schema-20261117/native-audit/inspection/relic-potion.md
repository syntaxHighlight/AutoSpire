# 遗物与药水的公开详情

本文中的 `src/schema/` 和 `tests/schema/` 指向历史实现与用例，可从退役前的提交定位。 [历史证据与提交](../../../../reports/rebuild-evidence.md#node-诊断与历史用例)

固定 Steam build `24724944`。原版 `sts2.dll.original` 的 SHA-256 是 `9cb4f1ad8c9f284aa8fec3122ffd6d780bbf543d875c817abdd12ff63fbf12b4`。[原生索引](relic-potion-members.tsv)列出 299 个非抽象 `RelicModel` 后裔及 66 个非抽象 `PotionModel` 后裔，还有相关 getter 的实际声明类型和方法 token。分母包含废弃、调试或未证实可达的定义。这里只用原版界面消费点、条件及有区分力的样例确定公开范围。

## 实例查阅入口

- 持有的遗物由 `NRelicInventoryHolder.OnFocus` 取实际 `RelicModel.HoverTips`。主提示渲染实际 `Title` 与 `DynamicDescription`。熔化时使用 `RELIC_IS_MELTED` 包装，其他可变实例在 `IsUsedUp` 时使用 `RELIC_USED_UP`。点击由 `NRelicInventory.OnRelicClicked` 把当前库存实例列表传给 `NInspectRelicScreen`。完整详情在相应解锁且已发现时显示当前标题、稀有度、动态描述、flavor、图标，并可另示意 `HoverTipsExcludingRelic`。这个详情页主体文本直接用 `DynamicDescription`，与库存的状态提示是不同入口。
- `NPotionHolder.OnFocus` 和 `NPotionPopup` 都使用实际槽内 `PotionModel.HoverTips`。空槽有独立提示，打开弹层后由弹层呈现，使用按钮能否点击另按当前场景和药水条件计算。药水名字与描述来自当前语言，`DynamicDescription` 为本地化模板注入实例 DynamicVars 和能量图标。原生 `PotionModel` 的这些入口没有为每瓶药水开放一个任意数量的计数显示。
- `NHoverTipSet.Init` 在前端实例化前调用 `IHoverTip.RemoveDupes`。相同 ID 的非实例提示可被后来的 smart 提示替换，实例提示还有自己的保留条件。静态召唤提示存在时会压掉动态召唤提示。图鉴中的 `NRelicCollectionEntry` 和 `NLabPotionHolder` 则按 `ModelVisibility` 分流。Visible 才显示模型 tips，NotSeen 使用未知提示和暗化外观，Locked 使用锁定提示和锁定资源。这些状态与角色能从静态字典读出模型定义是两回事。

## 计数、状态与具体参数

`NRelicInventoryHolder.RefreshAmount` 只在 `RunManager.IsInProgress && Model.ShowCounter` 时显示 `DisplayAmount`。38 个 `ShowCounter` 覆写按实现分为 18 个恒真、3 个恒假、10 个直接调用战斗进行门、2 个受 `IsUsedUp` 控制、1 个由可变对象的存储牌数量控制，以及 4 个由 `DisplayAmount` 或剩余次数条件间接控制。另有 36 个 `DisplayAmount`、10 个 `IsUsedUp`、2 个 `IsStackable` 覆写。`StackCount` 是另一个模型属性，UI 徽标由 `DisplayAmount` 判定，不能用叠数代替公开计数。没有真实活动局状态时，即使 `ShowCounter` 恒真也没有这个库存徽标。

| 反例 | 原版能够查到的信息与 CLI 边界 |
| --- | --- |
| Winged Boots | 每次实际使用更新 `DynamicVars[Rooms].BaseValue`，同一数值进入详情里的 `{Rooms}`，也进入剩余使用次数。耗尽后 `ShowCounter` 假，悬停进入已用尽包装。CLI 现有精确参数保留已变更的 Rooms，`counter=null` 保留徽标缺失，原版包装词仍未单列。 |
| Pael's Legion、Pael's Tooth | Legion 的 `ShowCounter` 依赖 `DisplayAmount>0`。战斗外、canonical 或冷却耗尽时它返回 −1，此条件不会泄漏隐藏冷却。Tooth 的徽标只在实例存有牌时给数量，`UpdateCardList` 写入当前**已存储**牌标题列表，由 `{CardTitles}` 显示。回收哪张由之后战斗结束的 Rewards RNG 决定。CLI 保留计数及字符串审计参数；不能从后续随机抽取结果预填当步详情。 |
| Tea of Discourtesy | `ShowCounter` 恒假，`ExtraHoverTips` 却包含 Dazed 牌面及该牌自己的关联提示。动态对象另有 `Heal` 和 `Combats`，英、中文主体描述使用 `DazedCount`。现行 CLI 只发布有精确提示依据的 `DazedCount`。旧帧中的 `Heal`、`Combats` 在模型观察与已提交历史中均被滤除。`CombatsLeft` 阶段影响 used-up 包装。 |
| Sea Glass | 唯一覆写遗物 `Title`。Orobas 创建其公开选项之前给相应角色写入 `CharacterId` 和 `Character.StringValue`，随后才按该角色生成牌选择。事件选项用当前原生标题与可见参数。已持有实例的详情现在也保留角色专名，动态描述另有可读替换缺口。 |
| Ashwater、Flex Potion | Ashwater 的额外原生提示是 Exhaust 规则。Flex Potion 描述的 Strength 值可从当前实例参数得到，额外提示也有力量说明。两者目前都没有保留完整提示关系。静态定义有稀有度、目标、使用类型及经过依赖检查可读的基础参数，无法替代当前实例的提示位置和内容。 |

221 个遗物、48 个药水覆写基础参数声明，136 个遗物、33 个药水覆写 `ExtraHoverTips`。提示工厂既能引用固定 keyword／Power，也能生成可升级的独立牌面、按持有者选择能量图标，或将动态参数绑定到具体提示。全量索引只登记覆盖成员，未把任意 getter 的结果当作公开。持有物品的参数行须有当步语言模板或已核实固定字面的依据。无法从格式化结果还原的基础值、私有参数和内部叠数保留缺项。[库存公开值](inventory-values/README.md)普通兼容 `description` 仍多为原始双语模板，紧凑模式允许省略展示字符串。已有商店实物详情也会读实际模型的标题、稀有度、flavor 和关联提示，不能由店价或同目录定义填补。 [生产者的库存行](../../../../vendor/sts2-cli/src/Sts2Headless/AutoSpireObservation.cs) · [原生静态目录](../../../../vendor/sts2-cli/src/Sts2Headless/AutoSpireStaticCatalog.cs)

## 蜡制与已熔化的已验证投影

ToyBox 在公开奖励建立时给实际奖励实例置 `IsWax`，之后每隔其描述给定的场次数熔掉库存中从左到右的第一件未熔蜡制遗物。`RelicCmd.Melt` 通过 `Player.MeltRelicInternal` 验证持有、蜡制及尚未熔化。它保留库存实例，置 `IsMelted` 和 `Status=Disabled`。同样的 Disabled 也可能来自非熔化效果。`RelicModel.Title`、`UpdateTexture` 和主悬停分别消费蜡标题、蜡或熔化外观和熔化状态。

已持有的实例行成对发布 `wax`、`melted` 布尔。读旧帧缺失时保留 `not_provided`，半对或非布尔拒绝。奖励选择页是单独的较早入口，`RelicReward.Description` 已用实际实例 `Title`，`NRewardButton.OnFocus` 也能在拾取前看到实际蜡提示。现在只有实际公开的 `RelicReward` 读取实例 Wax 标题。Toy Box 的候选尚未建成或公开时没有这类奖励行。

普通及紧凑模式在已持有的蜡制遗物、已显示的 Wax 奖励和已有角色归属的 Sea Glass 上发布可选 `inspection_title`。支持原生 `TOY_BOX.waxRelicPrefix` 和五个 `SEA_GLASS.{角色}.title` 精确键。读取器在当前持有索引或实际奖励引用下存为详情标题。局内实体和静态目录继续使用各自的定义 ID。缺失时不补猜，错误键、类型和普通模式中的冲突标题都会被拒绝。生产按原生实例、当前语言与变体复用标题，普通遗物跳过这条格式化路径。

`Observation.Checks relic_inspection` 以一个受控非战斗地图局启动。普通 Burning Blood 两旗为假，获得实际 Wax Anchor 后为真／假，执行原生 `RelicCmd.Melt` 后为真／真。熔化前后是同一实例引用。随后验证持有 Sea Glass 的 Venom Glass、Lich Glass 两种标题及缓存失效。在同局触发 Toy Box 的真实奖励任务，领取前的五项 Wax 标题、奖励引用与定义在默认和紧凑投影一致。JS 用同一原生夹具读回两模式并验证坏键、错误主体和旧帧缺失。这个用例复验原生模型、奖励创建与公开传输，无需打开原版 GUI。 [原生检查](../../../../vendor/sts2-cli/tests/Observation.Checks/NativeRelicInspectionChecks.cs) · 读取回归（`tests/schema/relic-inspection.mjs`）

## 重算成员索引

在本目录使用已安装的 .NET 9 及 Mono.Cecil 0.11.6。固定程序集的 token 可继续用 [TestMode IL 入口](../test-mode/README.md#重算)定位。

```sh
dotnet build relic-potion-index/RelicPotionIndex.csproj "-p:CecilDll=$CECIL_DLL"
dotnet relic-potion-index/bin/Debug/net9.0/RelicPotionIndex.dll /path/to/sts2.dll.original > /tmp/relic-potion-members.tsv
diff -u relic-potion-members.tsv /tmp/relic-potion-members.tsv
```
