# 持有遗物与药水的可读值

固定原版 Steam build `24724944`。原版 `sts2.dll.original` 的 SHA-256 为 `9cb4f1ad8c9f284aa8fec3122ffd6d780bbf543d875c817abdd12ff63fbf12b4`。[模型索引](../relic-potion-members.tsv)覆盖 299 个具体遗物和 66 个具体药水类型。[IL 位点](sites.tsv)覆盖它们的 335 个 `CanonicalVars` 内部构造操作数、15 个直接写入位点和叠数调用。构造位点包括多个字段及集合中的各个构造。它是固定定义的分母，原版实际显示内容还要看语言、条件和实例。

## 原版可读来源

- 当前持有的遗物浮动提示经 `RelicModel.HoverTip` 使用 `DynamicDescription`。当前药水槽经 `NPotionHolder.OnFocus` 或 `NPotionPopup` 使用 `PotionModel.HoverTips`，主提示也使用 `DynamicDescription`。两个 getter 把 DynamicVars 加入模板的解析上下文，这一步并没有显示所有变量。只有当前渲染模板实际消费的参数及另有可见证据的固定值进入实例数值。空槽没有物件参数。已用尽和熔化的两个遗物提示包装在随附英中资源中都保留原描述。
- `NRelicInventoryHolder.RefreshAmount` 要求 `RunManager.IsInProgress && Model.ShowCounter`，显示的是 `DisplayAmount`。图标状态在活动局的 `RefreshStatus/UpdateTexture` 可见，Normal、Active 与 Disabled 分别使用静态、脉冲或禁用外观。原版叠数只命中 `06001be5@IL_004b/0055` 的 `IncrementStackCount` 本身，方法无直接调用者。Circlet 与 DeprecatedRelic 的 `IsStackable` 覆写不会给库存增加 `ShowCounter`。发布 `StackCount` 没有原版徽标或提示根据。
- `diff()` 与能量／星图标用预览值，裸数值的 `DynamicVar.ToString()` 用 `IntValue`。百分增幅使用 `Convert.ToInt32((BaseValue - 1) * 100)`。只有能从当前文本完整读回的实例基础值才发布。进行 `diff()` 或图标展示时，预览值与基础值须相等且为 Int32 整数。百分增幅需恰好可转换成整数百分比。`CalculatedVar` 的基础操作数及仅作条件的 `BoolVar` 不走此通道。
- 英中主模板中实际的字符串条件是 `.StringValue:cond:首分支|字面回退`。原版 SmartFormat 先检查字符串是否空，仅格式化选定分支。嵌套变量及本条件的 `{}` 在非空分支才可读。审阅过的两分支复数格式仅在复数分支写出实际值且单数明确表示一时可以单独作数值证据。只用变量改变单复数标签且另处也未显示数值的引用不足以授权数值。

## 反例与可读对照

| 原版对象或字段 | 应有的公开范围 |
| --- | --- |
| Tea of Discourtesy | `CanonicalVars` 构造 `Heal`、`Combats` 和 `DazedCount`。`Combats` 来自实际 `CombatsLeft`。英中正文都只格式化 `DazedCount`，额外提示仅来自 Dazed 牌，`ShowCounter` 恒假。旧 `stats` 和旧 `vars` 直接发布三个字段，错误暴露精确倒计数。公开的已用尽包装与底层精确数值是两回事。 |
| Winged Boots | `TimesUsed` setter 更新 `DynamicVars[Rooms]`，原版正文确实显示 `Rooms`，活动局未用尽时徽标也显示剩余次数。保持实际值，不发被隐藏的叠数。 |
| Pael's Tooth、Wongo's Mystery Ticket | 前者的 `CardTitles` 是已经存储的牌标题，后者的 `RemainingCombats` 是真实正文。各自将来随机回收的牌和实际生成的遗物候选仍由后继原生 RNG 决定。核对本组当前直接写入没有提前生成并塞入这些候选。 |
| Archaic Tooth、Touch of Orobas、Dusty Tome、Sea Glass | 同一个 `StringVar` 可以决定是否走当前显示分支。Archaic 的首分支才插入 `AncientCard`，Touch 类似。Dusty Tome 与 Sea Glass 在准备实际公开选项时才建立对应数据。这里只在当步非空主提示分支保存已渲染信息，没有调用会新生成候选或刷新牌面的额外提示。 |
| Arcane Scroll、Pomander 等固定值 | 已复核的九个文字常量使用精确匹配。两份原版正文都把 Arcane Scroll 和 Pomander 的一张写成字面，若实际 `Cards` 不等于 1 则不凭字面发布。Pael’s Claw 的 `Cards=3` 与“所有 Defend”没有相同含义，Gigantification 的原始 Power 堆数也不能用三倍攻击的正文作等值读取。 |
| Flex Potion 和 Energy Potion | Flex Potion 的 `StrengthPower` 是当前可读实例值。Energy Potion 的能量图标独立读取预览量。若曾产生同一公开图标而基础值不同的状态，保留基础值会泄漏额外内部值。当前正常持有药水类仅基础 `DynamicDescription` 写能量图标颜色，未找到药水数值变更的独立原版写点。 |

固定 DLL 的 `RelicModel.get_DynamicVars`、`PotionModel.get_DynamicVars` 未检出来自这两类体系以外的直接操作数。另有 13 个具体 relic 写入点涉及 Archaic Tooth、Bone Tea、Dusty Tome、Ember Tea、Pael's Tooth、Sea Glass、Tea of Discourtesy、Touch of Orobas、Winged Boots 和 Wongo's Mystery Ticket。不能据直接操作数覆盖反射、间接 hook 或未来构建。全窗口的变体提示、非主提示额外可读参数以及隐藏状态表象属于独立验证范围。

## 发布与复验

`autospire.inventory_values_source=native_inventory_tooltip_v1` 绑定当前 `relics[].stats` 与 `potions[].stats` 的已审阅来源。空列表表示这次没有可证明的可读参数。旧 `state.player` 兼容 `vars` 用同样的门，只保留可精确映射的 Int32，版本和引用仍由当前决策决定。两条路线只缓存受支持语法的模板读取计划，不缓存动态值。这里没有改变独立的商店货架、新事件选项、静态定义或战斗技能参数。

`Observation.Checks inventory_values` 用一份控制地图局核对 Tea 隐藏变量改变而同一公开行仍然一致、Winged Boots 的现行次数、Archaic Tooth 条件分支、普通药水、固定值、百分比和值与预览不一致的负例。固定构建的 Release 检查通过，两个传输都读取同一公开来源标记。设置 `AUTOSPIRE_INVENTORY_VALUES_CAPTURE` 可从同次检查保留两种传输的实际帧。 [原生检查](../../../../../vendor/sts2-cli/tests/Observation.Checks/NativeInventoryValueChecks.cs) · [发布实现](../../../../../vendor/sts2-cli/src/Sts2Headless/AutoSpireInventoryValues.cs)

使用本机 .NET 9 与 Mono.Cecil 重算位点，读原版方法体的具体 token 可复用 [IL 入口](../../test-mode/README.md#重算)。

```sh
dotnet build InventoryValueSites.csproj "-p:CecilDll=$CECIL_DLL"
dotnet bin/Debug/net9.0/InventoryValueSites.dll /path/to/sts2.dll.original > /tmp/inventory-value-sites.tsv
diff -u sites.tsv /tmp/inventory-value-sites.tsv
```
