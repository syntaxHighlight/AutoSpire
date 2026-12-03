# 原版事件按钮的悬停提示

本文中的 `src/schema/` 和 `tests/schema/` 指向历史实现与用例，可从退役前的提交定位。 [历史证据与提交](../../../../../reports/rebuild-evidence.md#node-诊断与历史用例)

审核固定原版 Steam 24724944。程序集 SHA-256 为 `9cb4f1ad8c9f284aa8fec3122ffd6d780bbf543d875c817abdd12ff63fbf12b4`，MVID 为 `57785517-0b16-42b9-8b36-bad6fb28384b`。范围为常规单人事件按钮。同一程序集中的多人和非正常入口单列。复用[事件选项构造表](../construction.tsv)和[卡牌提示资源证据](../../scene-closure/dynamic/README.md)。

## 当前按钮、去重与渲染

- `EventModel.SetEventState` 同步把参数集合加入 `CurrentOptions`。调用方若用惰性 LINQ 或随机抽样准备选项，已发布页面的权威集合在这一步固定。`NEventRoom.SetOptions → NEventLayout.AddOptions` 消费当前实际选项，完成后改用无 tips 的 Proceed。`NClickableControl.RefreshFocus` 要求可见、可用或明确允许禁用时 focus，并有鼠标或控制器焦点。`NEventOptionButton.OnFocus` 进一步要求 `!Option.IsLocked`。锁定按钮仍显示标题和说明。致死红光、多人提交保护和投票另属执行条件。动画、对话与叠层决定按钮何时开放，不能把旧页面可查内容沿用到下一步。
- `NHoverTipSet.CreateAndShow` 在 `shouldBlockHoverTips` 为真时早退。写入来自 `NTargetManager` 的开始／结束及 `NPotionPopup` 的进入／移除。全局调试隐藏在 `Init` 后把节点 Visible 设为 false。锁定时无需读取或枚举值。已验证的空集合可以明确为空。未证的视图条件、未知 provider 或格式化失败应给缺项。水晶球格子、合成弃局确认、未开放的下一页及未挂在按钮上的候选都无此来源。
- `IHoverTip.RemoveDupes` 对每个按钮单独运行。空 ID 直接追加。同 ID 只找已接纳序列里首个非实例项。若不存在就追加。旧项非 smart 或新项是 smart 时移除旧项并把新项追加到末尾。旧 smart 和新非 smart 时保留旧项。若存在静态 Summon 的 ID，统一删掉动态 Summon 的 ID。随后分发到两个原生容器并保留各族内顺序。文本提示的 ID 可能只是本地化键组合；模型身份只取有来源的原生模型或已核实语义，避免从展示名反查。
- 固定 DLL 两个实现为 `HoverTip` 和 `CardHoverTip`。`NHoverTipSet.Init` 对前者取已格式化的标题、说明和图标，标题允许缺省，另有 debuff 背景。标题和正文可来自 `LocString`、已格式化字符串、关键词、静态概念，以及遗物、药水、Power、附魔、affliction 和 Orb。公开数值来自当步模板实际消费的值和渲染结果，不能从附带的整份 DynamicVars 推断。实际渲染可改变档案和本局发现记录，读取当前提示不会执行这些写入。[写入时点与后续读取者](discovery.md)
- `NHoverTipCardContainer.Add` 把实际 `CardHoverTip.Card` 交给 `card_hover_tip.tscn` 的 `NCard.UpdateVisuals(PileType.Deck, CardPreviewMode.Normal)`。卡节点默认 Visible，此路径不查询图鉴的已发现和解锁状态。原生显示使用实际模型的标题、牌类、能量、星星、可见附魔和 Deck 牌面，计算普通预览时可用当前模型目标。`CardHoverTip.Id` 是定义 ID，已升级实例追加 `+`。工厂若收到 `upgrade:true` 会先克隆、升级并 finalize，之后仍以 Normal 模式展示已升级的牌。`ShowUpgradePreview` 另属其他 UI 入口。卡可升级并不会在本提示再生成未来牌面。独立提示牌不会自动成为持有牌或能提交的动作对象。

## 来源分母

[sources.tsv](sources.tsv) 给出固定 DLL 中 300 个 EventOption 读写、构造和关联站点。每行含实际方法体、IL 偏移和输入附近指令。附近指令可跨分支和先前参数，须和方法体共同判断。

| 入口 | 固定 DLL 统计及条件 |
|---|---|
| 接受数组的构造 | 124 站点，109 个直接空数组，14 个原地填数组，1 个 Lost Wisp 把遗物与 Decay 提示列表 `ToArray`。数组重载内部 `ToList`。 |
| 接受 IEnumerable 的构造 | 63 站点，1 个显式空。25 个直接 `FromCardWithCardHoverTips`，11 个 `FromEnchantment`，7 个 `FromRelic`，3 个 `FromRelicExcludingItself`，4 个直接模型 `get_HoverTips`，3 个 `RelicTrader.GetRelicHoverTips`，4 个 `Concat`，1 个 Neow modifier 的 `ToArray`，1 个 EndlessConveyor 的 `Dish.hoverTips`。另有 2 个数组重载的 `ToList` 和 1 个 FromRelic 内部转发。 |
| 遗物选项 | 102 个 `EventModel.RelicOption` 含内部转发。泛型创建可变遗物，最终经唯一一条 `EventOption.FromRelic` 传 `relic.HoverTipsExcludingRelic`，并赋实际事件 Owner。该值是原生额外提示。直接 `HoverTipFactory.FromRelic` 可带遗物主提示。`WithRelic` 两条引用只绑定遗物，Ancient 可另画按钮遗物图标。 |
| 复制、赋值和读取 | 唯一复制调用在 `MockEventModel`，沿用同一个集合。三个 setter 分别在两个实构造和复制构造。无外部 setter、背字段引用或任意 `Func<IEnumerable<IHoverTip>>` 参数。两个读取是复制构造和 `NEventOptionButton.OnFocus`。OnChosen 委托属执行。 |

[providers.tsv](providers.tsv) 记录 72 个工厂调用、2 个 CardHoverTip 构造、9 个提示 getter 和 8 个 `Dish` 聚合入口。33 个牌提示工厂调用均显式传入 `upgrade:false`，实际升级牌面可来自 Slippery Bridge 传入的实例。[deferred.tsv](deferred.tsv) 查固定模型的三个相关 getter、同外层类型 helper、可定位的委托和状态机。发现 `PotionModel` 和 `HelicalDart` 的惰性 `Concat`，均先构造组成项再连接。未命中该范围的迭代器状态机或直接 RNG。三条委托分别为已有牌堆、卡和生物查询。完整遗物 `HoverTips` 在 getter 内 AddRange。卡 `HoverTips` 物化额外项后返回 Distinct。事件的四处 Concat 均连接已经构造的提示来源。可以消费当前按钮已有集合，重新执行原选项工厂可能重抽候选或改变注册表。跨模型调用与运行时扩展的全部副作用仍未普查。

## 定向反例

| 来源 | 当前可查边界 |
|---|---|
| Tinker Time | 卡类阶段构造三项再取两项，rider 阶段构造已掷出的两项。两个生成 helper 都调用 `Owner.RunState.CreateCard<MadScience>`，并写入实际类型和 rider。重新调用会注册新牌。直接读取当前按钮的 CardHoverTip 才能保留同 ID 的不同牌面，不能在全页按 ID 去重。 |
| Slippery Bridge | 初始或 Hold On 提交后 `GetNewRandomCard` 已选定具体牌。Overcome 的提示持有该牌实际实例，可显示已经升级的牌面。枚举无需重抽，其余可移除牌仍不可见。 |
| Endless Conveyor | 八种 Dish 构造，Seapunk Salad 绑定 Feeding Frenzy，Jelly Liver 绑定 Transform，其余六种直接空。抽菜先于该页，focus 只取已选的 `Dish.hoverTips`，不透露之后的随机菜。 |
| Doll Room、Wongo | Doll Room 的初始随机按钮无具体遗物提示。付出成本后，具体遗物按钮才有完整提示。Wongo 仅在可用的 Featured Item 绑定其已确定商品，金币不足时另建锁定按钮。隐藏的预抽商品不能用于补提示。 |
| Ranwid、Relic Trader、Future of Potions | Ranwid 先确定需交付的本玩家实际库存对象，然后构造按钮。Relic Trader 主动给出旧遗物及新遗物提示。Future of Potions 每瓶有自己的实例提示，语义键相同也不能合并。具体卡奖仍由实际交易后生成。 |
| Neow、Mock、多方共用 | Neow modifier 提示仅由实际启用配置构造，常规无 modifier 局不消费。唯一复制属于 Mock。多人共享用本地实际可 focus 已展示的按钮，远端和提交保护另判。 |

当前证据支持当前 unlocked 按钮的提示发布。Ancient 按钮的另有图标、所有动态牌面精确数值、全部跨模型 getter 副作用、档案发现变化、多人和复合控件的真实时点仍需验证。未运行游戏或展开资源包。

## 复算

在仓库根使用本机 Mono.Cecil 0.11.6。

```sh
base=specs/scene-action-schema-20261117/native-audit/event-options/focus
scratch=$(mktemp -d)
dotnet build "$base/FocusSources.csproj" "-p:CecilDll=$CECIL_DLL" \
  -p:AuditTarget=net11.0 --artifacts-path "$scratch"
for table in sources providers deferred renderers; do
  dotnet "$scratch/bin/FocusSources/debug/FocusSources.dll" \
    vendor/sts2-cli/lib/sts2.dll.original "$table" | cmp "$base/$table.tsv" - || exit 1
done
```

## 原生读出与实帧

普通和紧凑 CLI 在当前可用事件按钮的 `autospire.choices[].hover_tips` 发布焦点内容。按父按钮调用原版去重，输出可空标题、可证正文、实际牌面以及原生已绑定的遗物或药水。已证空是 `complete:true, items:[]`。读不回的原生格式化参数标为 `complete:false`，同时保留可证项。锁定按钮、水晶球格子和合成确认或对话按钮不发布这个字段。附加图像和卡牌已着色效果图标没有独立读出。

定向原生检查 `Operations.Checks event_option_focus` 通过。用例覆盖同键不同药水、锁定按钮不枚举提示、同按钮原生去重、Tinker Time 各原生牌面、读前后牌变量及随机流和已见集合一致。Future of Potions 的 Energy Potion 能量图标读出保持当前药水的 `EnergyVar.ColorPrefix` 不变。原版药水的模型克隆共享动态变量，因此渲染已验证来源时只在新文本中复制会被设置颜色的能量变量。

固定种子 `event-hover-native` 的英文普通和中文紧凑捕获用 headless SHA-256 `eced1eab3229c65d506cae53fa8d53d596a85768e8aa99d6f4af363b9441eab0`。两种模式的测试均验证同一决策的 `get_state` 回读、锁定按钮、牌面差异及规范快照存取。Stone of All Time 的 LIFT 从已选药水字段恢复 Fire Potion 的 20 点伤害，PUSH 从当前原生 `PushVigorousAmount` 恢复 8 点额外伤害。原生专项另验证同 ID 不同数值的药水绑定、事件随机流不变，以及带能量图标的 Stone 药水因原生缓存历史持有人不明而保留部分提示。Room Full of Cheese 的 SEARCH 绑定原版规范实例 Chosen Cheese，补全战斗结束时增加 1 最大生命的说明。用内置调试入口进入待测房间，采样不需执行整局。

```sh
base=specs/scene-action-schema-20261117/native-audit/event-options/focus
capture=$(mktemp -d)
node "$base/capture.mjs" "$RUNTIME" "$HEADLESS_DLL" "$capture"
```

历史用例 `tests/schema/event-option-tips.mjs` 从 `AUTOSPIRE_EVENT_FOCUS_FIXTURES` 读取这组样本。

## Tinker Time 局部格式化成本

同一固定种子的 rider 页有两个不同的 Mad Science 实例。克隆、预览和运行时条件各自从实际牌读取，两张牌的正文不同。二者共用同一 `MAD_SCIENCE.description` 模板。原版 `LocManager.SmartFormat` 每次调用 `SmartFormatter.Format(provider, rawText, variables)`，解析得到新树。嵌套选择中的 `Format.Split` 缓存随树清理。同次格式化可以复用语法树，具体牌面的选择分支和值仍各自执行。

固定 .NET 9 单线程本地探针关闭分层编译。每项预热 256 次，再对同一对实际牌重复 2,000 次，用当前线程分配计数。对照的两组参数来自各自牌的原生 `AddExtraArgsToDescription` 及动态变量编排，返回正文先逐字比较过。此处不含 JSON、IPC 或整局推进。

| 操作 | 每对平均耗时 | 每对分配 |
|---|---:|---:|
| 实际 focus 投影所有步骤 | 99.6 µs | 230,602 B |
| 仅复制两张实际牌 | 2.5 µs | 5,520 B |
| 已备好副本时调用原生牌面说明 | 69.6 µs | 213,877 B |
| 已备好两组参数，原生字符串重载分别调用 | 58.6 µs | 205,565 B |
| 每对新解析一棵树，分别格式化两组参数，再归还树 | 44.2 µs | 142,131 B |
| 仅解析和归还两棵树 | 18.1 µs | 6,336 B |

实际新增的无压字段在两种模式的样本里分别为初始空按钮 42 B、两瓶药水 315 至 330 B、Bugslayer 828 至 832 B、Tinker Time rider 771 至 786 B。查询已有决策复用原帧。两牌格式化共用当步语法树的对照仍有约 31% 的格式化分配空间，但要在原生 `GetDescriptionForPile` 下接入将触及整个 SmartFormatter 入口。本轮保留原生调用，也保留两组参数和单树归还方式供定向复测。
