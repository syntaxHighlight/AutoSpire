# 事件选择历史的原版写入与地图显示

固定 Steam build `24724944` 中，原版事件选择在同步器启动实际选项任务后立即写历史。CLI 先前直接调用同一个 `Chosen()`，所以真实玩法与结果可照常发生，地图历史却可能漏掉该行。直接枚举了 93 个相关 CIL 写入、调用与展示锚，其中 `EventChoices` getter 的 8 个直接读点均已逐个核对。该字段的持久化、地图显示和指标受影响，未发现用它决定事件后继、遗物解锁或胜负的生产读者。这只分离所审字段的影响，旧样本的其他行为仍取决于各自证据。[完整成员、偏移与签名](sites.tsv)

## 原生提交时间

`NEventOptionButton.OnRelease` 的 `0600840d@010a` 才将实际按钮实例交给 `NEventRoom.OptionButtonClicked`。锁定按钮或多人被禁止的致死按钮在提交前返回。单人致死红光本身不阻止提交。房间先检查选项，继而有两条路径。

- 原生 `IsProceed=true` 在 `06007d12@0012` 直接调用 `EventOption.Chosen` 后返回，不经历史写入器。固定原版四处显式 flags 构造中三处为真。包括完成事件后 `NEventRoom.SetOptions` 合成的 Proceed、`Hook.ShouldAllowAncient` 拒绝古神交互的退场按钮，以及 Trial Reject 页的 Double Down。Double Down 只打开独立弃局确认，取消和确认均不构成通常选项历史。普通选择不能从标签或 key 是否含 `PROCEED` 判断。
- 其余真实按钮由 `06007d12@0041` 交给 `ChooseLocalOption`。非共享本地 `06001455@00c4`、非共享远端消息 `06001454@00cd`、共享选择实际落地 `06001456@008e` 是 `ChooseOptionForEvent` 的全部三个直接调用。共享本地票先等待投票逻辑，主办提交与客户端收到结果分别调用同一共享结算入口。单人若事件标记为共享也由本地一票推进。共享组分别对实际玩家执行及保存，不能按投票数预写。

唯一 `SaveEventOptionToHistory` 直接调用在 `06001457@01a0`。同步器取得玩家当前的同一个 `EventOption`，在 `06001457@018e` 调用 `Chosen()`，把 `TaskHelper.RunSafely` 包装任务加入 pending，再立即保存。同步回调可能已换页或改动动态量，保存仍使用原选项对象。异步回调可能正等待卡选择、奖励、动画或之后才失败，历史不等任务成功，也不阻塞原生回调。一个已 faulted 的返回 Task 仍按上述顺序传给日志包装，选项写入与最终结果是两个事实。合法性拒绝、首次未提交，以及普通房间 Proceed 等绕过路径不会经过这个写入器。

写入器 `06001458` 先查 `ShouldSaveChoiceToHistory`。随后将 `HistoryName` 的 `LocString` 赋给 `Title`，并创建空字典。仅在 `ShouldSaveVariablesToHistory` 为真时把入口 `HistoryName.Variables` 的键值浅拷贝。现时当前地图格或玩家条目不存在就不追加。唯一非恢复的 `List<EventOptionHistoryEntry>.Add` 是 `06001458@009d`。它保留已提交的选项顺序，不按选项键或译文去重。

## 七个策略调用与真实变量

| 原生策略 | 调用数与例子 |
| --- | --- |
| `WithOverridenHistoryName` | 1。Doll Room 的 `OptionFromChoice` `06003552@0095` 明确用本次已选定的实际遗物标题。另取的历史 LocString 与标题和展示用 raw `TextKey` 运算各自独立。不能靠原始 key 同名合并。 |
| `ThatWontSaveToChoiceHistory` | 3。Round Tea Party `06003632@0028` 的第一次 Pick Fight 仍记录，第二步 Continue Fight 虽真正结算伤害、奖励和完成页，显式不追加历史。Architect `060036bc@00ac` 的对白继续和 `060036bd@001e` 的完成都不写。末行文本键是 `PROCEED`，其原生 `isProceed=false`，必须保留真正胜利回调，然后由历史标志过滤。 |
| `ThatHasDynamicTitle` | 3 个固定调用源。Ranwid 的 Potion 与 Relic `0600360e@0090,@0176`，Future of Potions 的每选项循环源 `060036cf@010b`。同页多个实际药水行共享固定 key，选中行自己的 `Rarity` 文本可不同。这三处设 `ShouldSaveVariablesToHistory=true`。两种正常构造和唯一 Mock 复制构造都默认 true，固定原版没有设为 false 的调用，故这三处不构成其他标题停止保存变量的条件。 |

默认 `HistoryName` 与按钮 `Title` 是同一个 LocString。GUI `NEventOptionButton._Ready` 在 `06008409@001c,@0037` 把实际活动事件的全部 DynamicVars 加到 Description 和 Title，之后才格式化。Ranwid 的 Potion、Relic 具体名称由活动事件的 StringVar 提供，普通 Gold 标题也读取本次活动事件的 Gold。Future 每个实际 Title 已经绑定不同的本地化药水稀有度，Description 的预测牌型不是历史标题的一部分。Doll Room 的覆盖标题不能当按钮 Title 强行补参数。唯一 copy 调用是 MockEventModel；它拷贝 Title、HistoryName 和 IsProceed，但会以字段默认值初始化两个保存开关，超出正常单人生产范围。

历史内存允许普通对象，`LocString.AddObj` 要求非空名称和对象。显示端先加已解析的事件模板变量，再让实际保存字典覆盖，最后才渲染。缺键或错误类型不意味着可读的空文本。存储仅保留可序列化的类型。JSON 的 LocString 只保存表和键，变量转换器接纳 `StringVar`、恰为 `DynamicVar` 的实例、string、decimal、bool。未支持的对象被跳过，派生数值 DynamicVar 由 JSON 专门忽略。包编码可将派生数值变量折为 BaseValue，但按 float 存数值。未知类型标签可在读出时抛错。当前某个标题能正确显示不意味着存档往返保留任意变量。模型侧是实际可见的渲染标题，完整变量词典及未消费的私有条目不属于同一公开事实。

## 古神与普通地图显示

`AncientEventModel.Done` 在 `0600181e@0001` 调用唯一的 `UpdateRunHistory`。运行仍进行时，它按实际生成选项顺序把 `Title` 和 `WasChosen` 写到 `AncientChoices`。`StartPreFinished` 直接设完成页不执行这一步。真实选过的古神礼物可同时有普通同步器的 `EventChoices` 和古神摘要，二者时点也不同。它们不能合并为两条玩家可见的 chosen。

`NMapPoint.OnFocus` 只在可操作、没有画线或旅行、鼠标访问已走过且非当前节点、有本幕历史条目时创建本地玩家 tooltip。方向键导航的普通地图分支跳过历史 hover。运行历史页另由 `NMapPointHistoryEntry.OnFocus` 对所选玩家使用同一 renderer，在局中模型域之外。调试隐藏提示仍可遮蔽整个显示。

- `NMapPointHistoryHoverTip.PopulateActionStats` 使用 **地图格类型** 判定。Ancient 格只从 AncientChoices 取首个已选和按生成顺序的未选项。没有已选时省略这一行，没有未选项时省略其行，仍不回退到 EventChoices。
- 其他格查本格第一个 Event 类型房间的模型。有模型就按 `EventChoices` 列表顺序渲染，再继续 rest-site、HP 等其他类别。显示用每项标题而非 receipt 或原始选项键。无 Event 房间、无保存的选择或缺本地玩家统计时，分别属于无法渲染该类、没有历史项、无法取得该玩家 tooltip。整段无动作时 action 文本只剩空串。地图上的同一选项键可以呈现不同历史或两行相同文本。

## 全部八个 getter 读点

| 原版 IL | 功能 |
| --- | --- |
| `06001458@0097` | 选项刚提交后的唯一正常追加。 |
| `0600819f@012e` | 地图和运行历史复用的非 Ancient tooltip。 |
| `06009207@0006` | JSON 序列化元数据 getter。 |
| `06000b87@00b8`、`06000b87@0228` | 同一包内写两遍列表，接收也两次替换同一属性，没有合并成双份公开记录。 |
| `06000b89@0144` | 匿名化的复制结果携带这一列表。 |
| `06000ce6@0033` | 指标构造从最后一项标题键提取 picked 段。 |
| `06000d4c@0260` | 仅决定是否为有历史项的非 Ancient 事件生成上传指标。 |

Backing field 的三处直接访问是该属性 getter、setter 和默认空列表初始化。运行历史渲染、保存和上传不把逐事件选择反传到战斗或房间生成。Ancient 独立的选项摘要、房间效果、任务卡牌、物品授予、角色资源和原生终局均由自己的写入来源判断。

## CLI 与存取边界

旧 CLI 用直接 `option.Chosen` 提交普通按钮，按该实现产生的空或部分 `actions` 无法证明事件选择为空。可保留已观察的牌组变化和其他独立房间事实，普通事件历史须按未验证处理。补写时保留原生开始回调 → 记入该次选择 → 后继完成顺序，并区分 Proceed、原版主动省略、活动地图格无条目和已载入旧局。原版 GUI 对 Ancient 和普通的互斥可避免新写入后重复。不会通过重算合法选项、重播回调或读取未选择标题补历史。

本轮生产与 schema 由其他切片验证。静态核对表不认证每种 locale、历史状态往返、可能的异常旧存档、已挂起父任务、历史共存顺序，或普通与紧凑查询发布。空快照字段、确知无选择和已注册却缺写的 legacy 数据仍需在 model-facing 冷读中区分。

## 复算

用原版 SHA-256 `9cb4f1ad8c9f284aa8fec3122ffd6d780bbf543d875c817abdd12ff63fbf12b4` 和 MVID `57785517-0b16-42b9-8b36-bad6fb28384b`。以下在仓库根运行，`$original_dll` 指原版 DLL，`$cecil_dll` 指 Mono.Cecil 0.11.6。脚本枚举固定方法体的完整签名、token、偏移、操作码、目标签名和静态标志，并断言策略和读写分母。

```sh
audit=specs/scene-action-schema-20261117/native-audit/event-options/choice-history
work=$(mktemp -d)
cp "$audit/../EventOptions.csproj" "$work/Trace.csproj"
cp "$audit/trace.csx" "$work/Program.cs"
dotnet build "$work/Trace.csproj" -c Release "-p:CecilDll=$cecil_dll" -o "$work/out"
dotnet "$work/out/Trace.dll" "$original_dll" > "$work/sites.tsv"
diff -u "$audit/sites.tsv" "$work/sites.tsv"
```

用同一程序集的 `NativeIndex.dll <原版DLL> PlayerMapPointHistoryEntry.get_EventChoices EventOption.Chosen EventSynchronizer.SaveEventOptionToHistory` 可独立核对直接调用集合。已读取原版托管源和既有审计数据，未启动游戏或解包。
