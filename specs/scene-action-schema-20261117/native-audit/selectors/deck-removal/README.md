# 永久牌组删除与通用选择

本文中的 `src/schema/` 和 `tests/schema/` 指向历史实现与用例，可从退役前的提交定位。 [历史证据与提交](../../../../../reports/rebuild-evidence.md#node-诊断与历史用例)

固定 Steam build `24724944`，原版程序集 SHA-256 为 `9cb4f1ad8c9f284aa8fec3122ffd6d780bbf543d875c817abdd12ff63fbf12b4`，MVID 为 `57785517-0b16-42b9-8b36-bad6fb28384b`。共 19 个外部调用点，16 个调用 `FromDeckForRemoval`，3 个直接调用 `FromDeckGeneric`。原版 `FromDeckForRemoval` 在 `@003e` 转给 `FromDeckGeneric`，这是后者第四个调用点。逐点表保留完整位置、原生参数、候选处理与后继。`closure` 表示原版的选择与结算有源码依据，桥接边界单列。 [逐项来源](sites.tsv) · [原版调用点](../members.tsv)

## 实际选项和取消

删除入口取永久牌组中 `IsRemovable` 的实际实例，再叠加调用者的过滤。Eternal 牌不入域。诅咒全部排在其他牌前，组内保持原牌组顺序。通用入口仅采用其实际收到的过滤与排序。三个外部通用调用都没有指定排序，所以保持牌组次序。原屏将候选交给 `NCardGrid.SetCards(..., Ascending)`，该分支保留传入次序。同名牌实例各自可点，最终提交序列由玩家控制。

`FromDeckGeneric` 对已死亡玩家或零候选直接返回空。对定数请求 `k`，不要求手动时，`1≤n≤k` 会直接返回全部候选。其他情形检查全局 Selector、本地 LocalSelector 或打开 `NDeckCardSelectScreen`。本组同时可选择的最多数来自各处 prefs，最大的实际固定请求为 Pael’s Tooth 的五张。普通网格加选到 `MaxSelect` 时打开实际原牌预览，点确认才返回选中的实例。预览 Back 清空临时选中并回原网格。只有 `Cancelable=true` 才能在网格点 Close 并返回空。此组的确认最少数始终为正，空返回来自 Close 或强制短路。固定人数的普通网格不会把预览 Back 当作结算。

- **Cook** 由 Glory 的 Tanx 所赠 Meat Cleaver 为持有者生成，启用需至少两张可移除牌。恰好两张仍需玩家确认。Close 返回 false，恢复原休息点，既不删牌或增加最大生命，也不记一次成功的休息点选择。确认后逐张删除，再加 5 最大生命。同步器记录成功，并按原有休息点 Hook 消耗本选择或结束剩余选项。
- **商店删除** 经过 `NMerchantCardRemoval/<OnTryPurchase>d__17::MoveNext@001f` 传默认 `cancelable=true`。Lord’s Parasol 的推进连锁在 `<PurchaseEverything>d__3::MoveNext@08ba` 以 `ignoreCost=true,cancelable=false` 进入同一个叶子，因而有候选时必选一张，确认不扣正额金币。正常商店先付当前原价，再删除该牌，累计使用次数并走购买成功；空或 Close 返回 false，不收费也不耗货。普通商店在有货、足金但无可移除牌这一输入上，原控件会响应点击，命令立即返回空并留在同一商店，桥接把它从可提交域中移除。该差异已静态确认，未观察到可影响后继的状态变化。
- **奖励删除** 由 `ForbiddenGrimoirePower.AfterCombatEnd@001b` 创建实际 `CardRemovalReward`，另一个构造点是反序列化。它通过 `CardRemovalReward/<OnSelect>d__16::MoveNext@0064` 等待同一类手动单选。Close 或空返回 false，奖励仍留在列表，确认删牌才消耗该奖励。同步器也有多人转发，表中使用已证的本地奖励入口。
- **正常事件或遗物** 的其他删除入口不可 Close。原版空返回仍继续外层协程。Wellspring 的 Bathe 通过 `AddGuilty` 添加基础一张 Guilty，Field 的 Resist 尝试加 Normality，Luminous Choir 尝试加 Spore Mind，Preserved Fog 尝试加 Folly。Zen Weaver 是先删牌再付对应费用。Precarious Shears 是先删牌再受基础 16 点 Unpowered 伤害，可能直接败北。纯删除或确定转化会继续各自的完成路径。Amalgamator 无条件建立该项已公开的 Ultimate Strike 或 Ultimate Defend，入组仍走原生 Hook。
- **三个直接通用调用** 都是单选。Wood Carvings 的 Bird 或 Torus 选可变形的 Basic，随后用 `TransformTo<Peck>` 或 `TransformTo<ToricToughness>` 结算。初始按钮已经提供对应结果的提示，选择器只预览原牌。Dolly’s Mirror 只排除 Quest，Eternal 普通牌仍可选。它克隆实际所选实例并尝试入组，原牌保留。无候选时照常结束各自的事件或已取得的遗物。 [幕与选项目录](../../run-generation/members.tsv) · [古神与查阅窗口](../../potion-windows.md)

## 哪些提交顺序有后果

11 个删除调用点能进入手动多选，其中 Zen Weaver 只在两张的 Arachnid Acupuncture 分支需要排序语义。原生 `NDeckCardSelectScreen` 的 `HashSet<CardModel>` 在 Preview 和最终确认按其枚举顺序使用或返回所选。固定 CoreLib 在新鲜集合内按插入次序枚举，因此无中间删选的点击可以构造任一合法排列。删选后复用空槽，证据只覆盖实际枚举顺序。 [同版 HashSet 的原生证明](../README.md)

十个多选调用把序列直接交给批量或逐张 `CardPileCmd.RemoveFromDeck`。原生按实际输入逐项写入 `CardsRemoved`，等待 `BeforeCardRemoved` 并移出永久牌组。唯一的具体 Hook 覆盖是 Spoils Map，按当前地图标记和实际牌实例处理，不能代替删除本身。地图旧格 hover 会按同一次序列出删除后的牌名。以 Cook 选普通 Strike 和 Defend 为例，交换确认顺序会交换可查历史的两行。Amalgamator 的两张即使是同一类 Basic，也可能有一张曾 Smith，原生 `CardModel.Title` 会在历史中保留升级后缀。完全相同的牌面未必产生可区分的历史，但不能据此省略其他实例的选择顺序。 [原版 Hook 登记](../../rule-ledger/activation/overrides.tsv)

Pael’s Tooth 在序列化并删除之前，按 `Id.Entry` 以 `StringComparer.Ordinal` 稳定排序。因此不同 ID 的相对提交次序可交换。同 ID 的实际实例仍以提交顺序破同值。例子是第一幕 Wood Carvings 的 Snake 给一张普通 Strike 附 Slither，同时保留另一张无附魔的相同 Strike。其后的 Pael 至少有六张同时可移除、可升级的候选时，可以用同一五张交换两张 Strike 的点击次序。两份存入遗物的实际序列中，两个同 ID 槽保存不同的附魔状态。以后存活时，`AfterCombatEnd` 使用玩家 Rewards RNG 在该列表定一个索引，抽中相应槽会返还不同的真实牌。这项差异不依赖同名牌的删除历史或遗物库存标题能否显示附魔。另八个外部单选调用点在提交顺序上可交换，自然自动返回也不开放顺序动作。

## 桥接实现与验证

`FromDeckForRemoval` 和它转发的 `FromDeckGeneric` 都保留挂起网格的多选顺序。Cook 从父休息点提交两张牌时也按给定索引执行；有独立操作窗口时，玩家可以打开网格逐次决策。两条路径都保留诅咒优先的展示次序、接受正反提交并拒绝重复实例。商店删除和三个直接 Generic 调用仍为单选。 [A 选择上下文](../../../../../vendor/sts2-cli/src/Sts2Headless/AutoSpireCompatibility.cs) · [A 父页参数](../../../../../vendor/sts2-cli/src/Sts2Headless/AutoSpireDeckArguments.cs) · B 路由（`src/schema/cli-actions.mjs`）

实际 Pael’s Tooth 请求在满足五张有序玩家选择时发布 `definition_ordinal_v1`。桥接按公开牌定义约束模型的提交前缀，只保留跨定义的一个代表次序。同定义的不同实例仍接受两种相对次序。早期缺标记的帧沿用原有合法域。已有定向原生执行用真实 Tooth 选项与六张候选，确认附魔 Bash 在普通 Bash 之前时，稳定排序后遗物也按该相对顺序存储。观察与动作检查还覆盖两条同定义次序及旧帧。两种实例顺序在后续奖励 RNG 中分别返还哪张牌，仍以固定 DLL 的调用链为证据。 [原生 Tooth 检查](../../../../../vendor/sts2-cli/tests/Operations.Checks/NativePaelsToothOrderChecks.cs) · 合法前缀（`src/schema/action-codec.mjs`） · 桥接与实帧检查（`tests/schema/choose-one-actions.mjs`）

Cook 的定向原生夹具涵盖父页复合提交和原生挂起网格。两路对同一组牌分别以 `2,0` 与 `0,2` 提交，后续地图历史各自保留实际删除顺序。打开网格后的取消、重复索引拒绝、实际生命变化与从归档冷读的顺序也有对照。已有 `deck_argument_remove` 夹具覆盖普通商店单选候选与结算。删除、变形动画和自然局触发频率未做实况验证。 [原生 Cook 检查](../../../../../vendor/sts2-cli/tests/Operations.Checks/NativeCookRemovalOrderChecks.cs) · [商店父页检查](../../../../../vendor/sts2-cli/tests/Observation.Checks/NativeCombatObservationChecks.cs)

## 商店服务的消耗时点

普通付费删牌与 Lord’s Parasol 入店后触发的免费删牌，都会进入 `MerchantCardRemovalEntry.OnTryPurchase(MerchantInventory,bool,bool)`。固定版状态机在 `DoLocalMerchantCardRemoval` 返回成功后，才通知图形商店把同一货架项设为 `Used`。开选择器、手工取消和空候选返回均未经过该成功点。旧 fork 只在显式 `remove_card` 后补这个通知，导致 Parasol 自动删完一张后还能以 60 金再删一次。在固定原版的无界面路径上，现于原版成功点标记同一服务，购买完成回调能直接看到已用。[原生适配](../../../../../vendor/sts2-cli/src/Sts2Headless/AutoSpireMerchantCardRemoval.cs)

在 `NMerchantCardRemoval.UpdateVisual` 的已用分支，服务仍有已用外观，价格与选牌入口均已隐藏。当前协议在该服务选择行发 `used:true`，停算价格及候选。未用但钱不足时仍显示价格。旧帧单有 `enabled:false` 无法区分两者；从这种原始帧重新投影时，价格为未提供，候选不进入观察或模型引用表。

旧档案还有两处需在模型或训练入口处理。普通商店里已知持有 Lord’s Parasol，却仍有一项可购买、缺少未用证明的删牌服务时，旧动作域无法认证。从该修订起不再提供策略输入，原执行记录仍可诊断。已经归一化的旧禁用服务若含隐藏报价或候选，模型读回会去掉它们，保留其他公开来源引用的牌。这类原始策略输入没有此次修复的行为证明，不能用来认证训练轨迹。原始档案不改写。历史模型入口（`src/schema/cli-history.mjs`） · 正式轨迹资格（`src/schema/cli-live-run.mjs`）

普通和紧凑的真实 CLI 轨迹核实强制选择须提交一张，之后金币不变、药水余货可查、离店可提交、第二次删牌不可提交。最终标准构建还在两间先后进入的商店核实服务各自消费一次，恢复查看剩余药水的证据来自同一库存的实际已用状态。执行中或无成功删牌证明的 Parasol 货架仍可能被遮挡。历史用例用 `AUTOSPIRE_PARASOL_SHOP_FIXTURES` 从 `.local/bridge-20261118/native-observation/parasol-shop` 读回修复前反例、旧禁用帧与当前回执。[原生测试](../../../../../vendor/sts2-cli/tests/Operations.Checks/NativeShopCardRemovalChecks.cs) · 会话与档案复验（`tests/schema/parasol-shop.mjs`）

## 复算

`node recompute.mjs` 双向校对 16+3 个外部完整 MoveNext 偏移与 prefs，并核对内部转发恰一处。用固定 DLL 独立枚举上述方法的 IL 操作数也得到同一分母。对 `PlayerMapPointHistoryEntry.get_CardsRemoved` 的原版元数据查询匹配写入的 `CardPileCmd/<RemoveFromDeck>d__1::MoveNext` 和实际读取的 `NMapPointHistoryHoverTip.PopulateRewardAndSkippedEntries`。 [原版索引工具](../../model-index/NativeIndex.csproj)
