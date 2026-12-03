# 永久牌组的变形选择

本文中的 `src/schema/` 和 `tests/schema/` 指向历史实现与用例，可从退役前的提交定位。 [历史证据与提交](../../../../../reports/rebuild-evidence.md#node-诊断与历史用例)

固定 Steam build `24724944` 原版程序集 SHA-256 为 `9cb4f1ad8c9f284aa8fec3122ffd6d780bbf543d875c817abdd12ff63fbf12b4`，MVID 为 `57785517-0b16-42b9-8b36-bad6fb28384b`。本表涵盖 `CardSelectCmd.FromDeckForTransformation` 的九个直接调用点，六个来自房间事件，三个来自领到古神遗物。九处都可由常规本地单人局进入。`closure` 指原版的输入、选择和结算已从来源解释。`bridge_boundary` 另列桥接能表达到哪里。 [逐项来源与后继](sites.tsv) · [原版成员索引](../members.tsv)

## 原生候选与确认

`FromDeckForTransformation` 在实际时点按永久牌组顺序取 `Type != Quest && IsTransformable` 的实际实例。牌组内带 Eternal 的牌因 `IsTransformable=false` 被排除。牌组中同型号的不同实例独立入域。零候选直接返回空。无手动标记且候选数不超过最小人数时，原生短路按牌组次序返回全部候选。其余才检查全局 Selector，再走本地玩家的 LocalSelector 或真实界面选择和同步。因而固定请求两张或三张时，较小的可用牌组也不会凭空多出一次策略提交。

八个固定人数调用都有 `RequireManualConfirmation=false`、`Cancelable=false`，对实际打开的网格仍须确认。点到上限进入 `NTransformPreview`，其中 Confirm 才由 `CompleteSelection` 返回选中集合。非空预览按 Back 会撤掉预览、清空所选并回到同一张网格。整页 Close 受 `Cancelable` 控制，这九处都禁用。网格可以切换查看升级牌面，切换不提交选择。

Claws 是唯一可挑可不挑的手动变形。候选非空时，`Min=0, Max=6, RequireManualConfirmation=true, Cancelable=false`。点够六张自动打开预览，较少时可以点网格 Confirm 看当前组合。零张时该按钮也启用，预览没有牌行，预览 Confirm 按原生流程返回空集合，`CardCmd.Transform` 对空批次无操作。先已取得 Claws 的遗物与进度继续保留。若反而对空预览按 Back，固定版 `CancelSelection` 会对空集合调用 `Last()`。该异常路径不应当作可退出或可撤销取得遗物的动作。无候选则早在 `FromDeckForTransformation` 返回空，不会打开空网格。

## 预览、随机流与真正替换

- 八个调用未传自定义委托。真实网格的后续预览给选中的原牌构造 `CardTransformation(original)`，其 `Replacement` 为空。`NTransformPreview` 从 `CardFactory.GetDefaultTransformationOptions` 取得当时可见轮播的定义，用 `Rng.Chaotic` 洗牌并依次换脸。普通牌按自身池，Event、Ancient、Token 等用 Colorless 池，原版再检查解锁、玩家约束、允许稀有度和原牌 ID。轮播顺序和随机确认为两次不同操作。选牌命令交还原牌实例，后续结算调用者才用指定 RNG 抽实物。当前轮播脸无法预报下一张真正结果。
- Claws 唯一显式传 `CreateMaulFromOriginal(c, forPreview:true)`。预览直接显示该选中实例对应的 Maul，没有随机轮播。它只建立脱离牌组的可变牌，视原牌升级情况升级，在兼容时克隆原附魔与层数。确认后按同一原生规则重新建立有所有者的正式 Maul，再交给批量 `CardCmd.Transform`。尽管调用传入 `Owner.PlayerRng.Transformations`，`GetReplacement` 对明确提供的 replacement 直接返回，因此这一层不抽随机替换。结算仍会走真正的入牌组 Hook，预览对象或确定身份不能替代结算证据。
- `CardCmd.TransformToRandom` 把一个 `CardTransformation` 装入单例批次调用 `Transform`。选择器返回顺序因此决定固定多选调用逐牌取用事件随机流或 `RunState.Rng.Niche` 的顺序，个别单卡批内排序不改变这个事实。对真正多卡同批的 Claws，变形命令先按输入顺序记录当时的索引，再逐张移除原牌。处理完才按牌堆类型和这些已经偏移的索引排序。新牌应用入牌组 Hook 后追加，当前地图历史记录真正的原牌和最终牌。原生地图旧格 hover 逐项读 `CardsTransformed` 并渲染双方标题，保留实际历史顺序。 [直接变形与 VFX](../../card-previews/direct/README.md#变形的不同显示边界)

## 九条来源与后继

- Overgrowth 的 **Aroma of Chaos / Let Go** 请求一张。有选择才变形，之后总是进入 Let Go 完成页。
- Underdocks 的 **Endless Conveyor / Jelly Liver** 先由 `RollDish` 选中当前菜。事件初始要求每个玩家至少 120 金币，后续每次拿菜按本次费用判断是否可点，标准费用为 40。只有实际 Jelly Liver 的选项才进该选择器。点菜先付金币，再有牌才变，之后继续用事件 RNG 摇下一道菜，发布本次文本、下一道菜选项或离开。空候选不退金币，也不跳过重新出菜。下一道菜同吃掉后才发生的 RNG 调用相关。
- Overgrowth 的 **Morphic Grove / Group** 入场检查每人至少有 100 金币、至少两张 `IsTransformable`。入口计数未单独排除 Quest，而选择命令会排除。点 Group 先将当时全部金币按 Stolen 扣除，再固定请求两张，逐张走事件 RNG 随机变形。少选的自动分支和空候选仍完成 Group 页。
- 共享房间事件 **Symbiote / Kill With Fire** 在首幕后可出现。与旁边 Approach 的附魔可行性分开判断。固定 `CardsVar(1)`，有牌走一次事件 RNG 变形，两条分支都完成本选项。
- Glory 的 **Trial / Nondescript Innocent** 只能从 Accept 的 `Rng.NextInt(3)==2` 分支到达，Accept 既可在初始页点也可在 Reject 后点。该项先尝试把实际 Doubt 放入永久牌组，再对当时牌组固定请求两张，逐张用同一事件 RNG 变形。Doubt 若实际入组且满足过滤条件，就是当次候选。自动空选仍保留先前的诅咒处理并完成 Nondescript 结果页。
- Overgrowth 的 **Whispering Hollow / Hug** 入场要求每人至少 44 金币，但 Hug 不是另一选项的付金币买药。选一张并先用事件 RNG 变形，再按 `HpLoss` 施加基础 9 点、不可阻挡且不受力量修饰的伤害。空候选仍经过伤害，可能结束该局。正常继续时完成 Hug 页。
- 后续幕 **Darv / Astrolabe** 从实际 `ValidRelicSet` 选项到达。古神选项在 `RelicCmd.Obtain` 中先发遗物并等待 `AfterObtained`。Astrolabe 固定请求三张。每张用该局 `Rng.Niche` 单独抽替换、升级替换并等待单卡变形，之后继续 Darv 的 Done。空候选照常结束已领遗物。
- Glory **Tanx / Claws** 从随机三项实际选项之一到达。确认牌组中的 0–6 张后，所有正式 Maul 在一次变形批次处理，随后完成 Tanx 原选项。取消子预览不会退回领取前。
- 首幕 **Neow / New Leaf** 是无修改器普通选项中的正面礼物之一。若负面礼物已经是 Leafy Poultice，该正面选项会从池中剔除。New Leaf 固定请求一张，用 `Rng.Niche` 和默认 HorizontalLayout 变形，随后返回 Neow 的 Done。泛型 `RelicOption<T>` 在固定版未向下传递调用中的自定义 Done 键，这条使用 `NEOW.pages.DONE.description`。空候选仍保留已取的遗物。 [事件与古神生成索引](../../run-generation/members.tsv)

## 四条多选改变游戏结果或历史

Trial 和 Morphic Grove 各自有至少三张合格牌、Astrolabe 有至少四张合格牌时，会出现实际多选。Claws 的可见网格可挑任意合法子集。原生 `NDeckTransformSelectScreen` 随点击通过 `HashSet<CardModel>.Add/Remove` 更新集合，预览和最终 Confirm 都按该集合枚举。固定版 CoreLib 在空集合开始且没有中间删选时按插入顺序枚举，可用合法点击产生任一有序子集。删选后能复用空槽，所以证明使用可构造的确认顺序，不把 UI 当作每张最后点击的日志。 [固定 CoreLib 的枚举证据](../README.md)

Trial 和 Morphic Grove 对两个不同的原牌分别按 A、B 与 B、A 确认，能够改变同一事件随机流的抽取归属，且两个不同名字的原牌在可查地图历史中写入次序相反。Astrolabe 以同一组合交换前两张也有同样的长期区别，随机流改为 `Niche`。这些结论不依赖 VFX 是否全部来得及显示。

Claws 的排序也不能合并同集提交。设正常永久牌组任意连续三张为 `[X,A+,B]`，三张都可变形，A+ 与 B 选不同名字，正常锻造即可形成 A+。提交 `[A+,X,B]` 时，取索引过程中 A+ 的位置比 B 大。改为 `[B,X,A+]` 时，B 的位置比 A+ 大。即使 X 与其中一张排序键相等，A+ 和 B 两者的次序也一定反过来。地图历史能看到相反的原牌顺序，升级继承的 Maul 与普通 Maul 在变形追加段的相对顺序也随之改变。在固定替换下仍有可区分的结果。

修复前 A 将变形网格归为无序，B 拒绝保留候选索引非升序的同集提交。当前源码已将 `FromDeckForTransformation` 纳入 `SupportsOrderedSubmission`。超过一张可提交时，A 标记为有序并将索引按提交顺序交回，B 按有效基数、唯一引用和有序规则绑定。Claws 的零张使用合法 `select_cards`，整页取消依据仍为 false。自动少牌与固定单选遵守原生基数。 [A 选择器](../../../../../vendor/sts2-cli/src/Sts2Headless/Simulation/RunSimulator.CardSelector.cs) · B 提交路由（`src/schema/cli-actions.mjs`）

## 复算与演示范围

带英文本地化资源的 Release `95b29227…` 同样通过 Morphic Grove 的顺序、RNG、最终牌组与 schema 读回检查。完整本机帧为 `.local/bridge-20261118/native-observation/morphic-transform-en.json`。使用同一原版游戏与同一测试程序集换回旧 CLI `80f56c9c…`，其二选变形发布 `unordered`，原生顺序检查在该字段失败。Claws 在普通和紧凑模式下均以四个候选发布 `ordered`，确定性预览在选择前即可读取。[Claws 预览与顺序回归](../../../../../vendor/sts2-cli/tests/Operations.Checks/NativeTransformPreviewChecks.cs)

`node recompute.mjs` 双向核对 `selectors/members.tsv` 的九个 MoveNext 完整位置、签名、prefs 和唯一 Claws 预览委托。`NativeIndex.dll <原版 DLL> PlayerMapPointHistoryEntry.get_CardsTransformed` 可复算历史生产及界面消费，明确匹配 `CardCmd/<Transform>d__13::MoveNext` 与 `NMapPointHistoryHoverTip.PopulateRewardAndSkippedEntries`。 [原版查询工具](../../model-index/NativeIndex.csproj)

针对 Morphic Grove 的原生检查以 100 金币和四张候选打开 Group，扣金后发布 4 选 2 有序网格，此时事件 RNG 和变形历史尚未变化。首次定向进房提交 `[3,0]`，得到 `FINESSE → THE_BOMB`、`BASH → FIGHT_ME`。补查时先正常完成 Neow，再从可达坐标进入带有 Morphic Grove 身份的地图历史项；这一种子得到 `FINESSE → MIND_BLAST`、`BASH → STOMP`。两次原生 RNG 都与独立克隆一致并前进两次，原生历史按顺序追加两组，未选的 Defend、Strike 留在牌组，两张结果按同一次序追加。后继均为 `map_select`。默认配置下，schema 从实帧还原所选动作和公开牌组，原生配对单独用于核对。两份实帧保存在本机 `.local/bridge-20261118/native-observation/` 下的 `morphic-transform-order.json` 和 `morphic-transform-history.json`。Overgrowth 的自然生成入口由原版来源表独立核对。[Morphic Grove 原生检查](../../../../../vendor/sts2-cli/tests/Operations.Checks/NativeMorphicGroveTransformChecks.cs) · 动作读回（`tests/schema/choose-one-actions.mjs`）

已有 `Operations.Checks <fork> transform_preview` 的诊断入口用实际 Claws 领取方法验证普通、紧凑读取的 Maul 预览、升级与附魔，且读取不改 RNG、牌组和卡牌登记。该诊断不证明每个自然 Tanx 组合的动画。已有 `transform_astrolabe`、`transform_astrolabe_automatic` 及确实在 Darv 触发的普通／紧凑 CLI 记录，覆盖手选三张、自动一至三张和零张无披露。Astrolabe 的当步结果回执还有自己的本地所有者、Darv 选项、真实结算和展示条件。五个一般单选与 Trial 的逐牌多选按原版静态证据核实。普通轮播和其余动画的可见时点各自保留证据边界。 [Claws 检查](../../../../../vendor/sts2-cli/tests/Operations.Checks/NativeTransformPreviewChecks.cs) · [Astrolabe 检查](../../../../../vendor/sts2-cli/tests/Operations.Checks/NativeAstrolabeDisclosureChecks.cs) · [Astrolabe 限定发布](../../../../../vendor/sts2-cli/src/Sts2Headless/AutoSpireAstrolabeDisclosure.cs)
