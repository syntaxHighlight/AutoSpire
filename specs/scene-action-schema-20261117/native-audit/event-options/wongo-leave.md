# Wongo 的离场降级预览

本文中的 `src/schema/` 和 `tests/schema/` 指向历史实现与用例，可从退役前的提交定位。 [历史证据与提交](../../../../reports/rebuild-evidence.md#node-诊断与历史用例)

固定 Steam build `24724944` 的 Normal 或 Fast 普通单人局中，从已稳定展示的 Wongo 事件页选择 Leave，如果原版在无遮挡、有容量的 Run 预览容器中建立牌节点，玩家可在完成正文出现前看见这张降级后的牌。当前 CLI 在确认原生展示条件时，将降级后的牌面与完成正文放入同一份动作回执。没有已升级牌、遮蔽或容器容量未知、Instant 和异常后继分别处理。原先的父页样本用于验证按钮。后续原生专项在一次受控的第二幕事件链上验证实际提交、原版随机数消耗、降为 0 的真实牌、图鉴发现和两种协议的冷读。[已有页面证据](README.md) · [通用预览入口](../card-previews/direct/README.md)

## 提交后的原生顺序

事件仅在第二幕、当前玩家至少有 100 金时进入正常候选。它使用 `EventLayoutType.Default`，属于有四个事件选项的页面。Featured Item 是另一个预抽候选，买卖与账户 Wongo 积分不进入 Leave 的分支。Leave 按钮始终单独构造，键为 `WELCOME_TO_WONGOS.pages.INITIAL.options.LEAVE`，玩家只提前知道行动会随机降级一张牌。GUI 的 `NEventRoom.OptionButtonClicked` 清除非共享事件的按钮，再经 `EventSynchronizer.ChooseLocalOption` 进入同一 `EventOption.Chosen`。`BeforeChosen` 禁用选项，没有启动房间淡出或商店结算窗。CLI 直接等待它已验证的 `option.Chosen()`。[事件抽取门](../run-generation/event-gates.tsv)

| 原版方法 `WelcomeToWongos/<Leave>d__22::MoveNext` 的位置 | 实际动作 |
| --- | --- |
| `0600a73b@0050` | 以本事件的 `Rng.NextItem` 从当时实际永久牌组的 `IsUpgraded` 实例中选一个。重复卡可分别参与抽取，空候选直接进入完成。 |
| `0600a73b@005d` | 对这一个实例执行 `CardCmd.Downgrade`。该命令把实际 Deck 牌的 ID 写入本格 `DowngradedCards`。内部重置升级级别到 0，并重建动态变量、费用和词条及重施当前效果。多级升级牌同样归零。 |
| `0600a73b@0069` | 调用 `CardCmd.Preview(CardModel, Single, CardPreviewStyle)` 单实例重载，参数为 1.2 秒、Horizontal，返回值丢弃。这个调用收到降级后的真实实例。 |
| `0600a73b@0084` | `Cmd.CustomScaledWait(0.5f, 1.2f)` 在实际互动 Normal 延迟 1.2 秒、Fast 延迟 0.5 秒，Instant 和非交互直接通过。 |
| `0600a73b@00ea` | `SetEventFinished` 清选择，发布 `WELCOME_TO_WONGOS.pages.LEAVE.description`。`NEventRoom.RefreshEventState` 重绘正文并合成 Proceed。玩家另一次点击才由 `NEventRoom.Proceed` 启用且打开地图，然后另选路径。CLI 将这一完成页归入同次收据后自动归一到 `map_select`。 |

没有升级牌仍会产生完成正文，且不会创建预览。普通档案不需要 Wongo 积分、特定角色或升级历史记录。升级来源可以是当前局已升级的真实奖励牌。原生 Molten Egg 在奖励与商店造牌中能生成升级攻击牌，入组规则还可用 `CardPreviewStyle.None` 升级添加物。因此具备升级牌并不要求此前运行过会令预览占用未知的手动锻造。既有在 `enter_room` 捕获的 Wongo 英文、中文样本都只保存了初始页，不能替代这条正常到达及动作后的实测。

## 显示窗口和保守条件

- `PreviewInternal` 验证牌堆、本地持有、正常交互路径和非战斗结束。Deck 走 `NRun.GlobalUi.CardPreviewContainer`，`NCard.Create` 的默认可见度是 Visible，绘制使用 `PileType.Deck`、`CardPreviewMode.Normal`。这不是卡奖页、战斗牌堆预览，也没有相对应的鼠标牌选择。使用同一实例还会走原版 NCard 的本地已见登记，不能由当前牌在牌组里得知档案一定已见。
- 固定 `run.tscn` 把全视区 Horizontal 容器放在 RoomContainer、MapScreen、CapstoneBackstop 和 TopBar 之上。单张在中心向下 50 的位置，入场缩放 0.25 秒，之后还等待请求的 1.2 秒才转入飞牌。完成正文和 Proceed 安装在原事件 RoomContainer 内，不遮住这个 GlobalUi 层。先前旅行的淡入与 Game 节点上的全屏过渡、调试遮罩或全局模态独立。证明使用已稳定、可操作的事件页，不能推广到进入事件过程中提前触发、屏幕恢复或另有模态遮罩。
- 六个预览容器合计超过 50 则原版跳过。Horizontal 的目标已有超过五个节点会转到 Messy，其他布局还可能重叠。窄实现可先要求现有同局占用跟踪器在本次进入之前给出零上界，排除跨容器和未知写入，不把经过的时长当作清空。使用已有公共前缀的占用增量，避免重复计数。若已非零或未知，本次只保留完成正文及牌组事实，牌面披露还是未知。
- Normal/Fast 的等待均长于该节点放大时间，完成页由等待之后的独立设置产生。Instant 确实仍会请求同一牌节点，但可能在绘制前就同步换页，玩家还可继续操作。缺少单独画面或时序证据时，不能把 Instant 判作未展示或发布有序预览。CLI 的 `InitPrefsDataForTest` 在固定版本新建默认 Normal 的 `PrefsSave`，它与宿主图形设置的来源不同。

## 最小实现边界

仅在已发布的普通单人 Wongo 初始 LEAVE 提交中，为固定 `MoveNext@0069` 调用读取该真实卡一次，继续呼叫相同原生 Preview。可沿已有 action scope 和公共占用跟踪固定容量，格式化 Deck 的正常降级面，不重抽 RNG，也不从升级级别的前后差分猜卡。绑定当前 run、EventRoom、玩家、选项与版本，先拿到实际设置的完成页，再核原生操作成功且同坐标归一为地图。没有预览、恢复、超时、终局、失败和重复观察均不生成可重复消费的牌面。组合收据按 Normal/Fast 原版顺序保留本次牌面与已有完成页，不以新值覆盖现有 `disclosures`。牌面只表示当时显示的内容，不必发布被抽牌的旧级别、随机序号或牌组引用。

原生专项已覆盖有候选、无候选、预览已有占用和容量不明四种情形。同一定向执行各输出普通与紧凑帧。展示得到证实时，回执先保存降级后的 Headbutt 9 点伤害牌面，再保存完成正文；占用或附着状态未能证明牌面时，仅保留完成正文。图鉴发现沿原版实际创建牌节点的门槛单独处理。`get_state` 读取同一修订不重发披露。[原生专项](../../../../vendor/sts2-cli/tests/Operations.Checks/NativeEventChecks.cs) · 模型历史冷读（`tests/schema/event-completions.mjs`） 当前 CLI 的事件按钮路径调用 `option.Chosen`，跳过 GUI `EventSynchronizer` 自己的选项历史记录；原生降级历史写入由 `CardCmd` 发出，仍是独立证据。两者都不足以回放预览中所见的完整瞬时牌面。

复核可用固定原版 SHA-256 `9cb4f1ad8c9f284aa8fec3122ffd6d780bbf543d875c817abdd12ff63fbf12b4`，以 ILSpy `-il -t MegaCrit.Sts2.Core.Models.Events.WelcomeToWongos` 核对上表，配合 `Cmd`、`CardCmd`、`NCardPreviewContainer`、`NEventRoom` 与既有提取的 `run.tscn` 核实布局。当前调查未启动游戏，也未提取资源。[完整现有 Preview 调用集](../card-previews/direct/native-callers.tsv) · [预览容量和动画来源](../card-previews/pile/README.md)
