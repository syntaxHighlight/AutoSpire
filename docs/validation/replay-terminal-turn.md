# 胜利前缺失结束回合输入：2026-10-15

原批次 `full-2026-10-15-executed` 中，71 条金币奖励绑定失败有 42 条发布前缀仍在战斗输入阶段。隔离复播后单独执行一次结束回合，39 条进入带金币的奖励界面；另三条不成立。这一实验用于分类，未作为生产触发规则。

## 实现边界

来源 `combat_end.result=victory`，原生仍是 `combat_play`，且没有未完成父操作时，检查当前来源回合最后一个显式输入之后的效果。存在来源玩家回合记录时，必须与原生回合一致。显式玩家 `end_turn`、房间、恢复、日志缺口等边界阻断推断。

支持具名的 The Bomb、Hailstorm、Stone Calendar、Screaming Flagon 致死；球的被动致死；Plating 供给格挡后的 Juggernaut；虚无消耗后的 Charon's Ashes；已消耗 Howl from Beyond 对应的自动出牌。均要求原生持有相应能力、遗物或卡牌，同时来源有死亡证据；单独的胜利、自动出牌或金币不存在均不充分。防止死亡的记录不算死亡证据。Stampede 的通用自动出牌记录不能区分 Havoc 等其他触发源，审查后已删除该推断分支。

构建阶段最多补一个普通 `end_turn`，`metadata.inference` 记录理由。没有奖励探测循环、没有搜索预算增加、没有原生状态补丁。IR 执行器和格式不变。

## 定向回归

来源集合：`.local/diagnostics/gold-rewards/39-manifest.json`。
产物：`.local/data/replay/gold-terminal-turn-39`。所有原始诊断与大体积产物留在忽略目录。

| 指标 | 原批次同 39 条 | 本次 |
| --- | ---: | ---: |
| 完整胜利 | 0 | 20 |
| 可执行前缀 | 39 | 19 |
| 已完成战斗 | 472 | 805 |
| 越过原停止点 | — | 39 |
| 独立隔离复播通过 | — | 39/39 |

构建 108.07 秒，独立 audit 82.91 秒，均最多 4 workers，`DOTNET_PROCESSOR_COUNT=1`。初始化使用默认 auto 历史，各来源排名快照固化于批次；不是固定旧候选排序的性能对照。

非集成契约测试 289 项通过（34 项集成测试未在该命令运行）；mypy 26 个源文件、改动范围 Ruff 和 diff whitespace 检查通过。原生验证为上面的 39 条构建及独立 audit。

19 条后续停止：出牌对象 5、金币奖励 4、遗物奖励 4、药水奖励 1、来源恢复 3、药水移除与父操作冲突 1、未支持选择提示 1。四条新的金币停止位于更后面，不等于本次 39 个旧停止点未解决。

```sh
DOTNET_PROCESSOR_COUNT=1 .venv/bin/python scripts/replay.py run \
  --manifest .local/diagnostics/gold-rewards/39-manifest.json \
  --initialization infer --workers 4 \
  --output .local/data/replay/gold-terminal-turn-39 --no-progress
DOTNET_PROCESSOR_COUNT=1 .venv/bin/python scripts/replay.py audit \
  --output .local/data/replay/gold-terminal-turn-39 --workers 4 --no-progress
```

## 另外三条的定位

### 1132b4d6997121f5：开局派生遗物不同

来源 Large Capsule 获得 BRONZE_SCALES、TOXIC_EGG，原生获得 LANTERN、TUNGSTEN_ROD。首战同为 55 HP 的 Fuzzy Wurm Crawler；来源攻击共 51 点，另有两次各 3 点荆棘，原生缺少这 6 点，留下 4 HP。额外结束回合不能解决。

Large Capsule 派生遗物没有经过奖励对象绑定；初始化的 required_reward_relics 只从怪物／精英的 RelicReward resolve 提取，这里的约束为空。已确认的是遗物生成差异及其伤害影响，尚未证明具体哪个解锁组合能消除差异。

### 8088522494b027d7：宝箱选择被原生自动领取绕过

来源索引 455–458 提供宝箱 AKABEKO、选择索引 0、取得 AKABEKO；原生持有 PARRYING_SHIELD。来源索引 495 的首张 Strike 造成 14 点，原生仅 6 点；后续承伤与 Osty 状态进一步分歧，最终两个敌人各剩 5 HP。额外结束回合导致原生死亡。

`RunSimulator.RoomState.cs::TreasureState` 在进入宝箱房时自动选择第一件遗物，`SourceActions.outcome` 直接跳过 treasure/select，因此没有对接来源已领取对象的证据。这里不能直接认定自动选择导致遗物差异；下面的原游戏流程核对进一步排除了本例选错索引。生成差异是否来自解锁状态还需候选实验。

### 5bde7fe91ef8a8e7：群攻绕过目标绑定的遭遇差异

来源第二层首战 BOWLBUGS_WEAK（BOWLBUG_ROCK 46 HP、BOWLBUG_NECTAR 36 HP），原生为 TUNNELER 87 HP。无定向目标的 BANSHEES_CRY 仍能执行，但原生只受到 59 点并剩 28 HP；补回合无效。

当前遭遇域冲突在 `CombatInputs.target_index` 无法匹配开场目标类型时触发。该群攻没有目标输入，所以从未走到这条路径；开局筛选因来源恢复边界只取得前 6 场遭遇，没有约束这一场。后续应考虑在奖励动作实际无法继续时，关联本场已知的来源／原生遭遇证据，由现有调度器执行受限初始化候选尝试，而非恢复逐房间全状态验证。尚未执行候选穷举，不能声称必然可恢复。

## 宝箱自动领取的进一步核对

2026-10-15：按用户要求保留自动领取的必要性，反编译固定版本 `vendor/sts2-cli/lib/sts2.dll` 中 TreasureRoom、TreasureRoomRelicSynchronizer、NTreasureRoom 和 NTreasureRoomRelicCollection，与 headless 适配比较。反编译文件及定向探针留在 `.local/diagnostics/treasure-flow/`，没有修改生产代码。

- `TreasureRoom.EnterInternal` 在进房钩子后调用 `BeginRelicPicking`。后者每个符合条件的玩家生成一件遗物：先使用 TreasureRoomRelics RNG 抽稀有度，再从共享遗物池按顺序取出。当前准入的单人场景通常只有一件，不存在同名候选搜索。
- `PickRelicLocally(0)` 提交原游戏 PickRelicAction；单人独占领取分支不重新抽遗物，也不消耗多人争夺所用 RNG。空列表的 StableShuffle 不消耗 RNG。授予由 UI 的 RelicsAwarded 回调执行；headless 必须补齐这一步。
- 对 8088522494b027d7 的原冻结 IR 执行到来源索引 451，日志明确记录 `Auto-picking treasure relic 0 of 1`。领取前两件遗物 BOUND_PHYLACTERY、SILKEN_TRESS，领取后只新增 PARRYING_SHIELD，无领取异常；来源明确一件 AKABEKO、选择索引 0。两件都是 Uncommon，差异发生在领取前的遗物生成／池内容／队列位置，不是选错索引。具体导致池不同的原因未确诊。
- 原游戏 OpenChest 顺序是 `DoNormalRewards → DoExtraRewardsIfNeeded → 展示并选择遗物 → RelicCmd.Obtain`。headless 当前是 `选择并缓存结果 → DoNormalRewards → RelicCmd.Obtain → DoExtraRewardsIfNeeded`。提前授予会使本箱新遗物参与原本尚未持有时的额外奖励阶段，这是实际语义顺序差异；但不能解释已经生成的本箱遗物身份。两个涉事遗物的覆写是战斗回合钩子，没有发现其领取时重新生成宝箱遗物的行为。
- 另有独立健壮性缺口：领取／奖励异常只记录日志，随后仍 ForceToMap；并且重试整个奖励阶段没有局部提交状态。本例未触发这些分支，不能将其当成本例根因。

结论：保留单人唯一遗物的自动领取，不必为了这条案例增加人工式选择命令。优先恢复原游戏结算顺序，并记录生成／领取回执作为构建诊断证据；再沿共享遗物池初始化、先前消耗和来源恢复追查身份差异。若来源明确跳过，则必须支持跳过，不能把“自动领取”解释为覆盖来源意图。以上建议尚未实施，不将独立复播成功当作原游戏语义正确的证明。

### 已实施：宝箱结算顺序修复

同日完成 [19](../../.scratch/replay-rewrite/issues/19-treasure-settlement-order.md)。原生宝箱流程现在作为一个异步父操作，依次等待普通奖励、额外奖励、原生自动选择和遗物授予，最后进入地图。嵌套选择可暂停原操作；删除吞异常后强制离房和整段奖励重试。保留空宝箱及唯一遗物自动领取。

可选 `replay_evidence.treasure_receipt` v1 保存最近宝箱的楼层、生成列表、完成授予列表和已完成阶段；阶段尚未完成时不记录成功。此回执只用于离线诊断，不进入模型状态，也不改变 IR v5 指令或加入复播决策。

验证：8 项原生奖励测试通过，包括 Bowler Hat 不追溯增加本箱金币、连续宝箱单次授予、Silver Crucible 空宝箱后可继续下一宝箱；五角色各 5 局正常终止、无卡死／崩溃；289 项非集成回放契约通过。构建 0 错误；所有原生任务合计最多 4 workers。

8088522494b027d7 使用原批次同一份历史排名定向构建并开启独立验收，仍停在来源索引 617 的 gold_reward，3 场完成战斗，结果 verified_prefix。没有声称解决 AKABEKO/PARRYING_SHIELD 的生成差异；来源跳过宝箱的适配也不在本次变更中。

### 后续诊断：8088522494b027d7 已找到完整复播候选

2026-10-15，进一步实验没有修改生产代码。所有原生并发不超过 4，诊断代码和结果保存于 `.local/diagnostics/treasure-flow/`。

1. 原初始化配置直接从开局进入调试宝箱，生成 PARRYING_SHIELD；沿原 IR 经事件与第 7 层恢复到第 10 层宝箱，也生成 PARRYING_SHIELD。因此无需此前事件或恢复，就能产生这次差异，不能把原因归为领取索引或本次恢复额外消耗。
2. 开局已有 56 个遭遇前缀匹配同分候选，包含不同初始化等价类，并非全部状态等价。按共享遗物解锁子集去重有 4 组；原配置一组生成 PARRYING_SHIELD，其余三组生成 AKABEKO。再区分 NECROBINDER3/6 对个人遗物池的影响，总共定向构建 7 个固定配置（含原配置）。每次关闭诊断脚本内的初始化候选切换，仍按真实来源执行，不注入遗物、HP 或 RNG。
3. 来源初始 up_front 为 391，原配置为 394。在 56 个同分候选中，40 个为 391、16 个为 394。当前初始化排序未使用该开局计数证据。这只能缩小候选，不能单独确定遗物身份。

| 固定配置（遗物与角色差异） | 停止位置 | 完成战斗 | 独立复播 |
| --- | --- | ---: | --- |
| 原配置 | 617，gold_reward | 3 | 通过 |
| 另外三组共享池，锁 NECROBINDER3 | 937，REGAL_PILLOW 奖励 | 5，各组相同 | 均通过 |
| 锁 RELIC1/5、NECROBINDER6 | 1674，shop_choice | 7 | 通过 |
| 锁 RELIC2/5、NECROBINDER6 | 937，REGAL_PILLOW 奖励 | 5 | 通过 |
| 锁 RELIC4/5、NECROBINDER6 | 来源结束，原生胜利 | 14 | 通过 |

完整成功的固定 locked epochs 为 `EVENT1_EPOCH, EVENT2_EPOCH, EVENT3_EPOCH, NECROBINDER5_EPOCH, NECROBINDER6_EPOCH, RELIC4_EPOCH, RELIC5_EPOCH`。构建 10.98 秒、独立验证 10.91 秒；5 次尝试计数均为来源恢复，绑定回退 0。结果为 `verified_complete`，三个 validation 标记均 true。成功产物在 `pinned-6.json`；这是诊断结果，未冒充默认批处理已经能够自动选中它。

自动流程存在两个相互叠加的缺口：宝箱 treasure/select 被忽略，已消费遗物没有触发对应对象冲突；`content_candidates(..., 'relic')` 又将此前选中的事件 epochs 固定，即使其他事件配置只是同分猜测，也不会回到完整初始候选集合。正确候选需要同时更换这些尚未确定的位，因此不可达。

后续进展（2026-10-15）：上述两个缺口由 [21](../../.scratch/replay-rewrite/issues/21-treasure-binding-and-initialization-candidates.md) 修复。未固定诊断配置、关闭历史排名的自动构建已达到 14 场完整胜利并通过独立复播，使用共享预算 58/64。具体条件和固定集合对照见[整合验收](replay-refactor-integration.md)；前述手工候选实验仍保留为历史诊断证据。

建议后续以宝箱已领取对象和原生领取回执建立局部冲突，重新筛选已有、满足开局证据的具体候选；保留预算和失败边界。开局 RNG 计数可在其采样位置已确认一致时用于候选筛选或排序，不恢复逐房间状态验真，也不因为晚期伤害不同就展开任意解锁搜索。实验支持“该配置足以完整复播”，不证明历史解锁状态唯一，也不排除其他来源仍存在引擎适配问题。

## 审查后：fail fast 与推断边界

2026-10-15，[任务 20](../../.scratch/replay-rewrite/issues/20-fail-fast-review-fixes.md) 修复五项审查问题：原生故障不再标记为动作拒绝；内部候选不变量失败不可借来源重载跳过；同名禁用奖励不触发初始化搜索；删除证据不足的 Stampede 补回合；宝箱领取故障传播到父操作并清理订阅。原始错误响应与完整异常链保留，错误后不再执行可能覆盖首个错误的状态观察。

原生故障注入覆盖 ExecuteAction 同步抛错、返回失败 Task、完成却无授予回执。三种情况均在 5 秒内报错，保留原因且事件订阅数为零。总计 48 项原生集成、295 项非集成通过；五角色各五局共 25 局正常终止。mypy、范围 Ruff 和 whitespace 检查通过。

39 条重跑使用 infer、3 workers，原生进程限制单 CPU；本轮未进行独立 IR 复播。首轮产物 `gold-terminal-turn-39-failfast` 得到 14 条完整胜利、25 条可执行前缀、706 场完成战斗，对比旧版的 20／19／805。13 条战斗覆盖下降的来源，新停止点附近的旧 IR 均有 `metadata.inference=STAMPEDE_POWER`；其中 6 条从完整变为前缀。持有能力加通用自动出牌不能排除 Havoc 等触发源，因此不再用此证据补结束回合。这是收窄证据边界带来的覆盖变化，不用提高搜索预算抵消。

25 条停止分类：金币奖励 16、出牌绑定 3、遗物奖励 2、药水奖励 1、未支持来源恢复 2、药水移除与原生父效果冲突 1。金币绑定失败本身不等于金币生成错误；其中一部分是无法有据补回合后的下游停止位置。

最终引擎版本再次构建于 `gold-terminal-turn-39-failfast-final`，耗时 130.24 秒；39 条逐条的完成状态、完成战斗数、覆盖位置、停止位置、原因与首轮相同。最终结果仍为 14 条完整、25 条前缀、706 场战斗；无引擎故障被隐藏成来源候选搜索。
