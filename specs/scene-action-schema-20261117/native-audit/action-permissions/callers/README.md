# 权限 Hook 的调用时点与后继

固定原版 Steam build 24724944，游戏 DLL SHA-256 `9cb4f1ad8c9f284aa8fec3122ffd6d780bbf543d875c817abdd12ff63fbf12b4`，MVID `57785517-0b16-42b9-8b36-bad6fb28384b`。范围为常规单人局、无运行 modifiers、无外部订阅。逐个读取原生 Hook、AbstractModel 默认方法、已登记覆盖、直接调用者和调用后的分支，再对照 fork 的稳定观察与执行。沿用已有局部运行证据，未重新开局或复演原版 GUI。

[Hook 表](hooks.tsv)覆盖 21 个公共声明、22 个模型虚槽及 [57 个现有模型条件](../conditions.tsv)。五个声明没有模型覆盖，默认值仍决定调用方行为。[调用表](sites.tsv)列出 26 个直接 IL 调用，逐行记录调用前状态、消耗返回值的原生后继、GUI 与 CLI 的接线或边界。索引保留 Mock 及运行 modifier，常规单人可达性只依实际来源证明。

| 监听者来源 | Hook 数 | 生效范围 |
| --- | --- | --- |
| `guarded_combat` | 7 | 战斗名单按成员与玩家活跃状态核验。已结束或正在结束时抑制整次枚举，开战阶段例外。能量在普通、Late 两阶段分别开新的枚举。 |
| `raw_combat` | 2 | 原始战斗名单用于词条修改和结束否决。仍查成员，但不应用结束期屏蔽。 |
| `run_null_child` | 11 | 永久牌组及附魔、实际未熔化遗物、非空药水等按原生顺序形成运行名单。 |
| `run_supplied_child` | 1 | 获得药水传实际玩家生物的可空 CombatState。非空则先查独立永久牌与附魔，再接原始战斗名单，遗物和药水只在战斗段加入。 |

返回值须按具体归约解释。常见的是首个拒绝立即返回、首个同意立即返回、或所有成员依次修改累计值。自由旅行的布尔 OR 在首个同意后仍继续枚举，后续虚调用短路。费用的 `TryModify*` 布尔值不控制累计，始终使用其 `out`。选项和词条修改使用同一可变集合，选项调用者忽略各自返回的修改者名单。名单形成、模型移除和下一轮重验继续遵守[激活顺序](../../rule-ledger/activation/README.md)。

## 决策与效果的边界

- **出牌、目标与支付。** 手动 `CanPlay` 合成费用、词条、盟友条件、Hook 与卡牌自身守门。提交前与原生动作支付前各有检查。自动 `CardCmd.AutoPlay` 使用自己的类型，受到 veto 会移牌但不播放。目标 hover 的 Hook 默认同意且没有覆盖。`IsHittable` 先排除死亡，`CanReceivePowers` 先要求 CombatState。施加 Power 前和等待 `BeforeApplied` 后可以重验。两者不能共用一次目标过滤的结果。 [敌人状态写入](../is-hittable.md) · [预排时点](../../rule-ledger/queue-timing/README.md)
- **同一费用上的多轮与组合。** 同一技能受 Borrowed Time 与 Corruption 时，前者普通轮增加，后者 Late 可归零。如果 Hex 为带 Hexed 的牌增加 Ethereal，满足牌堆和持有者门槛的 Veilpiercer 使用该实际词条判零费。能量 X 绕过固定费用折叠并在实际结算捕获可用能量。星 X 取当前星数。当前程序集没有星换能量许可覆盖，支付和支付检查都保留独立的两种资源门槛。 [具体覆盖](../conditions.tsv)
- **商人价格、库存与 GUI 过滤。** 真实商人从报价到支付使用同一原生 `Cost`，先依次乘折扣再转整数。假商人绕过此分支。The Courier 只在成功且实际为 MerchantRoom 后补货，再触发 `AfterItemPurchased`。删牌服务的原版 GUI 调专用 wrapper，CLI 调基类 wrapper，多问一次补货 Hook。该服务的补货和清货实现均为空，两端随后标记服务已用。GUI 填服务槽时还询问 `ShouldAllowMerchantCardRemoval`，唯一拒绝者 Hoarder 属排除的运行 modifier。 [服务与折扣](../README.md)
- **休息、旅行和常规卡奖。** 休息选项从原生同步器取得，取消选择不消耗其他选项。Miniature Tent 要求同持有者成功提交，只移除选中项。剩余项仍单独检查 `IsEnabled` 和实际候选。旅行开始、首个 Boss 到第二 Boss、进入本幕 Boss 均先处理固定连接，普通点再由 Winged Boots 等许可决定整个下一行或原边。常规卡奖选择一张后以基类 `false` 退出循环，备选项另按各自 `AfterSelected` 结算。 [旅行节点](../../run-generation/README.md)
- **卡奖备选的有限反例。** `CardRewardAlternative.Generate` 依次加入 Skip、REROLL 再让 Pael’s Wing 追加 SACRIFICE，超过两项会在原版抛错。该 DLL 仅 Driftwood 把 `CanReroll` 写为 true，`Reroll` 将其置回 false。`CanSkip` 常规默认 true，唯一 setter 调用来自排除的 Draft modifier。两遗物的直接古神来源 Pael、Orobas 共用 Hive 的同一古神机会。这个异常是给定对象和标志的原版后继，尚无常规开局同时取得两遗物的见证。 [重掷与奖励组合](../../rule-ledger/RULES.md)
- **宝箱与额外回合。** Silver Crucible 先在房间进入 Hook 增加访问数。新局第一次宝箱在构建遗物候选和实际开箱给金币时各被拒绝。遗物不抽取，金币分支也不消耗其 RNG 或进入 Spoils Map。额外奖励另有原生调用。战斗结束依原生 pending loss、存活主要敌人和原始列表的阻止票判断。额外回合在玩家回合收尾后才收集，采用原生玩家 turn number 区分下一步，额外回合可以保持同一 round number。 [宝箱与结束规则](../../rule-ledger/RULES.md)

## 获得药水的失败优先级

成功取得药水、失败点击商店以及用掉一次奖励属于三个不同的后继。`PotionCmd.TryToProcure` 先调 `ShouldProcurePotion`，Sozu 对同持有者拒绝时返回 `NotAllowed`，不写入槽位、取得历史或触发 `AfterPotionProcured`。通过这一层后才可能因已满返回 `TooFull`。

| 满槽条件 | 普通商店，商品在架且能付钱 | 当前允许点击的药水奖励 |
| --- | --- | --- |
| 无 Sozu | 原版可提交，返回 `FailureSpace`。无扣金，商品仍在。 | 原版选择返回 false，按钮恢复并保留奖励。 |
| 持有 Sozu | 原版可提交，返回 `FailureForbidden`。无扣金，商品仍在。 | 原版选择返回 true，消耗该奖励。槽位保持原样，强制奖励套装可以借此继续。 |

商店来源是 `NMerchantSlot.OnSelected → NMerchantPotion.OnTryPurchase → MerchantPotionEntry.OnTryPurchase`，奖励来源是 `NRewardButton.GetReward → RewardsSetSynchronizer.SelectLocalReward → PotionReward.OnSelect`。奖励按钮的普通路径在 `TooFull` 时恢复选择，在 `NotAllowed` 时处理完该条奖励。CLI 省去满槽的商店失败点击，双方均无交易或进度变化。奖励的发布与提交共用 `CanTakeReward`，满槽时检查唯一的原生覆盖 Sozu 是否是有效监听者。接受提交后由原生执行一次采购 Hook。 [CLI 守门](../../../../../vendor/sts2-cli/src/Sts2Headless/AutoSpireRewards.cs) · [药水原生效果与窗口](../potions/README.md)

同版定向检查 `reward_potion_capacity` 通过。普通满槽保留强制奖励，弃药以后能取得。满槽且 Sozu 生效时消耗同一强制奖励，药水槽位置和对象不变，奖励套装结束。`reward_shop_purchase` 也通过，覆盖普通买入、拒绝、保留商品及后续继续。两个检查复用短原生入口，未执行完整局。 [原生检查](../../../../../vendor/sts2-cli/tests/Operations.Checks/NativeRewardChecks.cs)

## 复算及反证

使用 [RuleSites](../../rule-ledger/extractor/Program.cs) 从固定 DLL 重建 `rule-sites.json`，并用 [Activation](../../rule-ledger/activation/README.md) 重建激活用的 `hooks.tsv`、`sites.tsv` 与 `overrides.tsv`。从仓库根使用主账验证。提取器从实际方法操作数枚举 210 个 Hook 调用，专项按完整调用者、十六进制偏移和目标签名取出其中 26 个。专项还按实际虚槽检查每个入口的监听者来源、枚举次数和签名数，与 57 条条件做双向差。随后可用旧专项生成器复核上下游锁表。

```sh
native=specs/scene-action-schema-20261117/native-audit
node "$native/rule-ledger/ledger.mjs" "$work" "$work/rule-sites.json" "$work/activation" \
  --check "$native/rule-ledger/members.tsv"
node "$native/action-permissions/derive.mjs" > "$work/action-permission-members.tsv"
cmp "$work/action-permission-members.tsv" "$native/action-permissions/members.tsv"
```

预期主台账的 `sourceOnly`、`ledgerOnly`、`changed` 均为空。复制 `rule-sites.json` 后将 `NTargetManager.OnCreatureHovered` 的 Hook 调用偏移加一，仍有 26 条，但结构核对必须失败。复制 activation 表后移除一个条件覆盖也必须失败。效果归约和默认值来自具体方法体，可用 `ilspycmd -t` 按各行方法定位。对卡奖第三项的条件反例，还可用 [NativeIndex](../../model-index/NativeIndex.csproj) 查询 `CardReward.set_CanReroll CardReward.set_CanSkip` 复核全部三条 setter 引用。
