# 固定原版 Hook 的监听者激活

固定原版构建 24724944，MVID `57785517-0b16-42b9-8b36-bad6fb28384b`，程序集 SHA-256 `9cb4f1ad8c9f284aa8fec3122ffd6d780bbf543d875c817abdd12ff63fbf12b4`。下述结论来自该程序集的托管读取，适用基线是单人、无运行 modifiers、无注入 mod 的常规局。

## 148 个入口

| 家族 | 入口数 | 候选来源 |
|---|---:|---|
| `guarded_combat` | 73 | `Hook.IterateCombatHookListeners` 在枚举启动时跳过已经或即将结束的战斗，`IsStarting` 例外。进入该次枚举后不重验战斗结束标志，仍执行逐项的状态成员检查。 |
| `raw_combat` | 10 | 直接调用 `ICombatState.IterateHookListeners`，开战及战斗结束保护由调用和各 Hook 的逻辑决定。 |
| `run_null_child` | 42 | 显式传入 null 调用 `IRunState.IterateHookListeners`；真实 RunState 使用第二节的独立运行清单。 |
| `run_supplied_child` | 23 | 由实参或状态给出的可空 child。非空时通过 RunState 进入未加结束保护的战斗清单；空值按独立运行清单。 |

[hooks.tsv](hooks.tsv) 逐项列出根及每类站点数。[sites.tsv](sites.tsv) 定位实际方法体、IL 与虚槽目标，包括状态机 `MoveNext`、私有方法和 Hook 内的委托方法。四家族这次构建互斥且穷尽。公共 Hook 调用公共 Hook 的唯一站点是 `ModifyGeneratedMap → ModifyGeneratedMapLate`，两者均为 `run_null_child`，有各自枚举。调用点计数不能当作每次执行次数，譬如 `ModifyDamage` 的攻击目标及阶段掩码会改变执行路径。

原始战斗枚举的十个入口为 `AfterBlockBroken`、`AfterCardPlayed`、`AfterCreatureAddedToCombat`、`AfterDamageGiven`、`AfterDiedToDoom`、`ModifyKeywordsInCombat`、`ModifyUnblockedDamageTarget`、`ShouldCreatureBeRemovedFromCombatAfterDeath`、`ShouldPowerBeRemovedOnDeath`、`ShouldStopCombatFromEnding`。其中 `AfterCardPlayed` 的普通轮与 Late 轮都直接取原始列表，致胜牌仍会结算收尾。战斗开始、终止和胜利分别沿 run+child 分支，均不能套用普通战斗结束保护。`ShouldStopCombatFromEnding` 参与结束判定，所以必须从原始战斗列表取得候选。

13 个 `AfterModifying*` 按当前枚举顺序回调，只有在原先的 modifier 序列中出现的对象获回调。3 个 `AfterPreventing*` 用当前枚举的 `Contains` 重新检查原先命中的单个 preventer。已离开的对象可能在这次检查被筛掉。`ShouldPlay` 等布尔聚合可提前结束。会打开子选择的路径可持有枚举器跨越异步暂停，例如 `AfterDeath` 要求 `LocalContext.NetId` 并通过 `HookPlayerChoiceContext.AssignTaskAndWaitForPauseOrCompletion` 逐个等待，后续成员仍在原枚举内核验。

## 候选顺序及快照边界

- **独立 run**。活跃玩家按 `RunState.Players` 顺序，按永久牌组顺序纳入每张原牌、再纳入其附魔。下一轮才逐玩家追加未熔化遗物及非空药水。最后追加 modifiers、badge 和多人缩放实例。所有原生候选在第一次 yield 前形成列表，逐项通过 `RunState.Contains`。永久牌的 affliction 不进入这份列表。
- **run + child**。保留相同的永久牌组先段，并在先段之后枚举运行订阅者。把遗物、药水、mods、badge 和缩放留给战斗，避免同一个实例经两段重复纳入。最后从 child 启动一次原始战斗枚举。其候选名单到该段开始才形成，所以运行段回调改变战斗时，战斗段能看见改变。永久牌与战斗牌为各自登记的实例，两段都可存在。
- **原始 combat**。按 `_allies` 后 `_enemies` 的现有列表顺序。每名生物先追加全部 powers；无 `Player` 的生物再追加自身 monster model，友方召唤物也走这支。有 `Player` 且活跃才追加该玩家未熔化遗物、按实际槽位的非空药水、orb 队列及战斗牌。牌堆固定为 hand、draw、discard、exhaust、play，各堆按内部当前顺序。每张牌后依次追加 affliction、enchantment。尾部顺序为 modifiers、badge、非空多人缩放实例。随后逐项经过 `CombatState.Contains`。内部牌堆顺序是效果执行条件，此结论不改变玩家可见边界。
- **虚状态与订阅**。`NullCombatState` 返回空列表，`NullRunState` 仅转发非空 child。固定程序集内有两个真实实现及这两个 Null 实现。ModHelper 的 run/combat 两类订阅各自以 ID 按 ordinal 排序，拒绝重复 ID，追加委托结果的非空项；不会经过上述 `Contains`。固定程序集对两个公开订阅入口没有静态调用或方法地址引用。外部注入、反射及运行时订阅超出该基线。原生 `RunState` 逐一克隆 ModelDb 的 badge，`CombatRoom` 将同一名单、modifiers、缩放实例传给 combat；惟一的缩放覆盖会依据目标及玩家数决定结果。AchievementModel 可通过 `Contains` 的类型分支，但两份原生候选均无该族追加，故 14 个虚槽候选暂无该基线的通用监听者入口。

## 状态门槛及规则反例

| 条件 | 固定原版行为 | 可复核入口 |
|---|---|---|
| 玩家死亡、救活 | 进入前以存活初始化/同步。HP 归零到死亡回调之间仍可活跃。确定死亡后处理剩余 powers、orbs 和 Osty，再停用玩家 hooks；正常回血从死到活回转时重新启用。并非每次 yield 都以 HP 重算。 | `Player..ctor`、`SyncWithSerializedPlayer`、`CreatureCmd.KillWithoutCheckingWinCondition`、`Creature.HealInternal` |
| 死亡敌人、队友、回合 | monster 的成员检查只看 `Creature.CombatState != null`。power 还检查若 owner 有 Player，玩家须活跃。没有默认的存活、当前 side、目标 owner 或队友过滤。死亡能单独关闭目标资格，又保留 monster/power 待结算。Decimillipede 的 `ReattachPower` 保留本段和本 power，监听 `AfterDeath`，再由自身 IsReviving 决定能否命中。 | `CombatState.Contains`、`ReattachPower.ShouldCreatureBeRemovedFromCombatAfterDeath`、`AfterDeath`、`ShouldAllowHitting` |
| 移除生物或 power | `RemoveCreature(unattach:true)` 从 side 列表移除并清空 CombatState，同一次尚未到达的候选失效；`unattach:false` 只改列表，已采入的候选尚可通过 Contains。Power 移除从 `_powers` 删除但保留 Owner，尚活跃且仍附着的 owner 下，已采入的 power 可能仍通过本次 Contains；后一次枚举不纳入。新 power 从 `ApplyPowerInternal` 追加，旧列表不会补入。死亡清除先看 `PowerModel.ShouldPowerBeRemovedAfterOwnerDeath`，再看原始 combat 的 `Hook.ShouldPowerBeRemovedOnDeath` 否决。 | `CombatState.RemoveCreature`、`PowerModel.RemoveInternal`、`Creature.RemovePowerInternal`、`ApplyPowerInternal`、`RemoveAllPowersAfterDeath` |
| 遗物、药水、牌的实际库存 | 遗物默认追加，也允许插入指定位置。药水按实际槽位。移除遗物、消耗或丢弃药水、永久移除牌会令对应 `HasBeenRemovedFromState` 条件失效。牌在战斗堆之间移动按下次枚举的堆决定位置。附魔和 affliction 的成员条件为有宿主牌且宿主活跃未移除，orb 用自己的移除标志与所属玩家。 | `Player.AddRelicInternal`、`RemoveRelicInternal`、`MeltRelicInternal`、`AddPotionInternal`、`PotionModel.RemoveBeforeUse`、`Discard`、`CardModel.RemoveFromState` |
| melted、disabled、used up | melted 遗物在每次建表时筛掉；`Contains` 不重验。所以熔化与移除在已经开始的枚举有不同效果。通用枚举不筛 `Relic.Status` 或 `IsUsedUp`。Winged Boots 的 Disabled 展示与 `ShouldAllowFreeTravel → !IsUsedUp` 是模型自己的限制。固定 DLL 对 `ShouldReceiveCombatHooks` 的唯一通用虚调用是 Enchantment 的属性转发，此属性未参与两份名单。 | `RunState.IterateHookListeners`、`CombatState.IterateHookListeners`、`Contains`、`WingedBoots` |
| 回合及所属方 | Normality 在战斗各牌堆均可能进入候选，仅在自己处于手牌、尝试者是同一玩家、该玩家当前回合已开始至少三次出牌时否决。Borrowed Time 只加自己费用且只在 Owner 参与结算的回合结束后移除。 | `Normality.ShouldPlay`、`BorrowedTimePower.TryModifyEnergyCostInCombat`、`AfterSideTurnEnd` |
| 普通及 Late 有序组合 | `ModifyEnergyCostInCombat` 两次重新枚举，同一输入上先处理普通、后 Late。Borrowed Time 的加值可被同一玩家 Corruption 的技能归零覆盖。初始能量费用为负时先返回，不能套用此例。 | `Hook.ModifyEnergyCostInCombat`、`BorrowedTimePower.TryModifyEnergyCostInCombat`、`CorruptionPower.TryModifyEnergyCostInCombatLate` |
| 已结束的分段结算 | 有保护的每一轮只在开始核验。Charon's Ashes 或 Hellraiser 的效果在一轮中杀死最后敌人时，已进入的轮继续，后续新开的受保护轮可能为空。原始 `AfterCardPlayed` 两轮仍结算触发该结果的牌。 | `Hook.IterateCombatHookListeners` 原生注释及条件、`AfterCardPlayed` |
| 特定源绕开名单 | `ModifyDamage` 先直接对传入的来源牌附魔求 EnchantDamageAdditive/Multiplicative，再以普通监听者执行 additive、multiplicative、cap。前者由有无来源及阶段掩码决定；直接读取 CardModel.TargetType 也用于仅当预览无具体目标时的试算回退。 | `Hook.ModifyDamage`、`ModifyDamageInternal` |

[lifecycle.tsv](lifecycle.tsv) 记录所列状态写入、候选清单实现与对外订阅相关的托管 IL 引用。带控制流的门槛按上述方法体判定。各自实际是否触发要按具体方法的参数、阶段、本模型条件及短路核验。

## 覆盖差异与复验

[overrides.tsv](overrides.tsv) 用当前 Hook 及其私有辅助方法、编译器生成体内的模型虚调用回溯基类虚槽，再列出固定 DLL 里覆盖该槽的方法及所属候选工厂。更新前的主台账有 911 个覆盖。当前两套清单均有 949 个，补入的 38 个均来自先前未沿入的 `ModifyDamageInternal`（31 powers，7 relics）。`StrengthPower.ModifyDamageAdditive`、`WeakPower.ModifyDamageMultiplicative`、`IntangiblePower.ModifyDamageCap` 与 `PenNib.ModifyDamageMultiplicative` 已直接纳入。此前缺口是静态台账对真实派发少计，固定引擎仍执行这些方法。这些覆盖含直接命名的属性或特定源方法，也含排除的 modifiers 及测试模型；不能据数量推出全部组合在单人可达。

148 个公共 Hook 的通用激活家族、名单组合与补漏站点在此收束。仍需按效果判断对象如何取得、子选择/暂停时机、非 Hook 的模型虚调用、跨效果可达组合、展示或查询时机以及 CLI 发布。未执行游戏、未装载 PCK，也没有把静态 DLL 证据外推到运行时 Harmony。

在仓库根复算。所用 Mono.Cecil 版本为 0.11.6，向构建传入本地程序集路径。产物留在临时目录：

```sh
base=specs/scene-action-schema-20261117/native-audit/rule-ledger/activation
scratch=$(mktemp -d)
dotnet build "$base/Activation.csproj" -o "$scratch/bin" \
  -p:AuditTarget=net11.0 -p:BaseIntermediateOutputPath="$scratch/obj/" \
  -p:CecilDll="$PWD/.local/cache/nuget/mono.cecil/0.11.6/lib/netstandard2.0/Mono.Cecil.dll"
for table in hooks sites overrides lifecycle; do
  dotnet "$scratch/bin/Activation.dll" vendor/sts2-cli/lib/sts2.dll.original "$table" > "$scratch/$table.tsv"
  cmp "$scratch/$table.tsv" "$base/$table.tsv" || exit 1
done

awk -F '\t' '$1=="model-override"{print $2}' "$base/../members.tsv" | LC_ALL=C sort > "$scratch/ledger"
awk -F '\t' 'NR>1{print $2}' "$base/overrides.tsv" |
  sed -e 's/MegaCrit\.Sts2\.Core\.//g' -e 's/System\.Collections\.Generic\./scg./g' |
  LC_ALL=C sort > "$scratch/current"
comm -23 "$scratch/ledger" "$scratch/current"
comm -13 "$scratch/ledger" "$scratch/current"
```
