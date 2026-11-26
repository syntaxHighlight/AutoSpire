# 原版药水使用、目标与结算

固定 Steam build `24724944` 的原版程序集。66 种具体药水均有实际 `Usage`、`TargetType`、可用性守门和 `OnUse` 派发表，另索引了 16 个声明和 85 个调用位置。普通与紧凑 CLI 的原生短链通过事件锁定、商人目标、三敌选目标、战斗选牌和接续结算检查。核对范围为常规单人稳定场景。 [模型](models.tsv) · [IL 调用与声明](calls.tsv) · [窗口和界面资源](../../potion-windows.md)

[三种常规药水与测试型号](simple-lifecycle.md) 进一步核对取得、库存和结算，保留当步实物提示仍有缺项的窗口。

## 实际派发

| Usage | TargetType | 数量与来源 |
| --- | --- | --- |
| `CombatOnly` | `AnyPlayer` | 47，单人隐式目标为持有人。包含伤害以外的大部分效果。 |
| `CombatOnly` | `AnyEnemy` | 9，逐个目标。含旧档兜底的 `DeprecatedPotion`。 |
| `CombatOnly` | `AllEnemies` | 3，Explosive Ampoule、Potion of Binding、Shackling Potion。无目标参数。 |
| `CombatOnly` | `Self` | 1，仅 Mock 池中的 `MockDiscardAndAddShivsPotion`。 |
| `AnyTime` | `AnyPlayer` | 4，Ambergris、Blood Potion、Entropic Brew、Fruit Juice。 |
| `AnyTime` | 随战斗变化 | 1，Foul Potion 在战斗为 `AllEnemies`，战外为 `TargetedNoCreature`。 |
| `Automatic` | `Self` | 1，Fairy in a Bottle。由 `ShouldDie` 和 `AfterPreventingDeath` 触发原生结算。持有人仍可在允许的窗口主动弃瓶。 |

原版 `PotionModel` 的 `Usage`、`TargetType`、`PassesCustomUsabilityCheck` 和 `OnUse` 经虚派发。`PassesCustomUsabilityCheck` 的默认值为真，唯一覆盖是 Foul Potion。三种药覆盖 `CanBeGeneratedInCombat`，调用来自随机生成器。`IsValidTarget`、`CanThrowAtAlly`、`EnqueueManualUse`、`OnUseWrapper` 和 `IsQueued` 均由基类直接实现。新开药水弹窗把使用权限合成在 `NPotionPopup._Ready/RefreshButtons`，入队分流在 `ActionQueueSynchronizer.RequestEnqueue`。索引中 `callvirt` 也用于调用这些非虚实例成员。

## 稳定可执行的动作

| 原生阶段 | 许可与目标 |
| --- | --- |
| 打开弹窗 | 空槽、持有人死亡或药水已排队时，使用与弃用均不可用。活人仍须有 `CanUseOrRemovePotions`。Ranwid the Elder、Stone of All Time 和 The Future of Potions 是全部显式写入该权限的事件。三者在事件启动时关闭权限，完成时恢复。 |
| 正常玩家战斗阶段 | `CombatOnly` 需要已开战、持有人所在阵营正在行动、未处选牌且 `PlayerActionsDisabled` 为假。该标志随原生本地结束回合置位，开始、撤回结束或战斗结束清除。稳定的 CLI `combat_play` 已检查玩家 Play 阶段、结束回合信号、本方和战斗状态。 |
| 敌方行动或战斗中的选牌 | 战斗内提交的使用和弃用均为 `CombatPlayPhaseOnly`。非玩家阶段的请求先由同步器暂存，结束回合阶段可能取消，排在待原生玩家选择的队首之后也不能提前执行。在稳定选择另发该药水动作会允许本来无法立即结算的动作。 |
| 战外普通房间与叠层 | 同步器进入 `NotInCombat` 后，药水动作走 `NonCombat`。休息锻造、删牌、卡奖及相应事件选择的等待独立于玩家动作队列，因此在队列空闲且弹窗可用时可先用或弃。整包只在受控持药夹具证明操作结构，自然单人起始链为空槽。水晶球原版是 `NOverlayStack` 的非战斗叠层，外部已有实帧验证。 |
| 正常和假商人 | Foul Potion 战内通过自定义检查。战外必须有正常或假的商人按钮且原生库存面板关闭。普通商店的库存可免费关闭，CLI 合并该操作与投掷。保留删牌前台选择的场景没有此合并路线。真商人投掷走原生加金币，假商人桥接 `FoulPotionThrown` 后进入同源战斗。 |
| 目标枚举 | 控制器从本方角色的对手取得存活敌人，鼠标悬浮再经 `AllowedToTargetCreature` 和 `ShouldAllowTargeting`。稳定悬浮还需要 `IsHittable`。固定版没有单人可达的存活且额外不可命中的稳定敌人证据。单人 `AnyPlayer` 由 `EnqueueManualUse` 将空目标解析为持有人。Foul Potion 的商人目标通过非生物按钮变为 null。 |
| 队列执行 | 使用时再次按实际原生槽取药、恢复生物目标并调用 `IsValidTarget`。使用权窗由提交入口判定，结算层核实槽与目标。弃用按实际槽取药并调 `PotionCmd.Discard`。槽为空时原生动作取消。 |

四种可在非战斗父选择期间饮用的药水中，Ambergris 和 Blood Potion 只治疗，Fruit Juice 增加上限并治疗，Entropic Brew 用原生获取填补空槽且在失败时停止。Ambergris 的 Power 仅在战斗中施加，Sozu 拒绝 Entropic Brew 生成的药水时保留同一父选择。它们的非战斗效果和相应药水 Hook 没有新选择。战内另有 10 个药水模型直接调用 `CardSelectCmd`，其中一个属于 Mock 池。Distilled Chaos 经 `AutoPlayFromDrawPile` 间接启动被打出卡牌的选择，后继选择仍归同一个原生药水动作。Foul Potion 的战内 `AllEnemies` 描述目标选择方式，其效果原生遍历非宠物生物，包含玩家。 [悬浮与命中门槛](../is-hittable.md) · [效果调用](calls.tsv)

CLI 对应以当步槽中未排队药水、存活、`CanUseOrRemovePotions`、场景及原生目标值发布动作 IR。合法的单体敌方行动含当步敌索引和引用，单人隐式目标与范围效果没有 `target_index`。直接 CLI 调用保留历史兼容行为，例如只有一个存活敌人时允许省略目标索引，以及对部分隐式目标忽略多余的索引。模型的公开 IR 采用原生可表达的选目标方式。普通使用由原生 `UsePotionAction` 结算，已证战外叠层的使用和弃用等待本次独立动作完成。稳定单人范围未发现实质合法域差异。 [动作投影](../../../../../vendor/sts2-cli/src/Sts2Headless/AutoSpireObservation.cs) · [执行](../../../../../vendor/sts2-cli/src/Sts2Headless/Simulation/RunSimulator.CombatActions.cs)

## 重算与实帧证据

用 Mono.Cecil 已有 DLL 构建索引。下面示例使用 .NET 11 SDK，.NET 9 SDK 可省略 `-p:AuditTarget=net11.0`。工具核对原版 SHA-256，随后枚举药水池的 `GenerateAllPotions` 和其角色解锁期 `Potions` getter，并用 IL 读出枚举常量、Foul Potion 的原生条件以及各方法令牌。生成器拒绝新增未审阅的枚举体或未归池的药水。

```sh
audit=specs/scene-action-schema-20261117/native-audit/action-permissions/potions
out=$(mktemp -d)
dotnet build "$audit/PotionPermissions.csproj" -p:AuditTarget=net11.0 -p:CecilDll="$CECIL_DLL" --artifacts-path "$out"
for part in models calls simple-lifecycle; do
  dotnet "$out/bin/PotionPermissions/debug/PotionPermissions.dll" vendor/sts2-cli/lib/sts2.dll.original "$part" > "$out/$part.tsv"
  diff -u "$audit/$part.tsv" "$out/$part.tsv"
done
```

用 .NET 9 运行时执行 `node "$audit/verify.mjs"`。可传入另一个已构建的 headless DLL 路径。脚本读取 v5 决策，核对进程实际加载的原版 SHA，并用游戏原生调用完成这条短链。调试入口只负责安排牌组、药水和房间。该短链验证 Ranwid 完成后恢复 use/discard，Fairy 没有手动 use 行，Foul 在商人获得 100 金币，Fire Potion 三个实际目标逐一绑定且缺失或越界索引被拒，Attack Potion 的前台选牌期间禁止独立使用或丢弃果汁，提交后 Fruit Juice 加 5 最大生命，Distilled Chaos 连续三个选牌可继续，以及战内 Foul 的 12 点玩家命中经过正常格挡。既有原生证据的 CLI SHA-256 为 `b52a8bd6c4855d4f03cf13bd26037ff439d1c75c155e183920af321ccf7d217d`。 [短链验证](verify.mjs) · [已有选牌并发回归](../../../../../vendor/sts2-cli/tests/Operations.Checks/NativePotionSelectionChecks.cs)
