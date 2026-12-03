# 稳定战斗中的手牌目标

本文中的 `src/schema/` 和 `tests/schema/` 指向历史实现与用例，可从退役前的提交定位。 [历史证据与提交](../../../../../reports/rebuild-evidence.md#node-诊断与历史用例)

核对 Steam build 24724944、`v0.111.0+41cef1ea` 的原版程序集。SHA-256 为 `9cb4f1ad8c9f284aa8fec3122ffd6d780bbf543d875c817abdd12ff63fbf12b4`，MVID 为 `57785517-0b16-42b9-8b36-bad6fb28384b`。范围为常规单人局中，先前命令已经结算的本地玩家手动出牌窗口。排队期间的原版交互另见 [011-QUEUE-01](../../rule-ledger/RULES.md)。

## 原版入口和分母

[成员索引](members.tsv) 从固定原版读取 `CardModel` 及其 604 个派生类。其中具体类 603 个，包括 7 个 Mock。597 次直接调用基类构造函数均给出常量目标值，覆盖 596 个常规具体类以及继承链中的抽象 `MockCardModel`。基类目标字段只有构造函数内一次写入。

| 构造目标 | 常规具体类 | 手动目标 |
| --- | ---: | --- |
| `None` | 36 | 无单个对象参数 |
| `Self` | 307 | 无单个对象参数 |
| `AnyEnemy` | 186 | 一个当前存活的敌方目标 |
| `AllEnemies` | 35 | 无单个对象参数 |
| `RandomEnemy` | 9 | 无单个对象参数 |
| `AnyPlayer` | 0 | 无该类型手牌 |
| `AnyAlly` | 15 | 只在多人局可选另一个活玩家 |
| `AllAllies` | 8 | 无单个对象参数 |
| `TargetedNoCreature` | 0 | 无该类型手牌 |
| `Osty` | 0 | 无该类型手牌 |

`TargetType` 有 11 个派生覆盖，7 个属 Mock。Malaise 恒给出 `AnyEnemy`。Mad Science 为 Attack 时给出 `AnyEnemy`，其余为 `Self`。Shiv 在持有者有 Fan of Knives 时切换为 `AllEnemies`，Sovereign Blade 在持有者有 Seeking Edge 时作同样切换。当前目标应从本次手牌实例读取。固定签名 `IsPlayable` 的三个覆盖为 Clash、Grand Finale、High Five，条件见 [上游守门核对](../README.md#手动出牌许可的完整局部链)。`CanPlay`、`CanPlayTargeting`、`IsValidTarget` 和 `TryManualPlay` 都是非虚方法。索引包含这组方法及 `EnqueueManualPlay` 的全部 25 个直接 IL 调用点。

原版 `NMouseCardPlay` 和 `NControllerCardPlay` 都仅对 `AnyEnemy`、`AnyAlly` 打开单对象定位，传给目标管理器的额外 `nodeFilter` 都为空。手柄显式枚举可命中敌人或除 owner 之外的可命中玩家，鼠标在目标管理器检查阵营、死亡及悬浮状态。手动提交依次经过 `NCardPlay.TryPlayCard`、`CardModel.TryManualPlay` 和 `CanPlayTargeting`。后者合取 `IsValidTarget` 和 `CanPlay`。实际派发后，`PlayCardAction.ExecuteAction` 按 `CombatId` 解析目标，重查牌在手、`CanPlay` 与 `IsValidTarget`，随后支付和执行。

15 个 `AnyAlly` 构造类都返回 `MultiplayerOnly`，`CardPoolModel.GetUnlockedCards` 从单人池过滤。即使通过夹具把该类牌放进单人手牌，`CanPlay` 要求超过一个存活的 `CombatState.PlayerCreatures`。该集合使用 `Creature.IsPlayer`，要求实例有 `Player`，Osty 和其他宠物有 `PetOwner`。此外，`NTargetManager` 在 `AnyAlly` 中排除本地玩家。单人的 Osty 能参与自身效果与 High Five 的资格检查。所有可提交单人手牌中，有显式角色参数的目标域只有 `AnyEnemy`。

## 发布、索引与实际结算

Fork 的权威手牌许可及动作生成共用同一决策内计算的 `CardModel.CanPlay`。动作生成另用当前实例 `IsValidTarget` 区分空目标和敌人。两种公开敌人行、合法动作目标引用和 `DoPlayCard` 的 `target_index` 均来自原生 `CombatState.Enemies` 的存活序列。实际命令把该序列的当前元素交给原版 `PlayCardAction`。遗漏目标时，旧 CLI 只支持当前唯一活敌的隐式地址。多个敌人时必须选择目标，越界索引在派发前拒绝。空目标命令用于 Self、全体与其他原版无单目标类型。原版目标管理器的额外 `IsHittable` 条件及复活中间态见 [敌人目标可达性](../is-hittable.md)。

旧的 `state.hand` 先读 `CanPlay`，随后再用未经过 `ModifyStarCost` 的 `CurrentStarCost` 强制覆盖星数不足的行。在实际 Void Form 减免期间，Falling Star 原生可目标，合法动作已发布，手牌摘要却给出 `can_play=false` 与星费 2。现使用同一个 `CanPlay`，固定星费读取 `GetStarCostWithModifiers`。同帧摘要和结构卡行共享公开费用求值，固定费减至 0 时明确发布 0。原版支付仍使用 `SpendResources`。Brilliant Scarf 按同一个 Hook 修改费用。

这组卡牌在常规局可同时出现。`Regent` 初始牌组有 Falling Star，`RegentCardPool` 包含稀有 Void Form。保留 Divine Right 时，开战得到 3 星，先打一次耗 2 星的 Falling Star 后剩 1 星，随后可用初始 3 能量打出 Void Form。下一回合抽到 Falling Star 且免费次数仍在即可进入同一发布差异。下面的定向夹具去掉初始遗物，以零星覆盖同一个门槛。

## 定向原生验证

- `Operations.Checks card_target_stars` 从 Regent 受控牌组进入休眠的 Bygone Effigy。第一次 Falling Star 因星数不足拒绝，真实 Void Form 结束玩家回合。第二回合，原版 `CanPlayTargeting` 允许选中 Effigy，费用序列实测为 2、0、2。修复前在权威动作已存在的情况下，手牌行仍记录 `false, 2` 并触发回归。修复后，实际提交公开动作命中该敌人，能量和星数均无支付。再打第二张减免牌会恢复原生 2 星门槛。
- `Operations.Checks card_target_enemies` 让 Necrobinder 进入原版三节 Decimillipede 遭遇。夹具设置牌组、起始能量和首节待击倒的生命。真实 `Bodyguard → Sacrifice → Bodyguard` 让同一个 Osty 出场、死亡、复活，High Five 的无单目标动作相应开放、关闭、恢复。三节均存活时，省略目标的命令被拒绝。首节由真实 Strike 击倒并继续留场。存活序列缩短后，`target_index=0` 命中中节，索引 2 在派发前被拒绝。两个原生敌方回合后，同一首节 Reattach，公开下标 0 再次命中已可选的首节。校验比较了公开敌人行、目标 token、索引和实际执行的 `TargetId`。

两条检查都使用加载固定原版的 .NET 9 headless 测试宿主。接续、击倒、回合结算、星费修改及复活走原生方法。GUI 输入链由原版静态索引核对。本专项没有运行完整局或遍历所有遭遇的运行状态。

## 复查

### 五套起始牌组中的打击与防御

五名角色各有独立的打击和防御 ID。固定原版十个类里的 75 个方法体（含真正结算的异步 `MoveNext`）按所属类型名归一后，每一家族内五份 IL 均相同。以原版 DLL 和 `--starter-effects` 运行本工具可重建[方法摘要](starter-effects.tsv)。十张牌都可在对应角色起始牌组取得，Silent 各五张，Ironclad 五张打击四张防御，其余各四张。原版角色池和图鉴仍按各自 ID 区分。[逐牌来源](../../run-generation/card-sources/models.tsv)

打击为 1 能量、Basic Attack、AnyEnemy，具有 Strike 标签。唯一的 DamageVar 基值为 6，升级增加 3。原版检查所选目标，按当前实例的 Damage 基值构造一次攻击，把 `cardPlay`、选中的目标和当前选择上下文传给原生攻击结算。防御为 1 能量、Basic Skill、Self，具有 Defend 标签，`GainsBlock` 为真。唯一的 BlockVar 基值为 5，升级增加 3。原生 `GainBlock` 消费当前玩家的身体、这张牌的 BlockVar 和本次 `cardPlay`。伤害、格挡预览及实际结果还会受其他在场效果影响。这里的 6 和 5 只确定初始未升级牌的参数。

CLI 把当下实例、公开预览、合法目标和实际命令分别发布，schema 按牌定义、实例和当前目标读入。十个注册行的局部结论涵盖实际取得、牌本身的公开字段及结算入口；原生攻击链和同时激活的能力继续按其独立规则核验。七个 Mock 牌在正常选人、实际/共享牌池和图鉴均没有入口，其测试牌池、显式注入和 Mock 能力查询另有逐项证据。[目标与执行](README.md#发布索引与实际结算) · [Mock 牌边界](../../pool-roots/mock-operands/README.md)

用本地 Mono.Cecil 0.11.6 为 [CardTargets.csproj](CardTargets.csproj) 传入 `CecilDll` 构建，再以固定原版 DLL 为唯一参数运行 `CardTargets.dll`。stdout 应逐字匹配 [members.tsv](members.tsv)。`constructor` 行最后一列是最后两个入栈常量中的目标枚举，不能按字面确定的输入标 `unresolved`。`multiplayer_constraint` 行仅认定返回常量的 getter。普通测试入口是 `dotnet <Operations.Checks.dll> <fork目录> card_target_stars` 或 `card_target_enemies`，程序集参数指向原版依赖所在的 fork。两条检查的成功标记分别为 `NATIVE_CARD_STAR_TARGET_OK` 和 `NATIVE_CARD_TARGET_ACTORS_OK`。

星数 X 的单人实例来自 Regent 的 Stardust。其当前星费由原生 `GetStarCostWithModifiers` 读取持有人战斗星数；`ResolveStarXValue` 在实际执行中使用已支付星数并经过 X 效果修正。普通协议的原生短片段中，正常起始遗物 Divine Right 提供 3 星，打出第一张 Stardust 后另一张当前费用为 0，随后打出 Venerate 变为 2。牌组及弃牌里的 Stardust 保留费用类型。此处分别验证可支付金额、动作许可和执行后继，不从当前付款额推测未来攻击次数。

`Operations.Checks card_cost_stardust` 复验三次星费发布（3、0、2）及各手牌的合法出牌动作，并实际验证第二张 Stardust 消耗恢复的两颗星。 [原生专项](../../../../../vendor/sts2-cli/tests/Operations.Checks/NativeCardTargetChecks.cs) · 标准会话与模型冷读（`tests/schema/online-collector.mjs`）
