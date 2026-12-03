---
id: bridge-007
title: 消除常规场景观察的重复计算
status: done
category: enhancement
depends_on: []
---

本文引用的旧 Node 源码和用例可按[历史提交与文件回查方法](../reports/rebuild-evidence.md#node-诊断与历史用例)查阅。

减少引擎发布前的展示、观察与合法域构建成本，保留完整与紧凑输出各自的字段及公开动作 IR。线序列化与传输由 008 验收，读取和使用已发布数据的开销由 015 验收。 [RL 采集性能](../specs/sts2-cli-bridge-20261118.md#rl-采集性能) · [传输与自动推进](bridge-008.md) · [Schema 消费与采集归因](schema-015.md)

原生选牌在发布时按实例引用核对候选，提交时再次检查数量、范围和重复索引。原写法 `Distinct().Count()` 在这两个步骤都分配集合。当前实现对少量候选直接比较引用，大列表使用按数量分配的集合；索引域不超过 64 时用一个 64 位整数记已选项，超过时用集合。仍在各自原有的锁和待决请求上核对，保留合法顺序。固定 .NET 9.0.20，分别预热 2,000 次、实跑 50,000 次。20 个不同实例的候选查重从 473.9 ns／1,656 B 降至 133.5 ns／0 B，64 张从 1,155.4 ns／3,488 B 降至 877.7 ns／1,576 B。提交 24 个不同索引的单次校验从 196.6 ns／768 B 降至 13.1 ns／0 B。对实际选择器另验空选、单选、同名不同实例、引用重复、64／65 边界、负数、超量和并发双提交只完成一次。这些测量只涵盖校验本身。[候选与提交](../vendor/sts2-cli/src/Sts2Headless/Simulation/RunSimulator.CardSelector.cs) · 实帧路由与公开后继（`tests/schema/choose-one-actions.mjs`）

战斗观察逐实例反射提取 canonical 变量，而同种牌共享定义。展示、观察和合法域还会重复调用原生卡牌预览或 `CanPlay`，`CanPlayTargeting` 在目标有效时会再次调用 `CanPlay`。事件展示对普通选项尝试取遗物并捕获查找失败，逐选项复制事件变量。结构化事件观察也逐选项重建同一页的变量覆盖和模板匹配。[卡牌观察](../vendor/sts2-cli/src/Sts2Headless/AutoSpireObservation.cs) · [静态声明提取](../vendor/sts2-cli/src/Sts2Headless/AutoSpireStaticCatalog.cs) · [事件展示](../vendor/sts2-cli/src/Sts2Headless/Presentation/RunSimulator.EventState.cs) · [事件观察](../vendor/sts2-cli/src/Sts2Headless/AutoSpireNoncombat.cs)

固定 `ee61633` 紧凑帧的同进程 A/B 使用 .NET 9.0.20 arm64、种子 `projection-checks` 和三批各 100 次重复投影。两组改动分别实验，JSON 在各自样本中除逐次生成的 revision 外逐字节一致。

| 实验 | 样本 | 观察构建 B/帧 | 观察构建 µs/帧 |
| --- | --- | ---: | ---: |
| 只缓存 canonical 声明 | 铁甲战士对 `SHRINKER_BEETLE_WEAK`，20 个牌记录、3 个定义 | 400,608 → 349,963 | 351.37 → 288.55 |
| 只缓存 canonical 声明 | 铁甲战士商店，17 个牌记录 | 246,575 → 198,966 | 169.87 → 109.73 |
| 只复用帧内 Normal 预览和原生 `CanPlay` | 同一战斗，5 张手牌、1 名敌人，手牌 `CurrentTarget` 均为空 | 400,540 → 314,963 | 334.85 → 253.17 |

表中为构建阶段中位数。字段等价比较使用同一版本的语义基准。若合入 005 的读出修复，相应字段以修正后的结果作对照。帧内共享实验的计时未包含展示端存取共享结果的开销。独立事件探针在 .NET 9.0.20 上观察到原生 `BATTLEWORN_DUMMY` 首屏的 3 个选项键每次投影稳定触发 3 次 `ModelNotFoundException`。相同三键的查找合计约 36.6–39.0 µs／2,376 B，调用 `GetByIdOrNull` 时约 1.1 µs／912 B。事件页面准备及商店其余预览克隆尚未单独量化。完整局吞吐未测。

- [x] 每个 canonical 定义只提取一次经依赖校验的不可变字段描述，缓存作用域与原生定义及其有效配置一致。保留 canonical 与实例值的区分、已知和未知语义、字段类型、来源及实例引用。牌升级、附魔和变更牌区后验证实例值仍刷新。
- [x] 在单次决策内按卡实例、原生模式和实际目标共享 detached 预览。目标为空的 Normal、使用 `CurrentTarget` 的 Normal 和不同敌人的 MultiCreatureTargeting 仅在参数一致时复用。每张手牌的原生 `CanPlay` 在同一决策复用，按原生 `IsValidTarget` 核对目标，保留展示的星费用处理和合法动作参数顺序。用至少两个敌人及目标受修正的场景核对预览和合法域，覆盖不可出牌和无目标出牌。下一次决策用实际状态重新计算，保留 live `PreviewValue`、`EnchantedValue`、RNG、HP 和能量。
- [x] 普通非遗物选项的查找缺失走无异常分支，保留真实遗物选项的变量覆盖。每次决策最多准备一次当前页的变量覆盖及可见模板字段，各选项仍独立处理自身模板并绑定原有引用和命名空间。用真实遗物选项及多选项事件检查公开输出，覆盖同名页变量和选项变量、原生覆盖顺序、占位符格式、布尔 `false`、文本审计、隐藏变量排除、锁定选项和翻页后刷新。
- [x] 复用 `Observation.Checks public` 加定向样本，对照优化前后的完整与紧凑输出，核对字段值、顺序、可用性、实例引用、合法域及原生观察副作用。用 `Projection.Checks` 延伸固定决策样本，分开报告展示与观察构建的每帧分配和耗时，并核对重复声明提取、重复预览及普通选项的预期查找异常消失。按共同口径记录固定输入、预热、运行时和缓存状态，使用同一场景比较热路径分配与耗时。完整局吞吐需独立测量。 [公开观察检查](../docs/engine.md#原生检查) · [投影分配探针](../vendor/sts2-cli/tests/Projection.Checks/README.md)

### 战斗和商店实装对照

在包含 005 读出修复的源码快照上，以 `Projection.Checks` 的 Ironclad 种子 `projection-checks`、单怪 `SHRINKER_BEETLE_WEAK` 和普通商店测量。临时探针在同一进程中只切换 immutable canonical 声明缓存和帧内预览／`CanPlay` 复用，两侧除随机 revision 外完整 JSON 逐字节相同。游戏 build `24724944`、.NET `9.0.20` arm64，两侧各预热 25 帧并交替各跑三批 100 帧，禁用分层编译。表内为各阶段中位数，展示包含新建和保存帧缓存的开销。商店没有战斗帧缓存。

| 决策／发布模式 | 展示 B／帧 | 展示 µs／帧 | 观察构建 B／帧 | 观察构建 µs／帧 |
| --- | ---: | ---: | ---: | ---: |
| 战斗／完整 | 195,248 → 196,528 | 190.74 → 189.19 | 390,757 → 239,720 | 340.67 → 167.08 |
| 战斗／policy | 190,426 → 191,742 | 183.02 → 180.91 | 392,943 → 241,894 | 365.41 → 191.38 |
| 商店／完整 | 135,099 → 135,108 | 102.99 → 104.44 | 231,786 → 197,018 | 163.65 → 111.83 |
| 商店／policy | 126,546 → 126,540 | 75.97 → 73.11 | 234,531 → 199,806 | 173.53 → 120.35 |

`Observation.Checks public`、`combat_facts`、`combat_visibility`、`status_intent`、`smith` 通过。双 Nibbit 比较了每张手牌所有原生合法目标、无目标动作和不可出牌状态，并覆盖同一牌实例在不同目标、模式、附魔状态和牌区间的变化。SMITH 的实例参数刷新，canonical 参数保持稳定。缓存按实际 canonical CardModel 对象关联经过声明依赖校验的不可变描述，每次决策的 detached 预览只按卡对象、模式和目标对象复用，发布时释放帧缓存。对该固定战斗单帧单独计数，暖缓存下 canonical 声明提取 20 → 0 次、手牌原生预览 18 → 9 次、原生 `CanPlay` 15 → 5 次。 [帧缓存](../vendor/sts2-cli/src/Sts2Headless/CombatObservationProjection.cs) · [声明提取](../vendor/sts2-cli/src/Sts2Headless/AutoSpireStaticCatalog.cs) · [原生样本](../vendor/sts2-cli/tests/Observation.Checks/NativeCombatObservationChecks.cs)

### 事件和水晶球实装对照

展示和结构化投影共用按本地化模板身份缓存的只读页占位符。结构化投影为当前页准备一次变量覆盖和可见字段，再把它们绑定到各选项的引用。各选项独立处理原生标题、描述、遗物覆盖和可用性。 [事件投影](../vendor/sts2-cli/src/Sts2Headless/AutoSpireNoncombat.cs) · [兼容展示](../vendor/sts2-cli/src/Sts2Headless/Presentation/RunSimulator.EventState.cs)

`Observation.Checks public` 覆盖 Neow 的真实 Lost Coffer 遗物选项和 Battleworn Dummy 的三个普通选项。新增定向检查确认 Morphic Grove 的单人 `IsMultiplayer=false` 以布尔类型值 0 发布，原生文本选择对应分支，未引用该值的回避选项无此字段。Endless Conveyor 的同名 `Gold` 在页和选项分别绑定，碰撞样本按原生顺序采用事件变量并保留原始本地化参数。占位符检查覆盖格式、成员路径及转义的大括号，并排除隐藏变量。Slippery Bridge 的文本审计保留卡名而无数值，翻页后同标题选项的引用和耗血参数均刷新。复验已有中文 policy Wongos 实帧，三条锁定选项保留各自文本与价格，唯一命令是离开。 [公开观察检查](../vendor/sts2-cli/tests/Observation.Checks/NativePublicObservationChecks.cs) · [事件实帧验收](bridge-006.md)

用同一进程在 Endless Conveyor 固定父页切换每选项重建和当前复用实现，两侧除随机 revision 外完整 JSON 逐字节一致。沿用战斗样本的同一运行时、种子和预热、分批计时口径，各模式分别起进程。

| 发布模式 | 展示 B／帧 | 展示 µs／帧 | 观察构建 B／帧 | 观察构建 µs／帧 |
| --- | ---: | ---: | ---: | ---: |
| 完整 | 64,411 → 63,701 | 53.46 → 44.18 | 99,677 → 93,402 | 53.64 → 52.76 |
| policy | 59,777 → 59,067 | 37.67 → 34.64 | 101,317 → 95,042 | 58.81 → 60.02 |

另用两份引擎快照定向比较 Battleworn Dummy 和水晶球，分别预热 200 次，读取五批各 2,000 次的中位数。普通事件选项在原生展示中的预期查找异常从每帧 3 次降至 0 次，本轮官方观察检查同时验证现行路径为 0。Battleworn Dummy 的旧展示／当前展示为 27,662 → 61,374 B、44.70 → 16.97 µs。其结构化选项和合法域构建为 48,875 → 28,265 B、22.77 → 11.64 µs。历史快照之间带有事件读出修复，等价对照见上表。

水晶球 PAYMENT_PLAN 的局部选项和棋盘构建为 695,648 → 591,864 B、156.51 → 133.81 µs。两侧 242 条选项、194 个合法命令、121 格的坐标与遮蔽在规范化引用后逐字节相同。这些数字覆盖固定决策的构造。部分公开图案的保真仍由 006 跟踪，完整上线吞吐待独立测量。 [水晶球性能验收](bridge-008.md) · [图案遮罩边界](bridge-006.md)

固定原版的 `MultiAttackIntent.GetTotalDamage` 会再算一次已知的每击伤害与次数。稳定战斗构造意图时，当前发布器对这个确切原生类型复用同次读数，保留普通单击、死亡攻击及其他类型的实际取值路径。Gremlin Merc 原生 7×2=14，加上 Strength 和 Vulnerable 后为 13×2=26。对同一输入的 5,000 次暖测，局部读数从 26.66 µs／12,640 B 降至 13.89 µs／6,320 B，不含整帧构建和推理。[原生来源与定向对照](../specs/scene-action-schema-20261117/native-audit/intent-readout/README.md)
