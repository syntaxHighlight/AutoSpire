# 稳定战斗中的怪物意图

本文中的 `src/schema/` 和 `tests/schema/` 指向历史实现与用例，可从退役前的提交定位。 [历史证据与提交](../../../../reports/rebuild-evidence.md#node-诊断与历史用例)

固定 Steam build `24724944`，单人常规局，无运行 modifiers。发现并修复两处差异。Shrinker Beetle 的内部强减益枚举曾泄漏为不同的公开类别，它和普通减益的原生显示相同。Gas Bomb 的死亡打击原生显示伤害，CLI 已保留该数字，原 schema 投影曾将它标为不适用。 [原版程序集与位置](sources.tsv) · [遭遇池](../run-generation/members.tsv)

## 原版显示和查阅入口

`Creature.PrepareForNextTurn` 通过怪物状态机确定 `MonsterModel.NextMove`。`MonsterModel.SetMoveImmediate` 可在原生效果改变当前动作时刷新。`NCreature.RefreshIntents` 读取这步的 `MoveState.Intents`，用当前顺序生成对应的 `NIntent` 控件。`NIntent.UpdateVisuals` 以 `GetAnimation` 选择实际图标动画，以 `GetTexture` 获得粒子和 hover 资源，只为 `AttackIntent` 及 `StatusIntent` 读取数字标签。战斗状态变化时刷新未冻结的控件，因此公开伤害可随状态改变。

图标的 `NIntent.OnHovered` 在 `HasIntentTip` 时调用 `GetHoverTip`。怪物主体与血条也能显示 `Creature.HoverTips`，它在战斗中按意图顺序加入允许 hover 的提示，再加入原生效果提示。`NCreature.OnFocus` 在目标选择模式跳过普通 hover，`ShowHoverTips` 在 `Hand.InCardPlay` 时也会阻止显示。稳定战斗操作视图可免费查阅，鼠标、手牌选目标和叠层的短时遮挡各有自己的入口条件。

| 意图族 | 图标、标签和 hover | 当前 CLI 与 schema |
| --- | --- | --- |
| `SingleAttackIntent`、`MultiAttackIntent` | `GetSingleDamage` 根据实际本地玩家调用原生伤害修正。单击显示伤害，多击显示每击伤害和次数。普通攻击图标分档使用总伤害。 | 读取同一当前意图。多击发布每击、次数和总伤害。单击发布伤害，schema 据此表示一次命中。读数是意图提示，实际扣血另由执行结算。 |
| `DeathBlowIntent` | 继承 `SingleAttackIntent`，使用独立死亡打击图标和 `DEATH_BLOW.description`，保留单击伤害。 | CLI 保留 `DeathBlow` 和伤害。schema 原先只处理 `Attack` 的数值，现对 `DeathBlow` 同样读出每击伤害和次数。只在源实际发布时保留单列总伤害。 |
| `DebuffIntent` | `strong` 决定内部 `IntentType`，两值均走 `DEBUFF` 标题、正文、贴图、动画及空数字标签。英中资源虽有 `DEBUFF_STRONG` 文案，当前这个原生类并未选用。 | 现统一发布 `Debuff`，旧帧的 `DebuffStrong` 也投影为 `Debuff`。Soul Nexus 同时显示的另一个攻击图标仍保留。 |
| `StatusIntent` | 图标旁显示原生 `CardCount`，hover 再显示同一数量。 | CLI `card_count` 投影为 `status_card_count`。其他普通意图无需推断效果量，比如 `Heal`、`Defend`、`Buff` 和 `Summon`。 |
| `HiddenIntent`、`UnknownIntent` | Hidden 无 tooltip，`SpritePath=null`，但 `IntentAnimData` 为 `hidden` 绑定专用单帧 `intent_hidden`，不能从 `SpritePath` 判定它透明。Unknown 有独立问号动画及 Unknown 提示。 | 两者未合并。索引没有找到 `UnknownIntent` 的直接构造点。Hidden 的 10 个直接构造点含终章对白布景 Architect，其余为测试、调试或废弃模型，当前未证明它能出现在范围内的普通战斗决策。 |

`NCreature.PerformIntent` 冻结即将执行的意图图标，播放动画并隐藏容器。`AnimHideIntent` 的其它直接运行时调用来自死亡、战斗结束、Game Over 和 Reattach 的群体离场表现。`NCombatUi._Input` 的 `debug_hide_intents` 会改变图标 holder 的透明度，`OnHovered` 与主体 hover 的构造条件没有读取这个调试开关。未在原版命名类型、遗物注册或 PCK 目录找到 `RunicDome`。这些路径没有证明常规局中存在一个相当于 Runic Dome 的持续全局屏蔽，叠层几何遮挡及用户设备上的交互可达性仍单独待核。

## 局内反例与验收

- **Shrinker Beetle** 在 Overgrowth 普通弱遭遇使用 `SHRINKER_MOVE`，`new DebuffIntent(true)` 是原生第一步。Soul Nexus 的 `DRAIN_LIFE_MOVE` 是第二个明确 `true`，与攻击并列。原生 `intent_debuff` 检查了实际强减益模型与普通减益的标签、动画、hover 键相等。修复后旧兼容镜像与 v4 均发布 `{"type":"Debuff"}`。 [CLI 投影](../../../../vendor/sts2-cli/src/Sts2Headless/Presentation/RunSimulator.CombatState.cs) · [遭遇池](../run-generation/members.tsv)
- **Gas Bomb** 在 Underdocks 常规遭遇 `LIVING_FOG_NORMAL` 中由 Living Fog 的第二步 `BLOAT_MOVE` 召出。第三次进入玩家行动阶段时，Gas Bomb 自己的原生意图是 `DeathBlow`，`FORMAT_DAMAGE_SINGLE` 数字标签及 `DEATH_BLOW.description` 的 `Damage` 均为 8（A0）。CLI 的两份镜像均为 `{"type":"DeathBlow","damage":8}`，schema 回归确认为 8 点、1 次。Waterfall Giant 的 `EXPLODE_MOVE` 是另一个原生 `DeathBlowIntent` 来源。 [原生检查](../../../../vendor/sts2-cli/tests/Observation.Checks/NativeIntentReadoutChecks.cs) · schema 检查（`tests/schema/intent-readout.mjs`）

CLI 目前从怪物的当前意图直接构造语义行，v4 镜像复用这些行。`Intent` 的可辨类别、数字与顺序已经有字段。`buildInspections` 仍未从生产者取得意图 hover 本身，当前没有 `subject.kind=intent` 的独立本地化查阅记录，也没有逐图标可点击状态。上面的原生检查核对本地化键和实际变量，未启动图形客户端验证像素、窗口遮蔽或手牌选择叠层。 [v4 敌方镜像](../../../../vendor/sts2-cli/src/Sts2Headless/AutoSpireObservation.cs) · schema 投影（`src/schema/cli-observation.mjs`）

## 单次公开投影复用每击伤害

`AttackIntent.GetSingleDamage` 读取当前伤害委托，按本地玩家和攻击者调用原生 `Hook.ModifyDamage`，以 `ValueProp.Move`、无卡牌来源的这条意图预览路径执行可加、可乘及上限修饰。每次调用为三类修饰各遍历一遍当前监听器。固定原版仅有 `SingleAttackIntent`、`MultiAttackIntent`、`DeathBlowIntent` 三种具体攻击。单击和死亡打击的总伤害读数直接返回每击，后者继承前者。多击的 `GetTotalDamage` 在 `06001699` 又调用一次 `GetSingleDamage`，重新读取 `Repeats` 后以 IL `mul` 得总量。

复核了 38 个原生具体伤害修饰，以及 Weak、Vulnerable 调用的 Paper Krane、Paper Phrog、Cruelty 和 Debilitate 修饰。固定的敌方意图参数下读数不消耗资源或 RNG，也不运行执行后的伤害事件。初始化模型内部数据的首个原生读取仍保留。54 处多击构造中，30 处直接给常量、23 处调用常量或按进阶取值的 getter、1 处装入 Test Subject 读取当前 Multi Claw 次数的委托。其次数为 3 加当前已累积追加次数。其它四处动态伤害委托来自 Gas Bomb、The Forgotten、Waterfall Giant，读取进阶、当前能力或已保存的当前伤害标量。

在一个稳定决策内，真 `MultiAttackIntent` 由一次原生每击读数和一次次数读数计算 `unchecked(damage * hits)`。未知派生的虚方法仍照原定义调用。本次没有跨决策或跨命中缓存。也移除了原生 `CombatState.PlayerCreatures` 已返回列表之后的第二次拷贝。v4 继续复用同批次旧镜像的意图行。 [实际改动](../../../../vendor/sts2-cli/src/Sts2Headless/Presentation/RunSimulator.CombatState.cs) · [构造、方法与修饰索引](attack-reuse.tsv)

在固定英中文本和 15 个具体类型中，当前用户可辨的动态参数仅是攻击 `Damage`、`Repeat` 和状态数量 `CardCount`。`IsMultiplayer` 在本范围固定为 false，原版多人的“所有人”属于另一配置。总伤害是两项显示数字的原生乘积，通常还用于选择普通攻击图标档位。意图数字不计格挡或执行触发。54 个多击位置中直接常数及所有进阶取值最少为 2，Test Subject 的累计次数由 3 起步。旧数值字段足以表达这些实际次数。

在同一个定向检查中，Living Fog 单击 8、后续实际召唤的 Gas Bomb 死亡打击 8、Gremlin Merc 多击 7×2 都与原生数字标签、提示变量和两处发布镜像相符。给 Gremlin Merc 原生力量 2、玩家易伤 1 后，下一次投影刷新为 13×2，原生总量 26。arm64 macOS 27.2.1 / .NET 9.0.20 Release，对相同修饰下的 Gremlin Merc 暖测各 5,000 次，旧调用 26.66 µs 和 12,640 B，每击复用后 13.89 µs 和 6,320 B。计数只覆盖一次多击意图的局部读数。列表复制、页面组装、IPC 与推理未计入。用 `AUTOSPIRE_MEASURE_INTENT=1` 运行 `Observation.Checks <fork> intent_death_blow` 可复验。 [定向样本与测量代码](../../../../vendor/sts2-cli/tests/Observation.Checks/NativeIntentReadoutChecks.cs)

## 当步悬停正文

固定程序集只有一个 `AbstractIntent.GetHoverTip` 实现及两个战斗调用点，分别为图标 `NIntent.OnHovered` 和对象 `Creature.HoverTips`。`AbstractIntent` 由具体 `IntentPrefix` 取标题和正文。只有 `AttackIntent` 与 `StatusIntent` 重写正文变量。`HiddenIntent` 是唯一重写 `HasIntentTip` 的类别，固定返回 false。`StunIntent.GetStaticHoverTip` 的唯一调用点是 Whistle 卡牌额外提示；战斗图标本身走通用 `STUN`。索引的 25 条记录覆盖全部具体前缀、相关覆盖与三个实际调用点。 [原生方法和调用点](hover.tsv)

稳定单人本地 `combat_play` 只给 `autospire.enemies[].intents[].hover_tip` 加可见标题、格式化正文，或为明确禁止原生提示的意图给 `state: none`。同怪多个图标按实际 `NextMove.Intents` 顺序分别归属。场景叠层、未知派生及缺失格式化证据时留空。旧顶层和 `autospire.state` 的意图镜像沿用数值与顺序。采集范围为稳定决策可查的当前图标文本，图像粒子、瞬时几何遮挡、联机和调试隐藏配置未验收。 [发布实现](../../../../vendor/sts2-cli/src/Sts2Headless/AutoSpireIntentTips.cs) · [数值与提示绑定](../../../../vendor/sts2-cli/src/Sts2Headless/CombatObservationProjection.cs)

攻击与状态牌提示在同一次数字采集后组装。生产代码沿用 `LocManager.LoadLocFormatters` 注册到 `Smart.Default` 的原版格式化器和语言选择。每个格式化线程最多保存六个按原文标识的已解析模板，覆盖 `ATTACK`、`DEATH_BLOW` 和 `STATUS` 的固定英中文本。SmartFormat 的分支拆分缓存跟随模板。每次传入新的布尔和十进制格式变量。静态标题与正文直接读取同一原始语言文本。

中英文样本收录 Shrinker Beetle 普通减益正文、Gremlin Merc 多击、Mecha Knight 同一敌人有顺序的攻击和 4 状态牌、Living Fog 单击和 Gas Bomb 死亡打击。v5 采集脚本核对顶层数值摘要及 `get_state` 回读。原生定向验收比较直接 `GetHoverTip` 的英文本，另用合成图标覆盖无提示、未知类型和叠层路径。Gremlin Merc 在玩家易伤和怪物力量修饰后的决策只读取一次原生攻击数值，实际跟踪的 `DamageCalc` 调用数与单次 `GetSingleDamage` 相等。 [采集脚本](capture-hover.mjs) · [原生定向验收](../../../../vendor/sts2-cli/tests/Observation.Checks/NativeIntentReadoutChecks.cs)

样本生产者 SHA-256 为 `899324e806b6a2966e0d8bb009d8ff75455ee15a393a63d0fe0315417e1f9108`。同一原生 Gremlin Merc 13×2，格式化热身后各测 5,000 次。通过原版字符串接口逐条解析用时 14.98 µs、分配 60,985 B，复用模板用时 5.30 µs、分配 1,970 B。两组正文完全相同，计数只覆盖提示读出，未含攻击数值计算、结构化行组装或 IPC。按 CLI 的 System.Text.Json 默认转义计算序列化增量，五个样本分别为英普通 126–326 B、中紧凑 187–455 B。每行由三个镜像改为一个权威字段时，英普通省去两份，紧凑省去一份。

## 可复查来源

[生成器](Program.cs) 读取原版 DLL 的全部托管方法和嵌套类型，仅输出 15 种具体意图类、421 处直接构造、53 处选定入口引用，以及 31 条相关怪物引用，包括遭遇池枚举、实例化、召唤和旧存档回退。表中的 `strong=true` 使用 IL 栈上紧邻构造器的直接常量。`sources.tsv` 记录完整签名、元数据 token 和 IL 偏移。用 [IntentIndex.csproj](IntentIndex.csproj) 构建并传入 `-p:CecilDll=/path/to/Mono.Cecil.dll`，再以原版 DLL 路径作为唯一参数运行即可复算。

追加 `--attack-reuse` 输出 [复用相关 IL 索引](attack-reuse.tsv)，包括 9 个关键原生方法、38 个伤害修饰、54 个多击构造和 4 个动态伤害构造。生成器从固定程序集身份读取，参数附近指令与相应 getter、委托和虚方法一起核对。

追加 `--hover` 输出 [悬停 IL 索引](hover.tsv)，扫描所有解析到的正式调用位置和意图类提示方法。用已有原版 `SmartFormat.dll` 格式化，样本使用的该依赖 SHA-256 为 `6220cde1dafffde5c51a4e23db4bb16e8ec620ef52bac51c0ad5f48c4769f168`。

从已核实的 PCK 目录摘要取以下四个文件，共读取 8,147 字节且各自通过目录 MD5。中英文意图表与 fork 对应文件逐字节一致。仅核对了隐藏意图的图像资源路径与帧绑定。 [原版资源身份](../README.md)

| PCK 路径 | 字节 | 目录 MD5 |
| --- | ---: | --- |
| `scenes/combat/intent.tscn` | 2,819 | `d89fd9591bb42e0e7d179fb47a34b7bd` |
| `scenes/combat/creature.tscn` | 1,514 | `ba1902a5215922dfc9121f5112a87f98` |
| `localization/eng/intents.json` | 1,930 | `6de005173489e08e1e391a529e907c20` |
| `localization/zhs/intents.json` | 1,884 | `ddd6887e6399b8be2ac3552d877270c4` |
