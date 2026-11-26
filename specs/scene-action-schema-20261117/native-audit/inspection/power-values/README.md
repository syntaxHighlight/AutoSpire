# 持有能力的徽标和提示参数

Steam build `24724944` 的两个 Panache 实例可以都显示徽标 5，同时提示分别显示 10 和 14 点伤害。旧观察只发布两份相同的倒计数。Gremlin Merc 的 Thievery 则暴露方向相反的问题。旧观察除了每次偷金的标称值，还发布了原生能力内部保存的该实例历史累计偷金。 [固定原版来源](../../README.md) · [桥接实现](../../../../../vendor/sts2-cli/src/Sts2Headless/AutoSpirePowerValues.cs)

## 原生入口

`NPower.RefreshAmount` 只为 `PowerStackType.Counter` 显示 `PowerModel.DisplayAmount`。`NPower.OnHovered` 和战斗状态变化后的提示刷新都读取持有实例的 `PowerModel.HoverTips`。可见实例在本地分支选择实际存在的 `.smartDescription`，传入 `Amount`、所有者等上下文以及这个实例的 `DynamicVars`。远端提示需要非本地施加者及已存在的 `.remoteDescription`。无智能提示时基础描述只接受 `Amount` 和图标前缀。定义资料或普通 CLI 兼容描述里的静态 `.description` 不能替代该实例的智能提示。

本次使用既有 PCK 逐文件校验过的英中 `powers.json`，没有再读大包。两文件的 SHA-256 分别为 `b1a28215670efc6d427f198a0ef4e58df248c37e9c2893fc3ed9cf3c15cc8f5b` 和 `059f3b410e11296b6998532d78049b20e8b0027c68e80f41bb20bcd7ee691b3c`。从固定 DLL 枚举了 PowerModel 继承族的 `get_DisplayAmount` 与 `get_StackType`，将实际覆盖、枚举返回值和两种智能提示逐项比对。

| 实例类型 | 徽标 | 智能提示里的 `Amount` |
| --- | --- | --- |
| Automation、Orbit | 剩余抽牌数、剩余耗能数 | 满足条件得到的能量 |
| Cacophony、Panache | 剩余抽牌数、剩余打牌数 | 满足条件造成的伤害 |
| Feral、Hardened Shell | 剩余返牌次数、剩余伤害余量 | 每回合返牌次数、失血上限 |
| Pale Blue Dot、Sloth、Tender | 剩余攻击数、已打出的牌数、已打出的牌数 | 下一回合额外抽牌数、当回合打牌上限、每张牌的力量与敏捷减值 |
| Reattach、Ringing、Smoggy | 无数字 | 复活 HP、打牌上限、技能牌上限 |

英文 Feral 的 `plural` 在单数只用序数措辞，中文直接显示数值。Automation 和 Orbit 以能量图标数量表达数值。Monologue、Slow、Withering Presence 以及 Tag Team 的已审主提示均没有独立实例 `Amount` 读数。Slow 的 `SlowAmount` 控制分支，具体百分比由 `DisplayAmount` 表达。Shrink 的无限分支为 Single，负数是内部哨兵，原提示只显示持续条件。有限分支的回合数沿用原有徽标。

`ThieveryPower.CanonicalVars` 仅声明 `GoldVar(0)`。`Steal` 在玩家支付实际可偷金额后将它累加到实例变量。Gremlin Merc 的三种普通招式在执行攻击后调用 `Steal`。玩家可见当前总金，也可从此前的公开变动计算历史差额。活体敌人的徽标和主提示只显示每次偷金的 `Amount`，其当前攻击意图也不给累计值。普通 CLI 兼容镜像有名字、静态描述、徽标金额。早期普通和紧凑发布的累计值来自同一个 `autospire.effects[].stats`。 [Gremlin Merc 的公开对白](../../talk-disclosures/cases.tsv)

## 所有持有实例的动态变量

从固定 DLL 的 `ModelDb.AllPowers` 创建 283 个具体类型的可变实例并读取原生 `DynamicVars`。37 个实例有字段，共 43 个，与 IL 中 43 个构造指令按所属类型逐项对齐。IL 检出能力方法中 30 处值写入。能力类型之外只有 Monologue 卡牌实际访问该 getter，并在应用能力之前写入主提示所用的 `StrengthPower`。没有找到写入本审核字段预览槽的独立玩法入口。表中任何未来字段、值或分支需要自己的公开来源。 [逐字段结论](fields.tsv) · [IL 探针](Program.cs) · [求差、模板与来源校验](verify.mjs)

固定英中目录对这 37 个实例均有实际智能模板。Flanking 和 Knockdown 的 `Applier` 只在真正选中远端模板时公开。Barricade 的 `ApplierName.StringValue` 只选分支，显示的是所有者或第二人称。Shrink 同名字段的非空分支确实把该字符串写进提示。Nightmare 的复制牌标题在实际提示中显示，保留原生升级后缀，以当前语言还原标题。Vital Spark 的主提示写死 Tainted，附加的实际 Tainted 提示直接给出标题。其余附加提示的 Block、能量、Frost、Wither 等入口分别解释这些机制或显示附加被引用对象的牌面，不能添补持有能力的其它内部变量。

Plain 数值只接受精确整数。能量图标和 Toric Toughness 的 `diff()` 读原生预览值，只有预览与基数同为同一个整数时才把该基数写成 `instance_base`。百分比格式器先从基数算百分比，再以 `Convert.ToInt32` 舍入，因此仅保留可从整数百分比精确反解的原系数。Weak 两种提示明示 25% 的基础削减，保留确实等于 0.75 的系数，目标修正另属结算。Hailstorm 公开需要一个 Frost 的存在条件，仅保留 1。Slow 与 Withering Presence 从徽标出发，仅保留与显示值或其已证逆变换精确相等的值。Tangled 的内部 Energy 变量未参与当前费用或提示，提示的能量图标读取 `Amount`，因此不给另一条实例数值。

复算时用固定 DLL 执行 `PowerValueSites` 获取 TSV，再运行 `power_values` 原生检查并设置 `AUTOSPIRE_POWER_VALUES_INDEX` 保存物化清单。无需游戏流程遍历。将这两份输出传给 `node verify.mjs <物化 JSON> <IL TSV> <fork 根目录>`。校验器固定两个语言文件哈希，并核对逐字段分母、声明类型、写入数量及主提示、远端和独立入口对应关系。

## 发布与定向复验

新发布保留原徽标字段。表中十二类使用已有实例参数结构，以已知 `sts2.power_tooltip / System.Int32 / Amount` 表达同一条可见能力记录的提示值，scope 为 `instance`。新生产者使用 `autospire.power_values_source = native_power_tooltip_v2`。其它确证变量沿用 `sts2.dynamic_vars`、原 CLR 类型和 `instance_base`。先前的 `native_power_tooltip_v1` 仅证明十二类提示 Amount 和 Thievery 的排除。 [发布入口](../../../../../vendor/sts2-cli/src/Sts2Headless/AutoSpireObservation.cs)

以 `power_values` 运行原生专测。在固定部件上开一场 Gremlin Merc，原生提交普通 Panache 与升级 Panache。两次正常敌方回合将玩家金钱 57 降至 17，能力内部累计 40 而提示一直显示 20。两份 Panache 徽标都回到 5，实例提示仍为 10 和 14。另在同场以原生 PowerCmd 建立徽标无数字的 Smoggy、带内部文字选择器的 Barricade、显示格挡预览的 Toric Toughness、从徽标取得计数的 Withering Presence，以及提示中列出升级牌名的 Nightmare。复读普通和紧凑观察，再单独变更 Toric 预览，确认预览与基数不同时没有发表原基数。原生检查使用固定英文文本和原生格式化器。中文模板依据既有 PCK 校验比对。 [定向检查](../../../../../vendor/sts2-cli/tests/Observation.Checks/NativePowerValueChecks.cs)
