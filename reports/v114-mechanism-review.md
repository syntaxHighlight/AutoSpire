# v0.114.0 公开效果审核

[batch-004](../issues/batch-004.md) 对照 [batch-001 清单](v114-native-inventory-20261212.md)、[字段证据](v114-public-fields-20261212.md)与 [V4](../specs/training-vocabulary-effects-20261212.md)。[审核资料](../data/static/v114-mechanisms.json)记录游戏和适配器摘要、离线构建目录名及各定义的审核状态、规则入口和有序效果。[发布入口](../src/autospire/engine/mechanism_review.py)核对游戏与适配器身份，仅返回已确认的效果。未调用外部提取服务。

## 增量审核

当前训练目录共 1,761 个身份。411 个身份有审核记录，其中 88 个在本范围内完成审核、323 个部分审核。410 个身份发布共 484 条效果，Wound 保留已审空集。以下首轮取证和统计保留当时的分母。

本轮对照 [候选清单生成器](../src/autospire/engine/mechanism_plan.py) 所定位的注册函数、版本分支、辅助函数、公开模板和形态键，从 299 张未审候选中补入 116 张，含 20 张无旧审核 ID 的卡牌。新增 139 条有序效果，26 张完成当前范围审核，90 张保留部分审核。核对时以 `is_v0111` 的实际定义为准，它在 0.114 仍为真。Fool 的 `var_by` 则取 0.114 对应的参数对。

- Wah Cho Ki 按当前顺序绑定伤害、格挡、抽牌。Fight Me 区分己方 StrengthPower 与敌方 EnemyStrength。Putrefy 的虚弱和易伤共用 Power。
- Shroud 将 Block 用于施加能力。The Star 施加下一回合能量和抽牌能力。Neurosurge 和 The Sun 另追到 `cards/draw_then.rs` 的抽牌后续行。
- 多段伤害仅发布可确认的伤害类型和单段参数，不将次数乘进数值。Sunder 的击杀回能、The Hanged Man 的存活条件以及箭牌射击成功后的条件伤害均未作为无条件效果发布。未审记录不能用作负例。

[后续提取与验证](rollout-and-mechanisms-20261212.md#如何启动提取) 以 183 张剩余候选为起点，另有 196 张需补证据、288 张部分审核卡可复核。未向外部服务发送数据。

## 首轮范围与取证

旧表没有逐项公开参数绑定，历史摘录摘要也无法证明当前实现等价。因此全量比较首项清单与旧审核 ID，再对能从当前规则和公开模板交叉确认的直接效果做增量审核。检查单体及全体伤害、格挡、施加能力、抽牌、资源等直接操作。每张卡按原生处理顺序记录，忽略尚未确认的操作。暂不把后续触发、次数公式、持续时间、伤害修正及随机结果解释成完整结算程序。

取证根为 `vendor/spire-sim/target/campaign-build/<build>/`，使用常规构建已展开的文件。每条 `rule` 由 `crates/` 下相对路径与函数名组成。共享处理函数可按卡牌 ID 回查注册点，例如 `sts2-content/src/cards/fool/mod.rs` 中的 DefendFool 和 Temperance 均注册到 `basic::play_block`。核对处理函数的目标、调用顺序与参数来源。按定义 ID 从 `versions/<game>.<adapter>.public-cards.json` 的 cards 各形态或同前缀 public-items.json 的 items 定位 stats。卡牌另核对 [forms.values](../vendor/spire-sim/versions/ddceb87905b6096deb7be975922e24a53992453675df26df545b1c46b1826c5d.cards.json)，能力对象核对 actors.powers。参数键只表示公开读数的来源，实例缺值时保持未知，不能用规则常量、隐藏状态或未来结果回填。

对照 [旧审核结果](../data/static/reviewed-mechanism-tags-24724944.json)和 [旧中文本地化](../vendor/sts2-cli/localization_zhs/)。295 个审核记录中 261 个有旧审核 ID，34 个为新增卡牌。按去掉种类前缀的 ID 加 `.description` 可查到 227 张卡、29 种药水、4 件遗物的旧中文说明。旧标签及翻译只用于找差异。逐项对照旧正例时，Offering 的失去生命与旧伤害标签冲突，见下表。

## 覆盖

以首项清单的 1,535 个 ID 为分母。已审核只涵盖本次直接效果范围，部分审核仍有未判读的效果或条件。未收录的定义统一为未审核，不能据此训练负例。

| 类别 | 原生清单 | 有旧审核 ID | 已审核 | 部分审核 | 未审核 |
|---|---:|---:|---:|---:|---:|
| CARD | 718 | 596 | 33 | 229 | 456 |
| POTION | 63 | 60 | 25 | 4 | 34 |
| RELIC | 166 | 158 | 4 | 0 | 162 |
| POWER | 321 | 282 | 0 | 0 | 321 |
| MONSTER | 107 | 107 | 0 | 0 | 107 |
| EVENT | 70 | 65 | 0 | 0 | 70 |
| CHARACTER | 6 | 0 | 0 | 0 | 6 |
| ACT | 4 | 0 | 0 | 0 | 4 |
| ENCOUNTER | 80 | 0 | 0 | 0 | 80 |

公开物品模板另有 150 件遗物和 6 种药水未见于上述池，全部未审核。角色、章节和遭遇仅列身份。能力作为被施加的对象不等于其自身被动效果已审。敌方招式未作为公开效果。待补抽查的重点是新增卡的条件和计数、能力被动、物品触发、事件选项与公开意图。

共 345 条效果，包括伤害 138、施加能力 103、格挡 64、抽牌 25、能量 7、失去生命 4，以及治疗、召唤、增加生命上限、星辰各 1。294 个定义有正例，另 1 个已审空集。

## V4 反例与复核

| 输入 | 判定和可观察结果 |
|---|---|
| CARD.UPROOT | 未审。arrows.rs 的 play_uproot 依赖 dislodge_until_free 结果。不能预设施加易伤，发布映射中无该键。 |
| CARD.GO_FOR_THE_EYES | 部分审核。保留伤害，省略依赖攻击意图的虚弱，未从内部 intent 推算分支。 |
| CARD.WOUND | 已审核。play_wound 无直接操作，公开牌面含 Unplayable，返回空列表。 |
| CARD.DEFEND_FOOL | 新增。play_block 读取当前格挡，基础和升级形态分别公开 Block 5 和 8。 |
| CARD.BASH | play_bash 先伤害再施加易伤，分别绑定 Damage 与 VulnerablePower。两形态读数从 8、2 变为 10、3，绑定不变。 |
| CARD.THE_EMPEROR | 同名纯数值变化。play_the_emperor 的 var_by 在 v0.114 分支把基础和升级值从 7、9 改为 3、4，保持打出时给自身能量，使用 Energy。此对照仅限模拟器分支，未证明与 24724944 的跨版差异。 |
| RELIC.PANTOGRAPH | [同名改触发](../vendor/spire-sim/campaign/patches/value_boundaries/sts2-content/src/relics/uncommon.rs.patch)。重审后只保留持有者存活且为 Boss 战时的战前 Heal，排除进入房间监听。五轮书计数改为取模，原重置假设不沿用。 |
| CARD.OFFERING | 旧标签含 deal_damage。play_offering 调用 self_hp_loss，中文说明和 HpLoss 也支持失去生命。按顺序发布失去生命、获得能量、抽牌。 |

在仓库根运行 `.venv/bin/pytest tests/autospire/test_mechanism_review.py tests/autospire/test_catalog.py -q`，本次 10 项通过，旧 C# 运行时测试默认跳过。规则入口与公开模板核对测试需要本次离线构建目录，缺失时单独跳过。检查覆盖规则入口存在和全部参数键，语义判断仍依赖本次审读，未跑实局或验证原版 UI。

## 最终发布分母

[编译时补充](v114-native-inventory-20261212.md#编译时补充)后共有 1,761 个身份。295 项已审或部分已审，另有 1,466 项没有审核结论。按当前定义计，未审核卡牌 466、药水 40、遗物 312、能力 333、怪物及召唤物 121、事件 75。遭遇 80、附魔 24、角色 6、充能球 5 和章节 4 也未独立审核。包含通用项、别名和纯身份，不能把 1,466 当成下一轮 LLM 提取量。建议先补卡牌部分审核中的触发和次数，再评估能力及遗物的持续效果。只提交规则和公开参数无法直接确认且值得建模的项。
