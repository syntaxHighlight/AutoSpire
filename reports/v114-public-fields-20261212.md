# v0.114.0 公开字段与机制证据

[batch-001](../issues/batch-001.md) 1b · 2026-12-12 · [发布约束](../docs/adr/0012-rust-training-batches.md)

六角色共用一套观察生产路径。可以先采用原生定义、公开牌面、计数与预览。机制审核应逐条判断触发、对象和参数绑定。旧标签不足以证明同名规则没变。以下为源码与版本清单核对，未统计实局可达率，未验证每一项与原版 UI 一致。

## 取证位置

[Campaign](../vendor/spire-sim/campaign/src/lib.rs#L165) 固定 `V0_114_0`。[版本清单](../vendor/spire-sim/versions/ddceb87905b6096deb7be975922e24a53992453675df26df545b1c46b1826c5d.json) 给出程序集 SHA-256 与反编译文件摘要。[catalogs](../vendor/spire-sim/spire_native/src/sim/mod.rs#L332) 绑定同一程序集、后缀 `acd8967f…` 的 public-cards、public-items、public-events。下表路径相对 [C = campaign/src](../vendor/spire-sim/campaign/src) 和 [S = spire_native/src/sim](../vendor/spire-sim/spire_native/src/sim)。行号指向生产函数或分支。

[C/training.rs](../vendor/spire-sim/campaign/src/training.rs) 组装内部包。[S/engine.rs](../vendor/spire-sim/spire_native/src/sim/engine.rs#L422) 再投影为公开观察和合法候选。只消费投影后的事实。终局只有阶段、结果和空候选时，不补造实体。缓存命中时内部包可省略同版地图或牌组。下表列的是字段族、样例取值及有效条件，开放参数名和枚举全集需随版本资料冻结。

## 场景观察与动作域

| 来源与实体 | 定义、枚举及参数 | 公开条件与限制 |
|---|---|---|
| C/actors_public.rs:12 玩家 | `character` 为去掉 `CHARACTER.` 的角色名。整数 `ascension/act/floor/hp/max_hp/block/gold/capacity/free_travel`，其中 capacity 是药水槽 | 战斗才有 `energy/max_energy/stars/round/lost_hp_this_turn` 及按回合或战斗统计的出牌、结算、抽弃、受伤等计数。注意 started 和 finished 不同。槽数大于零或 FOOL 才发布 `arrow_capacity/available_arrows` |
| C/actors_public.rs:216 敌人与召唤物 | `MONSTER.*`、`hp/max_hp/block`、`known`，敌人另有位置和本回合受击计数 | `hp_display` 取 Normal、InfiniteWithNumbers、InfiniteWithoutNumbers。最后一种血量字段为空。按当步公开实体读取 |
| C/actors_public.rs:261 意图 | `owner_ref` 绑定生物，`intent` 为 Attack、DeathBlow、Heal、Stun 等枚举 | 同一生物可有多项。前两类在 effective_intent_of 有结果时给 `damage/hits/total_damage`，总量为乘积。复生、幻象、眩晕有专门显示分支。禁止反推招式 ID |
| C/actors_public.rs:80,185 能力与充能球 | 能力 `POWER.*`、有符号 `stacks`、`stats`、条件字段 `counter/used/facing/count/remaining`。球 `ORB.*_ORB`、位置及 `stats.passive/evoke`，球槽 `orb_slots.capacity` | 按 owner_ref 绑定。AMBERGRIS 映射 EXTRA_TURN_POWER。ORBIT 计数为 4 减内部计数模 4 的余数，不能统一用层数代替。球数值取当前修正值 |
| C/cards_public.rs:12,83 与 S/public_cards.rs:217,285 卡牌 | `CARD.*`、`card_type/rarity/target_type/keywords`、`upgrade_level/upgraded`、`cost/x_cost/star_cost/base_star_cost/stars_x`、`stats`，附魔与负面附着定义及数量 | 按等级是否大于零选择模板，再应用实例差量与 live 覆盖。保留 retain、exhaust_on_next_play、replay_count、melodies、rider_effect、有序 modifiers 及其有效期。费用与可执行性分别读取，缺失值不得默认为零 |
| S/public_cards.rs:430,466,480 牌区 | `zone` 为 deck、hand、draw_pile、discard_pile、exhaust_pile、play。pile_summary 给 count、complete、order_known | hand 和 play 有 position，其余按公开牌面排序。未出现的 play 与已发布 count=0 区分。其他选牌、奖励、商店牌面取 S/phase_entities.rs:17 |
| C/action_inputs.rs:147–291、C/cards_public.rs:185、S/public_cards.rs:363,439,499 逐目标公开读数 | `public_previews[]` 同条保留 target_refs、damage、可空 hits、scope=before_block、hit_scope=if_hit 或 guaranteed | 手牌和符合自动预览条件的抽弃牌。随机命中只给条件值，预览不完整时可缺整组。displayed_block 还受牌区、牌型和特例限制，enchantment_block 单列。不能把基础 Damage 广播给所有敌人 |
| C/items_public.rs 与 S/public_items.rs:28,153,212,228 遗物、药水 | `RELIC.*`、`POTION.*` 和 stats。持有遗物有 relic_status、counter_visible，战斗可有 flashes_this_combat、flashes_this_round、remaining、needs_*。药水有 slot 和 target_type | 只有可见时读 counter。WINGED_BOOTS 的 Rooms 显示剩余次数。奖励、宝箱和选项物品按 zone、ref 或 owner_ref 归属，不赋予持有状态 |
| C/map_public.rs:8 地图 | 节点 content_id 为地点种类枚举，floor 为行，col 为列，current、visited、quest_marker 为布尔值。map_edge 从父指向子 | 仅当幕已生成地图。boss 和 second_boss 有对应资料才发 `encounter=ENCOUNTER.*`。不能补全普通房、精英房或问号房内容 |
| S/phase_entities.rs:114–500 事件 | `EVENT.*`、page_key、event_option 的展示键与 enabled。displayed_variable 的 content_id 是变量名，owner_ref 指向事件或选项 | 模板命中的变量才发布。数字读 amount（含小数），名称解析成功读 names 中的定义。未解析名称可能无行。相同变量名配不同 names 必须保留两个不同定义 |
| S/phase_entities.rs:507–765 其他交互 | bundle.cards 为多张嵌套牌面。reward、shop_item 的 content_id 可为物品定义或 GoldReward、CardReward、MerchantCardRemovalEntry 等种类。gold、price 为数值，offers 指向所售或所奖牌面 | 按实际开放的奖励与商店读取。rest_option、reward_alternative 为选项枚举。水晶球有 remaining_steps、Small/Big 工具、格子 x/y。C/lib.rs:929 仅在 revealed 时给内容，已知 empty 有别于隐藏 |
| C/memory_public.rs 与 S/public_memory.rs:9 公开记忆 | history_probability、history_rule 的 scope、值与 known/applicable，previous_intent、known_draw_position 的 min_position/max_position/draw_order | 只读 public.memory 和 known_draw_before。内部 uid 转为当前牌引用后移除。公开相对顺序不能扩成完整抽牌序 |
| S/training_actions.rs:268,326,544 与 S/selection.rs:199 动作 | 合法候选的 verb、source_refs、target_refs。缓冲选择另有 source、operation、destination、min_total/max_total、selected_count/selected_refs、remaining_required、repetition_allowed、can_skip/can_finish/can_cancel | 按 known_masks 解释。当前 order_matters=true 同时其已知掩码为 false，真实顺序语义待核。FINISH_SELECTION 和 CANCEL 分开。decoder_bank 可含当前不可选结束项，应以 legal.candidates 为准 |

**引用与审计边界**　ref、owner_ref、关系端点、candidate_ref、decoder_slot_ref 和候选序号只用于当前修订定位。实例 uid、构建摘要、源码路径和历史证据摘要留给关联或审计。[C/privileged.rs](../vendor/spire-sim/campaign/src/privileged.rs#L113) 中的真实抽牌顺序、selected_move、stun_followup、next_roll、未来遭遇和事件队列只供 Critic。即使某个定义也在公开目录中，仍需按字段来源隔离。

## 可复核样例与同名变更

1. [当前卡牌资料](../vendor/spire-sim/versions/ddceb87905b6096deb7be975922e24a53992453675df26df545b1c46b1826c5d.cards.json) 的 forms 按基础、升级读取。`CARD.DEFEND_FOOL` 为 Skill、Self、费 1，Block 为 5、8。`CARD.BASH` 为 Attack、AnyEnemy、费 2，Damage 为 8、10，VulnerablePower 为 2、3。应分别核对伤害与施加易伤的绑定，不能把两组参数合成一次伤害。`CARD.WHIRLWIND` 费 0 且 x=true，`CARD.WOUND` 费 -1 且有 Unplayable。静态 forms.values 与动态 stats 分开取证。
2. **规则分支已证实**。[Plating 补丁](../vendor/spire-sim/campaign/patches/public_actors/sts2-core/src/hooks.rs.patch) 在 v0.114 起跳过原玩家镀层的敌方回合末路径，并将玩家侧条件从额外回合改为 turn_number 大于 1。[五轮书补丁](../vendor/spire-sim/campaign/patches/value_boundaries/sts2-content/src/relics/common.rs.patch) 改为阈值取模，新版触发后保留累计值。[Pantograph 补丁](../vendor/spire-sim/campaign/patches/value_boundaries/sts2-content/src/relics/uncommon.rs.patch) 新版停用旧房间监听，改在 Boss 战前检查持有和存活后治疗。三者在旧审核表均有同名条目，需重审触发或计数语义。这些补丁证明模拟器分支差异，不能单独证明 24724944 原版执行差异。
3. **纯数值的判据**。只有操作、触发条件、作用对象、次数规则和参数来源均已核实不变，才可复用绑定并刷新常量。[Wah Symphony](../vendor/spire-sim/campaign/patches/play_targets/sts2-content/src/cards/fool/melody.rs.patch) 在固定新版计数规则下，升级仅将所示伤害公式的系数从 4 改为 6，基础项为 6。跨版本改为只计 Cho 或 Ki 则改变了计数条件。升级样例只说明公式内部的数值差别。本次未取得足以证明 24724944 至 v0.114 某同名定义仅改数值的成对实现，此类跨版结论保留未知。
4. **摘要只作筛查**。[另一份清单](../vendor/spire-sim/versions/14b57dbaee1b58cb919625a662831054fd714b3b75b13b7449eac0e95b98a3e4.json) 标记 frozen-teacher，程序集摘要前缀 14b57dba 与本地旧 Oracle 的 sts2.dll 前缀 9cb4f1ad 不同。与新版清单相比，PlatingPower.cs 和 BookOfFiveRings.cs 摘要变化，Pantograph.cs 和 Bash.cs 相同。单文件相同仍可能有调用点或模拟器差异。其余共有定义在未核对成对规则前均为未知。

## 适配缺口与待提取项

- [现有适配器](../src/autospire/engine/rust_session.py#L228) 按 pile 读牌区，原生给 zone。数值编码跳过零，未读取嵌套 stats、stacks、intent 枚举、public_previews 与事件 names。content_id 统一查定义会漏掉地点枚举和变量语义。应按实体类型和字段取值，并保留参数与宿主、目标的绑定。
- [动作转换](../src/autospire/engine/rust_session.py#L390) 把 FINISH_SELECTION 映射到 choose，CANCEL 也回退到 choose，且未传 selection_context。需分别验证空提交、取消、已选顺序及剩余约束。公开 memory、嵌套 bundle.cards 也需独立核对。
- 优先提取六角色新定义、改过触发或计数的共有定义及多效果卡。逐效果记录来源、操作、触发、对象、字段路径、适用形态与证据。能力和遗物还需判读计数重置、被动修正与触发条件，药水需核对目标及随机范围，事件需核对页与选项的代价和收益，意图只绑定已显示的部分。缺少原生读数时保留未知，不用结算结果回填。
- [旧参数资料](../data/static/native-parameter-sources.json) 记录生产规则，[旧审核资料](../data/static/reviewed-mechanism-tags-24724944.json) 记录正向标签和历史证据定位。建议全量核对证据适用性，再对新增、冲突、缺少绑定或无法证明规则延续的项补提取。S/public_items.rs:5 的 OPAQUE_RULE 及候选 opaque 只表示未展开。未审、部分审核、已审空集分别记录。本次未新增审核结论，也未调用外部提取服务。
