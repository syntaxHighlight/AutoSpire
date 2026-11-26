---
id: bridge-005
title: 校正战斗与玩家公开观察
status: done
category: bug
depends_on: []
---

按 [桥接规格](../specs/sts2-cli-bridge-20261118.md) 核对原生可见或可查的战斗、手牌和玩家状态在 CLI 的读出，覆盖默认帧和已协商的 policy 帧。保留同一决策下的可用性与目标身份。 [参数与预览契约](../specs/scene-action-schema-20261117/reference.md#4-参数预览与静态资料)

**已定位的生产端问题。** Whirlwind 的 X 费读了执行时捕获值，旧实测手中为 0、实付 2、弃牌后才显示 2。默认 CLI 仍有 Dismantle 对易伤目标的命中次数和总伤害，以及可升级牌的 `after_upgrade`。policy 跳过两项，结构化预览只导出动态变量。原生 IL 确认 Byrdpip 与 Pael’s Legion 隐藏血条，fork 的宠物行直接发布内部血量。敌人血量直读继承自上游。药水条目使用过滤空槽后的下标，实际槽位可由原生 `GetPotionSlotIndex` 取得。

[既有运行证据](../reports/rebuild-evidence.md#公开接口覆盖与缺口) · [战斗展示](../vendor/sts2-cli/src/Sts2Headless/Presentation/RunSimulator.CombatState.cs#L45) · [升级展示](../vendor/sts2-cli/src/Sts2Headless/Presentation/RunSimulator.PlayerState.cs#L35) · [结构化投影](../vendor/sts2-cli/src/Sts2Headless/AutoSpireObservation.cs#L142)

**需要核实的发布能力。** 以原生牌面、目标预览、血条、意图和提示入口确定可读内容。对附魔的可见参数、非敌人目标预览、状态牌意图数量及可查说明，分别记录已能发布的事实和还缺少的原生来源。后续可查视图、范围与可用性由场景 schema 承接。

- [x] 用 Whirlwind 行动前后核对当前 X 的公开语义与实际支付，区分已捕获的执行值。用 Dismantle 对易伤与普通目标核对每击、次数和总伤害，并检查 policy 保留相同的可用事实。
- [x] 对照 SMITH 当前卡实例，核对升级前后的费用、参数和关键词。用一张有附魔的牌及可见目标预览核对公开效果、目标引用和缺失状态。重复读出后核对原生预览和 RNG。
- [x] 用普通敌人、Waterfall Giant，以及 Byrdpip 或 Pael’s Legion 对照有数字、无数字和隐藏的血条。改变隐藏血量时，公开投影保持一致。覆盖 Osty 被牺牲后仍在场的可辨死态与再次召唤，以及 Glam 或 Vigorous 触发后可见的附魔禁用状态。核对 Slimed Berserker 的状态牌意图数量和不显示数字的 Power。将 CLI 已读到但下游缺少字段的事实交给 [010](bridge-010.md)。
- [x] 用首槽为空、次槽有药水的样本核对发布的真实槽位。使用或丢弃动作仍路由到所引用的药水实例。

游戏 build `24724944`、.NET `9.0.20` arm64 下，`Observation.Checks public`、`combat_facts`、`combat_visibility`、`status_intent` 与 `smith` 均通过。默认和协商后的 policy CLI JSON 另以双 Nibbit 决策和正常药水动作走通。

- 双 Nibbit 样本保持普通和易伤目标各自的每击、次数、总伤害及原生目标顺序。Whirlwind 实付 2，原生动作捕获 2，弃牌后的公开 X 费用保留模式和未知数值。可见 Vigorous 提示从原生 `DynamicDescription` 取出 `Amount`，发动后保留 `Disabled`。普通和 policy 模式保留同一目标绑定。
- SMITH 检查经实例修改和附魔的 Bash，执行原生升级后公开伤害与预览相符。Infernal Blade 显示减费，Discovery 显示移除 Exhaust。自我目标按原生高亮关联玩家，数值仍沿用无目标牌面预览。重复投影保持原生变量与 RNG。
- Waterfall Giant 在普通状态显示数字，调用原生 About To Blow 转入无数字的无限血条。Byrdpip 的内部 HP 改变后公开记录逐字节一致。Osty 经真实 Sacrifice 后保留同一引用的死态，Bodyguard 再召唤后同引用恢复。Slimed Berserker 的状态牌意图发布数量 10。Vulnerable 的 Counter 显示数值，No Draw 的 Single 无数字。
- 稀疏槽样本发布 `slot` 为 1 和 2。旧地址 `index` 仍按非空药水列表解释。使用第一瓶后，第二瓶的引用和真实槽位不变，随后的丢弃命中同一实例。

已交接的下游字段包括 `cards[].damage_by_target`、`cards[].after_upgrade`、`cards[].target_highlights`、`cards[].enchantment.{amount,status,description_key,stats_availability,stats}`、`enemies[].{hp_visibility,intents[].card_count}`、`pets[].{alive,hp_visibility}` 和 `potions[].slot`。附魔参数来自可查提示实际引用的变量，缺模板时可用性为 `unknown`。原生 `NCardPlay` 为 Self、AllAllies 和 Osty 绘制目标高亮，单人范围内高亮与数值预览的实际目标各自发布。其它可查提示及界面系统性的来源覆盖继续由 [010](bridge-010.md) 和 [原生范围清单](schema-011.md) 跟踪。 [原生观察检查](../docs/engine.md#原生检查) · [测试样本](../vendor/sts2-cli/tests/Observation.Checks/NativeCombatObservationChecks.cs)
