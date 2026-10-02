# 06: 覆盖奖励与单选、多选卡牌提示

**What to build:** 将奖励及卡牌选择提示转换为候选实体，完成单选、多选、跳过或结束选择，并让环境继续。

**Blocked by:** 03：打通分步动作选择与环境执行.

**Status:** ready-for-agent

- [x] 表达提示来源、候选范围、最少/最多数量、可跳过和完成条件。
- [x] 根据已选前缀更新候选与终止条件，处理重复选择限制。
- [x] 同种卡牌的不同实例不会被混淆；验证非法数量、失效引用和空候选边界。
- [x] 使用代表性样本重放奖励选择与卡牌提示；执行后的新提示独立编码。

## Completion

2026-10-02：完成。原生奖励选择、重抽、第二份奖励跳过、Scroll Boxes 卡包与多选已接通。复现与范围见 [验证记录](../../../docs/validation/prompts-06.md)。相关动作/提示/真实引擎回归 8 项通过，mypy 与 ruff 通过。发现并修正 .NET 10 导致 Harmony 补丁未生效的问题，当前执行固定 .NET 9.0.20；历史夹具不倒填来源。后续 07 继续接商店、事件、休息处。

## Comments

2026-10-02：多选卡牌切片已实现，使用 Gambler's Brew 真实受控场景验证同种不同实例、选择后弃置及返回战斗。动态前缀不枚举组合，空候选、最少数量、重复选择、过期 revision 有测试。提示保留发起动作来源与战斗上下文。奖励和卡包提示仍待实现，因此未勾选整体验收项。相关 9 项测试、mypy、ruff 通过；复现入口 scripts/capture_prompts.py，证据 tests/fixtures/card-selection.json。

## Final review correction

最终审查补全非卡牌奖励：原生金币、药水、遗物及卡牌奖励统一进入 `reward_screen`，策略显式领取、跳过或离开；槽满药水可先丢弃再领取。新增真实 `reward-screen.json` 及 `capture_reward_screen.py`，覆盖 Scroll Boxes 后续卡包。卡牌 Skip 依照原生返回值保留奖励，允许重新打开；`leave_rewards` 明确跳过剩余奖励。详见 [最终审查](../../../docs/validation/final-review.md)。
