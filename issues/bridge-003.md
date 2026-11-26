---
id: bridge-003
title: 对齐战后奖励、宝箱取弃及嵌套奖励
status: done
category: bug
triage: ready-for-agent
depends_on: []
---

按 [桥接规格](../specs/sts2-cli-bridge-20261118.md) 保留原生奖励选择、结算顺序和续行。相关依据见 [场景与动作规格](../specs/scene-action-schema-20261117/reference.md) 与 [重建证据](../reports/rebuild-evidence.md#公开接口覆盖与缺口)。

基线 `bf4336d` 的普通战后路径自动领取金币、遗物和药水，直接发布卡奖。fork `ee61633` 新增 `reward_screen`，可按行领取，卡奖打开后才展示候选，也能承接嵌套原生奖励。当前普通奖励行额外提供永久 `skip_reward`。对照原生行为分别核对领取失败、未领取便返回列表、选择卡奖自身的替代项、离开奖励页对剩余行的影响。两端都自动领取单人宝箱遗物，原生揭示后允许放弃。fork 的宝箱流程已按普通奖励、额外奖励、遗物的顺序执行。

- [x] 用 `SHRINKER_BEETLE_WEAK` 的真实战后首屏核对领取金币、打开卡奖、退出后重开卡奖及离开。满药水栏时保留原生可用性和弃药后再领的路径。普通行按原生权限发布操作，离开时每项应有的弃领效果仅结算一次。
- [x] 用单人有遗物宝箱分别走领取和放弃。揭示前隐藏遗物，揭示后保留两个原生结果。用 Silver Crucible 核对空箱，用 Fruit Juice 核对开箱前的实质用药分支。额外奖励检查在原生奖励 Hook 注入固定金币，验证普通金币、额外奖励和遗物依次出现。
- [x] 用捕梦网休息奖励和 Calling Bell 子层奖励核对子层放弃后恢复父流程。原生套组领取和空奖励页离开由 `reward_take` 与 `reward_required` 核对。
- [x] 交互和批量入口处理 `reward_screen` 与 `treasure` 的发布命令。交互回归检查核对实际发送的离开及放弃命令，CLI 回归检查核对 `proceed` 兼容入口和卡奖领取、跳过。

Release 构建通过。`Operations.Checks` 的 `reward_skip`、`reward_take`、`reward_mixed`、`reward_required`、`reward_treasure_extra` 均通过。`test_card_reward.py`、`test_treasure.py` 的 9 项 CLI JSON 行用例及 `test_play.py` 的奖励菜单检查通过。验证限于定向场景。 [本地引擎检查入口](../docs/engine.md#原生检查)

固定原版的 `PotionCmd.TryToProcure` 先判 Sozu 的获取限制，再判药带空间。满带时，普通玩家保留该奖励，可先弃药再领。有效 Sozu 会让 `PotionReward.OnSelect` 即使满带也消费这一行，并能结束不可跳过的套组；三个已有药槽内容保持不变。当前 fork 的发布和前置校验已保留这条路线。定向回归直接调用原版选择，再与桥接的实际套组、三个槽位及消费次数比较。正常列举奖励时没有触发聚合 Hook，每次接受领取仍经原生 Hook 一次。[奖励实现](../vendor/sts2-cli/src/Sts2Headless/AutoSpireRewards.cs) · [原生对照](../vendor/sts2-cli/tests/Operations.Checks/NativeRewardChecks.cs)
