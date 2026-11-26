---
id: bridge-004
title: 对齐事件续行、主动弃局和场景内动作
status: done
category: bug
triage: ready-for-agent
depends_on: []
---

按[桥接规格](../specs/sts2-cli-bridge-20261118.md)让事件在内嵌选择、奖励或战斗后抵达原生后继，并核对发布动作与执行权限。动作含义见[原生边界例子](../specs/scene-action-schema-20261117/action-normalization.md#2-什么构成一次完整决策)。

上游 `c9083fa` 保存事件选项任务直到结算完毕，避免重入，并补了连续选择回归检查。fork `ee61633` 已用通用待决流程跟踪事件及子选择，也已接入假商人库存和水晶球工具坐标。基线中 Trial 首次拒绝后执行 `DoubleDown` 抛空引用，假商人缺少原生 Foul Potion 路线，持有 `FRUIT_JUICE` 时水晶球公开的用药和弃药均返回 fault。[重建证据](../reports/rebuild-evidence.md#公开接口覆盖与缺口)

- [x] 按 `c9083fa` 的事件样本核对 fork 等价效果。覆盖 Wood Carvings 的变换、Luminous Choir 的移牌与诅咒、Slippery Bridge 的多次 Hold On、Kaleidoscope 连续卡奖及 Scroll Boxes 卡包。子选择期间再次提交事件选项不得启动另一条路线或丢失待决选择，续行失败不得回显旧页作为成功。
- [x] 核对 Trial 的首拒绝、取消弃局确认与确认弃局。取消保持可继续交互，确认交付原生 `abandoned` 结果，胜败标注保持准确。
- [x] 按原生可用条件核对假商人的 Foul Potion。可用时用隐式商人目标执行，进入相应战斗并验证战后后继。不可用时保留实际合法分支。
- [x] 先核对原生水晶球画面的药水使用和丢弃权限，再用持 `FRUIT_JUICE` 的定向场景逐条对照。原生可用的动作须发布并成功执行，原生不可用的动作不得出现在合法域。格子工具和坐标须联合匹配真实可行动作，执行后核对揭示和剩余次数。

验证使用 build `24724944` 和 .NET `9.0.20`。CLI JSON 行通过 10 项事件回归和宝箱开箱前用药检查。原生 `event_continuation_fault` 在子选择恢复后注入异常，确认原故障仍阻止重入。[事件回归](../vendor/sts2-cli/tests/test_event_continuation.py) · [故障注入](../vendor/sts2-cli/tests/Operations.Checks/NativeEventChecks.cs)

- Trial 将 `DoubleDown` 的原生确认窗发布为确认和取消两条选项。取消回到原页。确认等待单人 `RunManager.AbandonInternal` 完成并发布 `abandon_result`，载荷使用 `outcome: abandoned`。
- 原生假商人用药需可交互的商人目标，库存可无副作用地关闭。桥接保留 `UsePotionAction` 的原生消费及钩子，并调用 `FakeMerchant.FoulPotionThrown`。定向场景从调试入口进入事件，验到无药时可购买或离开、有药时进入商人战、掉落赝品地毯及未售遗物，战后回地图。
- 固定版本 `scenes/run.tscn` 将 `TopBar` 置于普通叠层之上，水晶球经 `NCrystalSphereScreen.ShowScreen` 推入该叠层。原生 `NPotionPopup` 对 `AnyTime` 开放使用，并在 `CanUseOrRemovePotions` 可用时允许丢弃。定向场景用、弃两瓶果汁后棋盘和次数保持原值，战斗用药不可用。小占卜和大占卜分别按公开坐标揭示目标格与九宫格内未揭示格，各消耗一次。
