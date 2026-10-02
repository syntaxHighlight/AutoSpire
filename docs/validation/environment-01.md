# 01：真实环境交互验证

验证日期：2026-10-02。结论：固定测试版的一次真实出牌交互通过；尚未验证全流程兼容。

## 固定输入与结果

- Steam public-beta，build `24724944`，上游标注版本 v0.111.0。
- sts2-cli commit `084d1aa3d8e118ca7ce8d8774ad16d6be9c92367`。
- 初始实验使用 .NET SDK/运行时 10.0.401/10.0.12 与 `LatestMajor`；06 发现 Harmony 不兼容，已弃用这一运行配置。构建仍用 SDK 10.0.401，执行改为隔离的 .NET 9.0.20 + `LatestPatch`。详见 [06 验证](prompts-06.md)。初始证据仅证明记录中的具体动作，不证明当时所有 Harmony 补丁生效。
- 原游戏 DLL SHA-256：`9cb4f1ad8c9f284aa8fec3122ffd6d780bbf543d875c817abdd12ff63fbf12b4`。
- 隔离副本经上游 setup 补丁后 SHA-256：`6e142d54e4abc39298b7f5df292905c4ef4c261d6b51afbde90e61f447c05711`。
- seed `autospire-probe-01`，Ironclad，难度 0；Neow 第一选项，地图第一路径。
- 手牌索引 0 的 Strike 攻击敌人索引 0：能量 3→2，手牌数 5→4，Twig Slime (S) HP 8→2。

最小保留证据：[真实前态、动作和后态](../../tests/fixtures/combat-roundtrip.json)。它是原始接口证据，不是可直接送入模型的观察。

## 复现

使用上述固定 commit 的 sts2-cli，阅读并运行其 setup.sh。仅使用项目内的游戏 DLL 副本；不修改 Steam 安装。需要 .NET SDK、Python 3 和用户已安装的游戏。

```sh
python3 scripts/probe_environment.py \
  --engine .local/wuhao21-sts2-cli-084d1aa \
  --output .local/probe-01.jsonl
```

探针最多导航 20 次，单次回复等待最多 30 秒；出牌后立即停止，关闭子进程。输出用于验证，非性能 benchmark。

## 字段与信息边界

| 信息 | 当前接口情况 | 适配要求 |
| --- | --- | --- |
| 手牌 | 有种类 ID、当前索引、费用、can_play、目标类型和预览数值 | 补充稳定实例引用、升级状态与明确费用语义 |
| 敌人 | 当前存活索引、显示名、HP、格挡与意图 | 补充种类 ID、实例引用，不能用显示名冒充稳定种类键 |
| 能量、HP、金币、牌组 | 当前快照可读 | 字段白名单；当前牌组和战斗牌实例分开 |
| 状态效果 | 名称、描述、层数 | 补充种类 ID 与所属引用 |
| 抽牌/弃牌区域 | combat_play 主响应主要返回数量 | 补充玩家可查看的内容；未知抽牌顺序必须丢弃 |
| 目标合法性 | can_play 与目标类型，执行时再次检查 | 不能据此声称已枚举完整合法目标；需验证目标级规则 |
| 历史计数、角色专属状态 | 部分存在 | 后续按具体机制逐项核查，不假定快照充分 |

源码存在 set_draw_order、保存/加载及调试改状态命令。这些不是策略动作；探针只使用 start_run、choose_option、select_map_node、play_card。模型观察必须经白名单适配，不接收完整调试响应、种子、RNG、未来结果或未知抽牌顺序。

上游会自动处理部分奖励，主响应不能证明所有玩家决策都已暴露。后续完整流程任务须单独核对这一点。

## 产物边界

`.local/` 保存本任务使用的上游源码、构建依赖、游戏 DLL 副本与临时日志，均不提交。长期测试输入位于 tests/fixtures，验证结论位于本文档。不得将游戏 DLL 提交或分发。
