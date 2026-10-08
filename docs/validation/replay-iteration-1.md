# v6 重放适配：第一轮

2026-10-06。范围为已归档的 v0.111.0 来源；本轮实现按记录器能力适配，不训练模型。
原始归档和后续恢复方向见 [重放分析](replay-feasibility.md)。

## 已实现的边界

- 按每个 header 切换 v6/v7 能力，支持受身份、环境与 RNG 证据约束的重载。
- v6 NEOW 的空选项 PROCEED，仅在对应原生选择已完成、遗物效果匹配且引擎已进入地图时
  作为导航记录消费。保留源序号和原因，不执行或导出虚构动作。
- v6 缺失的 room.depth 只从明确地图节点、完整开局和房间推进证据推导；未知节点、
  嵌套或有缺口的情形保持未知。v7 缺字段不套用这一规则。
- 重载裁剪保留原始第一章初始化证据，防止误用后续章节名称。
- 每个 header 都做来源筛选；已声明影响游戏流程的模组、控制台、特殊 modifiers、
  缺失开局和不完整 capture 不因为 v6 兼容而放行。

v6 缺少模组环境信息，不能据此推断环境未修改。仅显式指定
`--allow-unknown-environment` 才允许转换为独立候选；结果使用
`replay_eligibility_version=2`，结果和每个样本都保存 source_admission。
现有训练入口只接受 v1，因而不会自动加载这一候选池。报告生成也需要显式开关。
缓存同时绑定源哈希、引擎、转换器、准入策略文件和准入开关。

## 能量记录与核验范围

v6 没有独立的 energy 事件，不能把缺失的绝对能量当作与引擎矛盾。
新的适配保留“未知”，不从日志写入或强制修改引擎状态；已有能量证据和 v7 的检查继续保留。
原生 BeforeCardPlayed 同时记录实际 EnergySpent / StarsSpent，转换器核对日志支付值。
支付能力通过重放专用证据声明；旧引擎缺少能力时停止。

实际支付一致仍不能证明每个时点的绝对能量都一致，例如多余但未消耗的能量。
v6 候选的保证因此是所执行动作及现有证据通过核验，不是完整游戏状态相等。
这些字段只进入 replay_evidence 和核验计数，不进入模型观察。

## 固定对照结果

各取 20 条 v6/v7 来源，按五角色与胜负分层，包含先前五条 v6 失败代表。
这是定向小规模回归，不估计 490 条 v6 或全部 v7 的成功率。
新旧转换器使用相同源哈希、all 解锁配置、非战斗样本开关；旧 v6 仅诊断性调用内部入口。
游戏 DLL 未变。新增支付证据后重建了本地 headless 及其依赖；两版引擎指纹均保留。

| 版本 | 来源 | 旧样本 | 新样本 | 新版已核验战斗 | 完整重放 |
| --- | ---: | ---: | ---: | ---: | ---: |
| v6 | 20 | 0 | 0 | 0 | 0 |
| v7 | 20 | 3,086 | 3,086 | 112 | 2 |

v7 样本包含 682 个非战斗决策。v6 的格式适配使重放推进，但**本轮 v6 可提交数据增量仍为 0**。
典型两条 v6 已从开局伪导航失败推进到第二回合，并分别核对第一回合三次实际能量及星星支付；
修改首张卡的能量或星星支付值，都会在该张卡处明确拒绝。

最终 v6 停止原因：5 条手牌差异、2 条缺少玩家 HP 基线、3 条未配对 HP loss、
5 条初始敌人身份/数量差异，另有 HP 值差异、选牌实例歧义、卡牌奖励候选差异、
未终局及缺 id 各 1 条。不能将推进后的动作数计作已通过完整战斗校验的样本。

[逐条前后证据](evidence/replay-iteration-1-2026-10-06.json)记录源哈希、序号、
样本数、支付计数及导航/depth 变换。样本 JSON 含随机实例引用，抽牌堆按不透明引用排序；
当前机械归一化后 18/20 条来源的样本逐字段相等；`1f9e5cadc2ffa412` 与
`228dae00568cacb1` 仍不相等，因此不把本次对照描述为完整观察字节一致。
v7 全部来源的提交动作摘要及样本源序号一致。
验收主要依据产出、动作摘要、样本源序号、原生检查和真实引擎回归。

相关测试 **262 passed**（包含本地真实引擎测试），ruff、准入模块 mypy 和 diff 检查通过。
独立审查未发现阻断问题。未执行模型训练，也没有将未知环境来源升级为 v1。

## 下一轮的具体边界

1. v6 HP 事件：旧记录器只为玩家发出 hp，但省略 dst；需要按格式能力补齐语义，
   同时绑定立即相邻且 delta 匹配的 hp/hit，避免重复扣血。不能从当前原生 HP 猜源基线。
2. 回合清理：旧记录器有单张 discard，但没有整手 flush。需要独立原生 AfterFlush
   的 flushed/retained 实例证据，绑定 end_turn，保留后续 draw/hand 校验。
   不能直接把 expected_hand 替换成当前原生手牌；保留牌、虚无耗尽、自动出牌及同操作
   洗牌重抽都需要反例覆盖。
3. 再处理初始化及重载分支产出，之后扩大复跑范围。当前零产出不能推断全部 v6 不可利用。

## 复现

先按 [引擎说明](../engine.md) 重建含支付证据的本地引擎，并使用 .NET 9。
固定来源清单在 `.local/data/replay-iteration-1-v6/manifest.json` 和对应 v7 目录。

```sh
AUTOSPIRE_DOTNET="$PWD/.local/runtime/dotnet/dotnet" UV_CACHE_DIR=.local/cache/uv \
  uv run --project . python -m autospire.replay.execution.converter \
  --dataset .local/data/replay-iteration-1-v6 --engine vendor/sts2-cli \
  --include-noncombat --allow-unknown-environment
UV_CACHE_DIR=.local/cache/uv uv run --project . python -m autospire.replay.validation.report \
  --dataset .local/data/replay-iteration-1-v6 \
  --output .local/data/replay-iteration-1-v6/report.json --allow-unknown-environment
```

v7 使用对应清单，省略未知环境开关。来源和运行指纹随逐条结果保留。
此轮未改变“撤销尝试失败则整条提前结束”的契约；独立恢复保留路径仍需后续迭代。
