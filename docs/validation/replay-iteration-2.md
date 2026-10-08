# v6 重放适配：第二轮

2026-10-06。继续使用已归档的 v0.111.0 来源，重点恢复玩家 HP 与回合末手牌语义。
[第一轮](replay-iteration-1.md)的固定 20 条 v6 没有可提交样本，本轮使用相同来源对照。

## 恢复方式

**HP**：v6 的玩家 HP 钩子省略 dst。按 header／重载段版本补齐玩家目标，不覆盖明确的
其他目标；从源记录取得 HP，不从原生当前 HP 猜测历史。正伤害只与紧邻、同房间且
前值／delta／后值一致的 HP 变化配对，避免 hp 后紧随 hit 的重复扣血；hp_loss 使用
同样的证明。零伤害不要求发生 HP 变化。歧义或数值矛盾明确停止。
语义依据为固定版本的[记录器实现](https://github.com/ptrlrd/spire-codex-mod/blob/d630f60df7a465ec65eeadfd80526a632164886d/Code/Replay/ReplayHooks.cs)。

**回合清理**：原生 AfterFlush 冻结 flushed／retained 的实例、种类和升级信息，并记录
回合及相关历史游标；另捕获独立的弃牌／耗尽历史。转换器先核对有记录的离手和自动出牌，
再把剩余旧手牌与原生分区完整对应，只保留被证明保留的原日志实例。
不把 expected_hand 覆盖成最终原生手牌。保留、耗尽、提前结束回合、同一次操作洗回重抽
及后续改变手牌的情形均有反例约束。

这些补充只进入 replay_evidence 与结果核验信息，导出观察移除整块重放证据。
v7 保留原有的 source flush 路径，缺失字段不会套用 v6 推导。

## 验收边界

独立审查发现并要求修复一个接受边界遗漏：无原生对应的离手记录若出现在 combat_end
与后续决策之间，不能带着未核验记录提交战斗样本。统一完整性检查覆盖提交、重载暂停
与终局；全量结果必须由修复后的代码指纹重新生成。

候选池继续使用 `replay_eligibility_version=2`，需要显式
`--allow-unknown-environment`。记录器未声明模组环境，原生片段通过现有检查不能证明
来源完全无修改；现有训练入口仍拒绝自动加载。绝对能量历史仍缺失，实际支付核验不等于
完整状态相等。本轮不改训练或模型，也不放宽撤销分支失败的早退契约。

## 固定对照验收

修复接受边界后，固定 v6 的 20 条来源中，10 条产出 19 场已核验战斗，
共 381 个候选样本（320 战斗、61 非战斗），没有完整重放至终局。
v7 对照仍为 3,086 样本、112 场战斗、2 条完整重放。
20/20 条的样本源序号、提交动作摘要及可见样本语义一致。比较只规范化明确的协议实例
引用与无序抽牌堆，保留全部可见属性及动作；修改 HP、卡牌属性或动作的自检均能发现差异。
[逐条对照证据](evidence/replay-iteration-2-pilot-2026-10-06.json)保留比较范围与前后指纹。
相关回归 **314 passed**，包含本地真实引擎；ruff、HP 模块 mypy、主仓库和引擎 diff 检查通过。
独立审查提出的 P2 已由反例验证关闭。

下一处明显的格式障碍是其他事件的结束导航：固定对照中 6 条停在 `event option mismatch`，
都对应空选项的 PROCEED，而最后原生动作已经返回 map_select。事件包括
ROOM_FULL_OF_CHEESE、SUNKEN_TREASURY、DOORS_OF_LIGHT_AND_DARK、SELF_HELP_BOOK 和 MORPHIC_GROVE。
这不是本轮已接受的归一化范围；后续需要绑定已完成的事件选择及效果，不能统一删除 PROCEED。

## 全量 v6 结果

427 条静态合格来源全部完成转换与产物核验，无 worker error/timeout。
278 条来源提供 **544 场完整且通过现有检查的战斗、11,133 个候选样本**：
9,160 个战斗样本，1,973 个非战斗样本。1 条完整重放至终局（死亡），没有完整胜利重放。
非战斗样本中 1,958 个来自未完整重放来源的已核验前段。
[全量证据](evidence/replay-iteration-2-v6-all-2026-10-06.json)保存全部源哈希、样本哈希、
逐条停止位置、核验计数与代码／引擎指纹。

| 角色 | 来源 | 有样本来源 | 战斗 | 样本 |
| --- | ---: | ---: | ---: | ---: |
| IRONCLAD | 125 | 75 | 143 | 2,620 |
| SILENT | 121 | 82 | 158 | 3,985 |
| DEFECT | 54 | 33 | 50 | 738 |
| NECROBINDER | 61 | 45 | 103 | 2,144 |
| REGENT | 66 | 43 | 90 | 1,646 |

覆盖扩大了，但仍偏向高进阶：进阶 10 贡献 8,580/11,133 样本（77.1%），
DEFECT 只有 738 个（6.6%）。不应把该池直接追加后按样本数自然抽样。
427 个源内容哈希各不相同，共 426 个种子哈希；列表提供 64 个已知玩家 token，
52 条来源未提供 token，不能把 427 条来源解释为 427 名独立玩家。

首个停止原因中，事件选项差异 177 条、选牌实例歧义 37 条、未终局 24 条、
原生选择历史不匹配 23 条；初始敌人身份和数量差异合计 41 条。
这些是互斥的首个错误分类，不是保证下一次修复就能恢复的来源数。
进一步核对源记录发现，177 条事件选项差异中有 164 条同时满足 v6、空选项 PROCEED、
最后原生阶段为 map_select；这是下一轮的优先调查范围，仍不是 164 条必然可恢复的承诺。

## 范围与复现

固定对照为 20 条 v6 与 20 条 v7，基线复制第一轮最终产物；源哈希、解锁配置 all 及
非战斗样本开关一致。新引擎增加只读重放证据，游戏 DLL 未变，前后引擎指纹随证据保存。

全量 v6 从归档的 490 条来源筛出 427 条：排除 5 条已声明影响玩法的模组来源、
21 条 modifiers/daily、29 条非原生角色、4 条缺失开局和 4 条不完整 capture。
过滤检查全部 header，v6→v7 的后续声明也不能隐藏。来源列表中 292/427 条为进阶 10，
扩容并未自动解决分布偏斜；可用样本应另行分层统计后再决定采样策略。

按[引擎说明](../engine.md)构建并启用 .NET 9 后：

```sh
AUTOSPIRE_DOTNET="$PWD/.local/runtime/dotnet/dotnet" UV_CACHE_DIR=.local/cache/uv \
  uv run --project . python -m autospire.replay.execution.converter \
  --dataset .local/data/replay-iteration-2-v6-all --engine vendor/sts2-cli \
  --include-noncombat --allow-unknown-environment --reuse
UV_CACHE_DIR=.local/cache/uv uv run --project . python -m autospire.replay.validation.report \
  --dataset .local/data/replay-iteration-2-v6-all \
  --output .local/data/replay-iteration-2-v6-all/report.json --allow-unknown-environment
```

新增 HP 适配模块的哈希同时参与缓存和报告版本检查，不能复用不同适配实现的结果。
