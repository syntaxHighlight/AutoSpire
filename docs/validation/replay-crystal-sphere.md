# 水晶球合法路径构建

2026-10-16。用户授权目标为构建能继续来源输入的合法路径，不要求复原唯一历史点击。
原生引擎子仓库提交 `bc6d0e1`，固定游戏 build 24724944；求解依赖由 uv.lock 固定为 z3-solver 4.16.0.0。

## 实现

`replay_next/crystal.py` 对实际原生棋盘建立选择、顺序、首次揭格时间和完整物品揭出时间的约束。
仅允许初始隐藏中心，选择数量等于剩余占卜次数。某动作会揭开另一动作中心时，后者必须先执行；
互相揭开中心的动作不可能共存。大工具逐格顺序沿用原生水平、垂直、对角、中心顺序。

先尝试较少完整物品，再逐层允许额外物品。来源已消费卡包的生成顺序用于候选排序，穷尽后保留其他顺序。
候选按完整物品揭出序列去重；不会因换了空格位置而反复验证相同序列。查询最多 5 秒并受总时间限制，
候选回退和来源恢复沿用原预算 64/40/256/240（搜索/恢复/来源距离/worker 秒），不扩大预算。
恢复包括重建先前来源的读档成本。

药水预测留在原生代码：复制事件 RNG，按当前解锁池枚举最多三件药水的 16 个子序列，包含空序列。
只读取 canonical 池并选择物品，不生成奖励、不触发 Hook、不写真实 RNG；只预测 ToReward 阶段的基础药水。
正式点击仍调用原生 CellClicked，所有诅咒、奖励生成、领取、遗物池和后续 RNG 变化均由原生执行。

来源需求在同次访问、退出或重载之前截断。领取和明确跳过的卡包提供必要数量及静态稀有度需求，
金币领取回执提供奖励金额需求，未领取不等于未揭出。整体沿用可执行路径契约，不新增全牌组、HP 或来源终局状态对账。
初版约束针对基础奖励；改变奖励种类/稀有度的特殊 Hook 可能导致未求得路径，不能由此声称游戏中不存在合法路径。

## 私有信息与独立执行

棋盘、占地、静态稀有度与预测只在明确启用的 `replay_evidence` 中导出，不在 autospire.state、玩家实体或训练观察中。
IR 仍为 v5，只记录确定的 choose_option；metadata 标注 `crystal_constraints_v1` 和来源访问、需求及候选点击。
这表示推导的合法动作，不代表玩家历史操作或监督标签。

冻结构建包含求解 module，构建指纹包含求解器版本。执行指纹不依赖求解器版本；无求解器安装时仍可计算执行身份。
隔离 audit 禁止读取来源及导入 crystal / z3，保持复播只消费确定命令。

## 定向来源

在真实来源进入状态中构建，未使用调试状态注入。infer、无历史排名、原预算、最多两个并发 worker，均通过构建后的独立复播：

| 来源 | 修改前战斗 | 修改后战斗 | 原生结果 | 搜索回退 | 当前停止原因 |
| --- | ---: | ---: | --- | ---: | --- |
| 113856ac98d52e2d | 18 | 20 | victory | 0 | 完整来源结束 |
| 2390aac8b5b567b1 | 23 | 25 | victory | 0 | 完整来源结束 |
| d0ea010cb095acf2 | 21 | 27 | victory | 0 | 完整来源结束 |
| 4e53b3cc8d60a0b7 | 14 | 19 | prefix | 0 | 后续第 40 次恢复之后达到原恢复上限，来源索引 10178 |

定向原始结果及先前失败试验保存在 `.local/diagnostics/crystal-integration-2026-10-16/`，没有覆盖旧基线。
复杂来源的无效尝试曾因重复恢复先前来源而耗尽预算；药水副本预测及卡包顺序提示使四条定向来源均无需候选回退即可越过水晶球。

## 检查与复现

小棋盘全部可达效果序列与穷举对照，覆盖中心互斥、依赖、精确次数、语义去重、额外未领取奖励、
排序提示 fallback、恢复/房间分段、无解和超时区分。原生检查覆盖私有信息隔离、复制 RNG 预测和两种付款分支。

全量非集成测试：917 通过、4 跳过、573 deselected；另外 6 个既有本地 HTTP 传输测试因沙箱禁止监听端口，
在沙箱外单独重跑全部通过。原生水晶球相关测试 7 项通过。后续新增的同层房间分段及冻结身份检查另经定向测试通过。
全仓 Ruff、修改模块严格 mypy、Git whitespace 检查通过。原生构建无错误，保留既有警告。

```sh
uv sync
dotnet build vendor/sts2-cli/src/Sts2Headless/Sts2Headless.csproj
DOTNET_PROCESSOR_COUNT=1 .venv/bin/python -m autospire.cli.replay run \
  --config configs/replays/ir-regression.yaml --initialization infer \
  --initialization-history off --workers 4 --verify \
  --output .local/data/replay/crystal-rerun --no-progress
DOTNET_PROCESSOR_COUNT=1 .venv/bin/python -m autospire.cli.replay audit \
  --config configs/replays/ir-regression.yaml --workers 4 \
  --output .local/data/replay/crystal-rerun --no-progress
```

## 固定 40 条发布与隔离验收

最终批次 `.local/data/replay/crystal-2026-10-16/` 使用 infer、关闭历史排名、4 workers、原预算，
构建后独立验证 40/40 通过，额外禁止读取来源及导入求解器的隔离复播也 40/40 通过。
相对 `.local/data/replay/refactor-2026-10-15-final/`：30→33 条完整胜利、10→7 条前缀、891→906 场战斗。
逐来源只有上述四条的覆盖发生变化；原有 30 条胜利全部保留，没有来源战斗数下降，全部 0 次候选回退。

首次发布墙钟 276.88 秒，累计编译 517.95 秒、首次独立验证 451.02 秒；
额外隔离审计墙钟 156.37 秒、累计原生复播 581.29 秒。两批串行、各最多 4 workers。
这些是本机本批观测，不是最坏复杂度或性能保证。

剩余七条前缀中，`4e53b3cc8d60a0b7` 已越过水晶球，在后续来源恢复达到既有 40 次上限停止；
其余六条原有事件/战斗绑定或恢复问题没有在本轮扩大处理。未运行 399 条全量或训练。
条件、指纹、逐来源变化及成本保存在[最小验收证据](evidence/replay-crystal-sphere-2026-10-16.json)。

## 2026-10-17：位图优先与原生奖励预览

最终采用有界位图 beam + 懒构建 SMT 兜底。宽度 128 会丢失已知正确的奖励顺序，因此生产默认宽度 512、局部 3 秒、最多 64 个候选；保存完整物品完成顺序，不能只保存格子覆盖或物品集合。SMT 使用独立 Context，先阻断所有位图已覆盖的效果序列；UNKNOWN 以 5/15/30 秒逐步增加单次预算并放宽可选限制，不作为 UNSAT。总编译预算仍是 180 秒。

在三个真实棋盘上，生产位图分别用 2.114、2.335、0.379 秒产生 64、64、34 个候选；162 条路径均经独立逐格模拟校验。原 SMT 在前两个困难棋盘的 5 秒检查均超时，时间槽编码只帮助其中一个，不能全面替代。实际回放的 SMT 建模约 0.16–0.17 秒，主要成本仍在求解；本轮没有采用新的 C++/Rust 内核。上述数据是本机测量，不是最坏情况保证。

引擎新增私有 `replay_crystal_rewards`。在克隆的 run/player/奖池/event RNG 上按原生顺序先全部 ToReward、再逐项 Populate，返回卡包（含升级）与遗物；不改变当前观察、动作 revision 或 IR。对完整且已消费的来源奖励执行前置筛选。固定金币也推进 RNG，因此金币在卡包之间的完成顺序必须保留。未知奖励 Hook 和诅咒返回 unsupported，继续实际执行验证；三个 Egg 的纯升级 Hook 有原生对照测试。

局部拒绝不重载、不重新执行来源，最多 128 个候选，并受共享时间预算约束。原生预览出现具体卡或遗物内容缺失时保留初始化恢复域；纯几何无解不会被错误标为解锁冲突。预览仍属于推导辅助，输出 IR 只有确定的正常点击，独立复播不依赖预览。

`4e53b3cc8d60a0b7` 的因果回归：错误路径与正确路径完成同样五个物品，金币和卡包完成顺序不同，导致卡包内容不同。强制先返回旧错误路径时，预览在第一次点击之前拒绝一次，随后完整胜利并独立复播；只有来源本身的 20 次恢复，0 次搜索回退。未强制的正常构建直接命中正确路径，也完整完成 20 场战斗。

### 本轮验收结果

使用用户 179 条重跑中的 17 条旧水晶球求解超时，加 1 条奖励顺序回归及原 20 条完整对照，共 38 条；infer、历史排名关闭、2 workers、总时间 180 秒、搜索 64、重载 40、构建后独立复播。

| 分组 | 完整胜利（前→后） | 战斗覆盖（前→后） | 覆盖下降 |
| --- | ---: | ---: | ---: |
| 17 条旧超时 | 0→7 | 293→336 | 0 |
| 奖励顺序回归 | 0→1 | 14→20 | 0 |
| 20 条完整对照 | 20→20 | 462→462 | 0 |

38/38 生成结果通过独立复播（包括失败来源的有效前缀），这不等于 38 条全部完整胜利。本轮净增加 8 条完整胜利、49 场战斗。最终补丁下另复测 ed293 和 4e53，两条再次完整胜利。局部筛选的初始化域传播通过真实 SourceCompiler 选择循环的两条回归验证：缺卡可传递 card 域，纯几何耗尽不虚构域。

ed293 的位图候选全部不匹配，SMT 补充到第 68 个候选后匹配，最终完成 27 场；这是保留混合搜索而不完全替换 SMT 的实际依据。48ba 的位图约 2.57 秒产生 64 条几何候选，但奖励筛选和后续 SMT 仍耗尽 180 秒总预算，不能声称已解决。

剩余 10 条的停止点如下；其中重载上限和引擎超时是最终症状，不能单凭该标签认定根因已查明。未知 Hook/诅咒暂不支持预览，仍可能发生较晚的奖励绑定失败。

| 来源 | 当前战斗数 | 当前阻塞 |
| --- | ---: | --- |
| 1a5ad31da6b80ce4 | 16 | `budget_exhausted: reload limit` |
| 1b12d21c3af32e89 | 25 | `unsupported_recovery: ongoing combat resume lacks an owned save` |
| 3b0c591c2a7288dc | 17 | `potion removal conflicts with its native parent effect` |
| 3ea7b31e62bbd641 | 16 | `budget_exhausted: reload limit` |
| 48ba97912b288529 | 11 | `budget_exhausted: compilation time limit` |
| 533e4071b34d0de8 | 9 | `budget_exhausted: reload limit` |
| 8e0fd3e7c77bb4e2 | 15 | `engine response timed out` |
| a8f802b645a5eac8 | 18 | `budget_exhausted: reload limit` |
| cfd31eab26fe52a7 | 24 | `source_insufficient: played_card has no matching candidate` |
| fa2503bcdacafba3 | 18 | `budget_exhausted: reload limit` |

Python 回归 433 通过、2 跳过；原生集成 17 通过；最终原生版本每角色 5 局、合计 25/25 正常完成（随机策略无胜利要求）。Ruff、4 个修改模块的严格 mypy、主仓及原生仓 whitespace 检查通过。原生构建无错误。

完整逐来源对照、测量与最终代码复测结果见[验收证据](evidence/replay-crystal-search-2026-10-17.json)。原始运行结果保存在 `.local/diagnostics/crystal-implementation-2026-10-17/`，算法对比在 `.local/diagnostics/crystal-analysis-2026-10-17/`。未重跑全量 399 条，未将未知 Hook 或诅咒强行近似为可安全预览。

原始逐条诊断 JSON（SHA256 `bb45d5b8aa813f041d7d13a465a88600b13fabeb9f1c686442a63e246df552b7`，59448 字节）已归档至 `.local/diagnostics/commit-cleanup/replay-crystal-search-2026-10-17.json`；本仓库此处 JSON 保留归档指针，报告正文保留结论。
