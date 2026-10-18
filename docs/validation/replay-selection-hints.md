# 选牌来源顺序提示与剩余前缀

2026-10-15。代码基线 `178b615`，原生引擎 `e8c4eec`。承接票 05 与先前的三条回撤分析；本轮修改构建阶段的选牌候选排序，不修改 IR、执行器、原生引擎或搜索策略。

## 修复与边界

`CombatInputs` 已从来源开局抽牌顺序及生成顺序建立提示。出牌消费了提示，`SourceActions.select_cards` 却未使用，导致同名实例的第一次绑定偏离可用来源信息。现在先按原有类型、升级、已有绑定、原生选择提示和多选排重筛选，再按显式 `option_index`、来源顺序提示、原生索引排序。

提示不删除其他合法候选、不强制绑定。提示缺失或指向当前提示之外的对象时，仍使用可执行候选；已有绑定优先于提示。首次候选不消耗搜索次数；只有真实对象歧义及关联候选失败允许受限回退。搜索/恢复/距离/总时间仍为 64/40/256/240，没有扩大搜索或增加预算。引擎只执行 IR 中已确定的命令。

真实来源回归先红后绿：`6c56122fd052325e` 来源索引 3817，修复前选索引 4，修复后选索引 6；成功结算由 18 推进到 23 场，0 回退。定向批次原 15 条前缀中，`228dae00568cacb1`（23→26）、`3bff2bb368d03067`（19→20）、`ca69662fa6bea230`（19→20）推进到原生胜利。15 条均通过构建后的独立验证，共 286 场，全部 0 回退。

## 剩余 12 条：停止现场与下一步

以下是修复后的实际失败帧与对应来源，不是按报错文字推断根因。表中“下一步”尚未实现，不能把缺少可执行目标当成同名对象歧义。

| 来源 | 场数 / 来源索引 | 实际停止现场 | 下一步 |
| --- | --- | --- | --- |
| 113856ac98d52e2d | 18 / 3611 | 水晶球已选择 UNCOVER_FUTURE；来源随后获得 DOUBT 并离开，原生仍等待格子操作，无法进入下一房间 | 来源缺少格子操作；先确定能否从已有输入唯一重建，不能搜索全部小游戏路径或直接补发效果 |
| 2390aac8b5b567b1 | 23 / 5293 | 来源领取 30 金币；原生仍处于水晶球格子选择，没有奖励入口 | 同上；报错不是金币匹配器本身的证据 |
| 4e53b3cc8d60a0b7 | 14 / 6060 | 来源领取 ADRENALINE；原生仍处于水晶球格子选择 | 同上 |
| d0ea010cb095acf2 | 21 / 4629 | 来源领取 OFFERING；原生仍处于水晶球格子选择 | 同上；迟到的奖励 decision_id 不是当前首要阻塞 |
| 6c56122fd052325e | 23 / 5568 | 来源重新开始记录后直接续接进行中的战斗；没有所属阶段的原生存档 | 独立补齐进行中战斗恢复能力；不能改用房间入口假装已恢复 |
| 792515faa8fdcf03 | 16 / 5837 | 来源已选 VAKUU 的 DISTINGUISHED_CAPE，5834 行 in_process remap 后继续；原生却恢复到了三选一入口 | 恢复计划目前只在 event_proceed 登记完成事件点，遗漏首次 proceed 之前的已完成事件恢复；需用实际原生完成事件存档，不能任意选入口选项 |
| 9e207b21c3c00fd4 | 20 / 6753 | BATTLEWORN_DUMMY 重新载入后来源退出嵌套战斗并继续事件；原生仍显示初始三个战斗设置 | 核实嵌套战斗完成后的父事件存档与恢复阶段，不把“继续”变成重新选择战斗 |
| 50b45b17c4cc7124 | 1 / 204 | 来源选 BYRDONIS_NEST 的 EAT；原生是 AROMA_OF_CHAOS | 追踪事件生成差异；原生索引 0 并不代表来源动作可执行 |
| ae1de4c1977c2ff2 | 23 / 5724 | 来源攻击 TORCH_HEAD_AMALGAM（QUEEN 战斗）；原生场上只有 AEONGLASS | 追踪首个首领生成/恢复差异；不能把唯一的不同敌人当成目标 |
| 4912aa881611c43e | 12 / 2804 | 来源打出 HOTFIX+；原生当前手牌为 MACHINE_LEARNING、LOOP+、CAPACITOR+、STORM+、ASCENDERS_BANE | 缩小此前抽牌/执行差异；当前没有可选择的 HOTFIX 实例 |
| c92eace816df7b44 | 25 / 5801 | SPLASH+ 来源选 KINGLY_KICK+；原生候选为 PHOTON_CUT+、POUNCE+、GUNK_UP+ | 缩小生成流差异；顺序提示不能把不同种类变成合法候选 |
| ea705c1eb40e9af9 | 24 / 5785 | 来源领取战后金币；原生仍在 FROG_KNIGHT 战斗，只有结束回合及药水命令可用 | 追踪本场尚未结束的原因；不能凭奖励回执补一个结束回合或跳过战斗 |

上述 12 条均为 0 回退；没有预算耗尽。4 条属于水晶球输入缺口，3 条属于恢复阶段，2 条涉及事件/敌人种类差异，3 条涉及当前牌或战斗状态不支持下一输入。后两组只确认了直接阻塞，尚未证明更早的 RNG 或游戏状态差异原因。保留可执行前缀，不伪造来源动作、存档或游戏结果。

诊断只在临时脚本包装来源遍历异常，记录停止点、邻近来源和原生帧，不改变命令、预算或失败处理。完整帧、逐来源状态及冻结包保存在已忽略的 `.local/diagnostics/prefixes-2026-10-15/` 与 `.local/data/replay/prefixes-2026-10-15-hints/`，未作为测试 fixture 或生成 JSON 提交。批次最多 8 workers，重回归不叠加。

## 发布验收与复现

最终固定 40 来源重新构建发布到 `.local/data/replay/prefixes-2026-10-15-final/`：28 胜利、12 前缀、865 场，较此前 25/15/855 增加 3 条胜利及 10 场。原有 25 条胜利全部保留，逐来源战斗数不下降，全体 0 次搜索回退。构建后独立验证 40/40 通过；另一次禁止读取来源和导入构建/搜索模块的隔离复播也 40/40 通过。旧 `.local/data/replay/current/` 中原始失败 audit 保留，不用新结果覆盖旧失败记录。

首次批次墙钟 153.72 秒，累计编译 517.87 秒、首次验证 507.50 秒。额外 audit 墙钟 78.89 秒、累计复播 543.13 秒。均最多 8 workers，构建批次与 audit 串行执行。这些是本机本次观测，不是性能承诺。

复现命令（仓库根目录）：

```sh
AUTOSPIRE_ENGINE="$PWD/vendor/sts2-cli" AUTOSPIRE_DOTNET="$PWD/.local/runtime/dotnet/dotnet" OMP_NUM_THREADS=1 .venv/bin/pytest -q tests/replay/compilation/test_build_v5.py -k selection_uses_recorded_order
.venv/bin/pytest -q tests/replay/compilation/test_parent_actions.py tests/replay/compilation/test_search_v5.py
.venv/bin/python -m cli.replay run --config configs/replays/ir-regression.yaml --manifest data/replay-regression-40.json --output .local/data/replay/selection-hints-rerun --workers 8 --no-progress
.venv/bin/python -m cli.replay audit --config configs/replays/ir-regression.yaml --output .local/data/replay/selection-hints-rerun --initial .local/data/replay/current --workers 8 --no-progress
```

定向行为/严格 fallback 检查 40 项通过，覆盖开局和生成顺序、提示缺失/不可用、显式位置、多选及已有绑定。真实来源先红后绿 1 项通过。修改的生产模块 mypy 与三个代码/测试文件 Ruff 通过。两轴静态审查 Standards 0 项、Spec 0 项，基线为本轮开始的工作区快照，未纳入其他未提交工作。

完整测试套件一次运行：821 通过、560 跳过、6 失败（80.87 秒）。6 项均位于既有未提交的 ingestion 本地 HTTP 测试，失败于沙箱禁止绑定 `127.0.0.1`，尚未执行被测传输行为；经自动审批在沙箱外仅重跑这 6 项，全部通过。未修改或提交这些 ingestion 文件，也未将跳过的原生 integration 项宣称为通过；本轮真实原生覆盖由上述定向回归及 40 来源发布验收提供。
