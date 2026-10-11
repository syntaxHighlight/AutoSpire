# 任务 05：跨幕与选牌恢复迭代

日期：2026-10-11。承接[第一阶段](regression-v1.md)，按用户授权继续恢复旧胜利。固定 135 条来源、旧 13 条完整胜利及原生引擎均沿用原基线；没有切换默认入口或更改训练配置。

## 修复范围

- 将记录器的累计楼层按来源 act 起点换算为幕内楼层，统一导航、检查点和恢复点；原始来源位置不变。跨幕恢复使用原生 `entry_act_floor`。
- 商店先执行已有 `remove_card`，再复用选牌绑定；后到的删牌付款记录作为已完成选择的结果处理。已有实例映射时不再要求来源与原生选项排序相同，仍检查牌名、升级及唯一候选。
- 战斗结束沿同房间 effect 尾部读取绝对资源事实，在下一选择/控制边界停止，修复被 block 等被动记录隔开的战后治疗；没有按卡牌或遗物重写游戏规则。
- 将特殊卡牌奖励、弃药水接入既有领取和药水绑定分支。三处离房共用一个函数，处理地图选择之后才写出的奖励 skip。
- 复用 `replay.evidence.source_ending.architect_ending_dialogues` 识别完整、线性的 Architect 剧情尾部；仅原生已到 PROCEED 时略过额外文本对话。原生 PROCEED、真实胜利和来源最终状态仍须通过检查；插入游戏效果的反例不能完整发布。

生产代码仅修改现有 compiler/runtime/artifacts，新增一项共享语法依赖到冻结清单；没有增加框架、第三方依赖或新的执行核心。旧解析器与旧测试未因本轮清理而删除。

## 结果与旧胜利对照

135/135 条已运行，95 条发布 IR：1 条完整胜利、94 条已验证前缀；40 条无可发布前缀。战斗覆盖从 311 增至 400（+89，+28.6%），25 条来源增加、110 条不变，没有来源的已验证战斗数下降。

旧 13 条完整胜利恢复 1 条，另外 12 条仍是最终替换阻塞。恢复的 `6f7d841fbdf0bb23` 完成全部 18 场战斗和来源末尾 s3681；来源末尾记录为 left_run，胜利依据是原生 PROCEED 后的 game_over/victory，以及来源最终 HP、最大 HP、牌组、遗物和楼层核对。没有把来源 win 标签当成胜利证明。

| 来源 | 旧 / 上轮 / 本轮战斗 | 本轮已验证末尾 s | 中断 s | 当前状态或阻塞 |
| --- | ---: | ---: | ---: | --- |
| `0f1a9471aa476d7e` | 23 / 0 / 0 | — | 8 | 首层重载，尚无原生房间恢复点 |
| `131b42cfb6735c36` | 22 / 6 / 6 | 1308 | 1495 | 动态敌人目标绑定 |
| `3525385eadf486e6` | 26 / 9 / 11 | 2457 | 2463 | 第二幕 SELF_HELP_BOOK 事件中重载，未捕获事件恢复点 |
| `414733154b599551` | 24 / 3 / 6 | 617 | 733 | PHROG_PARASITE 生成的 WRIGGLER 目标绑定 |
| `4347c05e2a021ef8` | 27 / 3 / 3 | 330 | 335 | mimicked 休息治疗的派生记录 |
| `4ee455089e2ee6e2` | 26 / 9 / 12 | 1903 | 1908 | 两次恢复已通过，随后药水身份歧义 |
| `5c6fb5010047b9f3` | 22 / 0 / 0 | — | 8 | 首层重载，尚无原生房间恢复点 |
| `6f7d841fbdf0bb23` | 18 / 6 / 18 | 3681 | — | **完整原生胜利** |
| `7a05e01fa30acc3b` | 24 / 2 / 7 | 937 | 942 | 选择取消 decline 尚未接通 |
| `94bacdd4281eae92` | 26 / 0 / 0 | — | 92 | 战斗内 STRIKE_SILENT 选牌绑定 |
| `c323ab6941984e44` | 22 / 6 / 6 | 901 | 907 | 两个金币奖励候选均能通过关底，歧义未消除 |
| `efaf44acaa9206fd` | 17 / 1 / 3 | 447 | 452 | 休息选牌取消后的 decline 尚未接通 |
| `ff865c381e668d75` | 21 / 2 / 2 | 285 | 385 | 牌组关底 LETHALITY 升级冲突，仍拒绝发布冲突之后的数据 |

下一轮优先调查动态敌人绑定（本轮 24 条中断，其中 2 条旧完整胜利），其次是选择取消和派生休息。首层/事件重载单独核实原生能力；药水及奖励多候选不能任意选一个。达到一条完整胜利证明了跨幕到终局的管线可工作，但不足以支持直接切换旧管线或宣称胜利训练数据已充足。

## 独立复播与覆盖

95/95 发布包均通过独立进程复播：禁止原始日志读取、旧执行核心、编译器和搜索导入，逐包摘要与战斗数一致；40 条未发布包单列。首条胜利的隔离终局为 act3/floor15、game_over、victory=true、HP9/96，最终牌组和遗物亦通过来源检查。

可监督完整动作由 7,634 增至 10,379（+2,745），没有来源的该项覆盖下降。与旧 37,532 样本对齐后，9,097 项动作和规范化观察相同，0 项对齐差异，1,282 项新动作及 28,435 项旧样本未对齐。离房合并后 `leave_rewards` 归属真实离房来源、`skip_reward` 仍归属 skip；上轮奖励面板差异相关动作不再按原序号对齐，不能用本轮“0 对齐差异”宣称它们已等价。

相对旧基线 1,272 场战斗，仍有 94 条来源战斗覆盖减少、36 条相同、5 条增加。剩余 134 条不完整来源分类：123 条尚未支持或绑定未解决、10 条来源关底冲突、1 条原生执行错误；没有预算耗尽，也未将实现缺口推定为来源损坏。

| 成本口径 | 秒 |
| --- | ---: |
| 首次批次墙钟（2 worker） | 340.59 |
| 首次编译累计 | 399.07 |
| 首次独立验证累计 | 238.26 |
| 首次 worker 累计 | 644.55 |
| 后续 IR 重放核心累计 | 284.53 |
| 后续独立进程累计 | 309.87 |
| 额外审计墙钟（2 并发） | 171.03 |

累计时间不是并行墙钟；首次发布至少执行编译和验证两次。测试并行带来竞争，本表不作纯性能基准。

机器报告：`.local/data/replay-ir-runs/victories-05-iteration2/regression.json`，SHA256 `1e6b0abeaddac3c7b2cf162c4c3edbd8b83ea55b80f182a9695f82bfd31f65a2`。compiler 身份 `0055dd012b375784a037339b5b6913de55e61d03fb086633c67aa7dd71a94e86`；engine 身份 `be42630b7d5c58c739bba58f3c59562ec28812ef9c3de94d862111169a59919e`。配置、来源/旧样本哈希、执行身份、逐来源边界与中断证据包含在报告内。

## 复现与证据

```sh
export AUTOSPIRE_ENGINE="$PWD/.local/data/replay-ir-foundation-v1/baseline/engine"
export AUTOSPIRE_DOTNET="$PWD/.local/runtime/dotnet/dotnet"
export UV_CACHE_DIR=/private/tmp/autospire-uv-cache
uv run --project . python -m autospire.replay_next run \
  --output .local/data/replay-ir-runs/victories-05-iteration2 \
  --workers 2 --worker-timeout 240
uv run --project . python scripts/maintenance/replay_ir_regression.py \
  --run .local/data/replay-ir-runs/victories-05-iteration2 \
  --initial .local/data/replay-ir-runs/victories-05-final \
  --output .local/data/replay-ir-runs/victories-05-iteration2/regression.json
```

首次批次无缓存；后续重复上述命令会复用包。运行中同时执行测试，时间仅作为本轮成本，不用于声称性能改进。隔离审计、旧样本对齐及未对齐项口径沿用第一阶段；本轮补充终局 `victory` 字段，并将完整结束排除在失败分类之外。批次中完整结果的 `error=source_eof` 是既有结束原因字段，不代表编译失败。

## 验证与审查

- 新管线 17 项定向测试最终全部通过。首轮 16 项通过、1 项失败来自旧批量断言 `native_result is None`；该来源现已通关，更新断言后重跑受影响的 2 项通过，同时验证了结尾夹入游戏效果不能发布完整 IR 的反例。日志：`.local/data/replay-ir-runs/iteration2-targeted-tests.log`、`iteration2-final-targeted.log`。
- 全量测试：**5,061 通过、19 失败、2 跳过，1,044.48 秒**。19 个失败用例的集合与第一阶段完全相同，没有新增失败；仍涉及已有架构依赖、旧转换器和原生证据探针，不能将全套称为通过。日志：`.local/data/replay-ir-runs/victories-05-iteration2-full-tests.log`。
- 全量命令沿用第一阶段固定引擎和环境：额外设置 `DOTNET_CLI_HOME="$PWD/.local/runtime/dotnet-home"`、`NUGET_PACKAGES="$PWD/.local/runtime/nuget"`，执行 `uv run --project . pytest -q --tb=line`。本轮只跑一次全套。
- 新管线 9 个文件 mypy 通过；涉及的生产、测试与审计脚本 ruff 及 diff 检查通过。当前实现身份与正式回归冻结身份一致。
- `code-review` 两轴分别审查：Standards 0 项实质发现；Spec 0 项实质发现。审查和全量证据均未解除剩余 12 条旧胜利的替换阻塞。
