# 懒绑定 IR 构建与独立复播验收

日期：2026-10-14。规格为 `.scratch/replay-ir-execution/spec.md`，工作区起点快照为
`/tmp/autospire-ir-start`。本报告针对该工作区上的本轮增量，不把 HEAD 当作实现起点。

## 交付

- 构建器按来源顺序消费对象，只约束当前动作需要的身份、类型、升级与操作参数。
  来源房间 HP、金币、整副牌组、未消费生成尾部及来源胜利标签不作为执行门槛。
- 歧义选择保留到后续动作，绑定失败或原生明确拒绝触发有界 DFS；来源结构错误和
  基础设施错误不排除候选。共享次数、距离和时间预算，保留最远的单一路径完整操作前缀。
- IR v5 将自动动作固化为普通显式命令，来源恢复为 capture/restore。
  搜索重启不进入 IR；复播器不导入来源、搜索、自动策略或模型编码模块。
- 原生 replay_action 共用游戏命令执行通道，回执报告实际执行、父操作完成及成功结算战斗。
  package v2 / records v3 使用独立新会话的实际结果验收，不产生监督资格或训练数据。
- 外部摘要比较规范化公开状态、完成回执、父操作、连续性、保存内容及恢复协议。
  存档根层 save_time/start_time/run_time 经逐字段实测确认为时间元数据，仅排除这三项；
  RNG 和其他存档数据仍参与摘要，私有内容不进入玩家观察。

## 固定来源与复现

固定集合为 `.scratch/engine-optimization/regression-set.json` 的 40 条来源，
起点数据校验见 `.scratch/replay-ir-execution/baseline.json`：40/40 内容哈希匹配。
原生候选位于 `.local/data/replay-ir-execution/engine`，由 vendor 源码覆盖到隔离引擎后构建；
没有替换默认 vendor 的历史二进制。

最终运行目录为 `.local/data/replay-ir-execution/accepted`，保存逐来源结果、冻结代码身份和包。
配置为 4 workers、search_limit=64、reload_limit=40、backtrack_limit=256、worker_timeout=240。
构建和独立复播耗时分别报告；并行累计时间不能当作墙钟时间。

```sh
.venv/bin/python -m autospire.cli.replay run --config .scratch/replay-ir-execution/regression.yaml \
  --output .local/data/replay-ir-execution/accepted --no-progress
.venv/bin/python -m autospire.cli.replay audit --config .scratch/replay-ir-execution/regression.yaml \
  --output .local/data/replay-ir-execution/accepted --no-progress
```

最终 40/40 包通过内置独立复播，8 胜利、32 前缀、591 场原生成功结算。
墙钟 242.27 秒；累计构建 580.04 秒、累计独立验收 267.65 秒。
停止点为 28 条预算耗尽、3 条药水来源回执冲突、1 条事件选项无匹配。
额外禁止来源/搜索/自动策略/模型模块的隔离复播 **40/40 passed**，审计错误 0。
审计墙钟 74.49 秒，累计复播 268.10 秒；结果见该目录的 regression.json。

## 差异解释与交接

旧基线为 27 胜利、13 前缀、851 场，旧数字依赖历史验证与计数口径。
新 completed_combats 只计原生成功 EndCombatInternal，恢复弃用分支不计入；死亡不冒充成功结算。
不同候选得到不同可执行路径允许发生，不能用来源路径逐动作一致作为验收要求。
预算耗尽、来源适配停止和真正的不确定性分别报告，完整胜利数量不是本票的通过门槛。

剩余来源适配及搜索覆盖归 replay-rewrite 05；训练消费接口归 rewrite 06 / replay-sequences，
v6 来源支持归 rewrite 08。本轮未启动训练、未改变模型或 tokenize，也未扩跑 399 条来源。
历史包、冻结运行时和原始数据保留。

## 审查与检查

Standards 轴：无标准或代码异味发现。附带发现的验收故障误标已修复：摘要差异/原生拒绝
为 nondeterminism，其他验收故障为 infrastructure。

Spec 轴：休息选项误按位置绑定、保存内容未纳入验收两项已修复并复核通过。
休息动作按选项含义绑定，来源位置只用于来源回执对齐；包含 COOK/HEAL 重排测试。
保存摘要测试覆盖隐藏 RNG 差异、时间元数据及恢复 epoch。

当前定向检查：165 项非 integration 测试、3 项真实来源恢复测试通过；
相关 Ruff 与 mypy（22 文件）通过。原生隔离构建成功，保留 9 项既有警告。
全套第一次运行 1034 passed、2 skipped、123 failed、206 errors；大量失败由 SDK 写入
受限的默认 ~/.dotnet 目录引起。已设置工作区 DOTNET_CLI_HOME/NUGET_PACKAGES，
仅重跑 329 个失败/错误项，得到 **315 passed、14 failed，1386.29s**。
其中 6 个本机 HTTP 用例在允许本地端口后全部通过；配置默认值与存档玩家状态比较各 1 项
已修复并通过定向检查；3 个旧整房间拒绝用例随取消的职责移除，完整操作前缀由新公开接口测试覆盖；
1 个自动推进回执兼容问题修复后相关 44 项通过。最终仍保留 2 项已知既有失败：
`test_native_owned_choice_lifecycle[nested_begin]` / `[entropy]`，分别为 borrowed discard cause
元数据断言，已在 engine-optimization-final.md 记录为此前存在的问题。未修改这些元数据实现。
不能宣称全仓绿色，也没有为修复环境/接口问题再次重跑整个测试集合。

最后工作区非 integration 回放/配置检查 **213 passed、24 deselected**；
原生恢复 3 passed、本机 HTTP 6 passed、存档回执定向 1 passed。

## 提交候选验证

用户已授权审查并纳入必要前置。仅纳入新 CLI 所需的来源预检、进度组件与配置，
以及复播使用的原生休息/选择/奖励/完整操作适配；选择元数据扩展仍保留工作区。
两条审查线复核这些前置均无新增发现。隔离提交副本构建成功（16 项既有警告，含
Godot stubs 的全量重建警告），167 项单元/架构检查、33 项真实引擎检查、25 文件 mypy 通过。
40 集数据属于前述冻结工作区身份；上述较小提交副本验证单独记录，不改写冻结包身份。

全套重跑发现旧 automatic advance 最外层帧被追加新 replay_operation 后与步骤快照
不一致。已禁止向 advance 响应追加此字段，继续使用自动协议已有的步骤完成回执；
新显式命令和恢复协议保持不变。该修复的旧自动推进及新 IR 定向检查 **44 passed**，包括独立包复播。

原生提交：`d133770`（执行协议及必要前置）、`1c76779`（自动推进兼容修复）。
主仓库仅提交本轮增量及审查通过的必要前置；其他既有工作区改动保留，未推送远端。
