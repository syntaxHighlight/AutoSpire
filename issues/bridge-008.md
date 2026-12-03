---
id: bridge-008
title: 减少公开帧与自动推进回执的传输重复
status: done
category: enhancement
triage: ready-for-agent
depends_on: []
---

本文引用的旧 Node 源码和用例可按[历史提交与文件回查方法](../reports/rebuild-evidence.md#node-诊断与历史用例)查阅。

`advance` 统一发布 v2。调用方提供当前 revision 和 1–32 的预算。响应记录起点 revision、停止原因和有序步骤，每步保存实际命令、完成状态和一个后继，有途中披露时附在所属步骤。起点由调用方持有，下一步从上一后继开始。旧请求附带的 `version` 对执行无影响。当时 Release `af178c5d…` 的普通模式实测仍为零步 119 B、两步 76,155 B，记录保存在 `.local/bridge-20261118/final-default-integrated.jsonl`。[总规格](../specs/sts2-cli-bridge-20261118.md) · [协议示例](../docs/engine.md#自动推进)

- [x] 零步复用起点。开始执行才构建比较快照；比较忽略 revision，保留对象内容、数组顺序、缺席/null 与数值。初始 Neow 在同一构建上预热及测量各 500 次，零步边界 1.00 µs、784 B／次，单独构建一次同帧快照 460.97 µs、82,744 B／次。[原生测量入口](../vendor/sts2-cli/tests/Projection.Checks/AutomaticAdvanceChecks.cs)
- [x] 实际 CLI 经战斗和逐项领取进入空奖励页。默认模式单请求串起空奖励页 → 地图 → 战斗，收件端验证每一步的合法强制命令和新 revision。policy 模式用预算 1 在地图停下，再继续一步到战斗。木雕选牌期间停于 pending。陈旧 revision 和错误预算在执行前拒绝，原状态可回读。`external`、`budget`、`pending` 有此定向采集实证；`terminal` 已在原生败北后验证零步并再次回读同一终局。`no_progress` 由结构比较组件与消费端反例验证，尚无自然触发样本。完整回执本身只证明发布过的各步骤，原生在步骤内部未向 v4 发布的临时披露单独记为缺口。采集入口（`tests/schema/tools/collect-bridge-evidence.mjs`） · 收件端验收（`tests/schema/cli-publication.mjs`）
- [x] 同一 `PAYMENT_PLAN` 样本中，242 项选择、194 个合法命令及 121 格的坐标与遮蔽在规范化决策内引用后逐字节相等。预热 200 次，5 组各 2,000 次的局部中位数，构建分配 695,648 → 591,864 B，156.51 → 133.81 µs。已露的图案还有单独的保真缺口。[006](bridge-006.md)
- [x] 默认与 policy 两份定向捕获取自同一 .NET 9.0.20 产物 `e251c53d189f4c83a71b1638710520bc62546aa8e39a5abb059f5ffd92eefcf9`，`ADVANCE-PROBE`、Ironclad、A0。默认的外部零步 119 B，两步 76,155 B；将相同决策链按历史重复字段重组，用相同 JSON 编码分别为 35,573 B 和 176,297 B。两步实际 RTT 11.24 ms。policy 两次一步实收 20,654 B 和 42,885 B（RTT 4.71、5.74 ms），待决零步 146 B。一次 RTT 包含引擎、传输、调度和客户端读取；序列化与进程内分配、真实收件及生产局各有独立观测边界。[消费端与在线成本](schema-015.md)

历史基线 `ee61633` 上同种子的 v1 两步实收 142,713 B。基线与新构建的公开字段、奖励行为都有差异。比较去重结构时使用上面的同一决策链重组对照。

Release `829753c9…` 和增量构建 `d980de47…` 的原生 JSON 行回归在同一外部决策依次省略 version、传 1、传任意字符串，所得 v2 零步回执及当前 revision 完全相同，随后仍能提交原有奖励选择。真实会话回归（`tests/schema/cli-session-native.mjs`）

两模式真实自动进场已验证 Whispering Earring 台词只出现在触发步骤。消费端也核对已完成的非终局步骤在发布内容全同而仅 revision 变化时立即停止。伪造后续步、预算或等待停止均无法成为可信推进。未观察到自然触发的无进展局。对白实帧回归（`tests/schema/native-dialogue.mjs`） · 停止规则反例（`tests/schema/cli-publication.mjs`）

首个强制步骤只在前后决策类型相同、需要检验 `no_progress` 时才序列化旧发布。之后的步骤复用上一步已有的后继 JSON。同一份原生空奖励页与地图实帧，各预热及测量 500 次：原先首步底稿分别消耗 282.42 与 293.02 µs，分配 56,760 与 58,080 B。阶段由奖励转地图、由地图转战斗时可直接判为不同，此处实测约 0.01 µs 和 0 B。测试核对执行动作后原发布仍逐字节不变，并保留同类型内容比较。该数据只衡量能够消除的一次旧帧序列化。[原生实现](../vendor/sts2-cli/src/Sts2Headless/AutoSpireAutomaticAdvance.cs) · [分配和停止条件回归](../vendor/sts2-cli/tests/Projection.Checks/AutomaticAdvanceChecks.cs)

在最终集成 Release `7fc42178…` 普通和紧凑会话中，分别以省略 version、version=1 和无关字符串请求推进，均返回相同 v2 成功回执，get_state 保持同一初始决策。采集与回读绑定原请求的 revision 和 max_steps；超出预算或提前宣告 budget 的回执无法形成可信后继。复用 9 份真实 v2 推进回执验证原有 external、pending、budget 停止语义。实时验证（`tests/schema/cli-session-native.mjs`） · 读取边界（`src/schema/cli-publication.mjs`）

普通协议与紧凑协议均忽略请求里的 `version`，只使用实际起点修订和步数预算。当前实现直接复用 `LegalAction` 已经构造的命令与标量参数。相同阶段比较按 JSON 数值处理 `1` 与 `1.0`。实测同一条强制地图旅行命令的取参，旧的 JSON 快照、解析和重组为 5.55 µs／1,432 B，直接访问为 0.04 µs／0 B（各 500 次预热、500 次测量）。这项测量仅含取参。两步真实地图链和事件完成页的单步 `advance` 均已验证。[定向比较](../vendor/sts2-cli/tests/Projection.Checks/AutomaticAdvanceChecks.cs)

## 在线训练接入

在普通帧的独占训练会话中，采集器先识别三类可能自动推进的当前命令，由原生 v2 决定能否执行及实际停止点。每个确认步骤借用前一快照，归档一次后继。批次只记录一次协议时序，自动步骤的 `behavior` 为空，读回以 `automatic` 标记其来源。历史仍提供这些步骤的所属披露。当后段发生故障，v2 响应标明 `interrupted`，前缀继续归档，当前通道封存。现有普通动作归档仍可读取。 会话（`src/schema/cli-session.mjs`） · 采集（`tests/schema/tools/measure-online.mjs`） · 冷读（`src/schema/cli-live-run.mjs`）

固定原版 `9cb4f1ad…`、Release `9259ac29…`、Ironclad A0、隔离空档。诊断策略在新种子 `RL-V2-BRIDGE-02` 上得到 82 条普通动作和三条 v2 命令。三批各有两个真实后继，分别从修订 25、53、70 开始。冷读恢复全部 88 个连续后继，其中 67 个为实质策略决策，六个自动步骤的行为概率为空，末步由 `player_death_completed` 确认败北，胜败标签为 0。归档保存在本机 `.local/bridge-20261118/online-advance-v2-policy-probe.jsonl`，归档前缀 SHA-256 为 `bccacc9cea9cd5095b05c334809bdfe346760536095668729f067500dba1071a`。同目录保存诊断策略 `online-advance-v2-play-first.mjs`。这个样本验证接线，正式策略吞吐由 015 跟踪。

复用原生测试场景的空奖励页，分别在普通模式中令第二步返回故障、在紧凑模式中令第二步观察投影抛错。两种方式都交付唯一已确认的地图后继、所属进度和故障原因，并拒绝读取、重发或复用该局。零步故障保留原错误响应。 [原生故障注入](../vendor/sts2-cli/tests/Operations.Checks/NativeAutomaticAdvanceFaultChecks.cs) · 会话回归（`tests/schema/cli-session.mjs`） · 归档顺序回归（`tests/schema/cli-live-run.mjs`）
