---
id: perf-003
title: 验收引擎终局修复和进程复用的训练吞吐
status: done
category: enhancement
triage: ready-for-agent
depends_on: [bridge-012, bridge-013]
---

20–30 ms 量级的暖开和约 1 秒的冷开差距，以及两次足以淘汰整组的 10 秒原生超时，分别需要通过局部配对和正式训练测量。 [证据与验收 A4](../specs/grpo-engine-lifecycle-20261122.md#5-验收与测量)

- [x] 小样本分别测量同配置冷暖开局、非终局清场、真正超时、退役和冷回退。核对原生正常动作路径以及暖开命令和目录 I/O 数量。
- [x] 约 40M BF16 使用固定计划和现行奖励跑五分钟内的实际训练。16 局组在 117.6 秒中提交一次含 951 个策略决策的 GRPO 更新。32 局确认 1,636 个策略决策，参数更新未在剩余时限内提交。两组共用 295.7 秒，44 次暖开，4 次冷开，零次未确认原生结果。

配对原生暖开 18.5–32.3 ms，冷开 885.6–898.3 ms，另需 101.6–103.1 ms 到 `ready`。16 局端到端 8.09 策略决策/秒、0.51 已提交组/分钟。上次 16 局只提交了差分更新，本次另外进入策略更新，一并报告各阶段时间。 [配对开局](../.local/grpo-engine-verify.isYLUH/native-start-timing.jsonl) · [实训统计](../.local/grpo-engine-verify.isYLUH/throughput.json)
