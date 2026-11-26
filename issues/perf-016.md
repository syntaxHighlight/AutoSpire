---
id: perf-016
title: 以已绑定的实时结算结果交接内存轨迹与资格
status: done
category: enhancement
triage: ready-for-agent
depends_on: []
parent: perf-013
---

已验收 · 2026-11-26。

内存实时采集为本进程生成的提交身份做额外查重，局后资格又核对刚生成的摘要和已绑定策略身份。在真实来源边界建立证明后，把类型化结算和原始槽资格直接交给消费者。保存实际可信的原生执行、失败、行为策略与完整性证据。 [B3 与 A3](../specs/release-path-cleanup-20261126.md#a3-内存结算与资格) · [现行结算](../src/autospire/collector.py#L353) · [资格入口](../src/autospire/qualification.py#L171)

- [x] 实时组的合法终局、槽顺序、已结算历史、行为概率和分数保持一致；同源身份无需经摘要 JSON 重验，实际归档所需凭据仍然完整。
- [x] 保留跨回复的原生修订重放、错槽、缺失行为、未知分数、未提交动作及取消失败的处理。已验证的辅助差分轨迹继续按同一资格语义交接和释放。

## 验证证据

实时资格直接消费已绑定槽和结算计数。采集账本仍验证跨回复的原生修订和命令序列，归档保持独立请求、时序和证明校验。错槽、缺失行为、未知分数、未提交动作和取消释放回归通过。两个原生小局验证了归档写入、共享目录和引擎复用。 [采集回归](../tests/autospire/test_collector.py) · [归档和资格回归](../tests/autospire/test_archive.py) · [正式与 debug 结果](../.local/release-path-implementation-20261126/README.experiment.md)
