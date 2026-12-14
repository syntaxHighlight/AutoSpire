---
id: batch-007
title: 用同一决策记录完成在线采样与训练更新
status: done
category: enhancement
triage: ready-for-agent
depends_on: [batch-003, batch-005, batch-006]
parent: null
---

# 用同一决策记录完成在线采样与训练更新

本轮已确认。见[训练批次规格](../specs/rust-training-batches-20261212.md)第 7 组验收及 [ADR-0012](../docs/adr/0012-rust-training-batches.md)。

接通 Rust 就绪队列、策略批量回交、历史、后继、Critic 与 RLOO。先使用审核样例验证整条链路，移出训练热路径上的逐帧 JSON 和逐实体 Python 拼装。

## 验收

- [x] 7a 不同局乱序完成仍按修订路由，重复提交不会二次推进。强制结算、截断和可信终局分别计数。多局采集完成一次真实更新。
- [x] 7b 同权重重排批次后合法域、行为 logP、监督掩码与在线记录按约定精度一致。跟踪显示训练重算未重新解释原始游戏 JSON。

- [x] R7 按[原生决策、采集调度与训练重算](../specs/native-rollout-contract-20261212.md)中的同编号场景核对结果。

## 验证入口

从 tests/autospire 下的对应测试扩展，按规格执行适用检查。重点覆盖 test_recipe_collection.py、test_online_training.py、test_recipe_policy.py。记录输入、结果和未覆盖范围。

## 证据

[队列](../tests/autospire/test_native_batch.py)覆盖乱序 ID、容量、工作量上限和尾批。执行成功后丢失回执的注入测试验证重试被拒且相邻局能继续。采集测试核对强制推进和历史。CPU 和 MPS 各以两局完成真实更新，开启 debug-validation，首轮行为误差小于 5e-7。[集成验收记录](../reports/training-batch-validation-20261212.md)
