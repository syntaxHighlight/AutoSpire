---
id: bridge-011
title: 让正式 GRPO 采集复用健康引擎进程
status: done
category: enhancement
triage: ready-for-agent
depends_on: []
---

正式采集目前要求每槽新进程，C# 已能在可信终局后清理并从隔离档案开下一局。把复用落实到有界 worker 池，并将样本资格和进程健康分开。[规格 B1／A2](../specs/grpo-runtime-io-20261122.md#b1-引擎进程与样本资格)

- [x] 同一 worker 按计划领取多个槽并能跨兼容组继续服务。核对独立开局、槽、策略随机流、空历史和档案基线。允许池内只读预检并绑定首次实际开局回执，避免每组另起进程传输整份目录。
- [x] 可选计时缺失有独立统计和有界收集。局部写入或验证失败记录为样本失败，只有 C# 能确认健康终局与成功清理时才允许续开。原生故障、超时歧义和清理失败使 worker 退役，原槽身份和资格可追溯。
- [x] Swift 小组回归涵盖混合冷暖开局、续开、失效及重新加载。以原生生命周期检查验证隔离和退役，再用实际 GRPO 小组证明槽数大于进程数时仍可提交更新。按阶段报告冷暖开局。

真实验收首轮 2 次冷启、10 次复用，第二轮 12 次复用，两轮 worker ID 相同。24 局的实际原生开局回执都与归档身份一致。四个原生生命周期用例和混合冷暖组重读、篡改回执拒绝、timing 缺失的 Swift 回归通过。另一次 16 局组的原生超时样本验证了进程退役与整组排除路径。[实局数据](../.local/grpo-runtime-io.BPCEyA/qualified-throughput.json) · [原生进度隔离](../.local/grpo-runtime-io.BPCEyA/lifecycle_progress_isolation.log)
