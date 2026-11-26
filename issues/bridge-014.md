---
id: bridge-014
title: 重叠逐局采集、归档核验与训练输入准备
status: done
category: enhancement
triage: ready-for-agent
depends_on: [model-012]
---

组尾顺序重读所有轨迹并准备整组输入。将唯一一次核验移到逐局完成后的 CPU 任务，与后续引擎采集重叠。 [逐局流水线 B2](../specs/grpo-cpu-gpu-pipeline-20261122.md#b2-同轮逐局采集核验与准备)

- [x] 完成槽先归还引擎，交出受限深度的归档证据和准备任务。核验结束后按原槽归集，整组资格、得分、失败归属和恢复验证与现行语义一致。
- [x] 用可控延迟证明慢核验时后续槽仍能执行，覆盖共享资产读取、短写、迟到、取消及冷回退。CPU 打包复用已核验列，保留唯一的权威轨迹。

归档写验融合、独立热点资产缓存和进一步 IPC 减少拷贝保留为后续实验。采用写验融合时仍需对成功写入的字节及恢复读回做等价验收。 [验收 A2](../specs/grpo-cpu-gpu-pipeline-20261122.md#5-验收与测量)

## 当前证据

- 在隔离的 CPU Swift 包中运行 `AutoSpireBridgeTests`，74 项通过。挂住原槽 0 的核验后，原槽 1 仍能完成采集和准备。迟到结果按原槽归集，截断的归档与串行路径给出一致的资格报告，准备错误单独归属。取消停止新增采集或核验，并在退出前等待策略清理。超预算单档独占准备额度，串行模式在所有采集结束后按原槽核验。 [流水线回归](../swift/Tests/AutoSpireBridgeTests/ArchiveTests.swift)
- 共享资产并发读写保持单份已发布行，截短文件会导致读失败。既有测试同时覆盖归档写失败、回执和摘要篡改、可信恢复、暖开证明及同槽冷回退门槛、原生失联及已确认动作不得重复写入。 [采集回归](../swift/Tests/AutoSpireBridgeTests/CollectorTests.swift) · [会话回归](../swift/Tests/AutoSpireBridgeTests/SessionTests.swift)
- 实时核验与恢复复用同一个逐槽资格入口。正式三轮均获得合格组并完成更新。第三轮的 32 次正式读回均只读取一局，30 局的核验与准备在最后一局结束前完成，采集后的流水线尾部为 1.26 秒。另有 31 次暖开和一次同槽冷回退。 [第三轮组摘要](../.local/grpo-pipeline-validation.hJJ29d/candidate/experiment/rollouts/attempt-3/group-1/summary.json) · [采集入口](../swift/Sources/AutoSpireBridge/OnlineCollector.swift)
