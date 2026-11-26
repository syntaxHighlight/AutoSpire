---
id: swift-005
title: 跑通 Swift 多局在线采集与故障隔离
status: done
category: enhancement
triage: needs-triage
depends_on: [swift-004]
---

Swift 采集入口直接连接原生会话、诊断策略及归档读写。[迁移规格 B4／A5](../specs/node-to-swift-20261120.md#b4-在线调度与故障隔离) · [Swift 实现](../swift/Sources/AutoSpireBridge/OnlineCollector.swift)

- [x] Swift 直接运行 C# 并完成单局和双通道采集。每局身份、历史和抽样独立，同来源目录与资产按身份复用。
- [x] 定向测试覆盖逐项和批次选择、整批或单行错误隔离，以及原生计时缺失时继续通信。实录中断归档保留了失败原因和已确认前缀。[采集测试](../swift/Tests/AutoSpireBridgeTests/CollectorTests.swift)
- [x] 双通道均完成可信终局并归档，然后复用对应进程开始第二局。两次复用均有每局初始化档案的来源证明。
- [x] 双通道组共 4 局达到可信终局、248 个合格实质决策，原生计时零缺报。引擎 `1ec2e383…`，游戏 `9cb4f1ad…`。单局验证已完成 Swift 冷读与 MLX 更新。

双通道验证使用 `PATH=/usr/bin:/bin` 直接运行 Swift 可执行文件，组摘要位于本机 `.local/swift-group-verify.dPGGih/summary.json`，SHA-256 为 `a500f24644a6753df0d6ee2ccb505bc5aca9ea0fa15b98538798fa699f27bf17`。正式模型吞吐继续由 [schema-015](schema-015.md) 验收。
