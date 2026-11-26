---
id: pymlx-001
title: 建立 Python 工程入口并冻结迁移基线
status: done
category: enhancement
triage: ready-for-agent
depends_on: []
parent: pymlx-000
---

已发布 · 2026-11-23

为后续传输、schema 和设备实现提供 Python 包、测试调用方式和可复核的参考输入。现有 Python 内核、记录嵌入及已验轨迹优先复用。验证组清单和参考权重须对应实际使用的 Swift 构建，当前工作区有未跟踪实现。 [规格 A1](../specs/python-mlx-migration-20261123.md) · [当前固定回放清单](../.local/grpo-gru-muon.9s8MVu/best-device-memory/invocation.json) · [当前实局基线](../.local/grpo-protobuf.lbr1xF/fast/matrix-summary.json)

- [x] 以已实测的 CPython 3.14.10t 和 MLX 0.32.4 为初始候选，借旧 uv/Hatchling 配置版式，锁定最小依赖和包数据。记录各依赖在 3.14t 的来源、实际后端及导入后 GIL 状态，覆盖真实设备小型运行和 CPU 测试入口。
- [x] 记录基线来源、配置、实际启动权重、可信组摘要与分层样本索引，核对参考证据可被现行入口查询。固定权重交接和数值对照可使用独立夹具，常规测试具备明确的输入来源。
- [x] 建立入口、有效断言、资源、活跃引用和待清理项的迁移清单。沿规格里的 Git 来源表确定旧代码的复用部位，记清选用的成熟组件和项目仍需自维护的逻辑。标清验证输入、历史证据和可重建产物的所有权。

uv 锁定 CPython 3.14.10t、MLX 0.32.4、NumPy 2.5.5、Buf Protobuf 0.7.0 和 rfc8785 0.1.4。真实 Metal 与原生协议运行后 GIL 保持关闭。独立安装的 wheel 含 4 个 Metal 核心资源。 [实际源与二进制指纹](../.local/python-mlx-migration/swift-reference/frozen.sha256) · [固定回放](../.local/python-mlx-migration/swift-reference/fixed-input.json) · [在线基线](../.local/python-mlx-migration/swift-reference/live-input.json)
