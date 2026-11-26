---
id: ADR-0006
date: 2026-11-23
status: accepted
deciders: [项目维护者]
supersedes: [ADR-0004]
superseded_by: null
---

# C# 执行引擎，Python 承接在线采集和 MLX 训练

[ADR-0004](0004-csharp-engine-swift-training.md) 将采集和训练放在同一进程，减少了 Node 与 Swift 之间的调度边界。AutoSpire 已有 Python MLX 内核和记录嵌入，Python 与 Swift 都能调用项目的 Metal 场景内核。维护者选择将采集、策略、模型和训练全量迁入 Python，以同一工具栈进行模型和运行开发。

Python 直接启动 C# 引擎并消费现行 Protobuf 协议。C# 继续负责原生规则、公开事实、合法动作、强制结算与回执。宿主使用 CPython 3.14t，自然启动并导入运行依赖后 GIL 保持关闭。标准库、Protobuf 兼容库和 MLX 公共接口承担通用能力。CPython 3.14t 当前使用锁定的 Buf Rust Protobuf 后端，它保持 GIL 关闭并通过真实 C# 协议对照。项目维持场景 schema、真实历史和完整动作的现行语义，并在训练进程内调用 MLX 与原生 Metal 内核。

2026-11-25，维护者授权增加 C# 直接生成二进制模型列的显式执行选项。Python 安装有身份的词表、数值规则及已核验静态定义参数，C# 从真实公开决策投影已覆盖记录，沿原有回复发送列及复用引用；Python 用只读 NumPy 视图消费。模型权重、自动微分、策略采样、动作归一化和训练提交仍由 Python/MLX 承担。未覆盖的记录、历史和差分继续现行 Python 处理，不据局部列外移声称完整字段图已经移出。保持现有 IPC，不增加 Rust 中转或共享内存协议；该路径当前未取得整轮净收益，默认关闭。[实施与证据](../../issues/bridge-021.md)

以同权重固定输入和真实训练验收切换，收尾移除被取代的运行路径。保留具有独立证据价值的原生样本与检查。此记录确立迁移目标。切换前由 ADR-0004 记录在用主线，切换范围以[迁移规格](../../specs/python-mlx-migration-20261123.md)为准。

## 2026-11-26 后续实施决定

下一版 Python 在线路径由 C# 发布全量公开实体数值列并管理可引用资产，Python 宿主索引只读列缓冲供在线请求、轨迹和训练计划共享，MLX 执行策略及训练。沿用现有 IPC，迁移完成后替换生产的结构化公开实体与部分模型列附件。上文 2026-11-25 的配置和实测对应切换前基线。 [性能规格](../../specs/online-training-performance-20261126.md#b2-c-全量公开实体数值列)
