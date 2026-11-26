---
id: pymlx-002
title: 在 Python 建立直接 C# 引擎会话
status: done
category: enhancement
triage: ready-for-agent
depends_on: [pymlx-001]
parent: pymlx-000
---

已发布 · 2026-11-23

提供 Python 原生会话。给定引擎构建、档案来源及种子，返回可归属于指定原槽的权威开局和决策回复。供诊断采集和在线训练共用。 [规格 B1、A2](../specs/python-mlx-migration-20261123.md) · [Protobuf 契约](../specs/scene-action-schema-20261117/protobuf.md) · [会话和生命周期](../specs/grpo-engine-lifecycle-20261122.md)

- [x] 用官方 `Struct` 和标准子进程接口实现现行帧往返。覆盖引擎/目录/发布配置核验、序号关联、负载上限及损坏夹具，记录 3.14t 实际解码后端和分段成本。
- [x] 真引擎验收冷开、正常复用、槽及档案隔离。明确未开始的暖启动可同槽冷回退一次。
- [x] 超时、取消、半帧、失联和未知结果覆盖命令阶段与预承诺槽。复用旧进程池的启动中取消和旧所有者隔离用例，补测迟到回调和重复归还。在 free-threaded 环境验证进程退役及未知结果的单次执行记录。

真实 C# 冷开、暖复用、EventRoom/MapRoom 与原生身份核验，以及半帧、错误回执、取消、超时和未知结果等定向用例共 20 项通过。3.14t 的官方 Protobuf 纯 Python 后端在同一 39,077 字节样本的解码中位数为 62.12 ms，Buf Rust 为 0.92 ms，分帧约 0.003 ms。编译官方 upb 后导入会启用 GIL。 [传输](../src/autospire/transport.py) · [会话测试](../tests/autospire/test_engine.py) · [线协议测试](../tests/autospire/test_engine_transport.py)
