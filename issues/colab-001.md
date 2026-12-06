---
id: colab-001
title: 在 Colab Linux 会话准备并验证 C# 原生引擎
status: todo
category: enhancement
depends_on: []
---

已发布 · 已授权实施 · 2026-12-06

交付从干净 Colab CPU 会话建立原生采样环境的流程。使用可追溯的主仓及子模块源码、Linux .NET 9 和当前校验要求的游戏 build。游戏文件由维护者从授权私有位置提供。用 VM 本地盘运行 C# 引擎，复用现有 Protobuf 和 Python 会话。此工单提供在线集成所需的源码与原生输入交接方式。 [规格 B1、A1](../specs/colab-online-training-20261206.md#b1-新会话准备和真实引擎)

- [ ] 干净 CPU 会话可以按准备流程构建并启动实际引擎，记录加载的程序集和定义目录身份。
- [ ] 在 CPU 会话用 `autospire collect` 的默认诊断策略读取配方、提交合法动作并在代表性样本上取得可信终局。缺失或不匹配的游戏文件有明确的启动错误。
- [ ] 使用文档给出环境重建、源码快照、私有输入和原生诊断入口。真实输入位置及授权在运行前由维护者确认。 [现行引擎文档](../docs/engine.md#构建与执行)
