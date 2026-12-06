---
id: colab-001
title: 在 Colab Linux 会话准备并验证 C# 原生引擎
status: done
category: enhancement
depends_on: []
---

已发布 · 已授权实施 · 2026-12-06

交付从干净 Colab CPU 会话建立原生采样环境的流程。使用可追溯的主仓及子模块源码、固定的 Linux .NET 工具链和当前校验要求的游戏 build。游戏文件由维护者从授权私有位置提供。用 VM 本地盘运行 C# 引擎，复用现有 Protobuf 和 Python 会话。此工单提供在线集成所需的源码与原生输入交接方式。 [规格 B1、A1](../specs/colab-online-training-20261206.md#b1-新会话准备和真实引擎)

- [x] 干净 CPU 会话可以按准备流程构建并启动实际引擎，记录加载的程序集和定义目录身份。
- [x] 在 CPU 会话用 `autospire collect` 的默认诊断策略读取配方、提交合法动作并在代表性样本上取得可信终局。缺失或不匹配的游戏文件有明确的启动错误。
- [x] 使用文档给出环境重建、源码快照、私有输入和原生诊断入口。真实输入位置及授权在运行前由维护者确认。 [现行引擎文档](../docs/engine.md#构建与执行)

2026-12-06 在 Colab CPU 会话完成 `net9.0` Release 构建和 CPython 3.14.10t 锁定安装。用 Steam `public-beta` build `24724944` 的 Linux x86-64 原件与 .NET 9.0.23 采集 `COLAB-CPU-01`，10.71 秒取得可信终局，包含 47 个实质决策和 52 条已验证原生推进。定义目录与 Mac 的 `8944b4cd…` 一致。启动对照已核实缺失 DLL 和 ARM64 DLL 均被拒绝。源码快照、清单和输入摘要已放入获授权的私有 Drive，完整采集清单保留在本机 `.local/colab/linux-native-terminal.json`。 [Colab 运行说明](../docs/colab.md)
