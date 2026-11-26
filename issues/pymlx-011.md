---
id: pymlx-011
title: 把原生回复解码移出 Python I/O 线程
status: done
category: enhancement
triage: ready-for-agent
depends_on: []
parent: perf-006
---

已发布 · 2026-11-24

**直接实施。** 继续由会话拥有分帧、命令相关性和故障处理，把 CPU 解码和同帧可合并的准备提交给已有有界 worker。此改动可用当前线格式验收。 [规格 B3、A5](../specs/engine-model-throughput-20261124.md#b3-只准备一次结果就绪即交付) · [同步解码位置](../src/autospire/transport.py)

- [x] 用现有传输及采集测试覆盖坏帧、请求取消、进程退出、迟到、短写和一局故障与邻局隔离，核对原生结果和未知结果身份。预算内每帧只解码一次。
- [x] 固定输入对照 I/O 循环延迟、解码工作与排队、动作写出和峰值内存。测队列工作需区分请求时间求和与采集墙钟。

每个 I/O loop 最多两项并发解码。41 项定向非原生测试在 asyncio 调试下通过，覆盖完整帧后进程退出和截断退出。固定 6×32 个真实帧的对照中，循环探针 p95 4.446→0.155 ms，整批墙钟 198.332→213.994 ms，父进程峰值 RSS 42.516→46.969 MiB。降低循环抖动的同时，该样本增加了处理总时长和内存。 [传输测试](../tests/autospire/test_engine_transport.py)
