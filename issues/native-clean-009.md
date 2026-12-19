---
id: native-clean-009
title: 退役旧 Rust 编码器、采集池与重复导出
status: done
category: enhancement
triage: ready-for-agent
depends_on: []
---

[原生训练主线清理与契约校准](../specs/native-cleanup-20261219.md)第 9 项。基线 `9d21cead`。

## 目标与边界

移除旧 enc 和 pool 及其清洗依赖、无调用的流式接口与重复 C ABI，迁移宝箱控制器测试到实际主线。保留模拟器、独立诊断、training 原生池、PyO3、并发取消和回收证据。

## 验收

- [x] 核查导出和仓内使用，执行离线 Rust 测试、扩展加载与采集验证。说明规则指纹与仓外 ABI 影响。

## 验证记录

扫描仓内调用后移除 21 个旧源码文件及 20 个旧 C 导出，保留训练池、独立诊断和 PyO3。宝箱控制器测试迁到真实训练观测，覆盖药水、双遗物和离开。离线 Rust 测试、扩展加载、并发取消及回收检查通过。原生源码变化更新规则指纹，仓外 ABI 消费者需要另行同步。
