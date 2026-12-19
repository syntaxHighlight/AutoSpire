---
id: native-clean-003
title: 使场景测试和预览反映现行模型
status: done
category: bug
triage: ready-for-agent
depends_on: []
---

[原生训练主线清理与契约校准](../specs/native-cleanup-20261219.md)第 3 项。基线 `9d21cead`。

## 目标与边界

移除无效的关系构造参数。用可区分的边与梯度覆盖单层折叠和归属，修复 CUDA 旧参数并要求整图测试真实捕获、命中与刷新。预览区分独立后继权重、地图传播及战斗可见域。

## 验收

- [x] 运行场景、预览及 CPU 合约测试。用删边对照检查判别能力，静态核对 CUDA 调用，按设备记录实测。

## 验证记录

预览断言分别核对主干与后继的权重、可见域、四类折叠和地图传播。CPU 关系测试分别移除 intent 和 power 时均能识别回归。旧构造参数已迁移，整图测试使用 ActorGraphs 检查捕获、命中、回退和刷新。静态核对 CUDA 调用，本机无 CUDA，未实测图重放。
