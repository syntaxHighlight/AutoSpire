---
id: native-clean-008
title: 退役空动作类别通道
status: done
category: enhancement
triage: ready-for-agent
depends_on: []
---

[原生训练主线清理与契约校准](../specs/native-cleanup-20261219.md)第 8 项。基线 `9d21cead`。

## 目标与边界

按原生动作域清除空类别权重、布局和 CPU、Rust、CUDA 打分与历史分支。保留实体枚举、动作引用、标量、地图排序和预览。

## 验收

- [x] 核对即时与静态打包、原生路由、历史、训练重算、模型统计与无类别参数。替换旧合成样例时保留各类有效操作数覆盖。

## 验证记录

原生路由、历史重排、标量与目标预览、地图位置、静态打包、训练重算及参数统计通过。实测动态库已移除 training_action_routes，保留 PyO3 action_routes 及紧凑历史。对照 Triton 调用签名，CUDA 设备执行未验证。空类别表和随构造参数传入的无效关系表一起移除，旧模型不迁移。
