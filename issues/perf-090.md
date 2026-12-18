---
id: perf-090
title: 消除 spire_native 训练热路径 serde_json 往返并下沉 prepare_root
status: done
depends_on: []
category: enhancement
---

## 目标

按照 [v9 底层性能优化第 2 轮规格](../specs/v9-perf-round2-20261218.md) R2，打通采集 CPU 供给墙：去掉 `vendor/spire-sim/spire_native` 训练热路径的每步 `serde_json::Value` 序列化与反解析，并将 Python 侧 `prepare_root`（`2,157 ms` CPU）热路径下沉至 Rust 原生侧。

## 验收条件

1. 重构 `vendor/spire-sim/spire_native/src/sim/engine.rs`、`training/frame.rs`、`training/session.rs` 的训练热路径，绕开每步 `json!({"cmd": "step"}) -> packet: Value -> SplitFrame { frame: Value }` 堆分配与解析，直接从 Rust 引擎状态直出强类型结构或直编 `Frame` 数值列。
2. 将 `prepare_root`（可见场景布局、边编译与动作路由准备）热路径下沉或缓存至 Rust 原生侧，显著压低 `root_prepare_service_ms`（基线 `2,157 ms/轮`）。
3. `cargo test`（`vendor/spire-sim/spire_native`）、Python 回归与 L4 `--debug-validation` 行为审计全绿。

## 验证证据

训练入口直接调用 Campaign 的推进与观察接口。候选、版本、战斗牌堆、物品和特权列走强类型路径，保留部分动态字段和独立诊断接口。Rust 生成布局时缓存动作路由和选行 CSR，结算后的根决策复用同一分配。原生符号表从 25 扩到 28 项，需同步重建扩展。旧检查点的规则指纹不匹配，本轮从头训练生成新检查点。

Cargo 通过 campaign 5 项、spire-native 51 项，包括真实对局到终局的诊断帧对拍和 Claws 选牌绑定回归。[原生列测试](../tests/autospire/test_native_packing_perf.py)核对开局和结算后的紧凑列、只读借用与重复准备的分配量。

2026-12-18 · [第 2 轮验收报告](../reports/v9-perf-round2-20261218.md)及[逐轮数据](../reports/v9-perf-round2-20261218.json)。根准备从 2,156.89 降至 826.91 ms/轮，每千决策从 116.16 降至 45.04 ms。含结算的采集总成本减少 32.57%。L4 调试最大 logP 误差 0.000365496，861 批全部重放。地图、词表和牌堆编码改动通过本机六开局共 401 个决策的 12 列摘要对照。
