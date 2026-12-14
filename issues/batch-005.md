---
id: batch-005
title: 保留合法动作、选择上下文和原生连续性
status: done
category: enhancement
triage: ready-for-agent
depends_on: [batch-002]
parent: null
---

# 保留合法动作、选择上下文和原生连续性

本轮已确认。见[训练批次规格](../specs/rust-training-batches-20261212.md)第 5 组验收及 [ADR-0012](../docs/adr/0012-rust-training-batches.md)。

从 Rust 原生决策到动作评分及执行回执保留来源、目标、逐目标预览、选择约束与结算边界。让原生证据决定后继监督。

## 验收

- [x] 5a 同牌不同目标的公开预览各自正确。多选前缀保留已选顺序和合法域，确认、空提交与取消语义可辨。完整动作联合 logP 可重算，历史只在结算时推进。
- [x] 5b 过期修订、非法序号、缺失操作数和未知操作不会触发错误执行。位置引用复用或暂时不可见时屏蔽无证据监督，原生确认移除单独可验。

- [x] R5 按[原生决策、采集调度与训练重算](../specs/native-rollout-contract-20261212.md)中的同编号场景核对结果。

## 验证入口

从 tests/autospire 下的对应测试扩展，按规格执行适用检查。重点覆盖 test_rust_engine.py、test_recipe_steps.py、test_recipe_actor.py。记录输入、结果和未覆盖范围。

## 证据

[原生测试](../vendor/spire-sim/spire_native/src/training/frame.rs)核对双目标预览、缺参、未知操作和遮蔽。[会话测试](../tests/autospire/test_rust_engine.py)使用真实单选确认和受控双选、取消及空提交，核对实际序号与结算次数。策略测试重算前缀联合概率，整轮开启行为校验。[集成验收记录](../reports/training-batch-validation-20261212.md)
