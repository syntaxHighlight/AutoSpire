---
id: batch-002
title: 编译并安装冻结词表，贯通单个公开实体
status: done
category: enhancement
triage: ready-for-agent
depends_on: [batch-001]
parent: null
---

# 编译并安装冻结词表，贯通单个公开实体

本轮已确认。见[训练批次规格](../specs/rust-training-batches-20261212.md)第 2 组验收及 [ADR-0012](../docs/adr/0012-rust-training-batches.md)。

用原生目录与最小审核样例贯通 Python 编译、Rust 安装、实体配方和 PyTorch 嵌入。替代两端手算保留位的路径。输出可供后续记录共用的字段约定和身份。

## 验收

- [x] 2a 相同语义输入重排后编号及摘要一致。改变数值变换、绑定或动作语义会改变身份。并发和设备不影响身份，错误版本在安装时可定位。
- [x] 2b 单行对照能还原正确定义、字段与系数。零费、未知费用、不可用和不适用可区分，同名异字段、同名事件变量的两种奖励不混淆。

- [x] V2 按[训练词表、机制审核与效果绑定](../specs/training-vocabulary-effects-20261212.md)中的同编号场景核对结果。

## 验证入口

从 tests/autospire 下的对应测试扩展，按规格执行适用检查。重点覆盖 test_entity_recipes.py、test_recipe_embedding.py。记录输入、结果和未覆盖范围。

## 证据

[编译与安装](../tests/autospire/test_training_vocabulary.py)验证顺序不变性、数值变换、动作及绑定变更、规则拒绝、同名变量的奖励引用、费用与字段隔离。最终目录纳入版本扩展，Wuppy 宠物及同名遗物保留各自编号。旧检查点触发词表身份和表长差异。[集成验收记录](../reports/training-batch-validation-20261212.md)
