---
id: batch-003
title: 验证结构化效果绑定与主体聚合
status: done
category: enhancement
triage: ready-for-agent
depends_on: [batch-002]
parent: null
---

# 验证结构化效果绑定与主体聚合

本轮已确认。见[训练批次规格](../specs/rust-training-batches-20261212.md)第 3 组验收及 [ADR-0012](../docs/adr/0012-rust-training-batches.md)。

用已审核的代表性效果贯通记录生成和可学习聚合。复用牌、药水及能力的共同操作，保留各自触发条件和对象。无需先完成全量提取。

## 验收

- [x] 3a 同一主体的伤害和施加能力分别绑定数值，交换参数后记录与对应聚合输入可区分。改变临时参数无需改写机制模板。
- [x] 3b 同一效果跨来源共享操作语义。归属正确，效果参与反向传播，不增加主干实体 token 数。缺少标签时实体仍可评分。

- [x] V3 按[训练词表、机制审核与效果绑定](../specs/training-vocabulary-effects-20261212.md)中的同编号场景核对结果。

## 验证入口

从 tests/autospire 下的对应测试扩展，按规格执行适用检查。重点覆盖 test_scene_encoder.py、test_recipe_policy.py。记录输入、结果和未覆盖范围。

## 证据

[效果与梯度样例](../tests/autospire/test_training_vocabulary.py)覆盖 Bash 的数值交换和升级、Fire Potion 的同操作不同触发、Uproot 未审主体。两条效果折叠后主干只有一个 token，反向梯度均非零。[集成验收记录](../reports/training-batch-validation-20261212.md)
