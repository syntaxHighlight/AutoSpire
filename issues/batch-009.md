---
id: batch-009
title: 建立迁移前采集基线与分阶段计时口径
status: done
category: enhancement
triage: ready-for-agent
depends_on: []
parent: null
---

# 建立迁移前采集基线与分阶段计时口径

本轮已确认。见[训练批次规格](../specs/rust-training-batches-20261212.md)第 9 组。

在旧训练热路径移除前，核对已有报告和 RecipeActor 的计时范围。优先使用留存数据，仅补足必要证据。交付基线给 [batch-008](batch-008.md) 做最终复测。无需等待新词表，也不以此授权云端付费任务。

## 验收

- [x] 9a 复用现有测量并标注可比范围，保留可复核的固定输入样本、配置和墙钟口径。
- [x] 9b 用受控重叠样例验证服务计时与墙钟分离，明确设备时间和未分离区间。

- [x] D9 按[设备支持、检查点与采集性能验收](../specs/training-device-validation-20261212.md)中的同编号场景核对结果。

## 验证入口

从 tests/autospire/test_recipe_actor.py 的受控请求与 src/autospire/torch_model/recipe_runtime.py 的指标入手，核对报告与原始观测可支持的结论。

## 证据

[基线及复测说明](../reports/batch-baseline-20261212.md)记录一次固定采集的 32 帧、摘要、旧 L4 汇总的可比范围和无法拆分的时间。脚本按清单复核通过。test_recipe_actor.py 三项通过，包括受控墙钟 14 秒、工作线程累计 16 秒的反例。未使用云端资源。
