---
id: batch-001
title: 核对 v0.114.0 原生定义与公开字段来源
status: done
category: enhancement
triage: ready-for-agent
depends_on: []
parent: null
---

# 核对 v0.114.0 原生定义与公开字段来源

本轮已确认。见[训练批次规格](../specs/rust-training-batches-20261212.md)第 1 组验收及 [ADR-0012](../docs/adr/0012-rust-training-batches.md)。

从 vendor/spire-sim 的当前构建和版本资料独立导出目录。列出六角色、卡牌、能力、遗物、药水、敌人、遭遇、事件及招式的来源与缺口。区分真实定义、枚举、变量名和局内引用。为后续特征及审核选择提供依据。

## 验收

- [x] 1a 目录能定位到当前构建。用旧表故意漏掉 CARD.DEFEND_FOOL 时报告具体差异，不再由同一旧目录自证覆盖。
- [x] 1b 交付公开字段、可用原生参数、机制证据和待提取项清单。区分同名定义的规则变化与纯数值变化，标明未知项。

- [x] V1 按[训练词表、机制审核与效果绑定](../specs/training-vocabulary-effects-20261212.md)中的同编号场景核对结果。

## 验证入口

从 tests/autospire 下的对应测试扩展，按规格执行适用检查。重点覆盖 test_catalog.py、test_rust_engine.py。记录输入、结果和未覆盖范围。

## 证据

[目录与差异](../reports/v114-native-inventory-20261212.md)和[公开字段清单](../reports/v114-public-fields-20261212.md)区分表内定义、池内引用和仍未知的覆盖。留存帧与游戏、适配器身份相符。test_native_inventory.py 三项通过，含独立删去单个 ID 和错误适配器两例。未核对压缩模板，不能据此认定完整覆盖。
