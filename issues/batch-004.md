---
id: batch-004
title: 按来源核查结果发布机制审核资料
status: done
category: enhancement
triage: ready-for-agent
depends_on: [batch-001]
parent: null
---

# 按来源核查结果发布机制审核资料

本轮已确认。见[训练批次规格](../specs/rust-training-batches-20261212.md)第 4 组验收及 [ADR-0012](../docs/adr/0012-rust-training-batches.md)。

依据首项清单比较旧审核结果、原生规则、公开参数和本地化资料。记录选用全量或增量的理由及审核范围。先确定哪些项需额外提取，再考虑外部服务。

## 验收

- [x] 4a 每项已采纳绑定都有可追溯证据，覆盖新增和同名变更反例。区分未审核、部分可信与已审核无正例。
- [x] 4b 按类别报告已覆盖与剩余未知。公开属性缺失时不借用隐藏结果补齐，未审核推断不进入发布资料。

- [x] V4 按[训练词表、机制审核与效果绑定](../specs/training-vocabulary-effects-20261212.md)中的同编号场景核对结果。

## 验证入口

从 tests/autospire 下的对应测试扩展，按规格执行适用检查。重点覆盖 test_catalog.py 和审核资料抽样。记录输入、结果和未覆盖范围。

## 证据

[审核记录与覆盖](../reports/v114-mechanism-review.md)及[审核测试](../tests/autospire/test_mechanism_review.py)覆盖新增 Defend Fool、Offering 冲突、未审与已审空集、条件与公开参数验证。295 项有结论，1,466 个身份无结论。未调用付费服务。[集成验收记录](../reports/training-batch-validation-20261212.md)
