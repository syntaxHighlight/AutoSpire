---
id: perf-014
title: 复用精确字段行数并削减局后计数遍历
status: done
category: enhancement
triage: ready-for-agent
depends_on: []
parent: perf-013
---

已验收 · 2026-11-26。

局后 `count_rows` 占 24 引擎基线终局 CPU 的 67.8%。现有计数器复用完整编码遍历，包含与行数无关的路径映射、排序、数值变换和字符串构造。精确计数服务于训练批预算。让现有准备结果提供已付出成本的行数，缺失时按权威发射语义执行计数专用逻辑。 [B1 与 A1](../specs/release-path-cleanup-20261126.md#a1-精确字段行数) · [局后回调](../src/autospire/training.py#L377) · [计数器](../src/autospire/mlx_model/inputs.py#L1194)

- [x] Python 与原生混合输入、历史、差分、空输入及缓存驱逐的实际字段行数、数值列和同输入批计划与基线相同。池化的最小分母与实际发出行数保持区别。
- [x] 已编码数据直接复用精确行数，缺失行数的计数去除无关编码工作。测同输入 CPU 成本并记录额外准备和实际内存；仅将扫描移到训练之前的实验作为归因证据。

## 验证证据

计数、已有列复用、原生混合和缓存准备回归通过。固定 340 决策的工作量、批成员、字段列及分包一致，预扫描仍在原阶段完成，墙钟中位数 0.505 → 0.260 s。84 决策的固定单局逐项计数相同，线程 CPU 中位数 105.65 → 31.35 ms。 [计数回归](../tests/autospire/test_token_row_counts.py) · [准备复用](../tests/autospire/test_step_work.py) · [同输入对照](../.local/release-path-implementation-20261126/README.experiment.md#固定输入对照)
