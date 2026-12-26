---
id: task-028
title: 在实测填充率基础上评估静态图内核
status: blocked
depends_on: [task-023]
parent: online-pipeline-performance
category: enhancement
---

# 在实测填充率基础上评估静态图内核

固定容量可能引入空算。只有目标卡有效行分布和 profile 支持时才调整内核。

关联[在线训练与评估性能规格](../specs/online-pipeline-performance.md)。

## 验收条件

- [ ] 在目标 CUDA 设备核对各桶有效行、填充率和核耗时。
- [ ] 若空算值得处理，验证跨角色及尾部结果等价后按提交决策数和提交间隔报告收益。否则记录保留现状的实测依据。

## 验证

目标 GPU 的在线基准与 CUDA 数值对照。[task-023](task-023.md) 已提供各桶有效行和容量指标。本机无 CUDA，缺少真实桶利用率、核耗时及提交间隔。未更改桶容量或空行计算策略。
