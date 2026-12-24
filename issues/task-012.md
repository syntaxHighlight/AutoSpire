---
id: task-012
title: 后继预测头冷启动与退火短路调度
status: todo
depends_on: []
category: enhancement
---

# 目标

按 [specs/model-architecture-v2.md](../specs/model-architecture-v2.md) 实现 `difference_head` 冷启动 + 线性退火权重调度函数 `effective_difference_weight`，支持在归零后彻底短路 Q 层与 EMA 教师计算。

# 修改边界

- `src/autospire/torch_model/successor.py`
- `tests/autospire/test_successor_anneal.py`

# 验收条件

- [ ] `MA-4`：冷启动区间保持原值、退火区间线性递减、终点后归零，且边界校验与单元测试通过
