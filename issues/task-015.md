---
id: task-015
title: 分相 SAC 风格自适应目标熵 Dual 控制器
status: done
depends_on: []
category: enhancement
---

# 目标

按 [specs/training-schedule-and-curriculum-v2.md](../specs/training-schedule-and-curriculum-v2.md) 实现独立的分相自适应目标熵控制器模块 `adaptive_entropy.py`，支持 log-alpha 限幅更新与检查点序列化。

# 修改边界

- `src/autospire/training/adaptive_entropy.py`
- `tests/autospire/test_adaptive_entropy.py`

# 验收条件

- [x] `TC-1`：自适应更新方向、严格 `[min, max]` 限幅、`None` 保持与 JSON 往返测试通过
