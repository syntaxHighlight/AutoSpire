---
id: task-016
title: 重写 curriculum.py（去 cost_ratio、进阶差距、128 局滑窗晋级与前沿预览）
status: todo
depends_on: []
category: enhancement
---

# 目标

按 [specs/training-schedule-and-curriculum-v2.md](../specs/training-schedule-and-curriculum-v2.md) 重写 `curriculum.py` 与对应配置项：移除 `cost_ratio` 除法、将进阶差距纳入 `need` 与限幅 softmax、升级为合并 2 轮 128 局滑窗晋级 + 残局阻断告警报告，并支持可选 `asc + 1` 前沿预览。

# 修改边界

- `src/autospire/training/curriculum.py`
- `src/autospire/config.py`（仅 `RoleSamplingConfig` 与 `CurriculumConfig`）
- `tests/autospire/test_curriculum.py`

# 验收条件

- [ ] `TC-2`：移除 `cost_ratio` 惩罚，进阶落后角色获得更高份额且遵守 `[min_share, max_share]`
- [ ] `TC-3`：128 局滑窗晋级、单次下限、`BlockedPromotion` 报告与 `asc + 1` 预览（含 `observe()` 安全处理）测试通过
