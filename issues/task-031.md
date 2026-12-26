---
id: task-031
title: 统一 Critic 共享嵌入梯度缩放与课程采样归一化
status: todo
category: bug
triage: ready-for-agent
depends_on: []
parent: code-quality-remediation
---

# 统一 Critic 共享嵌入梯度缩放与课程采样归一化

关联规格：[code-quality-remediation.md](../specs/code-quality-remediation.md)（对应审计 `#06`、`#14`）。

## 目标与上下文

1. **Critic 私有输入绕过梯度缩放（`#06`）**：`src/autospire/torch_model/critic.py`（L325-334, L478-480）对公开可见场景行执行了 `critic_trunk_grad_scale`，但抽牌堆与遭遇列表通过共享定义嵌入 `recipe_policy.py`（L327-328）直接查表，回传梯度恒为 `1.0×`，违反 ADR 0003。
2. **课程预览截断与权重不归一（`#14`）**：`src/autospire/training/curriculum.py`（L137-162, L187-192）每轮重置角色访问计数并对 `frontierPreviewFraction` 直接整数截断，小批量（如单角色分到 8 组 × 10%）长期归零；`constrained_softmax`（L80-112）在双落后角色等边界下返回权重和 `1.03333 != 1.0`，偏移 `roleExplorationFraction`。

## 验收条件

- [ ] 在 Critic 消费共享定义查表输出处缩放一次（不重复缩放场景行，不影响策略自身梯度与 Critic 私有头梯度）。
- [ ] 扩展 `tests/autospire/test_recipe_critic.py`：给抽牌与遭遇分配独占定义行，在 `scale ∈ {1.0, 0.5, 0.0}` 下验证公开行、抽牌行、遭遇行梯度二范数均严格按比例缩放（`scale=0` 时全为 0），同时 `critic.query` 等私有参数梯度不变且隐藏地图隔离保持。
- [ ] `curriculum.py` 跨轮保留预览配额余数（或使用可重放确定性随机舍入），8 组/轮下 100 轮实际预览占比稳定收敛至 10%。
- [ ] `constrained_softmax` 在任意合法上下限与需求向量（含双落后角色 `[1.3, 1.3, 0.5, 0.5, 0.5, 0.5]`）下同时严格满足每个元素落在 `[lo, hi]` 且总和为 `1.0`；并在 `tests/autospire/test_curriculum.py` 补齐双落后角色及跨轮恢复测试。

## 验证入口

- `PYTHONPATH=. uv run pytest -q tests/autospire/test_recipe_critic.py tests/autospire/test_curriculum.py`
