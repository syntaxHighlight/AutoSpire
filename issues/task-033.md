---
id: task-033
title: 按分支与角色保存和校验优化器专家活跃状态
status: done
category: bug
triage: ready-for-agent
depends_on: [task-030]
parent: code-quality-remediation
---

# 按分支与角色保存和校验优化器专家活跃状态

关联规格：[code-quality-remediation.md](../specs/code-quality-remediation.md)（对应审计 `#05`）。

> **合入时机约束**：本工单更新检查点中优化器专家活跃状态的张量契约（按 `AGENTS.md` 不保留旧格式兼容分支）。由于后续将通过 V3 独立蒸馏实验切换新模型（蒸馏仅读取旧检查点 `model.pt` + `checkpoint.json`，不读 `optimizer.pt`），本工单已整合进 [task-046.md](task-046.md) 随角色+场景双专家优化器一并实施并验证关闭。

## 目标与上下文

当某角色首轮仅产出辅助后继样本而无合格策略/Critic 样本时（`qualification.py` L90-97、`online_outcomes.py` L238-250、`rloo_plan.py` L188-212），Actor 侧角色专家产生优化器槽位而 Critic 侧专家未执行。`optimizing.py`（L212-219, L301-350）仅按角色保存单个布尔活跃位，加载检查点时要求该角色所有分支均存在槽位，导致刚保存的检查点无法恢复。

## 验收条件

- [x] `MoonlightOptimizer` 按 `(branch, character)`（如 Actor 主干专家与 Critic 专家分支）分别记录活跃状态与局部步数，同步更新写端、读端、检查点验证与文档（无需保留旧格式分支）。
- [x] 保留“已激活组整组丢失或单个槽位缺失”的严格错误检测。
- [x] 新增端到端跨轮测试：角色 A 合格更新、角色 B 仅参与辅助后继训练后 `save_checkpoint → load_latest_checkpoint` 成功载入新模型与优化器；恢复后执行首次双角色合格更新，与无中断对照在数值上等价。

## 验证入口

- `PYTHONPATH=. uv run pytest -q tests/autospire/test_optimizing.py tests/autospire/test_checkpoint.py tests/autospire/test_online_training.py`
