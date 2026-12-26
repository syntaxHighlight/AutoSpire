---
id: task-032
title: 修正评估收据开局匹配、计数边界与诊断交叉核验
status: done
category: bug
triage: ready-for-agent
depends_on: [task-030]
parent: code-quality-remediation
---

# 修正评估收据开局匹配、计数边界与诊断交叉核验

关联规格：[code-quality-remediation.md](../specs/code-quality-remediation.md)（对应审计 `#13`、`#19`）。

## 目标与上下文

1. **评估收据跨开局误用与非法计数（`#13`）**：单角色未开课程时 `online.py`（L132-134, L301-315）传 `target=None`，`evaluate.py`（L125-153）忽略实际角色与进阶导致改配置续训时误复用旧开局结果；`checkpoint.py`（L335-346）与 `evaluate.py` 未校验 `0 <= wins <= verified_terminal_runs <= attempts == len(seeds)`，异常摘要（如 `wins=3, verified=2`）可触发错误晋升。
2. **诊断模式跳过概率交叉核验 & 多 epoch 误差丢失（`#19`）**：`native_steps.py`（L440-470）在 `audit=True, diagnostic=True` 时于调用 `BorrowedTrajectory.logps` 交叉核验前提前返回；`rloo.py`（L396-439）多 epoch 更新只保留最后一个 epoch 的统计，覆盖掉了首个 epoch 的 `max_behavior_log_probability_error`。

## 验收条件

- [x] 评估复用与收据匹配统一按实际解析的 `(character, ascension)` 校验；单角色无课程配置改角色或进阶续训时必须重评，同开局仍正常复用。
- [x] 新评估报告与恢复收据共用边界校验 `0 <= wins <= verified_terminal_runs <= attempts == len(seeds)`；非法摘要被拒绝且不得推进课程，合法部分完成报告不能当作全量验证。
- [x] `native_steps.py` 在 `audit=True, diagnostic=True` 下完整执行 `logps` 交叉核验，损坏概率样本能被检出；无审计仅摘要路径仍保持不物化快路。
- [x] 多 epoch PPO 更新保留首个可用（同策略 epoch 0）行为对数概率最大误差至整轮报告，不对后续 epoch 重复做同策略检查。

## 验证入口

- `PYTHONPATH=. uv run pytest -q tests/autospire/test_online_training.py tests/autospire/test_native_capture_modes.py tests/autospire/test_rloo.py`
