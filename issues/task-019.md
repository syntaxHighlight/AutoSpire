---
id: task-019
title: 消除 Learner CPU→GPU 空转气泡并向量化 Phase A→B Credit 与元数据打包
status: todo
depends_on: []
parent: gpu-learner-optimization
category: enhancement
---

# 目标

消除 G4 profile 中实测的 `2.224s`（`10.8%`）Learner GPU 空转气泡：包括轮初 `833ms` 线程池预取倒置阻塞、Phase A→B 过渡 `301ms` 纯 Python 95k 步 credit 计算，以及每 epoch 重复构造 `~95k` 个 Python 元组开销。

关联规格：[specs/gpu-learner-optimization.md](../specs/gpu-learner-optimization.md)

# 现状与修改边界

**独占写入范围**：
- `src/autospire/training/critic_credit.py`
- `src/autospire/training/credit_diagnostics.py`
- `src/autospire/training/rloo.py`
- `tests/autospire/test_critic_credit.py`
- `tests/autospire/test_credit_diagnostics.py`
- `tests/autospire/test_perf_credit.py`
- `tests/autospire/test_rloo.py`

**改动要求**：
1. **修复轮初 `833ms` 线程池预取倒置（`src/autospire/training/rloo.py`）**：
   - 当前 `_compute_update` 在调用 `_frozen_credit` 之前就向 `executor` 提前提交了 `prefetch_depth=3` 个很重的 Phase B `model.prepare_training_batch` 任务，导致 `_frozen_credit` 提交的 Phase A `_prefetch_critic` 任务被迫排队等在后面，GPU 在 `t=0..0.83s` 完全空转。
   - 改为先运行 `_frozen_credit`（使其轻量 `_prefetch_critic` 立刻占满线程池并尽快向 GPU 发送首批 Phase A H2D），并在 `_frozen_credit` 的 GPU 计算循环启动后（或 Phase A 正在 GPU 执行期间）再把 Phase B 的前 `prefetch_depth` 个 `prepare_training_batch` 提交到 `executor` 中与 Phase A 的 GPU 执行完全重叠！
   - 注意确保 `visible_round.release()` 仅在 Phase A 完全结束后再执行，且异常路径仍正确 cancel 所有 pending futures。
2. **向量化 Phase A→B Credit 计算与诊断（消除 `301ms` 空转）**：
   - 在 `_RoundCredit.add()`（`rloo.py`）中，用 `q_probs.cpu().numpy()` 替代 `q_probs.cpu().tolist()`（避免 285k Python float 对象分配），同时保留非有限值检查（`np.isfinite(arr).all()` 一行 C 级完成！）。
   - 在 `critic_credit.py` 中新增面向 NumPy 数组的批处理/快速计算路径（如向量化 `conditional_to_marginal` + `state_value`，以及高效的 `macro_step_gae_targets` / `policy_advantages_v2` 数组实现），同时完整保留现有标量/序列公开函数签名供测试和调用方使用。
   - 在 `credit_diagnostics.py` 中支持直接接收 NumPy 数组（`values`, `advantages`, `scores`, `in_combat`, `choices`），消除每局重复 `np.asarray` / `np.fromiter` 分配。
   - 同步优化 `_compute_update` 中构造 `combat_y_targets`、`between_y_targets`、`q_targets`、`q_mc_outcomes` 及 `critic_explained_variance` 统计的过程（避免 95k 步嵌套 Python list append 与逐元素求和）。
3. **跨 PPO Epoch 缓存 `_critic_value_report` 元数据**：
   - 当前 `_critic_value_report` 在每个 PPO epoch、每个 batch 里都要用纯 Python 循环构造约 5,000 个 20-tuple 并 `np.asarray(rows)`（每轮构造 180k 个 Python tuple！）。
   - 将每个 batch 对应的 `(mat_host, acts_host)` NumPy 数组按 `batch_index` 缓存在 `_RoundCredit` 或 `cached_credit` 中，Epoch 2 直接复用（或单次异步 H2D），零重复 Python tuple 构造。

# 验收条件

- [ ] Phase A `_prefetch_critic` 优先于 Phase B `prepare_training_batch` 提交，且在 Phase A GPU 执行期间异步重叠预取 Phase B 首批 batch，无竞态与资源泄漏。
- [ ] `_RoundCredit.add`、向量化 `state_value` / `macro_step_gae_targets` / `policy_advantages_v2` / `CreditDiagnostics` 与原标量实现数值误差 `< 1e-12`（或严格浮点等价）。
- [ ] `_critic_value_report` 在 `ppo_epochs >= 2` 时跨 epoch 复用 batch 元数据数组，结果与未缓存路径完全一致。
- [ ] `ruff check`、`ty check` 与 `pytest tests/autospire/test_critic_credit.py tests/autospire/test_credit_diagnostics.py tests/autospire/test_perf_credit.py tests/autospire/test_rloo.py tests/autospire/test_online_training.py` 全部通过。
