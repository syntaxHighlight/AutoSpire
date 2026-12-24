# 训练调度与自适应课程 v2 规格（阶段配比、自适应熵与课程重写）

状态：已发布（Ready for Implementation）

## 问题陈述

历史训练数据暴露出两个导致角色进度分化与战间策略过早锁死的调度缺陷：
1. **战间熵过早塌缩**：战斗/战间步数比约 3:1，但策略损失按 `50% / 50%` 均分，导致单步战间梯度放大 3.0×，`between_combat_entropy` 在 R1025 跌至 `0.151`（`mean_prob = 92.5%`）。
2. **课程与角色采样失真（`curriculum.py`）**：
   - `need / cost_ratio` 惩罚了长局角色（`Silent` 仅获 `15.85%` 份额）；
   - `need = 1 - frontier_win_rate` 忽略了进阶落后（`Fool` 卡在 A0 仅获 `18.78%`）；
   - 连续 2 次 64 局 ≥ 50% 判据受 6.25% 二项标准差影响频繁重置，且崩溃导致 `63/64` 时静默锁死晋级无告警。

## 解决方案

1. **阶段配比放缓 + 分相自适应目标熵 Dual**：将默认策略阶段配比调整为 `0.65 / 0.35`；引入 SAC 风格的 log-alpha 控制器 `AdaptiveEntropyState`，按各相归一化熵 $H / \log(K)$ 动态调节 `combat_entropy_weight` 与 `between_combat_entropy_weight` 并严格限幅。
2. **重写 `curriculum.py`**：
   - 删除 `cost_ratio` 除法（`decision_history` 仅保留用于长局优先调度的 `opening_priority`）；
   - 将进阶差距纳入 `need_i = (1 - wr_i) + beta * (max_asc - asc_i)`，经温度 softmax 与 `[min_share, max_share]` 水位限幅分配角色份额；
   - 晋级判据升级为合并近 2 次完整评测（128 局）滑动窗口（合计 ≥ 50% 且单次均 ≥ 45%），保留严格 `verified == attempts` 闸门，并在不完整评测阻断达标晋级时发出显式 `rloo_curriculum_promotion_blocked` 事件；
   - 支持可选的 `asc + 1` 前沿预览（`frontierPreviewFraction = 0.10`），并确保 `observe()` 安全接收预览局观测。

## 调用场景

1. **每轮策略更新**：`compute_policy_scales` 按配置的 `(combatPolicyWeight, betweenCombatPolicyWeight)` 分配两相损失权重；每轮提交后 `AdaptiveEntropyState.update(combat_norm_ent, between_norm_ent)` 更新下一轮熵系数。
2. **每轮角色与进阶分配**：`CurriculumState.targets` 优先倾斜给进阶落后且当前胜率低的角色，并为站稳当前进阶的角色混入少量 `asc + 1` 预览局。
3. **评测与晋级**：`CurriculumState.advance_with_report` 返回新状态与被残局阻断的晋级列表，供 `online.py` 发出告警事件。

## 实现决策

- **自适应目标熵模块（`task-015`）**：新建 `src/autospire/training/adaptive_entropy.py`，提供 `AdaptiveEntropyConfig` 与 `AdaptiveEntropyState`（`to_json` / `from_json`），并在 `task-014` 接入 `rloo_math.py`、`rloo.py`、`online.py`、`checkpoint.py` 与 `configs/training/base.yaml`。
- **课程重写（`task-016`）**：更新 `src/autospire/training/curriculum.py` 与 `src/autospire/config.py` 中的 `CurriculumConfig`/`RoleSamplingConfig`；默认 `frontier_preview_fraction = 0.0`（在 `configs/training/base.yaml` 中启用 `0.10`），`observe()` 对 `level == len(outcomes)` 预览局安全计数不越界。

## 测试与验收

验证入口：`ruff check`、`ty check`、`pytest -q tests/autospire/test_adaptive_entropy.py tests/autospire/test_curriculum.py tests/autospire/test_rloo.py tests/autospire/test_online_training.py`。

- [ ] **TC-1**：`AdaptiveEntropyState` 在归一化熵低于目标时提升 alpha、高于目标时降低 alpha，严格遵守 `[min, max]` 限幅，且 JSON 往返无损。
- [ ] **TC-2**：`CurriculumState` 不再因决策步数长惩罚角色；进阶落后角色获得显著更高采样权重且不突破 `[min_share, max_share]`。
- [ ] **TC-3**：合并 128 局滑窗晋级（含单次 ≥ 45% 门槛）正确生效；残局阻断达标晋级时返回 `BlockedPromotion` 并在 `online.py` 发出 `rloo_curriculum_promotion_blocked`；`asc + 1` 预览局在 `targets()` 与 `observe()` 中均正常无崩溃。

## 范围之外

- 不改变 `groupSize = 4` 同种子分组结构（后续作为独立对照实验评估）。

## 补充说明

实施就绪；对应工单：`issues/task-015.md`、`issues/task-016.md`。
