---
id: task-052
title: 清理训练核心信号滞后、历史包袱、三头停训与共享提交抽象
status: done
category: bug
triage: ready-for-agent
depends_on: [task-049, task-050, task-051]
parent: v3-code-quality-remediation
---

## 目标

修复外审报告 [code-quality.md](../reports/code-quality.md) 中的 **09、10、11、14、15、16、21、28**，落实结构性简化 **#1.1/#1.2（共享梯度提交与 11 元组帧解包）**、**#2（停维护 `act_clear_rates`/单次熵推进/统一 `mean_return`）**、**#3（A10 终局与场景单一生产者、去 `_native_counts` 与旧调度格式兜底）**，并完成用户决策 #3（停训三头、默认切换 V3）。

## 独占修改范围

- `src/autospire/config.py`、`configs/autospire.yaml`、`configs/training/distill-v3.yaml`、`configs/training/rloo-64x4-g4-v3.yaml`
- `src/autospire/training/critic_credit.py`、`src/autospire/training/adaptive_schedules.py`、`src/autospire/training/adaptive_lr.py`、`src/autospire/training/curriculum.py`
- `src/autospire/training/optimizing.py`、`src/autospire/training/rloo_update.py`、`src/autospire/training/rloo.py`、`src/autospire/training/rloo_credit.py`
- `src/autospire/training/online_outcomes.py`、`src/autospire/training/online_runtime.py`、`src/autospire/training/online.py`
- `src/autospire/rollouts/native_steps.py`、`src/autospire/rollouts/trajectory.py`、`src/autospire/engine/native_frame.py`、`src/autospire/representation/recipe_steps.py`、`src/autospire/representation/scene_layout.py`、`src/autospire/torch_model/recipe_runtime.py`
- `src/autospire/bench/online.py`、`src/autospire/bench/frozen.py`
- `tests/autospire/test_critic_credit.py`、`tests/autospire/test_adaptive_schedules.py`、`tests/autospire/test_adaptive_lr.py`、`tests/autospire/test_curriculum.py`、`tests/autospire/test_optimizing.py`、`tests/autospire/test_rloo.py`、`tests/autospire/test_online_training.py`、`tests/autospire/test_config.py`、`tests/autospire/test_bench_frozen.py`

## 验收条件

- [x] (**09, 28, 用户决策 #3**) 训练入口拒绝三头模型（保留 V2 只读推理/冻结教师加载）、拒绝不完整场景集与无后继头时的 `differenceGradCap > 0`；默认 `configs/autospire.yaml` 指向 V3 模型与 V3 训练配置；`distill-v3.yaml` 设 `curriculum.maxAscension: 9`。
- [x] (**10**) 步数统计归口提交侧，Phase A 按第 `r-1` 轮已提交状态按角色与进阶解析 λ，连续/评估排空/恢复三种顺序一致；显式 `criticLambda`/`combatLambda` 原样生效，不再被旧 EV 冷启动覆写。
- [x] (**11**) `CurriculumState` 将已分配未提交的预览配额与策略版本解耦，评估排空不再系统性漏发前沿预览。
- [x] (**14, 15, 16**) 已完成评估保存开局身份（换开局自动重评）；不完整评估向 LR 平台控制器传 `None`；LR 平台持平不重置耐心，且本轮摘要记录本次更新实际使用的 `lr_scale`（恢复显式覆盖 `desiredKl` 生效）。
- [x] (**21**) 调试回滚快照无损保存并恢复稀疏专家局部步数，并用真实无偏置稀疏 FFN 回归验证。
- [x] (**简化 #1.1, #1.2, #2, #3**) 抽出共享梯度提交与 11 元组原生帧解包供 RL 与蒸馏复用；移除 `act_clear_rates` / `floor_anneal_threshold` 全链路状态与旧权重函数；单一路径按 LR 冷却推进熵；统一 `mean_return`；直传 Rust 四元终局与 `scene_kind`，使用 `owner_tag_count`，删除 `adaptive_schedules` 旧格式兜底；检查点发布接入 #03 `training_configuration`。
- [x] 相关 `ruff`、`ty` 与全量训练核心 `pytest` 全部通过。
