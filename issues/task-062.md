---
id: task-062
title: Learner 联合更新、批规划聚簇、Muon 3D 适配与热路径去阻塞
status: done
category: enhancement
triage: ready-for-agent
depends_on: [task-061]
parent: architecture-and-training-v4
---

## 目标

落实规格 [architecture-and-training-v4.md](../specs/architecture-and-training-v4.md) 的 Learner 更新与优化器热路径优化（US-3 / US-4）：消除主线程同步造报、双 Pinned Slab、盲切微批碎片与生产期每轮全量 `_all_finite().item()` 阻塞同步，并将 Moonlight Muon 与 checkpoint 快照适配到 V4 统一 3D MoE 权重。

## 必要上下文

- `task-061` 消灭 Phase A 后，Learner 每轮仅剩纯 CPU 信用分配 + Phase B 联合前反向 + 优化器提交。
- 当前 HEAD 已证实的 Learner/Optimizer 热路径问题：
  1. `rloo_update.py` `_step_and_validate` 在 `debug_validation=False` 生产期仍每轮对 `[*all_params, *optimizer.all_state_tensors()]`（~1,200+ 个 FP32 CUDA 张量）运行 `_all_finite().item()` 阻塞同步，而 `_clip_gradient_groups` 刚刚同步校验过梯度有限性；
  2. Phase B 的 `_build_policy_report_cache` 与 `_build_critic_report_host` 同步运行在 Learner GPU 主线程，并通过 3 次非 Pinned `to_device` 上传，且 Actor 与 Critic 各自走独立 Pinned Slab；
  3. `rloo_plan.py` `_actor_groups` 未按 `(character, scene)` 排序就直接切分，放大跨微批专家碎片；
  4. `online.py` `_seal_and_metrics` 对本就在 CPU 生成的 `owner_tag_perm` 做多余 GPU→CPU 回读；`commit()` 在主线程同步调用额外一次 `run_learner(set_lr_scale)`；`_zero_all_grads` 在 `optimizer.zero_grad(set_to_none=True)` 后重复遍历所有参数；
  5. `_cpu_snapshot`（`_support.py`）保存检查点时对 ~1,250 个张量逐个同步 `.to("cpu", copy=True)`；`optimizing.py` 的 Moonlight Muon 需适配 `StaticMoEBranch` 的 3D 权重张量与稀疏活跃专家步数契约。

## 交付范围

- **Phase B 单 Slab 合并与后台预取**：将 `_build_policy_report_cache` 与 `_build_critic_report_host` 下沉到 `host_executor` 预取线程，与 Actor + Critic 整数/浮点列合并进同一块 `pack_slab` Pinned Slab 一次完成 H2D；将每局常量列改为轻量按局索引。
- **按 `(character, scene)` 聚簇切批**：更新 `rloo_plan.py` `_actor_groups`，先按 `(character, scene)` 规范聚簇，再结合显存预算与 `host_executor` 预取并发度合理切分 microbatch（避免无条件盲切碎片）。
- **生产期去阻塞同步与冗余清理**：
  - 将 `_step_and_validate` 的全量参数+优化器状态 `_all_finite().item()` 扫描门控至 `debug_validation=True` 或检查点发布前校验（保留 `_clip_gradient_groups` 的梯度有限性检查）；
  - 直接在 CPU 保留 `owner_tag_perm` 消除回读；移除 `_zero_all_grads` 冗余全参循环；将 `set_lr_scale` 合并入下轮更新入口，移出 `drain_commit()` 关键路径。
- **Muon 3D 适配与连续 Pinned Checkpoint 快照**：
  - 适配 `MoonlightOptimizer` 与 `verify_checkpoint_tensors` 支持 `StaticMoEBranch` 的 3D 权重张量（减少分桶与逐张量拷贝），按 `autospire-checkpoint-v6` 精确保存/恢复活跃专家状态；
  - 优化 `_cpu_snapshot` 按 dtype 合并进连续 pinned buffer 做少量大块 D2H 后再在后台切分落盘。
- **V4 默认训练配置**：新增 `configs/training/rloo-64x4-g4-v4.yaml`（更新 `configs/autospire.yaml` 默认指向 V4 模型与 V4 训练配置）。

## 验收条件

- [x] Phase B 每个 microbatch 的 Actor、Critic 及策略/价值报告元数据全部在 `host_executor` 合并为单次 Pinned Slab H2D，Learner GPU 主线程无同步造报或非 Pinned `to_device`。
- [x] `rloo_plan.py` 按 `(character, scene)` 聚簇切批；单测覆盖边界微批切分与显存预算约束。
- [x] 生产模式（`debug_validation=False`）单步提交不再执行全量 `_all_finite([*all_params, *optimizer.all_state_tensors()]).item()`；开启 `debug_validation=True` 或检查点保存时仍严格校验有限性。
- [x] `MoonlightOptimizer`、`_cpu_snapshot` 与 `autospire-checkpoint-v6` 跨轮保存/恢复/续训测试全部通过（含稀疏激活专家场景）。
- [x] `configs/autospire.yaml` 与 `configs/training/rloo-64x4-g4-v4.yaml` 配置就绪，公共校验通过：`ruff check`、`ty check`、`pytest -q tests/autospire`。

## 验证证据

- `test_single_pass_rust_critic_packing_and_phase_b_single_slab`、`test_actor_groups_clusters_by_character_and_scene_under_budget_cuts`、`test_checkpoint_snapshot_rejects_nonfinite_model_or_optimizer_state` 全部通过。
- `ruff check`、`ty check` 与全仓 `pytest -q tests/autospire tests/kernels`（1,285 passed, 0 failed）全部通过。
