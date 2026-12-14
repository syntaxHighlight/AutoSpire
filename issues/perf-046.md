---
id: perf-046
title: 全链路 BF16 权重缓存与 Learner 冻结前向缓存
status: done
category: enhancement
triage: ready-for-agent
depends_on: []
---

[CUDA 全链路优化规格](../specs/cuda-end-to-end-training-20261213.md)

## 背景与现状

当前模型以 FP32 持有主参数、以 BF16 计算场景与嵌入（`configs/models/scene-20m-mingru-critic.yaml`），但多处热点路径在每个微批重复执行 FP32→BF16 权重重铸：
1. `src/autospire/torch_model/recipe_embedding.py:70-74`：`EntityRecipeEncoder.encode_prepared` 每次调用都执行 `self.embedding.weight.to(self.embedding_compute_dtype)`，将**整张词表嵌入矩阵**从 FP32 转为 BF16（覆盖 Actor 历史/根前向、Learner 历史/策略/EMA 教师/Critic 全部调用）。
2. `src/autospire/torch_model/layers.py:464, 471-472`：即便在 Actor 已捕获的 CUDA Graph 内部，8 层 `self_attention.out_proj` 与前 2 层非专家 FFN 仍未纳入 `_frozen_cache`，每次重放都通过 `policy_linear` 重铸权重。
3. `src/autospire/torch_model/recipe_policy.py:784-787, 1355-1409`：Learner Critic 目标准备（`_prepare_critic_inputs`，占更新 34.2% / 1.505 s）以 `online=False` 运行 8 层 Actor 主干，跳过所有 `_frozen_qkv`/`_frozen_split_ffn` 缓存，18 个 Critic 微批每层重复做 QKV/FFN 拼接、专家 `torch.stack` 与 FP32→BF16 转换。

## 改造范围

- **补齐 Actor 冻结缓存（`_refresh_frozen_cache`）**：
  - 将 `entities.embedding.weight`（BF16）、全部 8 层 `self_attention.out_proj`（BF16）、非专家层 `feed_forward_in/out`（BF16）纳入原址刷新的冻结缓存，确保 Actor CUDA Graph 重放与 `_sample` 期间零权重 `FP32→BF16` 转换。
- **Learner 作用域冻结缓存与 EMA 教师缓存**：
  - 为 `RecipePolicy` 提供每轮 `no_grad` 阶段可用的冻结 BF16 权重缓存（复用原址刷新机制），在 `train_rloo` 的 Critic Pass 1（`_prepare_critic_inputs`）与 History Pass 1（`_CohortAdjoint.prepare`）期间启用，并在权重更新后自动失效/刷新。
  - 为 `_SceneTeacher`（EMA 教师）缓存 BF16 词表嵌入权重，并在 `advance_scene_ema` 时原址刷新，避免每个策略微批的 `_successor_targets_packed` 重铸整张词表。
- **非目标**：不改变 master weights 的 FP32 存储与优化器更新精度；不修改训练算法与检查点格式。

## 验收条件

- [x] `EntityRecipeEncoder.encode_prepared` 在冻结/无梯度模式下直接读取缓存的 BF16 词表，不再每批执行全表 `FP32→BF16` 转换。
- [x] Actor CUDA Graph 重放与 `_sample` 内（通过 Kineto/profiler 核验）权重 `FP32→BF16` 转换核数量为 0。
- [x] Learner Critic Pass 1（`_prepare_critic_inputs`）与 EMA 教师（`_successor_targets_packed`）启用冻结 BF16 权重缓存，权重刷新后数值与参考 eager 路径一致（在既有 BF16 容差内）。
- [x] 新增单元测试覆盖权重原址刷新、设备迁移、缓存失效、EMA 更新后教师缓存同步。
- [x] 本地 `ruff check`、`ty check`、`pytest -q tests/kernels tests/autospire` 及 L4 `pytest tests/autospire/test_cuda_graph.py` 全部通过。

## 2026-12-13 验证

L4 采样和 Critic 权重来源跟踪未发现冻结主参数转 BF16。原址刷新、设备迁移、异常退出与教师同步测试通过。测量范围见报告。 [本地与 L4 验收证据](../reports/cuda-end-to-end-training-20261213.md)
