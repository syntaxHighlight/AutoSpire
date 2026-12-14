---
id: ADR-0010
date: 2026-12-06
status: superseded
deciders: [项目维护者]
supersedes: []
superseded_by: ADR-0012
---

# Colab 优先验证 MLX CUDA，Mac 保留在线短跑

平台支持方案已由 [ADR-0012](0012-rust-training-batches.md) 取代。

## 背景与约束

[Colab 在线部署](0009-colab-colocated-online-training.md) 将引擎、采样和更新放在同一台虚拟机。首个云端实验从第 0 轮开始。Mac 保留用真实引擎完成短轮采样并提交更新的能力。正式长训主要在 Colab 执行。

## 提案与理由

优先验证同一套 Python MLX 模型与 RLOO 更新在 CUDA 和 Metal 上运行。设备差异收在算子分派与设备运行设置。共享原生输入、模型结构、优化器和检查点契约。Mac 使用现行 Metal 路径进行短跑验证，Colab 先用 MLX CUDA 及其已有算子建立训练基线。 [当前模型运行路径](0008-recipe-action-and-successor-passes.md)

MLX 0.32.4 对符合条件的 BF16 注意力使用 cuDNN。其 CUDA 融合反向有查询长度限制，现有的变长场景布局还需要分桶和填充才能调用矩形接口。BF16 全场景自注意力是变长 FlashAttention 的首个候选。Critic 和后继的末层读出保留现行 FP32 路径语义。 [MLX CUDA SDPA 实现](https://github.com/ml-explore/mlx/blob/v0.32.4/mlx/backend/cuda/scaled_dot_product_attention.cpp) · [指定行读出精度](../../src/autospire/mlx_model/layers.py)

## 考虑过的备选

- 在 MLX 内接入能直接消费场景边界的 CUDA 算子。这样可以保留打包布局，代价是增加前向、反向与部署维护。由整轮性能瓶颈决定是否采用。
- Colab 使用独立 PyTorch 训练后端。它可直接使用相应的 FlashAttention 生态，同时需要适配模型前后向、优化器及训练状态。整轮瓶颈测量后再判断收益能否覆盖迁移成本。

## 验收与待定事项

用同权重、同轨迹的固定回放核对完整动作 logP、各损失及更新，再验证 Colab 真局训练与换会话恢复、Mac 短轮训练。性能比较使用同一 Colab GPU 和代表性批次，分别记录注意力前后向、热态整次更新及在线整轮，最后按有效策略决策数与实际点数评估。长期采用的 CUDA 注意力实现与训练框架取决于这些实测。
