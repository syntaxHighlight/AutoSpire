---
id: colab-002
title: 接通 MLX CUDA 固定回放和 Mac 在线短跑
status: todo
category: enhancement
depends_on: []
---

已发布 · 已授权实施 · 2026-12-06

交付 CPython 3.14t 的可重建 Linux GPU 环境和现行模型的 CUDA 执行路径。把 Metal 与 CUDA 的差异收在算子分派和设备设置，复用现行模型与训练过程。以现有 `record`／`replay` 的配对输入做固定对照。CUDA 回放直接读归档，因此可以与 Linux 原生引擎准备并行。 [规格 B2、A2–A3](../specs/colab-online-training-20261206.md#b2-cuda-候选与-mac-短跑)

- [ ] 新 Colab GPU 会话能按锁定依赖安装，确认实际用 CUDA 运行 BF16 并保持 GIL 关闭。
- [ ] 代表性固定回放提交一次更新。记录与 Metal 同输入的 logP、损失、更新和容差。定向测试覆盖场景隔离、分段嵌入权重梯度与 MinGRU 前后向，保留末层读出的 FP32 路径。
- [ ] Mac 通过 `autospire train --debug-validation` 在真实引擎上短跑并保存检查点。 [录制与回放](../docs/engine.md#录制与回放)

首版候选为 MLX 内置注意力。长期内核选择由真实形状及整轮证据决定。 [后端提案](../docs/adr/0010-shared-mlx-training-backends.md)
