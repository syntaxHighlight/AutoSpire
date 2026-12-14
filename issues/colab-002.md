---
id: colab-002
title: 接通 MLX CUDA 固定回放和 Mac 在线短跑
status: cancelled
category: enhancement
depends_on: []
---

**2026-12-14 取消。** MLX CUDA 已由 PyTorch 替代，停止补录旧后端的真实联选回放。colab-003 的实跑记录保留，跨会话恢复仍由 [colab-004](colab-004.md) 跟踪。 [现行训练边界](../docs/adr/0012-rust-training-batches.md)

已发布 · 已授权实施 · 2026-12-06

交付 CPython 3.14t 的可重建 Linux GPU 环境和现行模型的 CUDA 执行路径。把 Metal 与 CUDA 的差异收在算子分派和设备设置，复用现行模型与训练过程。以现有 `record`／`replay` 的配对输入做固定对照。CUDA 回放直接读归档，因此可以与 Linux 原生引擎准备并行。 [规格 B2、A2–A3](../specs/colab-online-training-20261206.md#b2-cuda-候选与-mac-短跑)

- [x] 新 Colab GPU 会话能按锁定依赖安装，确认实际用 CUDA 运行 BF16 并保持 GIL 关闭。
- [x] 代表性固定回放提交一次更新。记录与 Metal 同输入的 logP、损失、更新和容差。定向测试覆盖场景隔离、分段嵌入权重梯度与 MinGRU 前后向，保留末层读出的 FP32 路径。
- [x] Mac 通过 `autospire train --debug-validation` 在真实引擎上短跑并保存检查点。四局全部合格，共 180 个有效策略决策并提交一次更新。 [Mac 短跑事件](../.local/colab/mac-short-smoke/events.jsonl)
- [ ] 补一份真实归档中的两项以上联选。目前固定录制包括两条选一项后提交的路径，L4 上另有 3 条专项用例覆盖两选、三选及联合 logP。

2026-12-06 用同一四局归档和冻结检查点执行 Metal 与 CUDA 固定回放。Colab L4 使用驱动 580.82.07、MLX 0.32.4、CUDA 12.9 匹配头文件和 CPython 3.14.10t。关闭 TF32 后通过 18 条读出前后向用例。分段嵌入、变长自注意力和编译态 MinGRU 前后向用例也通过。

两边的 174 个有效决策均提交一次实际更新。相对录制行为的最大 logP 误差为 Metal 0.002501、L4 0.003441，低于 0.005。损失分别为 5.009847、5.010043，梯度范数分别为 4.76877、4.76583。L4 预热后固定回放更新耗时 1.55 秒，MLX 峰值活跃内存 1.33 GiB。本机保留最后一次 L4 回放日志 `.local/colab/l4-fixed-replay-fp32.jsonl`。

首版候选为 MLX 内置注意力。长期内核选择由真实形状及整轮证据决定。 [后端提案](../docs/adr/0010-shared-mlx-training-backends.md)

维护者暂停 GPU 验收。取得包含两项以上联选的真实归档和可用的 BF16 GPU 会话后，补做该归档的 Metal／CUDA 固定回放对照。
