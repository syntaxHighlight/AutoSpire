---
id: perf-001
title: 建立 GRPO 冷暖基线和模型分段计时
status: done
category: enhancement
triage: ready-for-agent
depends_on: []
---

为引擎、历史和输入输出优化提供可复用的分段计时入口。首轮 40M 数据显示 61.04 秒更新，但缺少历史与各头部的稳态归因。[规格 A1](../specs/grpo-runtime-io-20261122.md#5-验收与测量)

- [x] 从已有可信记录选固定小样本，装入一次。报告首次和预热后的 CPU 准备、历史汇聚与时序、场景、根/组合头、差分目标、梯度求值与累积。报告更新块和设备内存预算。
- [x] 记录长度、合法候选数、批宽、填充率，区分 GPU 调用与实际编译变体。以关键读写量或 Metal 时间线说明带宽、调用调度或 CPU 等待的证据。
- [x] 沿用已有引擎开局和策略计时，标清进程秒和组墙钟。样本和计时代码可供后续票对照。Swift 回归和性能测量分别报告。

固定使用 102 步和 31 步两局，共 133 个决策。在 M4 Pro 同一进程预热后做两次定时。同步细分把实体编码与历史汇聚、场景和动作／差分头分开。按实录长度构造的 101 步 BF16 探针在 MLX 提交处计数，暖调用由 1,198 次降至 221 次。独立 Metal System Trace 记录的计算命令缓冲区为 99 与 36，编译事件为 48 与 38，两项均含初始化和三次汇聚。[固定对照](../.local/grpo-runtime-io.BPCEyA/fixed-comparison.json) · [Metal 计数](../.local/grpo-runtime-io.BPCEyA/history-metal-io.json)
