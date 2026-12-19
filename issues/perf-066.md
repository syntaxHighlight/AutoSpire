---
id: perf-066
title: 融合 Learner Residual+RMSNorm 与 PCGrad、升级 Varlen 注意力并完成第 3 轮 L4 验收
status: cancelled
category: enhancement
triage: ready-for-agent
depends_on: [perf-065]
---

[原生 Rollout 与全链路融合训练规格](../specs/native-rollout-and-fused-training-20261214.md#第-3-轮phase-3perf-065perf-066-learner-深度融合与高显存吃满)

## 背景与现状

在 `perf-065` 消除重复 cast/cat 与双遍 Critic 后，Learner 的剩余主要瓶颈集中在三处：
1. 每层 2 处 `tokens (FP32) + out (BF16) -> RMSNorm -> BF16` 产生大量 `CUDAFunctor_add<float>` 与 HBM 往返；`_PCGradSplit.backward`（`recipe_policy.py:167-215`）对 8 个逻辑组拆出 ~80 个 `<5 µs` 碎核。
2. `_triton_scene_attn_fwd` / `bwd`（`src/kernels/_triton_cuda.py:205-405`）硬编码 `BLOCK_M=32, BLOCK_N=32` 且未做 SM89 调优，反向拆成 `delta + dq + dkv` 三次发射。
3. 当前默认 `trainingMemoryBudgetMiB = 8192`（L4 实测峰值 5.45 GiB / 总显存 23 GiB）把单轮切为 7–10 个策略微批与多个 cohort，限制了单批 GEMM 规模。

## 改造范围

1. **Learner 融合 Triton 内核**：
   - 新增可反传 Triton 融合核 `Residual Add (FP32) + RMSNorm -> (updated_fp32_residual, norm_bf16)`，严格保留 FP32 残差累积语义。
   - 新增 Triton 融合 `_PCGradSplit.backward` 分段归约与投影核，严格保留逻辑 `pcgrad_stops` 边界。
2. **Varlen 注意力升级与高显存预算扩容**：
   - 在 L4 上实测对比 PyTorch 2.15 原生 Varlen FlashAttention / cuDNN SDPA 与 SM89 调优 Triton 注意力（融合反向 `delta`），采用净收益更高的路径。
   - 按设备实际显存校准 CUDA 默认训练预算（如 L4 15–16 GiB，仍受配置与环境变量控制）并放宽物理合批上限，将 64 局策略微批压至 2–4 批、History 固定为单 cohort。
   - 经实测有效的默认值同步落回代码并补单测。
3. **第 3 轮 L4 + Metal 端到端实机验收**：
   - 在单台 Colab L4 上执行无探针多种子同机对照（20M BF16、16×4、3+6+1、Lag 0/1 各 ≥ 3 种子），同步运行 `scripts/bench_gpu.py learner --fusion --sync-stages`（含 Kineto 核数与 GPU 活动占比统计）。
   - 释放云端实例并执行 `colab sessions` 核实无活动会话；完成本地 Metal 短轮、5 角色评估与检查点恢复回归。

## 验收条件

- [ ] **端到端硬验收（L4 无探针多种子）**：Lag 1 有效提交达到 **≥ 3,200 决策/s**（冲刺 4,000+），固定 Learner 独立回放从 2.11 s 压至 **≤ 1.0 s**；裁剪前梯度相对差 ≤ 0.05%、余弦 ≥ 0.99999；零失败/重试/递归异常，行为审计通过。
- [ ] **诊断参考**：单策略微批 Kineto 活动数较 1,500 大幅下降，L4 Lag 1 GPU 活动率显著抬升（目标 70%+）。
- [x] 本地静态检查、`pytest` 与 Metal 短轮恢复全通过；远端 L4 实例已释放且无活动会话；报告与 JSON 摘要写入 `reports/native-rollout-round3-20261214.md` 与 `.json`。

## 第 3 轮实测 · 2026-12-14

单台 L4 默认 15794 MiB，计量期 2–3 个策略批、单 History cohort 和单 Critic 批。Lag 1 / Lag 0 为 1242.1 / 913.7 决策/s。热态固定回放中位 1.253 s，三次裁剪前梯度最大相对差 0.01481%，最小余弦 0.9999999890，同版本行为审计通过。正式点 7680 局全终局，零失败、重试、截断和递归异常。Lag 1 活动率 47.0%，8 组 Kineto 1430 个活动。吞吐、回放和诊断目标未过，前置 perf-065 仍阻塞。

本机 952 通过、94 跳过，Metal 两进程续训、五角色评估和恢复通过。L4 专项复测 233 通过、30 跳过，权重专项文件 8 通过。已停机并核实无活动会话。[报告](../reports/native-rollout-round3-20261214.md) · [逐轮数据](../reports/native-rollout-round3-20261214.json)

2026-12-19：12-14 旧 20M 吞吐预估门槛未达标且已被后续架构演进取代，按维护者确认取消。
