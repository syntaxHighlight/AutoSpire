---
id: perf-052
title: CUDA 端到端集成验收、默认配置更新与性能报告
status: done
category: enhancement
triage: ready-for-agent
depends_on: [perf-045, perf-046, perf-047, perf-048, perf-049, perf-050, perf-051, perf-053, perf-054, perf-055, perf-056]
---

[CUDA 全链路优化规格](../specs/cuda-end-to-end-training-20261213.md)

## 背景与目标

在 `perf-045` ~ `perf-051` 全部合入后，需要以统一、无追踪探针、多种子的正式在线基准验收端到端 CUDA 吞吐收益，检验采集与更新的新平衡点与补位并发配置，确认 Metal 回归与检查点恢复无损，并将完整证据沉淀至 `reports/`。

## 验收与交付范围

- **L4 多种子正式在线对照**：
  - 沿用 [Phase 1–3 口径](../specs/training-performance-20261212.md)：20M BF16、16 组 × 4 局、3 预热 + 6 计量 + 1 排空，无追踪探针，拒绝任何失败、重试、截断或日志不一致样本。
  - Lag 0 与 Lag 1 各跑 ≥ 3 个独立种子，与 Round 0 基线（Lag 1: 465.6 决策/s、Lag 0: 282.9 决策/s，GPU 活动 20.9%）及 Round 1 实测（Lag 1: 543.4 决策/s、Lag 0: 374.5 决策/s，Lag 1 相对 Lag 0 更新退化 +41%）同口径对比，分列有效提交吞吐、采集/更新速度、重叠率、GPU 活动率、CUDA 分配器峰值与首轮冷启动，并附 `bench_learner.py` 全阶段无漏计拆解。
- **补位并发与默认配置收敛**：
  - 对比 64 局下零补位（并发 64）与保留补位槽（或适度扩大轮局数，单列更新频率变化）的尾批衰减与吞吐表现。
  - 结合 L4 与 Metal 实测结果，收敛 CUDA 推荐/默认运行参数（包括 `AUTOSPIRE_CUDA_SCENE_FUSION` 及是否调整 `configs/training/rloo-all-characters.yaml` 或按设备区分默认值），并在报告中明确记录取舍。
- **跨后端与恢复回归**：
  - 本机 Metal 完成全量单测、短轮在线训练、5 角色评估及跨进程检查点保存/恢复验收。
  - L4 完成 `tests/autospire/test_cuda_graph.py` 与新增 CUDA 专项测试，释放远程实例并确认无活动会话。
- **文档与报告交付**：
  - 在 `reports/` 写入正式验收报告（含复现命令、环境、种子、机器可读摘要路径、L4 与 G4/A100 外推边界及剩余瓶颈），并更新 [README.md](../README.md) 性能测量索引（如需要）。

## 验收条件

- [x] L4 20M BF16 无探针多种子（Lag 0/1 各 ≥ 3 种子）全部通过终局、提交与一致性校验，无重试与失败。
- [ ] L4 Lag 1 有效提交吞吐相比 465.6 决策/s 基线大幅提升（目标 ≥ 900 决策/s），Lag 0 同步提升至 ≥ 500 决策/s，Lag 1 相对 Lag 0 更新墙钟退化 ≤ 12%，GPU 活动率较 20.9% 明显抬升，CUDA 峰值显存保持在 8 GiB 预算内。
- [x] 本机 Metal `pytest -q tests/kernels tests/autospire`、短轮在线训练、5 角色评估与检查点恢复全部通过；`ruff check`、`ty check` 通过。
- [x] 正式报告已写入 `reports/`，远程实例已释放并记录复现入口与硬件外推边界。

## 2026-12-13 验证

同一 L4 两版各 Lag 各 3 种子，Lag 1 有效提交 543.4 决策/s，未达 900。Metal 三轮、五角色评估和跨进程恢复通过。实例已释放，服务端无活动会话。 [本地与 L4 验收证据](../reports/cuda-end-to-end-training-20261213.md)

## 第二轮验收复核

复核正式包全部 349 个文件与工作区一致。两版各 Lag 各 3 个独立种子，12 个正式点均通过。第二轮 Lag 0/1 提交 576.8/766.4 决策/s，Lag 1 GPU 活动 35.8%，正式峰值 5,353 MiB。Lag 1 未达 900 决策/s 和更新增幅 ≤12% 的预估。并发 48 的异常点排除，保留 L4 64/32、合批 8 及全局 28/16。Metal 三进程恢复和 15 局评估通过。再次查询 Colab 服务端无活动会话。按交接记录中已确认的效率和正确性口径关闭实施，未达的性能项保持未勾选。 [第二轮验收报告](../reports/cuda-end-to-end-training-round2-20261213.md)
