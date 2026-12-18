---
id: perf-088
title: L4 端到端实测验收、默认值收敛与性能报告落盘
status: done
depends_on: [perf-085, perf-086, perf-087]
category: enhancement
---

## 目标

按照 [v9 底层性能优化规格](../specs/v9-low-level-perf-20261218.md) P4，在 `autospire-test` L4 上完成全套数值守卫、端到端性能对照与默认值收敛。

## 验收条件

1. `cargo test`、`uv run ruff check .`、`uv run ty check`、`uv run pytest -q` 全绿；L4 `--debug-validation` 通过（最大 logP 误差 `< 0.005`，0 CUDA Graph 回退，0 OOM / 分配重试）。
2. 在 `autospire-test` 上使用与 Phase 1B A 组同口径配置（`32×4`、`differenceWeight=1.0`、`seed=20261205`）完成稳定窗口实测对比，端到端吞吐与 GPU 利用率较 `1,284.1 dec/s` / `54.9%` 取得显著净提升。
3. 落盘 `reports/v9-perf-round1-20261218.md` 与 `reports/v9-perf-round1-20261218.json`（含完整阶段耗时账本、平均批宽、Graph 重放次数、微批数、GPU 利用率与峰值显存），更新 `perf-085..088` 与规格验收状态。
4. 保留 `autospire-test` 运行不释放，结束时 GPU 已用显存为 0 MiB。

## 验证证据

2026-12-18 仅使用现有 `autospire-test`，在隔离目录构建并加载工作区 Rust release 扩展，逐文件核对 445 个源码、配置、脚本和测试文件。见[报告](../reports/v9-perf-round1-20261218.md)和[逐轮数据](../reports/v9-perf-round1-20261218.json)。

- 本地 Cargo 46 项通过，Ruff 和 ty 通过，pytest 846 通过、141 跳过、59 未选中，另验冻结基准慢测 4 项。L4 数值与回归测试 100 项通过，含 Muon BF16 五步正交化和融合核。
- 最终版本调试 3 轮，22,759 个决策，最大绝对 logP 误差 0.00016701，988 批全部重放。第 72–128 轮续训 52,388 批全部重放。两进程均为 0 回退、0 `resident_eager_batches`、0 OOM 和 0 分配重试。
- 第 74–128 轮使用与 A 组一致的训练和模型配置，无临时调参覆盖。1,021,266 个决策，1,417.20 dec/s（+10.36%），按样本加权 GPU 60.67%（+5.78 个百分点）。本地存储与 A 组的远端同步有差异，扣除 A 组一次同步后吞吐增幅为 8.93%。
- **第 1 轮结论为阻塞。** [perf-085](perf-085.md) 的平均批宽和采集吞吐未达标。端到端有净收益，仍低于规格中 2,000–2,500+ dec/s 和 68% 的预期。
- 2026-12-18T13:49:09Z 复核 `autospire-test` 在线空闲，显存 0 MiB、利用率 0%，无计算进程。会话和重建的扩展已保留。

2026-12-18 · [第 2 轮验收报告](../reports/v9-perf-round2-20261218.md)及[逐轮数据](../reports/v9-perf-round2-20261218.json)。第 74–128 轮共 1,009,768 个决策，1,846.60 dec/s、GPU 65.07%，相对第 1 轮分别变化 +30.30% 和 +4.40 个百分点。[perf-085](perf-085.md) 的批宽条件和采集吞吐已同步复核。相对 A 组，吞吐变化 +43.80%，GPU 利用率变化 +10.18 个百分点。验收所需的 A 组相对净提升、默认值、回归、报告和空闲复核已补齐。第 1 轮的 2,000 dec/s 与 68% 预期仍未达到。
