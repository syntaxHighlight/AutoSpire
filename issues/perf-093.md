---
id: perf-093
title: L4 端到端验收、torch.profiler 复核与第 2 轮报告落盘
status: cancelled
depends_on: [perf-089, perf-090, perf-091, perf-092]
category: enhancement
---

## 目标

按照 [v9 底层性能优化第 2 轮规格](../specs/v9-perf-round2-20261218.md) R5，在现有 `autospire-test` L4 上完成全套数值守卫、同口径稳定窗口端到端验收、`torch.profiler` 核账本复核与默认值收敛。

## 验收条件

1. `cargo test`、`uv run ruff check .`、`uv run ty check`、`uv run pytest -q`、L4 CUDA 回归与 L4 `--debug-validation` 全绿（最大 logP 误差 `< 0.005`、0 Graph 回退 / 0 `resident_eager_batches`、0 OOM / 分配重试）。
2. 在 `autospire-test` 上以同口径（`32×4`、`differenceWeight=1.0`、`seed=20261205`、无临时环境变量覆盖）完成稳定窗口实机验收，相对第 1 轮（`1,417.20 dec/s` / GPU `60.67%`）取得大幅净提升。
3. 落盘 `reports/v9-perf-round2-20261218.md` 与 `reports/v9-perf-round2-20261218.json`（含新 `torch.profiler` 内核账本、阶段耗时、`settled_prepare_overlap_ms`、平均批宽、微批数与显存峰值），更新 `perf-089..093` 与规格状态。
4. 保持 `autospire-test` 在线不释放，结束时 GPU 显存 0 MiB 空闲。

## 验证证据

仅使用现有 autospire-test，在独立目录逐文件校验源码并编译加载 release 扩展。新版从第 1 轮训练至第 71 轮，38,246 批全部重放。后续独立进程从该检查点续训，剖析与调参各自计时。

2026-12-18 · [第 2 轮验收报告](../reports/v9-perf-round2-20261218.md)及[逐轮数据](../reports/v9-perf-round2-20261218.json)。Cargo 56 项通过。Ruff 与 ty 通过，pytest 858 通过、166 跳过、59 未选中，L4 CUDA 及相关回归 572 通过，默认未选中的 5 项慢测单跑全部通过。L4 调试最大 logP 误差 0.000365496，861 批全部重放。续训 45,107 批全部重放，0 Graph 回退、0 resident_eager_batches、0 OOM、0 分配重试。第 74–128 轮共 1,009,768 个决策，1,846.60 dec/s、GPU 65.07%，相对第 1 轮分别变化 +30.30% 和 +4.40 个百分点。未达到 2,100 dec/s 与 72%，保留进行中。2026-12-18T15:59:22+00:00 核实 autospire-test 在线，显存 0 MiB，无计算进程。

额外归一化对照的第 87 和 90 轮各有一局两次达到步数上限，未通过每轮 128 局合格的核对，详见[完整窗口对照](../reports/v9-perf-round2-20261218.md#归一化完整窗口对照)。

[采集探针](../reports/v9-perf-round2-20261218.md#采集阶段的独立计时)测得 Python 结算每千决策消耗 696.93 ms 线程 CPU 时间，其中场景布局与目标编码视图占 203.49 ms。正式窗口采集阶段 GPU 利用率 31.86%，联合更新 96.99%。其余耗时不变时，还需从采集节省约 65.34 ms/千决策。

2026-12-19：12-18 v9 第 2 轮吞吐预估门槛未达标，且 12-19 模型结构与词表已重构需重新剖析，按维护者确认取消。
