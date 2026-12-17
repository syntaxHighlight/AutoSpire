---
id: perf-081
title: 单台长期 L4（asp-l4-overnight）同机配对 A/B 验收、贪心评估对照、行为审计与报告落盘
status: done
category: enhancement
triage: ready-for-agent
depends_on: [perf-078, perf-079, perf-080]
---

对应 [第 1 轮优化规格](../specs/gae-capture-and-actor-graph-opt-20261217.md) 的 D 部分。

## 改造范围

1. 复用已长期持有的 Colab L4 会话 `asp-l4-overnight`（**严禁新建实例、严禁 `colab stop -s asp-l4-overnight`、严禁 `git push`**），通过 `tar`/`git bundle` + `colab upload` 同步本地修改（保留 `.venv` 与 `target` 缓存）。
2. 在 `asp-l4-overnight` 上完成：
   - 相关 CUDA 单元测试（`tests/kernels/`、`test_cuda_graph.py`、`test_static_packing.py`、`test_online_training.py` 等）。
   - `base (18d28047)` vs `cand` 同机配对 `bench online`（10 轮 `warmup=2, drain=1, bootstrap=1, rloo_every=4, gae_horizon=192, concurrency=96, batch=32, groups=16, fixed_openings, --gpu-telemetry --diagnostics`）。
   - 同检查点 64 局 Ironclad `--greedy` 评估对照（base vs cand）。
   - 4 轮 `--debug-validation` 行为审计（`bootstrap=1, rloo_every=3`）。
3. 落盘 `reports/gae-capture-actor-graph-20261217.md` 与 `reports/gae-capture-actor-graph-20261217.json`，更新规格与工单状态，并执行 `colab sessions` 核实仅存 `asp-l4-overnight`。

## 验收条件

- [x] 综合吞吐相对 `1,232.2 dec/s` 净提升 ≥ +15%（目标 ≥ `1,450 dec/s`），GAE `capture_seconds` 降幅 ≥ 25%，RLOO 不回退。
- [x] 64 局贪心评估走 CUDA Graph 提速 ≥ 2×；4 轮 `--debug-validation` 最大 logP 误差 `<= 0.005`。
- [x] 报告 Markdown 与 JSON 已落盘，规格与工单状态已更新，`colab sessions` 确认仅存 `asp-l4-overnight`。

## 2026-12-18 验收

指定 L4 上完成 18d28047 和候选版各 10 轮，模型和训练配置相同。综合吞吐 1,489.3 决策/秒，相对规格基线提升 20.86%，相对本次重跑提升 12.78%。GAE 5.742 秒，RLOO 1,440.4 决策/秒。48 个 RLOO 组和首批 96 个 GAE 开局完全一致，后续补局清单不同，未通过逐开局同一性检查。受控预热贪心提速 2.31 倍，动作 64/64 局一致，四轮最大绝对 logP 误差 0.000187 以内。L4 测试 290 项通过。最终 colab sessions 仅列出 asp-l4-overnight，会话保留。详见[验收报告](../reports/gae-capture-actor-graph-20261217.md)。
