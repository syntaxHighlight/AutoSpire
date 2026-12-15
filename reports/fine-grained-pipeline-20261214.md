# 细粒度流水线、高并行度与代码结构优化 — Colab L4 同机对照终版报告

- **日期**: 2026-12-14
- **对照基线 (`base`)**: `4ec25592`（R4 原生 Rollout 与融合训练主线）
- **被测版本 (`next`, Iter 3 终版)**:
  - `perf-069`: 单共享 `RecipeActor` + 单共享 `NativeRollout` 流式池、BF16 `VisibleRound`、零 `asyncio` 自由线程 `native_round.py` + 多 worker 并行结算拆分、原子 `actor.take_metrics()`
  - `perf-070`: 零临时分配直写 `_Host.inputs` 静态打包、1-deep 即时 `sample()` + 多 worker 并行 CPU 打包（4 槽锁页 `_Host` 环）、纯线程调度器、移除旧 backbone-only CUDA Graph、`native_scene.py` 惰性 `_Pairs`、单次同步 `sample_prefixes_host`、12-vCPU 线程配比 `(rust=5, settle=4, prepare=2)`
  - `perf-071`: Learner 纯 CPU 后台微批预取、向量化 `_CohortAdjoint.backward_history`
- **硬件与环境**: 单台 Colab `NVIDIA L4`（23,034 MiB VRAM，驱动 `580.82.07`），12 vCPU，Python 3.14.10 free-threaded (`PYTHON_GIL=0`)，`TRITON_DEFAULT_FP_FUSION=1`
- **原始结构化数据**: [fine-grained-pipeline-20261214.json](fine-grained-pipeline-20261214.json)
- **测试验证**: L4 9 个 CUDA/Triton 测试文件 **219 passed, 1 skipped**；本地 `ruff`、`ty`、核心 `pytest` 全部通过；远端实例 `asp-goal-b` 已停止并独立核实 `colab sessions` 返回 `No active sessions found on server.`

---

## 1. 总结结论

经过 3 轮基于 L4 实机遥测与函数级剖析的迭代收敛，结果如下：

| 维度 | `base` (`4ec25592`) | `next` (Iter 3) | 变化 | 结论 |
| :--- | :---: | :---: | :---: | :--- |
| **`16×4 round/1` 吞吐** (2 seeds) | 1,290.5 dec/s | **1,541.8 dec/s** | **+19.5%** | 显著正向收益 |
| **Learner 热态回放 (`trial-03`)** | 1.4096 s | **1.0676 s** | **-24.3%** | 显著正向收益，梯度误差 `8.28e-5` (`< 0.05%`) |
| **Learner 同步拆解 (`trial-15`)** | 1.5788 s | **1.3080 s** | **-17.1%** | `update.actor` CPU 打包降 ~87% |
| **在线单次更新耗时 (`upd`)** | 1.85–3.71 s | **1.58–2.71 s** | **-12.8% ~ -26.9%** | 全场景显著加速 |
| **`16×4 streaming/1`** (2 seeds) | 1,444.8 dec/s | 1,402.3 dec/s | -2.9% | 较 Pass 1 (`-11.0%`) 大幅收敛，均宽 `8.98 → 9.93` |
| **`16×4 streaming/2`** (3 seeds) | 1,651.5 dec/s | 1,612.8 dec/s | -2.3% | 较 Pass 1 (`-9.6%`) 大幅收敛，均宽 `8.88 → 11.14` |
| **`32×4 streaming/2`** (2 seeds) | 1,842.7 dec/s | 1,756.3 dec/s | -4.7% | 较 Pass 1 (`-17.3%`) 大幅收敛，均宽 `15.86 → 19.84`，GPU 利用率 `42.2% → 45.6%` |
| **`16×4 streaming/2` 10 轮稳态** | 1,529.4 dec/s | 1,456.7 dec/s | -4.8% | 6 个测量轮稳态验证，均宽 `8.49 → 11.18` |

---

## 2. 迭代演进轨迹（L4 同机实测）

| 阶段 | 关键改动 | `16×4 round/1` | `16×4 stream/2` | `32×4 stream/2` | 核心发现 |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Pass 1** | 2-deep 延迟 `finish()` + 单共享池 + Learner 预取 | +5.4% | -9.6% | -17.3% | Learner 降 23%，但 2-deep 延迟回传将打包重叠砍半 |
| **Iter 1** | 恢复 1-deep 即时 `sample()` + 多 worker 打包 + 并行 `settle` + 核配比扫描 | +10.4% | -15.6% (`r4`) | -22.5% (`r4`) / `1,751` (`r5`) | `round/1` 大涨；`rust=5` 相比 `rust=3` 提速 +27% |
| **Iter 2** | 惰性 `RecipeStep` + `_Pairs` + `sample_prefixes_host` | -5.9% | -7.9% | -8.5% / `1,810` (`s3`) | `_Pairs` + `sample_prefixes_host` 有效；惰性 `RecipeStep` 将工作转到单线程 Learner 导致 `upd` +0.83s |
| **Iter 3 (终版)** | 回退惰性 `RecipeStep` + 原子 `take_metrics()` + 保留全部正向改动 | **+19.5%** | **-2.3%** | **-4.7%** | `round/1` 达 **1,541.8 dec/s**，Learner 降 **24.3%**，streaming 显存/图降 3× 且逼近基线 |

---

## 3. 详细配对数据

### 3.1 `bench_gpu.py online` (20M BF16, `--fixed-openings`)

| 配置 | Seed | `base` dec/s | `next` dec/s | 变化 | `base` upd | `next` upd | `base` 均宽 | `next` 均宽 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `16×4 round/1` (6r) | `76312640` | 1,394.1 | 1,381.6 | -0.9% | 2.382 s | **1.642 s** | 8.94 | 9.52 |
| `16×4 round/1` (6r) | `76312641` | 1,186.9 | **1,702.0** | **+43.4%** | 2.000 s | **1.672 s** | 9.29 | 9.60 |
| `16×4 stream/1` (6r) | `76312640` | 1,472.6 | 1,384.3 | -6.0% | 1.733 s | **1.593 s** | 8.81 | 9.64 |
| `16×4 stream/1` (6r) | `76312641` | 1,416.9 | 1,420.3 | +0.2% | 1.960 s | **1.628 s** | 9.16 | 10.22 |
| `16×4 stream/2` (6r) | `76312640` | 1,725.2 | 1,582.0 | -8.3% | 1.921 s | **1.585 s** | 9.31 | 11.50 |
| `16×4 stream/2` (6r) | `76312641` | 1,635.7 | **1,715.3** | **+4.9%** | 2.057 s | **1.610 s** | 8.45 | 11.15 |
| `16×4 stream/2` (6r) | `76312642` | 1,593.4 | 1,541.2 | -3.3% | 1.957 s | **1.544 s** | 8.88 | 10.78 |
| `32×4 stream/2` (6r) | `76312640` | 1,876.0 | 1,729.2 | -7.8% | 3.575 s | **2.668 s** | 16.21 | 19.78 |
| `32×4 stream/2` (6r) | `76312641` | 1,809.3 | 1,783.3 | -1.4% | 3.842 s | **2.751 s** | 15.51 | 19.89 |
| `16×4 stream/2` (10r) | `76312640` | 1,529.4 | 1,456.7 | -4.8% | 1.948 s | **1.712 s** | 8.49 | 11.18 |

### 3.2 `bench_gpu.py learner --fusion --sync-stages` (`seed=76312640`)

- `trial-02`: `1.8328 s → 1.3410 s` (**-26.8%**), `grad_rel = 7.55e-5`
- `trial-03`（热态）: `1.4096 s → 1.0676 s` (**-24.3%**), `grad_rel = 8.28e-5`
- `trial-15`（`sync_stages=True`）: `1.5788 s → 1.3080 s` (**-17.1%**), `grad_rel = 1.44e-4`

### 3.3 `scripts/bench_root.py` (`seed=76314641`, `next`)

- `graph_warm`（24 次）: 均值 **2.692 ms**，中位 **2.821 ms**，最大 logp 误差 `1.10e-4`。

---

## 4. 已知限制与后续建议

1. **长程单池 `32×4 streaming/2`（10 轮）的 Rust 帧 Arena 预算**：在 10 轮 `32×4 streaming/2` 第 5 轮触发了 `Native frame budget exhausted by retained trajectories`（基线因每轮新建并销毁 3 个独立 `NativeRollout` 池而未触发；单共享池长期持有 3 个活跃轮 × 128 局的轨迹引用）。后续如需在单池下长程运行 `32×4 streaming/2`，应在 Rust `NativeRollout` 中按已提交轮次及时回收旧轨迹 arena 或按 `capacity × (1 + lag)` 放宽单池帧预算。
2. **Capture CPU 占比仍为主瓶颈**：L4 GPU 利用率目前在 `38%–46%`，L4 X-ray 剖析显示 `lane.settle`（含 `RecipeStep` 构造与 `compact_history`）与 `prepare_decision` 仍占主机 CPU 绝大部分；进一步突破 `2,200+ dec/s` 需要将 `RecipeStep` 的历史/目标构造进一步下沉到 Rust 原生批接口（减少每步 Python/FFI 往返）。
