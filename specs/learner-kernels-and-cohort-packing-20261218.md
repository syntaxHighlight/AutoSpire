# Learner Kernels 与 GAE Cohort 打包优化规格（第 2 轮）

- 日期：2026-12-18
- 基线提交：`8cdc9a50`（第 1 轮已合入本地 `main`，L4 `asp-l4-overnight` 混合吞吐 `1,489.3 dec/s`，GAE `capture_seconds = 5.74s`，GAE `update_seconds = 6.38s`）
- 目标硬件：Colab NVIDIA L4 (`23,034 MiB VRAM`, 12 vCPU, 52 GiB RAM, Torch `2.15.0+cu132`, CPython `3.14.10t` `PYTHON_GIL=0`)
- 现有长持 L4 会话：`asp-l4-overnight`（**禁止 `colab stop` 或新建并行 GPU 会话**，复用 `/content/autospire`）
- 相关工单：[perf-082](../issues/perf-082.md)、[perf-083](../issues/perf-083.md)、[perf-084](../issues/perf-084.md)

## 1. 背景与实测瓶颈

第 1 轮将 GAE 采集耗时从 `8.19s` / `7.59s` 压降至 `5.74s`，总体吞吐提升至 `1,489.3 dec/s`。此时 **GAE Learner 更新（`6.38s/轮`，占 GAE 单轮 51.9% 墙钟）** 已成为头号瓶颈。

基于 L4 `bench-prof-gae` 与 `bench-learner-gae/trial-04.json` 的直接测量证据，Learner 存在四个明确瓶颈：

1. **ResidualNorm 前反向 + `dw.sum(0)`（~`840 ms`/次更新，占 Learner CUDA 14.6%）**：
   - `_ResidualNorm`（`296.4 ms`, 554 次调用）+ `_ResidualNormBackward`（`397.7 ms`, 554 次调用）+ `dw.sum(0)`（`aten::sum`, `192.3 ms`）。
   - `_add_norm` 当前按单行（256 元素）启 1 个 program，grid 过碎；`_add_norm_bwd` 写出数千行局部 `dw` 再调用独立 `aten::sum(0)` 归约。
2. **Attention QKV 反向 `aten::cat`（~`255 ms` CPU / `157.5 ms` CUDA `CatArrayBatchedCopy`, 296 次调用）**：
   - `src/autospire/torch_model/layers.py` 中 `F.linear(normalized, weight).chunk(3, dim=-1)` 把连续 QKV 拆成 3 个张量传入 `_TritonSceneAttentionFn`，导致反向对 296 层全部触发 `aten::cat([dq, dk, dv], dim=-1)` 拷贝。
3. **Relation Attention 前反向 CPU 开销与原子竞争**：
   - `_Relations`（`232.7 ms` CPU）+ `_RelationsBackward`（`802.3 ms` CPU, 22 次调用）+ 1-edge-per-program 对 `DWeight`/`DReverse`/`DEmbedding` 的高频全局原子写竞争。
4. **GAE Cohort 碎片化与双遍历史/Critic 重复计算**：
   - GAE 96 条段按 slot 顺序混合，未按 `history_length`（`20..224`）排序打包，导致单轮拆成 `~10–13` 个历史 cohort 和 `18–25` 个小微批（`55%` kernel `<5 us`，`34%` GPU bubble），同时 Pass 1 与 Pass 2 存在重复的历史编码与 Critic 前向开销（`~450–600 ms`/轮）。
   - 当前 L4 峰值显存仅 `16.12 GiB`（预算上限 `19.18 GiB`），有约 `~3.0 GiB` 安全显存余量可用于增大 microbatch / 消除重复前向。

## 2. 必须遵守的硬约束

- **严格维持同步 on-policy RLOO/GAE 语义**（见 [synchronous-rloo-gae-20261217.md](synchronous-rloo-gae-20261217.md)）：
  - 不允许异步延迟、跨轮复用旧策略参数缓存或改变 GAE/RLOO 数学定义（含 advantage、value target、entropy、clip、KL、gradient accumulation 数学等价性）。
  - 排序打包改变的是段/微批顺序，但必须保证**每条样本的 loss / advantage / gradient 归约在数学上与未排序等价**（允许 BF16 浮点顺序误差，受下方硬门槛约束）。
- **只维护现行契约**：按 `AGENTS.md`，无需保留旧内核路径的兼容开关或旧接口探测分支。
- **不执行 `git push`**，不提交 `.agents/` 或 `.local/`。
- **保持 `asp-l4-overnight` 存活**：验证期间只使用 `asp-l4-overnight`，不要 `colab stop`，不要新建额外 GPU 会话。

## 3. 优化工作项

### 3.1 `perf-082`：Learner Triton 内核与零 `aten::cat` Packed-QKV Attention

1. **Multi-row `_add_norm` / `_add_norm_bwd` 融合**：
   - 将 `_add_norm` 与 `_add_norm_bwd` 改造为多行分块（`BLOCK_M` / 2D tiling），减少 launch 数量与访存开销。
   - 在 `_add_norm_bwd` 中按 program / SM 分块归约 `dw`（或直接使用 `atomic_add` 到少量固定分块缓冲后做极小归约），消除 `~192 ms` 的大矩阵 `dw.sum(0)` 开销。
2. **Packed-QKV `_TritonSceneAttentionFn`**：
   - 让 `_TritonSceneAttentionFn` 直接接受连续的 packed `qkv` 张量（`[N, 3 * D]` 或等价打包布局），反向直接写出连续 `dqkv`，彻底消除 296 层 Transformer 反向的 `aten::cat([dq, dk, dv], dim=-1)` / `CatArrayBatchedCopy`。
3. **`_Relations` / `_RelationsBackward` CPU 与原子竞争优化**：
   - 降低 Python/autograd wrapper 调度开销（缓存静态形状/步长元信息、消除热路径重复 tensor 构造或同步），并优化 backward 中对 `DWeight`/`DReverse`/`DEmbedding` 的归约策略（如边分块/共享局部累加后再写回），降低全局原子竞争。

### 3.2 `perf-083`：GAE 历史长度排序打包、微批合并与双遍冗余消除

1. **按 `history_length` 排序打包 GAE Cohort**：
   - 在 GAE Learner 构建 cohort / microbatch 前按 `history_length` 排序（保持确定性 tie-break），减少 padding 浪费与碎片 cohort 数量。
2. **合并小微批 & 消除 Pass 1 / Pass 2 重复开销**：
   - 在显存安全阈值内（`peak_vram_alloc <= 18.5 GiB`，`alloc_retries == 0`）增大有效 microbatch 覆盖率，减少 `<5 us` 碎 kernel 与 GPU bubble。
   - 审查 GAE Pass 1（value/advantage 计算）与 Pass 2（policy/value 更新）之间可安全复用且不破坏 on-policy 语义的中间结果或合并前向，消除冗余历史编码 / Critic 计算；如某项复用会导致显存超标或数值偏差，以 L4 实测数据为准取舍并记录。

### 3.3 `perf-084`：L4 配对 A/B 验收与报告

在 `asp-l4-overnight` 上对基线 `8cdc9a50` 与第 2 轮改动执行**同机配对验证**：

1. **端到端混合基准**（与基线完全一致的参数）：
   - 10 轮交替 RLOO+GAE（`warmup=2, drain=1, bootstrap=1, rloo_every=4, gae_horizon=192, concurrency=96, batch=32, groups=16, fixed_openings, --gpu-telemetry --diagnostics`）。
2. **Learner 专项基准与梯度对齐**：
   - `scripts/bench_learner.py`（GAE 与 RLOO），核对步耗时、峰值显存、梯度余弦相似度与最大绝对误差。
3. **数值与稳定性校验**：
   - 4 轮 `--debug-validation` 核对 `max_abs_logp_error`、`VisibleRound` 复用率、无 NaN/Inf、无 `alloc_retries`。
4. **全量测试与静态检查**：
   - 本地：`uv run --project . --locked ruff check src tests scripts`、`uv run --project . --locked ty check src tests scripts`、`uv run --project . --locked pytest`、`cargo test`（如触及 Rust）。
   - L4 CUDA：`pytest` CUDA 相关测试全部通过。
5. **产出报告**：
   - 写入 `reports/learner-kernels-cohort-20261218.md` 与 `reports/learner-kernels-cohort-20261218.json`（含原始逐轮指标、显存、GPU 利用率与 A/B 对比）。

## 4. 验收门槛

| 指标 | 基线 (`8cdc9a50`) | 硬验收门槛 | 目标值 |
| --- | ---: | ---: | ---: |
| GAE 平均 `update_seconds` | `6.38s` | `<= 5.10s` (`-20%`) | `<= 4.50s` |
| 10 轮混合吞吐 (`dec/s`) | `1,489.3` | `>= 1,640` (`+10%`) | `>= 1,750` |
| `bench_learner` 梯度余弦相似度 | `1.0000` | `>= 0.9995` | `>= 0.9998` |
| 4 轮 `--debug-validation` max abs logP | `0.000187` | `<= 0.005` | `<= 0.001` |
| L4 `peak_vram_alloc` | `16.12 GiB` | `<= 18.5 GiB` | `<= 18.0 GiB` |
| `alloc_retries` | `0` | `== 0` | `== 0` |
| 本地 + L4 测试 / ruff / ty | 全绿 | 全绿 | 全绿 |
