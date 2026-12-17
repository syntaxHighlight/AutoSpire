# GAE 采集流水线、Actor CUDA Graph 融合与代码卫生优化规格（第 1 轮 · 2026-12-17）

## 1. 基线实测事实（`HEAD 18d28047`，Colab L4 23 GiB / 12 vCPU / Torch 2.15.0+cu132）

在单台长期持有的 Colab L4 会话 `asp-l4-overnight`（`NVIDIA L4 23034 MiB`, 12 vCPU, 52 GiB RAM, CPython 3.14.10t free-threaded `PYTHON_GIL=0`, `torch 2.15.0+cu132`）上，针对当前默认生产配置 [scene-l12-d256](../configs/models/scene-l12-d256.yaml) + [rloo-all-characters](../configs/training/rloo-all-characters.yaml) 测得如下基线数据：

- **生产交替在线基准（`bench-base-mix`）**：10 轮（`warmup=2, drain=1, bootstrap=1, rloo_every=4, gae_horizon=192, concurrency=96, batch=32, groups=16, fixed_openings, --gpu-telemetry --diagnostics`），计量 7 轮（5 轮 GAE + 2 轮 RLOO）：
  - 综合吞吐：**`1,232.2 dec/s`**（总间隔 `81.26s` = 采集 `44.10s [54.3%]` + 更新 `36.82s [45.3%]`）。
  - **GAE**（5 轮，92,160 决策，占 2048 轮正式训练 87.5%）：**`1,218.9 dec/s`**（单轮 `capture=7.63–8.44s` 均值 `8.19s`，`update=6.31–8.69s` 稳态 `6.40s`）。
  - **RLOO**（2 轮，7,963 决策）：**`1,410.3 dec/s`**（单轮 `capture=1.48–1.68s`，`update=1.18–1.26s`）。
  - **GPU 利用率与显存**：整窗 `window_gpu=51.2%`，更新 `updates_gpu=83.1%`，**采集仅 `collection_gpu=24.5%`**（显存带宽利用率仅 `7.56%`）；`peak_vram_alloc=16.59 GiB`，`peak_rss=5.30 GiB`，`VisibleRound` 100% 复用（`4,469,781` 行）。
- **GAE 采集四大根因**：
  1. **续局 32 步历史首步退化 eager fallback**：第 2 轮冷开 GAE `cap=7.34s, dev=4.41s`；第 3/4 轮续局（95 个槽各带 32 步 `history_prefix`）飙升至 `cap=8.44s / 8.38s, dev=5.83s / 5.97s`（每轮多耗 **`+1.10–1.55s`**），根因是 `SegmentCollector` 轮末调用 `actor.finish()` 清空槽位，下轮首步提交 `len(unsettled)=32 > 1`，在 [recipe_runtime.py](../src/autospire/torch_model/recipe_runtime.py) 触发 `max(lengths) > 1` 回退 eager 路径。
  2. **`_segment_objectives` / `bootstrap_values` 同步串行开销**：[online.py](../src/autospire/training/online.py) 在 GAE 采集末尾同步调用 `model.bootstrap_values`，串行 `prepare_decision` 约 95 个截断边界，且分 3 块调用未启用 `frozen_cache` 的 Learner `model`。
  3. **GAE 热路径逐决策 asyncio/ctypes 往返与批碎片化**：GAE 96 槽经 `segments.py` -> `_play` -> `RustEngineSession.consume_recipe_action` -> `NativePool` 逐决策经过 3 次单线程 `asyncio` 事件循环、`asyncio.Lock` 以及每步新建 `View()`/`ct.create_string_buffer(4096)`/`_Job` ctypes 对象；同时 `recipe_runtime.py` 中 `_DEFAULT_MIN_BATCH=16` 在高并发下过早触发半满批次（直方图在宽 `16` 处高达 `1,036` 批，远超宽 `32` 的 `566` 批；宽 `17–23` 落入 CUDA Graph 24 桶造成 25–30% 填充浪费），单轮 `actor.batches=1,042–1,105`、`mean_width=17.5`、`wait_timeout` 占 ~33%；此外 `ActorGraphs.sample` 每次 `launch()` 后立即 `done.synchronize()`，批次间无 GPU/CPU 重叠。
  4. **Actor CUDA Graph 内部未融合 + 贪心评估禁用 CUDA Graph**：
     - [layers.py](../src/autospire/torch_model/layers.py) 的 `TransformerStack.packed_static` 以 `fused_norm=False` 运行（每图 24 次非融合 `F.rms_norm`+cast），推理态 `_swiglu` 回退非融合 `chunk + silu + mul`（18 次），且 `[G-L]` 6 层角色专家将 `shared (224w)` 与 `expert (448w)` 拆为两套独立 FFN（4 GEMM + 2 SwiGLU + 2 残差加）。
     - [_triton_cuda.py](../src/kernels/_triton_cuda.py) 的 `_swiglu_kernel` 使用 `src = idx + idx // D * D`（`D=672`），破坏连续向量化访存，在 96 槽 GAE 更新剖析（`bench-prof-gae`，总 CUDA `5.749s`）中独占 **`588.4 ms (10.24%)`**。
     - [recipe_runtime.py](../src/autospire/torch_model/recipe_runtime.py) 在 `self._greedy=True` 时禁用 `ActorGraphs`，导致每 128 轮一次的 6 角色 384 局贪心评估全部走慢速 eager 路径。
- **已核实的代码卫生与测试缺陷**：
  1. `ty check src tests scripts` 报错：[cli.py](../src/autospire/cli.py) 第 233 行 `publisher: object = None` 缺少协议/类型标注。
  2. 本地存在 `.env`（设置 `AUTOSPIRE_STORAGE=r2:autospire`）时，`pytest -q tests/autospire tests/kernels` 有 3 项 CLI/eval 单测因 `.env` 自动加载污染环境而失败。
  3. Rust 编译存在 2 条 `dead_code` 警告：[routes.rs](../vendor/spire-sim/spire_native/src/training/routes.rs) 的 `routes_vec` 与 `select_rows_raw`。

---

## 2. 第 1 轮优化范围与工程契约

所有改动必须严格遵守 [同步 RLOO 与 GAE 规格](synchronous-rloo-gae-20261217.md) 的同步 on-policy 契约（不引入异步 lag、旧策略缓存或改变优势/目标语义），以干净可维护的工程实现为原则。

### A. GAE 采集与 Actor 调度流水线（[perf-078](../issues/perf-078.md)）
1. **续局 32 步历史批量预热（`prime_histories`）**：
   - 在 GAE 轮次开始采集前，收集所有暂停槽的 `(run_id, history_prefix)`，在 Actor 设备线程通过一次批量编码写入各槽 `HistoryPool` 状态与最新 readout，并登记 `_histories[run_id] = (len(prefix), None)`。
   - 续局首步 `len(unsettled) == 0` 直接命中 CUDA Graph；严格保持“新轮权重重算 32 步前缀”语义，并通过 `--debug-validation` 验证行为 logP 最大绝对误差 `<= 0.005`。
2. **加速 `_segment_objectives` / `bootstrap_values`**：
   - 在 [online.py](../src/autospire/training/online.py) 中并行准备截断边界决策（复用 host executor），并复用已开启 `frozen_cache` 的同权重 `actor.model`（或单批启用 `frozen_weights()`）计算 `bootstrap_values`，消除串行准备与无缓存分块开销。
3. **降低 GAE 热路径调度与批碎片化开销**：
   - 优化 GAE 热路径（`segments.py` / `native_pool.py` / `rust_session.py` 或直连 OS 线程调度）：消除逐决策多次 asyncio 往返、`asyncio.Lock` 与每步临时分配 `View()`/`create_string_buffer(4096)`/`_Job`，保持 `SegmentCollector` 外部契约、暂停局跨 RLOO/评估存活、预算耗尽与取消释放语义不变。
   - 优化 `RecipeActor`（`recipe_runtime.py`）与 `ActorGraphs`（`actor_graph.py`）：高生产者数下改善凑批阈值避免 `min_batch=16` 过早发射半满批次，并实现 `ActorGraphs` 双缓冲/异步重放流水线（复用已有 `_Host` 环槽，在 `finish(k)` 与回调派发前提交下一批 `launch(k+1)`），消除批间 GPU 空泡。

### B. 2D 向量化 SwiGLU、Actor CUDA Graph 融合与贪心评估进图（[perf-079](../issues/perf-079.md)）
1. **2D 向量化 `_swiglu_kernel`**（`src/kernels/_triton_cuda.py`）：
   - 改为 `(row, col)` 2D 连续分块访存，严格保持 BF16 双重舍入与前反向数值精度，并在 CUDA 推理路径（含 `packed_static`）同样启用 Triton `swiglu`。
2. **Actor CUDA Graph 融合优化**（`layers.py`、`recipe_policy.py`、`static_backbone.py`、`_triton_cuda.py`）：
   - `TransformerStack.packed_static` 启用 `fused_norm=True`（消除 24 次非融合 `F.rms_norm` + cast）。
   - `[G-L]` 角色专家层在 `_refresh_frozen_cache` 中将 `shared (224w) + expert (448w)` 预融合为单组 `672w` 堆叠专家权重，在 `packed_static` 中以单次 `triton_grouped_linear` + 融合 SwiGLU + 单次 `triton_grouped_linear` 替代双 FFN；对 `triton_grouped_linear` 进行 SM89 BF16 分块调优并消除图内多余 `.contiguous()`。
3. **支持 `greedy=True` 走 `ActorGraphs`**（`actor_graph.py`、`static_actions.py`、`_triton_actor.py`、`recipe_runtime.py`）：
   - 移除 `not self._greedy` 对 `ActorGraphs` 创建与调用的限制；在 `_draw_roots`（`_triton_actor.py`）中以 `u < 0.0` 哨兵执行确定性 `argmax`（平局取最小索引，与 `torch.argmax` 一致），复用同一套已捕获 CUDA Graph。

### C. 代码卫生与测试隔离修复（[perf-080](../issues/perf-080.md)）
- 修复 `src/autospire/cli.py:233` 的 `ty check` 诊断（移除 `# type: ignore` 并使用显式 `Protocol` 或类型标注）。
- 修复 `.env` 自动加载污染 `test_cli.py` 与 `test_evaluate.py` 的测试隔离问题。
- 清理 `vendor/spire-sim/spire_native/src/training/routes.rs` 中 `routes_vec`、`select_rows_raw` 的 `dead_code` 警告。

### D. 单台长期 L4 同机配对验收与默认值收敛（[perf-081](../issues/perf-081.md)）
- 直接复用已预热的长期持有 Colab L4 会话 `asp-l4-overnight`（`/content/autospire` 已就绪）：
  - **严禁新建额外 Colab 实例，严禁停止或释放 `asp-l4-overnight`，严禁 `git push`**；同步本地修改请使用 `tar`/`git bundle` + `colab upload`（保留 `.venv` 与 `vendor/spire-sim/target`）。
  - 完成后执行 `colab sessions` 核实仅存 `asp-l4-overnight`。
- 经基准验证有效的参数与开关必须收敛为代码默认值并补充单测。

---

## 3. 验收标准（硬验收 vs 诊断参考）

### 硬验收
1. **端到端主基准（`asp-l4-overnight` 同机 `base 18d28047` vs `cand`）**：
   - `bench online`（10 轮 `warmup=2, drain=1, bootstrap=1, rloo_every=4, gae_horizon=192, concurrency=96, batch=32, groups=16, fixed_openings, --gpu-telemetry --diagnostics`）：
     - 综合 `committed_policy_decisions_per_second` 相对 `1,232.2 dec/s` 净提升 **≥ +15%**（目标 ≥ `1,450 dec/s`）。
     - GAE 单轮平均 `capture_seconds` 降低 **≥ 25%**（由 `8.19s` 降至 `≤ 6.1s`）。
     - RLOO `dec/s` 不回退（`≥ 1,410 dec/s`）。
2. **贪心评估加速与一致性**：
   - 同检查点 64 局 Ironclad `--greedy` 评估走 CUDA Graph，端到端提速 **≥ 2×**，动作与 eager 贪心一致。
3. **数值与稳定性**：
   - L4 上 4 轮 `--debug-validation`（`bootstrap=1, rloo_every=3`，覆盖 RLOO→GAE→GAE 续局 32 步前缀→RLOO）通过，行为 logP 最大绝对误差 `<= 0.005`。
   - `VisibleRound` 100% 复用，`peak_vram_alloc <= 18.5 GiB`，`peak_rss <= 7.0 GiB`，零 NaN/Inf/OOM。
4. **静态检查与测试**：
   - `ruff check src tests scripts`、`ty check src tests scripts`（0 诊断）、本地 `pytest -q tests/autospire tests/kernels`（`.env` 存在时 0 失败）、Rust `build_campaign.py --test`（零 `routes.rs` 警告）及 L4 CUDA 单测全部通过。
5. **交付物**：
   - 落盘 `reports/gae-capture-actor-graph-20261217.md` 与 `reports/gae-capture-actor-graph-20261217.json`，更新工单与本规格勾选状态；`colab sessions` 仅存 `asp-l4-overnight`。

### 诊断参考（记录于报告与 JSON，不因局部波动否决端到端更优方案）
- `actor.mean_batch_width`、`wait_timeout%`、`device_service_ms`、`settled_prepare_service_ms`、`collection_gpu%`、`updates_gpu%`、`bootstrap_s`、`_swiglu_kernel` 单算子耗时。

---

## 4. 工单清单

- [x] [perf-078](../issues/perf-078.md) GAE 续局历史批量预热、快速 bootstrap_values、热路径低开销化与 ActorGraphs 双缓冲/批宽收敛
- [x] [perf-079](../issues/perf-079.md) 2D 向量化 Triton SwiGLU、Actor CUDA Graph 融合专家 FFN/RMSNorm 与 greedy 进图支持
- [x] [perf-080](../issues/perf-080.md) 修复 `cli.py:233` ty 类型错误、`.env` 测试隔离失败与 `routes.rs` dead_code 警告
- [x] [perf-081](../issues/perf-081.md) 单台长期 L4（`asp-l4-overnight`）同机配对 A/B 验收、贪心评估对照、行为审计与报告落盘

## 5. 第 1 轮实测结果（2026-12-18）

同机十轮综合 1,489.3 决策/秒，相对规格基线提升 20.86%，相对同机重跑提升 12.78%。GAE 平均采集 5.742 秒，RLOO 1,440.4 决策/秒。VisibleRound 复用 100%，四轮行为审计最大绝对 logP 误差小于 0.000187。

相同检查点和请求分批的独立进程对照，64 局贪心动作完全一致，预热后提速 2.31 倍，进程冷启动为 1.87 倍。自然调度下不能保证独立运行的动作完全相同。在线对照的 48 个 RLOO 组和首批 96 个 GAE 开局一致，后续补局摘要不同。完整口径和限制见[验收报告](../reports/gae-capture-actor-graph-20261217.md)和[逐轮数据](../reports/gae-capture-actor-graph-20261217.json)。
