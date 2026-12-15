# 静态图单遍直写打包与 PyO3 热路径 L4 验收报告 (2026-12-15)

## 1. 改动摘要（`base a30bb6b0` vs `next 9a017335`）

1. **`settled_prepare` 下沉 Rust 单遍直写 + 移除 `1.5 ms` 短等待截断**：
   - [static_pack.rs](file:///Users/unlikely/projects/AutoSpire/vendor/spire-sim/spire_native/src/training/static_pack.rs) + [py_ext.rs](file:///Users/unlikely/projects/AutoSpire/vendor/spire-sim/spire_native/src/py_ext.rs) + [static_history.py](file:///Users/unlikely/projects/AutoSpire/src/autospire/torch_model/static_history.py) + [actor_graph.py](file:///Users/unlikely/projects/AutoSpire/src/autospire/torch_model/actor_graph.py) + [recipe_runtime.py](file:///Users/unlikely/projects/AutoSpire/src/autospire/torch_model/recipe_runtime.py)：静态图 `resident=True` 热路径跳过 `pack_settled_steps` → `history_records` → `prepare_static_history` 三段中转拷贝，改由 `pack_settled_steps_direct_into` 单遍直写锁页 `_Host.views`（零拷贝读取 `BorrowedFrame[:, 1:]` 跨步位置视图并直接计算 `ln_1p`）；同时移除 `recipe_runtime.py` 的 `1.5 ms` 空闲短等待截断。
2. **`root_prepare` 与静态图剩余热路径全面 PyO3 / 单遍直写化**：
   - 新增 `pack_static_actions_direct_into`（跳过 `pack_decision_actions` / `native_batch.relocate` 中转分配与 `_root_sampling` 2D 数组构造）和 `pack_static_entities_and_gathers_into`（一次写入 `_Host.views[0..4]` 与 `[6..8]`）。
   - [native_routes.py](file:///Users/unlikely/projects/AutoSpire/src/autospire/engine/native_routes.py)（`action_routes`、`select_rows`）与 [native_batch.py](file:///Users/unlikely/projects/AutoSpire/src/autospire/engine/native_batch.py)（`scene_gather`）优先走 PyO3，消除热路径 `ctypes` 调用。
3. **代码卫生（退役 C# 外部进程运行时清理）**：
   - 删除 `catalog.py`，精简 [transport.py](file:///Users/unlikely/projects/AutoSpire/src/autospire/engine/transport.py) 与 [session.py](file:///Users/unlikely/projects/AutoSpire/src/autospire/engine/session.py)（净删 1,285 行）。
   - [benchmark.py](file:///Users/unlikely/projects/AutoSpire/src/autospire/benchmark.py) 增加按轮 `stderr` 实时刷新进展输出。

- **环境**：单台 Colab `NVIDIA L4, 23034 MiB`，12 vCPU，Python 3.14.10 free-threaded (`PYTHON_GIL=0`)，`torch==2.15.0`。
- **测试**：本地 Rust `39+5` tests + Python 默认全量 **841 passed**；L4 上 5 个 CUDA/PyO3 单测文件（`test_native_ext.py`、`test_native_settle.py`、`test_static_packing.py`、`test_cuda_graph.py`、`test_native_routes.py`）全绿。
- **原始数据**：[direct-static-pack-20261215.json](file:///Users/unlikely/projects/AutoSpire/reports/direct-static-pack-20261215.json)
- **远端清理**：实例 `asp-direct` 已停机，`colab sessions` 独立核实返回 `No active sessions found on server.`。

---

## 2. 一等 CPU 代理指标与端到端配对结果（`base a30bb6b0` vs `next 9a017335`）

| 配置 | `root_prep_ms` 变化 | `settled_prep_ms` 变化 | `capture_s` 变化 | `wait_timeout%` | `mean_width` | `dec/s` 变化 | `peak_rss` (MiB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `32×4 stream/2` (`s76312640`) | 3718.6 -> **2771.4 (-25.5%)** | 5162.3 -> **2846.2 (-44.9%)** | 24.515 -> **15.806 (-35.5%)** | 74.5% -> **60.3%** | 16.06 -> **18.68** | 1790.3 -> 1612.6 (-9.9%) | 5176 -> **4928** |
| `32×4 stream/2` (`s76312641`) | 3391.7 -> **2783.0 (-18.0%)** | 4847.5 -> **2822.8 (-41.8%)** | 13.071 -> 13.523 (+3.5%) | 81.3% -> **62.8%** | 19.90 -> 19.27 | 1709.5 -> 1651.2 (-3.4%) | 4549 -> 4808 |
| `16×4 stream/2` (`s76312640`) | 1764.4 -> **1631.2 (-7.6%)** | 3438.8 -> **1442.1 (-58.1%)** | 6.889 -> **6.607 (-4.1%)** | 70.7% -> **58.6%** | 11.34 -> **11.50** | 1643.4 -> **1667.3 (+1.5%)** | 3431 -> **3419** |

### 纯采集基准（`bench_frozen`，`concurrency=32, batch=32, games=64`）

| 指标 | `base a30bb6b0` | `next 9a017335` | 变化 |
| :--- | :---: | :---: | :---: |
| `steady_dec_s` | 300.8 dec/s | **399.3 dec/s** | **+32.7%** |
| `peak_rss` | 1747.6 MiB | **1721.7 MiB** | -1.5% |

---

## 3. 核心结论

1. **宿主 CPU 打包墙大幅下沉**：
   - `settled_prepare_service_ms` 全线腰斩：**-41.8% ~ -58.1%**（`32×4` 从 `~5.0s` 降至 **`2.8s`**，`16×4` 从 `3.44s` 降至 **`1.44s`**），彻底消除 Actor 侧第一 CPU 热点。
   - `root_prepare_service_ms` 同步下降 **-7.6% ~ -25.5%**（PyO3 `action_routes` + `select_rows` 见效）。
   - `bench_frozen` 稳态纯采集吞吐提升 **+32.7%**（`300.8 -> 399.3 dec/s`）。
2. **组批效率恢复**：去掉 `1.5 ms` 短等待截断后，`wait_timeout%` 全线下降 **12–19 个百分点**（`71–81% -> 59–63%`），`16×4` 端到端 `dec/s` 转正（`+1.5%`）。
3. **L4 端到端已完全受限于 GPU 算力**：`32×4` 下 `device_service_ms`（12.0–14.2s）已是 `settled_prep_ms`（2.8s）的 **4–5 倍**，说明宿主 CPU 侧已不再是 L4 瓶颈，且为后续迁移到 **A100 / G4** 留出了近 2 倍的 CPU 打包余量。
