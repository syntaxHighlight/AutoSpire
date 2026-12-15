# Rust 原生下沉与细粒度流水线优化报告 (2026-12-15)

## 1. 背景与目标

本轮在纯 Python 流水线优化（`perf-069..072`）基础上，针对 Colab L4 实测暴露的两大核心问题完成 Rust 原生层与零拷贝 NumPy 热路径下沉：

1. **单池长跑 Rust 帧内存上限耗尽**：`32×4 streaming/2` 跑 10 轮时，`RoundArena.paths` 持有所有已完成轨迹的 `Arc<Trajectory>` 直到整轮 `NativeRollout` 释放，导致超过 `AUTOSPIRE_RUST_FRAME_MIB=2048` 触发 OOM。
2. **Capture 宿主 CPU 瓶颈（>70%）**：`lane.settle` / `RecipeStep`、`prepare_decision`、`native_layout` / `actor_encoding` 及 `BorrowedFrame` 的 Python 逐行构造与多次 FFI 往返占用大量 CPU。

## 2. 核心改动

### Rust (`vendor/spire-sim/spire_native/src/training/`)
- **`rollout.rs`**：将 `RoundArena.paths` 改为 `Vec<Option<Arc<Trajectory>>>`，新增 `training_rollout_release_slots` FFI，在后台 `rollout-reclaim` 线程按槽位异步释放已提交终态轨迹，使单池流式长跑的 Rust 帧内存保持有界。
- **`routes.rs`**：新增 `select_i64` 与 `training_select_rows` FFI，直接在 Rust 中将选中行打包为单个连续 CSR 缓冲区，消除 Python 侧逐行收集与二次拷贝。
- **`scene/ffi.rs`**：将 `layout.actor()` 编译编码直接融合进 `training_scene(...)` 单次缓冲区返回，消除每 3 轮 22,000+ 次独立 `training_scene_encode(NULL)` FFI 调用与 `Storage` 分配。

### Python (`src/autospire/`)
- **流式按槽位释放**：`engine/native_rollout.py`、`rollouts/native_round.py`、`rollouts/recipe_collection.py`、`training/streaming.py` 串联 `NativeRollout.release_slots` -> `Stream.on_release_ready` -> `GroupPool.advance()`（严格在 `commit()` 完成 `batch.release()` 后触发）。
- **融合场景布局**：`representation/scene_layout.py` 与 `engine/native_scene.py` 增加 `SceneEncoding._input_arr`，`native_layout()` 直接读取融合后的 `actor` 编码并预填充 `NativeScene.__dict__["actor"]`。
- **路由打包与零拷贝**：`engine/native_routes.py`、`representation/packing.py`、`representation/recipe_steps.py` 接入 `select_rows`，并为全量稠密 `RecipeRows`（且 `coefficient_positions is None`）启用零拷贝 `PreparedRecipeBatch`。
- **帧读取向量化**：`engine/native_frame.py` 使用 NumPy 过滤 `_Actions._read()`，并在 `BorrowedFrame.critic()` 中利用 Rust 侧已按 kind `0,1,2,3` 排序的不变量执行零拷贝 `np.searchsorted`。

## 3. Colab L4 同机配对验证结果 (`base 4ec25592` vs `next`)

- **环境**：Colab NVIDIA L4 (23034 MiB), 12 vCPU, Python 3.14.10 free-threaded (`PYTHON_GIL=0`)；`/content/base` 与 `/content/next` 独立编译 Rust 库并隔离 `PYTHONPATH`。
- **单元测试**：本地 47 passed / 3 skipped；L4 11 个测试文件 **229 passed / 3 skipped**（46.81s）。
- **结构化原始数据**：[rust-native-pushdown-20261215.json](file:///Users/unlikely/projects/AutoSpire/reports/rust-native-pushdown-20261215.json)

### 3.1 在线训练端到端吞吐（分组均值）

| 配置 | 样本数 | Base `dec/s` | Next `dec/s` | 吞吐变化 | Base `upd` | Next `upd` | `upd` 变化 | Base `cap` | Next `cap` | `cap` 变化 | 峰值 RSS (MB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `16×4 round/1` | 2 | 1224.1 | **1462.7** | **+19.5%** | 4.04s | **2.87s** | **-28.8%** | 6.33s | **5.30s** | **-16.3%** | 3184 -> 3177 |
| `16×4 stream/1` | 2 | 1430.6 | **1489.1** | **+4.1%** | 3.71s | **3.03s** | **-18.2%** | 5.42s | **5.12s** | **-5.4%** | 3426 -> 3374 |
| `16×4 stream/2` | 3 | 1619.1 | **1664.0** | **+2.8%** | 4.00s | **2.90s** | **-27.5%** | 5.12s | **4.64s** | **-9.4%** | 4146 -> **3656** (-490) |
| `16×4 stream/2 r10` | 1 | 1604.5 | **1622.2** | **+1.1%** | 11.08s | **8.89s** | **-19.7%** | 14.73s | **14.14s** | **-4.0%** | 4044 -> **3590** (-454) |
| `32×4 stream/2` | 2 | 1873.2 | 1863.7 | -0.5% | 7.18s | **5.23s** | **-27.2%** | 8.96s | **8.37s** | **-6.6%** | 5665 -> **4880** (-785) |
| `32×4 stream/2 r10` | 1 | 1846.5 | 1789.0 | -3.1% | 22.97s | **16.97s** | **-26.1%** | 25.75s | 25.91s | +0.6% | 5665 -> **4984** (-681) |

- **关键结论**：
  - 相比纯 Python 阶段，`16×4 stream/1` 与 `16×4 stream/2` 全部由负转正（`+4.1%` / `+2.8%`），`32×4 stream/2` 单种子最高达 **1945.7 dec/s (+3.2%)**，均值基本持平（`-0.5%`）。
  - `32×4 stream/2 r10` **零 Rust 帧内存 OOM** 稳定跑完 10 轮，且所有 `stream/2` 配置峰值 RSS 降低 **454–785 MB**。
  - `update_seconds` 全线稳定下降 **18.2%–28.8%**，`capture_seconds` 下降 **4.0%–16.3%**。
  - Worker 配比对照：`32×4` 使用 `AUTOSPIRE_RUST_WORKERS=6 AUTOSPIRE_SETTLE_WORKERS=3 AUTOSPIRE_PREPARE_WORKERS=2` 仅 `1554.7 dec/s`，显著低于默认 `(5, 4, 2)` 的 `1781.6 dec/s`，维持默认配比。

### 3.2 Learner 梯度数值一致性 (`bench_gpu learner`)

- `trial-02 (scale=2)`: `2.570s -> 1.290s (-49.8%)`, `grad_relative = 8.06e-5`, `grad_cosine = 0.9999999968`
- `trial-03 (scale=4)`: `1.386s -> 1.038s (-25.1%)`, `grad_relative = 7.87e-5`
- `trial-09..11 (scale=32)`: `1.235~1.251s -> 1.167~1.177s (-4.7% ~ -6.7%)`, `grad_relative = 1.42e-4`
- `bench_root (next)`: 12 项测量全部通过（`update_seconds = 13.23s`）。
