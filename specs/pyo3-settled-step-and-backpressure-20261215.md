# PyO3 3.14t 底座、整步 SettledStep 下沉、水位背压与批打包直写规格

## 问题陈述

在完成纯 Python 细粒度流水线（`perf-069..072`）与首批 Rust 原生下沉（`86dca97a`）后，系统在 Colab L4 上已解决单池长跑 Rust 帧内存 OOM 并将 `update_seconds` 降低 18%–29%，但仍存在 4 类结构性摩擦：

1. **FFI 边界碎片化与生命周期维护负担**：当前约 2,400 行 Python `ctypes` 胶水与裸指针/`weakref.finalize` 生命周期管理分散在 `src/autospire/engine/native_*.py`，每步在 Python 与 Rust 间多次往返。
2. **手写并发原语与先验静态 worker 配比**：`pool.rs` 使用手写 `std::sync::Mutex<VecDeque>` + `Condvar`，`host_workers.py` 在 12 vCPU 上硬编码 `(rust=5, settle=4, prepare=2)`，无法随硬件核数、GPU 消费速度或 Learner 忙闲动态自适应。
3. **按决策对象风暴**：`lane.settle` 与 `RecipeStep.__post_init__` 仍在 Python 侧把 Rust 已算好的零件拆包、过滤、再发回 Rust 打包，产生大量短生命周期对象并占用独立的 `settle` 线程池。
4. **批打包双重搬运**：`packing.py` 中 `pack_settled_steps` / `_settled_routes` / `history_records` 先动态拼接临时大数组与包装对象，再由 `prepare_static_history` 原样拷贝进锁页 `_Host` 槽位。

## 解决方案

以「**成熟底座替换 + 模型无关 IR 下沉 + 下游水位背压**」分四步推进：

1. **第一优先（底座升级，`perf-073`）**：
   - 在 `spire_native` 引入 `parking_lot` + `crossbeam-channel` 替换 `pool.rs` / `rollout.rs` 中的手写 `std::sync::{Mutex, Condvar, mpsc}`；
   - 通过可选 Cargo feature `python` 引入 `PyO3 0.30`（`#[pymodule(gil_used = false)]`，面向 Python 3.14t free-threaded）+ `rust-numpy 0.30`，与既有 `extern "C"` 符号平滑共存，确保 `cargo test` 零 `libpython` 依赖，并作为后续下沉与收缩的统一底座。
2. **水位背压（`perf-074`）**：
   - 在 `pool.rs` 引入基于下游 Actor/settle 队列水位的动态并发许可（`active_permits`），下游饱和时 Rust worker 自动休眠让核，饥饿时自动拉满，移除 `host_workers.py` 中的先验静态比例魔数。
3. **整步 `SettledStep` 下沉（`perf-075`）**：
   - 将 `RecipeStep` 中所有模型无关 IR 结算（`after_scene`、`actor_encoding`、`visible_*_rows`、`target_encoding`、`target_recipes`、`observed`、`history_csr`、`history_record`、`planning_record`）整合进 Rust，以 PyO3 `#[pyclass(frozen)]` + 零拷贝 `rust-numpy` 视图暴露，消灭独立 `settle` 池与按决策对象风暴。
4. **批打包 `out`-buffer 单遍直写与 `ctypes` 收缩（`perf-076`）**：
   - Python 100% 保留模型布局、CUDA Graph bucket 与 `_Host` 锁页内存所有权；Rust 通过 PyO3 + `rust-numpy` `PyReadwriteArray1` 提供单遍直写原语（`pack_static_history_into`、`pack_static_actions_into`、`pack_static_scene_tiles_into`），消除中间临时对象与二次拷贝，并逐步将热路径 `ctypes` 胶水收缩至 PyO3。
5. **第二优先（CUDA 变长注意力补测与 L4 端到端验收，`perf-077`）**：
   - 复用 [native-rollout-round3-20261214.md](../reports/native-rollout-round3-20261214.md) 已有证据（L4 `torch==2.15.0` 上 `Triton 64×32` 3.275 ms vs `varlen_attn` Flash 6.186 ms，`varlen_cudnn` 不支持 SM89），在 `scripts/bench_varlen.py` 增补编译态 `torch.nn.attention.flex_attention` 同机对照；仅当实测打平或更快时替换，否则保留自研 Triton 并留档。

## 实现决策

- **Cargo 特性隔离**：`spire_native` 新增 `python = ["dep:pyo3", "dep:numpy"]`（默认关闭），`spire_native/build.rs` 在启用 `python` feature 时调用 `pyo3_build_config::add_extension_module_link_args()`。`build_campaign.py` 在 release 构建时启用该 feature 并生成 `_spire_native.so`，`build_campaign.py --test` 保持纯 Rust 无 `libpython` 依赖。
- **Free-threaded 强校验**：PyO3 模块强制标注 `#[pymodule(gil_used = false)]`，Python 加载器 `src/autospire/engine/native_ext.py` 在加载后校验 `sys._is_gil_enabled() is False`。
- **模型无关边界**：Rust 侧禁止引入 PyTorch、CUDA Graph bucket 规格、`VisibleRound` 或 RLOO/lag 算法逻辑；批打包原语只接收调用方提供的可写切片与容量上限。

## 测试与验收

- [ ] `perf-073`：`cargo test`（无 `libpython`）与 PyO3 3.14t release 构建通过；`_spire_native.so` 加载后 `sys._is_gil_enabled() is False`，`rust-numpy` 原地直写与多线程并发测试通过。
- [ ] `perf-074`：移除 `host_workers.py` 先验 `5:4:2` 硬编码后，多核/高低并发下背压稳定无死锁，吞吐不低于静态最优配比。
- [ ] `perf-075`：Rust `SettledStep` 输出与现有 `RecipeStep` 逐字段一致，Python 侧独立 `settle` 池移除。
- [ ] `perf-076`：`out`-buffer 单遍直写输出与原路径逐位一致，热路径 `ctypes` / `weakref.finalize` 显著收缩。
- [ ] `perf-077`：Colab L4 完成 `FlexAttention` 对照与全套在线/Learner 配对验收，停机并核实 `colab sessions` 为空，结果写入 `reports/`。

## 范围之外

- 不引入通用 RL 框架（Ray RLlib / TorchRL / Sample Factory / EnvPool）或多进程 IPC。
- 不替换单进程 `PYTHON_GIL=0` + 共享 Rust arena、流式 `GroupPool`、显式 `ActorGraphs`（不盲目替换为 `torch.compile(mode="reduce-overhead")`）及领域特化 Triton/Metal kernel（`settled_records`、`root_pairs`、`sample_roots`、`SceneAttention*.metal`）。
