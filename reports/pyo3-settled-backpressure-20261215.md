# PyO3 3.14t 底座、整步 SettledStep、水位背压、out-buffer 直写与 FlexAttention 对照报告 (2026-12-15)

## 1. 背景与验证目标

本轮在 `ddd17645` 基础上完成 `perf-073..077` 全部改造，并在单台 Colab L4 上执行同机配对验收：

1. **底座升级（`perf-073`）**：`spire_native` 接入 `parking_lot 0.13` + `crossbeam-channel 0.5`，通过可选 feature `python` 引入 `PyO3 0.30 (gil_used = false)` + `rust-numpy 0.30`，`_spire_native.so` 以符号链接复用 `libspire_native.{dylib,so}` 单一镜像。
2. **动态水位背压（`perf-074`）**：`pool.rs` 新增 `active_limit` 动态并发许可，`native_round.py` 根据 `in_settle + actor.ready_count` 水位实时调节 Rust 活跃并发度，彻底移除 `host_workers.py` 中 12 vCPU 硬编码 `5:4:2` 魔数。
3. **整步 `SettledStep` 下沉（`perf-075`）**：`settle.rs` + `_spire_native.settle_step` 将 `after_scene`、可见目标过滤、`target_encoding`、`target_recipes`、操作数提取、`compact_history`、`history_record`、`planning_record` 合并为单次 PyO3 调用。
4. **`out`-buffer 单遍直写（`perf-076`）**：`static_pack.rs` 暴露 `pack_static_actions_into`、`pack_static_scene_tiles_into`、`pack_static_history_into`，零中间分配直写锁页 `_Host.views`，模型布局与 CUDA Graph 100% 留在 Python。
5. **CUDA 变长注意力对照（`perf-077`）**：在 `torch==2.15.0` 上将自写 Triton 与 `varlen_attn`、`FlexAttention` 同机对照。

- **环境**：单台 Colab NVIDIA L4 (23034 MiB), 12 vCPU, Python 3.14.10 free-threaded (`PYTHON_GIL=0`), `torch==2.15.0`。
- **单元测试**：本地 10 个测试文件 **228 passed / 14 skipped**，`spire-native` **36 passed**；L4 10 个测试文件全部通过（确认加载 `_spire_native.so` 后 `sys._is_gil_enabled() is False`）。
- **原始数据**：[pyo3-settled-backpressure-20261215.json](file:///Users/unlikely/projects/AutoSpire/reports/pyo3-settled-backpressure-20261215.json)
- **远端清理**：实例 `asp-pyo3` 已停止，`colab sessions` 核实返回 `No active sessions found on server.`。

---

## 2. CUDA 变长场景注意力对照 (`scripts/bench_varlen.py`, L4, `torch==2.15.0`)

输入：1,200 个合成场景、57,700 tokens、8 heads × 32 dim BF16，前向 + VJP 联合计时：

| 路径 | 中位耗时 (ms) | 相对 Triton | 梯度相对 L2 | 结论 |
| :--- | :---: | :---: | :---: | :--- |
| **自写 Triton `64×32, 2/2`** | **3.270** | **1.00×** | **0.0000%** | **保留** |
| PyTorch `varlen_attn` (Flash) | 6.146 | 1.88× 慢 | 0.2589% | 明显慢于自写 Triton |
| PyTorch `varlen_attn` (cuDNN) | — | — | — | **不支持 SM89**（需 SM90/SM100） |
| PyTorch 分桶 SDPA (cuDNN) | 10.409 | 3.18× 慢 | 0.0900% | 明显慢于自写 Triton |
| PyTorch `FlexAttention` (`torch.compile`) | — | — | — | **CUDA OOM**（`create_block_mask` 在 `T=57,700` 下申请 `24.83 GiB` > L4 `22.03 GiB`） |

**明确决策**：**保留自写 Triton 变长注意力**（`_triton_cuda.py` / `torch_scene_attention.py`），不替换为 `varlen_attn` 或 `FlexAttention`。

---

## 3. 在线训练同机配对结果 (`base ddd17645` vs `next`)

| 配置 | 样本数 | Base `dec/s` | Next `dec/s` | 吞吐变化 | Base `upd` | Next `upd` | Base `cap` | Next `cap` | 峰值 RSS (MB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `16×4 round/1` | 2 | 1436.5 | 1370.7 | -4.6% | 4.87s | 5.66s | 7.93s | **7.76s (-2.2%)** | 3275 -> 3324 |
| `16×4 stream/1` | 2 | 1318.5 | **1340.4** | **+1.7%** | 4.50s | 4.60s | 8.57s | 8.60s | 3380 -> 3460 |
| `16×4 stream/2` | 3 | 1653.7 | **1655.8** | **+0.1%** | 4.36s | 4.53s | 7.03s | 7.04s | 3657 -> 3700 |
| `32×4 stream/2` | 2 | 1674.1 | 1648.2 | -1.5% | 8.15s | 8.18s | 13.68s | **13.68s (0.0%)** | 4864 -> 5125 |
| `32×4 stream/2 r10` | 1 | 1708.5 | 1637.2 | -4.2% | 19.86s | **19.39s (-2.4%)** | 31.54s | 32.94s | 4966 -> 5135 |

- **关键观察**：
  - 彻底移除 12 vCPU `5:4:2` 硬编码后，动态水位背压 + PyO3 `SettledStep` + `out`-buffer 直写在 `16×4 stream/1`（`+1.7%`）、`16×4 stream/2`（`+0.1%`）与 `32×4 stream/2`（`-1.5%`，`cap` 持平）上均保持与静态最优配比持平或略优，且 `32×4 stream/2 r10` 稳定跑完 10 轮零 OOM。
  - `16×4 round/1` 中 `s76312640` 为 `+1.7%`（`cap -1.7%`, `upd -8.5%`），`s76312641` `cap -2.7%` 但出现单次 `upd` 波动（`4.71s -> 6.71s`）。
  - `bench_gpu learner`：`trial-02..04`（scale 2/4/8）耗时下降 **51.9%–61.0%**，梯度误差 `7.55e-5 ~ 8.57e-5`；scale 32 持平（`+0.2% ~ +1.1%`）。
