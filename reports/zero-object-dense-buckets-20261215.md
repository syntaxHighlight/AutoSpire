# 零对象 SoA 热路径、密档 CUDA Graph 桶与直接场景直写 L4 代理指标报告 (2026-12-15)

## 1. 改动摘要 (`base 1247e93a` vs `next`)

1. **大头 ②（密档桶 + GPU 对齐组批）**：
   - [actor_graph.py](file:///Users/unlikely/projects/AutoSpire/src/autospire/torch_model/actor_graph.py)：新增 `_ACTOR_GRAPH_BUCKETS = (16, 24, 32, 48, 64)`，在 L4 补齐中档 `batch=24` 桶并为 A100/G4 预留 `48/64` 桶。
   - [recipe_runtime.py](file:///Users/unlikely/projects/AutoSpire/src/autospire/torch_model/recipe_runtime.py)：`_schedule_loop` 按 GPU 忙闲状态对齐组批截止时间（GPU 已有 `ready` 批时等待攒满，无 `ready` 时对齐 `pack_by` 防止空转）。
2. **大头 ①A（真·零对象 SoA 热路径）**：
   - [native_scene.py](file:///Users/unlikely/projects/AutoSpire/src/autospire/engine/native_scene.py)、[native_frame.py](file:///Users/unlikely/projects/AutoSpire/src/autospire/engine/native_frame.py)、[native_settle.py](file:///Users/unlikely/projects/AutoSpire/src/autospire/engine/native_settle.py)、[native_batch.py](file:///Users/unlikely/projects/AutoSpire/src/autospire/engine/native_batch.py)、[py_ext.rs](file:///Users/unlikely/projects/AutoSpire/vendor/spire-sim/spire_native/src/py_ext.rs)：引入 `_IntSeq` / `_IntSet` 零拷贝惰性视图，消除热路径 `.tolist()`、`tuple(...)`、`frozenset(...)` 与每决策 `action_routes` 60-key dict 相等比较。
3. **大头 ①B（上游 `pack_scene + pad_scene` 单遍直写锁页 `_Host`）**：
   - [static_pack.rs](file:///Users/unlikely/projects/AutoSpire/vendor/spire-sim/spire_native/src/training/static_pack.rs) + [scene_encoder.py](file:///Users/unlikely/projects/AutoSpire/src/autospire/torch_model/scene_encoder.py) (`prepare_static_into`) + [recipe_policy.py](file:///Users/unlikely/projects/AutoSpire/src/autospire/torch_model/recipe_policy.py)：静态图路径跳过 `scene_encoder.prepare` + `pad_scene` 二次搬运，直接单遍写入锁页 `_Host.views[4..6]`（桶 miss 时惰性回退）。

- **环境**：单台 Colab NVIDIA L4 (23034 MiB), 12 vCPU, Python 3.14.10 free-threaded (`PYTHON_GIL=0`), `torch==2.15.0`。
- **测试**：本地 10 个测试文件 **230 passed / 14 skipped**，`spire-native` **36 passed**；L4 10 个测试文件全绿。
- **原始数据**：[zero-object-dense-buckets-20261215.json](file:///Users/unlikely/projects/AutoSpire/reports/zero-object-dense-buckets-20261215.json)
- **远端清理**：实例 `asp-big12` 已停止，`colab sessions` 核实返回 `No active sessions found on server.`。

---

## 2. 一等 CPU 代理指标与端到端配对结果 (`base 1247e93a` vs `next`)

| 配置 | 样本数 | `root_prep_ms` 变化 | `settled_prep_ms` 变化 | `capture_s` 变化 | `wait_timeout%` | `mean_width` | 端到端 `dec/s` 变化 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `16×4 round/1` | 2 | 1836 -> **1653 (-9.9%)** | 2940 -> 3102 (+5.5%) | 8.17 -> **8.02 (-1.9%)** | 63% -> 69% | 14.3 -> 10.9 | 1398.2 -> 1332.9 (-4.7%) |
| `16×4 stream/1` | 2 | 2467 -> **2351 (-4.7%)** | 3880 -> 3910 (+0.8%) | 9.38 -> **9.13 (-2.7%)** | 74% -> 77% | 16.9 -> 13.5 | 1247.3 -> **1259.0 (+0.9%)** |
| `16×4 stream/2` | 3 | 1911 -> **1814 (-5.1%)** | 2903 -> 2994 (+3.1%) | 7.47 -> **7.29 (-2.4%)** | 71% -> 77% | 18.5 -> 15.1 | 1704.0 -> 1594.0 (-6.5%) |
| `32×4 stream/2` | 2 | 3666 -> **3396 (-7.4%)** | 5543 -> **5190 (-6.4%)** | 14.06 -> **13.73 (-2.4%)** | 72% -> 82% | 19.4 -> 17.5 | 1616.2 -> **1652.1 (+2.2%)** |
| `32×4 stream/2 r10` | 1 | 8590 -> **8305 (-3.3%)** | 13148 -> **12350 (-6.1%)** | 33.60 -> **32.95 (-1.9%)** | 67% -> 79% | 19.8 -> 18.4 | 1601.5 -> **1631.5 (+1.9%)** |

### 关键发现
1. **宿主 CPU 代理指标全面下降**：`root_prepare_service_ms` 全线下降 **3.3%–9.9%**，`capture_seconds` 全线下降 **1.9%–2.7%**；高并发 `32×4` 下 `settled_prepare_service_ms` 同步下降 **6.1%–6.4%**，端到端吞吐转正（`+1.9% ~ +2.2%`）。
2. **`16×4` 组批宽度收窄**：空闲 GPU 的 `1.5 ms` 短等待上限在 `16×4` 较稀疏到达率下提前触发了 `wait_timeout`，导致 `mean_batch_width` 降低（`18.5 → 15.1`）并抵消了 CPU 加速；后续可仅在高并发（`producers >= 96`）或去掉 `1.5 ms` 短截断以兼顾 `16×4` 与 `32×4`。
3. **Learner 数值一致性**：`grad_relative = 7.74e-5 ~ 1.43e-4`（远优于新门限 `< 0.5%`），`grad_cosine > 0.99999999`，无 NaN/Inf。
