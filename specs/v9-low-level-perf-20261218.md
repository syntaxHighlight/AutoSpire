# Route B v9 底层性能优化规格（第 1 轮）

状态为第 2 轮补验通过 · 2026-12-18

[第 2 轮验收报告](../reports/v9-perf-round2-20261218.md)及[逐轮数据](../reports/v9-perf-round2-20261218.json)补齐 P1 与 P4。采集从 A 组 328.58 降到 223.43 ms/千决策，平均批宽从 21.57 变为 23.11。第 74–128 轮共 1,009,768 个决策，1,846.60 dec/s、GPU 65.07%，相对第 1 轮分别变化 +30.30% 和 +4.40 个百分点。相对 A 组，吞吐变化 +43.80%，GPU 利用率变化 +10.18 个百分点。通过的是相对提升与回归条件，仍低于 2,000 dec/s 与 68% 的预期。第 2 轮的 2,100 dec/s 和 72% 硬指标仍由 [perf-093](../issues/perf-093.md) 跟踪。

### 第 1 轮历史结果

[第 1 轮报告](../reports/v9-perf-round1-20261218.md)和[逐轮 JSON](../reports/v9-perf-round1-20261218.json)收录历史 A 组、同一 L4 的短窗对照与新版验收。在现有 `autospire-test` 隔离构建并确认源码及配置身份。最终版本使用 8 / 4 / 3、汇聚阈值 48、14,336 行 tile 和密集批按需升档。未改变实际请求上限 64。

第 74–128 轮吞吐 1,417.20 dec/s（+10.36%），按样本加权的 GPU 利用率 60.67%（+5.78 个百分点）。新版为本地存储，剔除历史远端同步后吞吐仍高 8.93%。调试最大 logP 误差 0.00016701，最终版本调试和续训共 53,376 批全部重放，回退、直接执行、OOM 和分配重试均为 0。平均批宽降到 20.11，每千决策采集耗时增加 0.84%，P1 未通过，P4 仍受前置项阻塞。

## 问题与实测基线

基于 [Route B v9 后继监督对照与 L4 性能基线](../reports/unified-route-b-ab-20261218.md)（A 组 `differenceWeight=1.0`，默认 `32×4`、`rolloutConcurrency=128`、`rolloutBatchSize=64`、种子 `20261205`，第 74–128 轮稳定窗口 55 轮实测）：

| 指标 / 阶段 | 基线实测（A 组第 74–128 轮） | 占比 / 诊断 |
| --- | ---: | --- |
| 端到端吞吐（含轮间与同步） | **1,284.1 dec/s**（`14,050.8 ms/轮`） | 纯采集+更新 `1,397.9 dec/s` |
| 综合 GPU 利用率 / 峰值显存 | **54.9%** / **14.957 GiB** | 预算 `19.18 GiB`，闲置 **4.2 GiB**，0 alloc retries |
| **采集与资格核验** | **5,928.5 ms/轮** | 42.2%，GPU 仅 **23.7%**；平均批宽仅 **21.57**（上限 64） |
| ↳ `prepare_root` + `_prepare_batch`（CPU） | `2,168.0 + 1,841.4 = 4,009.4 ms/轮` | 12 vCPU 下 `prepare=2` 过低，大量窄批 |
| ↳ Actor Graph 重放（流） | `1,373.0 ms/轮`（45,711 次 / 55 轮） | 未融合 12 层跨层 `_residual_norm` 与 `final_norm` |
| **Learner 更新** | **6,978.4 ms/轮** | 49.7% |
| ↳ 冻结 Critic 与信用分配 | `880.4 ms/轮` | GPU 仅 **45.6%**，一半以上时间等 CPU 打包与同步 |
| ↳ 联合前反向与统计 | `5,928.5 ms/轮`（13.9 微批/轮） | GPU `95.6%`，`_ProjectionCopy.bind()` 仍在 tile 内重复 |
| ↳ 裁剪、优化器与 EMA | `62.8 ms/轮`（`publish` `49.9 ms`） | 非 debug 仍全量克隆 220 MiB 回滚快照 |
| **采集与更新之外** | **1,143.9 ms/轮** | **8.1%**（扣除周期同步平摊 ~180 ms 仍有 ~960 ms/轮） |

## 优化范围与工单拆解

### P1. 采集端 CPU 打包下沉、批汇聚与 Actor 静态图融合（[perf-085](../issues/perf-085.md)）
1. **Rust 侧下沉热点打包**：将 `scene_encoder._compile_scene_edges` 与 `static_actions.py`（`prepare_actions_direct` 的 16 元组 Python 构造）下沉为 Rust 直出 `int32` / 紧凑原生视图；非 `debug_validation` 跳过每步 `_validate_sample`。
2. **并发配比与批汇聚**：调优 12-vCPU 下 `host_workers()`（提升 `prepare` 线程数，实测收敛 `rust/settle/prepare` 默认配比）及 `RecipeActor` / `native_round.py` 的批汇聚与双缓冲流水，减少宽 `< 24` 的碎片批，将平均批宽从 `21.57` 显著拉升（目标 `40+`）。
3. **Actor 静态图跨层融合**：在 `TransformerStack.packed_static`（[layers.py](../src/autospire/torch_model/layers.py)）补齐 12 层跨层 `_residual_norm` 与末层 `final_norm` 融合，纳入 CUDA Graph。

### P2. Learner 联合前反向、冻结 Critic 流水化与底层算子优化（[perf-086](../issues/perf-086.md)）
1. **`_ProjectionCopy.bind()` 提升与 tile/微批重标**：将 `_ProjectionCopy.bind()` 提到 microbatch 外层，消除按 tile 重复的 6× BF16→FP32 梯度归约；利用 4.2 GiB 闲置显存，在 L4 实测重标 `training_scene_spans` 行数阈值（`28k / 48k / 不切块`）、`MemoryCalibrator` 与历史图保留 `headroom`，减少每轮联合微批数与历史重算。
2. **冻结 Critic CPU 打包流水化**：把 `_frozen_credit` 内的 `pack_critic_batch` / `PreparedCriticBatch` 彻底并入后台预取流水，避免 GPU 空等与多余同步（目标将冻结 Critic GPU 利用率从 `45.6%` 提至 `75%+`）。
3. **算子级调优（以 L4 实测净收益为准）**：`MoonlightMuon` Newton-Schulz 5 步正交化在 CUDA 上使用 BF16 Tensor Core；压测 `triton_grouped_linear`（`num_warps`/`num_stages`/SwiGLU epilogue）与 `head_dim=32` 注意力反向，仅合入有清晰端到端净收益的改动。

### P3. 压缩轮间 `1,143.9 ms` 非采集/更新开销与非 debug 防御性拷贝（[perf-087](../issues/perf-087.md)）
1. 在 `autospire-test` 上拆解 `采集与更新之外` `1,143.9 ms/轮` 的真实大头（`install()` 权重同步、轨迹/Rust arena 释放、evidence JSON 写盘、`rloo_group` 事件序列化、GC 等），消除主要阻塞点。
2. 将 `_publish_update`（[rloo.py](../src/autospire/training/rloo.py)）的 220 MiB 全量参数+优化器克隆回滚快照门控至 `debug_validation=True`（非 debug 保留低成本有限性守卫）。
3. 将 Learner 已打包的 BF16 `_TrainingWeights`（QKV/FFN 融合权重）直接拷入 Actor 静态图缓冲，跳过冗余 FP32 拷贝与 6 角色 FFN 重新拼接。

### P4. L4 端到端验收与默认值收敛（[perf-088](../issues/perf-088.md)）
- 在已持有的 `autospire-test` L4 上，以与基线同口径（`32×4`、`differenceWeight=1.0`、`seed=20261205`）完成 `--debug-validation` 数值守卫与端到端实测对比，落盘 `reports/v9-perf-round1-20261218.md` 与 `reports/v9-perf-round1-20261218.json`。
- 经实测验证有效的全部参数/线程配比/阈值收敛为代码默认值并补回归测试，不依赖临时环境变量。
- **保留 `autospire-test` 运行不释放**（结束时确保 GPU 显存归零）。

## 验收清单

- [x] **P1（`perf-085`）**：采集端 CPU 打包下沉、批汇聚与 Actor 静态图跨层融合完成，平均批宽与采集吞吐显著提升。
- [x] **P2（`perf-086`）**：`_ProjectionCopy` 提升、tile/微批重标、冻结 Critic 流水化与实测有效的算子优化完成，Learner 耗时显著下降。按每千决策计，五个连续分段的更新耗时均降低，合计下降 4.82%。冻结段耗时下降 26.15%，GPU 利用率 67.26%，未达到 75% 的预期。
- [x] **P3（`perf-087`）**：轮间 `1,143.9 ms` 拆解与压缩、非 debug 回滚克隆门控及直接 BF16 权重同步完成。
- [x] **P4（`perf-088`）**：L4 `--debug-validation`、`cargo test`、`ruff`、`ty`、`pytest` 全绿；端到端 L4 吞吐与 GPU 利用率较 `1,284.1 dec/s` / `54.9%` 取得大幅净提升（预期冲击 `2,000–2,500+ dec/s` / `68%+`），报告与 JSON 落盘且 `autospire-test` 保持在线空闲。
