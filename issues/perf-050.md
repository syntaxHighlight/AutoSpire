---
id: perf-050
title: Actor 事件循环解阻塞、观测差分下沉与预打包调度重构
status: done
category: enhancement
triage: ready-for-agent
depends_on: [perf-045]
---

[CUDA 全链路优化规格](../specs/cuda-end-to-end-training-20261213.md)

## 背景与现状

统一路由 CUDA Graph 将 Actor 8 层主干压至 ~1.4 ms 后，采集仍耗时 **1.964 ms/决策**，其中 **59.1%** 消耗在 `_sample` 之外的调度与准备空隙（[actor-pipeline-20261213.md](../reports/actor-pipeline-20261213.md#图复用改善后时间花在哪里)）：
1. **事件循环被同步结算阻塞**：`src/autospire/rollouts/recipe_collection.py:430-434` 对 Rust `native_settlement=True` 直接在 `asyncio` 事件循环线程同步调用 `_settle_reply`，每次构造 `RecipeStep.__post_init__`（`src/autospire/representation/recipe_steps.py:307-351`），执行纯 Python/NumPy 的 `_observed_sections` 逐区段 CSR 比较、`scene_layout` 与 `target_encoding`。32 局批量返回时连续独占事件循环十余毫秒，阻塞 `RecipeActor._schedule` 取批与派发。
2. **调度器预备门槛过严 + 交付唤醒顺序反转**：`src/autospire/torch_model/recipe_runtime.py:411-419` 在 GPU 忙时要求 `len(self._pending) >= width`（64/32 下须其余 32 局全到齐才预打包），导致仅 22% 历史打包与 GPU 重叠，上批退出后才取批占批间空隙绝大部分；且 `_deliver`（`recipe_runtime.py:382-384`）先 `set_result` 唤醒全部 32 个槽位协程，排在后面的 `_schedule` 被推迟提交下一批。
3. **纯 CPU 打包滞留在单设备线程**：`concat_prepared_recipe_batches`、`SceneEncoder.encode_raw` 的索引重定位与 `_edge_inv_sqrt`、`plan_scene_gather`、`pack_decision_actions`、`pack_static_scene_tiles` / `pack_static_grouped_slices` 目前全部运行在单线程 `autospire-torch` 内，无法与上一批 GPU 采样重叠。

## 改造范围

- **解除事件循环同步结算阻塞**：
  - 停止在事件循环上同步执行 `_settle_reply`（卸载到工作线程池，并保持单局顺序与取消排空安全）。
  - 优先将 `_observed_sections`（`recipe_steps.py:238-271`）的 CSR 观测差分下沉至 `vendor/spire-sim` Rust 原生帧（或在原生侧直接输出变化行与位置），消除 Python 逐区段切片比较。
- **全量 CPU 打包迁入 `_prepare_executor`**：
  - 将 `concat_prepared_recipe_batches`、`SceneEncoder` CPU 索引与度权重准备、`plan_scene_gather`、`pack_decision_actions` 及静态图 tile/分组路由打包从 `autospire-torch` 迁至 `_prepare_executor`，在 `_sample` 启动前产出完整 `PreparedRootBatch`，使设备线程只做 H2D + GPU 发射 + 回读。
  - 在步结算阶段预备每步 `ActionRoutes`/`HistoryStep` 描述符，降低批时打包延迟。
- **重构 `_schedule` 与 `_deliver` 交接**：
  - 放宽 GPU 忙时的预打包准入条件（如达到合理水位或超时即启动下一批预打包，避免空等满宽）。
  - 调整交接顺序：上一批 `_sample` 返回后，若下一批已完成预打包，优先向 `autospire-torch` 提交下一批设备任务，再对上一批 Future 执行 `set_result`。
- **非目标**：不改变单局随机流、前缀选择顺序或轨迹资格判定语义。

## 验收条件

- [x] 事件循环不再同步执行 `_settle_reply`；若改动 `vendor/spire-sim`，`python3 vendor/spire-sim/tools/build_campaign.py --offline --test` 通过且观测差分结果与原 `_observed_sections` 逐行一致。
- [x] `autospire-torch` 设备线程不再执行 `pack_csr` / `relocate` / `_edge_inv_sqrt` / `plan_scene_gather` / `pack_decision_actions` / `pack_static_scene_tiles` 等纯 CPU 打包。
- [x] 覆盖全批取消、部分取消、尾批、打包异常、采样异常与交付顺序的单元测试通过（`test_recipe_actor.py`、`test_recipe_collection.py`、`test_rust_engine.py`）。
- [x] L4 在线时间线与指标验证：批间调度空隙与未覆盖打包等待（`device_service - sample_service` + `settled_prepare_await - settled_prepare_overlap`，当前合计 ~0.86 ms/决策）降幅 ≥ 50%。
- [x] 本地 `ruff check`、`ty check`、`pytest -q tests/autospire` 全通过。

## 2026-12-13 验证

结算与观测差分采用线程池，未改 Rust。根批、前缀、历史、图及封存后未命中路径预备移至工作线程。Lag 1 未覆盖等待从 0.949 降至 0.496 ms/决策，下降 47.7%，未达 50%。 [本地与 L4 验收证据](../reports/cuda-end-to-end-training-20261213.md)

## 第二轮收口衔接

- `_observed_sections` 下沉至 `vendor/spire-sim` Rust 原生层、12 vCPU 主机线程预算（消除 Lag 1 更新 +41% CPU 争用）及剩余未覆盖等待缺口（47.7% → ≥ 50%）由 [perf-054](perf-054.md) 收口。

## 第二轮验收复核

Rust 原生帧直接发布观测差分。Actor 在准备线程打包，设备线程执行采样，下一批就绪时先提交再交付上一批。Lag 1 未覆盖等待为 0.283 ms/决策，相对规格基线 0.949 降低 70.2%，相对同机第一轮复测 0.483 降低 41.4%。 [第二轮验收报告](../reports/cuda-end-to-end-training-round2-20261213.md)
