---
id: perf-061
title: 将场景布局、动作路由与紧凑历史 CSR 下沉至 Rust 并消除事件循环解码阻塞与 Actor 流争用
status: done
category: enhancement
triage: ready-for-agent
depends_on: []
---

[原生 Rollout 与全链路融合训练规格](../specs/native-rollout-and-fused-training-20261214.md#第-1-轮phase-1perf-061perf-062-rust-原生场景表示rollout-engineroundarena-与-direct-to-pinned-slab)

## 背景与现状

第四轮 L4 实测（Lag 1 849.1 决策/s，采集 4.51 s/轮）与本机 M4 Pro `cProfile` 显示采集端存在三处高杠杆瓶颈：
1. `src/autospire/engine/rust_session.py:457-466` 在单线程 asyncio 事件循环上同步执行 `frame.decision()`、`frame.continuity()`、`frame.critic()`（`native_frame.py:88-147`），每步拆出 ~150 个 Python 对象，推断在 L4 Xeon 上占用 ~1.2–1.8 s/轮事件循环时间，直接造成 `dev - smp`（464–589 ms/轮）与 `pack_await` 尖峰。
2. `scene_layout.py`、`recipe_steps.py`、`packing.py` 与 `scene_encoder.py:precompile` 在纯 Python 中重复执行可见域裁剪、`_leaf_folds`、`_owner_tags`、边重映射与 `build_action_routes`（414 步达 106.7 万次 Python 调用），最后又转回 NumPy 数组。
3. `src/kernels/torch_device.py:49-51` 中 Actor 与 Learner 的 CUDA Stream 均为默认 `priority=0`，导致 Lag 1 下 Actor `_sample` 从 5.9 ms 涨至 8.7 ms（+47%）；`recipe_runtime.py:494-505` 中 `first.queued < deadline` 触发窄批正反馈（均宽 10.71，宽 1 批占 14.8%）；`ColumnTransfer.bind()` 在 Actor GPU 线程上执行多数组 `np.concatenate` 与 dtype 转换。

## 改造范围

1. **Rust 场景表示下沉（`vendor/spire-sim/spire_native/src/training/`）**：
   - 将 `scene_layout`（战斗/非战斗可见域过滤、`_leaf_folds`、`_owner_tags`、地图传播）、`actor_encoding`/`target_encoding` 边重映射与边编译数组、`build_action_routes`、以及每步紧凑历史 CSR（合并 `history_before` + `history_after` 零碎切片）下沉到 Rust 原生帧产物。
   - 补齐 Rust 原生测试与 Python 逐字段零误差对拍测试，覆盖 6 角色、战斗/非战斗/地图/多选前缀/强制步。
2. **事件循环解阻塞与调度/传输修复**：
   - 将 `NativeFrame` 解包/结算全部移出 asyncio 事件循环。
   - `DeviceExecutor`（`src/kernels/torch_device.py`）支持为 Actor 分配高优先级 CUDA Stream（`priority=-1`），Learner 保持 `priority=0`。
   - 修正 `RecipeActor._schedule`（`src/autospire/torch_model/recipe_runtime.py`）的窄批正反馈，消除 `first.queued < deadline` 瞬发宽 1 批并在设备忙且可用生产者充足时保留合理凑批窗口。
   - 将 `ColumnTransfer` 的多数组拼接与 dtype 转换前移到后台准备线程，使 GPU 线程 `bind()` 仅做单次连续拷贝 + 异步 H2D。
- **非目标**：本工单不要求一次性移除全部 `asyncio` 采集循环（由 `perf-062` 接续落地原生 Rollout Engine 与 `RoundArena`），不改变模型结构或 RL 算法语义。

## 验收条件

- [x] Rust 场景布局、边编译、动作路由与紧凑历史 CSR 与 Python 参考实现逐字段零误差对拍通过（覆盖 6 角色与多选/地图/强制步）。
- [x] `python3 vendor/spire-sim/tools/build_campaign.py --offline --test` 通过并完成 release 重建。
- [x] 事件循环不再同步执行 `frame.decision`/`continuity`/`critic`；Actor CUDA Stream 启用 `priority=-1`；`ColumnTransfer` 拼接移出 GPU 线程；`_schedule` 窄批与取消单测通过。
- [x] 本地 `uv run --project . --locked` 下的 `ruff check`、`ty check`、`python -m pytest -q tests/kernels tests/autospire` 全通过。

## 2026-12-14 验收

- [六角色对拍](../tests/autospire/test_native_routes.py)覆盖 Ironclad、Silent、Defect、Regent、Necrobinder 和 Fool，比较可见域、各层边列、Actor 和目标编码、动作路由、历史行及系数。逆序双选用真实帧构造，真实前缀、强制步骤和终局另由[原生调度测试](../tests/autospire/test_native_rollout.py)覆盖。
- 独立会话在工作线程解码，在线采集按批交接。Actor 流优先级、设备忙时凑批、取消和列准备见 [Actor 测试](../tests/autospire/test_recipe_actor.py)与[设备测试](../tests/kernels/test_device_streams.py)。
- 离线 Rust 测试 5 + 32 通过并重建 release。锁定环境 ruff、ty 通过，pytest 902 通过、65 跳过。端到端门禁由 perf-062 单独判定。[第 1 轮报告](../reports/native-rollout-round1-20261214.md)
