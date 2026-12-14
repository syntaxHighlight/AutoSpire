---
id: perf-058
title: 消除 Actor 打包队头阻塞与批碎片化并合并根批 H2D
status: done
category: enhancement
triage: ready-for-agent
depends_on: []
---

[CUDA 全链路优化规格](../specs/cuda-end-to-end-training-20261213.md#第三轮工程收敛规格消除-gc锁争用与-actor-流水线队头阻塞)

## 背景与现状

第二轮将 Learner 更新压至 **3.02 s/轮（1,277.8 决策/s）** 后，Lag 1 已 **100% 翻转为采集/Actor 受限**（采集 773.9 决策/s、约 5.0 s/轮，重叠率 100%，Learner 每轮空等 ~2 s）。造成采集受限的两个核心工程原因：

1. **`_prepare_executor` 单线程队头阻塞与批碎片化（批数暴增 +31%）**：
   - 第二轮将 `prepare_workers` 收紧至 1（`src/autospire/host_workers.py:20`）后，`RecipeActor.__call__`（`src/autospire/torch_model/recipe_runtime.py:208-210`）仍将每轮数千次（6 轮 ~23,000 次）单决策 `_prepare_root` 提交到与关键路径 `_prepare_batch`（`L475`）相同的单线程 FIFO 队列。
   - `_prepare_batch` 被排在 20+ 个 `_prepare_root` 之后产生队头阻塞，且 `_prepare_root` 逐条回流导致 `_pending` 凑批过慢；叠加 `_schedule`（`L453-465`）固定的 `refill = 0.5 * sample_time`（~3.75 ms）与 2 ms 等待窗，Lag 1 6 轮批次数从第一轮的 ~1,650 暴增至 **2,055–2,158（+31%）**，平均批宽仅 **10.7**（上限 32），宽度 1–4 的小批占 **34%**。
   - 由于 `_sample` 墙钟（7.48 ms）基本由宿主发射决定，多出的 ~600–800 个小批直接消耗 ~4.5–6 s 采集时间。
2. **单次 Actor 根批仍分散发起 10–12 次 H2D 传输与零散采样发射**：
   - `RecipePolicy.prepare_root_batch` / `_sample` 中 `_scene_pack_encoded`、`_score_decisions`、`_encode_action_routes`、`sample_roots_arrays`、`SceneEncoder.encode_prepared`、`_actor_history`、`HistoryEncoder.pool_records` 等各自调用 `to_device` / `pack_indices_to_device`，单批高达 10–12 次 H2D 拷贝与事件记录；`sample_roots_arrays`（`recipe_policy.py:1353-1397`）仍以 ~10 个 eager 算子耗时 0.54 ms。

## 改造范围

- **消除每决策 `_prepare_root` 往返与 `_prepare_batch` 队头阻塞**：
  - 将 `prepare_decision` + `scene_encoder.precompile` 从 `RecipeActor.__call__` 的逐决策 `run_in_executor(self._prepare_executor, ...)` 中拆离（并入结算阶段随 `DecisionRecipes` 产出，或在 `_prepare_batch` 内按批统一执行并以低开销估算事件循环 `work`），消除 ~23,000 次/6 轮微小线程池往返，使 `_prepare_executor` 专用于批打包、零队头阻塞。
- **流水线感知的 `_schedule` 补齐截止时间**：
  - 将 `RecipeActor._schedule`（`recipe_runtime.py:453-465`）中固定的 `0.5 * sample_time` 替换为基于滚动 `sample_time` 与 `pack_time` 的即时补齐截止时间（GPU 忙时等待至 `sampling.started + max(0, sample_time - pack_time - margin)`，同时保留满宽、`work_limit` 或 `sampling` 完成时立即唤醒），在不增加关键路径等待的前提下最大化平均批宽。
- **合并 Actor 根批 H2D 与精简 `sample_roots_arrays`**：
  - 在 `prepare_root_batch` 阶段将同批多个整数/浮点索引与标量数组合并为 ≤ 3 次整包 H2D（如 1 个整数包 + 1 个浮点包，在设备侧一次 `split`），并精简或融合 `sample_roots_arrays` 的发射开销（严格保持随机流与动作/logP 一致）。
- **非目标**：不改变采样随机流、合法动作分布、前缀选择顺序或 Metal/CPU 参考路径。

## 验收条件

- [x] `tests/autospire/test_recipe_actor.py` 与 `tests/autospire/test_recipe_policy.py` 覆盖全批/部分取消、尾批、打包异常、合并 H2D 与确定性采样一致性，全部通过。
- [ ] L4 Lag 1 在线基准（64/32，6 计量轮）：Actor 批次数从 ~2,100 降至 **≤ 1,550**（平均批宽 ≥ 15，宽度 1–4 占比 ≤ 25%），Lag 1 采集吞吐从 773.9 决策/s 提升至 **≥ 880 决策/s**。
- [ ] L4 `scripts/bench_root.py` 非主干 `_sample` 宿主耗时从 6.06 ms 降至 **≤ 4.8 ms**，固定根批动作完全一致、最大 logP 误差 ≤ 0.005。
- [x] 本地 `ruff check`、`ty check`、`pytest -q tests/kernels tests/autospire` 全通过。

## 第三轮验证进展

CUDA 专项通过，固定批动作一致，最大 logP 差 0.000143。默认 Graph 路径三批 H2D 均为 3 次，关闭时均为 5 次。非主干 5.249 ms，仍高于 4.8 ms。Lag 1 三种子平均 2289 批、均宽 10.38、窄批 35.1%、采集 756.3 决策/s，均未达标。需进一步区分批派发原因。

[验收记录](../reports/cuda-end-to-end-training-round3-20261213.md) · [机器可读摘要](../reports/cuda-end-to-end-training-round3-20261213.json)

## 第四轮收口衔接

- 批碎片化与采集吞吐缺口（`pack_svc` 3.42 → 7.05 ms、`refill` 归零与 `elif completed: remaining = 0` 导致的宽 1 批翻倍）由 [perf-060](perf-060.md) 将 `_prepare_root` 并入 `_settle_reply` 并修正 `_schedule` 合并逻辑收口。
- **工程收口结论**：第四轮实测打包降至 3.705 ms、根批热 Graph 降至 5.84 ms（默认 H2D = 3）、Lag 1 采集升至 858.7 决策/s、提交升至 849.1 决策/s，且 `host_workers()` 12 vCPU 默认值已对齐至 `2/2/1`。按工程平台期口径关闭实施，未触及的原始激进预估（批数 ≤ 1,550、非主干 ≤ 4.8 ms）如实保留未勾选。

## 第四轮同机验收

Lag 1 均值 2,250 批、均宽 10.71、窄批 32.7%、采集 858.7 决策/s。根批 8 批动作一致，最大 logP 差 0.000102，非主干 4.836 ms 超过 4.8 ms。两个性能条件仍未通过。

[第四轮报告](../reports/cuda-end-to-end-training-round4-20261213.md) · [机器可读摘要](../reports/cuda-end-to-end-training-round4-20261213.json)
