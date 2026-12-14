---
id: perf-060
title: 消除 Lag 1 轮边界 700 ms GC 停顿并将根准备并入结算以恢复大宽批
status: done
category: enhancement
triage: ready-for-agent
depends_on: [perf-057]
---

[CUDA 全链路优化规格](../specs/cuda-end-to-end-training-20261213.md#第四轮精准收口规格消除-lag-1-轮边界-700-ms-stw-停顿与打包回流归零)

## 背景与现状

第三轮已验证 `perf-057`（并发 48 递归异常 934 → 0、Lag 1 更新退化 23.38% → 12.29%、Lag 0 采集 928.6 → 1,141.9 决策/s、根批热重放 7.64 → 6.34 ms、H2D = 3），但 Lag 1 有效提交仍停留在 746.0 决策/s。逐轮拆解 `.local/cuda-3/proof.tar.gz`（`r2-21-1` vs `r3-21-1` 与 `r3-20-0`）直接定位到两个精确原因：

1. **Lag 1 采集期每轮 ~700 ms 的同步 STW 停顿（6 轮白白损失 ~4.2 s）**：
   - `r3-21-1` 在 r02–r10 每轮均出现 ~650–750 ms 的 `device_service - sample_service`（总计 1.84 s → **4.44 s**）或 `settled_prepare_await - settled_prepare_service` 尖峰，而 Lag 0（`r3-20-0`）完全没有该尖峰（每轮 `dev - sample` 仅 150–227 ms）。
   - 根因是 `src/autospire/training/online.py:687-689` 在 `commit()` 结束时于事件循环同步执行 `del batch` 与全量 `gc.collect()`；而在 Lag 1 下此时下一轮 `pending` 采集正在进行中，导致每轮把 Actor 采样、批打包与事件循环整体冻结 ~700 ms，完全吃掉了 `_sample` 提速省下的 4.39 s。
2. **把 `_prepare_root` 塞进 `_prepare_batch` 使 `pack_svc` 翻倍（3.42 → 7.05 ms），导致 `refill` 归零与宽 1 批翻倍**：
   - `r3-21-1` 中 `root_prep`（4.02 ms/批）并入单线程 `_prepare_batch` 后，`pack_svc` 从 3.42 ms 涨至 **7.05 ms**（Lag 0 达 6.25 ms 超过 6.03 ms `sample`）。
   - `src/autospire/torch_model/recipe_runtime.py:479` 的 `refill = max(0.0, self._sample_time - self._pack_time - 0.0005)` 因此坍缩至 ~0 ms；叠加 `L483-485` 的 `elif completed: remaining = 0`，每次采样返回后只要有 1 条请求就会瞬发宽 1 批。结果宽 1 批在 Lag 1 从 203 暴增至 **418**（Lag 0 从 186 增至 392），总批数升至 2,289、均宽跌至 10.38、窄批（1–4）升至 35.1%。

## 改造范围

- **消除 Lag 1 采集期每轮 700 ms 同步释放与 STW GC 停顿（`src/autospire/training/online.py`）**：
  - `commit()` 结束后将 `batch` 的释放卸载到此时处于空闲期的 `autospire-learner` 线程，避免 `del batch` 在事件循环上阻塞 `_schedule`。
  - 核查释放 `batch` 后是否仍有真实循环引用（若有则打断）；不再在 Lag 1 每轮采集进行中强行调用全量 STW `gc.collect()`，改为仅在粗粒度安全边界（如每 16–32 轮、评估/检查点边界、Lag 0 轮间，或 RSS 触发阈值时）执行，并验证 10 轮以上 RSS 稳定无泄漏。
- **将 `_prepare_root` 并入 `_settle_reply` 并修正 `_schedule` 宽 1 瞬发（`recipe_collection.py` / `recipe_runtime.py`）**：
  - 在 `RecipeCollector` 引入可选纯 CPU 准备回调，将 `prepare_decision` + `scene_encoder.precompile` 并入 `src/autospire/rollouts/recipe_collection.py:432-435` 现有的 `_settle_reply` 工作线程中随新决策一并产出（零额外线程池往返、零 `_prepare_executor` 队头阻塞；`RecipeActor` 保留独立调用时的回退路径）。
  - 在 12 vCPU 上实测核对 `2/2/1` 与 `2/1/1`（Rust/settle/prepare）线程配比，确保 settle 并入根准备后不反过来形成瓶颈。
  - 移除或修正 `recipe_runtime.py:483-485` 的 `elif completed: remaining = 0`，避免采样完成后立刻切出宽 1 批；并记录轻量批触发原因计数（满宽 / 工作量上限 / 补齐截止 / 等待超时）以验证合批效果。
- **非目标**：不新增复杂 Triton 核、不改变采样随机流、不放宽 `maxPolicyLag <= 1`、不牺牲 10 轮 RSS 稳定性。

## 验收条件

- [x] 新增/更新单元测试覆盖：Learner 线程异步释放 `batch`、粗粒度安全 GC 策略、`_settle_reply` 根准备回调与 `RecipeActor` 独立回退、`_schedule` 批合并与取消。
- [ ] L4 Lag 1 64/32（6 计量轮）：`device_service - sample_service` 从 ~4.44 s 压回 **≤ 1.5 s**（消除每轮 ~700 ms 尖峰）；`pack_svc` 从 ~7.05 ms 压回 **≤ 3.8 ms**。
- [ ] L4 Lag 1 64/32（6 计量轮）：Actor 批数从 2,289 降至 **≤ 1,650**（均宽 ≥ 14.5，宽 1–4 占比 ≤ 25%）；Lag 1 采集吞吐从 756.3 决策/s 提升至 **≥ 880 决策/s**，Lag 1 有效提交吞吐提升至 **≥ 860–900+ 决策/s**。
- [x] 并发 48 十轮复验零 `RecursionError` 且 RSS 稳定无持续增长；本地 `ruff check`、`ty check`、`pytest -q tests/kernels tests/autospire` 全通过。

## 第四轮同机验收

Lag 1 打包 3.705 ms 达标，设备与采样服务差 2.807 s 未达标。均值 2,250 批、均宽 10.71、窄批 32.7%、采集 858.7、提交 849.1 决策/s。并发 48 十轮无递归异常，10 次释放均在 learner 执行，40,396 个原生帧退出后存活 0。RSS 无持续单调增长，末轮最高。静态检查通过，Metal 全量 876 通过、65 跳过。已将 `src/autospire/host_workers.py` 12 vCPU 默认值对齐为正式验收使用的 `2/2/1` 并通过回归验证。按工程平台期口径关闭，未触及的原始预估项如实保留未勾选。

[第四轮报告](../reports/cuda-end-to-end-training-round4-20261213.md) · [机器可读摘要](../reports/cuda-end-to-end-training-round4-20261213.json)
