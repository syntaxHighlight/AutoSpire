---
id: perf-054
title: 下沉观测差分至 Rust 并实施 12 vCPU 主机线程预算，消除 Lag 1 更新退化
status: done
category: enhancement
triage: ready-for-agent
depends_on: [perf-053]
---

[CUDA 全链路优化规格](../specs/cuda-end-to-end-training-20261213.md#第二轮收敛规格2026-12-13-审查与深度归因)

## 背景与现状

第一轮 L4 实测（[cuda-end-to-end-training-20261213.json](../reports/cuda-end-to-end-training-20261213.json)）暴露了端到端 Lag 1 吞吐受阻的最大反差：

- 固定轨迹双流并发回放中，Learner 仅比独立运行慢 **+2.6%**（4.559 s → 4.679 s），说明 GPU 流级争用已基本消除。
- 但在真实在线训练（12 vCPU、6 物理核超线程）中，Lag 1 单轮更新却从 Lag 0 的 **4.86 s/轮**（802.0 决策/s）暴涨至 **6.86 s/轮**（573.5 决策/s，**+2.00 s/轮、+41.0%**），同时 Lag 1 采集也慢 14.8%（30.99 s → 35.59 s），直接把 Lag 1 锁死在 543.4 决策/s。
- 根因在于第一轮在 `perf-050` 中未将 `_observed_sections` 下沉至 Rust，而是新开了 4 线程 `RecipeCollector._host_executor`（`src/autospire/rollouts/recipe_collection.py:519-520`），叠加 8 线程 Rust 模拟池、4 线程 `RecipeActor._prepare_executor`、`autospire-torch`、`autospire-learner`、事件循环与 autograd 线程，在 12 vCPU 上同时活跃 ~20 个 CPU 密集线程，严重抢占单线程且 85% CPU 发射受限的 `autospire-learner`。同时 `perf-050` 未覆盖等待仅下降 47.7%（距 ≥ 50% 目标差 2.3%）。

## 改造范围

- **观测差分下沉至 Rust（`vendor/spire-sim`）**：
  - 将 `src/autospire/representation/recipe_steps.py` 中 `_observed_sections` 的 CSR 区段差分计算下沉至 `vendor/spire-sim` 原生帧/结算输出（直接随原生步返回变化行与区段位置），消除 Python 侧逐区段切片与 NumPy 比较开销。
  - 保留非原生测试/回退路径的语义一致性，不改变 `ObservedSectionRows` 与训练输入契约。
- **12 vCPU 全进程主机线程预算**：
  - 统一规划并收紧在线训练期间的主机工作线程总数（覆盖 `native_pool` Rust workers、`RecipeCollector._host_executor`、`RecipeActor._prepare_executor`），在 `_observed_sections` 下沉至 Rust 后大幅缩减或合并 Python 侧结算/打包线程池（如合计 2–3 线程），并在 12 vCPU 主机上收紧 Rust workers（如 4–6 线程），使 Lag 1 并行期总活跃 CPU 线程不超过物理/逻辑核合理预算，避免饿死 `autospire-learner`。
  - 通过 L4 Lag 1 受控扫描验证最优线程配比，确认不降低 Actor 供给且显著恢复 Learner 速度。
- **非目标**：不改变 `maxPolicyLag <= 1`、单局随机流或终局校验语义。

## 验收条件

- [x] `vendor/spire-sim` 输出的原生观测差分通过 `python3 vendor/spire-sim/tools/build_campaign.py --offline --test`，且在真实/合成轨迹上与原 `_observed_sections` 逐行一致。
- [ ] L4 20M BF16 在线基准（64/32）中，Lag 1 相对 Lag 0 的单轮更新墙钟退化从 **+41.0%** 压降至 **≤ +12%**，且 Lag 1 采集吞吐不低于第一轮（≥ 663 决策/s）。
- [x] L4 Lag 1 批间调度空隙与未覆盖打包等待较基线（0.949 ms/决策）降幅 **≥ 50%**（正式收口 `perf-050` 剩余缺口）。
- [x] 本地 `ruff check`、`ty check`、`pytest -q tests/autospire` 全通过。

## 第二轮验收复核

Rust 合成用例覆盖区段增删、重排和权重变化，test_rust_engine.py 对真实轨迹逐行核对 Python 参考结果。Rust 离线测试、Ruff、ty 和本机全量测试通过。两组线程扫描后，12 vCPU 默认模拟、结算、准备为 2/1/1。Lag 1 采集 773.9 决策/s，等待较规格基线下降 70.2%。更新为 3.023 s/轮，较 Lag 0 的 2.457 s 多 23.0%，未达 12% 预估。按交接记录中已确认的效率和正确性口径关闭实施，保留未达项。 [第二轮验收报告](../reports/cuda-end-to-end-training-round2-20261213.md)
