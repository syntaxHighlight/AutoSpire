---
id: perf-085
title: 采集端 CPU 打包下沉、批汇聚调度与 Actor 静态图跨层融合
status: done
depends_on: []
category: enhancement
---

## 目标

按照 [v9 底层性能优化规格](../specs/v9-low-level-perf-20261218.md) P1，解决采集阶段 `5,928.5 ms/轮`、GPU 利用率仅 `23.7%` 与平均批宽仅 `21.57` 的瓶颈。

## 验收条件

1. 将 `scene_encoder._compile_scene_edges` 与 `static_actions.py`（`prepare_actions_direct` 的 Python 嵌套元组构造）热点下沉至 Rust 直出 `int32` / 紧凑视图；非 `debug_validation` 跳过每步 `_validate_sample`。
2. 调优 12-vCPU 下 `host_workers()` 默认值与 `RecipeActor` / `native_round.py` 的批汇聚与双缓冲流水，显著拉升平均批宽（基线 `21.57`）并压缩采集耗时，经实测有效的配比收敛至代码默认值并补单测。
3. 在 `TransformerStack.packed_static` 补齐 12 层跨层 `_residual_norm` 与末层 `final_norm` 融合并纳入 Actor CUDA Graph，L4 `--debug-validation` 数值一致且 0 回退。

## 验证证据

2026-12-18 已实现原生场景边和动作列的只读 `int32` 视图、反馈合并、并行主机准备、双缓冲重放和静态图跨层归一化。可信采样路径保留 Rust 校验，调试与外部策略仍检查样本。原生扩展需重新构建。

- [真实原生帧对拍](../tests/autospire/test_native_packing_perf.py)、[批汇聚](../tests/autospire/test_perf_batch.py)、[反馈并发](../tests/autospire/test_native_rollout_concurrency.py)和[静态栈参考计算](../tests/autospire/test_perf_layers.py)本地通过。
- [旧版 L4 短跑](../reports/v9-perf-round1-20261218.md)中 5,155 批有 28 批未重放，缓存回退计数为 0。新增 `resident_eager_batches` 核对直接执行的批次。
- 旧版单轮定位到 4 次场景打包失败。本地用 32 个真实旅行帧请求复现地图边容量超限，组批器加入最大图桶的地图容量约束后，两批均能打包。见[容量回归](../tests/autospire/test_native_packing_perf.py)。
- 首次长跑前 32 轮共 12,440 批，第 12、24、26 轮各有一次直接执行。增加按需启用的 128 容量桶，并保留 64 请求上限与原地图工作量预算。[密集批升档](../tests/autospire/test_recipe_actor.py)、真实旅行帧和原 65 请求拒绝测试通过。
- 后续第 1–71 轮发现 42 批动作打包失败，单个决策最多有 194 个候选。密集桶改按整列 2,048 个动作位置采样，[144 候选实机回归](../tests/autospire/test_static_packing.py)通过。最终 L4 调试 988 批和第 72–128 轮 52,388 批全部重放，回退与 `resident_eager_batches` 均为 0。

**第 1 轮条件 2 未通过。** [第 74–128 轮](../reports/v9-perf-round1-20261218.json)每千决策的 CPU 批次打包从 102.05 降至 61.51 ms，但平均批宽从 21.57 降到 20.11，采集从 328.58 增至 331.34 ms。50,786 批中 32,476 批宽度低于 24。仍需在不改变训练口径的前提下同时提高批宽和采集吞吐。

第 71 轮检查点短窗对照中，把高并发 Actor 等待调到 5 ms 后批宽从 18.61 提至 20.46，吞吐仅增 1.03%，未在早期短跑中重现。保留 8 / 4 / 3、汇聚阈值 48 和 2 ms。另有同时延长两处等待的对照在第 77 轮发生一次引擎中断，该组未参与选择，详见[诊断记录](../reports/v9-perf-round1-20261218.md)。

2026-12-18 · [第 2 轮验收报告](../reports/v9-perf-round2-20261218.md)及[逐轮数据](../reports/v9-perf-round2-20261218.json)。12 个逻辑 CPU 使用 8 / 10 / 2。采集从 A 组 328.58 降到 223.43 ms/千决策，平均批宽从 21.57 变为 23.11。采用高并发 4 ms、尾部至多 2 ms 的凑批上限。
