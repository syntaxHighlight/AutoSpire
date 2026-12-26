---
id: task-041
title: 迁移测试与基准至现行生产路径并删除重复旧实现
status: done
category: enhancement
triage: ready-for-agent
depends_on: [task-034, task-035, task-039, task-040]
parent: code-quality-remediation
---

# 迁移测试与基准至现行生产路径并删除重复旧实现

关联规格：[code-quality-remediation.md](../specs/code-quality-remediation.md)（对应审计「第二批」简化）。

## 目标与上下文

三类生产逻辑目前被旧测试或旧基准保活了重复实现：
1. `NativeEpisodeSteps`（`native_steps.py` L259-378）仅在 `test_native_rollout.py` 直接构造，生产结算产出元组，迫使 `rloo_plan.py`/`rloo_math.py`/`online_runtime.py` 保留 `hasattr` 与特判释放。
2. `RecipeActor`（`recipe_runtime.py` L194, L234-238, L573-771）无条件启动独立调度线程与就绪队列，而正式采集走 `drive_native_rollout`；`evaluate.py`（L226-232）写的 `producers` 仅被旧属性读取；`bench/frozen.py` 并存旧采样监测与原生监测。
3. Rust `engine.rs`（L98-279）测试专用 JSON 地图、`public_items.rs`（L310-507）遗物 JSON 行、`actors_public.rs`（L346）角色 JSON 行与现行类型化生产实现并存，最强断言落在测试专用副本上。

## 验收条件

- [x] 先将轨迹规划计数、可见后继、边界身份与释放测试迁至真实结算产物，再移除 `NativeEpisodeSteps` 及其 `hasattr`/快捷属性/特判释放；保留只取摘要不物化轨迹的行为与原生存储生命周期测试。
- [x] 提取独立接收最终抽样键的单批评分入口；将取消、中断、图回退、在途失败测试落在 `drive_native_rollout` 原生驱动上；移除或改为按需启动旧调度线程与死 `ready_queue` 列表回退，并清理 `evaluate.py` 无效 `producers` 写入（核清 `host_workers.py` 线程预算与 GPU 缓冲槽数关系并保留约束）。
- [x] 将小图精确分叉计数、遗物槽序/计数器、角色 Nightmare 样本断言直接迁入 Rust 生产类型化实现，删除只测自身的 JSON 副本（保留独立数学参照与生产输出直接比对）。
- [x] 全量 CPU Python 与 Rust 单测通过，跨线程取消/并发借用/生命周期测试无退化。

## 验证入口

- `PYTHONPATH=. uv run pytest -q tests/autospire tests/kernels`
- `cargo test --release --frozen -p spire-native`
