---
id: task-035
title: 加固静态打包角色校验、批量提交身份、确定性失败与地图连续性
status: done
category: bug
triage: ready-for-agent
depends_on: []
parent: code-quality-remediation
---

# 加固静态打包角色校验、批量提交身份、确定性失败与地图连续性

关联规格：[code-quality-remediation.md](../specs/code-quality-remediation.md)（对应审计 `#07`、`#15`、`#16`、`#18`）。

## 目标与上下文

1. **缺专家静默回退 0（`#07`）**：`evaluate.py`（L43-54）未校验覆盖角色是否在专家列表内；`py_ext.rs`（L1370-1376, L1518-1527）查不到角色映射时静默回退到第 0 个专家。
2. **旧批次可推进新帧（`#15`）**：`rollout.rs`（L1279-1287, L1378-1414）与 `rollout.py`（L285-308）批量提交仅传槽号与动作，未绑定 `visible_key`/批次版本，重送旧批槽号可错误推进新帧。
3. **确定性失败整局重试（`#16`）**：`native_round.py`（L133-150）与 `rollout.rs`（L643-665, L693-699）对预算耗尽和非法角色默认整局重试并将旧轨迹滞留 `retired`。
4. **地图访问标记切断可见节点配对（`#18`）**：`section_cache.rs`（L81-108）把 `visited_map_coords` 纳入缓存键，导致移动后地图分配新标识（`engine.rs` L508-512），`session.rs`（L203-210, L333-335）据此令 7 个持续可见节点的配对全部归零。

## 验收条件

- [x] `evaluate.py` 与训练入口共用专家覆盖校验；Rust 静态打包前严格解析角色映射，缺失时直接抛错且不产生可提交批；保留未启用角色专家的合法路径。
- [x] 批量提交绑定批次句柄或 `(engine, visible_key)`，整批拒绝旧批、跨轮批和含局部无效动作的批，随后合法批仍可正常提交；保留单帧过期拒绝与跨线程生命周期保护。
- [x] 预算耗尽、非法角色等确定性错误直接结算不重试，仅可恢复瞬态错误重试；验证下一槽可复用空间且外部借用数组保持有效。
- [x] 将地图动态快照版本与节点身份连续性解耦；移动至未访问节点且前后仍可见的地图行保留正确跨步配对，同时保留版本不同/中间不可见不配对、旧快照不可变与战斗隐藏无可见目标的反例测试。

## 验证入口

- `cargo test --release --frozen -p spire-native`
- `PYTHONPATH=. uv run pytest -q tests/autospire/test_native_rollout.py tests/autospire/test_native_rollout_concurrency.py tests/autospire/test_native_packing_perf.py tests/autospire/test_static_packing.py`
