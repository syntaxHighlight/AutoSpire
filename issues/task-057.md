---
id: task-057
title: Rust 原生引擎减法与热路径优化（去 Proof/layout_graph、消克隆、下沉打包）
status: done
category: enhancement
triage: ready-for-agent
depends_on: []
parent: architecture-and-training-v4
---

## 目标

落实规格 [architecture-and-training-v4.md](../specs/architecture-and-training-v4.md) 的 Rust 原生边界与数据管线优化（US-4），彻底消除无用连续性证明、战斗步全量深拷贝、无人消费预构建结构与重复 FFI/Python 打包。

## 必要上下文

当前 HEAD（`2be48be6`）只读审计确认了 6 项 Rust 热路径浪费与冗余：
1. `vendor/spire-sim/spire_native/src/training/session.rs`：`Settlement::publish_with_policy` 在关闭后继头与评估模式下仍每步构建并 `sort_unstable()` 全图 `pairs` / `removed`（列 8/9）。
2. `vendor/spire-sim/spire_native/src/training/scene.rs`：`CompiledLayout::root` 每步预构建 15 个 `Vec` 的 `layout_graph: CompiledGraph` 并计入 `Budget`，但训练/推理/静态打包全部消费 `actor.graph`。
3. `vendor/spire-sim/spire_native/src/sim/campaign/critic.rs`：`next_turn_draw_count` 因 `!combat.relics.is_empty()` 在约 99.9% 战斗步深拷贝整个 `CombatState`（且早于 `draw.is_empty()` 判断），`combat_rows` 每怪每步 `format!("MOVE:{}.{id}", ...)` 堆分配查表。
4. `vendor/spire-sim/spire_native/src/sim/campaign/section_cache.rs` + `training/frame.rs`：`SectionCache::map` 含 `current_coord`/`visited`，每次切房重建整张 Act 地图 JSON、全图重跑 DP 并重编码 60–70 个节点。
5. `vendor/spire-sim/spire_native/src/py_ext.rs` + `training/rollout.rs`：`PyCompletedSlot::materialize_steps` 返回 `(before_frame, after_frame, before_layout, after_layout)` 中约 75% 在 Python 侧立刻丢弃；`take_batch` 持 `Mutex<RolloutState>` 内联执行 `sim_destroy` 而未交后台 `"rollout-reclaim"` 线程。
6. `PyActorBatch::pack_static_into` 未写入 `scene_experts` 路由且缺少全容量入口预检导致桶溢出返工；Critic 锚点扫描与 `hidden_map` CSR 打包在 Python/Rust 间多次往返。

## 交付范围

- **彻底移除连续性追踪**：删除 `Settlement` 的 `Proof`、`pairs`、`removed` 构建/排序及 `Frame`/`View` 列 8/9（不再保留兼容开关）。
- **删除 `CompiledLayout.layout_graph` 预构建**：`cold_count` 直接读 `actor.graph.cold_piles.len()`；如诊断接口仍需访问，改为按需构建。
- **优化特权 Critic 采集**：`combat_rows` 先判 `draw.is_empty()`；`next_turn_draw_count` 改为仅在真正依赖回合/出牌数的遗物或以轻量上下文计算（消除常规战斗步 `combat.clone()`）；在词表投影阶段预编译 `(canonical_monster_class, state_symbol) -> u32` 查找表。
- **拆分 `SectionCache::map` 动静状态**：幕级不变地图拓扑/DP/`StaticRows`/`MapIndex` 按 `map_identity`（及翼靴余数）复用，仅差分更新 `current`/`visited` 状态位。
- **精简 FFI 与释放路径**：`materialize_steps` 仅在首步返回 `before_*` 并去除 `after_layout` 冗余包装，终局步不构建 `after_layout`；`take_batch` 将 `sim_destroy` 移出锁交 `"rollout-reclaim"` 异步回收并去重 `work_estimate()`。
- **打包下沉 Rust**：`pack_static_into` 入口一次性 O(N) 预检全部静态桶容量，并同通写入 `scene_experts` 路由（缓存固定角色 ID 表，去除每批重复归一化/排序）；新增 Rust 单通 Critic 锚点与私有批打包入口（含帧级不可变 `hidden_map` 计数/行号缓存与 CSR 直接拼接，消除 `hidden_map_pairs` 往返 Python）。

## 验收条件

- [x] Rust 侧 `Settlement::Proof`、`pairs`/`removed` 列与 `CompiledLayout.layout_graph` 已完全移除，相关 `Frame`/`View` 列契约同步更新。
- [x] `next_turn_draw_count` 单测覆盖全部影响下回合抽牌的遗物与能力（含 `Pocketwatch`、`PaleBlueDot` 等），与原全量克隆推演结果 100% 等价且常规战斗步零 `CombatState::clone()`；敌招查表零堆 `String` 拼接。
- [x] 同一幕内连续切房时不变地图拓扑/DP 命中缓存不重跑，且 `current`/`visited` 编码结果与原实现逐字节等价。
- [x] `materialize_steps` 去除冗余 `after_layout` 及 `idx > 0` 的 `before_*` 包装；`sim_destroy` 在锁外异步回收。
- [x] `pack_static_into` 在任何写入前完成全容量预检并直接写入 `scene_experts` 路由；Rust 单通 Critic 打包产出与原 Python `plan_critic_anchors` + `pack_critic_batch` 数值等价。
- [x] Rust 构建与全量测试通过：`python3 vendor/spire-sim/tools/build_campaign.py --offline && python3 vendor/spire-sim/tools/build_campaign.py --test --offline`。

## 验证证据

- `python3 vendor/spire-sim/tools/build_campaign.py --python "$PWD/.venv/bin/python" --offline`：0 warnings, release 构建通过。
- `python3 vendor/spire-sim/tools/build_campaign.py --test --offline`：`spire-native` 106 passed + `energy_cost` 4 passed（0 failed）。
- Python FFI 24 帧端到端验证：`pack_static_into` 溢出零污染与 `scene_experts` 写入、`materialize_steps` 8 元组、`pack_critic_batch_native` 与 `pack_actor_critic_batches_native` 全字段逐元素一致。
