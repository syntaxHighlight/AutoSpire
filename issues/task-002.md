---
id: task-002
title: 修复 Rust 训练词表/编码器、自由线程 UAF/FFI 安全与 encode_public_frame
status: todo
depends_on: []
category: bug
spec: specs/v1-post-review-remediation.md
---

## 目标

修复 `spire_native` 训练词表静默丢特征、自由线程 Python 下的 UAF/panic 泄漏、FFI 打包边界与对齐问题，并将 `encode_public_frame` 对齐现行 `schema.rs` 契约（对应 `SC-1`, `SC-2`, `SC-3a`, `SC-15`, `SC-22` Rust 侧）。

## 独占文件边界

- `vendor/spire-sim/spire_native/Cargo.toml`
- `vendor/spire-sim/spire_native/src/training/**`
- `vendor/spire-sim/spire_native/src/py_ext.rs`

## 验收条件

- [ ] `Cargo.toml` 添加 `[lints] workspace = true` 消除编译告警。
- [ ] `schema.rs` 按 JSON 对象解析 `actors["powers"][id]["stats"]`，注册 19 个缺失玩家战斗计数器，并新增 `rows.rs` ↔ `schema.rs` 全字段契约单测。
- [ ] `rows.rs` 将 `ENNUI` 加入 `skip_stats`，修复 `previous_intent` 首回合 `intent_origin_slot` 并对齐注册表，`combat_card_effects` 缺失条目时安全回退。
- [ ] `rollout.rs` 与 `pool.rs` 使用 `Arc<Pool>` 消除 `close`/`take` UAF；`take_outputs` 在锁内完成字符串拷贝与 `Arc` 克隆；修复 worker panic 时的 `Arc<Published>`/`Budget` 泄漏与 UTF-8 截断。
- [ ] `batch.rs`、`slab.rs`、`py_ext.rs` 校验输出长度、位宽、空指针、`i64` 对齐与 `stop < 0`；`pack_static_into` 边界不足时返回 `Ok(false)`。
- [ ] `encode_public_frame` 使用真实 `Section`/`Operation`/`Role`/`Relation` 名称，读取顶层 `deck`/`map`，未知动作返回错误而非静默 ID 0。

## 验证入口

- `python3 vendor/spire-sim/tools/build_campaign.py --test`
