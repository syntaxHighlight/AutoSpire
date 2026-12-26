---
id: task-034
title: 统一训练快路动态牌面值、保序确认与公开抽顶记忆
status: todo
category: bug
triage: ready-for-agent
depends_on: []
parent: code-quality-remediation
---

# 统一训练快路动态牌面值、保序确认与公开抽顶记忆

关联规格：[code-quality-remediation.md](../specs/code-quality-remediation.md)（对应审计 `#08`、`#09`、`#17`）。

## 目标与上下文

1. **动态牌面值固化（`#08`）**：`vendor/spire-sim/spire_native/src/training/rows.rs`（L275-303, L1006-1087, L1147-1191）预编译仅对 Damage/Block/Combats 保留动态处理，未消费 `SHOW_OFF`（`AimPower` 加法）与 `DOWSING`（`Rooms` 减法）的 `generic_var` 计数，导致训练快路实体与效果金额与 `public_cards.rs`（L393-401）JSON 路径不一致。
2. **全必选提前确认覆盖顺序（`#09`）**：`vendor/spire-sim/spire_native/src/sim/campaign/mod.rs`（L445-458, L565-609）在候选数等于必选数时允许提前确认，却用整个候选序列 `[0, 1]` 覆盖玩家已选前缀 `[1]`，违反 `GLOSSARY.md`（L23-25）的提交顺序语义。
3. **公开抽顶位置区间未收紧（`#17`）**：`vendor/spire-sim/campaign/patches/sts2-core/src/cards.rs.patch`（L109-151）对公开抽顶与任意移除共用 `removed`，使 `placed(A, top) → unknown_added → draw_top(B)` 后 A 仍保留 `[0, 1]` 区间而非确定的 `0`。

## 验收条件

- [ ] 牌面行与效果行共用同一动态参数计算，不变项仍可预编译；`SHOW_OFF` 与 `DOWSING` 在 `generic_var` 变化、升级与下限处，训练快路与 JSON 路径产出一致的索引和权重；冷堆归并（`frame.rs` L1009-1053）不把动态数值不同的牌错误合并。
- [ ] 对保序选择动作在全必选提前确认时仅补足尚未选择的项（或禁止提前确认），保留已选顺序前缀；补测 `COOK` 选 1 确认后提交序列为 `[1, 0]`，且无序集合不受选取顺序影响。
- [ ] 公开抽牌记忆区分“公开抽顶”与“任意移除”的区间更新；覆盖可辨认牌、同名不可辨认牌、洗牌与按位移除，不泄露内部实例 ID。

## 验证入口

- `cargo test --release --frozen -p spire-native`
- `uv run python vendor/spire-sim/tools/build_campaign.py --test`
- `PYTHONPATH=. uv run pytest -q tests/autospire/test_scene_schema.py tests/autospire/test_native_rollout.py`
